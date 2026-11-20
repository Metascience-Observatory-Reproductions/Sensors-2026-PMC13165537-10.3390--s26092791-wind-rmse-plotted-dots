"""Consistency checks that need no random-number generator (run replay.py first for compare.csv).

Reads the dots read off the article PDF, the box-plot geometry of Figure 6 and the transcribed
tables (tables.csv: Tables 3-5 of the article XML). Every number quoted in the README comes from here.
"""
import csv
import re
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
dots = list(csv.DictReader(open(HERE / "Sensors-2026-PMC13165537-10.3390--s26092791-wind-rmse-plotted-dots.csv")))
boxes = {r["group"]: r for r in csv.DictReader(open(HERE / "figure_6_boxes.csv"))}
tab = {}
for r in csv.DictReader(open(HERE / "tables.csv", encoding="utf-8")):
    tab[(r["table"], r["row"], r["column"])] = r["text"]
first = lambda s: float(re.match(r"[-\d.]+", s).group(0))

V6 = ["Full Model", "w/o Importance-Aware Attention", "w/o Cross-Modal Relation Graph",
      "w/o Prediction Compensation Branch", "Wind-Speed Only (Single Modality)"]
M4 = ["Persistence", "ARIMA", "SVR", "RF", "GBDT", "LSTM", "GRU", "TCN", "Transformer", "Proposed"]
T3 = {"Proposed": "Proposed Method"}
g6 = {v: np.array([float(r["value"]) for r in dots if r["figure"] == "Figure 6" and r["group"] == v]) for v in V6}

print("1. Figure 6 dots against Table 5 (RMSE column) and the 4 % rule")
for v in V6:
    t5 = first(tab[("Table 5", v, "RMSE ↓")])
    x = g6[v]
    print(f"   {v}: n={len(x)}, dot mean {x.mean():.2f} (Table 5 RMSE {t5:.2f}, difference {x.mean() - t5:+.2f}), "
          f"dot SD {x.std(ddof=1):.3f} = {x.std(ddof=1) / t5:.4f} of the Table 5 value")
t3sd = first(tab[("Table 3", "Proposed Method", "RMSE ↓")].split("±")[1].strip())
print(f"   Table 3 gives the Proposed Method RMSE as 42.37 ± {t3sd} (5-fold cross-validation); "
      f"the Full Model dots (n=30) have SD {g6[V6[0]].std(ddof=1):.2f}, {g6[V6[0]].std(ddof=1) / t3sd:.1f} times larger")

print("\n2. Figure 6 box plots are drawn from these dots (quartiles with linear interpolation, 1.5 IQR whiskers)")
worst = 0.0
for v in V6:
    x = np.sort(g6[v])
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    lo, hi = x[x >= q1 - 1.5 * iqr].min(), x[x <= q3 + 1.5 * iqr].max()
    b = boxes[v]
    d = max(abs(q1 - float(b["q1"])), abs(med - float(b["median"])), abs(q3 - float(b["q3"])),
            abs(lo - float(b["whisker_low"])), abs(hi - float(b["whisker_high"])))
    worst = max(worst, d)
print(f"   largest |box element - statistic of the 30 dots| over 5 boxes x 5 elements: {worst:.4f} MW")

print("\n3. Figure 6 significance brackets (Full Model against each variant) against tests on the dots")
shown = {V6[1]: "***", V6[2]: "**", V6[3]: "**", V6[4]: "***"}
for v in V6[1:]:
    t = stats.ttest_ind(g6[V6[0]], g6[v], equal_var=False)
    u = stats.mannwhitneyu(g6[V6[0]], g6[v])
    print(f"   Full Model vs {v}: figure shows {shown[v]}; Welch t-test p = {t.pvalue:.1e}, Mann-Whitney p = {u.pvalue:.1e}")

print("\n3b. Figure 6 horizontal positions (offset from the box centre, in box-plot units)")
off = np.array([float(r["x_value"]) - round(float(r["x_value"])) for r in dots if r["figure"] == "Figure 6"])
print(f"   n={len(off)}, range {off.min():+.4f} to {off.max():+.4f}; Kolmogorov-Smirnov test against uniform(-0.15, 0.15): "
      f"p = {stats.kstest(off, 'uniform', args=(-0.15, 0.3)).pvalue:.2f}")

print("\n4. Figure 4: true values are the same evenly spaced 200 values in every panel")
t = np.linspace(0, 1000, 200)
dx = 0.0
for m in M4:
    rs = [r for r in dots if r["figure"] == "Figure 4" and r["group"] == m]
    tv = np.array([float(r["x_value"]) for r in rs])
    idx = [int(r["dot"]) - 1 + (m == "Persistence" and int(r["dot"]) > 179) for r in rs]
    dx = max(dx, np.abs(tv - t[idx]).max())
print(f"   largest |dot x - linspace(0, 1000, 200)| over all panels: {dx:.3f} MW (axis calibration)")

print("\n5. Figure 4: prediction error of every model is one noise series scaled by a constant")
res = {}
for m in M4:
    rs = [r for r in dots if r["figure"] == "Figure 4" and r["group"] == m]
    idx = np.array([int(r["dot"]) - 1 + (m == "Persistence" and int(r["dot"]) > 179) for r in rs])
    e = np.array([float(r["value"]) - float(r["x_value"]) for r in rs])
    res[m] = (idx, e)
ref_idx, ref_e = res["ARIMA"]
for m in M4:
    idx, e = res[m]
    common = np.intersect1d(idx, ref_idx)
    a = e[np.isin(idx, common)]
    b = ref_e[np.isin(ref_idx, common)]
    r = np.corrcoef(a, b)[0, 1]
    print(f"   {m}: SD of error {e.std():.1f} MW, correlation of its error with ARIMA's error {r:.6f}")

print("\n6. Figure 4: spread of the error against Table 3 R2 (sd = sqrt((1 - R2) * var(true value)))")
for m in M4:
    r2 = first(tab[("Table 3", T3.get(m, m), "R2↑")])
    idx, e = res[m]
    tt = np.array([float(r["x_value"]) for r in dots if r["figure"] == "Figure 4" and r["group"] == m])
    yy = np.array([float(r["value"]) for r in dots if r["figure"] == "Figure 4" and r["group"] == m])
    r2_dots = 1 - ((yy - tt) ** 2).sum() / ((tt - tt.mean()) ** 2).sum()
    print(f"   {m}: Table 3 R2 {r2:.3f}; R2 recomputed from the plotted dots {r2_dots:.3f}; "
          f"sd implied by R2 {np.sqrt((1 - r2) * t.var()):.2f} MW")

print("\n7. Table 3 / Table 5 / Table 4 consistency")
print("   Table 5 'Full Model' row equals Table 3 'Proposed Method' row (MAE, RMSE, MAPE, R2):",
      all(first(tab[("Table 5", "Full Model", c)]) == first(tab[("Table 3", "Proposed Method", c)])
          for c in ("MAE ↓", "RMSE ↓", "MAPE (%) ↓", "R2↑")))
print("   Table 5 'w/o Prediction Compensation Branch' RMSE", tab[("Table 5", "w/o Prediction Compensation Branch", "RMSE ↓")],
      "equals Table 4 '3-step Transformer' RMSE", tab[("Table 4", "3-step Transformer", "RMSE ↓")])
