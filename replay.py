"""Regenerate the plotted dots of Figure 4 (page 16) and Figure 6 (page 18) and compare them.

NumPy only. Reads the dot positions read off the article PDF (extract_figure_points.py wrote
Sensors-2026-PMC13165537-10.3390--s26092791-wind-rmse-plotted-dots.csv), regenerates every value with
the recipe below, writes compare.csv and exits non-zero unless every dot is reproduced.

Figure 6 (RMSE of five model variants, 30 dots each):
    np.random.seed(42), then for each variant in turn  np.random.normal(RMSE, 0.04 * RMSE, 30)
    (the RMSE column of Table 5; 150 consecutive draws, stream positions 0-149), then
    np.random.uniform(-0.15, 0.15, 150): the horizontal position of each dot, as an offset from the
    centre of its box (the next 150 uniform draws, 30 per variant in the same order)
Figure 4 (true vs predicted wind power, ten models, 200 dots each):
    true = np.linspace(0, 1000, 200)
    for each model: np.random.seed(42); pred = true + np.random.normal(0, sd, 200)
    with sd = sqrt((1 - R2) * true.var()) and R2 from Table 3 (the same 200 draws, positions 0-199, every model)

Tolerance: the dot centres are read from PDF coordinates, which are stored to about 1e-4 pt.
That is 1e-4 MW for Figure 6 (0.127 MW per pt) and 5e-3 MW for Figure 4 (17.3 MW per pt).
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "Sensors-2026-PMC13165537-10.3390--s26092791-wind-rmse-plotted-dots.csv"
TOL = {"Figure 6": 1e-4, "Figure 4": 5e-3}
TOL_X = {"Figure 6": 1e-5, "Figure 4": 0.05}   # x axis: box-plot units (Figure 6); true value in MW (Figure 4,
                                               # tick calibration drifts by up to 0.05 MW over the axis)

# Table 5, RMSE column
VARIANTS = [("Full Model", 42.37), ("w/o Importance-Aware Attention", 47.81),
            ("w/o Cross-Modal Relation Graph", 45.94), ("w/o Prediction Compensation Branch", 44.63),
            ("Wind-Speed Only (Single Modality)", 50.28)]
# Table 3, R2 column
MODELS = [("Persistence", 0.842), ("ARIMA", 0.861), ("SVR", 0.879), ("RF", 0.892), ("GBDT", 0.903),
          ("LSTM", 0.921), ("GRU", 0.924), ("TCN", 0.931), ("Transformer", 0.938), ("Proposed", 0.957)]

GEN = {}      # (figure, group) -> generated y values, indexed by stream draw
GEN_X = {}    # (figure, group) -> generated x values
TRUE = np.linspace(0, 1000, 200)

np.random.seed(42)
for name, rmse in VARIANTS:                      # Figure 6: one stream, five blocks of 30
    GEN[("Figure 6", name)] = np.random.normal(rmse, 0.04 * rmse, 30)
jitter = np.random.uniform(-0.15, 0.15, 150)     # Figure 6 x positions: the stream continues
for name, r2 in MODELS:                          # Figure 4: the stream restarts for every model
    np.random.seed(42)
    sd = np.sqrt((1 - r2) * TRUE.var())
    GEN[("Figure 4", name)] = TRUE + np.random.normal(0, sd, 200)

for k, (name, _) in enumerate(VARIANTS):
    GEN_X[("Figure 6", name)] = k + jitter[30 * k: 30 * k + 30]
for name, _ in MODELS:
    GEN_X[("Figure 4", name)] = TRUE

OFFSET = {("Figure 6", name): 30 * k for k, (name, _) in enumerate(VARIANTS)}   # position in the seed-42 stream

# Persistence: the PDF has 199 dots. The 180th (draw 179) is not drawn.
NOT_DRAWN = {("Figure 4", "Persistence"): 179}

rows = list(csv.DictReader(open(POINTS, encoding="utf-8")))
out, tally, worst, worst_x = [], {}, {}, {}
for r in rows:
    key = (r["figure"], r["group"])
    i = int(r["dot"]) - 1
    if key in NOT_DRAWN and i >= NOT_DRAWN[key]:
        i += 1                                   # skip the dot outside the axes
    g = float(GEN[key][i])
    pub = float(r["value"])
    d = pub - g
    ok = abs(d) <= TOL[r["figure"]]
    gx = float(GEN_X[key][i])
    dx = float(r["x_value"]) - gx
    ok = ok and abs(dx) <= TOL_X[r["figure"]]
    gt, dt = repr(gx), f"{dx:.2e}"
    k = tally.setdefault(key, [0, 0])
    k[0] += ok
    k[1] += 1
    worst[key[0]] = max(worst.get(key[0], 0.0), abs(d))
    worst_x[key[0]] = max(worst_x.get(key[0], 0.0), abs(dx))
    out.append({"figure": r["figure"], "group": r["group"], "dot": r["dot"], "draw_order": r["draw_order"],
                "stream_position": i + OFFSET.get(key, 0), "published": r["value"], "generated": repr(g), "diff": f"{d:.2e}",
                "x_value_published": r["x_value"], "x_value_generated": gt, "x_value_diff": dt})
with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

g = GEN[("Figure 4", "Persistence")]
print(f"Figure 4, Persistence draw 179 (dot not drawn): generated {g[179]:.1f} MW, above the 1000 MW axis end")
ok_all = n_all = 0
for fig in ("Figure 4", "Figure 6"):
    ks = [k for k in tally if k[0] == fig]
    ok = sum(tally[k][0] for k in ks)
    n = sum(tally[k][1] for k in ks)
    ok_all += ok
    n_all += n
    print(f"{fig}: {ok} of {n} dots reproduced (largest |published - generated|: y {worst[fig]:.2e} MW, "
          f"tolerance {TOL[fig]:g}; x {worst_x[fig]:.2e}, tolerance {TOL_X[fig]:g})")
print(f"\n{ok_all} of {n_all} plotted dots reproduced within the PDF-coordinate tolerance.")
sys.exit(0 if ok_all == n_all else 1)
