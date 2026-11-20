"""Read the plotted dots of Figure 4 (page 16) and Figure 6 (page 18) out of the article PDF
and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as sources/10.3390--s26092791.pdf
(open access, not redistributed with this repository). Writes:

  axes.csv     the axis tick marks used for the calibration (PDF coordinate and tick label)
  figure_6_boxes.csv  the five box plots of Figure 6 in RMSE units: quartiles, median, whisker ends
  <name>.csv   one row per plotted dot: figure, page, group (variant or model), dot number,
               draw order, PDF x and y (pt), and the values read off the axes (value = y axis,
               x_value = x axis: true value in MW for Figure 4, position in box-plot units for Figure 6,
               0 = centre of the first box, 1 = centre of the second box, and so on)

How it works: every dot is a small filled circle (Bezier curves). Its centre is the centre of its
bounding box. Dots keep the order in which the PDF draws them.
  Figure 6 (page 18): black dots, 2.14 pt wide, over five box plots. The y axis (RMSE, MW) is
    calibrated from its six tick marks; the five groups are the nearest box-plot x tick.
  Figure 4 (page 16): blue dots, 1.24 pt wide, in ten panels (two rows of five). Each panel has its
    own six x ticks and six y ticks (0, 200, ..., 1000 MW); value = predicted value (y axis),
    x_value = x axis. Persistence has 199 dots in the PDF, every other panel 200.
The largest tick residual of each calibration is printed.
"""
import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26092791.pdf"
OUT = HERE / "Sensors-2026-PMC13165537-10.3390--s26092791-wind-rmse-plotted-dots.csv"
AXES = HERE / "axes.csv"
VARIANTS = ["Full Model", "w/o Importance-Aware Attention", "w/o Cross-Modal Relation Graph",
            "w/o Prediction Compensation Branch", "Wind-Speed Only (Single Modality)"]
MODELS = ["Persistence", "ARIMA", "SVR", "RF", "GBDT", "LSTM", "GRU", "TCN", "Transformer", "Proposed"]


def drawings(page):
    return [d for d in page.get_drawings(extended=True) if "rect" in d and "items" in d]


def is_circle(d, width):
    r = d["rect"]
    return (d["type"] in ("f", "fs") and all(it[0] == "c" for it in d["items"])
            and abs(r.width - width) < 0.05 and abs(r.height - width) < 0.05)


def centre(d):
    r = d["rect"]
    return (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2


def figure6(page, axes_rows):
    dr = drawings(page)
    words = page.get_text("words")
    dots = [d for d in dr if is_circle(d, 2.135)]
    ticks = []
    for d in dr:
        r = d["rect"]
        if d["type"] == "fs" and r.height == 0 and 1 < r.width < 2 and r.x0 < 200:
            lab = [w[4] for w in words if abs((w[1] + w[3]) / 2 - r.y0) < 4 and w[2] < r.x0 + 1
                   and re.fullmatch(r"\d+", w[4])]
            if lab:
                ticks.append((r.y0, float(lab[0])))
    ty, tv = np.array([t[0] for t in ticks]), np.array([t[1] for t in ticks])
    b, a = np.polyfit(ty, tv, 1)
    print(f"Figure 6: {len(ticks)} y ticks, RMSE = {a:.5f} + {b:.7f} * y_pt, "
          f"largest tick residual {np.abs(a + b * ty - tv).max():.5f} MW")
    for yy, vv in sorted(ticks):
        axes_rows.append(["Figure 6", 18, "y", f"{yy:.4f}", f"{vv:g}"])
    centres = np.array(sorted(r["rect"].x0 for r in dr if r["type"] == "fs" and r["rect"].width == 0
                              and 1 < r["rect"].height < 2 and r["rect"].y0 > 700))
    unit = float(np.polyfit(range(len(centres)), centres, 1)[0])   # pt per box-plot unit
    for k, c in enumerate(centres):
        axes_rows.append(["Figure 6", 18, "x", f"{c:.4f}", str(k)])
    rows, cnt = [], [0] * len(centres)
    for order, d in enumerate(dots, 1):
        x, y = centre(d)
        k = int(np.argmin(abs(centres - x)))
        cnt[k] += 1
        rows.append({"figure": "Figure 6", "page": 18, "group": VARIANTS[k], "dot": cnt[k], "draw_order": order,
                     "x_pt": f"{x:.4f}", "y_pt": f"{y:.6f}", "value": f"{a + b * y:.5f}",
                     "x_value": f"{(x - centres[0]) / unit:.6f}"})
    print(f"Figure 6: {len(rows)} dots, per variant {cnt}")
    # box plots: filled box = quartiles, horizontal line inside = median, caps = whisker ends
    boxes = []
    for k, d in enumerate(b for b in dr if b["type"] == "f" and len(b["items"]) == 4
                          and 30 < b["rect"].width < 40 and b["rect"].y0 > 440):
        r = d["rect"]
        med = [m["rect"].y0 for m in dr if m["type"] == "s" and m["rect"].height == 0
               and abs(m["rect"].x0 - r.x0) < 0.01 and abs(m["rect"].width - r.width) < 0.01
               and r.y0 < m["rect"].y0 < r.y1]
        caps = sorted(m["rect"].y0 for m in dr if m["type"] == "s" and m["rect"].height == 0
                      and abs(m["rect"].width - 18.57) < 0.05 and r.x0 < m["rect"].x0 < r.x1)
        boxes.append({"group": VARIANTS[int(np.argmin(abs(centres - (r.x0 + r.x1) / 2)))],
                      "whisker_high": f"{a + b * caps[0]:.4f}", "q3": f"{a + b * r.y0:.4f}",
                      "median": f"{a + b * med[0]:.4f}", "q1": f"{a + b * r.y1:.4f}",
                      "whisker_low": f"{a + b * caps[-1]:.4f}"})
    return rows, boxes


def figure4(page, axes_rows):
    dr = drawings(page)
    dots = [d for d in dr if is_circle(d, 1.24)]
    xt = sorted((d["rect"].x0, d["rect"].y0) for d in dr if d["type"] in ("s", "fs") and d["rect"].width == 0
                and 0 < d["rect"].height < 3 and d["rect"].y0 > 140)
    yt = sorted((d["rect"].x0, d["rect"].y0) for d in dr if d["type"] in ("s", "fs") and d["rect"].height == 0
                and 0 < d["rect"].width < 3 and d["rect"].y0 > 60)
    assert len(xt) == 60 and len(yt) == 60, (len(xt), len(yt))
    # panel (row, col): the six x ticks of a panel share the tick row's y and are consecutive in x
    xrows = {}
    for x, y in xt:
        xrows.setdefault(round(y), []).append(x)
    yt_by_x = {}
    for x, y in yt:
        yt_by_x.setdefault(round(x), []).append(y)
    labels = [0, 200, 400, 600, 800, 1000]
    panels = []
    for r, key in enumerate(sorted(xrows)):
        xs = sorted(xrows[key])
        for c in range(5):
            px = xs[6 * c: 6 * c + 6]
            py = sorted(yt_by_x[sorted(yt_by_x)[c]])[6 * r: 6 * r + 6][::-1]  # y ticks, 0 first
            bx, ax_ = np.polyfit(px, labels, 1)[0], np.polyfit(px, labels, 1)[1]
            by, ay = np.polyfit(py, labels, 1)
            res = max(np.abs(ax_ + bx * np.array(px) - labels).max(), np.abs(ay + by * np.array(py) - labels).max())
            panels.append({"name": MODELS[5 * r + c], "x0": px[0], "x1": px[-1], "r": r,
                           "cal": (ax_, bx, ay, by), "res": res})
            for v, xx in zip(labels, px):
                axes_rows.append(["Figure 4", 16, f"x ({MODELS[5 * r + c]})", f"{xx:.4f}", f"{v:g}"])
            for v, yy in zip(labels, py):
                axes_rows.append(["Figure 4", 16, f"y ({MODELS[5 * r + c]})", f"{yy:.4f}", f"{v:g}"])
    print(f"Figure 4: 10 panels, largest tick residual {max(p['res'] for p in panels):.5f} MW")
    rows, cnt = [], {p["name"]: 0 for p in panels}
    ysplit = 153.0
    for order, d in enumerate(dots, 1):
        x, y = centre(d)
        r = int(y > ysplit)
        p = [q for q in panels if q["r"] == r and q["x0"] - 5 < x < q["x1"] + 5][0]
        ax_, bx, ay, by = p["cal"]
        cnt[p["name"]] += 1
        rows.append({"figure": "Figure 4", "page": 16, "group": p["name"], "dot": cnt[p["name"]],
                     "draw_order": order, "x_pt": f"{x:.5f}", "y_pt": f"{y:.5f}",
                     "value": f"{ay + by * y:.4f}", "x_value": f"{ax_ + bx * x:.4f}"})
    print(f"Figure 4: {len(rows)} dots, per panel {list(cnt.values())}")
    return rows


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    doc = fitz.open(str(PDF))
    axes_rows = []
    rows4 = figure4(doc[15], axes_rows)
    rows6, boxes = figure6(doc[17], axes_rows)
    rows = rows4 + rows6
    with open(HERE / "figure_6_boxes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(boxes[0]))
        w.writeheader()
        w.writerows(sorted(boxes, key=lambda b: VARIANTS.index(b["group"])))
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["figure", "page", "axis", "tick_pt", "tick_label"])
        w.writerows(axes_rows)
    print(f"wrote {OUT.name}: {len(rows)} dots; wrote {AXES.name}")


if __name__ == "__main__":
    main()
