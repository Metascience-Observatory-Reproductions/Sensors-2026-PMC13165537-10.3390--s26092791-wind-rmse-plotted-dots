"""Overlay the generated values on Figures 4 and 6 of the article PDF.

For each figure: left, the figure as published; right, the same crop with
  - a red ring around every dot that replay.py reproduces,
  - a black + at the generated value (generated x and y, converted to PDF points with the same axis
    calibration as extract_figure_points.py),
  - a grey ring around every extracted dot that is not reproduced,
  - a label on each group with its stream positions and constants.
Writes overlays/figure_4_overlay.png, figure_6_overlay.png and two Figure 4 close-ups.
Needs PyMuPDF, NumPy and matplotlib. Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26092791.pdf"
DOTS = HERE / "Sensors-2026-PMC13165537-10.3390--s26092791-wind-rmse-plotted-dots.csv"
OUT = HERE / "overlays"
ZOOM = 6  # render scale (pixels per pt)
TOL = {"Figure 6": 1e-4, "Figure 4": 5e-3}   # as in replay.py
TOL_X = {"Figure 6": 1e-5, "Figure 4": 0.05}
PAGES = {"Figure 4": 16, "Figure 6": 18}
GEN_NAME = "NumPy np.random.seed(42) draws"
RED = "#d62728"
# group -> (draws, constants), as in replay.py
SD = {"Persistence": 115.32, "ARIMA": 108.17, "SVR": 100.92, "RF": 95.34, "GBDT": 90.36, "LSTM": 81.54,
      "GRU": 79.98, "TCN": 76.21, "Transformer": 72.24, "Proposed": 60.16}
LABEL = {"Figure 6": {"Full Model": "draws 0-29\n42.37 + 1.695 z", "w/o Importance-Aware Attention": "draws 30-59\n47.81 + 1.912 z",
                      "w/o Cross-Modal Relation Graph": "draws 60-89\n45.94 + 1.838 z",
                      "w/o Prediction Compensation Branch": "draws 90-119\n44.63 + 1.785 z",
                      "Wind-Speed Only (Single Modality)": "draws 120-149\n50.28 + 2.011 z"},
         "Figure 4": {k: f"draws 0-199\nx + {v:.2f} z" for k, v in SD.items()}}


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def load():
    comp = {(r["figure"], r["group"], r["dot"]): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    d = []
    for r in csv.DictReader(open(DOTS)):
        c = comp[(r["figure"], r["group"], r["dot"])]
        ok = abs(float(c["diff"])) <= TOL[r["figure"]]
        ok = ok and abs(float(c["x_value_diff"])) <= TOL_X[r["figure"]]
        d.append({"figure": r["figure"], "group": r["group"], "x": float(r["x_pt"]), "y": float(r["y_pt"]),
                  "x_value": float(r["x_value"]), "x_value_gen": float(c["x_value_generated"]),
                  "value": float(r["value"]), "generated": float(c["generated"]), "diff": float(c["diff"]), "ok": ok})
    # y position (pt) of each generated value: value is linear in y_pt within a group
    groups = {}
    for r in d:
        groups.setdefault((r["figure"], r["group"]), []).append(r)
    for g in groups.values():
        b, a = np.polyfit([r["y"] for r in g], [r["value"] for r in g], 1)   # value = a + b * y_pt
        bx, ax_ = np.polyfit([r["x_value"] for r in g], [r["x"] for r in g], 1)   # x_pt = ax_ + bx * x_value
        for r in g:
            r["y_gen"] = (r["generated"] - a) / b
            r["x_gen"] = ax_ + bx * r["x_value_gen"]
    return d, groups


def draw(ax, rows, ring, cross, grey_s=None, label_groups=None, fs=5.5):
    ok = [r for r in rows if r["ok"]]
    bad = [r for r in rows if not r["ok"]]
    xy = lambda rs, k="y": ([r["x"] for r in rs], [r[k] for r in rs])
    if bad:
        ax.scatter(*xy(bad), s=ring, facecolors="none", edgecolors="0.5", linewidths=0.7)
    ax.scatter(*xy(ok), s=ring, facecolors="none", edgecolors=RED, linewidths=0.7)
    ax.scatter([r["x_gen"] for r in ok], [r["y_gen"] for r in ok], s=cross, marker="+", color="black", linewidths=0.6)


def legend(fig_, maxdiff):
    handles = [Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published dot, reproduced"),
               Line2D([], [], ls="", marker="+", color="black", label="generated value"),
               Line2D([], [], ls="", marker="o", mfc="none", mec="0.5", label="published dot, not reproduced")]
    fig_.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig_.text(0.5, 0.075, f"largest |published - generated| in this figure: {maxdiff:.2e} MW",
              ha="center", fontsize=7.5, color="0.3")


def overlay(doc, d, groups, fig, clip, ring, cross, label_pos, fname):
    page = doc[PAGES[fig] - 1]
    f = [r for r in d if r["figure"] == fig]
    img = render(page, clip)
    w_in = 7.5 * (clip.width / max(clip.width, clip.height)) + 0.5
    h_in = 7.5 * (clip.height / max(clip.width, clip.height)) + 1.3
    fig_, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=170)
    for ax in axes:
        ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    n_ok = sum(r["ok"] for r in f)
    axes[0].set_title(f"{fig} as published", fontsize=11)
    axes[1].set_title(f"{fig}: {n_ok} of {len(f)} dots reproduced by {GEN_NAME}", fontsize=10)
    draw(axes[1], f, ring, cross)
    for (fg, name), g in groups.items():
        if fg != fig or not any(r["ok"] for r in g):
            continue
        x, y, ha = label_pos(g)
        axes[1].annotate(LABEL[fig][name], (x, y), ha=ha, va="bottom", fontsize=4.6 if fig == "Figure 4" else 6,
                         color=RED, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=RED, lw=0.4, alpha=0.9))
    legend(fig_, max(abs(r["diff"]) for r in f if r["ok"]))
    fig_.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.15, wspace=0.03)
    fig_.savefig(OUT / fname)
    plt.close(fig_)


def zoom(doc, d, groups, group, fname):
    g = groups[("Figure 4", group)]
    page = doc[PAGES["Figure 4"] - 1]
    xs, ys = [r["x"] for r in g], [r["y"] for r in g]
    zc = fitz.Rect(min(xs) - 8, min(ys) - 6, max(xs) + 6, max(ys) + 8)
    img = render(page, zc)
    fz, ax = plt.subplots(figsize=(6.4, 6.4 * zc.height / zc.width + 0.7), dpi=200)
    ax.imshow(img, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    ax.scatter(xs, ys, s=28, facecolors="none", edgecolors=RED, linewidths=0.6)
    ax.scatter([r["x_gen"] for r in g], [r["y_gen"] for r in g], s=22, marker="+", color="black", linewidths=0.6)
    ax.set_xlim(zc.x0, zc.x1)
    ax.set_ylim(zc.y1, zc.y0)
    ax.axis("off")
    ax.set_title(f"Figure 4, {group} panel: {sum(r['ok'] for r in g)} of {len(g)} dots reproduced\n"
                 f"red ring: published dot; black +: generated value ({LABEL['Figure 4'][group].replace(chr(10), ', ')})",
                 fontsize=6.5)
    fz.tight_layout()
    fz.savefig(OUT / fname)
    plt.close(fz)


def main():
    OUT.mkdir(exist_ok=True)
    d, groups = load()
    doc = fitz.open(PDF)
    # Figure 4: crop to the ten panels with titles, axes and labels
    p4 = doc[PAGES["Figure 4"] - 1]
    clip4 = fitz.Rect(150, 62, 568, 240)

    def pos4(g):   # bottom-right of the panel's data area
        return max(r["x"] for r in g) + 1, max(r["y"] for r in g) - 11, "right"
    overlay(doc, d, groups, "Figure 4", clip4, 5, 5, pos4, "figure_4_overlay.png")
    zoom(doc, d, groups, "Proposed", "figure_4_zoom_proposed.png")
    zoom(doc, d, groups, "Persistence", "figure_4_zoom_persistence.png")

    f6 = [r for r in d if r["figure"] == "Figure 6"]
    clip6 = fitz.Rect(148, 452, 548, 730)

    def pos6(g):
        return float(np.mean([r["x"] for r in g])), min(r["y"] for r in g) - 18, "center"
    overlay(doc, d, groups, "Figure 6", clip6, 26, 22, pos6, "figure_6_overlay.png")
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
