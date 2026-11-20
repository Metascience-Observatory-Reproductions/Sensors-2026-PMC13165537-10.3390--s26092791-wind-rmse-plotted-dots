# Reproducing data in "Artificial Intelligence-Driven Sensing Framework with Multimodal Sensor Importance Learning for Smart Energy Systems" with a random number generator

**Summary**

- All 150 dots of the box-plot figure (Figure 6, "RMSE (MW)" of five ablation variants, 30 dots each) have both coordinates equal to NumPy `np.random.seed(42)` output, and so do all 1,999 dots of the ten scatter panels of Figure 4 (true vs predicted wind power; 200 dots per panel, 199 for Persistence). 2,149 of 2,149 dots are reproduced to PDF-coordinate precision.
- Figure 6 recipe: `np.random.normal(RMSE, 0.04 * RMSE, 30)` for each variant in turn, with the RMSE column of Table 5 as the mean, then `np.random.uniform(-0.15, 0.15, 150)` for the horizontal jitter. Figure 4 recipe: `true = linspace(0, 1000, 200)`, `pred = true + normal(0, sd, 200)` after `seed(42)` for every panel, with `sd = sqrt((1 - R2) * var(true))` and R2 taken from Table 3.
- The paper presents these as the RMSE distributions of model variants and as true vs predicted wind power on a real wind-farm dataset. It does not say they were generated.
- The prediction errors of all ten Figure 4 panels are one noise series scaled by a constant (correlation 1.000000 with ARIMA's), and the Figure 6 box plots are the quartiles of the 30 generated dots per variant.

## Paper

Shujin Zhang, Zhuochen Liu, Kai Sun, Yueyang Wang, Xiaohan Hu, Zhonghao Zhang, Yan Zhan. "Artificial Intelligence-Driven Sensing Framework with Multimodal Sensor Importance Learning for Smart Energy Systems". *Sensors* 2026, 26(9), 2791. DOI: [10.3390/s26092791](https://doi.org/10.3390/s26092791). Europe PMC: [PMC13165537](https://europepmc.org/article/PMC/PMC13165537).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

The values are the vertical and horizontal positions of plotted dots, read from the vector graphics of the article PDF (`extract_figure_points.py`) and converted to axis units with the figure's tick marks. They are not printed numbers, so the match is to PDF-coordinate precision (see Technical notes).

- **Figure 6** (page 18): box plots with 30 overlaid dots per variant. Caption: "Boxplot comparison of RMSE distributions and statistical significance across different model variants in the wind power forecasting task." Section 4.4 introduces it: "As shown in Table 5 and Figure 6, the complete framework achieves the best performance across all metrics". Table 5 gives one RMSE per variant, and Table 3's caption says "Values are presented as mean ± standard deviation from 5-fold cross-validation."
- **Figure 4** (page 16): ten scatter panels. Caption: "Scatter distribution and fitting consistency comparison between true and predicted wind power values (MW) for nine baseline models and the proposed method." Section 3.1: "The dataset utilized in this study was collected from the operational monitoring system of a large grid-connected wind farm located in northern China."
- **Data availability**: "The data presented in this study are available on request from the corresponding author."
- Section 4.1.1 names "Python 3.11.5", "NumPy 1.24.4" and "Matplotlib 3.7.2". Nothing in the paper says that any figure shows simulated or generated values. Section 3.2's noise injection ("synthetic samples remain within the theoretical power curve") concerns training-data augmentation.

## Finding

```python
import numpy as np

# Figure 6: RMSE of the five ablation variants (Table 5, RMSE column), 30 dots each
rmse = {"Full Model": 42.37, "w/o Importance-Aware Attention": 47.81,
        "w/o Cross-Modal Relation Graph": 45.94, "w/o Prediction Compensation Branch": 44.63,
        "Wind-Speed Only (Single Modality)": 50.28}
np.random.seed(42)
fig6_rmse = {v: np.random.normal(m, 0.04 * m, 30) for v, m in rmse.items()}   # draws 0-149
fig6_x = np.random.uniform(-0.15, 0.15, 150).reshape(5, 30)   # horizontal offset from each box centre

# Figure 4: true vs predicted wind power, ten models (Table 3, R2 column), 200 dots each
r2 = {"Persistence": 0.842, "ARIMA": 0.861, "SVR": 0.879, "RF": 0.892, "GBDT": 0.903,
      "LSTM": 0.921, "GRU": 0.924, "TCN": 0.931, "Transformer": 0.938, "Proposed": 0.957}
true = np.linspace(0, 1000, 200)
fig4_pred = {}
for model, r in r2.items():
    np.random.seed(42)                                         # the same 200 draws for every panel
    fig4_pred[model] = true + np.random.normal(0, np.sqrt((1 - r) * true.var()), 200)

print(len(fig6_rmse), len(fig4_pred))
```

- **Figure 6**: the variants take stream positions 0-29, 30-59, 60-89, 90-119 and 120-149 of the normal draws (mean = Table 5 RMSE, SD = 0.04 × mean). The jitter is the next 150 draws, 30 per variant in the same order.
- **Figure 4**: the same 200 normal draws (positions 0-199) in every panel, scaled by `sd`; the true values are `linspace(0, 1000, 200)` in every panel.
- Persistence has 199 dots in the PDF: draw 179 would give 1213.2 MW, above the 1000 MW axis end, and is not in the PDF.
- The paper does not say these dots were simulated or generated.

Run: `python replay.py` prints

```
Figure 4, Persistence draw 179 (dot not drawn): generated 1213.2 MW, above the 1000 MW axis end
Figure 4: 1999 of 1999 dots reproduced (largest |published - generated|: y 2.22e-03 MW, tolerance 0.005; x 4.65e-02, tolerance 0.05)
Figure 6: 150 of 150 dots reproduced (largest |published - generated|: y 3.55e-05 MW, tolerance 0.0001; x 2.47e-06, tolerance 1e-05)

2149 of 2149 plotted dots reproduced within the PDF-coordinate tolerance.
```

## Published vs generated values

Figure 6 (first and last dot of each variant; `compare.csv` has all 150).

<table>
<tr><th rowspan="2">Variant</th><th rowspan="2">dot</th><th colspan="2">RMSE (MW)</th><th colspan="2">x position (box units)</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>Full Model</td><td>1</td><td>43.212</td><td>43.212</td><td>0.1161</td><td>0.1161</td></tr>
<tr><td>Full Model</td><td>30</td><td>41.876</td><td>41.876</td><td>-0.0321</td><td>-0.0321</td></tr>
<tr><td>w/o Importance-Aware Attention</td><td>1</td><td>46.659</td><td>46.659</td><td>1.1176</td><td>1.1176</td></tr>
<tr><td>w/o Importance-Aware Attention</td><td>30</td><td>49.676</td><td>49.676</td><td>1.0588</td><td>1.0588</td></tr>
<tr><td>w/o Cross-Modal Relation Graph</td><td>1</td><td>45.059</td><td>45.059</td><td>2.0210</td><td>2.0210</td></tr>
<tr><td>w/o Cross-Modal Relation Graph</td><td>30</td><td>46.883</td><td>46.883</td><td>2.0128</td><td>2.0128</td></tr>
<tr><td>w/o Prediction Compensation Branch</td><td>1</td><td>44.803</td><td>44.803</td><td>2.9360</td><td>2.9360</td></tr>
<tr><td>w/o Prediction Compensation Branch</td><td>30</td><td>45.972</td><td>45.972</td><td>2.9020</td><td>2.9020</td></tr>
<tr><td>Wind-Speed Only (Single Modality)</td><td>1</td><td>51.871</td><td>51.871</td><td>3.8969</td><td>3.8969</td></tr>
<tr><td>Wind-Speed Only (Single Modality)</td><td>30</td><td>50.877</td><td>50.877</td><td>3.8636</td><td>3.8636</td></tr>
</table>

Figure 4 (first and last dot of two panels; `compare.csv` has all 1,999).

<table>
<tr><th rowspan="2">Panel</th><th rowspan="2">dot</th><th colspan="2">True Value (MW)</th><th colspan="2">Predicted Value (MW)</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>Persistence</td><td>1</td><td>0.00</td><td>0.00</td><td>57.28</td><td>57.28</td></tr>
<tr><td>Persistence</td><td>199</td><td>1000.02</td><td>1000.00</td><td>868.19</td><td>868.19</td></tr>
<tr><td>Proposed</td><td>1</td><td>-0.00</td><td>0.00</td><td>29.88</td><td>29.88</td></tr>
<tr><td>Proposed</td><td>200</td><td>1000.05</td><td>1000.00</td><td>931.24</td><td>931.24</td></tr>
</table>

## Figure overlays

Red ring: published dot that `replay.py` reproduces. Black `+`: the generated value. Grey ring: extracted dot that is not reproduced (none). Two Figure 4 panels are enlarged; a few dots lie just outside the plotted axes and are reproduced too.

![Figure 6: 150 of 150 points reproduced](overlays/figure_6_overlay.png)

Figure 6 of Zhang et al. 2026 (CC BY 4.0), with markers added.

![Figure 4: 1999 of 1999 points reproduced](overlays/figure_4_overlay.png)

Figure 4 of Zhang et al. 2026 (CC BY 4.0), with markers added.

![Figure 4, Proposed panel: 200 of 200 points reproduced](overlays/figure_4_zoom_proposed.png)

Figure 4 (Proposed panel) of Zhang et al. 2026 (CC BY 4.0), with markers added.

![Figure 4, Persistence panel: 199 of 199 points reproduced](overlays/figure_4_zoom_persistence.png)

Figure 4 (Persistence panel) of Zhang et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. **Figure 6 means.** The mean of each variant's 30 dots is 42.05, 47.58, 45.96, 44.59 and 50.09 MW; the Table 5 RMSE values are 42.37, 47.81, 45.94, 44.63 and 50.28. The dot SDs are 3.6-4.1 % of the Table 5 value. These are sample statistics of 30 draws from the recipe's normal distribution, not the table values.
2. **Table 3 SDs.** Table 3 gives the Proposed Method RMSE as 42.37 ± 0.52 from 5-fold cross-validation. The Full Model dots have SD 1.53 (2.9 times larger), and there are 30 dots per variant, not 5. The paper does not explain the 30.
3. **Box plots.** The quartiles, medians and whisker ends drawn in Figure 6 equal the statistics of the 30 dots per variant (largest difference 0.0001 MW), so the boxes are drawn from the generated values.
4. **Significance brackets.** On the dots, Welch t-tests of the Full Model against the other four variants give p between 2.0e-23 and 5.2e-08. The brackets show `***`, `**`, `**`, `***`; the paper's caption says only that significance is "compared to the baseline" and the test is not named.
5. **Horizontal jitter.** The 150 horizontal offsets lie between -0.1485 and +0.1470 box units and are consistent with uniform(-0.15, 0.15) (Kolmogorov-Smirnov p = 0.80).
6. **Figure 4 true values.** Every panel has the same 200 evenly spaced true values (5.025 MW apart), within 0.047 MW of `linspace(0, 1000, 200)` (tick calibration).
7. **Figure 4 errors.** The error (predicted minus true) of each panel is correlated 1.000000 with that of ARIMA; the SDs of the errors are 105.0 (Persistence), 100.5, 93.7, 88.5, 83.9, 75.7, 74.3, 70.8, 67.1 and 55.9 (Proposed) MW. Independent models would not share one error series.
8. **R2.** R2 recomputed from the plotted dots is 0.868 (Persistence), 0.880, 0.895, 0.907, 0.916, 0.932, 0.934, 0.940, 0.946 and 0.963 (Proposed); Table 3 gives 0.842 to 0.957. The R2 label in the Persistence and Proposed close-ups reads 0.842 and 0.957, equal to Table 3.
9. **Tables.** Table 5's Full Model row equals Table 3's Proposed Method row; Table 5's RMSE for "w/o Prediction Compensation Branch" (44.63) equals Table 4's RMSE for the 3-step Transformer.

## Not explained

- Persistence draw 179 is not in the PDF (generated value 1213.2 MW, outside the axis range). Why this dot is absent while other out-of-range dots are drawn is not established.
- The caption of Figure 5 (page 17) repeats Figure 6's caption ("Boxplot comparison of RMSE distributions..."), but the figure is a bar chart with error bars labelled "MAE (MW)". Its bars and error bars were not examined.
- How the plotted values entered the paper is not shown by the match; the paper does not describe it.

## Open checks

- Tables 3-5 were not screened against any generator; only plotted dots were. The Figure 5 bars, the Figure 1-3 schematics and the other pages were not tested.
- No earlier version (preprint, thesis) was searched for.

## Technical notes

- `np.random.seed(42)` selects NumPy's legacy `RandomState` (Mersenne Twister). `normal(m, s, n)` is `m + s * standard_normal(n)` (polar method); `uniform(a, b, n)` is `a + (b - a) * random_sample(n)`. The 150 jitter draws follow the 150 normal draws in the same stream, so they are not "stream positions 150-299" of a uniform stream. Figure 4 reseeds for every panel; consecutive stream positions in Figure 6 mean one program drew the five variants in order.
- Tolerances: dot centres come from PDF coordinates stored to about 1e-4 pt, so 1e-4 MW for Figure 6 (0.127 MW per pt), 5e-3 MW for Figure 4 (17.3 MW per pt), 1e-5 box units for Figure 6 x. The largest differences are 3.55e-05 MW and 2.22e-03 MW. The automatic kit below counts "0 of 145" reproduced because it tests against a 7e-08 tolerance that PDF coordinates cannot meet. The kit covers 145 Figure 6 y values only.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access article-PDF screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## Related reproductions

- [Sensors-2026-PMC12846129-10.3390--s26020737-tumor-grading-violin-dots](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC12846129-10.3390--s26020737-tumor-grading-violin-dots): Xie L, Xiao S, Ming B, Xiang Z, Rui Z, Liu X, Zhan Y. "A Sensor-Oriented Multimodal Medical Data Acquisition and Modeling Framework for Tumor Grading and Treatment Response Analysis". *Sensors* 2026, 26(2), 737. Shared author: Yan Zhan (last author, Tsinghua University Artificial Intelligence Research Institute affiliation in both papers). Violin-plot dots reproduced by `np.random.seed(42)` draws, as here.
- [Sensors-2026-PMC13363717-10.3390--s26134234-figure4-regression-scatter](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13363717-10.3390--s26134234-figure4-regression-scatter): Li Y, Zhao J, Wei Y, Wang X, Yang Y, Yang Y, Zhan Y. "A Multisource Hardware Sensing Signal Fusion Network for Robust State Prediction and Anomaly Perception". *Sensors* 2026, 26(13), 4234. Shared author: Yan Zhan. Regression scatter panels (true vs predicted) reproduced by the same seed, as Figure 4 here.
- [Sensors-2026-PMC13074702-10.3390--s26072072-ablation-mae-boxplot-dots](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13074702-10.3390--s26072072-ablation-mae-boxplot-dots): Sun S, Chen M, Mo M, Yan X, Xiong Z, Hu Y, Zhan Y. "An Uncertainty-Aware Temporal Transformer for Probabilistic Interval Modeling in Wind Power Forecasting". *Sensors* 2026, 26(7), 2072. Shared author: Yan Zhan. Ablation box-plot dots drawn as `normal(mean, sd, 30)` per box and then uniform jitter, the same structure as Figure 6 here.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13165537.1/PMC13165537.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `667.3346277817568 + -13.344139831900346 * np.random.standard_normal(30)` | — | 0–29 | 0 of 28 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13165537.1/PMC13165537.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `624.5024052043093 + -15.057413965736503 * np.random.standard_normal(60)` | — | 30–59 | 0 of 29 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13165537.1/PMC13165537.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `639.2260778842485 + -14.46846749116497 * np.random.standard_normal(90)` | — | 60–89 | 0 of 29 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13165537.1/PMC13165537.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `649.5402901868337 + -14.055887855409848 * np.random.standard_normal(120)` | — | 90–119 | 0 of 29 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13165537.1/PMC13165537.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `605.0548112641026 + -15.835327002285672 * np.random.standard_normal(150)` | — | 120–149 | 0 of 30 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Sensors-2026-PMC13165537-10.3390--s26092791-wind-rmse-plotted-dots.csv` | the 2,149 dots read from the PDF: positions in pt and axis units |
| `tables.csv` | Tables 3-5 transcribed from the article XML |
| `axes.csv`, `figure_6_boxes.csv` | tick marks used for calibration; box-plot geometry of Figure 6 |
| `extract_figure_points.py` | reads dots, ticks and boxes from `sources/10.3390--s26092791.pdf` (PyMuPDF) |
| `replay.py` | regenerates every dot with NumPy and compares; writes `compare.csv`; exit 1 on any mismatch |
| `compare.csv` | published, generated and difference for every dot |
| `checks.py` | the supporting observations above |
| `make_overlays.py`, `overlays/` | overlay figures |
| `requirements.txt`, `.gitignore` | dependencies; `sources/` is not committed |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python extract_figure_points.py   # needs sources/10.3390--s26092791.pdf (open-access article PDF)
python replay.py
python checks.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "This research was funded by the National Natural Science Foundation of China, via grant number 61202479."
