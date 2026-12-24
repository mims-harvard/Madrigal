# Figure code

Scripts that draw data panels of the paper from the sheets of the Source Data file. They read the sheets as CSV files (one file per sheet, named like the sheet, for example `Fig3a.csv`) and need neither the Dataverse data nor the model checkpoints. Run them from the repository root.

The tests are listed in the sheet `Statistics` of the Source Data file.

| Script | Panels |
|-|-|
| [`bar_dot_panels.py`](bar_dot_panels.py) | Fig. 5b, 5h, 5i; Supplementary Fig. S4a, S8b |
| [`box_panels.py`](box_panels.py) | Fig. 2e, 3a, 3b, 3c, 4c; Supplementary Fig. S5a to S5d, S9a, S9b |
| [`fig2f_interval_panel.py`](fig2f_interval_panel.py) | Fig. 2f |

The dots of Fig. 2c, 2d and Supplementary Fig. S3 are drawn by the plotting code in [`notebooks/fig2/benchmark/`](../notebooks/fig2/benchmark/).

## Run

```
python figure_code/bar_dot_panels.py --source-data-dir SOURCE_DATA_FOLDER --out-dir OUTPUT_FOLDER --panel all
python figure_code/box_panels.py --source-data-dir SOURCE_DATA_FOLDER --out-dir OUTPUT_FOLDER --panel all
python figure_code/fig2f_interval_panel.py --source-data-dir SOURCE_DATA_FOLDER --out-dir OUTPUT_FOLDER
```

`--panel` takes one panel name from the tables below, or `all`. The output folder is created if it is missing, and a script stops if a file it would write exists. Every panel writes `<panel>.pdf`, `<panel>.svg`, `<panel>.png` (300 dpi) and CSV files with the numbers that were drawn.

## Bar panels with one dot per run

`bar_dot_panels.py` shows one bar per group (height = mean of the dots), one error bar per bar and one dot per run on every bar. Horizontal offsets are uniform within +-25 % of the bar width and seeded (numpy `RandomState` 1501, 1502, 1503, 1504 for Fig. 5b, 5h, 5i, S8b; `default_rng(150)` for Fig. S4a).

| Figure | Panel | `--panel` | Source Data sheet | What is drawn |
|-|-|-|-|-|
| Fig. S4 | a | `figS4a` | `FigS4a.csv` | Test AUPRC of eight modality combinations: bar = mean of nine runs, error bar = standard error of the mean with caps, one dot per run, bar value above each error bar, dashed line at the mean of the bar with all modalities |
| Fig. 5 | b | `fig5b` | `Fig5b.csv` | BeatAML, patient-centric and drug-centric AUROC of five model variants: bar = mean of 25 fits, error bar = standard deviation (n-1), one dot per fit |
| Fig. 5 | h | `fig5h` | `Fig5h.csv` | Test AUROC of TransformerEHR with Madrigal drug embeddings (25 runs) and TransformerEHR (5 seeds) for seven tasks: bar = mean, error bar = standard deviation (n-1), one dot per run |
| Fig. 5 | i | `fig5i` | `Fig5i.csv` | AUROC for 13 adverse events with Madrigal, Morgan fingerprint and one-hot regimen inputs: bar = mean over five seeds (Madrigal: mean over five checkpoints within each seed), error bar = standard deviation (n-1), one dot per seed |
| Fig. S8 | b | `figS8b` | `FigS8b.csv` | BeatAML with drugs held out, patient-centric and drug-centric AUROC: bar = mean of 25 fits, error bar = standard deviation (n-1), one dot per fit |

Output per panel: `<panel>_bars.csv` (group, n, mean, error_bar_low, error_bar_high) and `<panel>_dots.csv` (group, dot_index, value, offset_pt; the offset is the horizontal distance of the dot from the bar centre).

## Box panels and the interval panel

`box_panels.py` draws the box panels and `fig2f_interval_panel.py` draws Fig. 2f.

| Figure | `--panel` | Script | Source Data sheet | Unit of one value | What is drawn |
|-|-|-|-|-|-|
| Fig. 2e | `fig2e` | `box_panels.py` | `Fig2e.csv` | held-out drug | Test AUPRC of each held-out drug by structural similarity to the training drugs (thirds), three models: 9 boxes |
| Fig. 2f | none | `fig2f_interval_panel.py` | `Fig2f.csv` | held-out drug with targets | Mean test AUPRC of the held-out drugs in five target-similarity bins (marker and line) with the 95 % bootstrap interval of the mean (error bar) |
| Fig. 3a | `fig3a` | `box_panels.py` | `Fig3a.csv` | drug | Predicted score of each drug by DILIrank concern level for two outcome classes: 2 plots, 4 boxes each |
| Fig. 3b | `fig3b` | `box_panels.py` | `Fig3b.csv` | drug | Heart-related predicted score by DICTrank concern level: 4 boxes |
| Fig. 3c | `fig3c` | `box_panels.py` | `Fig3c.csv` | drug | Predicted score by DIQTA concern level for two outcome classes: 2 plots, 4 boxes each |
| Fig. 4c | `fig4c` | `box_panels.py` | `Fig4c.csv` | drug combination in one organ | Prediction score of six groups of drug combinations in six organ systems: 36 boxes |
| Fig. S5a to S5d | `figs5a`, `figs5b`, `figs5c`, `figs5d` | `box_panels.py` | `FigS5a.csv` to `FigS5d.csv` | drug | Predicted score of one outcome class by concern level (DILIrank in S5a to S5c, DIQTA in S5d): 4 boxes each |
| Fig. S9a | `figs9a` | `box_panels.py` | `FigS9a_pairs.csv` | drug pair | DDI profile similarity of drug pairs by third of proteome-change similarity; left plot: interacting drugs only, right plot: interacting drugs and outcomes; 3 boxes each |
| Fig. S9b | `figs9b` | `box_panels.py` | `FigS9b_pairs.csv` | ordered drug pair | Proteome-change similarity of three groups of drug pairs: 3 boxes |

A box spans the first to the third quartile (`numpy.percentile`, linear interpolation) with the median as a line. Whiskers end at the most extreme value within 1.5 interquartile ranges of the box and carry caps of half the box width. Outliers are not drawn. The interval of Fig. 2f is the 2.5th to 97.5th percentile of 1000 bootstrap resamples of the bin mean (numpy generator with seed 0, restarted for each bin), the computation of `seaborn.pointplot(errorbar=("ci", 95), n_boot=1000, seed=0)`.

Output per panel: `<panel>.csv` with the drawn numbers. Box panels: plot (left, right, or empty), group, n, q1, median, q3, lower_whisker_end, upper_whisker_end. Fig. 2f (`fig2f.*`): group, n, mean, error_bar_low, error_bar_high.

## Fonts and packages

The figures are set in Arial. Set the environment variable `MADRIGAL_ARIAL_TTF` to the path of a local `arial.ttf` to draw the text in Arial. Without it the default sans-serif face is used.

The scripts were run with Python 3.8.19, numpy 1.24.4, pandas 2.0.1 and matplotlib 3.6.3.
