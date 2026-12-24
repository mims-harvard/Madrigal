# Benchmark results for Fig. 2b-d and Supplementary Fig. S3

Per-run test metrics of Madrigal and the eight existing methods, per-run metrics of Madrigal's ablations, the summary tables computed from them, and the code that draws the benchmark and ablation panels of Fig. 2 and Supplementary Fig. S3. The bars and the printed values are read from the two summary tables. The rank counts (Fig. 2b) and the significance marks are computed from the per-run values in `benchmark_perf_runs.csv`.

## Files

| File | Rows | Content |
|---|---|---|
| `benchmark_perf_runs.csv` | 432 | One row per training run: 9 methods x 48 runs (Fig. 2b, 2d; Supplementary Fig. S3b) |
| `benchmark_perf.csv` | 72 | Mean and standard deviation over runs per method, dataset and split, computed from the file above and rounded to three decimals |
| `ablations_perf_runs.csv` | 192 | One row per training run: Madrigal and its three ablations x 48 runs (Fig. 2c; Supplementary Fig. S3a) |
| `ablations_perf.csv` | 24 | Mean (standard deviation) per ablation, dataset, split and metric, computed from the file above |
| `plotting/` | | `fig2_slots.py` (Fig. 2b-d), `supp_figures.py` (Supplementary Fig. S3), shared `_common.py`, `_panels.py` |

Columns of the two per-run files: `dataset` (DrugBank, TWOSIDES); `split` (`split_by_drugs_targets`, `split_by_drugs_atc`, `split_by_drugs_random`, `split_by_pairs`); `repeat` (empty for the first drug partition, 1 or 2 for the two further partitions of split-by-drugs (random)); `model`; `seed`; `auprc`, `auroc`, `fmax`.

## Protocol

Metrics are test-set values macro-averaged over outcomes, with two sampled negatives per positive (chance AUPRC about 0.333). Split-by-drugs settings are evaluated on test pairs that contain one held-out drug; split-by-drug pairs on the held-out pairs. Seeds 0, 1, 2, 42 and 99 for split-by-drugs (targets), split-by-drugs (ATC) and split-by-drug pairs (5 runs); seeds 0, 42 and 99 on each of three drug partitions for split-by-drugs (random) (9 runs). For Madrigal, its ablations, DeepDDI, CASTER, GMPNN-CS, DeepGCL and LLM-DDI, each run keeps the checkpoint with the best validation AUPRC. Madrigal and its "W/o CL" ablation are read out with structure and transcriptomics available to the held-out drug (all modalities on split-by-drug pairs); the two structure-only ablations with structure alone. DDKG, MUFFIN and TIGER were run separately; the table includes their per-run metrics. Significance marks in the figures are two-sided Mann-Whitney U tests between Madrigal and the best existing method on the per-run values.

## Rank counts (Fig. 2b)

The 24 comparisons (2 datasets x 4 splits x 3 metrics) are ranked on the means of the per-run values in `benchmark_perf_runs.csv` at full precision. Methods with equal means share the better place. Madrigal ranks first in 17 of the 24 comparisons.

## Reproducing the panels

From this folder, with Python 3.8 and matplotlib 3.6.3, pandas 2.0.1, scipy 1.10.1, numpy 1.24.4 (the versions used):

```bash
python plotting/fig2_slots.py      # renders/fig2_panel_b (Fig. 2b, 2c), renders/fig2_panel_benchmark (Fig. 2d)
python plotting/supp_figures.py    # renders/supp_benchmark_pairs_random (S3b), renders/supp_ablations (S3a)
```

Output goes to `plotting/renders/` as SVG and PNG. The published layout uses Arial: set `MADRIGAL_ARIAL_TTF` to a local `arial.ttf` to reproduce the panels exactly. Without it the panels are drawn in the default sans-serif face.

Bars show the mean over runs, the error bar shows the standard deviation over runs, and the dots show the individual runs.

## Fig. 2e,f

Panels e and f (test performance against structural and target-profile similarity with the training drugs) are drawn by `notebooks/fig2/fig2_model_analyses.ipynb`. The notebook computes the per-test-drug AUPRC and similarity values from the released checkpoints (CPU is sufficient). The notebook needs:

- Harvard Dataverse: `processed_data/` (drug features and the split files of DrugBank, split-by-drugs (random)) and the three checkpoints `model_output/DrugBank/split_by_drugs_random/{madrigal,no_pretrain,structure_only_no_pretrain}_seed42/best_model.pt`, as described in the repository README.
- GitHub repository: `notebooks/raw_drugbank_df.pkl` (DrugBank target annotation), `notebooks/drugbank_ddi_organs.csv`, and the encoder files in `modality_pretraining/`.
- Python packages: RDKit (panel e) and seaborn.
- Arial: a copy of `arial.ttf` at `notebooks/arial.ttf`, as the repository README describes.
