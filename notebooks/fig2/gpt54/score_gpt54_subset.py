"""Recompute the GPT-5.4 rows of Supplementary Table tab:gpt54_subset from the released predictions.

Usage:  python score_gpt54_subset.py gpt54_subset_predictions.tsv.gz [--out gpt54_subset_metrics.csv]

Score: p_yes is recomputed from the answer token and its log-probability ell,
       exp(ell) if the answer is Yes and 1 - exp(ell) if it is No, and checked against the p_yes column.
Metrics: within each test set, average precision (AUPRC), AUROC and Fmax are computed per outcome
       (outcomes with at least one positive and one negative), then averaged over outcomes without
       weighting. Split-by-drugs (random) has three partitions; the table gives their mean and
       sample standard deviation. Every other split has one test set.
Requires numpy, pandas and scikit-learn.
"""
import argparse, math
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

# GPT-5.4 rows of tab:gpt54_subset (SI/SI-tables.tex), as printed: AUPRC, AUROC, Fmax (mean, sd)
SI_TABLE = {
    ("DrugBank", "split_by_drugs_targets"): ((0.714, None), (0.762, None), (0.762, None)),
    ("DrugBank", "split_by_drugs_atc"):     ((0.755, None), (0.799, None), (0.794, None)),
    ("DrugBank", "split_by_drugs_random"):  ((0.760, 0.024), (0.804, 0.028), (0.805, 0.018)),
    ("DrugBank", "split_by_pairs"):         ((0.739, None), (0.780, None), (0.789, None)),
    ("TWOSIDES", "split_by_drugs_targets"): ((0.579, None), (0.581, None), (0.676, None)),
    ("TWOSIDES", "split_by_drugs_atc"):     ((0.585, None), (0.581, None), (0.680, None)),
    ("TWOSIDES", "split_by_drugs_random"):  ((0.581, 0.005), (0.587, 0.008), (0.673, 0.004)),
    ("TWOSIDES", "split_by_pairs"):         ((0.556, None), (0.578, None), (0.661, None)),
}


def fmax(y, s):
    p, r, _ = precision_recall_curve(y, s)
    return float(np.nanmax(2 * p * r / (p + r + 1e-12)))


def macro_metrics(d):
    ap, auc, fm = [], [], []
    for _, g in d.groupby("outcome_index"):
        y, s = g["label"].to_numpy(int), g["p_yes"].to_numpy(float)
        if y.sum() < 1 or (1 - y).sum() < 1:
            continue
        ap.append(average_precision_score(y, s))
        auc.append(roc_auc_score(y, s))
        fm.append(fmax(y, s))
    return dict(n_outcomes=len(ap), n_pos=int(d["label"].sum()), n_neg=int((1 - d["label"]).sum()),
                AUPRC=float(np.mean(ap)), AUROC=float(np.mean(auc)), Fmax=float(np.mean(fm)))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("predictions")
    a.add_argument("--out", default=None)
    args = a.parse_args()

    d = pd.read_csv(args.predictions, sep="\t", keep_default_na=False,
                    dtype={"partition": str, "answer": str})
    yes = d["answer"].str.strip().str.lower().str.startswith("yes")
    p = np.exp(np.minimum(0.0, d["logprob"].to_numpy(float)))
    recomputed = np.where(yes, p, 1.0 - p)
    diff = float(np.max(np.abs(recomputed - d["p_yes"].to_numpy(float))))
    print(f"{len(d)} triples; max |p_yes - chosen-token rule| = {diff:.1e}")
    assert diff < 1e-12
    d["p_yes"] = recomputed

    per_file = []
    for (ds, sp, part, tc), g in d.groupby(["dataset", "split", "partition", "test_csv"], sort=True):
        per_file.append(dict(dataset=ds, split=sp, partition=part, test_csv=tc, n_triples=len(g),
                             **macro_metrics(g)))
    per_file = pd.DataFrame(per_file)
    if args.out:
        per_file.to_csv(args.out, index=False, float_format="%.6f")
        print(f"wrote {args.out}")

    ok = True
    print(f"\n{'dataset':9s} {'split':24s} {'AUPRC':>13s} {'AUROC':>13s} {'Fmax':>13s}  SI table")
    for (ds, sp), g in per_file.groupby(["dataset", "split"], sort=False):
        cells, match = [], True
        for m, (want_mean, want_sd) in zip(("AUPRC", "AUROC", "Fmax"), SI_TABLE[(ds, sp)]):
            v = g[m].to_numpy()
            mean = f"{float(v.mean()):.3f}"
            sd = f"{float(v.std(ddof=1)):.3f}" if len(v) > 1 else None
            match &= (mean == f"{want_mean:.3f}") and (sd == (None if want_sd is None else f"{want_sd:.3f}"))
            cells.append(mean + (f"±{sd}" if sd is not None else ""))
        ok &= match
        print(f"{ds:9s} {sp:24s} {cells[0]:>13s} {cells[1]:>13s} {cells[2]:>13s}  "
              f"{'matches' if match else 'DIFFERS'}")
    assert ok, "at least one row differs from the SI table"
    print("\nall eight GPT-5.4 rows match the SI table")


if __name__ == "__main__":
    main()
