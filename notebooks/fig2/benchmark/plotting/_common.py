"""Shared data, palette and style for the Fig. 2 benchmark panels.

Every variant script imports from here so all candidates plot identical numbers
with identical typography and identical colour assignments.

Design rules baked in here
--------------------------
* Methods sit on the x axis grouped by input modality, in the order the
  manuscript introduces them (Methods, "Benchmarking Against Existing Methods").
* Only Madrigal carries a hue. Baselines are a two-step neutral ramp so they
  recede: light = structure only, mid = multimodal. Validated as an ordinal ramp
  (monotone lightness, adjacent dL >= 0.06, light end 2.13:1 on white).
* Every method in MODELS now has results; PENDING is empty. GPT-5.4, Graph
  similarity, TransE and the finetuned LLM are excluded from the figure entirely.
* Bar panels run from Y_FLOOR (0.40) rather than zero. Nothing is clipped -- the
  lowest mean minus its s.d. is 0.463 -- but the caption must state the floor.
* No sentences anywhere in a figure. Labels are nouns and numbers only.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
FIG2_DIR = HERE.parent
NOTEBOOKS_DIR = FIG2_DIR.parent
CSV_PATH = FIG2_DIR / "benchmark_perf.csv"
ABLATION_CSV = FIG2_DIR / "ablations_perf.csv"
RUNS_CSV = FIG2_DIR / "benchmark_perf_runs.csv"
RENDER_DIR = HERE / "renders"
# The paper figures are set in Arial. Arial is not redistributed with this code: point the
# environment variable MADRIGAL_ARIAL_TTF at a local arial.ttf, or place arial.ttf in this folder or
# any of its three parents. Without it the panels are drawn in the default sans-serif face; the
# numbers are identical, only the glyph widths (and so the label layout) differ slightly.
def _find_arial() -> "Path | None":
    import os
    env = os.environ.get("MADRIGAL_ARIAL_TTF")
    if env and Path(env).is_file():
        return Path(env)
    for folder in (HERE, *list(HERE.parents)[:3]):
        if (folder / "arial.ttf").is_file():
            return folder / "arial.ttf"
    return None


ARIAL_TTF = _find_arial()

# --------------------------------------------------------------------------- #
# Methods and their grouping
# --------------------------------------------------------------------------- #
OURS = "Madrigal"

# Group order along the x axis. Method order inside each group follows the
# manuscript: early-fusion structure models, then late-fusion structure+KG
# models. The finetuned LLM baseline sits inside Multimodal rather than in a
# group of its own. GPT-5.4 is not benchmarked here.
#
# Madrigal's group label is None: it keeps its own leading slot and the gap
# before the baselines but draws no bracket. The violet fill and the accented
# tick label already mark it, so a bracket reading "Ours" is redundant ink.
GROUPS: Tuple[Tuple[object, Tuple[str, ...]], ...] = (
    (None, ("Madrigal",)),
    ("Structure only", ("DeepDDI", "CASTER", "GMPNN-CS")),
    ("Multimodal", ("DDKG", "MUFFIN", "TIGER", "DeepGCL", "LLM-DDI")),
)

# Every slot drawn on the x axis, in order.
AXIS_ORDER: Tuple[str, ...] = tuple(m for _, members in GROUPS for m in members)

# Results exist for these; they are the only rows load_long() returns.
MODELS: Tuple[str, ...] = (
    "Madrigal", "DeepDDI", "CASTER", "GMPNN-CS", "DDKG", "MUFFIN", "TIGER", "DeepGCL", "LLM-DDI",
)
BASELINES: Tuple[str, ...] = tuple(m for m in MODELS if m != OURS)

# Slots with no results yet: axis position and tick label, no bar.
PENDING: Tuple[str, ...] = tuple(m for m in AXIS_ORDER if m not in MODELS)

# Present in benchmark_perf.csv but excluded from the figure entirely.
DROPPED_MODELS: Tuple[str, ...] = ("Graph similarity", "TransE", "GPT-5.4")

MODEL_GROUP: Dict[str, object] = {
    m: label for label, members in GROUPS for m in members
}

METRICS: Tuple[str, ...] = ("AUPRC", "AUROC", "Fmax")
PRIMARY_METRIC = "AUPRC"

DATASETS: Tuple[str, ...] = ("DrugBank", "TWOSIDES")

# What the figures call each dataset. The manuscript describes them by what the
# labels are rather than by the source database, so the panels do too.
DATASET_TITLE = {
    "DrugBank": "Expert-curated combination outcomes",
    "TWOSIDES": "Patient-reported combination outcomes",
}
DATASET_SHORT = {
    "DrugBank": "Expert-curated",
    "TWOSIDES": "Patient-reported",
}

# Splits ordered easiest -> hardest (increasing distribution shift).
SPLITS: Tuple[str, ...] = ("pairs", "random", "atc", "targets")
HARDEST_SPLIT = "targets"

# Value-axis floor for the bar panels. Every mean minus its s.d. clears 0.454,
# so nothing is clipped. Bars therefore do NOT start at zero - the figure
# caption has to say so.
Y_FLOOR = 0.40
Y_CEIL = 1.00

SPLIT_SHORT = {
    "pairs": "Pairs",
    "random": "Random",
    "atc": "ATC",
    "targets": "Targets",
}
SPLIT_TITLE = {
    "pairs": "Split-by-drug pairs",
    "random": "Split-by-drugs (random)",
    "atc": "Split-by-drugs (ATC)",
    "targets": "Split-by-drugs (targets)",
}

# The two hardest splits carry the main figure; the two easier ones go to the
# supplement. The value axis differs because the pairs split reaches 0.982.
MAIN_SPLITS: Tuple[str, ...] = ("atc", "targets")
SUPP_SPLITS: Tuple[str, ...] = ("random", "pairs")
MAIN_XLIM = (0.40, 0.90)
SUPP_XLIM = (0.40, 1.00)

# Maps the raw first-column labels in benchmark_perf.csv onto (dataset, split).
_ROW_LABELS = {
    "DrugBank (split-by-drugs-targets)": ("DrugBank", "targets"),
    "DrugBank (split-by-drugs-atc)": ("DrugBank", "atc"),
    "DrugBank (split-by-drugs-random)": ("DrugBank", "random"),
    "DrugBank (split-by-pairs)": ("DrugBank", "pairs"),
    "TWOSIDES (split-by-drugs-targets)": ("TWOSIDES", "targets"),
    "TWOSIDES (split-by-drugs-atc)": ("TWOSIDES", "atc"),
    "TWOSIDES (split-by-drugs-random)": ("TWOSIDES", "random"),
    "TWOSIDES (split-by-drugs-pairs)": ("TWOSIDES", "pairs"),
}

# --------------------------------------------------------------------------- #
# Colour
# --------------------------------------------------------------------------- #
ACCENT = "#9c83be"        # Madrigal, 3.28:1 on white; dark in-bar text 6.0:1
# Both greys are dark enough to carry WHITE in-bar numerals (>= 3:1 against
# white text). That is what sets the floor here - lighter greys would make the
# baselines recede further but the printed values on them stop being legible.
GREY_LIGHT = "#8b8894"    # structure only, white text 3.47:1
GREY_MID = "#5f5c69"      # multimodal,     white text 6.52:1

GROUP_COLOR: Dict[object, str] = {
    None: ACCENT,             # Madrigal
    "Structure only": GREY_LIGHT,
    "Multimodal": GREY_MID,
}

# Ablation ladder: darkest = the first thing removed, lightening as more goes.
# Every step clears 3:1 against white text so the in-bar numerals stay legible.
ABLATIONS: Tuple[str, ...] = (
    "Madrigal", "W/o CL", "Struc. only", "Struc. only w/o CL",
)
ABLATION_COLOR: Dict[str, str] = {
    "Madrigal": ACCENT,          # white text 3.28:1
    "W/o CL": "#5a5764",         # 7.04:1
    "Struc. only": "#767381",    # 4.63:1
    "Struc. only w/o CL": "#928f9c",  # 3.17:1
}
MODEL_COLOR: Dict[str, str] = {m: GROUP_COLOR[MODEL_GROUP[m]] for m in AXIS_ORDER}

# Rank cells: only 1st/2nd/3rd are read individually, so they get the three darkest steps and
# everything from 4th down is one flat tone. An 8-step ramp would ask the reader to tell apart
# greys that carry no meaning. RANK_TOP3[0..2] are ranks 1..3; the first two are dark enough to
# carry white in-bar numerals (>= 3:1), RANK_REST takes ink.
RANK_TOP3: Tuple[str, str, str] = ("#5a5763", "#85828c", "#b0aeb5")
RANK_REST: str = "#e2e1e5"

# Chrome and ink.
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
INK_FAINT = "#b6b4b0"     # dimmed tick labels for pending methods
GRIDLINE = "#e6e5e0"
AXIS_RULE = "#c3c2b7"
SURFACE = "#ffffff"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_long() -> pd.DataFrame:
    """Return the benchmark table in tidy form.

    Columns: dataset, split, split_rank, model, group, metric, mean, std.
    Only rows in MODELS with numeric values survive.
    """
    records: List[dict] = []
    active: Tuple[str, str] | None = None

    with CSV_PATH.open(newline="") as handle:
        reader = csv.reader(handle)
        next(reader)  # header
        for row in reader:
            if not row or len(row) < 8:
                continue
            label = row[0].strip()
            if label:
                if label not in _ROW_LABELS:
                    raise ValueError(f"Unrecognised dataset/split label: {label!r}")
                active = _ROW_LABELS[label]
            if active is None:
                continue
            model = row[1].strip()
            if model not in MODELS:
                continue
            cells = [c.strip() for c in row[2:8]]
            if any(c == "" for c in cells):
                continue
            dataset, split = active
            values = [float(c) for c in cells]
            for metric, (mean, std) in zip(METRICS, zip(values[0::2], values[1::2])):
                records.append(
                    dict(
                        dataset=dataset,
                        split=split,
                        split_rank=SPLITS.index(split),
                        model=model,
                        group=MODEL_GROUP[model],
                        metric=metric,
                        mean=mean,
                        std=std,
                    )
                )

    frame = pd.DataFrame.from_records(records)
    frame["model"] = pd.Categorical(frame["model"], categories=MODELS, ordered=True)
    frame["split"] = pd.Categorical(frame["split"], categories=SPLITS, ordered=True)
    frame["metric"] = pd.Categorical(frame["metric"], categories=METRICS, ordered=True)
    frame["dataset"] = pd.Categorical(frame["dataset"], categories=DATASETS, ordered=True)

    expected = len(DATASETS) * len(SPLITS) * len(MODELS) * len(METRICS)
    if len(frame) != expected:
        raise ValueError(f"Expected {expected} rows, parsed {len(frame)}")
    return frame.sort_values(["dataset", "split", "model", "metric"]).reset_index(drop=True)


def cell(frame: pd.DataFrame, dataset: str, split: str, metric: str) -> pd.DataFrame:
    """One dataset/split/metric slice, indexed by model in AXIS_ORDER.

    Pending methods appear as NaN rows so callers can iterate the full axis.
    """
    sub = frame[
        (frame.dataset == dataset) & (frame.split == split) & (frame.metric == metric)
    ].set_index("model")
    return sub.reindex(list(AXIS_ORDER))[["mean", "std"]]


def load_ablations() -> pd.DataFrame:
    """Madrigal against its ablated variants, from ablations_perf.csv.

    That file is laid out metric-major with a sparse first column and cells
    written as "mean (std)". Returns tidy rows: dataset, split, model, metric,
    mean, std.
    """
    import re

    records: List[dict] = []
    metric: str | None = None

    with ABLATION_CSV.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        methods = [h.strip() for h in header[2:] if h.strip()]
        for row in reader:
            if not row or len(row) < 3:
                continue
            if row[0].strip():
                metric = row[0].strip()
            if metric is None:
                continue
            m = re.match(r"(\w+)\s*\((\w+)\)", row[1].strip())
            if not m:
                raise ValueError(f"Unrecognised dataset/split cell: {row[1]!r}")
            dataset, split = m.group(1), m.group(2)
            if split not in SPLITS:
                raise ValueError(f"Unknown split {split!r} in ablations CSV")
            for model, text in zip(methods, row[2:]):
                cellv = re.match(r"([\d.]+)\s*\(([\d.]+)\)", text.strip())
                if not cellv:
                    continue
                records.append(
                    dict(
                        dataset=dataset, split=split, model=model, metric=metric,
                        mean=float(cellv.group(1)), std=float(cellv.group(2)),
                    )
                )

    frame = pd.DataFrame.from_records(records)
    frame["model"] = pd.Categorical(frame["model"], categories=ABLATIONS, ordered=True)
    frame["split"] = pd.Categorical(frame["split"], categories=SPLITS, ordered=True)
    frame["metric"] = pd.Categorical(frame["metric"], categories=METRICS, ordered=True)
    frame["dataset"] = pd.Categorical(frame["dataset"], categories=DATASETS, ordered=True)

    expected = len(DATASETS) * len(SPLITS) * len(ABLATIONS) * len(METRICS)
    if len(frame) != expected:
        raise ValueError(f"Expected {expected} ablation rows, parsed {len(frame)}")
    return frame.sort_values(["dataset", "split", "model", "metric"]).reset_index(drop=True)


def abl_cell(frame: pd.DataFrame, dataset: str, split: str, metric: str) -> pd.DataFrame:
    """One dataset/split/metric slice of the ablation table, indexed by ABLATIONS."""
    sub = frame[
        (frame.dataset == dataset) & (frame.split == split) & (frame.metric == metric)
    ].set_index("model")
    return sub.reindex(list(ABLATIONS))[["mean", "std"]]


# Significance marks on the benchmark panels: Madrigal vs the strongest baseline in each
# dataset x split x metric cell, two-sided Mann-Whitney U on the per-run values.
# Every model now ships a full protocol run set (5 seeds; 9 for split-by-drugs random), so all 24
# cells are testable. Madrigal leads 17 and trails 7; cells where a baseline leads are marked as
# such rather than given a p-value, since a "significant" mark there would read backwards.
SHOW_SIG_MARKS: bool = True

# Every model now ships per-run values, so this is empty and coverage IS uniform: all 9 models
# have 24 runs per dataset. Kept because callers import it, and because significance() still
# guards per cell (len >= 3 on both arms) rather than trusting this list.
NO_RUN_DATA: Tuple[str, ...] = ()

_RUN_SPLIT = {
    "split_by_drugs_targets": "targets", "split_by_drugs_atc": "atc",
    "split_by_drugs_random": "random", "split_by_pairs": "pairs",
}


def load_runs() -> pd.DataFrame:
    """Per-seed metrics: dataset, split, repeat, model, seed, metric, value.

    Reconciles with benchmark_perf.csv to 3 dp (mean and sample s.d., ddof=1) in
    215 of the 216 model x dataset-split x metric cells; the other (TWOSIDES,
    split-by-drugs (targets), CASTER, Fmax: mean 0.532505, printed 0.532) sits on
    a rounding boundary.
    """
    raw = pd.read_csv(RUNS_CSV)
    raw["split"] = raw["split"].map(_RUN_SPLIT)
    if raw["split"].isna().any():
        raise ValueError("Unrecognised split label in benchmark_perf_runs.csv")
    long = raw.melt(
        id_vars=["dataset", "split", "repeat", "model", "seed"],
        value_vars=["auprc", "auroc", "fmax"],
        var_name="metric", value_name="value",
    )
    long["metric"] = long["metric"].map({"auprc": "AUPRC", "auroc": "AUROC", "fmax": "Fmax"})
    return long


def significance(frame: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """Madrigal against the best-performing baseline, per dataset/split/metric.

    Two-sided Mann-Whitney U on the per-seed values. Note the resolution limit:
    with 5 runs per arm the smallest attainable two-sided p is 2/C(10,5)=0.0079,
    so p<0.005 cannot occur on any 5-run split however large the gap.

    Returns one row per panel with: best_baseline, ours, best, testable, p, mark.
    """
    from scipy.stats import mannwhitneyu

    rows = []
    for (dataset, split, metric), grp in frame.groupby(
        ["dataset", "split", "metric"], observed=True
    ):
        ours = float(grp.loc[grp.model == OURS, "mean"].iloc[0])
        base = grp[grp.model != OURS]
        top = base.loc[base["mean"].idxmax()]
        bname, bmean = str(top["model"]), float(top["mean"])

        sel = lambda m: runs[(runs.dataset == dataset) & (runs.split == split)
                             & (runs.metric == metric) & (runs.model == m)]["value"]
        a, b = sel(OURS), sel(bname)
        if bmean >= ours:
            # The best baseline is AHEAD of us on this cell. A two-sided test would still
            # come back significant, and stamping that mark next to our bar would read as
            # our win -- so make no claim. Direction is recorded in `baseline_leads` and
            # warned about at the call site; do NOT silently annotate this as significant.
            p = (float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
                 if len(a) >= 3 and len(b) >= 3 else float("nan"))
            mark, testable = "", False
        elif len(a) >= 3 and len(b) >= 3:
            p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
            mark, testable = _mark(p), True
        else:
            # Fewer than 3 per-run values on one arm. Every method in
            # benchmark_perf_runs.csv has 5 or 9 runs per cell, so this branch is
            # not reached with the released table; it is kept as a guard: nothing
            # can be tested, so make no claim either way.
            p, mark, testable = float("nan"), "n.s.", False

        rows.append(dict(dataset=dataset, split=split, metric=metric, ours=ours,
                         best_baseline=bname, best=bmean, n_ours=len(a), n_base=len(b),
                         p=p, mark=mark, testable=testable,
                         baseline_leads=bool(bmean >= ours)))
    out = pd.DataFrame(rows)
    out["split"] = pd.Categorical(out["split"], categories=SPLITS, ordered=True)
    out["dataset"] = pd.Categorical(out["dataset"], categories=DATASETS, ordered=True)
    out["metric"] = pd.Categorical(out["metric"], categories=METRICS, ordered=True)
    return out.sort_values(["dataset", "split", "metric"]).reset_index(drop=True)


def _mark(p: float) -> str:
    """`**` below 0.005, `*` below 0.05, the exact p below 0.2, otherwise `n.s.`

    NOTE the spec for this ladder was written as "< 0.005 -> **, < 0.5 -> *, otherwise < 0.2 -> the
    p value, > 0.2 -> n.s."; taken literally the `< 0.2` branch is unreachable because everything
    below 0.2 is also below 0.5. Read as `< 0.05` for the star, which is both the conventional
    threshold and the only reading under which all four branches fire.
    """
    if p < 0.005:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.2:
        return f"{p:.2f}"
    return "n.s."


# Ranks are computed on the mean of the per-run values at full precision. Two means count as equal, and share
# the better place, only if they agree to this many decimals. The per-run values carry at most six decimals, so
# twelve decimals removes floating-point noise and nothing else.
RANK_DECIMALS = 12


def unrounded_means(runs: "pd.DataFrame | None" = None) -> pd.Series:
    """Mean of the per-run values at full precision, per (dataset, split, model, metric).

    The grouping that produced benchmark_perf.csv: the mean over all runs of a model in a cell (5 runs, or 9 runs
    for split-by-drugs (random)). benchmark_perf.csv holds these means rounded to three decimals.
    """
    runs = load_runs() if runs is None else runs
    return runs.groupby(["dataset", "split", "model", "metric"], observed=True)["value"].mean()


def with_ranks(frame: pd.DataFrame, runs: "pd.DataFrame | None" = None) -> pd.DataFrame:
    """Add `mean_unrounded` and `rank` (1 = best) within each dataset/split/metric cell.

    `rank` is computed on `mean_unrounded`, the mean of the per-run values in benchmark_perf_runs.csv, not on the
    three-decimal `mean` of benchmark_perf.csv that the bars print. Two methods whose means differ after the third
    decimal are therefore ordered, although the bars print the same number for both. `mean` is not changed.
    Methods with equal unrounded means (see RANK_DECIMALS) share the better place (method="min"): two methods tied
    for first place both get rank 1 and the next method gets rank 3.
    """
    out = frame.copy()
    means = unrounded_means(runs)
    key = pd.MultiIndex.from_frame(out[["dataset", "split", "model", "metric"]].astype(str))
    out["mean_unrounded"] = means.reindex(key).to_numpy()
    if out["mean_unrounded"].isna().any():
        raise ValueError("benchmark_perf_runs.csv has no runs for some model x dataset x split x metric cell of benchmark_perf.csv")
    gap = float((out["mean_unrounded"] - out["mean"]).abs().max())
    if gap >= 0.001:
        raise ValueError(f"the per-run means differ from benchmark_perf.csv by up to {gap:.4f}; the two files do not belong together")
    out["_rank_key"] = out["mean_unrounded"].round(RANK_DECIMALS)
    out["rank"] = (
        out.groupby(["dataset", "split", "metric"], observed=True)["_rank_key"]
        .rank(ascending=False, method="min")
        .astype(int)
    )
    return out.drop(columns="_rank_key")


def rank_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Per model: mean rank, best rank, worst rank, and count of rank-1 cells."""
    ranked = with_ranks(frame)
    out = (
        ranked.groupby("model", observed=True)["rank"]
        .agg(mean_rank="mean", best_rank="min", worst_rank="max",
             n_first=lambda s: int((s == 1).sum()), n_cells="size")
        .reset_index()
    )
    return out.sort_values("mean_rank").reset_index(drop=True)


def margins(frame: pd.DataFrame) -> pd.DataFrame:
    """Madrigal minus the best baseline, per dataset/split/metric."""
    rows = []
    for (dataset, split, metric), grp in frame.groupby(
        ["dataset", "split", "metric"], observed=True
    ):
        ours = float(grp.loc[grp.model == OURS, "mean"].iloc[0])
        base = grp[grp.model != OURS]
        top = base.loc[base["mean"].idxmax()]
        rows.append(
            dict(
                dataset=dataset, split=split, metric=metric, ours=ours,
                best_baseline=float(top["mean"]),
                best_baseline_model=str(top["model"]),
                delta=ours - float(top["mean"]),
                mean_baseline=float(base["mean"].mean()),
                delta_vs_mean=ours - float(base["mean"].mean()),
            )
        )
    out = pd.DataFrame(rows)
    out["split"] = pd.Categorical(out["split"], categories=SPLITS, ordered=True)
    out["dataset"] = pd.Categorical(out["dataset"], categories=DATASETS, ordered=True)
    out["metric"] = pd.Categorical(out["metric"], categories=METRICS, ordered=True)
    return out.sort_values(["dataset", "split", "metric"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Axis geometry
# --------------------------------------------------------------------------- #
def axis_positions(group_gap: float = 0.28) -> Tuple[Dict[str, float], List[Tuple[str, float, float]]]:
    """x positions for every AXIS_ORDER slot plus the span of each labelled group.

    Returns (positions, spans) where spans is [(group_label, x_start, x_end), ...]
    covering the bar centres of that group's first and last member. The gap is
    deliberately tight - just enough to read as a break, not as a margin. Groups whose
    label is None (Madrigal) still get their slot and their leading gap but are
    omitted from spans, so bracket-drawing loops skip them automatically.
    """
    positions: Dict[str, float] = {}
    spans: List[Tuple[str, float, float]] = []
    x = 0.0
    for gi, (label, members) in enumerate(GROUPS):
        if gi:
            x += group_gap
        start = x
        for m in members:
            positions[m] = x
            x += 1.0
        if label is not None:
            spans.append((label, start, x - 1.0))
    return positions, spans


def dense_ticks(
    ax: plt.Axes, lo: float, hi: float, major: float = 0.1, minor: float = 0.025,
    axis: str = "y",
) -> None:
    """Denser, evenly spaced ticks with unlabelled minors in between."""
    majors = np.arange(np.floor(lo / major) * major, hi + major / 2, major)
    minors = np.arange(np.floor(lo / minor) * minor, hi + minor / 2, minor)
    majors = majors[(majors >= lo - 1e-9) & (majors <= hi + 1e-9)]
    minors = minors[(minors >= lo - 1e-9) & (minors <= hi + 1e-9)]
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_ticks(majors)
    target.set_ticks(minors, minor=True)
    # One decimal where the majors allow it: "0.4" is two thirds the width of
    # "0.40", which is what lets every major carry a label in a narrow panel.
    # The leading zero always stays.
    one_dp = all(abs(v * 10 - round(v * 10)) < 1e-9 for v in majors)
    fmt = "{:.1f}" if one_dp else "{:.2f}"
    target.set_ticklabels([fmt.format(v) for v in majors])
    ax.tick_params(axis=axis, which="minor", length=1.2, width=0.5)
    ax.tick_params(axis=axis, which="major", length=2.4, width=0.6)


def style_tick_labels(ax: plt.Axes, axis: str = "x") -> None:
    """Nothing is bolded; the accent fill is what marks Madrigal. Methods
    awaiting results are not dimmed either - the empty slot already says it."""
    labels = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
    for lab in labels:
        if lab.get_text() == OURS:
            lab.set_color(INK)


# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #
_ARIAL_READY = False


def _register_arial() -> None:
    """Register a local arial.ttf (see _find_arial) as the face these figures use.

    That file is a single regular weight, and nothing in these panels is set in
    bold - hierarchy comes from size and colour instead. So there is no bold
    companion to alias in, and matplotlib never has to substitute.
    """
    global _ARIAL_READY
    if _ARIAL_READY:
        return

    import matplotlib.font_manager as fm

    if ARIAL_TTF is None:
        import warnings
        warnings.warn(
            "arial.ttf not found (set MADRIGAL_ARIAL_TTF); drawing in the default sans-serif "
            "face. Numbers are unchanged; label layout may differ slightly from the paper.",
            stacklevel=2,
        )
        _ARIAL_READY = True
        return
    fm.fontManager.addfont(str(ARIAL_TTF))
    for cache in ("_findfont_cached", "findfont"):
        fn = getattr(fm.FontManager, cache, None)
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()
    _ARIAL_READY = True


def set_style(base_size: float = 7.0) -> None:
    """Nature-Communications defaults: Arial, hairline chrome, editable SVG text."""
    _register_arial()

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            # Arial alone. _register_arial() raises if the file is missing, so
            # a fallback list would only ever put another face's name into the
            # SVG without ever being used.
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": base_size,
            "axes.titlesize": base_size,
            "axes.labelsize": base_size,
            "xtick.labelsize": base_size - 0.5,
            "ytick.labelsize": base_size - 0.5,
            "legend.fontsize": base_size - 0.5,
            "axes.titleweight": "normal",
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.edgecolor": AXIS_RULE,
            "axes.linewidth": 0.6,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "grid.color": GRIDLINE,
            "grid.linewidth": 0.5,
            "grid.linestyle": "-",
            "legend.frameon": False,
            "legend.handlelength": 1.1,
            "legend.handletextpad": 0.5,
            "legend.columnspacing": 1.2,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def despine(ax: plt.Axes, left: bool = False, bottom: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if left:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    if bottom:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)


def group_legend(models_present: bool = True):
    """Three proxies: Madrigal, structure only, multimodal. No sentences."""
    from matplotlib.patches import Patch

    return [
        Patch(facecolor=ACCENT, edgecolor="none", label="Madrigal"),
        Patch(facecolor=GREY_LIGHT, edgecolor="none", label="Structure only"),
        Patch(facecolor=GREY_MID, edgecolor="none", label="Multimodal"),
    ]


def save(fig: plt.Figure, stem: str, dpi: int = 400) -> Tuple[Path, Path]:
    """Write both an editable SVG and a review PNG. Returns (svg, png)."""
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    svg = RENDER_DIR / f"{stem}.svg"
    png = RENDER_DIR / f"{stem}.png"
    fig.savefig(svg, format="svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {svg}")
    print(f"wrote {png}")
    return svg, png


if __name__ == "__main__":
    df = load_long()
    print("axis order:", AXIS_ORDER)
    print("pending (no bar):", PENDING)
    pos, spans = axis_positions()
    print("positions:", {k: round(v, 1) for k, v in pos.items()})
    print("group spans:", spans)
    print()
    print(rank_summary(df).to_string(index=False))
    print()
    print(cell(df, "DrugBank", "targets", "AUPRC").to_string())
