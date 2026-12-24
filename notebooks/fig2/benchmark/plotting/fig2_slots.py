"""The two Figure 2 panels built from the benchmark tables.

Figure 2 contains the split schematic in the upper left and the three
similarity / outcome panels along the bottom. Two slots hold the panels built here:

  fig2_panel_b             95 x 75 mm (S_W x S_H), the upper-right slot beside the
                           schematic. Rank counts of the nine methods on top; below
                           them Madrigal against its three ablated variants, one row
                           block per dataset, three metric columns, split-by-drugs
                           (targets). The caption names the split.

  fig2_panel_benchmark     ~179 x 80 mm, the full-width band across the middle.
                           Madrigal against every published baseline: one row
                           block per split (ATC, then targets), nine method
                           slots each, six columns of dataset x metric.

The wide grid used by the band is shared with the supplementary figures in
supp_figures.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402

from _common import (  # noqa: E402
    ABLATION_COLOR, ABLATIONS, AXIS_ORDER, AXIS_RULE, DATASETS, DATASET_TITLE,
    PENDING,
    GRIDLINE, INK, INK_SECONDARY, MAIN_XLIM, METRICS, MODEL_COLOR, OURS,
    RANK_REST, RANK_TOP3, SHOW_SIG_MARKS, SPLIT_TITLE, SURFACE, abl_cell,
    axis_positions, bar_runs, cell,
    load_ablation_runs, load_ablations, load_long, load_runs, save, set_style,
    significance, with_ranks,
)
from _panels import (  # noqa: E402
    SEED_FIG2, DotJitter, group_brackets, hbar_panel, simple_positions,
)

MAIN_SPLIT = "targets"

FS_TICK = 6.0
FS_VALUE = 5.0
FS_COL = 6.6
FS_HDR = 6.4
FS_BRACKET = 5.4
FS_B_HDR = FS_COL - 0.4    # one size for every heading in panel b:
                           # metric columns, dataset headers, rank title
MINOR = 0.025
PAD = 0.30                 # blank slots above the first bar and below the last;
                           # hbar_panel uses the same value for its y limits, so
                           # the tick row sits right under the last bar

FIG_W = 7.09               # 180 mm double column


# --------------------------------------------------------------------------- #
# Upper-right slot: rank summary stacked over the ablations.
#
# Change S_W / S_H to resize the slot; everything else is derived from them.
# --------------------------------------------------------------------------- #
S_W, S_H = 3.74, 2.95       # 95 x 75 mm, the block right of panel a. The row pitch
                            # of the rank block is derived so that the stack fills S_H.

A_LEFT = 0.78               # "Struc. only w/o CL" is the widest row label
A_COL_GAP = 0.14
A_HDR_METRIC = 0.14
A_HDR_BLOCK = 0.128
A_TICKS = 0.14   # the tick labels need ~0.09 in
A_BLOCK_GAP = 0.05
A_PITCH = 0.118

STACK_GAP = 0.06
R_LEFT = 0.78
R_HDR = 0.155
R_TICKS = 0.20
R_PAD = 0.32
R_BAR_H = 0.80         # of the row pitch; nine rows share the block
R_GUTTER = 1.17        # x range as a multiple of 24 - the rest is the label column


def _ablation_height():
    """Total vertical extent _ablation_block consumes, in inches.

    One metric header, then per dataset a block header plus the bars, with a gap between datasets
    and the tick row underneath. The rank block is drawn first and uses this height to leave room
    beneath it.
    """
    positions = simple_positions(list(ABLATIONS))
    block_h = ((max(positions.values()) - min(positions.values())) + 2 * PAD) * A_PITCH
    n = len(DATASETS)
    return (A_HDR_METRIC + n * (A_HDR_BLOCK + block_h)
            + (n - 1) * A_BLOCK_GAP + A_TICKS)


def _ablation_block(fig, frame, split, xlim, fx, fy, top, left, right, runs=None, jitter=None):
    """Rows = dataset blocks of four variants, columns = metric. Returns bottom y.

    With `runs` (per-run frame of the ablations) and `jitter` (a DotJitter) every bar also shows one dot per run.
    """
    order = list(ABLATIONS)
    positions = simple_positions(order)
    block_h = ((max(positions.values()) - min(positions.values())) + 2 * PAD) * A_PITCH
    col_w = (right - left - (len(METRICS) - 1) * A_COL_GAP) / len(METRICS)

    y = top - A_HDR_METRIC
    for mi, metric in enumerate(METRICS):
        x0 = left + mi * (col_w + A_COL_GAP)
        fig.text(fx(x0 + col_w / 2), fy(y + 0.026), metric, ha="center",
                 va="bottom", fontsize=FS_B_HDR, color=INK)

    for bi, dataset in enumerate(DATASETS):
        y -= A_HDR_BLOCK
        fig.text(fx(left), fy(y + 0.022), DATASET_TITLE[dataset], ha="left",
                 va="bottom", fontsize=FS_B_HDR, color=INK)
        y0 = y - block_h
        for mi, metric in enumerate(METRICS):
            x0 = left + mi * (col_w + A_COL_GAP)
            ax = fig.add_axes([fx(x0), fy(y0), fx(col_w), fy(block_h)])
            hbar_panel(
                ax, abl_cell(frame, dataset, split, metric), positions,
                ABLATION_COLOR, xlim, order=order, value_fs=FS_VALUE,
                tick_fs=FS_TICK - 0.3, minor=MINOR, pad_slots=PAD,
                show_ytick_labels=(mi == 0),
                show_xtick_labels=(bi == len(DATASETS) - 1),
                runs=None if runs is None else bar_runs(runs, dataset, split, metric, order),
                jitter=jitter,
            )
        y = y0 - A_BLOCK_GAP
    return y + A_BLOCK_GAP - A_TICKS


def _keep_clear_of(fig, left_text, right_text, gap_in: float = 0.02) -> None:
    """Shrink `left_text` until it ends `gap_in` inches before `right_text` begins.

    With Arial, the face of the published figure, the two texts clear each other. With a wider
    fallback face the panel title would otherwise run into the "Rank-1 count" column label.
    """
    renderer = fig.canvas.get_renderer()
    gap = gap_in * fig.dpi
    size = left_text.get_fontsize()
    for _ in range(30):
        if left_text.get_window_extent(renderer).x1 <= right_text.get_window_extent(renderer).x0 - gap:
            return
        size *= 0.97
        left_text.set_fontsize(size)


def _rank_block(fig, ranked, fx, fy, top, bottom, left, right):
    """How the 24 dataset x split x metric conditions distribute over ranks.

    The ranks come from with_ranks, which uses the means of the per-run values at full precision; two methods
    that print the same value are ordered by their unrounded means.

    Ranks 1-3 are shown individually and take the three darkest steps; 4th place and below share a single
    flat tone. Rows are ordered by rank-1 count, the quantity the adjacent column reports.
    """
    max_rank = int(ranked["rank"].max())
    counts = (ranked.pivot_table(index="model", columns="rank", values="mean",
                                 aggfunc="size", observed=True)
              .reindex(columns=range(1, max_rank + 1)).fillna(0))
    # Order lexicographically on the whole rank vector: most rank-1s first, ties broken by
    # rank-2s, then rank-3s, and so on down.
    ranked_order = sorted(counts.index,
                          key=lambda m: tuple(-counts.loc[m, r] for r in range(1, max_rank + 1)))
    counts = counts.loc[ranked_order]
    n = int(counts.iloc[0].sum())
    # Methods in PENDING keep a row below the ranked ones.
    order = ranked_order + list(PENDING)

    span = (len(order) - 1) + 2 * R_PAD
    block_h = max(top - R_HDR - R_TICKS - bottom, 0.35)   # fill what is left
    y0 = top - R_HDR - block_h
    title = fig.text(fx(left), fy(top - R_HDR + 0.024),
                     "Model ranking counts across 24 dataset \u00d7 split \u00d7 metric",
                     ha="left", va="bottom", fontsize=FS_B_HDR, color=INK)

    ax = fig.add_axes([fx(left), fy(y0), fx(right - left), fy(block_h)])
    ax.set_axisbelow(True)
    # Each rank is labelled once, in the topmost row whose segment is wide enough to hold the
    # text, so the numerals form an inline legend read top to bottom.
    labelled: set = set()
    for yi, model in enumerate(order):
        if model not in counts.index:
            continue
        leftx = 0.0
        # ranks 1, 2, 3 drawn separately; 4th and below pooled into one segment
        segs = [(str(r), counts.loc[model, r], RANK_TOP3[r - 1]) for r in (1, 2, 3)]
        rest = sum(counts.loc[model, r] for r in range(4, max_rank + 1))
        segs.append((f"4-{max_rank}", rest, RANK_REST))
        for label, w, colour in segs:
            if w <= 0:
                continue
            ax.barh(yi, w, height=R_BAR_H, left=leftx, color=colour,
                    edgecolor=SURFACE, linewidth=0.4, zorder=2)
            if label not in labelled and w >= 2.5:
                ax.text(leftx + w / 2, yi, label, ha="center", va="center",
                        fontsize=5.0, color=SURFACE if colour in RANK_TOP3[:2] else INK,
                        zorder=4)
                labelled.add(label)
            leftx += w
        ax.text(n * R_GUTTER, yi, f"{int(counts.loc[model, 1])}/{n}", ha="right",
                va="center", fontsize=5.2,
                color=INK if model == OURS else INK_SECONDARY)
    column_label = ax.text(n * R_GUTTER, -R_PAD - 0.30, "Rank-1 count", ha="right", va="bottom",
                           fontsize=FS_B_HDR, color=INK_SECONDARY, clip_on=False)

    ax.set_xlim(0, n * R_GUTTER)
    ax.set_ylim(len(order) - 1 + R_PAD, -R_PAD)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=FS_TICK - 0.5)
    ax.tick_params(axis="y", length=0, pad=2.0)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xticklabels(["0", "6", "12", "18", "24"], fontsize=FS_TICK - 1.0)
    ax.tick_params(axis="x", pad=1.5)
    ax.xaxis.grid(True, which="major", color=GRIDLINE, linewidth=0.45, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_bounds(0, n)
    ax.spines["bottom"].set_color(AXIS_RULE)
    # After the limits are set: the column label sits in data coordinates.
    _keep_clear_of(fig, title, column_label)
    return y0 - R_TICKS


def build_panel_b(split=MAIN_SPLIT, xlim=MAIN_XLIM, stem="fig2_panel_b", dots=None) -> None:
    """The upper-right slot: rank summary on top, ablations underneath.

    `dots` is a DotJitter: the ablation bars (Fig. 2c) then also show one dot per training run.
    """
    frame = load_ablations()
    ranked = with_ranks(load_long())   # ranks on the unrounded means of benchmark_perf_runs.csv; the bars print benchmark_perf.csv
    runs = load_ablation_runs() if dots is not None else None

    fig = plt.figure(figsize=(S_W, S_H))
    fx, fy = lambda v: v / S_W, lambda v: v / S_H
    right = S_W - 0.10

    # Rank summary on top, ablations underneath. The ablation block sizes itself, so reserve its
    # height at the bottom of the figure and give the rank block everything above it.
    abl_top = 0.04 + _ablation_height()
    _rank_block(fig, ranked, fx, fy, S_H - 0.04, abl_top + STACK_GAP, R_LEFT, right)
    _ablation_block(fig, frame, split, xlim, fx, fy, abl_top, A_LEFT, right, runs=runs, jitter=dots)

    print(f"{stem:<32} {S_W * 25.4:.0f} x {S_H * 25.4:.0f} mm")
    save(fig, stem)


# --------------------------------------------------------------------------- #
# Wide grid: rows = split blocks, columns = dataset x metric.
# Used by the benchmark band and by the supplementary ablation figure.
# --------------------------------------------------------------------------- #
G_LEFT, G_RIGHT = 0.87, 6.99
G_COL_GAP = 0.20           # wide enough for a column's last tick label, the
                           # next column's first, and a significance mark
G_DS_GAP = 0.30            # gap between the two dataset groups
G_HDR_DS = 0.165
G_HDR_METRIC = 0.145
G_TICKS = 0.21
G_BLOCK_GAP = 0.17
G_HDR_BLOCK = 0.125        # horizontal split header, used when a block is short
G_PITCH = 0.142
X_SPLIT_LABEL = 0.085   # rotated split name, left of the method tick labels

# A rotated split title needs about this much block height to sit inside.
ROTATED_LABEL_MIN_H = 1.05


def _grid(table_fn, order, positions, colors, splits, xlim, stem, *,
          spans=None, left=G_LEFT, right=G_RIGHT, pitch=G_PITCH, marks=None,
          runs_fn=None, jitter=None) -> None:
    """One figure of split blocks x (dataset x metric) columns of horizontal bars.

    With `runs_fn` (cell -> per-run values by method, as table_fn gives means) and `jitter` (a DotJitter)
    every bar also shows one dot per run. The panels are drawn in the order splits, then datasets, then metrics.
    """
    block_h = ((max(positions.values()) - min(positions.values())) + 2 * PAD) * pitch
    rotate_split = block_h >= ROTATED_LABEL_MIN_H

    n_col = len(DATASETS) * len(METRICS)
    gaps = (len(METRICS) - 1) * G_COL_GAP * len(DATASETS) + G_DS_GAP
    col_w = (right - left - gaps) / n_col
    hdr_block = 0.0 if rotate_split else G_HDR_BLOCK
    fig_h = (0.05 + G_HDR_DS + G_HDR_METRIC
             + len(splits) * (hdr_block + block_h)
             + (len(splits) - 1) * G_BLOCK_GAP + G_TICKS)

    fig = plt.figure(figsize=(FIG_W, fig_h))
    fx, fy = lambda v: v / FIG_W, lambda v: v / fig_h

    def col_x(di, mi):
        return (left
                + di * (len(METRICS) * col_w + (len(METRICS) - 1) * G_COL_GAP + G_DS_GAP)
                + mi * (col_w + G_COL_GAP))

    y = fig_h - 0.05 - G_HDR_DS - G_HDR_METRIC
    for di in range(len(DATASETS)):
        for mi, metric in enumerate(METRICS):
            fig.text(fx(col_x(di, mi) + col_w / 2), fy(y + 0.030), metric,
                     ha="center", va="bottom", fontsize=FS_COL, color=INK)

    for bi, split in enumerate(splits):
        if not rotate_split:
            y -= hdr_block
            fig.text(fx(left), fy(y + 0.024), SPLIT_TITLE[split], ha="left",
                     va="bottom", fontsize=FS_HDR - 0.4, color=INK)
        y0 = y - block_h
        for di, dataset in enumerate(DATASETS):
            for mi, metric in enumerate(METRICS):
                ax = fig.add_axes([fx(col_x(di, mi)), fy(y0), fx(col_w), fy(block_h)])
                # marks maps the cell to (mark, strongest baseline) so the panel
                # can bracket the Madrigal bar against that baseline's bar.
                mark_txt, mark_vs = (marks or {}).get((dataset, split, metric),
                                                      (None, None))
                hbar_panel(
                    ax, table_fn(dataset, split, metric), positions, colors, xlim,
                    order=order, value_fs=FS_VALUE, tick_fs=FS_TICK, minor=MINOR,
                    pad_slots=PAD,
                    show_ytick_labels=(di == 0 and mi == 0),
                    show_xtick_labels=(bi == len(splits) - 1),
                    annotation=mark_txt,
                    annotate_row=OURS,
                    annotate_row2=mark_vs,
                    runs=None if runs_fn is None else runs_fn(dataset, split, metric),
                    jitter=jitter,
                )
                if di == 0 and mi == 0:
                    if spans:
                        group_brackets(ax, spans, fontsize=FS_BRACKET)
                    if rotate_split:
                        fig.text(fx(X_SPLIT_LABEL), fy(y0 + block_h / 2),
                                 SPLIT_TITLE[split], rotation=90, ha="left",
                                 va="center", fontsize=FS_HDR + 0.6, color=INK)
        y = y0 - G_BLOCK_GAP

    hdr_y = fy(fig_h - 0.05 - G_HDR_DS * 0.62)
    for di, dataset in enumerate(DATASETS):
        lo, hi = col_x(di, 0), col_x(di, len(METRICS) - 1) + col_w
        fig.lines.append(plt.Line2D([fx(lo), fx(hi)], [hdr_y - 0.006, hdr_y - 0.006],
                                    transform=fig.transFigure, color=AXIS_RULE,
                                    linewidth=0.6))
        fig.text(fx((lo + hi) / 2), hdr_y, DATASET_TITLE[dataset], ha="center",
                 va="bottom", fontsize=FS_HDR + 0.8, color=INK)

    print(f"{stem:<32} {FIG_W * 25.4:.0f} x {fig_h * 25.4:.0f} mm  col {col_w * 25.4:.1f} mm")
    save(fig, stem)


def build_benchmark(splits=("atc", "targets"), xlim=MAIN_XLIM,
                    stem="fig2_panel_benchmark", right=G_RIGHT, dots=None) -> None:
    """The benchmark band. `dots` is a DotJitter: every bar then also shows one dot per training run."""
    frame = load_long()
    positions, spans = axis_positions()
    runs = load_runs()
    sig = significance(frame, runs)
    marks = {(r.dataset, r.split, r.metric): (r.mark, r.best_baseline)
             for r in sig.itertuples()}
    for r in sig[sig.split.isin(splits)].itertuples():
        flag = ("  << baseline leads" if getattr(r, "baseline_leads", False)
                else ("" if r.testable else "  << NOT TESTABLE (baseline has no per-run values)"))
        print(f"  {r.dataset:<9}{r.split:<8}{r.metric:<6} vs {r.best_baseline:<9}"
              f" p={r.p if r.p == r.p else float('nan'):.4g}  -> {r.mark or 'n/a'}{flag}")
    _grid(lambda d, s, m: cell(frame, d, s, m), list(AXIS_ORDER), positions,
          MODEL_COLOR, splits, xlim, stem, spans=spans, right=right,
          marks=marks if SHOW_SIG_MARKS else None,
          runs_fn=None if dots is None else (lambda d, s, m: bar_runs(runs, d, s, m, AXIS_ORDER)),
          jitter=dots)


def build_ablation_grid(splits, xlim, stem, right=G_RIGHT, dots=None) -> None:
    """Ablations in the wide grid, for the supplement.

    Six dataset x metric columns, so each bar is about half as long as in a
    three-column grid. `dots` is a DotJitter: every bar then also shows one dot
    per training run.
    """
    frame = load_ablations()
    order = list(ABLATIONS)
    runs = load_ablation_runs() if dots is not None else None
    _grid(lambda d, s, m: abl_cell(frame, d, s, m), order, simple_positions(order),
          ABLATION_COLOR, splits, xlim, stem, right=right,
          runs_fn=None if dots is None else (lambda d, s, m: bar_runs(runs, d, s, m, order)),
          jitter=dots)


def main() -> None:
    set_style(7.0)
    # One jitter stream for Fig. 2c and 2d, drawn in the order 2c, then 2d.
    dots = DotJitter(SEED_FIG2)
    build_panel_b(dots=dots)
    build_benchmark(dots=dots)


if __name__ == "__main__":
    main()
