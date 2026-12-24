"""Reusable horizontal-bar panel used by the Fig. 2 composite and its supplements.

One drawing routine for the main figure and the supplementary figures. The
conventions it enforces:

* Horizontal bars starting at the axis floor (0.40).
* The exact mean printed to three decimals in white inside its own bar,
  right-aligned just short of the bar end. Where a bar is too short to hold the
  string the number moves outside, past the error bar, and switches to dark ink
  because it then sits on the page background.
* A **one-sided** error bar, drawn from the bar end outward over +1 s.d. only.
  Keeping it entirely outside the bar is what stops it colliding with the
  printed number.
* Methods without results draw no bar and keep their tick label.
* Optionally one dot per training run on every bar (`runs`), above the bar and its
  error bar and below the printed number, with a seeded vertical jitter (`DotJitter`).
"""

from __future__ import annotations

from typing import Dict, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import (
    AXIS_RULE, GRIDLINE, INK, INK_SECONDARY, OURS, SURFACE, dense_ticks,
)

# A bar must be at least this many axis-fractions longer than the printed string
# for the number to sit inside it comfortably.
INSIDE_MARGIN_FRAC = 0.055

# Dots, one per training run, drawn when a caller passes `runs` to hbar_panel.
DOT_DIAMETER_PT = 1.6       # diameter in points
DOT_FILL = "#1a1a1a"        # fill of the dots
DOT_EDGE_COLOR = "white"    # edge colour of the dots
DOT_EDGE_WIDTH_PT = 0.3     # edge width in points
JITTER_FRACTION = 0.25      # vertical jitter: uniform within +- this fraction of the bar thickness
SEED_FIG2 = 20261223        # seed of the jitter of Fig. 2c and 2d (one stream: 2c, then 2d)
SEED_SUPP = 150             # seed of the jitter of Supplementary Fig. S3 (one stream: a, then b)
Z_DOTS = 4.5                # drawing order inside a panel: bar 2, error bar 4, dots 4.5, value labels 5, brackets and marks 6


class DotJitter:
    """Seeded vertical offsets of the dots, drawn from one stream.

    A figure takes the offsets of all its dots from one stream, one block of draws per bar, panel after panel.
    Fig. 2c and 2d share the stream of SEED_FIG2 (2c first); Supplementary Fig. S3 a and b share the stream of
    SEED_SUPP (a first). Pass one DotJitter to the builders in that order. Inside a panel the bars follow `order`
    and inside a bar the runs follow `_common.bar_runs`. An offset is a fraction of the bar thickness, uniform in
    +-JITTER_FRACTION, positive upward on the page.
    """

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def draw(self, n: int) -> np.ndarray:
        """Offsets of the n runs of the next bar."""
        return self._rng.uniform(-JITTER_FRACTION, JITTER_FRACTION, size=n)


def _draw_dots(ax: plt.Axes, y: float, bar_h: float, values: Sequence[float],
               jitter: DotJitter | None, method: str) -> None:
    """One dot per run at x = the run's value and y = the bar centre plus that run's jitter."""
    if jitter is None:
        raise ValueError("dots need a seeded jitter: pass jitter=DotJitter(seed) together with runs")
    values = np.asarray(values, dtype=float)
    up = jitter.draw(len(values))          # fractions of the bar thickness, positive upward on the page
    # The y axis of a panel is inverted (first bar on top), so an upward offset is a smaller y.
    # The label of the collection names the bar that its dots belong to.
    ax.scatter(values, y - up * bar_h, s=DOT_DIAMETER_PT ** 2, marker="o", facecolors=DOT_FILL,
               edgecolors=DOT_EDGE_COLOR, linewidths=DOT_EDGE_WIDTH_PT, zorder=Z_DOTS,
               clip_on=False, label=method)


def _text_width_frac(ax: plt.Axes, text: str, fontsize: float) -> float:
    """Rendered width of `text`, as a fraction of the axes width."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    t = ax.text(0, 0, text, fontsize=fontsize, alpha=0.0)
    bb = t.get_window_extent(renderer)
    t.remove()
    return bb.width / max(ax.get_window_extent(renderer).width, 1.0)


def hbar_panel(
    ax: plt.Axes,
    table: pd.DataFrame,
    positions: Mapping[str, float],
    colors: Mapping[str, str],
    xlim: Tuple[float, float],
    *,
    order: Sequence[str],
    bar_h: float = 0.66,
    pad_slots: float = 0.30,
    value_fs: float = 5.0,
    tick_fs: float = 6.0,
    show_value_labels: bool = True,
    show_ytick_labels: bool = True,
    show_xtick_labels: bool = True,
    annotation: str | None = None,
    annotate_row: str | None = None,
    annotate_row2: str | None = None,
    trim_last_xtick: bool = False,
    label_stride: int | None = None,
    major: float = 0.1,
    minor: float = 0.025,
    runs: Mapping[str, Sequence[float]] | None = None,
    jitter: DotJitter | None = None,
) -> None:
    """Draw one dataset x split x metric panel of horizontal bars.

    `table` is indexed by method name with `mean` and `std` columns; NaN rows
    are methods without results and are skipped.

    `runs` maps a method name to the per-run values of its bar (`_common.bar_runs`).
    When it is given, one dot per run is drawn at x = the value and y = the bar centre
    plus the offset that `jitter` (a DotJitter) draws for that run. Without `runs`
    no dot is drawn.
    """
    lo, hi = xlim
    ax.set_axisbelow(True)

    ax.set_xlim(lo, hi)
    dense_ticks(ax, lo, hi, major=major, minor=minor, axis="x")
    ax.xaxis.grid(True, which="major", color=GRIDLINE, linewidth=0.45, zorder=0)
    ax.xaxis.grid(False, which="minor")
    ax.yaxis.grid(False)

    ys = [positions[m] for m in order]
    # Padding must match what the caller used to size the block in inches,
    # otherwise the drawn rows compress and the gap to the tick row grows.
    ax.set_ylim(max(ys) + pad_slots, min(ys) - pad_slots)  # inverted: first on top
    ax.set_yticks(ys)
    ax.set_yticklabels(list(order) if show_ytick_labels else [""] * len(order),
                       fontsize=tick_fs)
    ax.tick_params(axis="y", length=0, pad=2.0)
    ax.tick_params(axis="x", labelsize=tick_fs - 0.5, pad=1.5,
                   labelbottom=show_xtick_labels)
    if show_xtick_labels:
        _thin_xticklabels(ax, drop_last=trim_last_xtick, stride=label_stride)

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS_RULE)

    # The renderer is needed to measure the value strings, so force a draw once.
    ax.figure.canvas.draw()
    pad_frac = 0.020 * (hi - lo)

    for method in order:
        if method not in table.index:
            continue
        mean = table.at[method, "mean"]
        if pd.isna(mean):                      # no results
            continue
        std = float(table.at[method, "std"])
        y = positions[method]
        ax.barh(
            y, mean - lo, height=bar_h, left=lo,
            color=colors[method], edgecolor="none", zorder=2,
        )

        # One-sided error bar: bar end -> +1 s.d., entirely outside the bar.
        if std > 0:
            ax.plot([mean, mean + std], [y, y], color=INK_SECONDARY,
                    linewidth=0.5, solid_capstyle="butt", zorder=4)
            ax.plot([mean + std, mean + std], [y - bar_h * 0.30, y + bar_h * 0.30],
                    color=INK_SECONDARY, linewidth=0.5, zorder=4)

        # One dot per training run, above the bar (zorder 2) and its error bar (4)
        # and below the printed value (5), so that the number stays readable.
        if runs is not None and method in runs:
            _draw_dots(ax, y, bar_h, runs[method], jitter, method)

        if not show_value_labels:
            continue

        label = f"{mean:.3f}"
        need = _text_width_frac(ax, label, value_fs) * (hi - lo)
        if (mean - lo) > need + 2 * pad_frac:
            # Inside the bar: white. Every fill in the palette has >= 3:1
            # contrast with white text.
            ax.text(mean - pad_frac, y, label, ha="right", va="center",
                    fontsize=value_fs, color=SURFACE, zorder=5)
        else:
            ax.text(mean + std + 1.8 * pad_frac, y, label, ha="left", va="center",
                    fontsize=value_fs, color=INK_SECONDARY, zorder=5)

    # Significance annotation: a p-value bracket rotated for horizontal bars. A vertical
    # connector spans the Madrigal row and the strongest baseline's row, with short ticks
    # turning back toward each bar; the mark, rotated by -90 degrees, sits at the midpoint.
    # clip_on=False lets the annotation run into the gutter between columns on panels
    # where a bar nearly fills the axis.
    if annotation and annotate_row and annotate_row in positions:
        def _bar_end(method: str) -> float | None:
            if method not in positions or method not in table.index:
                return None
            m = table.at[method, "mean"]
            if pd.isna(m):
                return None
            return float(m) + float(table.at[method, "std"])

        pair = [r for r in (annotate_row, annotate_row2)
                if r and _bar_end(r) is not None]
        x = max(_bar_end(r) for r in pair) if pair else lo

        if len(pair) == 2 and annotate_row2 != annotate_row:
            x += 1.6 * pad_frac
            y_a, y_b = positions[pair[0]], positions[pair[1]]
            tick = 0.5 * pad_frac                     # tick length, data units
            ax.plot([x, x], [y_a, y_b], color=INK_SECONDARY, linewidth=0.5,
                    solid_capstyle="butt", zorder=6, clip_on=False)
            for y in (y_a, y_b):
                ax.plot([x - tick, x], [y, y], color=INK_SECONDARY,
                        linewidth=0.5, solid_capstyle="butt", zorder=6,
                        clip_on=False)
            ax.text(x + 3.0 * pad_frac, 0.5 * (y_a + y_b), annotation,
                    ha="center", va="center", rotation=-90, rotation_mode="anchor",
                    fontsize=value_fs, color=INK, zorder=6, clip_on=False)
        else:
            # No comparator row to bracket against: fall back to a bare mark.
            ax.text(x + 3.6 * pad_frac, positions[annotate_row], annotation,
                    ha="center", va="center", rotation=-90, rotation_mode="anchor",
                    fontsize=value_fs, color=INK, zorder=6, clip_on=False)


def _thin_xticklabels(ax: plt.Axes, *, min_gap_in: float = 0.035,
                      drop_last: bool = False, stride: int | None = None) -> None:
    """Blank out major tick labels that would touch their neighbour.

    The tick marks are kept and the labels are thinned. Which labels survive
    depends on the panel width and is measured; the same routine serves the
    0.40-0.90 axis of the main figure and the 0.40-1.00 axis of the supplements.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    labels = list(ax.get_xticklabels())
    if not labels:
        return
    texts = [t.get_text() for t in labels]
    boxes = [t.get_window_extent(renderer) for t in labels]
    min_gap_px = min_gap_in * fig.dpi

    keep = [False] * len(labels)
    if stride:
        # A fixed stride labels every panel of a figure in the same way.
        for i in range(0, len(labels), stride):
            keep[i] = bool(texts[i])
    else:
        last_right = None
        for i, (bb, txt) in enumerate(zip(boxes, texts)):
            if not txt:
                continue
            if last_right is None or bb.x0 - last_right >= min_gap_px:
                keep[i] = True
                last_right = bb.x1
    if drop_last:
        for i in range(len(keep) - 1, -1, -1):
            if keep[i]:
                keep[i] = False
                break
    ax.set_xticklabels([t if k else "" for t, k in zip(texts, keep)])


def group_brackets(ax: plt.Axes, spans, *, gap_in: float = 0.05,
                   label_gap_in: float = 0.035, fontsize: float = 5.4) -> None:
    """Vertical bracket + rotated label, placed left of the y tick labels.

    The offset is measured from the rendered tick labels, so the bracket stays
    clear of the method names.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    labels = [t for t in ax.get_yticklabels() if t.get_text()]
    ax_box = ax.get_window_extent(renderer)
    left_px = min((t.get_window_extent(renderer).x0 for t in labels),
                  default=ax_box.x0)

    px_per_in = fig.dpi
    to_frac = lambda px: (px - ax_box.x0) / max(ax_box.width, 1.0)
    x_rule = to_frac(left_px - gap_in * px_per_in)
    x_text = to_frac(left_px - (gap_in + label_gap_in) * px_per_in)
    tick_w = 0.008 * (ax_box.height / max(ax_box.width, 1.0)) * 4

    trans = ax.get_yaxis_transform()          # x in axes fraction, y in data
    for label, y0, y1 in spans:
        top, bottom = y0 - 0.34, y1 + 0.34
        ax.plot([x_rule, x_rule], [top, bottom], transform=trans, clip_on=False,
                color=INK_SECONDARY, linewidth=0.6, zorder=6)
        for edge in (top, bottom):
            ax.plot([x_rule, x_rule + tick_w], [edge, edge], transform=trans,
                    clip_on=False, color=INK_SECONDARY, linewidth=0.6, zorder=6)
        ax.text(x_text, 0.5 * (top + bottom), label, transform=trans,
                clip_on=False, rotation=90, ha="center", va="center",
                fontsize=fontsize, color=INK_SECONDARY, zorder=6)


def simple_positions(order: Sequence[str]) -> Dict[str, float]:
    """Evenly spaced slots, no group gaps (used by the ablation panels)."""
    return {m: float(i) for i, m in enumerate(order)}
