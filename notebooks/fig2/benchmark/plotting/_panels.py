"""Reusable horizontal-bar panel used by the Fig. 2 composite and its supplements.

One drawing routine, so the main figure and the supplementary figures cannot
drift apart. The conventions it enforces:

* Horizontal bars starting at the axis floor (0.40), not zero.
* The exact mean printed to three decimals in WHITE inside its own bar,
  right-aligned just short of the bar end. Where a bar is too short to hold the
  string the number moves outside, past the error bar, and switches to dark ink
  because it is then sitting on the page rather than on a fill.
* A **one-sided** error bar, drawn from the bar end outward over +1 s.d. only.
  Keeping it entirely outside the bar is what stops it colliding with the
  printed number.
* Methods with no results draw nothing at all and keep an ordinary tick label.
"""

from __future__ import annotations

from typing import Dict, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import pandas as pd

from _common import (
    AXIS_RULE, GRIDLINE, INK, INK_SECONDARY, OURS, SURFACE, dense_ticks,
)

# A bar must be at least this many axis-fractions longer than the printed string
# for the number to sit inside it comfortably.
INSIDE_MARGIN_FRAC = 0.055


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
) -> None:
    """Draw one dataset x split x metric panel of horizontal bars.

    `table` is indexed by method name with `mean` and `std` columns; NaN rows
    are methods whose results are not in yet and are skipped.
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
        if pd.isna(mean):                      # results not in yet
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

        if not show_value_labels:
            continue

        label = f"{mean:.3f}"
        need = _text_width_frac(ax, label, value_fs) * (hi - lo)
        if (mean - lo) > need + 2 * pad_frac:
            # Inside the bar: white. Every fill in the palette clears 3:1
            # against white text, which is the constraint that set the greys.
            ax.text(mean - pad_frac, y, label, ha="right", va="center",
                    fontsize=value_fs, color=SURFACE, zorder=5)
        else:
            ax.text(mean + std + 1.8 * pad_frac, y, label, ha="left", va="center",
                    fontsize=value_fs, color=INK_SECONDARY, zorder=5)

    # Significance annotation: the conventional p-value bracket, rotated for
    # horizontal bars. The mark itself is set vertically (rotation=90) so it needs
    # only a hairline of horizontal room beside the bracket. rotation=-90 reads
    # top-to-bottom; the offset keeps the glyphs clear of the connector line. A vertical connector spans our row and the strongest
    # baseline's row, with short ticks turning back toward each bar, and the mark
    # set at the midpoint. clip_on=False lets it run into the inter-column gutter
    # on the panels where the bar nearly fills the axis, rather than shortening
    # every bar to reserve a lane that only two panels need.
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

    The tick marks stay dense; only the numbers thin out. Which labels survive
    depends on the panel width, so it is measured rather than hard-coded - the
    same routine serves a 0.40-0.90 axis in the main figure and a wider
    0.40-1.00 axis in the supplements.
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
        # A caller-fixed stride keeps every panel in a figure labelled the same
        # way; adaptive thinning alone would label wide panels more densely
        # than narrow ones, which reads as a mistake.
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

    The offset is measured from the rendered tick labels rather than assumed,
    so the bracket never lands on top of a method name however wide the labels
    or however narrow the panel.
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
