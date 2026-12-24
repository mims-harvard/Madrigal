#!/usr/bin/env python
"""Fig. 2f of the Madrigal paper (mean test AUPRC by similarity to the training drugs, with 95 % intervals), drawn from the Source Data.

    python fig2f_interval_panel.py --source-data-dir SOURCE_DATA_DIR --out-dir OUT_DIR

Sheet Fig2f.csv, columns read: target_similarity_group (similarity bin of the test drug), test_auprc (one value per test drug).
Drawn per bin: the mean of test_auprc (marker, joined to its neighbours by a line) and the 95 % interval of the mean (error bar with caps).
The interval is the percentile interval of the bootstrap distribution of the mean: 1000 resamples of the bin with replacement, the generator
numpy.random.default_rng(0) restarted for each bin, 2.5th and 97.5th percentile (the computation of
seaborn.pointplot(errorbar=("ci", 95), n_boot=1000, seed=0)). The sheet columns interval_95CI_low and interval_95CI_high hold the same values.

Writes OUT_DIR/fig2f.pdf, .svg, .png (300 dpi) and fig2f.csv with the drawn values of each bin:
group, n, mean, error_bar_low, error_bar_high. An existing output file stops the run.

Axes 126.02 x 62.60 points, y range 0.55 to 0.91, one category per bin (marker spacing 25.20 points).
Axes, tick marks, tick labels and axis labels are drawn.

Fonts: Arial when the environment variable MADRIGAL_ARIAL_TTF points to a copy of arial.ttf, otherwise the default sans-serif face.
Software versions: Python 3.8, numpy 1.24, pandas 2.0, matplotlib 3.6.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ---- sizes (points), colours, ranges -----------------------------------------------------------------------------------
INK = "#262626"                      # line, markers, error bars, axes and text
LINE_WIDTH = 1.0                     # line, error bars, axes, tick marks, marker edge
MARKER_RADIUS = 1.019                # marker radius in points
CAP_HALF_WIDTH = 0.1                 # error bar cap, half width in category widths
AXES_SIZE = (126.02, 62.604)         # axes rectangle, width x height
YLIM = (0.55, 0.91)
YTICKS = [0.6, 0.7, 0.8, 0.9]
BINS = ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]
FONT_SIZE = 6.61                     # tick labels
LABEL_SIZE = 7.225                   # axis labels
TICK_LENGTH = 1.807
PADS = dict(xtick=1.05, ytick=1.3, xlabel=1.63, ylabel=1.51)    # distances of tick labels and axis labels from the axes
N_BOOT, SEED = 1000, 0


# ---- statistics ---------------------------------------------------------------------------------------------------------
def interval_95(values):
    """Percentile interval of the bootstrap distribution of the mean (the generator restarts for every bin)."""
    rng = np.random.default_rng(SEED)
    n = len(values)
    means = np.array([values[rng.integers(0, n, n, dtype=np.intp)].mean() for _ in range(N_BOOT)])
    return np.nanpercentile(means, (2.5, 97.5))


def bin_statistics(df):
    rows = []
    for group in BINS:
        values = df[df.target_similarity_group == group].test_auprc.to_numpy(float)
        low, high = interval_95(values)
        rows.append(dict(group=group, n=len(values), mean=values.mean(), error_bar_low=low, error_bar_high=high))
    return pd.DataFrame(rows)


# ---- drawing --------------------------------------------------------------------------------------------------------------
def register_arial():
    path = os.environ.get("MADRIGAL_ARIAL_TTF")
    if path and Path(path).is_file():
        font_manager.fontManager.addfont(path)
        plt.rcParams["font.sans-serif"] = ["Arial"]
    else:
        print("note: MADRIGAL_ARIAL_TTF not set; text is drawn in the default sans-serif face")
    plt.rcParams.update({"font.family": "sans-serif", "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "madrigal", "axes.unicode_minus": True})


def draw_axes(ax):
    ax.set_xlim(-0.5, len(BINS) - 0.5)
    ax.set_ylim(*YLIM)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(LINE_WIDTH)
        ax.spines[side].set_color(INK)
        ax.spines[side].set_capstyle("projecting")
    ax.set_yticks(YTICKS)
    ax.set_yticklabels(["%.1f" % v for v in YTICKS])
    ax.set_xticks(range(len(BINS)))
    ax.set_xticklabels(BINS, rotation=30, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="both", which="major", width=LINE_WIDTH, length=TICK_LENGTH, color=INK, labelcolor=INK, labelsize=FONT_SIZE)
    ax.tick_params(axis="x", pad=PADS["xtick"])
    ax.tick_params(axis="y", pad=PADS["ytick"])
    ax.set_xlabel("Similarity with train drugs", fontsize=LABEL_SIZE, color=INK, labelpad=PADS["xlabel"])
    ax.set_ylabel("AUPRC", fontsize=LABEL_SIZE, color=INK, labelpad=PADS["ylabel"])


def draw_points(ax, stats):
    x = np.arange(len(stats))
    ax.plot(x, stats["mean"], color=INK, linewidth=LINE_WIDTH, solid_capstyle="round", solid_joinstyle="round", zorder=10)
    ax.plot(x, stats["mean"], linestyle="none", marker="o", markersize=2 * MARKER_RADIUS, markerfacecolor=INK, markeredgecolor=INK,
            markeredgewidth=LINE_WIDTH, zorder=11)
    h, nan = CAP_HALF_WIDTH, np.nan
    for xc, low, high in zip(x, stats.error_bar_low, stats.error_bar_high):       # upper cap, bar, lower cap
        ax.plot([xc - h, xc + h, nan, xc, xc, nan, xc - h, xc + h], [high, high, nan, low, high, nan, low, low], color=INK, linewidth=LINE_WIDTH,
                solid_capstyle="round", solid_joinstyle="round", zorder=12)


def render(stats, out_dir):
    targets = {ext: Path(out_dir) / ("fig2f.%s" % ext) for ext in ("pdf", "svg", "png", "csv")}
    existing = [str(t) for t in targets.values() if t.exists()]
    if existing:
        sys.exit("refusing to overwrite: " + ", ".join(existing))
    margin = dict(left=44.0, bottom=84.0, right=8.0, top=8.0)        # room for tick labels and axis labels; the file is cropped to the artists
    width, height = margin["left"] + AXES_SIZE[0] + margin["right"], margin["bottom"] + AXES_SIZE[1] + margin["top"]
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([margin["left"] / width, margin["bottom"] / height, AXES_SIZE[0] / width, AXES_SIZE[1] / height])
    ax.patch.set_visible(False)
    draw_points(ax, stats)
    draw_axes(ax)
    fig.canvas.draw()                                                # places the axis labels; the crop then keeps them
    meta = {"pdf": {"CreationDate": None}, "svg": {"Date": None}, "png": None}
    for ext in ("pdf", "svg", "png"):
        fig.savefig(targets[ext], dpi=300, bbox_inches="tight", pad_inches=2 / 72, bbox_extra_artists=[ax.xaxis.label, ax.yaxis.label], metadata=meta[ext])
    plt.close(fig)
    stats.to_csv(targets["csv"], index=False)
    print("fig2f: %d bins -> %s" % (len(stats), targets["pdf"].with_suffix("")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source-data-dir", required=True, help="folder with the Source Data CSV sheets")
    ap.add_argument("--out-dir", required=True, help="output folder (created if missing; existing files are never overwritten)")
    a = ap.parse_args()
    df = pd.read_csv(Path(a.source_data_dir) / "Fig2f.csv", keep_default_na=False)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    register_arial()
    render(bin_statistics(df), a.out_dir)


if __name__ == "__main__":
    main()
