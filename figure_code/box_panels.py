#!/usr/bin/env python
"""Box panels of the Madrigal paper, drawn from the Source Data sheets.

    python box_panels.py --source-data-dir SOURCE_DATA_DIR --out-dir OUT_DIR [--panel NAME | all]

Panel names, sheets and columns read (one value per row; the unit of one box value is named in the README):

    fig2e   Fig. 2e    Fig2e.csv          model, similarity_third, test_auprc
    fig3a   Fig. 3a    Fig3a.csv          subpanel, concern_level, predicted_score   (two plots)
    fig3b   Fig. 3b    Fig3b.csv          concern_level, predicted_score
    fig3c   Fig. 3c    Fig3c.csv          subpanel, concern_level, predicted_score   (two plots)
    fig4c   Fig. 4c    Fig4c.csv          group, organ, score_five_highest_mean
    figs5a  Fig. S5a   FigS5a.csv         concern_level, predicted_score     (figs5b, figs5c, figs5d: FigS5b.csv, FigS5c.csv, FigS5d.csv)
    figs9a  Fig. S9a   FigS9a_pairs.csv    proteome_similarity_group, ddi_similarity_interacting_drugs_only_left_panel,
                                          ddi_similarity_interacting_drugs_and_outcomes_right_panel   (two plots)
    figs9b  Fig. S9b   FigS9b_pairs.csv    pair_group, proteome_profile_similarity

Every panel writes OUT_DIR/<panel>.pdf, .svg, .png (300 dpi) and <panel>.csv with the drawn statistics of each box:
plot, group, n, q1, median, q3, lower_whisker_end, upper_whisker_end. An existing output file stops the run.

Box: the interquartile range (numpy.percentile, linear interpolation), the line is the median, the whiskers end at the most
extreme value within 1.5 interquartile ranges of the box and carry a cap of half the box width (CAPS = False removes the
caps). Each plot contains the boxes, axes, tick marks, tick labels and axis labels; the tests are listed in sheet Statistics.

Size of one plot (axes rectangle, width x height in points) and y range:
    fig2e   125.74 x 62.47     y 0.25 to 1.05
    fig3a   71.73 x 94.97 (left, y 0 to 1.3689) and 71.71 x 94.97 (right, y 0 to 1.3689); the range above 1.0 leaves room for the brackets
    fig3b   71.46 x 94.97      y 0 to 1.3689
    fig3c   71.74 x 94.97 (left, y 0 to 1.3689) and 71.81 x 94.97 (right, y 0 to 1.3689)
    fig4c   430.99 x 119.90    y 0 to 1.0125
    figs5a  85.90 x 113.80     y 0 to 1.01    figs5b  87.48 x 115.88    figs5c  87.37 x 115.74    figs5d  87.53 x 115.95
    figs9a  83.11 x 82.57 (left, y 0 to 1.05) and 83.07 x 82.52 (right, y 0 to 0.30)
    figs9b  174.55 x 80.04     y -0.30 to 0.85

Fonts: Arial when the environment variable MADRIGAL_ARIAL_TTF points to a copy of arial.ttf, otherwise the default sans-serif
face. Software versions: Python 3.8, numpy 1.24, pandas 2.0, matplotlib 3.6.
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

# ---- colours, line widths and sizes (points) -------------------------------------------------------------------------
INK = "#262626"            # axes, tick marks, tick labels and axis labels
BOX_LINE = "#4c4c4c"       # box outline, median, whiskers and caps
GREY_FILL = "#808080"      # fill of the S9 boxes
LINE_WIDTH = 1.0           # boxes, axes lines and tick marks
CATEGORY_WIDTH = 0.8       # share of one category occupied by its boxes (all hues together)
CAPS = True                # whisker caps (False: whiskers without caps)
CAP_FRACTION = 0.5         # whisker cap width relative to the box width
LABEL_RATIO = 1.09         # axis label size relative to the tick label size
SEVERITY = ["Severe", "Moderate", "Ambiguous", "None"]
SEVERITY_FILLS = ["#cda69e", "#e0cec9", "#c7d3d9", "#56798e"]
THIRDS = ["Bottom 1/3", "Mid 1/3", "Highest 1/3"]
THIRD_FILLS = ["#66a3ad", "#327ba4", "#32566b"]
ORGANS = ["Blood", "Endocrine", "Gastrointestinal", "Heart", "Kidney", "Liver"]
COMBINATIONS = ["clinically investigated drug combinations (at least one cancer drug)",
                "clinically investigated drug combinations (cancer indications)",
                "FDA-approved drug combinations",
                "FDA-approved drug combinations (at least one cancer drug)",
                "PARPi combinations (clinically investigated or approved)",
                "PARPi combinations (with any other cancer drug)"]
COMBINATION_FILLS = ["#d89979", "#e5bb9b", "#67988e", "#aecfbb", "#99adc1", "#bfcfda"]


# ---- statistics and drawing -------------------------------------------------------------------------------------------
def box_statistics(values):
    """Quartiles by numpy.percentile (linear interpolation); whiskers end at the most extreme value within 1.5 x IQR."""
    v = np.asarray(values, dtype=float)
    q1, median, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    return dict(n=len(v), q1=q1, median=median, q3=q3,
                lower_whisker_end=v[v >= q1 - 1.5 * iqr].min(), upper_whisker_end=v[v <= q3 + 1.5 * iqr].max())


def dodged(n_hues, hue, category):
    """Centre and width of the box of one hue inside its category (boxes of the hues touch each other)."""
    width = CATEGORY_WIDTH / n_hues
    return category + (hue - (n_hues - 1) / 2) * width, width


def draw_boxes(ax, boxes):
    """boxes: list of dicts with x, width, color, values. Returns the statistics of the drawn boxes."""
    stats = [box_statistics(b["values"]) for b in boxes]
    widths = [b["width"] for b in boxes]
    line = dict(color=BOX_LINE, linewidth=LINE_WIDTH)
    drawn = ax.bxp([dict(q1=s["q1"], med=s["median"], q3=s["q3"], whislo=s["lower_whisker_end"], whishi=s["upper_whisker_end"], fliers=[]) for s in stats],
                   positions=[b["x"] for b in boxes], widths=widths, capwidths=[CAP_FRACTION * w for w in widths], patch_artist=True, showfliers=False,
                   showcaps=CAPS, manage_ticks=False, boxprops=dict(edgecolor=BOX_LINE, linewidth=LINE_WIDTH), medianprops=dict(line, solid_capstyle="butt"),
                   whiskerprops=dict(line, solid_capstyle="butt"), capprops=line)
    for patch, b in zip(drawn["boxes"], boxes):
        patch.set_facecolor(b["color"])
    return stats


def draw_axes(ax, p):
    """Left and bottom axis, ticks, tick labels and axis labels of one plot (p: its description)."""
    ax.set_xlim(-0.5, p["n_categories"] - 0.5)
    ax.set_ylim(*p["ylim"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(LINE_WIDTH)
        ax.spines[side].set_color(INK)
        ax.spines[side].set_capstyle("projecting")
    if p.get("spine_to_top_tick"):                                       # left axis line ends at the top y tick (Fig. 3a-c; the range above leaves room for the brackets)
        ax.spines["left"].set_bounds(p["ylim"][0], max(p["yticks"]))
    ax.set_yticks(p["yticks"])
    ax.set_yticklabels([(p["yformat"] % v).replace("-", "−") for v in p["yticks"]])
    ax.set_xticks(range(p["n_categories"]))
    ax.set_xticklabels(p["xticklabels"], rotation=p.get("xrotation", 0), linespacing=p["linespacing"] or 1.2)
    fs = p["font_size"]
    label_size = p["label_size"] or LABEL_RATIO * fs
    ax.tick_params(axis="both", which="major", width=LINE_WIDTH, length=p["tick_length"], color=INK, labelcolor=INK, labelsize=fs)
    ax.tick_params(axis="x", which="major", pad=p["xtick_pad"])
    ax.tick_params(axis="y", which="major", pad=p["ytick_pad"])
    if "yminor" in p:
        ax.set_yticks(p["yminor"], minor=True)
        ax.tick_params(axis="y", which="minor", width=LINE_WIDTH, length=p["minor_length"], color=INK)
    ax.set_xlabel(p["xlabel"], fontsize=label_size, color=INK, labelpad=p["xlabel_pad"])
    if p.get("ylabel"):
        ax.set_ylabel(p["ylabel"], fontsize=label_size, color=INK, labelpad=p["ylabel_pad"])


def plot_description(size, ylim, yticks, categories, **kw):
    """Description of one plot: axes size (pt), y range and ticks, category labels; kw overrides the defaults below."""
    p = dict(size=size, ylim=ylim, yticks=yticks, yformat="%.1f", n_categories=len(categories), xticklabels=categories, font_size=6.3,
             tick_length=1.71, xtick_pad=1.55, ytick_pad=1.3, xlabel_pad=1.35, ylabel_pad=4.95, ylabel="Prediction score", offset=0.0,
             label_size=None, linespacing=None)
    p.update(kw)
    return p


def tenths(top=1.0):
    return [round(0.1 * i, 1) for i in range(int(round(top * 10)) + 1)]


def register_arial():
    path = os.environ.get("MADRIGAL_ARIAL_TTF")
    if path and Path(path).is_file():
        font_manager.fontManager.addfont(path)
        plt.rcParams["font.sans-serif"] = ["Arial"]
    else:
        print("note: MADRIGAL_ARIAL_TTF not set; text is drawn in the default sans-serif face")
    plt.rcParams.update({"font.family": "sans-serif", "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "madrigal", "axes.unicode_minus": True})


def render(panel, plots, out_dir):
    """plots: list of (name, description, boxes). Writes <panel>.pdf/.svg/.png/.csv into out_dir."""
    targets = {ext: Path(out_dir) / ("%s.%s" % (panel, ext)) for ext in ("pdf", "svg", "png", "csv")}
    existing = [str(t) for t in targets.values() if t.exists()]
    if existing:
        sys.exit("refusing to overwrite: " + ", ".join(existing))
    margin = dict(left=44.0, bottom=84.0, right=8.0, top=8.0)           # room for tick labels and axis labels; the file is cropped to the artists
    width = margin["left"] + max(p["offset"] + p["size"][0] for _, p, _ in plots) + margin["right"]
    height = margin["bottom"] + max(p["size"][1] for _, p, _ in plots) + margin["top"]
    fig = plt.figure(figsize=(width / 72, height / 72))
    rows, labels = [], []
    for name, p, boxes in plots:
        w, h = p["size"]
        ax = fig.add_axes([(margin["left"] + p["offset"]) / width, margin["bottom"] / height, w / width, h / height])
        ax.patch.set_visible(False)
        stats = draw_boxes(ax, boxes)
        draw_axes(ax, p)
        rows += [dict(plot=name, group=b["label"], **s) for b, s in zip(boxes, stats)]
        labels += [ax.xaxis.label, ax.yaxis.label]
    fig.canvas.draw()                                                    # places the axis labels; the crop then keeps labels wider than their axes
    meta = {"pdf": {"CreationDate": None}, "svg": {"Date": None}, "png": None}
    for ext in ("pdf", "svg", "png"):
        fig.savefig(targets[ext], dpi=300, bbox_inches="tight", pad_inches=2 / 72, bbox_extra_artists=labels, metadata=meta[ext])
    plt.close(fig)
    pd.DataFrame(rows).to_csv(targets["csv"], index=False)
    print("%s: %d boxes -> %s" % (panel, len(rows), targets["pdf"].with_suffix("")))


# ---- panels -----------------------------------------------------------------------------------------------------------
def read_sheet(source_dir, name):
    return pd.read_csv(Path(source_dir) / (name + ".csv"), keep_default_na=False)      # keep the group name "None" as text


def severity_boxes(df, column="predicted_score"):
    return [dict(label=level, x=i, width=CATEGORY_WIDTH, color=SEVERITY_FILLS[i], values=df[df.concern_level == level][column]) for i, level in enumerate(SEVERITY)]


def fig2e(sd):
    df = read_sheet(sd, "Fig2e")
    models = ["Struc. only w/o CL", "W/o CL", "Madrigal"]
    boxes = []
    for i, model in enumerate(models):
        for j, third in enumerate(THIRDS):
            x, width = dodged(3, j, i)
            boxes.append(dict(label="%s | %s" % (model, third), x=x, width=width, color=THIRD_FILLS[j],
                              values=df[(df.model == model) & (df.similarity_third == third)].test_auprc))
    p = plot_description((125.743, 62.466), (0.25, 1.05), tenths(1.0)[3:], ["Struc. only\nw/o CL", "W/o CL", "Madrigal"], font_size=6.61, tick_length=1.803,
                         xtick_pad=1.05, xlabel_pad=1.63, ylabel_pad=1.51, linespacing=1.1, xlabel="Model type", ylabel="AUPRC")
    return [("", p, boxes)]


def concern_plots(df, subpanels, sizes, ylims, xlabel, offsets, font_size, spine_to_top_tick=False):
    plots = []
    for (name, subpanel), size, ylim, offset in zip(subpanels, sizes, ylims, offsets):
        part = df[df.subpanel == subpanel] if subpanel else df
        p = plot_description(size, ylim, tenths(1.0), SEVERITY, xrotation=45, xlabel=xlabel, offset=offset, font_size=font_size, spine_to_top_tick=spine_to_top_tick)
        plots.append((name, p, severity_boxes(part)))
    return plots


def fig3a(sd):
    return concern_plots(read_sheet(sd, "Fig3a"), [("left", "liver enzyme elevations, increase"), ("right", "liver damage, increase")],
                         [(71.731, 94.970), (71.706, 94.970)], [(0, 1.3689), (0, 1.3689)], "DILI concern level", [0.0, 103.501], 6.29, spine_to_top_tick=True)


def fig3b(sd):
    return concern_plots(read_sheet(sd, "Fig3b"), [("", None)], [(71.460, 94.970)], [(0, 1.3689)], "DICT concern level", [0.0], 6.27, spine_to_top_tick=True)


def fig3c(sd):
    return concern_plots(read_sheet(sd, "Fig3c"), [("left", "QTc prolongation, increase"), ("right", "QTc prolongation, hypotension, increase")],
                         [(71.735, 94.970), (71.807, 94.970)], [(0, 1.3689), (0, 1.3689)], "DIQT concern level", [0.0, 103.965], 6.29, spine_to_top_tick=True)


def fig4c(sd):
    df = read_sheet(sd, "Fig4c")
    boxes = []
    for i, organ in enumerate(ORGANS):
        for j, combination in enumerate(COMBINATIONS):
            x, width = dodged(6, j, i)
            boxes.append(dict(label="%s | %s" % (organ, combination), x=x, width=width, color=COMBINATION_FILLS[j],
                              values=df[(df.organ == organ) & (df.group == combination)].score_five_highest_mean))
    p = plot_description((430.994, 119.90), (0, 1.0125), tenths(1.0), ORGANS, font_size=9.06, tick_length=2.47, ytick_pad=1.8, xtick_pad=1.87,
                         yminor=[round(0.05 + 0.1 * i, 2) for i in range(10)], minor_length=1.48, xlabel="", ylabel_pad=2.16)
    return [("", p, boxes)]


def s5(sd, sheet, size, font_size, tick_length, xlabel, **pads):
    p = plot_description(size, (0, 1.01), tenths(1.0), SEVERITY, xrotation=45, font_size=font_size, tick_length=tick_length, xlabel=xlabel, **pads)
    return [("", p, severity_boxes(read_sheet(sd, sheet)))]


def figs5a(sd):
    return s5(sd, "FigS5a", (85.904, 113.800), 6.02, 1.64, "DILI concern level", ylabel_pad=4.51, xtick_pad=1.22, xlabel_pad=1.12)


def figs5b(sd):
    return s5(sd, "FigS5b", (87.476, 115.882), 6.13, 1.67, "DILI concern level", ylabel_pad=4.64, xtick_pad=1.28, xlabel_pad=1.23)


def figs5c(sd):
    return s5(sd, "FigS5c", (87.367, 115.738), 6.12, 1.67, "DILI concern level", ylabel_pad=4.64, xtick_pad=1.28, xlabel_pad=1.23)


def figs5d(sd):
    return s5(sd, "FigS5d", (87.526, 115.949), 6.13, 1.67, "DIQT concern level", ylabel_pad=4.65, xtick_pad=1.29, xlabel_pad=1.23)


def grey_boxes(groups):
    """groups: list of (label, values); one grey box per group at the category positions 0, 1, 2, ..."""
    return [dict(label=label, x=i, width=CATEGORY_WIDTH, color=GREY_FILL, values=values) for i, (label, values) in enumerate(groups)]


def figs9a(sd):
    df = read_sheet(sd, "FigS9a_pairs")
    columns = ["ddi_similarity_interacting_drugs_only_left_panel", "ddi_similarity_interacting_drugs_and_outcomes_right_panel"]
    common = dict(font_size=8.73, tick_length=2.38, ytick_pad=1.66, xtick_pad=1.54, xlabel_pad=1.58, xrotation=45, xlabel="Proteomics profile similarity")
    left = plot_description((83.11, 82.57), (0, 1.05), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], THIRDS, ylabel="DDI profile similarity", ylabel_pad=6.80, **common)
    right = plot_description((83.07, 82.52), (0, 0.30), [round(0.05 * i, 2) for i in range(7)], THIRDS, yformat="%.2f", ylabel="DDI profile similarity", ylabel_pad=1.91,
                             offset=139.67, **common)
    return [(name, p, grey_boxes([(t, df[df.proteome_similarity_group == t][c]) for t in THIRDS])) for (name, p), c in zip((("left", left), ("right", right)), columns)]


def figs9b(sd):
    df = read_sheet(sd, "FigS9b_pairs")
    groups = [("similar embeddings, distinct targets", df[df.pair_group == "similar embeddings, distinct targets"].proteome_profile_similarity),
              ("all ordered pairs", df.proteome_profile_similarity),
              ("similar embeddings, overlapping targets", df[df.pair_group == "similar embeddings, overlapping targets"].proteome_profile_similarity)]
    p = plot_description((174.55, 80.04), (-0.30, 0.85), [-0.2, 0.0, 0.2, 0.4, 0.6, 0.8],
                         ["Similar embeddings,\ndistinct targets", "All pairs", "Similar embeddings,\noverlapping targets"], font_size=8.6, tick_length=2.35, ytick_pad=1.66, xtick_pad=1.39, xlabel_pad=2.05, linespacing=1.1, label_size=9.232,
                         xlabel="Drug pair type", ylabel="Proteome profile similarity", ylabel_pad=2.31)
    return [("", p, grey_boxes(groups))]


PANELS = dict(fig2e=fig2e, fig3a=fig3a, fig3b=fig3b, fig3c=fig3c, fig4c=fig4c, figs5a=figs5a, figs5b=figs5b, figs5c=figs5c, figs5d=figs5d, figs9a=figs9a,
              figs9b=figs9b)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source-data-dir", required=True, help="folder with the Source Data CSV sheets")
    ap.add_argument("--out-dir", required=True, help="output folder (created if missing; existing files are never overwritten)")
    ap.add_argument("--panel", default="all", help="one of %s, or all" % ", ".join(PANELS))
    a = ap.parse_args()
    names = list(PANELS) if a.panel == "all" else [a.panel]
    unknown = [n for n in names if n not in PANELS]
    if unknown:
        sys.exit("unknown panel: %s" % ", ".join(unknown))
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    register_arial()
    for name in names:
        render(name, PANELS[name](a.source_data_dir), a.out_dir)


if __name__ == "__main__":
    main()
