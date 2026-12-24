"""Bar panels with one dot per run: Fig. S4a, Fig. 5b, Fig. 5h, Fig. 5i and Fig. S8b.

Every panel shows one bar per group (bar height = mean of the dots of the group), one error bar per bar and one dot per
run on every bar. The error bar is the standard deviation with n-1 (Fig. 5b, 5h, 5i, S8b) or the standard error of the
mean (Fig. S4a), drawn symmetrically around the mean. Dots are placed at the value of the run; their horizontal offset
from the bar centre is uniform within +-25 % of the bar width and seeded. The panel contains the bars, error bars, dots,
tick labels and the y axis label.

Panel        Source Data sheet  Columns read                                     Unit of one dot                              Bars x dots per bar  Seed
figS4a       FigS4a.csv         combination, macro_auprc_valid                   run (3 drug partitions x 3 seeds)             8 x 9                150 (Generator)
fig5b        Fig5b.csv          metric, model, test_auroc                        fit (pretraining run x training seed)         10 x 25              1501
fig5h        Fig5h.csv          task, model, test_auroc                          run (Madrigal: 5 checkpoints x 5 seeds;       14 x 25 or 5         1502
                                                                                  control: 5 seeds)
fig5i        Fig5i.csv          outcome, input_type, seed, seed_level_auroc      seed (first row of each outcome,             39 x 5               1503
                                                                                  input type and seed; the Madrigal value
                                                                                  of a seed is the mean over five checkpoints)
figS8b       FigS8b.csv         metric, model, test_auroc                        fit (pretraining run x training seed)         10 x 25              1504

Axes box size (between the end points of the two axis lines), width x height in points:
  figS4a  367.685 x 130.559
  fig5b   108.008 x  66.431
  fig5h   124.723 x  92.794
  fig5i   260.437 x  83.748
  figS8b  100.936 x  62.081
The output page is the axes box plus a margin for tick labels and the axis label (margins_pt in each panel).

Dot jitter: Fig. 5b, 5h, 5i, S8b draw the offsets of all bars of a panel from one numpy RandomState(seed), bars from left to
right, runs in the row order of the sheet; Fig. S4a does the same with numpy.random.default_rng(150).

Run:  python bar_dot_panels.py --source-data-dir SOURCE_DATA_FOLDER --out-dir OUTPUT_FOLDER --panel all
Output per panel NAME: NAME.pdf, NAME.svg, NAME.png (300 dpi), NAME_bars.csv (group, n, mean, error_bar_low, error_bar_high),
NAME_dots.csv (group, dot_index, value, offset_pt). Existing files are never overwritten.
Fonts: set MADRIGAL_ARIAL_TTF to a local arial.ttf (as in notebooks/fig2/benchmark/plotting/_common.py); without it the panels
are drawn in the default sans-serif face.
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------------------------- constants
INK = "#262626"                 # axis lines, ticks and text
DOT_FILL = "#1a1a1a"            # fill of the dots
DOT_EDGE_COLOUR = "white"
DOT_DIAMETER_PT = 1.6           # marker diameter in points
DOT_EDGE_PT = 0.3               # marker edge width in points
JITTER = 0.25                   # offsets are uniform within +-JITTER x bar width
PNG_DPI = 300
OUTPUT_SUFFIXES = (".pdf", ".svg", ".png", "_bars.csv", "_dots.csv")


def use_arial():
    """Registers arial.ttf (MADRIGAL_ARIAL_TTF, else an arial.ttf in this folder or its three parents) and sets the text style."""
    here = Path(__file__).resolve().parent
    candidates = [Path(os.environ["MADRIGAL_ARIAL_TTF"])] if os.environ.get("MADRIGAL_ARIAL_TTF") else []
    candidates += [folder / "arial.ttf" for folder in (here, *list(here.parents)[:3])]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        warnings.warn("arial.ttf not found (set MADRIGAL_ARIAL_TTF); drawing in the default sans-serif face.", stacklevel=2)
    else:
        fm.fontManager.addfont(str(path))
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "madrigal", "axes.unicode_minus": False})


# ---------------------------------------------------------------------------------------------- data
def read_runs(sheet, keys, value, first_row_of=None):
    """Rows of the sheet in file order with the key columns and the run value (column `value`).
    first_row_of: columns that identify a run when the sheet repeats it (Fig. 5i: outcome, input_type, seed)."""
    table = pd.read_csv(sheet)
    if first_row_of:
        table = table.drop_duplicates(first_row_of)
    return table[list(keys) + [value]].rename(columns={value: "value"})


def bar_row(group, values, error):
    """One row of the bars table: error = 'sd' (n-1) or 'sem'; the error bar is symmetric around the mean."""
    n, mean = len(values), float(np.mean(values))
    half = float(np.std(values, ddof=1)) / (np.sqrt(n) if error == "sem" else 1.0)
    return dict(group=group, n=n, mean=mean, error_bar_low=mean - half, error_bar_high=mean + half)


def jitter_offsets(rng, n, bar_width):
    return rng.uniform(-JITTER * bar_width, JITTER * bar_width, size=n)


# ---------------------------------------------------------------------------------------------- drawing
def new_axes(axes_pt, margins_pt, xlim, ylim):
    """Figure whose axes box is axes_pt (width, height) in points; margins_pt = (left, bottom, right, top)."""
    (w, h), (left, bottom, right, top) = axes_pt, margins_pt
    total_w, total_h = left + w + right, bottom + h + top
    fig = plt.figure(figsize=(total_w / 72, total_h / 72), facecolor="white")
    ax = fig.add_axes([left / total_w, bottom / total_h, w / total_w, h / total_h], facecolor="white")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    return fig, ax


def style_axes(ax, st):
    """Axis lines, ticks, tick labels and y label of a panel; st holds the sizes, ticks and labels of the panel."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(st["axis_pt"])
    ax.set_xticks(st["xticks"])
    ax.set_xticklabels(st["xticklabels"], rotation=st.get("rotation", 0), ha=st.get("ha", "center"), fontsize=st["font_pt"],
                       linespacing=st.get("linespacing", 1.2), color=INK)
    ax.set_yticks(st["yticks"])
    ax.set_yticklabels([f"{v:.{st['decimals']}f}" for v in st["yticks"]], fontsize=st["font_pt"], color=INK)
    ax.tick_params(axis="x", length=st["xtick_pt"], width=st["axis_pt"], color=INK, pad=st["xpad_pt"])
    ax.tick_params(axis="y", length=st["ytick_pt"], width=st["axis_pt"], color=INK, pad=st["ypad_pt"])
    if st.get("yminor"):
        ax.set_yticks(st["yminor"], minor=True)
        ax.tick_params(axis="y", which="minor", length=st["yminor_pt"], width=st["yminor_width_pt"], color=INK)
    ax.set_ylabel(st["ylabel"], fontsize=st["ylabel_pt"], color=INK)
    ax.yaxis.set_label_coords(st["ylabel_dx_pt"] / st["axes_pt"][0], 0.5)


def add_bars(ax, xs, means, width, fills, edge_colour, edge_pt):
    ax.bar(xs, means, width=width, color=fills, edgecolor=edge_colour, linewidth=edge_pt, zorder=2)


def add_dots(ax, xs, ys, zorder):
    ax.plot(xs, ys, linestyle="none", marker="o", markersize=DOT_DIAMETER_PT, markerfacecolor=DOT_FILL,
            markeredgecolor=DOT_EDGE_COLOUR, markeredgewidth=DOT_EDGE_PT, zorder=zorder)


def add_error_bars(ax, xs, low, high, colour, width_pt, zorder, capstyle):
    ax.vlines(xs, low, high, colors=colour, linewidth=width_pt, capstyle=capstyle, zorder=zorder)


def save_panel(fig, out_dir, name, bars, dots):
    for suffix, fmt in ((".pdf", "pdf"), (".svg", "svg"), (".png", "png")):
        meta = {"pdf": {"CreationDate": None}, "svg": {"Date": None}, "png": None}[fmt]
        with open(out_dir / f"{name}{suffix}", "xb") as handle:
            fig.savefig(handle, format=fmt, dpi=PNG_DPI, metadata=meta)
    bars.to_csv(out_dir / f"{name}_bars.csv", index=False, mode="x")
    dots.to_csv(out_dir / f"{name}_dots.csv", index=False, mode="x")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- grouped panels (Fig. 5b, 5h, 5i, S8b)
def grouped_panel(sheet, spec):
    """Bars in groups along the x axis, one bar per hue inside a group (seaborn layout: all hues share 0.8 of the group width)."""
    runs = read_runs(sheet, spec["keys"], spec["value"], spec.get("first_row_of"))
    k1, k2 = spec["keys"]
    hues = spec["hues"]
    width = 0.8 / len(hues)
    rng = np.random.RandomState(spec["seed"])
    pt_per_x = spec["axes_pt"][0] / (spec["xlim"][1] - spec["xlim"][0])
    bars, dots, xs, fills, means, low, high, dot_x, dot_y = [], [], [], [], [], [], [], [], []
    for g, group in enumerate(spec["groups"]):
        for h, (hue, fill) in enumerate(hues):
            values = runs[(runs[k1] == group) & (runs[k2] == hue)]["value"].to_numpy()
            row = bar_row(f"{group} | {hue}", values, "sd")
            x = g + (h - (len(hues) - 1) / 2) * width
            offsets = jitter_offsets(rng, len(values), width)
            bars.append(row)
            xs.append(x)
            fills.append(fill)
            means.append(row["mean"])
            low.append(row["error_bar_low"])
            high.append(row["error_bar_high"])
            dot_x += list(x + offsets)
            dot_y += list(values)
            dots += [dict(group=row["group"], dot_index=i + 1, value=v, offset_pt=o * pt_per_x) for i, (v, o) in enumerate(zip(values, offsets))]
    fig, ax = new_axes(spec["axes_pt"], spec["margins_pt"], spec["xlim"], spec["ylim"])
    style_axes(ax, dict(spec, xticks=range(len(spec["groups"]))))
    add_bars(ax, xs, means, width, fills, "white", 0.8)
    add_dots(ax, dot_x, dot_y, zorder=3)
    add_error_bars(ax, xs, low, high, spec["error_colour"], spec["error_pt"], zorder=4, capstyle=spec["capstyle"])
    return fig, pd.DataFrame(bars), pd.DataFrame(dots)


PATIENT_MODELS = [("Madrigal and patient information (genomics, clinical)", "#87579c"), ("Madrigal and patient information (genomics)", "#af85be"),
                  ("Madrigal and patient information (clinical)", "#cfb0d7"), ("Madrigal", "#efe0ee"), ("Patient information (genomics, clinical)", "#bfbfbf")]


def panel_fig5b(sheet_dir):
    spec = dict(keys=("metric", "model"), value="test_auroc", groups=["Patient-centric", "Drug-centric"], hues=PATIENT_MODELS, seed=1501,
                axes_pt=(108.008, 66.431), margins_pt=(25, 13, 2, 3), xlim=(-0.5, 1.5), ylim=(0.4, 0.80824),
                xticklabels=["Patient-centric", "Drug-centric"], yticks=[0.4, 0.6, 0.8], decimals=1, ylabel="AUROC",
                font_pt=7.374, ylabel_pt=7.374, ylabel_dx_pt=-16.0, axis_pt=1.0, xtick_pt=2.212, ytick_pt=2.212, xpad_pt=1.88, ypad_pt=1.6,
                error_colour="#404040", error_pt=1.2, capstyle="round")
    return grouped_panel(sheet_dir / "Fig5b.csv", spec)


def panel_figS8b(sheet_dir):
    spec = dict(keys=("metric", "model"), value="test_auroc", groups=["Patient-centric", "Drug-centric"], hues=PATIENT_MODELS, seed=1504,
                axes_pt=(100.936, 62.081), margins_pt=(25, 13, 2, 3), xlim=(-0.5, 1.5), ylim=(0.4, 0.65992),
                xticklabels=["Patient-centric", "Drug-centric"], yticks=[0.4, 0.5, 0.6], decimals=1, ylabel="AUROC",
                font_pt=6.891, ylabel_pt=6.891, ylabel_dx_pt=-14.86, axis_pt=1.0, xtick_pt=2.067, ytick_pt=2.067, xpad_pt=1.42, ypad_pt=1.525,
                error_colour="#404040", error_pt=1.2, capstyle="round")
    return grouped_panel(sheet_dir / "FigS8b.csv", spec)


def panel_fig5h(sheet_dir):
    tasks = ["thrombocytopenia", "hyperkalemia", "hypoglycemia", "hyponatremia", "anemia", "mortality", "readmission"]
    spec = dict(keys=("task", "model"), value="test_auroc", groups=tasks,
                hues=[("TransformerEHR with Madrigal drug embeddings", "#a46dbb"), ("TransformerEHR", "#a9a9a9")], seed=1502,
                axes_pt=(124.723, 92.794), margins_pt=(42, 56, 2, 5), xlim=(-0.74, 6.74), ylim=(0.4, 1.0),
                xticklabels=[t.capitalize() for t in tasks], rotation=45, ha="right",
                yticks=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], yminor=[0.45, 0.55, 0.65, 0.75, 0.85, 0.95], decimals=1, ylabel="AUROC",
                font_pt=7.923, ylabel_pt=7.923, ylabel_dx_pt=-16.68, axis_pt=1.0, xtick_pt=2.376, ytick_pt=1.98, yminor_pt=1.237, yminor_width_pt=0.8,
                xpad_pt=1.95, ypad_pt=1.8, error_colour="#696969", error_pt=1.0, capstyle="butt")
    return grouped_panel(sheet_dir / "Fig5h.csv", spec)


def panel_fig5i(sheet_dir):
    outcomes = ["Neutropenia", "Pancytopenia", "Anemia", "Thrombocytopenia", "Polyneuropathy", "Thromboembolism", "Acute kidney injury",
                "Hyponatremia", "Hypokalemia", "Hyperkalemia", "Hypomagnesemia", "Hypocalcemia", "Hypercalcemia"]
    spec = dict(keys=("outcome", "input_type"), value="seed_level_auroc", first_row_of=["outcome", "input_type", "seed"], groups=outcomes,
                hues=[("madrigal", "#a46dbb"), ("morgan_fp", "#d3d3d3"), ("one_hot_regimen", "#a9a9a9")], seed=1503,
                axes_pt=(260.437, 83.748), margins_pt=(27, 56, 2, 5), xlim=(-1.04, 13.04), ylim=(0.4, 0.8),
                xticklabels=outcomes, rotation=45, ha="right", yticks=[0.4, 0.5, 0.6, 0.7, 0.8], decimals=1, ylabel="AUROC",
                font_pt=7.844, ylabel_pt=8.557, ylabel_dx_pt=-16.3, axis_pt=1.0, xtick_pt=2.139, ytick_pt=2.139, xpad_pt=1.38, ypad_pt=1.53,
                error_colour="#696969", error_pt=1.0, capstyle="butt")
    return grouped_panel(sheet_dir / "Fig5i.csv", spec)


# ---------------------------------------------------------------------------------------------- Fig. S4a
def panel_figS4a(sheet_dir):
    """Eight bars (modality combinations), error bar = standard error of the mean with caps, value labels above the error bars,
    dashed line at the mean of the bar with all modalities (drawn below the bars). Layers from the bottom: line, bars, error bars, dots, labels."""
    combos = [("Struc.", "Struc.", "#cfd9e5"), ("Struc. PKG", "+PKG", "#a9bdd4"), ("Struc. CV", "+CV", "#a9bdd4"), ("Struc. Trans.", "+Trans.", "#a9bdd4"),
              ("Struc. PKG CV", "+PKG\n+CV", "#809ec2"), ("Struc. PKG Trans.", "+PKG\n+Trans.", "#809ec2"), ("Struc. CV Trans.", "+CV\n+Trans.", "#809ec2"),
              ("Struc. PKG CV Trans.", "All\nmodalities", "#4f7196")]
    xs = [0, 1.75, 2.75, 3.75, 5.5, 6.5, 7.5, 9.25]
    width, xlim, axes_pt = 0.86, (-0.5817, 9.8316), (367.685, 130.559)
    runs = read_runs(sheet_dir / "FigS4a.csv", ["combination"], "macro_auprc_valid")
    rng = np.random.default_rng(150)
    pt_per_x = axes_pt[0] / (xlim[1] - xlim[0])
    bars, dots, dot_x, dot_y = [], [], [], []
    for x, (combo, _, _) in zip(xs, combos):
        values = runs[runs.combination == combo]["value"].to_numpy()
        row = bar_row(combo, values, "sem")
        offsets = jitter_offsets(rng, len(values), width)
        bars.append(row)
        dot_x += list(x + offsets)
        dot_y += list(values)
        dots += [dict(group=combo, dot_index=i + 1, value=v, offset_pt=o * pt_per_x) for i, (v, o) in enumerate(zip(values, offsets))]
    bars_table = pd.DataFrame(bars)
    fig, ax = new_axes(axes_pt, (46, 26, 2, 3), xlim, (0.83591, 0.88977))
    style_axes(ax, dict(axes_pt=axes_pt, xticks=xs, xticklabels=[label for _, label, _ in combos], linespacing=0.98,
                        yticks=[round(0.84 + 0.005 * k, 3) for k in range(10)], yminor=[round(0.8375 + 0.005 * k, 4) for k in range(11)], decimals=3,
                        ylabel="AUPRC", font_pt=9.3, ylabel_pt=9.85, ylabel_dx_pt=-30.7, axis_pt=0.9, xtick_pt=3.284, ytick_pt=3.285,
                        yminor_pt=1.369, yminor_width_pt=0.7, xpad_pt=2.18, ypad_pt=2.03))
    ax.axhline(bars_table["mean"].iloc[-1], color="#8a8a8a", linewidth=1.1, dashes=(5.0, 4.0), zorder=1)
    add_bars(ax, xs, bars_table["mean"], width, [fill for _, _, fill in combos], "#2b2b2b", 0.7)
    add_error_bars(ax, xs, bars_table.error_bar_low, bars_table.error_bar_high, "#333333", 0.9, zorder=3, capstyle="butt")
    cap = 2.737 / pt_per_x / 2
    for edge in ("error_bar_low", "error_bar_high"):
        ax.hlines(bars_table[edge], np.array(xs) - cap, np.array(xs) + cap, colors="#333333", linewidth=1.0, capstyle="butt", zorder=3)
    add_dots(ax, dot_x, dot_y, zorder=4)
    for x, row in zip(xs, bars):
        ax.annotate(f"{row['mean']:.3f}", (x, row["error_bar_high"]), xytext=(0, 3.5), textcoords="offset points", ha="center", va="baseline",
                    fontsize=6.57, color="#333333", zorder=5)
    return fig, bars_table, pd.DataFrame(dots)


PANELS = {"figS4a": panel_figS4a, "fig5b": panel_fig5b, "fig5h": panel_fig5h, "fig5i": panel_fig5i, "figS8b": panel_figS8b}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Bar panels with one dot per run (Madrigal paper).")
    parser.add_argument("--source-data-dir", required=True, type=Path, help="folder with the Source Data CSV sheets")
    parser.add_argument("--out-dir", required=True, type=Path, help="output folder (created if missing; existing files are not overwritten)")
    parser.add_argument("--panel", default="all", choices=[*PANELS, "all"], help="panel name or all")
    args = parser.parse_args(argv)
    names = list(PANELS) if args.panel == "all" else [args.panel]
    taken = [str(args.out_dir / f"{n}{s}") for n in names for s in OUTPUT_SUFFIXES if (args.out_dir / f"{n}{s}").exists()]
    if taken:
        sys.exit("refusing to overwrite existing files: " + ", ".join(taken))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    use_arial()
    for name in names:
        fig, bars, dots = PANELS[name](args.source_data_dir)
        save_panel(fig, args.out_dir, name, bars, dots)
        print(f"{name}: {len(bars)} bars, {len(dots)} dots -> {args.out_dir / name}.[pdf|svg|png] and _bars.csv, _dots.csv")


if __name__ == "__main__":
    main()
