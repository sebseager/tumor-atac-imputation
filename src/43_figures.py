# Paper figures and the appendix table of models, drawn from the small result tables. Nothing is computed here
# except the selection of rows and the layout.
# Run from the repository root: .venv/bin/python src/43_figures.py
#
# Reads these tables in data/processed/, with the script that writes each:
#   epic_coverage.tsv                        17_epic_coverage.py
#   coupling_by_distance.tsv                 18_coupling_by_distance.py
#   results_{fold,type_fold}.tsv             13_evaluate.py
#   results_cn_network_fold.tsv              14_evaluate_copy_number_network.py
#   results_large_groups.tsv                 15_checks.py
#   replicate_ceiling.tsv                    19_replicate_ceiling.py
#   results_kernel_{fold,type_fold}.tsv      21_evaluate_kernel_ridge.py
#   results_kernel_large_groups.tsv          21_evaluate_kernel_ridge.py
#   local_expression_{fold,type_fold}.tsv    22_local_expression.py
#   cn_chromosomes.tsv                       25_copy_number.py
#   cn_breakpoints.tsv                       26_cn_breakpoints.py
#   own_accessibility.tsv                    27_own_accessibility.py
#   own_accessibility_type_fold.tsv          28_own_accessibility_type_fold.py
#   replication_checks.tsv                   29_replication_checks.py
#   regions_summary.tsv                      31_colorectal_regions.py
#   sample_composition.tsv                   33_sample_composition.py
#   sample_agreement.tsv                     33_sample_composition.py
#   dosage_exact.tsv                         34_dosage_exact.py
#   prediction_by_composition_subsets.tsv    35_prediction_by_composition.py
# Writes (each figure as a vector PDF and a 200 dpi PNG):
#   figures/local_methylation.{pdf,png}  probe coverage of peaks, probe-peak coupling by distance, and models by
#                                        distance to the nearest probe
#   figures/ladder.{pdf,png}             within-type r of every predictor and reference, for both splits, and the
#                                        share of repeatable variance explained
#   figures/dosage.{pdf,png}             accessibility against copy number: chromosomes, breakpoints, and the ratio
#                                        of the observed change to the expected change
#   figures/samples.{pdf,png}            agreement between the ATAC-seq sample and the array sample of one tumor
#   paper/table_models.tex               within-type r of every model in the ladder, with intervals
# The saved figures are about 6.5 in wide, the text width of the paper, with text of 7 to 9 pt.
# Colors are the first slots of a categorical palette checked for color-vision deficiencies. Every bar is also
# labeled by name, so that no reading depends on color alone.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from common import BINS, P

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#8a8a8a"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
SPLITS = ["fold", "type_fold"]


def read(name):
    return pd.read_csv(P + name, sep="\t")


def row(df, **cond):
    """The one row of df whose columns equal the given values. Stops if there is not exactly one."""
    mask = np.ones(len(df), bool)
    for k, v in cond.items():
        mask &= (df[k] == v).to_numpy()
    if mask.sum() != 1:
        raise SystemExit(f"ERROR: {mask.sum()} rows match {cond}")
    return df[mask].iloc[0]


def triple(r, value="value", lo="ci_lo", hi="ci_hi"):
    return float(r[value]), float(r[lo]), float(r[hi])


def style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def title(ax, text):
    ax.set_title(text, loc="left", color=INK, fontsize=9)


def save(fig, name):
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------- tables ----------
res = {s: read(f"results_{s}.tsv") for s in SPLITS}
kern = {s: read(f"results_kernel_{s}.tsv") for s in SPLITS}
ceil = read("replicate_ceiling.tsv")
own = read("own_accessibility.tsv")
own_type = read("own_accessibility_type_fold.tsv")
local = {s: read(f"local_expression_{s}.tsv") for s in SPLITS}
repl = read("replication_checks.tsv")
big = pd.concat([read("results_large_groups.tsv"), read("results_kernel_large_groups.tsv")])
big = big[big.minus_model.isna() & (big.peak_set == "autosomes")].drop_duplicates(["min_group_size", "model"])


def model_r(table, split, model, peak_set="autosomes"):
    return triple(row(table[split], peak_set=peak_set, model=model, metric="within_type_r"), "median")


def own_r(split, fold_model, type_model):
    """Within-type r of a model on the tumor's own accessibility (test peaks, all tumors, without copy number)."""
    if split == "fold":
        return triple(row(own, peaks="test", model=fold_model, local_copy_number="no", cohort="all tumors",
                          metric="within_type_r", input_and_target="merged input, merged target"))
    return triple(row(own_type, peaks="test", model=type_model, local_copy_number="no", metric="within_type_r"))


# The ladder: (label, color, {split: (median, low, high)}, model name in replication_checks.tsv or None).
# Gray: references that no predictor from arrays has. Orange: models on the arrays (aqua: copy number alone).
# Blue: the sequence network.
OWN_REG = ("regional, within 10 kb", "regional bound, within 10 kb")
OWN_WIDE = ("tumor-wide, across cancer types, rank full", "tumor-wide bound")
LADDER = [
    ("Replicate ceiling", GRAY,
     {s: triple(row(ceil, split=s, centering="within type", peak_set="autosomes"), "ceiling_r", "ceiling_r_lo", "ceiling_r_hi") for s in SPLITS}, None),
    ("Own accessibility + own peaks within 10 kb", GRAY, {s: own_r(s, *OWN_REG) for s in SPLITS}, "own accessibility + own peaks within 10 kb"),
    ("Own accessibility, other chromosomes", GRAY, {s: own_r(s, *OWN_WIDE) for s in SPLITS}, "own accessibility, other chromosomes"),
    ("Full array model (+ nearest gene)", ORANGE,
     {s: triple(row(local[s], section="test", model="Kmrcn", form="Kmrcn + nearest gene", quantity="within_type_r | all peaks")) for s in SPLITS},
     "methylation + RNA-seq kernels + copy number + nearest gene"),
    ("Methylation + RNA-seq kernels + copy number", ORANGE, {s: model_r(kern, s, "Kmrcn") for s in SPLITS}, "methylation + RNA-seq kernels + copy number"),
    ("Methylation + RNA-seq kernels", ORANGE, {s: model_r(kern, s, "Kmr") for s in SPLITS}, "methylation + RNA-seq kernels"),
    ("Methylation kernel", ORANGE, {s: model_r(kern, s, "Km") for s in SPLITS}, "methylation kernel"),
    ("Copy number alone", AQUA, {s: model_r(kern, s, "CN") for s in SPLITS}, "copy number alone"),
    ("Ridge, nearest probes + 20 PCs", ORANGE, {s: model_r(kern, s, "M1pc") for s in SPLITS}, "probes + 20 methylation components"),
    ("Ridge, nearest probes", ORANGE, {s: model_r(kern, s, "M1") for s in SPLITS}, "probes"),
    ("Sequence network", BLUE, {s: model_r(res, s, "full") for s in SPLITS}, None),
]
# Shorter names of the ladder models for the row labels of the figures. The appendix table keeps the full names.
SHORT = {label: label for label, *_ in LADDER}
SHORT.update({"Own accessibility + own peaks within 10 kb": "Reference + peaks within 10 kb",
              "Own accessibility, other chromosomes": "Reference, other chromosomes",
              "Full array model (+ nearest gene)": "Full array model",
              "Methylation + RNA-seq kernels + copy number": "Methylation + RNA-seq + copy number",
              "Methylation + RNA-seq kernels": "Methylation + RNA-seq",
              "Ridge, nearest probes + 20 PCs": "Ridge, probes + 20 PCs", "Ridge, nearest probes": "Ridge, probes"})
# models of the ladder that are also scored on the larger tumor groups, by ladder label
BIG_MODEL = {"Methylation + RNA-seq kernels + copy number": "Kmrcn", "Methylation + RNA-seq kernels": "Kmr", "Methylation kernel": "Km",
             "Copy number alone": "CN", "Ridge, nearest probes + 20 PCs": "M1pc", "Ridge, nearest probes": "M1",
             "Sequence network": "full"}

# ---------- local methylation ----------
cov = read("epic_coverage.tsv")
dec = read("coupling_by_distance.tsv")
# left and right are set so that the panels, not the legend below them, span the width of the figure
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), gridspec_kw={"width_ratios": [1.2, 1.15, 1.15], "wspace": 0.6, "left": 0.07, "right": 0.995})
ax = axes[0]
ARRAYS = [("450K, as used", "450K"), ("EPIC", "EPIC"), ("EPIC v2", "EPIC v2")]
CLASS = [("distal", "Distal peaks", ORANGE), ("promoter", "Promoter peaks", BLUE)]
xt, xl = [], []
for g, (cls, cls_label, color) in enumerate(CLASS):
    for k, (arr, arr_label) in enumerate(ARRAYS):
        x = g * 3.5 + k
        r = row(cov, array=arr, peak_class=cls)
        ax.bar(x, r.inside, width=0.78, color=color, zorder=2)
        ax.bar(x, r.lt_1kb, bottom=r.inside, width=0.78, color=color, alpha=0.35, zorder=2)
        xt.append(x)
        xl.append(arr_label)
    top = max(row(cov, array=arr, peak_class=cls)[["inside", "lt_1kb"]].sum() for arr, _ in ARRAYS)
    ax.text(g * 3.5 + 1, top + 0.03, cls_label, ha="center", va="bottom", fontsize=7.5, color=INK)
ax.set_xticks(xt, xl, fontsize=7, rotation=45, ha="right", rotation_mode="anchor")
ax.set_xlim(-0.75, 6.9)  # room on the right for the label of the promoter group
ax.set_ylim(0, 1.45)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
ax.set_ylabel("Peaks with a probe (%)")
ax.legend(handles=[Patch(color=GRAY), Patch(color=GRAY, alpha=0.35)], labels=["probe inside the peak", "probe within 1 kb"], frameon=False,
          fontsize=7, loc="upper left", borderaxespad=0, handlelength=1.0)
title(ax, "a  Probe coverage")

ax = axes[1]
NAMES = {"inside peak": "inside", "1-250 bp": "<250 bp", "250-500 bp": "250-500 bp", "0.5-1 kb": "0.5-1 kb", "1-2 kb": "1-2 kb",
         "2-4 kb": "2-4 kb", "4-10 kb": "4-10 kb", "10-30 kb": "10-30 kb", "30-100 kb": "30-100 kb", "0.1-1 Mb": "0.1-1 Mb"}
for k, (cls, cls_label, color) in enumerate(reversed(CLASS)):
    d = dec[(dec.peak_class == cls) & (dec.bin != "other chromosome")]
    assert list(d.bin) == list(NAMES), list(d.bin)
    x = np.arange(len(d)) + (k - 0.5) * 0.12
    ax.errorbar(x, d.mean_r, yerr=[d.mean_r - d.mean_r_lo, d.mean_r_hi - d.mean_r], color=color, lw=1.3, marker="o", ms=3,
                elinewidth=0.9, label=cls_label.lower(), zorder=3)
ax.axhline(0, color=MUTED, lw=0.9, ls="--", zorder=1)  # the value for a probe on another chromosome
ax.set_xticks(np.arange(len(NAMES)), list(NAMES.values()), rotation=45, ha="right", rotation_mode="anchor", fontsize=7)
ax.set_ylim(-0.27, 0.04)
ax.set_xlabel("Distance from probe to peak")
ax.set_ylabel("Within-type r, accessibility\nvs. probe beta value")
ax.legend(frameon=False, fontsize=7, loc="lower right", borderaxespad=0.2)
title(ax, "b  Coupling by distance")

ax = axes[2]
SERIES = [("full", "Sequence network", BLUE), ("noprobe", "Network without probes", AQUA), ("nopc", "Network without PCs", YELLOW),
          ("M1", "Ridge, probes", MAGENTA), ("M1pc", "Ridge, probes + 20 PCs", ORANGE)]
x = np.arange(len(BINS))
for k, (m, label, color) in enumerate(SERIES):
    v = np.array([model_r(res, "fold", m, "autosomes, " + b) for b in BINS])
    off = (k - 2) * 0.05
    ax.plot(x + off, v[:, 0], color=color, lw=1.4, marker="o", ms=3, label=label, zorder=3)
    ax.vlines(x + off, v[:, 1], v[:, 2], color=color, lw=0.9, zorder=2)
ax.set_xticks(x, ["inside\npeak", "<1 kb", "1-4 kb", "none\n<4 kb"], fontsize=7)
ax.set_xlabel("Nearest 450K probe")
ax.set_ylabel("Median within-type r\n(held-out patients)")
ax.set_ylim(0, 0.34)
title(ax, "c  Models by distance")
for a in axes:
    style(a)
fig.legend(*axes[2].get_legend_handles_labels(), frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.23),
           ncol=5, handlelength=1.4, columnspacing=1.1, handletextpad=0.5)
save(fig, "local_methylation")

# ---------- ladder ----------
fig = plt.figure(figsize=(6.92, 3.4))  # the row labels add about 1.45 in on the left
gs = fig.add_gridspec(2, 2, height_ratios=[11, 6.2], hspace=0.7, wspace=0.08)
axes = [fig.add_subplot(gs[0, 0])]
axes.append(fig.add_subplot(gs[0, 1], sharey=axes[0]))
ypos = np.arange(len(LADDER))[::-1]
for ax, split, panel in zip(axes, SPLITS, ["a  Held-out patients", "b  Held-out cancer types"]):
    for y, (label, color, vals, rep) in zip(ypos, LADDER):
        v = vals[split]
        ax.barh(y, v[0], height=0.64, color=color, zorder=2)
        ax.plot([v[1], v[2]], [y, y], color=INK, lw=0.9, zorder=3)
        ax.text(max(v[0], v[2]) + 0.015, y, f"{v[0]:.2f}", va="center", ha="left", fontsize=7, color=INK)
        if split == "fold" and rep is not None:
            r = row(repl, part="A", quantity="within_type_r", peak_set="all", model=rep)
            ax.plot(r.value, y, marker="o", ms=4.5, mfc="white", mec=INK, mew=0.9, ls="none", zorder=4)
    title(ax, panel)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Median within-type r")
    ax.spines["left"].set_visible(False)
    style(ax, "x")
axes[0].set_yticks(ypos, [SHORT[label] for label, *_ in LADDER], fontsize=7.5)
axes[0].set_ylim(-0.6, len(LADDER) - 0.4)
plt.setp(axes[1].get_yticklabels(), visible=False)
axes[0].text(0.99, 0.03, "open circles: 20,000 peaks\noutside the test regions", transform=axes[0].transAxes, fontsize=7, color=INK, ha="right", va="bottom")

ax = fig.add_subplot(gs[1, :])
share = own[(own.peaks == "test") & (own.cohort == "tumors with two libraries") & (own.metric == "share of repeatable within-type variance explained")]
SHARE = [  # (ladder label, model, local copy number, color, also shown with input and target from different libraries)
    ("Own accessibility + own peaks within 10 kb", OWN_REG[0], "no", GRAY, True),
    ("Own accessibility, other chromosomes", OWN_WIDE[0], "no", GRAY, True),
    ("Methylation + RNA-seq kernels + copy number", "Kmrcn", "yes", ORANGE, False),
    ("Methylation + RNA-seq kernels", "Kmr", "no", ORANGE, False),
    ("Ridge, nearest probes + 20 PCs", "M1pc", "no", ORANGE, False),
]
ypos = np.arange(len(SHARE))[::-1]
for y, (label, m, cn, color, apart) in zip(ypos, SHARE):
    bars = [("merged input, merged target", 0.0, dict(color=color))]
    if apart:
        bars = [("merged input, merged target", 0.21, dict(color=color)),
                ("library 1 input, library 2 target", -0.21, dict(color="white", edgecolor=color, hatch="////", lw=0.8))]
    shown, right = [], 0.0
    for io, dy, kw in bars:
        v = triple(row(share, model=m, local_copy_number=cn, input_and_target=io))
        h = 0.38 if apart else 0.64
        ax.barh(y + dy, v[0], height=h, zorder=2, **kw)
        ax.plot([v[1], v[2]], [y + dy, y + dy], color=INK, lw=0.9, zorder=3)
        shown.append(f"{v[0]:.2f}")
        right = max(right, v[2])
    ax.text(right + 0.012, y, " / ".join(shown), va="center", ha="left", fontsize=7, color=INK)
ax.set_yticks(ypos, [SHORT[s[0]] for s in SHARE], fontsize=7.5)
ax.set_ylim(-0.6, len(SHARE) - 0.4)
ax.set_xlim(0, 1.0)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel("Share of repeatable within-type variance explained (held-out patients)")
ax.spines["left"].set_visible(False)
ax.legend(handles=[Patch(color=GRAY), Patch(facecolor="white", edgecolor=GRAY, hatch="////")],
          labels=["libraries merged (first value)", "different libraries (second value)"],
          frameon=False, fontsize=7, loc="lower right", borderaxespad=0.1)
style(ax, "x")
title(ax, "c  Repeatable variance explained")
fig.align_ylabels()
save(fig, "ladder")

# ---------- dosage ----------
chrom_tab = read("cn_chromosomes.tsv")
brk = read("cn_breakpoints.tsv")
dex = read("dosage_exact.tsv")
fig, axes = plt.subplots(1, 3, figsize=(7.97, 1.95), gridspec_kw={"width_ratios": [1.05, 1.05, 0.8], "wspace": 0.42})
ax = axes[0]
x = np.arange(len(chrom_tab))
ax.bar(x - 0.2, chrom_tab.r_same_chromosome, 0.38, color=BLUE, label="same chromosome", zorder=2)
ax.bar(x + 0.2, chrom_tab.r_other_chromosomes_median, 0.38, color=GRAY, label="other chromosomes", zorder=2)
ax.set_xticks(x[::3], [c[3:] for c in chrom_tab.chrom[::3]], fontsize=7)
ax.set_xlabel("Chromosome")
ax.set_ylabel("Within-type r")
ax.set_ylim(-0.1, 1.3)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
ax.legend(frameon=False, fontsize=7, loc="upper left", borderaxespad=0, handlelength=1.2)
title(ax, "a  Each autosome")

ax = axes[1]  # accessibility around copy-number breakpoints, in the distance bins of 26_cn_breakpoints.py
xb = np.arange(len(brk))
edges = list(brk.bin_start_kb) + [brk.bin_end_kb.iloc[-1]]
ax.axvline(edges.index(0) - 0.5, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
ax.step(np.arange(len(brk) + 1) - 0.5, np.r_[brk.exp.where(brk.bin_start_kb >= 0, 0), brk.exp.iloc[-1]], where="post", color=MUTED,
        lw=1, ls="--", label="dosage expectation", zorder=2)
ax.errorbar(xb, brk.placebo, yerr=[brk.placebo - brk.placebo_lo, brk.placebo_hi - brk.placebo], fmt="s", ms=2.2, lw=0.7, color=GRAY,
            label="control tumor", zorder=3)
ax.errorbar(xb, brk.obs, yerr=[brk.obs - brk.obs_lo, brk.obs_hi - brk.obs], fmt="o", ms=2.6, lw=0.9, color=BLUE,
            label="tumor with breakpoint", zorder=4)
show = [-1000, -100, 0, 100, 1000]
ax.set_xticks([edges.index(e) - 0.5 for e in show], [f"{e:g}" for e in show], fontsize=7)
ax.set_xlabel("Distance from breakpoint (kb),\nlow- to high-copy side")
ax.set_ylabel("Change per unit log ratio")
ax.set_ylim(-0.08, 1.3)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
ax.legend(frameon=False, fontsize=7, loc="upper left", borderaxespad=0, handlelength=1.2, handletextpad=0.4)
title(ax, "b  At breakpoints")

ax = axes[2]
RATIO = [("All", "all"), ("Gains", "gain"), ("Losses", "loss")]
for i, (label, kind) in enumerate(RATIO):
    v = triple(row(dex, part="breakpoints", quantity=f"all peaks, all tumors: {kind}", expectation="exact"), "observed_over_expected")
    ax.bar(i, v[0], width=0.7, color=BLUE, zorder=2)
    ax.vlines(i, v[1], v[2], color=INK, lw=0.9, zorder=3)
    ax.text(i, 0.04, f"{v[0]:.2f}", ha="center", va="bottom", fontsize=7, color="white", zorder=4)
ax.axhline(1, color=MUTED, lw=1, ls="--", zorder=1)
ax.set_xticks(range(len(RATIO)), [r[0] for r in RATIO], fontsize=7.5)
ax.set_xlim(-0.6, len(RATIO) - 0.4)
ax.set_ylim(0, 1.4)
ax.set_xlabel("Breakpoints")
ax.set_ylabel("Observed / expected change")
title(ax, "c  Gains and losses")
for a in axes:
    style(a)
save(fig, "dosage")

# ---------- samples ----------
comp = read("sample_composition.tsv")
agree = read("sample_agreement.tsv")
sub = read("prediction_by_composition_subsets.tsv")
summ = read("regions_summary.tsv")
fig = plt.figure(figsize=(6.8, 2.6))
W, H = fig.get_size_inches()
# panel b has its row labels on the left, so the three panels are placed by hand (left edge and width in inches)
axes = [fig.add_axes([left / W, 0.45 / H, width / W, 1.85 / H]) for left, width in [(0.45, 1.4), (3.2, 1.45), (5.47, 1.15)]]
ax = axes[0]
fit = comp[comp.fitted]
low = (fit.atac_fraction / fit.purity_array < 0.6).to_numpy()
ax.plot([0, 1], [0, 1], color=MUTED, lw=0.9, ls="--", zorder=1)
ax.scatter(fit.purity_array[~low], fit.atac_fraction[~low], s=9, color=BLUE, alpha=0.8, lw=0, label="ratio 0.6 or above", zorder=3)
ax.scatter(fit.purity_array[low], fit.atac_fraction[low], s=9, color=ORANGE, alpha=0.9, lw=0, label="ratio below 0.6", zorder=3)
r = row(agree, kind="across samples", comparison="cancer fraction: ATAC-seq fit against ABSOLUTE purity")
ax.text(0.03, 0.83, f"r = {r.within_type_r:.2f} ({r.ci_lo:.2f} to {r.ci_hi:.2f})", transform=ax.transAxes, fontsize=7, color=INK, va="top")
ax.set_xlim(0, 1.02)
ax.set_ylim(-0.03, 2.1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "", "0.5", "", "1"])
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xlabel("Array purity (ABSOLUTE)")
ax.set_ylabel("ATAC-seq cancer-cell fraction")
ax.legend(frameon=False, fontsize=7, loc="upper left", borderaxespad=0, handletextpad=0.1, markerscale=1.4, labelspacing=0.3)
title(ax, "a  Tumor content")

ax = axes[1]  # one row per model, one bar per class of tumors. The classes are named beside the bars of the first row.
CLASSES = [("all tumors", "all tumors", GRAY), ("ratio 0.8 to 1.2", "ratio 0.8 to 1.2", AQUA), ("ratio below 0.6", "ratio below 0.6", ORANGE)]
MODELS = [("Ridge, probes\n+ 20 PCs", "M1pc"), ("Methylation\n+ RNA-seq", "Kmr"),  # the short names of the ladder, on two lines
          ("Methylation + RNA-seq\n+ copy number", "Kmrcn"), ("Reference,\nother chromosomes", "Otw")]
for j, (label, m) in enumerate(MODELS):
    for k, (cls_label, cls, color) in enumerate(CLASSES):
        y = -j + (1 - k) * 0.27
        v = triple(row(sub, subset=cls, model=m, form="same deviations"), "within_type_r")
        ax.barh(y, v[0], height=0.25, color=color, zorder=2)
        ax.plot([v[1], v[2]], [y, y], color=INK, lw=0.8, zorder=3)
        ax.text(v[2] + 0.02, y, f"{v[0]:.2f}" + (f"  {cls_label}" if j == 0 else ""), va="center", ha="left", fontsize=7, color=INK)
ax.set_yticks(-np.arange(len(MODELS)), [label for label, _ in MODELS], fontsize=7.5)
ax.set_ylim(-len(MODELS) + 0.5, 0.5)
ax.set_xlim(0, 0.9)
ax.set_xticks([0, 0.3, 0.6])
ax.set_xlabel("Median within-type r")
ax.spines["left"].set_visible(False)
style(ax, "x")
title(ax, "b  Scores by ratio")

ax = axes[2]
pooled = summ[(summ.analysis == "cross-assay, real") & (summ.level == "raw")]
PIECES = [("itself", None), ("same\nregion", "ratio_same_region, pooled over patients (sum over sum)"),
          ("other\nregion", "ratio_other_region, pooled over patients (sum over sum)")]
for i, (label, measure) in enumerate(PIECES):
    if measure is None:  # the reference: agreement of a sample with itself, 1 by definition
        ax.bar(i, 1, width=0.62, color=GRAY, zorder=2)
        ax.text(i, 1.03, "1", ha="center", va="bottom", fontsize=7.5, color=INK)
        continue
    v = triple(row(pooled, measure=measure), "value", "lo", "hi")
    ax.bar(i, v[0], width=0.62, color=BLUE, zorder=2)
    ax.vlines(i, v[1], v[2], color=INK, lw=0.9, zorder=3)
    ax.text(i, v[2] + 0.03, f"{v[0]:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
ax.set_xticks(range(len(PIECES)), [p[0] for p in PIECES], fontsize=7)
ax.set_xlim(-0.6, len(PIECES) - 0.4)
ax.set_ylim(0, 1.2)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xlabel("Sample compared with")
ax.set_ylabel("Expression vs. accessibility,\nrelative to the same sample")
title(ax, "c  Tumor regions")
style(axes[0])
style(axes[2])
save(fig, "samples")

# ---------- appendix table of models ----------
TABLE = [("Reference values from the ATAC-seq sample itself", None)] + [(lab, vals) for lab, _, vals, _ in LADDER[:3]]
TABLE += [("Per-peak models on the arrays", None)] + [(lab, vals) for lab, _, vals, _ in LADDER[3:5]]
TABLE += [("Ridge, nearest probes + 20 PCs + copy number", {s: model_r(kern, s, "M1pccn") for s in SPLITS})]
TABLE += [(lab, vals) for lab, _, vals, _ in LADDER[5:10]]
TABLE += [("Sequence network", None), (LADDER[10][0], LADDER[10][2]), ("Sequence network + copy number", {s: model_r(kern, s, "fullcn") for s in SPLITS})]
# the two networks fit with the test peaks among their training peaks (held-out patients only)
cnnet = read("results_cn_network_fold.tsv")
TABLE += [("Sequence network, only tumors held out", {"fold": model_r(res, "fold", "fullseen"), "type_fold": None}),
          ("Sequence network + copy number, only tumors held out",
           {"fold": triple(row(cnnet, peak_set="autosomes", model="fullcnseen", metric="within_type_r"), "median"), "type_fold": None})]
BIG_MODEL.update({"Ridge, nearest probes + 20 PCs + copy number": "M1pccn", "Sequence network + copy number": "fullcn"})
f3 = lambda v: f"{v[0]:.3f} ({v[1]:.3f} to {v[2]:.3f})"
n = {k: big[big.min_group_size == k].iloc[0] for k in [4, 5]}
lines = ["\\begin{tabular}{lcccc}", "\\hline",
         "Model & Held-out & Held-out & Held-out patients, & Held-out patients, \\\\",
         " & patients & cancer types & groups of 4 or more & groups of 5 or more \\\\",
         f" & & & ({n[4].groups} groups, {n[4].tumors} tumors) & ({n[5].groups} groups, {n[5].tumors} tumors) \\\\", "\\hline"]
for label, vals in TABLE:
    if vals is None:
        lines.append("\\multicolumn{5}{l}{\\textit{%s}} \\\\" % label)
        continue
    cells = ["--" if vals[s] is None else f3(vals[s]) for s in SPLITS]
    for k in [4, 5]:
        m = BIG_MODEL.get(label)
        cells.append("--" if m is None else f3(triple(row(big, min_group_size=k, model=m), "within_type_r")))
    lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
lines += ["\\hline", "\\end{tabular}"]
with open("paper/table_models.tex", "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
