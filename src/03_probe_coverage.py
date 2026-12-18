# Probe coverage of the peaks: distance from each peak to its nearest 450K probe, and the correlation
# across tumors between a peak's accessibility and that probe's beta value.
# It shows how many peaks the 450K array covers at all, and how strongly the nearest probe tracks accessibility.
# Run from the repo root: .venv/bin/python src/03_probe_coverage.py   (after 02_cohort.py; the figures/ folder must exist)
#
# Coordinates: peak = [start, end) as given in the peak file, probe position = CpG_beg (0-based C of the CpG).
# Distance = 0 if the probe is inside the peak, else the gap in bp to the nearest peak edge.
# Correlation: nearest probe within 4 kb, pairwise complete, at least 50 tumors with a beta value.
# Reads  data/raw/TCGA-ATAC_PanCancer_PeakSet.txt, data/raw/HM450.hg38.manifest.tsv.gz, and data/processed/
#        {samples.tsv, meth.parquet, atac.parquet}
# Writes data/processed/peak_probe_distance.tsv, data/processed/peak_probe_corr.tsv,
#        figures/probe_distance.{pdf,png}, figures/corr_by_distance.{pdf,png}
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

RAW = "data/raw/"
OUT = "data/processed/"

# ---------- distance to the nearest probe ----------
peaks = pd.read_csv(RAW + "TCGA-ATAC_PanCancer_PeakSet.txt", sep="\t")
man = pd.read_csv(RAW + "HM450.hg38.manifest.tsv.gz", sep="\t", usecols=["CpG_chrm", "CpG_beg", "Probe_ID"])
probe_ids = pd.read_parquet(OUT + "meth.parquet", columns=["probe"]).probe
print("probes in manifest:", len(man), " with hg38 coordinate:", int(man.CpG_chrm.notna().sum()))
print("probes in meth.parquet:", len(probe_ids), " of those in manifest:", int(probe_ids.isin(man.Probe_ID).sum()))
man = man[man.CpG_chrm.notna() & man.Probe_ID.isin(probe_ids)]
print("probes used (in meth.parquet and with hg38 coordinate):", len(man))
print("peak chromosomes without any probe:", sorted(set(peaks.seqnames) - set(man.CpG_chrm)))

peaks["nearest_probe"] = ""
peaks["distance"] = np.nan
peaks["n_probes_4kb"] = 0
for chrom, pk in peaks.groupby("seqnames"):
    pr = man[man.CpG_chrm == chrom].sort_values("CpG_beg")
    if len(pr) == 0:
        continue
    pos = pr.CpG_beg.values.astype(np.int64)
    ids = pr.Probe_ID.values
    start = pk.start.values
    last = pk.end.values - 1  # last base of the peak
    i = np.searchsorted(pos, start)  # first probe at or right of the peak start
    left = np.clip(i - 1, 0, len(pos) - 1)
    right = np.clip(i, 0, len(pos) - 1)
    d_left = np.where(i > 0, start - pos[left], np.inf)
    d_right = np.where(i < len(pos), np.maximum(pos[right] - last, 0), np.inf)
    use_right = d_right <= d_left
    peaks.loc[pk.index, "nearest_probe"] = np.where(use_right, ids[right], ids[left])
    peaks.loc[pk.index, "distance"] = np.where(use_right, d_right, d_left)
    peaks.loc[pk.index, "n_probes_4kb"] = (np.searchsorted(pos, last + 4000, "right")
                                           - np.searchsorted(pos, start - 4000, "left"))

d = peaks.distance
bins = ["inside peak", "<1 kb", "1-4 kb", "none within 4 kb"]
peaks["bin"] = np.select([d == 0, d < 1000, d <= 4000], bins[:3], default=bins[3])
peaks["class"] = np.where(peaks.annotation == "Promoter", "promoter", "distal")
out = peaks.rename(columns={"seqnames": "chrom"})[
    ["name", "chrom", "start", "end", "annotation", "class", "nearest_probe", "distance", "bin", "n_probes_4kb"]]
out.to_csv(OUT + "peak_probe_distance.tsv", sep="\t", index=False, na_rep="NaN")

print("\npeaks per class:", peaks["class"].value_counts().to_dict())
counts = pd.crosstab(peaks["class"], peaks["bin"])[bins]
frac = counts.div(counts.sum(axis=1), axis=0)
print("\ncounts:\n", counts.to_string())
print("\nfractions by class:\n", frac.round(4).to_string())
print("\nall peaks:\n", peaks["bin"].value_counts(normalize=True)[bins].round(4).to_string())
print("\nfractions by raw annotation:\n",
      pd.crosstab(peaks.annotation, peaks["bin"], normalize="index")[bins].round(4).to_string())
print("\nmedian n probes within 4 kb by class:", peaks.groupby("class").n_probes_4kb.median().to_dict())

plt.rcParams.update({"font.size": 12})
fig, ax = plt.subplots(figsize=(4, 3.5))
x = np.arange(len(bins))
for k, (cls, color) in enumerate([("promoter", "#2a78d6"), ("distal", "#eb6834")]):
    n = int(counts.loc[cls].sum())
    ax.bar(x + (k - 0.5) * 0.4, frac.loc[cls], 0.38, color=color, label=f"{cls} (n={n:,})")
ax.set_xticks(x, ["inside\npeak", "<1 kb", "1-4 kb", "none\n<4 kb"])
ax.set_xlabel("Distance to nearest 450K probe")
ax.set_ylabel("Fraction of peaks")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
fig.savefig("figures/probe_distance.pdf")
fig.savefig("figures/probe_distance.png", dpi=200)
plt.close(fig)

# ---------- correlation with the nearest probe ----------
s = pd.read_csv(OUT + "samples.tsv", sep="\t")
d = pd.read_csv(OUT + "peak_probe_distance.tsv", sep="\t")
d = d[d.distance <= 4000].reset_index(drop=True)
meth = pd.read_parquet(OUT + "meth.parquet").set_index("probe")[s.meth_col]
atac = pd.read_parquet(OUT + "atac.parquet")[s.atac_col]
print("peaks with a probe within 4 kb:", len(d))


def row_pearson(x, y):
    # x, y: (n, samples) with NaN at the same positions; Pearson r per row over non-NaN entries
    x = x - np.nanmean(x, axis=1, keepdims=True)
    y = y - np.nanmean(y, axis=1, keepdims=True)
    num = np.nansum(x * y, axis=1)
    den = np.sqrt(np.nansum(x * x, axis=1) * np.nansum(y * y, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


pearson = np.full(len(d), np.nan)
spearman = np.full(len(d), np.nan)
n_used = np.zeros(len(d), dtype=int)
step = 50000
for a in range(0, len(d), step):
    x = meth.loc[d.nearest_probe[a:a + step]].values.astype(np.float64)
    y = atac.loc[d.name[a:a + step]].values.astype(np.float64)
    y[np.isnan(x)] = np.nan  # pairwise-complete (ATAC has no NaN)
    n = (~np.isnan(x)).sum(axis=1)
    ok = n >= 50
    n_used[a:a + step] = n
    pearson[a:a + step][ok] = row_pearson(x[ok], y[ok])
    spearman[a:a + step][ok] = row_pearson(rankdata(x[ok], axis=1, nan_policy="omit"),
                                           rankdata(y[ok], axis=1, nan_policy="omit"))
    print("done", min(a + step, len(d)), flush=True)

d["n_tumors"] = n_used
d["pearson"] = pearson
d["spearman"] = spearman
d[["name", "class", "annotation", "nearest_probe", "distance", "bin", "n_tumors", "pearson", "spearman"]].to_csv(
    OUT + "peak_probe_corr.tsv", sep="\t", index=False, na_rep="NaN")

print("peaks with < 50 non-NaN tumors (no r):", int((n_used < 50).sum()))
print("peaks with n>=50 but undefined r (zero variance):", int(((n_used >= 50) & np.isnan(pearson)).sum()))
bins = ["inside peak", "<1 kb", "1-4 kb"]
ok = d[d.pearson.notna()]
summ = ok.groupby(["class", "bin"]).agg(n=("pearson", "size"), median_pearson=("pearson", "median"),
                                         median_spearman=("spearman", "median"))
print(summ.round(4).to_string())
print("overall median pearson %.4f spearman %.4f" % (ok.pearson.median(), ok.spearman.median()))

plt.rcParams.update({"font.size": 12})
fig, ax = plt.subplots(figsize=(4, 3.5))
for k, (cls, color) in enumerate([("promoter", "#2a78d6"), ("distal", "#eb6834")]):
    data = [ok.pearson[(ok["class"] == cls) & (ok["bin"] == b)].values for b in bins]
    pos = np.arange(len(bins)) + (k - 0.5) * 0.4
    v = ax.violinplot(data, positions=pos, widths=0.36, showextrema=False)
    for body in v["bodies"]:
        body.set_facecolor(color)
        body.set_alpha(0.75)
    ax.scatter(pos, [np.median(x) for x in data], color="black", s=14, zorder=3)
    ax.bar(0, 0, color=color, label=cls)  # legend handle
ax.axhline(0, color="gray", lw=0.8, zorder=0)
ax.set_xticks(np.arange(len(bins)), ["inside\npeak", "<1 kb", "1-4 kb"])
ax.set_xlabel("Distance to nearest 450K probe")
ax.set_ylabel("Pearson r (beta vs. accessibility)")
ax.set_ylim(-1, 1)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=10, loc="upper right", ncols=2)
fig.tight_layout()
fig.savefig("figures/corr_by_distance.pdf")
fig.savefig("figures/corr_by_distance.png", dpi=200)
