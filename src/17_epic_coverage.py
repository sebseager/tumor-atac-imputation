# Probe coverage of the ATAC-seq peaks by denser Infinium arrays (EPIC, EPIC v2), next to the 450K array.
# Run from the repo root: .venv/bin/python src/17_epic_coverage.py   (seconds, CPU)
#
# Reads the Zhou et al. hg38 manifests in data/raw/ (HM450, EPIC, and EPICv2, all downloaded by 01_download.sh from
#   https://github.com/zhou-lab/InfiniumAnnotationData/raw/main/Anno/{HM450,EPIC,EPICv2}/{name}.hg38.manifest.tsv.gz),
# data/processed/enformer/peaks.tsv, and data/processed/arrays/probes.tsv (the 450K probes the models use).
# Distance is defined as in 03_probe_coverage.py: 0 if the probe (CpG_beg) lies inside the peak [start, end),
# otherwise the gap in bp to the nearest peak edge. Arrays are compared on their designed content: every cg probe
# with an hg38 coordinate on chr1-22 or X, each CpG position counted once. "450K, as used" is the subset in the
# PanCanAtlas beta matrix (probes.tsv), which is what the paper's coverage numbers refer to. Quality masks would
# remove some designed probes on every array (the PanCanAtlas matrix keeps 82% of the 450K cg probes).
# Writes data/processed/epic_coverage.tsv: per array and peak class, the fraction of peaks by distance to the
# nearest probe (the four distance bins of common.BINS, and cumulative fractions within 0, 250, 500, 1000, and 4000 bp), and
# the median number of probes inside a peak among peaks with at least one.
import numpy as np
import pandas as pd

RAW, OUT = "data/raw/", "data/processed/"
CHROMS = [f"chr{c}" for c in list(range(1, 23)) + ["X"]]
peaks = pd.read_csv(OUT + "enformer/peaks.tsv", sep="\t")
peaks["cls"] = np.where(peaks.annotation == "Promoter", "promoter", "distal")
assert peaks.chrom.isin(CHROMS).all()


def manifest(name):
    m = pd.read_csv(RAW + f"{name}.hg38.manifest.tsv.gz", sep="\t", usecols=["CpG_chrm", "CpG_beg", "Probe_ID"])
    m = m[m.Probe_ID.str.startswith("cg") & m.CpG_chrm.isin(CHROMS)]
    return m.rename(columns={"CpG_chrm": "chrom", "CpG_beg": "pos"})[["chrom", "pos"]].drop_duplicates()


used = pd.read_csv(OUT + "arrays/probes.tsv", sep="\t")[["chrom", "pos"]]
arrays = {"450K, as used": used, "450K": manifest("HM450"), "EPIC": manifest("EPIC"), "EPIC v2": manifest("EPICv2")}

rows = []
for name, pr in arrays.items():
    d = np.full(len(peaks), np.inf)
    n_in = np.zeros(len(peaks), int)
    for c, pk in peaks.groupby("chrom"):
        pos = np.sort(pr.pos[pr.chrom == c].to_numpy(dtype=np.int64))
        start, last = pk.start.to_numpy(), pk.end.to_numpy() - 1
        i = np.searchsorted(pos, start)  # first probe at or right of the peak start
        d_left = np.where(i > 0, start - pos[np.clip(i - 1, 0, len(pos) - 1)], np.inf)
        d_right = np.where(i < len(pos), np.maximum(pos[np.clip(i, 0, len(pos) - 1)] - last, 0), np.inf)
        d[pk.index] = np.minimum(d_left, d_right)
        n_in[pk.index] = np.searchsorted(pos, last, "right") - i
    assert ((d == 0) == (n_in > 0)).all()
    for cls in ["promoter", "distal", "all"]:
        m = np.ones(len(peaks), bool) if cls == "all" else (peaks.cls == cls).to_numpy()
        dm = d[m]
        rows.append({"array": name, "cg_probes": len(pr), "peak_class": cls, "n_peaks": int(m.sum()),
                     "inside": (dm == 0).mean(), "lt_1kb": ((dm > 0) & (dm < 1000)).mean(), "1_to_4kb": ((dm >= 1000) & (dm <= 4000)).mean(),
                     "none_within_4kb": (dm > 4000).mean(),
                     **{f"within_{k}bp": (dm <= k).mean() for k in [250, 500, 1000, 4000]},
                     "median_probes_inside_if_any": float(np.median(n_in[m][n_in[m] > 0]))})
res = pd.DataFrame(rows)
res.to_csv(OUT + "epic_coverage.tsv", sep="\t", index=False, float_format="%.4f")
pd.set_option("display.width", 250)
print(res.round(4).to_string(index=False))
