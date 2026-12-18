# Integer copy number of the cancer cells at every peak, from the PanCanAtlas ABSOLUTE calls.
# Run from the repo root: .venv/bin/python src/32_absolute_copy_number.py   (about 1 minute, CPU, under 8 GB)
#
# 06_copy_number_arrays.py gives the log ratio of the bulk array sample, which mixes cancer and other cells.
# ABSOLUTE (Carter et al. 2012) resolved the same arrays into tumor purity, ploidy, and an integer copy number of
# the cancer cells for each segment. The integer does not depend on how many cancer cells a tissue piece holds,
# so it can be compared with any sample of the tumor (33_sample_composition.py).
# Reads data/processed/samples.tsv, enformer/peaks.tsv, arrays/cn.npy and cn_samples.tsv and
# data/raw/copy_number/files.tsv (06_copy_number_arrays.py), portions_assays.tsv (30_tissue_portions.py),
# data/raw/TCGA_absolute_purity.txt (01_download.sh), and two further public downloads (also in 01_download.sh):
#   data/raw/absolute/TCGA_mastercalls.abs_segtabs.fixed.txt   (253 MB, md5 585c8793730f294d7bf0144566bb37fa)
#       curl -L -o data/raw/absolute/TCGA_mastercalls.abs_segtabs.fixed.txt https://api.gdc.cancer.gov/data/0f4f5701-7b61-41ae-bda9-2805d1ca9781
#   data/raw/liftover/hg38ToHg19.over.chain.gz                  (1.2 MB, md5 ff3031d93792f4cbb86af44055efd903)
#       curl -L -o data/raw/liftover/hg38ToHg19.over.chain.gz https://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/hg38ToHg19.over.chain.gz
# The segments are in hg19 and the peaks in hg38, so each peak midpoint is lifted to hg19 with the chain (a point
# inside an aligned block maps by its offset; a point in a gap, or one that lands on another chromosome, is left
# out). Segments are matched to tumors by the 15-character sample barcode, the array sample of 06_copy_number_arrays.py.
# The papers behind the table (Carter et al. 2012; Taylor et al. 2018) do not state its genome build, the meaning
# of its columns, or the aliquot. Three checks from the files themselves:
#   build     segment ends against the chromosome lengths of hg19 and hg38.
#   columns   ABSOLUTE models the copy ratio of a segment with q copies in the cancer cells as
#             (purity q + 2 (1 - purity)) / (purity ploidy + 2 (1 - purity)). The log2 of this ratio, from the
#             table's Modal_Total_CN and the purity and ploidy of data/raw/TCGA_absolute_purity.txt, is compared
#             per segment with the mean masked array log ratio of the peaks in it (06_copy_number_arrays.py,
#             segments from the GDC, hg38). Agreement with a slope of 1 shows that Modal_Total_CN is the integer
#             copy number of the cancer cells, that the liftover is right, and that the GDC segments were not
#             adjusted for purity (the same comparison with purity set to 1 is printed beside it).
#   aliquot   the ABSOLUTE aliquot barcode (purity table) against the aliquot of the GDC copy-number file and the
#             portion of the methylation array (30_tissue_portions.py).
# Exclusions: 1,463 peaks whose midpoint does not lift to the same chromosome, and 14 tumors with no segments in
# the table, are NaN in the output.
# Writes data/processed/arrays/abs_cn.npz
#   total      (n_peaks, 332) float32  Modal_Total_CN of the segment over the lifted midpoint, NaN where none
#   subclonal  (n_peaks, 332) bool     the segment is flagged subclonal on either allele
# and data/processed/absolute_checks.tsv (the three checks)
import gzip

import numpy as np
import pandas as pd

P = "data/processed/"
samples = pd.read_csv(P + "samples.tsv", sep="\t")
peaks = pd.read_csv(P + "enformer/peaks.tsv", sep="\t")
mid, chrom = ((peaks.start + peaks.end) // 2).to_numpy(), peaks.chrom.to_numpy()

# aligned blocks of the chain file: target = hg38, query = hg19
blocks, len19, len38 = {}, {}, {}
with gzip.open("data/raw/liftover/hg38ToHg19.over.chain.gz", "rt") as fh:
    for line in fh:
        t = line.split()
        if not t:
            continue
        if t[0] == "chain":
            tname, tp, qname, qsize, qstrand, qp = t[2], int(t[5]), t[7], int(t[8]), t[9], int(t[10])
            len38[tname], len19[qname] = int(t[3]), qsize
        else:
            size = int(t[0])
            blocks.setdefault(tname, []).append((tp, tp + size, qname, qp, qstrand, qsize))
            if len(t) == 3:
                tp, qp = tp + size + int(t[1]), qp + size + int(t[2])
pos19 = np.full(len(peaks), -1)
for c in np.unique(chrom):
    b = sorted(blocks.get(c, []))
    st, en = np.array([x[0] for x in b]), np.array([x[1] for x in b])
    rows = np.where(chrom == c)[0]
    k = np.searchsorted(st, mid[rows], "right") - 1
    inside = (k >= 0) & (mid[rows] < en[np.maximum(k, 0)])
    for i, kk in zip(rows[inside], k[inside]):
        ts, _, qn, qs, strand, qsize = b[kk]
        if qn == c:  # same chromosome only
            pos19[i] = qs + mid[i] - ts if strand == "+" else qsize - (qs + mid[i] - ts) - 1
print("peaks", len(peaks), "| midpoints lifted to the same chromosome in hg19:", int((pos19 >= 0).sum()), "| left out:", int((pos19 < 0).sum()))

seg = pd.read_csv("data/raw/absolute/TCGA_mastercalls.abs_segtabs.fixed.txt", sep="\t", low_memory=False)
seg = seg[seg.Sample.isin(samples.sample15) & seg.Chromosome.notna()]
seg["chrom"] = "chr" + seg.Chromosome.astype(int).astype(str).replace("23", "X")
print("tumors with ABSOLUTE segments:", seg.Sample.nunique(), "of", len(samples), "| segments:", len(seg))
checks = []
longer = [c for c in seg.chrom.unique() if seg.End[seg.chrom == c].max() > len38[c]]
assert all(seg.End[seg.chrom == c].max() <= len19[c] for c in seg.chrom.unique())
print(f"build: every segment end lies within its hg19 chromosome; segments run past the end of the hg38 chromosome on {len(longer)} chromosomes ({', '.join(longer[:6])}, ...)")
checks.append(("build", "chromosomes with a segment past the hg38 end (none past the hg19 end)", len(longer)))

X = np.load(P + "arrays/cn.npy")  # masked array log ratio at each peak, GDC segments (hg38)
pp = pd.read_csv("data/raw/TCGA_absolute_purity.txt", sep="\t").set_index("array")
seg_rows = []  # per segment: tumor column, integer copies, subclonal, peaks, mean array log ratio
total = np.full((len(peaks), len(samples)), np.nan, np.float32)
subclonal = np.zeros((len(peaks), len(samples)), bool)
col = {s: j for j, s in enumerate(samples.sample15)}
for (s, c), g in seg.groupby(["Sample", "chrom"]):
    rows = np.where((chrom == c) & (pos19 >= 0))[0]
    g = g.sort_values("Start")
    st, en = g.Start.to_numpy(), g.End.to_numpy()
    k = np.searchsorted(st, pos19[rows], "right") - 1
    ok = (k >= 0) & (pos19[rows] <= en[np.maximum(k, 0)])
    total[rows[ok], col[s]] = g.Modal_Total_CN.to_numpy()[k[ok]]
    subclonal[rows[ok], col[s]] = ((g.Subclonal_HSCN_a1.to_numpy() > 0) | (g.Subclonal_HSCN_a2.to_numpy() > 0))[k[ok]]
    x = X[rows[ok], col[s]].astype(np.float64)
    fin = ~np.isnan(x)
    cnt, tot = np.bincount(k[ok][fin], minlength=len(g)), np.bincount(k[ok][fin], weights=x[fin], minlength=len(g))
    for i in np.where(cnt >= 50)[0]:
        seg_rows.append((col[s], g.Modal_Total_CN.to_numpy()[i], bool(subclonal[rows[ok][k[ok] == i][0], col[s]]), cnt[i], tot[i] / cnt[i]))
has = ~np.isnan(total).all(axis=0)
auto = chrom != "chrX"
print("autosomal peaks inside a segment, median over the tumors with calls: %.3f | of those, in a subclonal segment: %.3f"
      % (np.median((~np.isnan(total[auto][:, has])).mean(axis=0)), np.median(subclonal[auto][:, has].sum(axis=0) / (~np.isnan(total[auto][:, has])).sum(axis=0))))
v, n = np.unique(total[auto][:, has][~np.isnan(total[auto][:, has])], return_counts=True)
print("share of peak-by-tumor entries by integer copy number:", {int(a): round(float(b / n.sum()), 3) for a, b in zip(v, n) if b / n.sum() >= 0.001})
np.savez_compressed(P + "arrays/abs_cn.npz", total=total, subclonal=subclonal)

# ---------- columns: the array log ratio rebuilt from purity, ploidy, and the integer copies ----------
S = pd.DataFrame(seg_rows, columns=["j", "q", "subclonal", "n_peaks", "observed"])
S["purity"], S["ploidy"] = pp.purity.reindex(samples.sample15).to_numpy()[S.j], pp.ploidy.reindex(samples.sample15).to_numpy()[S.j]
S = S.dropna()
S["rebuilt"] = np.log2((S.purity * S.q + 2 * (1 - S.purity)) / (S.purity * S.ploidy + 2 * (1 - S.purity)))
S["rebuilt_pure"] = np.log2(np.maximum(S.q, 0.05) / S.ploidy)
for name, d in [("all segments", S), ("clonal segments", S[~S.subclonal]), ("subclonal segments", S[S.subclonal])]:
    for kind in ["rebuilt", "rebuilt_pure"]:
        slope = np.polyfit(d[kind], d.observed, 1)[0]
        print(f"columns, {name} with at least 50 peaks ({len(d)} in {d.j.nunique()} tumors), observed array log ratio against {kind}: "
              f"r = {np.corrcoef(d[kind], d.observed)[0, 1]:.3f}, slope {slope:.3f}, median absolute difference {np.median(np.abs(d[kind] - d.observed)):.3f}")
        checks.append(("columns", f"{name}: r of observed log ratio with {kind}", np.corrcoef(d[kind], d.observed)[0, 1]))
        checks.append(("columns", f"{name}: slope of observed log ratio on {kind}", slope))
        checks.append(("columns", f"{name}: median absolute difference from {kind}", np.median(np.abs(d[kind] - d.observed))))
per = S[~S.subclonal].groupby("j").apply(lambda d: np.corrcoef(d.rebuilt, d.observed)[0, 1] if len(d) >= 5 and d.rebuilt.std() > 0 else np.nan, include_groups=False).dropna()
print(f"columns, per tumor (clonal segments, at least 5): median r {per.median():.3f}, 5th percentile {per.quantile(.05):.3f}, tumors with r below 0.8: {int((per < 0.8).sum())} of {len(per)}")
checks += [("columns", "per tumor, clonal segments: median r", per.median()), ("columns", "per tumor: tumors with r below 0.8", int((per < 0.8).sum())), ("columns", "per tumor: tumors", len(per))]

# ---------- aliquot ----------
cn_info = pd.read_csv(P + "cn_samples.tsv", sep="\t").set_index("sample15")
files = pd.read_csv("data/raw/copy_number/files.tsv", sep="\t").drop_duplicates("file_name").set_index("file_name")
por = pd.read_csv(P + "portions_assays.tsv", sep="\t").set_index("sample15")
a = pd.DataFrame({"absolute": pp["sample"].reindex(samples.sample15).to_numpy()}, index=samples.sample15)
a["gdc_file"] = [files.aliquots.get(cn_info.file_name.get(s)) if isinstance(cn_info.file_name.get(s), str) else None for s in a.index]
a["meth_portion"], a["cn_portion"] = por.methylation.reindex(a.index), por.copy_number.reindex(a.index)
a = a[a.absolute.notna()]
a["abs_portion"] = a.absolute.str[13:19]  # vial and portion, as in portions_assays.tsv
print(f"aliquot: tumors with an ABSOLUTE call {len(a)} | same aliquot as the GDC copy-number file {int((a.absolute == a.gdc_file).sum())} "
      f"| same vial and portion as the methylation array {int((a.abs_portion == a.meth_portion).sum())} | as the copy-number array of 30_tissue_portions.py {int((a.abs_portion == a.cn_portion).sum())}")
print("   examples:", a[["absolute", "gdc_file", "meth_portion"]].head(3).to_dict("records"))
checks += [("aliquot", "tumors with an ABSOLUTE call", len(a)), ("aliquot", "same aliquot as the GDC copy-number file", int((a.absolute == a.gdc_file).sum())),
           ("aliquot", "same vial and portion as the methylation array", int((a.abs_portion == a.meth_portion).sum()))]
pd.DataFrame(checks, columns=["check", "quantity", "value"]).to_csv(P + "absolute_checks.tsv", sep="\t", index=False, float_format="%.4f")
