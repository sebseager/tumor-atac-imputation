# Arrays and tables that every model reads, in one fixed order:
#   peaks  = rows of data/processed/enformer/peaks.tsv (written by 04_enformer_embeddings.py when it starts)
#   tumors = rows of data/processed/samples.tsv
#   probes = cg probes with hg38 coordinates on chr1-22/X, sorted by chromosome then position
# Run from the repo root: .venv/bin/python src/05_arrays.py   (about 1 minute; after 03_probe_coverage.py and the
# start of 04_enformer_embeddings.py)
#
# Reads  data/processed/{samples.tsv, enformer/peaks.tsv, atac.parquet, meth.parquet, peak_probe_distance.tsv},
#        data/raw/HM450.hg38.manifest.tsv.gz, data/raw/TCGA-ATAC_PanCancer_PeakSet.txt, data/raw/hg38.fa, and
#        data/raw/corces_s1/DataS1.xlsx
# Writes data/processed/arrays/
#   atac.npy         (n_peaks, 332) float32, log2 accessibility
#   meth.npy         (n_probes, 332) float32, beta values, NaN = missing
#   probes.tsv       probe, chrom, pos (pos = CpG_beg, as in 03_probe_coverage.py)
#   peak_probes.npz  idx (n_peaks, 10) int32: rows of meth.npy for the 10 nearest probes within 4 kb, -1 = no probe
#                    offset (n_peaks, 10) int32: probe position minus peak midpoint (bp)
#                    dist (n_peaks,) int32: distance from the peak to its nearest probe, 0 inside the peak, -1 if none within 4 kb
# and data/processed/
#   type_folds.tsv     folds for the held-out cancer type split (cancer_type, n, group, type_fold). Five folds of whole
#                      cancer types. Related types are kept together, so a held-out type has no close relative in
#                      training. Related = the two types' mean accessibility profiles correlate above 0.4 (20,000 most
#                      variable peaks, each peak centered across tumors). Types are grouped by single linkage on that
#                      rule. Groups go to folds largest first, each to the currently smallest fold.
#   peak_features.tsv  name, gc (fraction of G or C in the 501 bp peak, from the peak-set file), cpg (CG dinucleotides
#                      per bp, from hg38), promoter (1 if annotated Promoter). The peak-set "score" column is not
#                      used: it was computed from all samples, test tumors included.
#   atac_qc.tsv        per-tumor ATAC-seq quality scores from Data S1 of Corces et al. 2018 (sheet "Sequencing
#                      Statistics", one row per library): tss (TSS enrichment score), frip (fraction of reads in
#                      peaks), log10_reads (deduplicated reads), dup_frac (duplicates / aligned reads), mito_frac
#                      (mitochondrial / trimmed reads), n_libraries, batch. A tumor's value is the mean over its
#                      technical replicates (libraries of the same tissue piece).
import os

import numpy as np
import pandas as pd
from pyfaidx import Fasta

# ---------- accessibility, betas, and the nearest probes of each peak ----------
K, MAXD = 10, 4000
OUT = "data/processed/arrays/"
os.makedirs(OUT, exist_ok=True)

samples = pd.read_csv("data/processed/samples.tsv", sep="\t")
peaks = pd.read_csv("data/processed/enformer/peaks.tsv", sep="\t")
chroms = list(peaks.chrom.unique())

atac = pd.read_parquet("data/processed/atac.parquet")
Y = atac.loc[peaks.name, samples.atac_col].to_numpy(dtype=np.float32)
assert Y.shape == (len(peaks), len(samples)) and not np.isnan(Y).any()
np.save(OUT + "atac.npy", Y)
print("atac", Y.shape)
del atac, Y

man = pd.read_csv("data/raw/HM450.hg38.manifest.tsv.gz", sep="\t", usecols=["CpG_chrm", "CpG_beg", "Probe_ID"])
man = man[man.Probe_ID.str.startswith("cg") & man.CpG_chrm.isin(chroms)]
meth = pd.read_parquet("data/processed/meth.parquet").set_index("probe")
man = man[man.Probe_ID.isin(meth.index)].copy()
man["chrom"] = pd.Categorical(man.CpG_chrm, chroms, ordered=True)
man = man.sort_values(["chrom", "CpG_beg"]).reset_index(drop=True)
B = meth.loc[man.Probe_ID, samples.meth_col].to_numpy(dtype=np.float32)
np.save(OUT + "meth.npy", B)
man.rename(columns={"Probe_ID": "probe", "CpG_beg": "pos"})[["probe", "chrom", "pos"]].to_csv(OUT + "probes.tsv", sep="\t", index=False)
print("meth", B.shape, "| NaN fraction %.5f" % np.isnan(B).mean())

# nearest probes per peak. Distance as in 03_probe_coverage.py: 0 inside the peak, else the gap to the nearest peak edge.
idx = np.full((len(peaks), K), -1, dtype=np.int32)
offset = np.zeros((len(peaks), K), dtype=np.int32)
dist = np.full(len(peaks), -1, dtype=np.int32)
for c in chroms:
    prow = np.where(man.chrom == c)[0]
    ppos = man.CpG_beg.to_numpy()[prow]
    for i in np.where(peaks.chrom == c)[0]:
        s, e = peaks.start[i], peaks.end[i]
        lo, hi = np.searchsorted(ppos, s - MAXD), np.searchsorted(ppos, e - 1 + MAXD, side="right")
        if hi == lo:
            continue
        d = np.maximum(np.maximum(s - ppos[lo:hi], ppos[lo:hi] - (e - 1)), 0)
        near = np.argsort(d, kind="stable")[:K]
        idx[i, :len(near)] = prow[lo + near]
        offset[i, :len(near)] = ppos[lo + near] - (s + e) // 2
        dist[i] = d[near[0]]
    print(c, "done", flush=True)
np.savez(OUT + "peak_probes.npz", idx=idx, offset=offset, dist=dist)

n = (idx >= 0).sum(axis=1)
print("peaks with 0 / 1-9 / 10 probes:", int((n == 0).sum()), int(((n > 0) & (n < K)).sum()), int((n == K).sum()))
# comparison with 03_probe_coverage.py (which also counts the non-cg probes, so small differences are expected)
audit =pd.read_csv("data/processed/peak_probe_distance.tsv", sep="\t").set_index("name").loc[peaks.name]
audit_none = (audit["bin"] == "none within 4 kb").to_numpy()
print("no probe within 4 kb: here", int((dist < 0).sum()), "| 03_probe_coverage.py", int(audit_none.sum()), "| disagree", int((audit_none != (dist < 0)).sum()))
del meth, B, man, audit

# ---------- folds for the held-out cancer type split ----------
THR = 0.4
samples = pd.read_csv("data/processed/samples.tsv", sep="\t")
Y = np.load("data/processed/arrays/atac.npy")
top = np.sort(np.argsort(Y.var(axis=1))[-20000:])
Yt = Y[top] - Y[top].mean(axis=1, keepdims=True)
types = sorted(samples.cancer_type.unique())
n = samples.cancer_type.value_counts()
C = np.corrcoef(np.column_stack([Yt[:, (samples.cancer_type == t).to_numpy()].mean(axis=1) for t in types]).T)

lab = list(range(len(types)))
for i in range(len(types)):
    for j in range(i):
        if C[i, j] > THR:
            a, b = lab[i], lab[j]
            lab = [a if x == b else x for x in lab]
groups = {}
for t, l in zip(types, lab):
    groups.setdefault(l, []).append(t)
groups = sorted(groups.values(), key=lambda v: (-n[v].sum(), v))

size, fold, name = [0] * 5, {}, {}
for v in groups:
    f = int(np.argmin(size))
    size[f] += int(n[v].sum())
    for t in v:
        fold[t], name[t] = f, "+".join(v)
out = pd.DataFrame({"cancer_type": types, "n": n[types].to_numpy(), "group": [name[t] for t in types], "type_fold": [fold[t] for t in types]})
out.to_csv("data/processed/type_folds.tsv", sep="\t", index=False)

print("groups of related types:", [v for v in groups if len(v) > 1])
print("fold sizes:", size)
print({f: [t for t in types if fold[t] == f] for f in range(5)})
near = [max(C[i, j] for j in range(len(types)) if fold[types[j]] != fold[types[i]]) for i in range(len(types))]
print("highest correlation between a type and any type outside its fold: mean %.2f, max %.2f" % (np.mean(near), max(near)))
near_any = [max(C[i, j] for j in range(len(types)) if j != i) for i in range(len(types))]
print("for reference, highest correlation to any other type: mean %.2f, max %.2f" % (np.mean(near_any), max(near_any)))
del Y, Yt

# ---------- simple sequence descriptors of each peak ----------
peaks = pd.read_csv("data/processed/enformer/peaks.tsv", sep="\t")
raw = pd.read_csv("data/raw/TCGA-ATAC_PanCancer_PeakSet.txt", sep="\t").set_index("name").loc[peaks.name]
assert (raw.start.to_numpy() == peaks.start.to_numpy()).all()
fa = Fasta("data/raw/hg38.fa", as_raw=True)
cpg = np.empty(len(peaks))
gc = np.empty(len(peaks))
for c, g in peaks.groupby("chrom"):
    seq = fa[c][:].upper()
    for i, s, e in zip(g.index, g.start, g.end):
        w = seq[s:e]  # 501 bp. This convention reproduces the peak-set percentGC exactly.
        cpg[i] = w.count("CG") / len(w)
        gc[i] = (w.count("G") + w.count("C")) / len(w)
print("peak length: %d | GC recomputed vs. peak-set percentGC: r = %.4f, max abs diff %.4f" % (len(w), np.corrcoef(gc, raw.percentGC)[0, 1], np.abs(gc - raw.percentGC.to_numpy()).max()))
out = pd.DataFrame({"name": peaks.name, "gc": raw.percentGC.to_numpy(), "cpg": cpg, "promoter": (peaks.annotation == "Promoter").astype(int)})
out.to_csv("data/processed/peak_features.tsv", sep="\t", index=False, float_format="%.5f")
print(out.describe().round(3).to_string())

# ---------- ATAC-seq quality scores per tumor ----------
samples = pd.read_csv("data/processed/samples.tsv", sep="\t")
raw = pd.read_excel("data/raw/corces_s1/DataS1.xlsx", sheet_name="Sequencing Statistics", header=None)
head = int(np.where(raw[0] == "Library_Name")[0][0])
t = pd.read_excel("data/raw/corces_s1/DataS1.xlsx", sheet_name="Sequencing Statistics", header=head)
t["atac_col"] = t.Tissue_Barcode.str[:16]
t["log10_reads"] = np.log10(t.Final_DeDup_reads)
t["dup_frac"] = t.Picard_Duplicate_reads / t.Aligned_reads
t["mito_frac"] = t.Aligned_reads_rCRSd / t.Trimmed_reads
g = t.groupby("atac_col")
qc = pd.DataFrame({"tss": g.TSS_Enrichment_Score.mean(), "frip": g.FRIP.mean(), "log10_reads": g.log10_reads.mean(), "dup_frac": g.dup_frac.mean(),
                   "mito_frac": g.mito_frac.mean(), "n_libraries": g.size(), "batch": g.Batch_Number.first()})
out = qc.reindex(samples.atac_col)
assert out.notna().all().all(), "tumors without quality scores: %s" % out.index[out.isna().any(axis=1)].tolist()
out.insert(0, "sample15", samples.sample15.to_numpy())
out.to_csv("data/processed/atac_qc.tsv", sep="\t", index=False, float_format="%.5f")
print("libraries:", len(t), "| tumors matched:", len(out), "| libraries per tumor:", out.n_libraries.value_counts().to_dict(), "| batches:", out.batch.nunique())
print(out.drop(columns=["sample15", "batch"]).describe().round(3).to_string())
