# Which piece of each tumor did each assay use, and do two pieces of one tumor share their accessibility pattern?
# Run from the repo root: .venv/bin/python -I src/30_tissue_portions.py   (after 19_replicate_ceiling.py; about 1 minute)
# Reads  data/processed/samples.tsv, enformer/peaks.tsv, peak_features.tsv, type_folds.tsv, arrays/atac_reps_test.npz
#        (19_replicate_ceiling.py), and data/raw/pancan_annotations/merged_sample_quality_annotations.tsv and
#        data/raw/TCGA_ATAC_identifier_mapping.txt (01_download.sh).
#
# 1. Portions. A TCGA tumor sample was cut into portions, and each assay used an aliquot of one portion. The
#    portion is in the barcode: TCGA-A7-A13F-01A-31-... is portion 31 of sample vial 01A. For each cohort tumor, the
#    portions behind the 450K array, RNA-seq, and the copy-number array come from the PanCanAtlas aliquot table
#    (merged_sample_quality_annotations.tsv, aliquots flagged Do_not_use left out), and the ATAC-seq portion from the
#    identifier mapping of Corces et al. 2018.
# 2. Donors with ATAC-seq on more than one portion (four donors). For each library, the deviation is its value minus
#    the cancer-type mean over OTHER donors (each donor's libraries averaged first), on autosomal test peaks.
#      levels      raw | local = raw minus the mean of the other autosomal test peaks within 1 Mb (holds copy number)
#                  | local_gc = local with peak GC content and peak strength (and their squares) regressed out
#      covariance  across peaks, between two libraries' deviations
#      ratio       mean covariance over library pairs from different portions of a donor, divided by the mean
#                  covariance over technical-replicate pairs (same portion). Reference: pairs of libraries from
#                  unrelated donors of the same cancer type, each with the type mean taken over the remaining donors.
#    Four donors, so this is descriptive, with no interval. CESC has 2 donors in all and so no type mean of its own.
#    Its reference is the mean over its group of related types (type_folds.tsv), which leaves the cancer type's own
#    profile in the deviation and pushes its ratio toward 1.
# Writes data/processed/portions_assays.tsv (one row per tumor), portions_donors.tsv (one row per donor and level),
#        portions_pairs.tsv (every library pair)
import numpy as np
import pandas as pd

P = "data/processed/"

# ---------- 1. the portion behind each assay ----------
samples = pd.read_csv(P + "samples.tsv", sep="\t")
ali = pd.read_csv("data/raw/pancan_annotations/merged_sample_quality_annotations.tsv", sep="\t",
                  usecols=["aliquot_barcode", "platform", "Do_not_use"], low_memory=False)
ali = ali[ali.Do_not_use.astype(str) != "True"]
ali["sample15"], ali["portion"] = ali.aliquot_barcode.str[:15], ali.aliquot_barcode.str[13:19]  # e.g. 01A-11
ASSAYS = {"methylation": ["HumanMethylation450"], "rna": ["IlluminaHiSeq_RNASeqV2", "IlluminaGA_RNASeqV2"], "copy_number": ["Genome_Wide_SNP_6"]}
idmap = pd.read_csv("data/raw/TCGA_ATAC_identifier_mapping.txt", sep="\t")
atac_portions = idmap.groupby(idmap.Case_ID.str[:15]).Case_ID.agg(lambda s: sorted(set(s.str[13:19])))
tab = pd.DataFrame({"sample15": samples.sample15, "atac": [";".join(atac_portions[s]) for s in samples.sample15]})
for name, platforms in ASSAYS.items():
    por = ali[ali.platform.isin(platforms)].groupby("sample15").portion.agg(lambda s: sorted(set(s)))
    tab[name] = [";".join(por[s]) if s in por.index else "" for s in samples.sample15]
tab.to_csv(P + "portions_assays.tsv", sep="\t", index=False)
split = lambda col: tab[col].str.split(";").map(lambda v: set(v) - {""})
A, M, R_, C = split("atac"), split("methylation"), split("rna"), split("copy_number")
print("cohort tumors:", len(tab), "| with a listed aliquot: methylation %d, RNA-seq %d, copy number %d" % ((M.str.len() > 0).sum(), (R_.str.len() > 0).sum(), (C.str.len() > 0).sum()))
for name, X in [("RNA-seq", R_), ("copy number", C)]:
    both = (M.str.len() > 0) & (X.str.len() > 0)
    print("methylation and %s from one portion: %d of %d tumors with both" % (name, sum(m == x for m, x in zip(M[both], X[both])), both.sum()))
other = (M.str.len() > 0)
print("ATAC-seq on a portion that no methylation aliquot used: %d of %d tumors with a methylation aliquot" % (sum(not (a & m) for a, m in zip(A[other], M[other])), other.sum()))
print("most common pairs (ATAC-seq portion | methylation portion):", (tab.atac + " | " + tab.methylation).value_counts().head(4).to_dict())

# ---------- 2. donors with ATAC-seq on more than one portion ----------
z = np.load(P + "arrays/atac_reps_test.npz")
libs = z["libraries"]
peaks = pd.read_csv(P + "enformer/peaks.tsv", sep="\t").iloc[z["te_pk"]].reset_index(drop=True)
feat = pd.read_csv(P + "peak_features.tsv", sep="\t").iloc[z["te_pk"]].reset_index(drop=True)
auto = (peaks.chrom != "chrX").to_numpy()
peaks, feat = peaks[auto].reset_index(drop=True), feat[auto].reset_index(drop=True)
X = z["reps"][auto].astype(np.float64)  # one copy, peaks x libraries
print("autosomal test peaks:", X.shape[0], "| libraries:", X.shape[1])

m = pd.read_csv("data/raw/TCGA_ATAC_identifier_mapping.txt", sep="\t")
m["lib"] = m.bam_prefix.str.replace("-", "_")
m = m.set_index("lib").loc[libs]
donor, portion = m.Case_ID.str[:12].to_numpy(), m.Case_ID.to_numpy()
ctype = m.index.str.split("_").str[0].str.rstrip("x").to_numpy()
donors = np.unique(donor)
dmean = np.column_stack([X[:, donor == d].mean(axis=1) for d in donors])  # peaks x donors
dtype_ = np.array([ctype[donor == d][0] for d in donors])
strength = dmean.mean(axis=1)

# neighbors within 1 Mb (other autosomal test peaks), as index ranges per peak after sorting by chromosome and start
mid = ((peaks.start + peaks.end) // 2).to_numpy()
lo, hi = np.empty(len(peaks), int), np.empty(len(peaks), int)
for c in peaks.chrom.unique():
    r = np.where(peaks.chrom == c)[0]
    assert (np.diff(r) == 1).all() and (np.diff(mid[r]) >= 0).all(), "each chromosome must be one sorted block"
    lo[r] = r[0] + np.searchsorted(mid[r], mid[r] - 1_000_000, "left")
    hi[r] = r[0] + np.searchsorted(mid[r], mid[r] + 1_000_000, "right")
n_nb = hi - lo - 1
print("neighbors within 1 Mb: median %d, peaks with fewer than 5: %d" % (np.median(n_nb), (n_nb < 5).sum()))
ok = n_nb >= 5
G = np.column_stack([np.ones(len(peaks)), feat.gc, feat.gc ** 2, strength, strength ** 2])


def levels(dev):
    """dev (peaks,) -> {level: (peaks,) with NaN where there are too few neighbors}."""
    cs = np.concatenate([[0], np.cumsum(dev)])
    local = np.where(ok, dev - (cs[hi] - cs[lo] - dev) / np.maximum(n_nb, 1), np.nan)
    beta = np.linalg.lstsq(G[ok], local[ok], rcond=None)[0]
    return {"raw": dev, "local": local, "local_gc": local - G @ beta}


def cov(a, b):
    k = ~np.isnan(a) & ~np.isnan(b)
    return float(np.mean((a[k] - a[k].mean()) * (b[k] - b[k].mean())))


# CESC has 2 donors in all, so it has no usable type mean. Its reference is the mean over the other donors of its
# group of related types (type_folds.tsv). That deviation holds the cancer type's own profile, which all libraries of
# a donor share, so the CESC ratio is pushed toward 1 and is not comparable with the ratios of the other donors.
tf = pd.read_csv(P + "type_folds.tsv", sep="\t").set_index("cancer_type").type_fold
REF = {t: ([t] if (dtype_ == t).sum() >= 6 else list(tf.index[tf == tf[t]])) for t in np.unique(dtype_) if t in tf.index}


def type_mean(t, leave_out):
    use = np.isin(dtype_, REF[t]) & ~np.isin(donors, leave_out)
    return dmean[:, use].mean(axis=1), int(use.sum())


multi = [d for d in donors if len(np.unique(portion[donor == d])) > 1]
print("donors with more than one portion:", multi)
rng = np.random.default_rng(0)
pair_rows, rows = [], []
for d in multi:
    t = ctype[donor == d][0]
    mu, n_other = type_mean(t, [d])
    cols = np.where(donor == d)[0]
    L = {j: levels(X[:, j] - mu) for j in cols}
    for a in range(len(cols)):
        for b in range(a + 1, len(cols)):
            ja, jb = cols[a], cols[b]
            kind = "technical" if portion[ja] == portion[jb] else "portion"
            pair_rows += [(d, t, kind, portion[ja][13:19], portion[jb][13:19], lv, cov(L[ja][lv], L[jb][lv]),
                           float(np.corrcoef(L[ja][lv][ok], L[jb][lv][ok])[0, 1])) for lv in ["raw", "local", "local_gc"]]
    # reference: two unrelated donors of the same type, 30 random pairs, type mean over the remaining donors
    others = donors[np.isin(dtype_, REF[t]) & (donors != d)]
    for _ in range(30):
        u, v = rng.choice(others, 2, replace=False)
        mu2, _ = type_mean(t, [u, v])
        Lu, Lv = levels(X[:, rng.choice(np.where(donor == u)[0])] - mu2), levels(X[:, rng.choice(np.where(donor == v)[0])] - mu2)
        pair_rows += [(d, t, "unrelated", u, v, lv, cov(Lu[lv], Lv[lv]), float(np.corrcoef(Lu[lv][ok], Lv[lv][ok])[0, 1])) for lv in Lu]
    print(d, t, "| reference types:", REF[t], "| other donors in the reference:", n_other, "| libraries:", [portion[j][13:19] for j in cols])
pairs = pd.DataFrame(pair_rows, columns=["donor", "cancer_type", "kind", "a", "b", "level", "cov", "r"])
pairs.to_csv(P + "portions_pairs.tsv", sep="\t", index=False, float_format="%.5f")

for (d, lv), g in pairs.groupby(["donor", "level"], sort=False):
    k = g.groupby("kind")
    c, r, n = k["cov"].mean(), k["r"].mean(), k.size()
    rows.append({"donor": d, "cancer_type": g.cancer_type.iloc[0], "level": lv, "n_portion_pairs": n.get("portion", 0), "n_technical_pairs": n.get("technical", 0),
                 "cov_portion": c.get("portion"), "cov_technical": c.get("technical"), "cov_unrelated": c.get("unrelated"),
                 "ratio": c.get("portion") / c.get("technical"), "r_portion": r.get("portion"), "r_technical": r.get("technical"), "r_unrelated": r.get("unrelated")})
res = pd.DataFrame(rows)
res.to_csv(P + "portions_donors.tsv", sep="\t", index=False, float_format="%.4f")
pd.set_option("display.width", 250)
print("\n" + res.round(3).to_string(index=False))
