# The cancer-cell fraction of each ATAC-seq sample, with further evidence from the same ATAC-seq data that does not reuse the dosage fit.
# Run from the repo root: .venv/bin/python src/36_sample_evidence.py   (about 5 minutes, CPU, under 12 GB; after 33_sample_composition.py and 34_dosage_exact.py)
#
# 33_sample_composition.py fits the cancer-cell fraction of an ATAC-seq sample from the accessibility response to
# integer copy number. Some samples come out with almost no cancer-cell signal. This script gathers, per tumor, three
# measurements that use other calls or other peaks, and describes where the low-fraction samples sit. None of the
# three is independent of the fit: all use the accessibility of the same ATAC-seq sample (the breakpoint response
# uses the same accessibility values as the fit, with array segments in place of the ABSOLUTE calls). They can rule
# out errors in the ABSOLUTE calls or in the fitting step. They cannot rule out causes within the ATAC-seq data.
#   breakpoints     Observed over expected step in accessibility at the tumor's own copy-number breakpoints
#                   (34_dosage_exact.py; array segments only, no ABSOLUTE call, all peaks within 1 Mb).
#   amplifications  Observed over expected accessibility excess at peaks in segments with an array log ratio of at
#                   least AMP (the check of Corces et al. 2018 for amplified loci, as a per-tumor ratio). Only peaks
#                   that the dosage fit did not use (subclonal segments, more than 8 copies, or no ABSOLUTE call),
#                   with a read share of at least 0.5. Expected: log2(1 + e (2^x - 1)), 34_dosage_exact.py.
#   type identity   Does the sample show the peaks that mark its cancer type? For each tumor, the 2,000 autosomal
#                   non-test peaks most specific to its cancer type are chosen without it (mean of the other tumors
#                   of the type minus the mean of the other cancer types' means). Score = the tumor's own excess
#                   over the other types at those peaks / the excess of the other tumors of its type.
#                   1 = as specific as its type, 0 = like the other cancer types. Normal cells of the same organ
#                   share many of these peaks, so a low score argues for few cancer cells and a high score does not
#                   argue against it.
#   subgroups       The samples with a fraction of at most 0.1 are a mixed group. They are split by whether the
#                   sample looks like its cancer type (type identity of at least 0.5) and, if so, whether it is
#                   immune-rich (ATAC-seq immune score above 0.1). For a sample that looks like its cancer type and
#                   is not immune-rich, "almost no cancer cells" is the least supported reading; a part of the tumor
#                   without the alterations of the array sample is not ruled out.
#   Limits: the breakpoint response uses the same accessibility values as the fit (not the ABSOLUTE calls), and the
#   amplified segments are subclonal or very high-level, the kind most likely to differ between parts of a tumor.
#   where           Counts of low-fraction samples by cancer type, tissue source site (barcode), and ATAC-seq batch
#                   (Corces et al. 2018, Data S1), with a permutation test of concentration (labels permuted among
#                   the fitted tumors of each cancer type for site and batch).
# Reads the ATAC-seq matrix and samples through common.load, data/processed/sample_composition.tsv
# (33_sample_composition.py), dosage_breakpoints_tumors.tsv (34_dosage_exact.py), atac_qc.tsv (05_arrays.py),
# arrays/cn.npy (06_copy_number_arrays.py), and arrays/abs_cn.npz (32_absolute_copy_number.py).
# Writes data/processed/atac_cancer_fraction.tsv: one row per tumor, meant for users of the TCGA ATAC-seq data.
#   atac_fraction is defined for tumors with enough copy-number change (fitted = True). A value of 0 means that no
#   positive response to copy number was seen (no_positive_response = True); it is not a measured fraction of zero.
# and data/processed/sample_evidence.tsv (group medians and tests)
import numpy as np
import pandas as pd

from common import P, load

AMP, LOW = 1.0, 0.1
samples, peaks, Y, B, idx, offset, dist = load()
del B, idx, offset, dist
n = len(samples)
ctype = samples.cancer_type.to_numpy(dtype=str)
T = pd.read_csv(P + "sample_composition.tsv", sep="\t")
assert (T.sample15 == samples.sample15).all()
bpt = pd.read_csv(P + "dosage_breakpoints_tumors.tsv", sep="\t")
qc = pd.read_csv(P + "atac_qc.tsv", sep="\t")
assert (bpt.sample15 == T.sample15).all() and (qc.sample15 == T.sample15).all()
auto = (peaks.chrom != "chrX").to_numpy()
not_test = (peaks.enformer_split != "test").to_numpy()
floor = float(Y.min())
e = np.concatenate([(1 - 2.0 ** (floor - Y[s:s + 50000].astype(np.float64))).mean(axis=1) for s in range(0, len(Y), 50000)])

# ---------- amplifications ----------
X = np.load(P + "arrays/cn.npy")
ab = np.load(P + "arrays/abs_cn.npz")
C, SUB = ab["total"], ab["subclonal"]
amp_n, amp_resp = np.zeros(n, int), np.full(n, np.nan)
for j in range(n):
    same = np.where((ctype == ctype[j]) & (np.arange(n) != j))[0]
    if len(same) < 2 or np.isnan(X[:, j]).all():
        continue
    m = np.where(auto & (e >= 0.5) & (X[:, j] >= AMP) & (np.isnan(C[:, j]) | SUB[:, j] | (C[:, j] > 8)))[0]
    amp_n[j] = len(m)
    if len(m) >= 30:
        oth = same[~np.isnan(X[m][:, same]).all(axis=0)]
        z = Y[m, j].astype(np.float64) - Y[m][:, same].mean(axis=1, dtype=np.float64)
        x = X[m, j].astype(np.float64) - (np.nan_to_num(X[m][:, oth]).mean(axis=1) if len(oth) else 0)
        amp_resp[j] = z.sum() / np.log2(1 + e[m] * (2.0 ** x - 1)).sum()
del X, C, SUB, ab

# ---------- type identity ----------
sel = np.where(auto & not_test)[0]
Ys = Y[sel].astype(np.float64)
types = sorted(set(ctype))
tsum = np.column_stack([Ys[:, ctype == t].sum(axis=1) for t in types])
tn = np.array([(ctype == t).sum() for t in types])
tmean = tsum / tn
identity = np.full(n, np.nan)
for j in range(n):
    k = types.index(ctype[j])
    if tn[k] < 3:
        continue
    others = (tmean.sum(axis=1) - tmean[:, k]) / (len(types) - 1)  # mean of the other cancer types' means
    own = (tsum[:, k] - Ys[:, j]) / (tn[k] - 1)  # the type without this tumor
    top = np.argpartition(own - others, -2000)[-2000:]
    identity[j] = (Ys[top, j] - others[top]).mean() / (own[top] - others[top]).mean()
del Ys

# ---------- the per-tumor table ----------
U = pd.DataFrame({"sample15": T.sample15, "atac_sample": samples.atac_col, "cancer_type": ctype, "tissue_source_site": T.sample15.str[5:7], "atac_batch": qc.batch,
                  "fitted": T.fitted, "atac_fraction": T.atac_fraction.where(T.fitted), "atac_fraction_odd_chromosomes": T.atac_fraction_odd.where(T.fitted),
                  "atac_fraction_even_chromosomes": T.atac_fraction_even.where(T.fitted), "fit_r2": T.fit_r2.where(T.fitted), "share_of_peaks_off_modal_copy_number": T.off_modal,
                  "purity_array": T.purity_array, "ploidy_array": T.ploidy, "genome_doublings_array": T.genome_doublings,
                  "fraction_ratio": (T.atac_fraction / T.purity_array).where(T.fitted), "no_positive_response": T.no_response, "low_fraction": T.fitted & (T.atac_fraction <= LOW),
                  "breakpoints": bpt.breakpoints, "breakpoint_response": bpt.response_all_peaks.where(bpt.breakpoints >= 5),
                  "amplified_peaks": amp_n, "amplification_response": amp_resp, "type_identity": identity,
                  "atac_immune": T.atac_immune, "atac_stromal": T.atac_stromal, "leukocyte_fraction_methylation": T.leukocyte_meth, "rna_immune": T.rna_immune,
                  "tss_enrichment": qc.tss, "frip": qc.frip, "log10_reads": qc.log10_reads})
# the low-fraction samples are a mixed group: by whether the sample looks like its cancer type and whether it is immune-rich
U["low_fraction_subgroup"] = np.where(~U.low_fraction, "", np.where(U.type_identity < 0.5, "unlike its cancer type",
                                      np.where(U.atac_immune > 0.1, "like its cancer type, immune-rich", "like its cancer type, not immune-rich")))
U.to_csv(P + "atac_cancer_fraction.tsv", sep="\t", index=False, float_format="%.4f", na_rep="NaN")
pd.set_option("display.width", 320)
pd.set_option("display.max_rows", 200)
F = U[U.fitted].copy()
F["group"] = np.where(F.low_fraction, f"fraction at most {LOW}", np.where(F.fraction_ratio < 0.6, "other, ratio below 0.6", np.where(F.fraction_ratio <= 1.2, "ratio 0.6 to 1.2", "ratio above 1.2")))
ORDER = [f"fraction at most {LOW}", "other, ratio below 0.6", "ratio 0.6 to 1.2", "ratio above 1.2"]
print(f"fitted tumors {len(F)} | fraction at most {LOW}: {int(F.low_fraction.sum())} | no positive response (fraction 0): {int(F.no_positive_response.sum())}")
print("subgroups of the low-fraction samples:", F[F.low_fraction].low_fraction_subgroup.value_counts().to_dict())
print("\nthe low-fraction samples:")
print(F[F.low_fraction].sort_values(["cancer_type", "sample15"])[["sample15", "cancer_type", "low_fraction_subgroup", "tissue_source_site", "atac_batch", "atac_fraction", "purity_array", "fit_r2", "breakpoints", "breakpoint_response",
                                                                   "amplified_peaks", "amplification_response", "type_identity", "atac_immune", "atac_stromal", "tss_enrichment", "frip"]].round(2).to_string(index=False))
out = []
for g, d in F[F.low_fraction].groupby("low_fraction_subgroup"):
    out.append(("subgroup of the low-fraction samples", "tumors", g, len(d), len(d)))
    for col in ["breakpoint_response", "amplification_response", "type_identity", "atac_immune", "purity_array"]:
        out.append(("subgroup median", col, g, d[col].median(), int(d[col].notna().sum())))
    print(f"   {g:40s} n = {len(d)} | medians: breakpoint response {d.breakpoint_response.median():+.2f}, amplification response {d.amplification_response.median():+.2f}, "
          f"type identity {d.type_identity.median():+.2f}, ATAC-seq immune score {d.atac_immune.median():+.2f}, array purity {d.purity_array.median():.2f}")
print("\nevidence by group (median; tumors with a value):")
for col in ["breakpoint_response", "amplification_response", "type_identity", "atac_immune", "atac_stromal", "leukocyte_fraction_methylation", "rna_immune", "purity_array", "tss_enrichment", "frip", "log10_reads"]:
    line = []
    for g in ORDER:
        v = F[F.group == g][col].dropna()
        out.append(("group median", col, g, v.median(), len(v)))
        line.append(f"{g}: {v.median():+.2f} (n = {len(v)})")
    print(f"   {col:32s} " + " | ".join(line))


def within_r(d, a, b, n_boot=2000):
    d = d[[a, b, "cancer_type"]].dropna()
    d = d[d.groupby("cancer_type")[a].transform("size") >= 3]
    ac = (d[a] - d.groupby("cancer_type")[a].transform("mean")).to_numpy()
    bc = (d[b] - d.groupby("cancer_type")[b].transform("mean")).to_numpy()
    r = lambda i: float((ac[i] * bc[i]).sum() / np.sqrt((ac[i] ** 2).sum() * (bc[i] ** 2).sum()))
    rng = np.random.default_rng(0)
    bs = [r(rng.integers(0, len(d), len(d))) for _ in range(n_boot)]
    return r(np.arange(len(d))), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(d)


print("\nwithin-cancer-type r of the ATAC-seq fraction with each measurement (fitted tumors):")
for col in ["breakpoint_response", "amplification_response", "type_identity"]:
    r, lo, hi, k = within_r(F, "atac_fraction", col)
    out.append(("within-type r with atac_fraction", col, f"{lo:+.3f} to {hi:+.3f}", r, k))
    print(f"   {col:26s} {r:+.2f} ({lo:+.2f} to {hi:+.2f}), n = {k}")
    F[col + "_clip"] = F[col].clip(-1, 3)
    r, lo, hi, k = within_r(F, "atac_fraction", col + "_clip")
    out.append(("within-type r with atac_fraction, measurement clipped to -1..3", col, f"{lo:+.3f} to {hi:+.3f}", r, k))
    print(f"   {col:26s} {r:+.2f} ({lo:+.2f} to {hi:+.2f}), n = {k}  (measurement clipped to -1..3)")

# ---------- where the low-fraction samples sit ----------
rng = np.random.default_rng(0)
low = F.low_fraction.to_numpy()
print("\nwhere the low-fraction samples sit (low / fitted):")
for col, within in [("cancer_type", False), ("tissue_source_site", True), ("atac_batch", True)]:
    cat = F[col].astype(str).to_numpy()
    stat = lambda l: sum(l[cat == c].sum() ** 2 / (cat == c).sum() for c in np.unique(cat))  # large when the low samples pile up in few categories
    perm = []
    for _ in range(5000):
        l = low.copy()
        if within:
            for t in np.unique(F.cancer_type):
                m = (F.cancer_type == t).to_numpy()
                l[m] = rng.permutation(l[m])
        else:
            l = rng.permutation(l)
        perm.append(stat(l))
    pv = (1 + sum(v >= stat(low) for v in perm)) / (1 + len(perm))
    tab = F.groupby(col).low_fraction.agg(["sum", "size"])
    tab = tab[tab["sum"] > 0].sort_values("sum", ascending=False)
    out.append(("concentration, permutation p" + (" (within cancer type)" if within else ""), col, f"{len(tab)} categories hold the {int(low.sum())} samples", pv, int(F[col].nunique())))
    print(f"   {col}: {int(low.sum())} low samples in {len(tab)} of {F[col].nunique()} categories | permutation p = {pv:.3f}{' (labels permuted within cancer type)' if within else ''} | " +
          ", ".join(f"{i}: {int(r['sum'])}/{int(r['size'])}" for i, r in tab.iterrows()))
pd.DataFrame(out, columns=["kind", "measurement", "group_or_note", "value", "n"]).to_csv(P + "sample_evidence.tsv", sep="\t", index=False, float_format="%.4f")
