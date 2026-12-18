# Are tumors predicted better when the ATAC-seq sample and the array sample hold the same share of cancer cells?
# Run from the repo root: .venv/bin/python src/35_prediction_by_composition.py   (about 20 minutes; after 33_sample_composition.py, 21_evaluate_kernel_ridge.py, and 27_own_accessibility.py)
#
# 33_sample_composition.py estimates the cancer-cell fraction of the ATAC-seq sample from the dosage response at
# peaks outside the Enformer-test regions. Predictions are scored on Enformer-test peaks, so the estimate and the
# score share no peak. Held-out patients split, autosomal test peaks. Only the 230 tumors with enough copy-number
# change have a fraction (the others are "not fitted").
#
#   subsets   The paper's score (median over peaks of the within-cancer-type r, 13_evaluate.py) on subsets of tumors
#             by the ratio of the two fractions (ATAC-seq fraction / array purity), in three forms.
#             sub-cohort:       the tumors outside the subset are removed and the score is recomputed, centering
#                               within the cancer type x fold groups that keep at least two tumors (as section 4 of
#                               15_checks.py). This is the score of a study without those tumors.
#             sub-cohort, copy number removed:  the same with local copy number regressed out of prediction and
#                               truth (within_type_cn_r of common.metrics). A subset chosen by how well
#                               accessibility follows copy number favors every model with a copy-number term, so
#                               the comparison between subsets should be read from this form and from the models
#                               with no copy-number input.
#             same deviations:  values are centered within the full groups, as in the paper, and the correlation
#                               (about zero) runs over the subset's tumors only. Groups are never broken up.
#             Sub-cohorts are also given with groups of at least 3 and at least 4 tumors.
#             Removing tumors by the ratio also removes the tumors that are not fitted (near-diploid), which the
#             arrays predict less well. The subsets "fitted", "fitted, with a response", and "all but the
#             no-response class" separate the two removals.
#             The reference scores from the tumor's own accessibility (27_own_accessibility.py: Otw, Oreg10kb, each
#             also with copy number) are computed on the same subsets.
#             A sub-cohort with few tumors (ratio below 0.6: 14 scored tumors in 6 groups) gives an unstable
#             sub-cohort score. Its same-deviations score uses all of its tumors and is the one to read.
#             A sub-cohort with fewer than 5 scored groups gets no sub-cohort score at all (the "no positive
#             response" class has one scored group of 2 tumors); its same-deviations rows remain.
#             Estimand: the paper's score for a named subset of tumors. Safeguards: the fraction and the score
#             share no peak. The subset is chosen from the accessibility response to copy number, so models with
#             a copy-number term gain by construction (see the copy-number-removed form).
#             The replicate ceiling (19_replicate_ceiling.py) is given for the same sub-cohorts.
#   tumors    Per-tumor prediction quality: the correlation, across test peaks, between the predicted and the observed
#             deviation of the tumor from its group (cancer type x fold, groups of at least 3 so that a tumor's
#             deviation is mostly its own). Its within-cancer-type association with the fraction ratio is given
#             alone, after adjusting for library quality, within tumors of high replicate agreement, and in a
#             regression that holds the ATAC-seq fraction, the array purity, and their absolute log ratio together.
#             Library quality: TSS enrichment, fraction of reads in peaks, depth, duplicate fraction (atac_qc.tsv),
#             the share of peaks at the tumor's pseudo-count floor, and, for tumors with two libraries, the
#             correlation between the two libraries' deviations across test peaks and the SD of their difference.
# Reads the ATAC-seq matrix and samples through common.load, the predictions and truth of data/processed/preds/fold/
# (08_linear_baselines.py, 11_train_network.py, 12_network_copy_number.py, 20_kernel_ridge.py, 27_own_accessibility.py),
# arrays/cn.npy (06_copy_number_arrays.py), arrays/atac_reps_test.npz (19_replicate_ceiling.py), atac_qc.tsv
# (05_arrays.py), sample_composition.tsv (33_sample_composition.py), and data/raw/TCGA_ATAC_identifier_mapping.txt.
# Intervals: resamples of tumor groups (cancer type x fold), for the subsets (common.boot_weights) and for the
# per-tumor associations (2,000 draws).
# The per-tumor associations are given with and without the tumors of the no-response class (fraction 0), on values
# and on ranks, because that class carries much of the association.
# Writes data/processed/prediction_by_composition_subsets.tsv, prediction_by_composition_tumors.tsv (one row per
#        tumor), and prediction_by_composition_tests.tsv
import numpy as np
import pandas as pd

from common import P, boot_across_tumor, boot_weights, cells_of, interval, load, load_preds

D = P + "preds/fold/"
MODELS = ["M1pc", "M1pccn", "Km", "Kmcn", "Kmr", "Kmrcn", "M1acc", "full", "fullcn"]
samples, peaks, Y, B, idx, offset, dist = load()
del B, idx, offset, dist
n = len(samples)
ctype, fold = samples.cancer_type.to_numpy(dtype=str), samples.fold.to_numpy()
te_pk = np.load(D + "te_pk.npy")
auto = (peaks.chrom.to_numpy()[te_pk] != "chrX")
truth = np.load(D + "truth.npy").astype(np.float64)[auto]
preds = {m: p[auto] for m, p in load_preds(D, fold, MODELS).items()}
BOUNDS = ["Otw", "Otwcn", "Oreg10kb", "Oreg10kbcn"]  # predictions from the tumor's own accessibility (27_own_accessibility.py), written for autosomal test peaks only
preds.update({m: np.load(D + m + ".npy").astype(np.float64) for m in BOUNDS})
cn = np.load(P + "arrays/cn.npy", mmap_mode="r")[te_pk].astype(np.float64)[auto]
for j in np.where(np.isnan(cn).all(axis=0))[0]:  # as in 13_evaluate.py
    cn[:, j] = np.nanmean(cn[:, ctype == ctype[j]], axis=1)
preds = {"CN": cn, **preds}
T = pd.read_csv(P + "sample_composition.tsv", sep="\t")
assert (T.sample15 == samples.sample15).all()
ratio = np.where(T.fitted, T.atac_fraction / T.purity_array, np.nan)
SUBSETS = {"all tumors": np.ones(n, bool), "fitted": ~np.isnan(ratio), "not fitted (few copy-number changes or no call)": np.isnan(ratio),
           "ratio 0.8 to 1.2": (ratio >= 0.8) & (ratio <= 1.2), "ratio at least 0.6": ratio >= 0.6, "ratio at least 0.6, or not fitted": ~(ratio < 0.6),
           "ratio below 0.6": ratio < 0.6, "ratio above 1.2": ratio > 1.2,
           "no positive response (fraction 0)": T.no_response.to_numpy(), "fitted, with a response": ~np.isnan(ratio) & ~T.no_response.to_numpy(),
           "ratio below 0.6, with a response": (ratio < 0.6) & ~T.no_response.to_numpy(), "all but the no-response class": ~T.no_response.to_numpy()}
print("tumors per subset:", {k: int(v.sum()) for k, v in SUBSETS.items()})
one = {"autosomes": np.ones(len(truth), bool)}

# ---------- subsets ----------
cells = [g for g in cells_of(ctype, fold) if len(g) >= 2]
keep = np.concatenate(cells)
W = boot_weights(ctype, fold)
rows, boots = [], {}


def same_deviations(pred, mask):
    """Median over peaks of the correlation about zero between group-centered prediction and truth, over the tumors in mask."""
    pc, yc = pred.copy(), truth.copy()
    for g in cells:
        pc[:, g] -= pc[:, g].mean(axis=1, keepdims=True)
        yc[:, g] -= yc[:, g].mean(axis=1, keepdims=True)
    k = keep[mask[keep]]
    Wk = W[k]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = ((pc[:, k] * yc[:, k]) @ Wk) / np.sqrt(((pc[:, k] ** 2) @ Wk) * ((yc[:, k] ** 2) @ Wk))
    return np.nanmedian(r, axis=0), len(k)


def in_groups(mask, k):
    """The tumors of mask whose cancer type x fold group, counted within mask, has at least k tumors."""
    sub = np.where(mask)[0]
    return np.sort(np.concatenate([sub[g] for g in cells_of(ctype[sub], fold[sub]) if len(g) >= k]))


MIN_GROUPS = 5  # scored groups (cancer type x fold, at least 2 tumors) that a sub-cohort needs for its own score
LARGER = {f"{s}, groups of at least {k}": in_groups(SUBSETS[s], k) for s in ["all tumors", "ratio 0.8 to 1.2", "ratio at least 0.6"] for k in (3, 4)}
for sname, sub in {**{s: np.where(m)[0] for s, m in SUBSETS.items()}, **LARGER}.items():
    Ws = boot_weights(ctype[sub], fold[sub])
    n_groups = sum(len(g) >= 2 for g in cells_of(ctype[sub], fold[sub]))
    n_scored = sum(len(g) for g in cells_of(ctype[sub], fold[sub]) if len(g) >= 2)
    for m, pred in preds.items():
        bt = boot_across_tumor(pred[:, sub], truth[:, sub], ctype[sub], fold[sub], Ws, one, z=cn[:, sub])
        a = bt["within_type_r"]["autosomes"]
        if n_groups >= MIN_GROUPS:  # a sub-cohort score on fewer groups is not reported (one group of 2 tumors gives r of +1 or -1)
            rows.append((sname, m, "sub-cohort", a[0], *interval(a), n_scored, n_groups))
        if m != "CN" and n_groups >= MIN_GROUPS:
            c = bt["within_type_cn_r"]["autosomes"]
            rows.append((sname, m, "sub-cohort, copy number removed", c[0], *interval(c), n_scored, n_groups))
        if sname in SUBSETS:
            b, nb_ = same_deviations(pred, SUBSETS[sname])
            boots[sname, m] = (a, b)
            rows.append((sname, m, "same deviations", b[0], *interval(b), nb_, len(cells)))
    print("scored subset", sname, flush=True)
for sname in SUBSETS:  # the same-deviations form shares its resamples with all tumors, so its difference is paired
    for m in preds:
        d = boots[sname, m][1] - boots["all tumors", m][1]
        rows.append((sname, m, "same deviations, minus all tumors", d[0], *interval(d), np.nan, np.nan))

# replicate ceiling on the same sub-cohorts (19_replicate_ceiling.py)
z = np.load(P + "arrays/atac_reps_test.npz")
assert np.array_equal(z["te_pk"], te_pk)
reps, libs = z["reps"][auto].astype(np.float64), z["libraries"]
idmap = pd.read_csv("data/raw/TCGA_ATAC_identifier_mapping.txt", sep="\t")
tumor_of = dict(zip(idmap.bam_prefix.str.replace("-", "_"), idmap.Case_ID.str[:16]))
lib_tumor = np.array([tumor_of[l] for l in libs])
cols_of = [np.where(lib_tumor == a)[0] for a in samples.atac_col]
two = np.array([len(c) == 2 for c in cols_of])
R1 = np.column_stack([reps[:, cols_of[j][0]] if two[j] else np.full(len(reps), np.nan) for j in range(n)])
R2 = np.column_stack([reps[:, cols_of[j][1]] if two[j] else np.full(len(reps), np.nan) for j in range(n)])
for sname, mask in SUBSETS.items():
    sub = np.where(mask & two)[0]
    r12 = boot_across_tumor(R1[:, sub], R2[:, sub], ctype[sub], fold[sub], boot_weights(ctype[sub], fold[sub]), one)["within_type_r"]["autosomes"]
    ceil = np.sqrt(2 * r12 / (1 + r12))
    if sum(len(g) >= 2 for g in cells_of(ctype[sub], fold[sub])) >= MIN_GROUPS:
        rows.append((sname, "replicate ceiling", "sub-cohort", ceil[0], *interval(ceil), sum(len(g) for g in cells_of(ctype[sub], fold[sub]) if len(g) >= 2), sum(len(g) >= 2 for g in cells_of(ctype[sub], fold[sub]))))
S = pd.DataFrame(rows, columns=["subset", "model", "form", "within_type_r", "ci_lo", "ci_hi", "tumors_scored", "groups"])
S.to_csv(P + "prediction_by_composition_subsets.tsv", sep="\t", index=False, float_format="%.4f", na_rep="NaN")
pd.set_option("display.width", 300)
S["v"] = S.apply(lambda r: f"{r.within_type_r:.3f} ({r.ci_lo:.3f} to {r.ci_hi:.3f})", axis=1)
for form in ["sub-cohort", "sub-cohort, copy number removed", "same deviations", "same deviations, minus all tumors"]:
    t = S[S.form == form]
    for cols in [list(SUBSETS), list(LARGER)]:
        cols = [c for c in cols if c in set(t.subset)]  # sub-cohorts with too few groups have no sub-cohort rows
        if cols:
            print(f"\n{form}: within-cancer-type r, autosomal test peaks\n", t.pivot(index="model", columns="subset", values="v").loc[[m for m in list(preds) + ["replicate ceiling"] if m in set(t.model)], cols].to_string())
print("\ntumors scored and groups per sub-cohort:")
print(S[(S.form == "sub-cohort") & (S.model == "M1pc")].set_index("subset")[["tumors_scored", "groups"]].astype(int).to_string())

# ---------- tumors ----------
big = [g for g in cells if len(g) >= 3]
kb = np.concatenate(big)
Q = pd.DataFrame({"sample15": samples.sample15, "cancer_type": ctype})


def deviations(M, groups):
    out = np.full(M.shape, np.nan)
    for g in groups:
        out[:, g] = M[:, g] - M[:, g].mean(axis=1, keepdims=True)
    return out


def colcorr(a, b):
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    return (a * b).sum(axis=0) / np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0))


yd, cd = deviations(truth, big)[:, kb], deviations(cn, big)[:, kb]
resid = lambda a: a - cd * ((a * cd).sum(axis=0) / (cd ** 2).sum(axis=0))  # remove the tumor's own copy-number profile across peaks (deviations have mean near zero)
for m in ["M1pc", "Kmr", "M1pccn", "Kmrcn", "M1acc"]:
    pd_ = deviations(preds[m], big)[:, kb]
    Q.loc[kb, "quality_" + m] = colcorr(pd_, yd)
    if m == "M1pc":
        Q.loc[kb, "quality_M1pc_cn_removed"] = colcorr(resid(pd_), resid(yd))
qc = pd.read_csv(P + "atac_qc.tsv", sep="\t")
assert (qc.sample15 == samples.sample15).all()
for c in ["tss", "frip", "log10_reads", "dup_frac"]:
    Q[c] = qc[c]
Yt = Y[te_pk][auto]
Q["floor_share"] = (Yt <= Yt.min(axis=0, keepdims=True) + 0.05).mean(axis=0)
type_sum = np.column_stack([Yt[:, ctype == t].sum(axis=1, dtype=np.float64) for t in ctype])  # per tumor: sum over its cancer type
n_type = np.array([(ctype == t).sum() for t in ctype])
ref = (type_sum - Yt) / np.maximum(n_type - 1, 1)  # mean of the other tumors of the type
ok2 = two & (n_type >= 3)
Q.loc[ok2, "replicate_r"] = colcorr(R1[:, ok2] - ref[:, ok2], R2[:, ok2] - ref[:, ok2])
Q.loc[two, "replicate_diff_sd"] = (R1[:, two] - R2[:, two]).std(axis=0)
Q["atac_fraction"], Q["purity_array"], Q["fitted"], Q["no_response"], Q["fold"] = T.atac_fraction, T.purity_array, T.fitted, T.no_response, fold
lr = np.log(np.clip(T.atac_fraction, 0.05, None) / T.purity_array).where(T.fitted)
Q["log_ratio"], Q["abs_log_ratio"], Q["low_arm"], Q["high_arm"] = lr, lr.abs(), lr.clip(upper=0), lr.clip(lower=0)
Q["log_atac_fraction"], Q["log_purity"] = np.log(np.clip(T.atac_fraction, 0.05, None)).where(T.fitted), np.log(T.purity_array).where(T.fitted)
Q["immune_difference_abs"] = T.immune_difference.abs()
Q.to_csv(P + "prediction_by_composition_tumors.tsv", sep="\t", index=False, float_format="%.4f")
print(f"\nper-tumor quality: {int(Q.quality_M1pc.notna().sum())} tumors in groups of at least 3 | fitted among them: {int((Q.quality_M1pc.notna() & Q.fitted).sum())} | medians:",
      {c: round(float(Q[c].median()), 3) for c in Q.columns if c.startswith("quality")})


def fit(d, y, xs, n_boot=2000, ranks=False):
    """Standardized coefficients of y on xs, all centered within cancer type (types with at least 3 tumors), with
    percentile intervals from resampling cancer type x fold groups (a tumor's quality depends on its group's mean,
    so tumors of one group are not independent). One x gives the within-type correlation. ranks: on ranks of the
    centered values."""
    d = d[[y] + xs + ["cancer_type", "fold"]].dropna()
    d = d[d.groupby("cancer_type")[y].transform("size") >= 3]
    M = np.column_stack([(d[c] - d.groupby("cancer_type")[c].transform("mean")).to_numpy() for c in [y] + xs])
    if ranks:
        M = np.column_stack([pd.Series(M[:, k]).rank().to_numpy() for k in range(M.shape[1])])
        M = M - M.mean(axis=0)
    M = M / M.std(axis=0)
    co = lambda i: np.linalg.lstsq(M[i, 1:], M[i, 0], rcond=None)[0]
    gid = (d.cancer_type + "_" + d.fold.astype(str)).to_numpy()
    members = [np.where(gid == g)[0] for g in np.unique(gid)]
    rng = np.random.default_rng(0)
    bs = np.array([co(np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])) for _ in range(n_boot)])
    return co(np.arange(len(d))), np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0), len(d)


tests = []


def show(name, d, y, xs, ranks=False):
    b, lo, hi, k = fit(d, y, xs, ranks=ranks)
    for x, bb, l, h in zip(xs, b, lo, hi):
        tests.append((name, y, x, bb, l, h, k))
    print(f"{name} [{y}, n = {k}]: " + " | ".join(f"{x} {bb:+.2f} ({l:+.2f} to {h:+.2f})" for x, bb, l, h in zip(xs, b, lo, hi)), flush=True)


QC = ["tss", "frip", "log10_reads", "dup_frac", "floor_share"]
for y in ["quality_M1pc", "quality_M1pc_cn_removed", "quality_Kmr", "quality_M1acc"]:
    print()
    for x in ["abs_log_ratio", "low_arm", "high_arm", "log_atac_fraction", "log_purity", "immune_difference_abs"] + QC + ["replicate_r", "replicate_diff_sd"]:
        show("alone", Q, y, [x])
    for x in ["low_arm", "log_atac_fraction", "abs_log_ratio"]:
        show("alone, on ranks", Q, y, [x], ranks=True)
        show("alone, without the no-response class", Q[Q.no_response != True], y, [x])
        show("alone, without the no-response class, on ranks", Q[Q.no_response != True], y, [x], ranks=True)
        show("alone, fraction above 0.1", Q[~(Q.fitted & (Q.atac_fraction <= 0.1))], y, [x])
    show("both arms", Q, y, ["low_arm", "high_arm"])
    show("adjusted for library quality", Q, y, ["low_arm"] + QC)
    show("adjusted for library quality and replicates", Q, y, ["low_arm"] + QC + ["replicate_r", "replicate_diff_sd"])
    hi_rep = Q[Q.replicate_r >= Q.replicate_r.median()]
    show("tumors with replicate agreement above the median", hi_rep, y, ["low_arm"])
    show("level against mismatch", Q, y, ["log_atac_fraction", "log_purity", "abs_log_ratio"])
    show("level against mismatch, two terms", Q, y, ["log_atac_fraction", "log_purity"])
print()
for y in ["replicate_r", "replicate_diff_sd", "floor_share", "tss", "frip", "log10_reads"]:
    show("library quality against the fraction ratio", Q, y, ["low_arm"])
pd.DataFrame(tests, columns=["test", "outcome", "term", "standardized_coefficient", "ci_lo", "ci_hi", "n_tumors"]).to_csv(P + "prediction_by_composition_tests.tsv", sep="\t", index=False, float_format="%.4f")
