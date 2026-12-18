# Do the ATAC-seq sample and the array sample of a tumor hold the same mix of cells?
# Run from the repo root: .venv/bin/python src/33_sample_composition.py   (about 10 minutes, CPU, under 14 GB; after 32_absolute_copy_number.py)
#
# ATAC-seq came from another tissue portion than the methylation array, the copy-number array, and RNA-seq in 330
# of the 332 tumors (30_tissue_portions.py, from the barcodes). This script measures the cell composition of the
# ATAC-seq sample and of the array sample from their own data and compares them, with two traits.
# What a difference means: the ATAC-seq sample carries a different mix of cells than the array sample. The data do
# not say why. A different tissue portion is one cause, and unequal recovery of nuclei from different cell types
# by the ATAC-seq protocol is another.
#
# Trait 1, cancer-cell fraction.
#   Array sample: ABSOLUTE purity (samples.tsv), the share of cancer cells.
#   ATAC-seq sample: fit from the dosage response. The integer copy number C of the cancer cells in each segment
#     (32_absolute_copy_number.py) is a property of the tumor's cancer cells. If a share p of the ATAC-seq signal
#     comes from cancer cells and the rest from cells with two copies, the signal at copy number C is proportional
#     to p C + 2 (1 - p). For each tumor, the mean deviation of accessibility at each clonal copy-number level is
#     fit by log2(p C + 2 (1 - p)) plus a constant, with p on a grid from 0 to 1.5 (least squares, levels
#     weighted by their number of peaks). Array purity does not enter the fit.
#     Estimand: the share of the accessibility signal at the peaks used that comes from cancer cells. It equals the
#     share of cancer cells if cancer and other cells are equally accessible at those peaks, per DNA copy. It
#     assumes that the cancer cells of the ATAC-seq sample carry the copy numbers called on the array sample.
#     Deviation: accessibility minus a reference, divided by the peak's expected dosage slope (25_copy_number.py).
#     Reference: the mean accessibility of the other tumors of the cancer type that are copy-neutral at the peak
#     (absolute array log ratio below 0.1), where at least 2 such tumors exist. The reference therefore holds no
#     dosage of its own. The fit still has a free constant, which absorbs any overall offset between the tumor and
#     its reference. (The mean of all other tumors holds their average dosage; adding a multiple of their mean log
#     ratio back is given as a variant, and its level depends on the multiple.)
#     No positive response: p is fit on a grid from 0 to 1.5. A tumor whose level means do not rise with copy
#     number gets p = 0 and the class "no positive response". That value says that no response was seen. It is not
#     a measured fraction of zero.
#     Peaks: autosomal, expected dosage slope of at least 0.8 (strong peaks, where the pseudo-count matters little),
#     and not in an Enformer-test region, so the estimate never uses a peak on which models are scored.
#     Exclusions: subclonal segments, segments above 8 copies, copy-number levels with fewer than 500 peaks, peaks
#     without a copy-neutral reference, and tumors with fewer than 10% of these peaks off their most common copy
#     number (near-diploid tumors, where the dosage response has nothing to act on) or without ABSOLUTE segments.
#     Cancer types need 3 tumors.
#   Checks: the estimate from odd against even chromosomes (reliability), with and without the no-response class,
#     since two halves that both show no response agree by construction; other baselines, peak sets, and thresholds,
#     each with its own counts (sample_composition_variants.tsv); peaks whose accessibility rises with array purity
#     against peaks where it falls (a difference of estimand). The array log ratio put through the same fit against
#     ABSOLUTE purity is a check of the code only: ABSOLUTE derived purity from that log ratio with the same model.
# Trait 2, immune and stromal content.
#   ATAC-seq sample: mean standardized accessibility of the promoter peaks (TSS within 1 kb, 07_rna.py) of marker
#     genes, non-test autosomal peaks.
#   Array sample: mean standardized expression of the same genes (RNA-seq), and the leukocyte fraction from DNA
#     methylation (data/raw/leukocyte_fraction/TCGA_all_leuk_estimate.masked.20170107.tsv, PanCanAtlas,
#     https://api.gdc.cancer.gov/data/6f75c9d7-5134-4ed1-b8f3-72856c98a4e8, md5 499fc7f0b0f1512dee486cc996e452f2).
# Reads the ATAC-seq matrix and samples through common.load, data/processed/arrays/abs_cn.npz (32_absolute_copy_number.py),
# arrays/cn.npy (06_copy_number_arrays.py), peak_genes.tsv and rna.parquet (07_rna.py), portions_assays.tsv
# (30_tissue_portions.py), data/raw/TCGA_absolute_purity.txt, and the leukocyte fraction table named above.
# All correlations are within cancer type (values centered on the cancer type's mean, types with fewer than 3
# tumors left out) unless a row says otherwise. Intervals: 2,000 resamples of tumors.
# Writes data/processed/sample_composition.tsv (one row per tumor), sample_agreement.tsv (the correlations), and
#        sample_composition_variants.tsv (per variant of the fit: counts and agreement; per-tumor values are columns
#        variant_* of sample_composition.tsv)
import numpy as np
import pandas as pd

from common import P, load

E_MIN, MIN_OFF_MODAL, MIN_PEAKS = 0.8, 0.10, 500
NEUTRAL, MIN_NEUTRAL = 0.1, 2  # a reference tumor is copy-neutral at a peak if its absolute array log ratio is below NEUTRAL
GRID = np.concatenate([[0.0], np.linspace(0.02, 1.5, 149)])  # p = 0: no positive response
IMMUNE = "PTPRC CD2 CD3D CD3E CD5 CD7 CD19 CD79A MS4A1 CD14 CD68 CSF1R ITGAM ITGB2 LCP2 CORO1A LAPTM5 CD53 CD37 CD48 IKZF1 LCK CD52 CCL5 GZMK".split()
STROMAL = "COL1A1 COL1A2 COL3A1 COL5A1 COL6A3 DCN LUM FAP PDGFRB THY1 POSTN SPARC FBN1 TAGLN ACTA2 MMP2 FN1 BGN COL5A2 CDH11".split()

samples, peaks, Y, B, idx, offset, dist = load()
del B
n = len(samples)
ctype = samples.cancer_type.to_numpy(dtype=str)
ab = np.load(P + "arrays/abs_cn.npz")
C, SUB = ab["total"], ab["subclonal"]
X = np.load(P + "arrays/cn.npy")
auto = (peaks.chrom != "chrX").to_numpy()
not_test = (peaks.enformer_split != "test").to_numpy()
odd = peaks.chrom.str[3:].replace("X", "23").astype(int).to_numpy() % 2 == 1
floor = float(Y.min())
e = np.concatenate([(1 - 2.0 ** (floor - Y[s:s + 50000].astype(np.float64))).mean(axis=1) for s in range(0, len(Y), 50000)])  # expected dosage slope


def level_fit(val, c, m):
    """Cancer-cell share p from the mean of val at each copy-number level of the peaks m. Returns (p, R^2 of the fit,
    share of peaks off the most common level)."""
    m = m & ~np.isnan(val)
    lev, cnt = np.unique(c[m], return_counts=True)
    lev, cnt = lev[cnt >= MIN_PEAKS], cnt[cnt >= MIN_PEAKS]
    if len(lev) < 2:
        return np.nan, np.nan, np.nan
    zb, w = np.array([val[m & (c == l)].mean() for l in lev]), cnt / cnt.sum()
    resid = zb[None, :] - np.log2(np.maximum(GRID[:, None] * lev[None, :] + 2 * (1 - GRID[:, None]), 1e-3))
    sse = (w * (resid - (w * resid).sum(axis=1, keepdims=True)) ** 2).sum(axis=1)
    k = int(np.argmin(sse))
    return GRID[k], 1 - sse[k] / max(float((w * (zb - (w * zb).sum()) ** 2).sum()), 1e-12), 1 - w.max()


def fractions(sel, add_back=None, neutral=NEUTRAL, min_neutral=MIN_NEUTRAL, halves=False, array=False):
    """Per-tumor fit on the peaks sel. Returns a DataFrame indexed by tumor number. Reference: the copy-neutral
    tumors of the cancer type at each peak, or (add_back given) the mean of all other tumors of the type plus
    add_back times their mean array log ratio."""
    Ys, Cs, Xs, subs, es, od = Y[sel].astype(np.float64), C[sel], X[sel].astype(np.float64), SUB[sel], e[sel], odd[sel]
    rows = {}
    for j in range(n):
        same = np.where((ctype == ctype[j]) & (np.arange(n) != j))[0]
        if len(same) < 2 or np.isnan(Cs[:, j]).all():
            continue
        oth = same[~np.isnan(Xs[:, same]).all(axis=0)]
        if add_back is None:
            neu = np.abs(Xs[:, same]) < neutral  # False where the log ratio is missing
            k = neu.sum(axis=1)
            z = (Ys[:, j] - np.where(k >= min_neutral, np.where(neu, Ys[:, same], 0).sum(axis=1) / np.maximum(k, 1), np.nan)) / es
        else:
            z = (Ys[:, j] - Ys[:, same].mean(axis=1)) / es
            if len(oth):
                z = z + add_back * np.nan_to_num(Xs[:, oth]).mean(axis=1)
        c = Cs[:, j]
        ok = ~np.isnan(c) & ~subs[:, j] & (c <= 8)  # clonal segments, up to 8 copies
        r = dict(zip(["atac_fraction", "fit_r2", "off_modal"], level_fit(z, c, ok)))
        if halves:
            r["atac_fraction_odd"], r["atac_fraction_even"] = level_fit(z, c, ok & od)[0], level_fit(z, c, ok & ~od)[0]
        if array and not np.isnan(Xs[:, j]).all():
            r["array_fraction_fit"] = level_fit(np.nan_to_num(Xs[:, j]), c, ok & ~np.isnan(Xs[:, j]))[0]
        rows[j] = r
    return pd.DataFrame.from_dict(rows, orient="index")


def within_r(d, a, b, n_boot=2000):
    """Within-cancer-type Pearson r of columns a and b, with a percentile interval from resampling tumors."""
    d = d[[a, b, "cancer_type"]].dropna()
    d = d[d.groupby("cancer_type")[a].transform("size") >= 3]
    ac = (d[a] - d.groupby("cancer_type")[a].transform("mean")).to_numpy()
    bc = (d[b] - d.groupby("cancer_type")[b].transform("mean")).to_numpy()
    r = lambda i: float((ac[i] * bc[i]).sum() / np.sqrt((ac[i] ** 2).sum() * (bc[i] ** 2).sum()))
    rng = np.random.default_rng(0)
    bs = [r(rng.integers(0, len(d), len(d))) for _ in range(n_boot)]
    return r(np.arange(len(d))), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(d)


fmt = lambda v: f"{v[0]:+.2f} ({v[1]:+.2f} to {v[2]:+.2f}), n = {v[3]}"
main = auto & not_test & (e >= E_MIN)
print("peaks for the cancer-cell fraction (autosomal, not Enformer-test, expected slope >= %.1f): %d" % (E_MIN, main.sum()))
T = samples[["sample15", "cancer_type"]].copy()
T["purity_array"] = samples.purity
T = T.join(fractions(main, halves=True, array=True))
has_call = ~np.isnan(C[main]).all(axis=0)
T["fitted"] = T.off_modal >= MIN_OFF_MODAL
T["no_response"] = T.fitted & (T.atac_fraction == 0)
print(f"tumors: {n} | with ABSOLUTE segments: {int(has_call.sum())} | with at least two copy-number levels: {int(T.atac_fraction.notna().sum())} "
      f"| fitted (at least {MIN_OFF_MODAL:.0%} of peaks off the most common level): {int(T.fitted.sum())}")
unfit = T[has_call & ~T.fitted]
print(f"not fitted despite segments: {len(unfit)} tumors, median share of peaks off the most common level {unfit.off_modal.fillna(0).median():.3f} "
      f"(fitted: {T[T.fitted].off_modal.median():.3f}) | by cancer type: {unfit.cancer_type.value_counts().head(6).to_dict()}")
F = T[T.fitted]
print(f"fitted tumors: ATAC-seq fraction median {F.atac_fraction.median():.2f} (5th to 95th percentile {F.atac_fraction.quantile(.05):.2f} to {F.atac_fraction.quantile(.95):.2f}) "
      f"| array purity median {F.purity_array.median():.2f} | fit R^2 median {F.fit_r2.median():.3f}")
ratio = F.atac_fraction / F.purity_array
print(f"ATAC-seq fraction / array purity: median {ratio.median():.2f} | below 0.6: {int((ratio < 0.6).sum())} tumors | below 0.25: {int((ratio < 0.25).sum())} | above 1.65: {int((ratio > 1.65).sum())}")
print(f"no positive response (fraction 0): {int(F.no_response.sum())} tumors | fraction at most 0.1: {int((F.atac_fraction <= 0.1).sum())} | no response on odd chromosomes {int((F.atac_fraction_odd == 0).sum())}, "
      f"on even {int((F.atac_fraction_even == 0).sum())}, on both {int(((F.atac_fraction_odd == 0) & (F.atac_fraction_even == 0)).sum())}")

rows = []
add = lambda kind, label, v: (rows.append((kind, label, *v)), print(f"{kind:22s} {label:78s} {fmt(v)}"))[0]
add("reliability", "ATAC-seq cancer fraction, odd against even chromosomes", within_r(F, "atac_fraction_odd", "atac_fraction_even"))
add("reliability", "ATAC-seq cancer fraction, odd against even chromosomes, without the no-response class", within_r(F[~F.no_response], "atac_fraction_odd", "atac_fraction_even"))
add("reliability", "ATAC-seq cancer fraction, odd against even chromosomes, fraction above 0.1", within_r(F[F.atac_fraction > 0.1], "atac_fraction_odd", "atac_fraction_even"))
add("code check", "array log ratio through the same fit against ABSOLUTE purity (circular: not a reliability)", within_r(F, "array_fraction_fit", "purity_array"))
add("across samples", "cancer fraction: ATAC-seq fit against ABSOLUTE purity", within_r(F, "atac_fraction", "purity_array"))
add("across samples", "cancer fraction: ATAC-seq fit against ABSOLUTE purity, without the no-response class", within_r(F[~F.no_response], "atac_fraction", "purity_array"))
add("across samples", "cancer fraction: ATAC-seq fit against the array's own fit", within_r(F, "atac_fraction", "array_fraction_fit"))

# other peak sets and settings (same tumors)
print("\nvariants of the estimate:")
pur = samples.purity.to_numpy()
has_p = ~np.isnan(pur)
Yc, pc = Y[main][:, has_p].astype(np.float64), pur[has_p].copy()
for t in np.unique(ctype[has_p]):  # purity association of each peak: within-cancer-type r of accessibility with array purity, over all tumors with a purity
    m = ctype[has_p] == t
    Yc[:, m] -= Yc[:, m].mean(axis=1, keepdims=True)
    pc[m] -= pc[m].mean()
assoc = (Yc @ pc) / np.sqrt((Yc ** 2).sum(axis=1) * (pc ** 2).sum())
del Yc
rows_main = np.where(main)[0]
lo3, hi3 = np.quantile(assoc, [1 / 3, 2 / 3])
strong6, strong9 = auto & not_test & (e >= 0.6), auto & not_test & (e >= 0.9)
sets = {"copy-neutral reference (main)": (main, {}), "copy-neutral reference, log ratio below 0.05": (main, dict(neutral=0.05)), "copy-neutral reference, log ratio below 0.2": (main, dict(neutral=0.2)),
        "copy-neutral reference, at least 3 neutral tumors": (main, dict(min_neutral=3)),
        "mean of the other tumors, add-back 0": (main, dict(add_back=0.0)), "mean of the other tumors, add-back 0.8": (main, dict(add_back=0.8)), "mean of the other tumors, add-back 1": (main, dict(add_back=1.0)),
        "expected slope >= 0.6": (strong6, {}), "expected slope >= 0.9": (strong9, {}),
        "peaks rising with array purity (top third)": (np.isin(np.arange(len(peaks)), rows_main[assoc >= hi3]), {}),
        "peaks falling with array purity (bottom third)": (np.isin(np.arange(len(peaks)), rows_main[assoc <= lo3]), {})}
vrows = []
for name, (sel, kw) in sets.items():
    V = fractions(sel, halves=True, **kw).reindex(range(n))
    col = "variant_" + name.replace(" ", "_").replace(",", "").replace(">=", "ge").replace("(", "").replace(")", "")
    T[col] = V.atac_fraction.where(V.off_modal >= MIN_OFF_MODAL)
    T["variant"], T["v_odd"], T["v_even"] = T[col], V.atac_fraction_odd, V.atac_fraction_even
    d = T[T.fitted & T.variant.notna()]
    v1, v2 = within_r(d, "atac_fraction", "variant"), within_r(d, "variant", "purity_array")
    rows.append(("variant", name + ": against the main estimate", *v1))
    rows.append(("variant", name + ": against ABSOLUTE purity", *v2))
    dv = T[T.variant.notna()]  # the tumors this variant fits
    rv = dv.variant / dv.purity_array
    rel, rel_pos = within_r(dv, "v_odd", "v_even"), within_r(dv[dv.variant > 0], "v_odd", "v_even")
    vrows.append((name, len(dv), dv.variant.median(), int((dv.variant == 0).sum()), int((dv.variant <= 0.1).sum()), int((rv < 0.6).sum()), int(((rv >= 0.8) & (rv <= 1.2)).sum()), int((rv > 1.2).sum()),
                  rel[0], rel_pos[0], within_r(dv, "variant", "purity_array")[0], v1[0]))
    print(f"   {name:50s} fitted {len(dv):3d} | median {dv.variant.median():.2f} | fraction 0: {vrows[-1][3]:2d} | at most 0.1: {vrows[-1][4]:2d} | ratio below 0.6: {vrows[-1][5]:2d}, 0.8 to 1.2: {vrows[-1][6]:3d} "
          f"| odd/even {rel[0]:.2f}, without fraction 0 {rel_pos[0]:.2f} | with array purity {vrows[-1][10]:+.2f} | with the main estimate {v1[0]:+.2f}", flush=True)
    if "third" in name:
        T["atac_fraction_" + ("rising" if "rising" in name else "falling")] = T.variant
T = T.drop(columns=["variant", "v_odd", "v_even"])
pd.DataFrame(vrows, columns=["variant", "tumors_fitted", "median_fraction", "n_fraction_0", "n_fraction_at_most_0.1", "n_ratio_below_0.6", "n_ratio_0.8_to_1.2", "n_ratio_above_1.2", "reliability_odd_even",
                             "reliability_odd_even_without_fraction_0", "r_with_array_purity", "r_with_main_estimate"]).to_csv(P + "sample_composition_variants.tsv", sep="\t", index=False, float_format="%.4f")
add("variant", "ATAC-seq fraction from rising peaks against falling peaks", within_r(T[T.fitted], "atac_fraction_rising", "atac_fraction_falling"))

# immune and stromal content of each sample
pg = pd.read_csv(P + "peak_genes.tsv", sep="\t")
assert len(pg) == len(peaks)
R = pd.read_parquet(P + "rna.parquet")[samples.sample15]
Rz = (R - R.mean(axis=1).to_numpy()[:, None]) / R.std(axis=1).to_numpy()[:, None]
for name, genes in [("immune", IMMUNE), ("stromal", STROMAL)]:
    T["rna_" + name] = Rz.loc[[g for g in genes if g in Rz.index]].mean(axis=0).to_numpy()
    pk = np.where(pg.gene.isin(genes) & (pg.tss_dist.abs() <= 1000) & auto & not_test)[0]
    Yz = Y[pk].astype(np.float64)
    Yz = (Yz - Yz.mean(axis=1, keepdims=True)) / Yz.std(axis=1, keepdims=True)
    gs = pg.gene[pk].to_numpy()
    half = np.isin(gs, np.unique(gs)[::2])
    T["atac_" + name], T["atac_" + name + "_a"], T["atac_" + name + "_b"] = Yz.mean(axis=0), Yz[half].mean(axis=0), Yz[~half].mean(axis=0)
    print(f"\n{name}: {len(pk)} promoter peaks of {len(np.unique(gs))} genes in ATAC-seq, {sum(g in Rz.index for g in genes)} genes in RNA-seq")
lf = pd.read_csv("data/raw/leukocyte_fraction/TCGA_all_leuk_estimate.masked.20170107.tsv", sep="\t", header=None, names=["type", "aliquot", "leuk"])
T["leukocyte_meth"] = T.sample15.map(lf.assign(s=lf.aliquot.str[:15]).groupby("s").leuk.mean())
por = pd.read_csv(P + "portions_assays.tsv", sep="\t")
print(f"portions (30_tissue_portions.py): methylation and RNA-seq from the same portion in {int((por.methylation == por.rna).sum())} of {len(por)} tumors, "
      f"methylation and the copy-number array in {int((por.methylation == por.copy_number).sum())}, ATAC-seq and methylation in {int((por.atac == por.methylation).sum())}")

print()
for kind, a, b, label in [
        ("reliability", "atac_immune_a", "atac_immune_b", "ATAC-seq immune score, two halves of the genes"),
        ("reliability", "atac_stromal_a", "atac_stromal_b", "ATAC-seq stromal score, two halves of the genes"),
        ("same sample", "leukocyte_meth", "rna_immune", "array sample: leukocyte fraction (methylation) against immune score (RNA-seq)"),
        ("same sample", "purity_array", "leukocyte_meth", "array sample: purity against leukocyte fraction (methylation)"),
        ("same sample", "purity_array", "rna_immune", "array sample: purity against immune score (RNA-seq)"),
        ("same sample", "purity_array", "rna_stromal", "array sample: purity against stromal score (RNA-seq)"),
        ("same sample", "atac_fraction", "atac_immune", "ATAC-seq sample: cancer fraction against immune score"),
        ("same sample", "atac_fraction", "atac_stromal", "ATAC-seq sample: cancer fraction against stromal score"),
        ("across samples", "atac_immune", "leukocyte_meth", "immune: ATAC-seq score against leukocyte fraction (methylation)"),
        ("across samples", "atac_immune", "rna_immune", "immune: ATAC-seq score against RNA-seq score"),
        ("across samples", "atac_stromal", "rna_stromal", "stromal: ATAC-seq score against RNA-seq score"),
        ("across, other trait", "atac_fraction", "leukocyte_meth", "ATAC-seq cancer fraction against array leukocyte fraction"),
        ("across, other trait", "atac_fraction", "rna_immune", "ATAC-seq cancer fraction against array immune score (RNA-seq)"),
        ("across, other trait", "atac_immune", "purity_array", "ATAC-seq immune score against array purity")]:
    add(kind, label, within_r(T[T.fitted] if "atac_fraction" in (a, b) else T, a, b))

# does agreement on the immune trait fall where the cancer fractions of the two samples differ?
F = T[T.fitted].copy()
F["abs_log_ratio"] = np.log(F.atac_fraction.clip(lower=0.05) / F.purity_array).abs()
F["third"] = pd.qcut(F.abs_log_ratio, 3, labels=["fractions most alike", "middle", "fractions least alike"])
print("\nimmune agreement across samples by how alike the two cancer fractions are (thirds of |log ratio|):")
for g, d in F.groupby("third", observed=True):
    for b, lab in [("leukocyte_meth", "leukocyte fraction (methylation)"), ("rna_immune", "immune score (RNA-seq)")]:
        v = within_r(d, "atac_immune", b)
        rows.append(("across samples, by fraction agreement", f"{g}: ATAC-seq immune score against {lab}", *v))
        print(f"   {g:22s} |log ratio| {d.abs_log_ratio.min():.2f} to {d.abs_log_ratio.max():.2f}: against {lab:34s} {fmt(v)}")
z = lambda c: (T[c] - T.groupby("cancer_type")[c].transform("mean")) / T.groupby("cancer_type")[c].transform("std")
T["immune_difference"] = z("atac_immune") - z("leukocyte_meth")  # ATAC-seq sample minus array sample, within-type SD units
F = T[T.fitted].copy()
F["log_ratio"] = np.log(F.atac_fraction.clip(lower=0.05) / F.purity_array)
add("consistency", "log ratio of cancer fractions (ATAC-seq / array) against immune difference (ATAC-seq - array)", within_r(F, "log_ratio", "immune_difference"))

# the same-sample benchmark in the form of Taylor et al. 2018 (Spearman over all tumors, not within cancer type)
sp = lambda a, b: (T[[a, b]].dropna().rank().corr().iloc[0, 1], len(T[[a, b]].dropna()))
for a, b, label in [("leukocyte_meth", "rna_immune", "array sample: leukocyte fraction (methylation) against immune score (RNA-seq)"),
                    ("atac_immune", "leukocyte_meth", "across samples: ATAC-seq immune score against leukocyte fraction (methylation)"),
                    ("atac_immune", "rna_immune", "across samples: ATAC-seq immune score against immune score (RNA-seq)")]:
    r, k = sp(a, b)
    rows.append(("Spearman over all tumors", label, r, np.nan, np.nan, k))
    print(f"Spearman over all tumors  {label:82s} {r:+.2f}, n = {k}")

# ABSOLUTE call quality by the ratio of the two fractions: a wrong ploidy would also make the fractions disagree
pp = pd.read_csv("data/raw/TCGA_absolute_purity.txt", sep="\t").set_index("array").reindex(T.sample15)
T["ploidy"], T["genome_doublings"], T["call_status"] = pp.ploidy.to_numpy(), pp["Genome doublings"].to_numpy(), pp["call status"].to_numpy()
F = T[T.fitted].copy()
F["ratio"] = F.atac_fraction / F.purity_array
F["ratio_group"] = pd.cut(F.ratio, [0, 0.25, 0.6, 0.8, 1.2, 1.65, 99], include_lowest=True)
print("\nfitted tumors by ATAC-seq fraction / array purity:")
print(F.groupby("ratio_group", observed=True).agg(tumors=("ratio", "size"), genome_doubled=("genome_doublings", lambda v: (v > 0).mean()), ploidy_median=("ploidy", "median"),
                                                   purity_array_median=("purity_array", "median"), called=("call_status", lambda v: (v == "called").mean()), fit_r2_median=("fit_r2", "median"),
                                                   atac_immune=("atac_immune", "mean"), atac_stromal=("atac_stromal", "mean"), leukocyte_meth=("leukocyte_meth", "mean"), rna_immune=("rna_immune", "mean")).round(2).to_string())
flat = F[F.atac_fraction <= 0.1]
print(f"tumors with an ATAC-seq fraction of at most 0.1: {len(flat)}, array purity {flat.purity_array.min():.2f} to {flat.purity_array.max():.2f} (median {flat.purity_array.median():.2f}), cancer types {flat.cancer_type.value_counts().to_dict()}")

T.to_csv(P + "sample_composition.tsv", sep="\t", index=False, float_format="%.4f")
pd.DataFrame(rows, columns=["kind", "comparison", "within_type_r", "ci_lo", "ci_hi", "n_tumors"]).to_csv(P + "sample_agreement.tsv", sep="\t", index=False, float_format="%.4f")
