# Per-sample GC and signal-strength effects in the ATAC-seq matrix: how large are they, and are they technical or biological?
# Run from the repo root: .venv/bin/python src/38_sample_gc_strength.py   (CPU, about 10 minutes; when the cell-sum cache
# is absent, the 706 MB library matrix is read once to build it)
#
# The ATAC-seq matrix is log2 counts per million with a prior count, then quantile-normalized per library, with no
# GC correction (Corces 2018, supplement). Each tumor's deviation from its cancer type can therefore still follow
# the GC content and the signal strength of a peak. This script measures those per-sample trends and tests whether
# they behave like technical effects or like tumor biology.
#   summaries   From Enformer-train autosomal peaks only (no validation or test peak). A tumor's deviation at a peak
#               is its accessibility minus the mean of its cancer type. Peak strength is the mean accessibility of
#               the peak over all tumors. Peaks are put in 20 x 20 cells by GC content and strength (quantile bins).
#               gc_slope, st_slope: joint least-squares slopes of the deviation on standardized GC and strength.
#               gc_dec1..10, st_dec1..10: mean deviation by decile of GC and of strength (20 summaries).
#               The same from each library of a tumor (deviation from the same cancer-type mean).
#   size        On validation peaks (not used for the fit): share of the within-type variance that the per-tumor
#               function of GC and strength explains, for three forms (two slopes; additive bins; a 20 x 20 surface
#               with shrinkage). The form with the highest share is saved for 39_normalized_target.py.
#   technical   Association with the quality scores of the ATAC-seq sample (linear and gradient boosting, held-out
#               folds), with batch and tissue source site (permutation of labels within cancer type), agreement of
#               the two libraries of a tumor, and the within-tumor test: does the difference between the two
#               libraries of a tumor in a summary follow their difference in quality scores? Two libraries share the
#               nuclei preparation, so that difference is technical by construction. Its slope, applied to the
#               between-tumor spread of the quality scores, gives the share of a summary that this technical path explains.
#   biological  Prediction of each summary from the arrays in held-out tumors (permutation null within cancer type).
#               The model is kernel ridge over tumors, fit per cross-validation fold: a linear kernel of cancer type and purity
#               divided by the penalty of 08_linear_baselines.py, plus linear kernels of the methylation and RNA-seq
#               profiles with the Kmr weights of 20_kernel_ridge.py. The same model with the quality
#               scores as the target is a control: if the arrays predict the quality scores of a library made from
#               another tissue piece, then "predicted from arrays" does not mean "biological". Association with
#               array-side traits (purity, leukocyte fraction, immune and stromal expression scores, proliferation,
#               a CpG-island methylation index, global methylation, copy-number burden, PAM50 in breast cancer).
#   matched     A technical GC or strength effect should act on a peak by its GC or strength, whatever the peak is.
#               (a) island against non-island peaks within the same GC x strength cell, and promoter against other
#               peaks within the same cell: is there a per-tumor contrast left at matched GC and strength?
#               (b) the slopes fit on one class of peaks only (non-island distal, island, promoter): do the classes
#               give the same per-tumor slope? Reliabilities are odd against even chromosomes.
#   dosage      Copy-number dosage is a signal of known size. Does a tumor's strength slope predict its dosage
#               response (cancer fraction fitted from the dosage response, 33_sample_composition.py) given array purity?
# CpG island here: a 501 bp peak with GC >= 0.5 and observed/expected CpG >= 0.6 (the Gardiner-Garden rule on the peak).
# Intervals: resamples of tumor groups (cancer type x fold; common.boot_weights), associations within cancer type.
# Reads the outputs of common.load(), peak_features.tsv, arrays/atac_reps_test.npz, atac_qc.tsv, sample_composition.tsv,
# atac_cancer_fraction.tsv, rna.parquet, arrays/probes.tsv, arrays/cn.npy, and preds/fold/{penalties,kernel_weights}.json
# (all in data/processed/), and data/raw/TCGA_ATAC_identifier_mapping.txt, data/raw/corces_s1/DataS1.xlsx,
# data/raw/hg38.fa, and data/raw/replicates/TCGA-ATAC_PanCan_Log2Norm_Counts.rds (only to build the cache).
# Writes data/processed/sample_gc_strength.tsv (results), sample_gc_strength_tumors.tsv, sample_gc_strength_libraries.tsv,
#        data/processed/arrays/gc_strength_cells.npz (cache of cell sums) and gc_strength_fit.npz (the fitted functions)
import json
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sps

from common import P, boot_weights, cells_of, load, type_purity

t0 = time.time()
NB = 20  # bins per axis
SHRINK = [0, 30, 100, 300, 1000]  # prior counts tried for the surface
rng = np.random.default_rng(0)
samples, peaks, Y, B, idx, offset, dist = load()
n = len(samples)
ctype, fold = samples.cancer_type.to_numpy(dtype=str), samples.fold.to_numpy()
types = np.unique(ctype)
T1 = (ctype[:, None] == types[None, :]).astype(float)
Tm = T1 / T1.sum(axis=0)
W = boot_weights(ctype, fold)
feat = pd.read_csv(P + "peak_features.tsv", sep="\t")
assert (feat.name == peaks.name).all()
gc, cpg = feat.gc.to_numpy(), feat.cpg.to_numpy()
sp, pchrom = peaks.enformer_split.to_numpy(), peaks.chrom.to_numpy()
auto = pchrom != "chrX"
tr_pk, va_pk = np.where((sp == "train") & auto)[0], np.where((sp == "valid") & auto)[0]
mu = Y.mean(axis=1, dtype=np.float64)  # peak strength: mean over all tumors
island = (gc >= 0.5) & (cpg / np.maximum((gc / 2) ** 2, 1e-9) >= 0.6)
promoter = peaks.promoter.to_numpy()
parity = np.array([int(c[3:]) % 2 if c != "chrX" else 0 for c in pchrom])
gc_edges, mu_edges = np.quantile(gc[tr_pk], np.linspace(0, 1, NB + 1)[1:-1]), np.quantile(mu[tr_pk], np.linspace(0, 1, NB + 1)[1:-1])
gcb, mub = np.searchsorted(gc_edges, gc, "right"), np.searchsorted(mu_edges, mu, "right")
zs = {"gc": (gc[tr_pk].mean(), gc[tr_pk].std()), "mu": (mu[tr_pk].mean(), mu[tr_pk].std())}
zgc, zmu = (gc - zs["gc"][0]) / zs["gc"][1], (mu - zs["mu"][0]) / zs["mu"][1]
cell = (((gcb * NB + mub) * 2 + island) * 2 + promoter) * 2 + parity
NC = NB * NB * 8
c_gcb, c_mub, c_isl, c_pro, c_par = np.arange(NC) // 8 // NB, np.arange(NC) // 8 % NB, np.arange(NC) // 4 % 2, np.arange(NC) // 2 % 2, np.arange(NC) % 2
print(f"train autosomal peaks {len(tr_pk)} | validation autosomal peaks {len(va_pk)} | island peaks {island[tr_pk].mean():.3f} | promoter {promoter[tr_pk].mean():.3f} | "
      f"island among promoters {island[tr_pk][promoter[tr_pk]].mean():.3f} | r(GC, strength) over peaks {np.corrcoef(gc[tr_pk], mu[tr_pk])[0, 1]:.3f}", flush=True)

# ---------- cell sums over train peaks: merged tumors and single libraries ----------
z = np.load(P + "arrays/atac_reps_test.npz")
libs = z["libraries"]
idmap = pd.read_csv("data/raw/TCGA_ATAC_identifier_mapping.txt", sep="\t")
tumor_of = dict(zip(idmap.bam_prefix.str.replace("-", "_"), idmap.Case_ID.str[:16]))
lib_tumor = np.array([tumor_of[l] for l in libs])
cols_of = [np.where(lib_tumor == a)[0] for a in samples.atac_col]
two = np.where([len(c) == 2 for c in cols_of])[0]
CACHE = P + "arrays/gc_strength_cells.npz"
Cm = sps.csr_matrix((np.ones(len(tr_pk)), (cell[tr_pk], np.arange(len(tr_pk)))), shape=(NC, len(tr_pk)))
ncell = np.asarray(Cm.sum(axis=1)).ravel()
if not os.path.exists(CACHE):
    import pyreadr
    S = Cm @ Y[tr_pk].astype(np.float64)
    d = pyreadr.read_r("data/raw/replicates/TCGA-ATAC_PanCan_Log2Norm_Counts.rds")[None]
    assert (d.name.to_numpy() == peaks.name.to_numpy()).all() and (np.array(d.columns[7:], dtype=str) == libs).all()
    SL = np.column_stack([Cm @ d[l].to_numpy(dtype=np.float64)[tr_pk] for l in libs])
    del d
    np.savez(CACHE, S=S, SL=SL, ncell=ncell, libraries=libs)
zc = np.load(CACHE)
S, SL = zc["S"], zc["SL"]
assert np.array_equal(zc["ncell"], ncell) and np.array_equal(zc["libraries"], libs)
print(f"cells with peaks: {(ncell > 0).sum()} of {NC}  [{time.time() - t0:.0f} s]", flush=True)

type_sum = S @ Tm  # cell sums of the cancer-type means
Sdev = S - type_sum @ T1.T  # cell sums of each tumor's deviation
lib_col = np.concatenate(cols_of)  # libraries of the cohort tumors
lib_tum = np.concatenate([np.full(len(c), j) for j, c in enumerate(cols_of)])
SLdev = SL[:, lib_col] - (type_sum @ T1.T)[:, lib_tum]
zg_c = np.where(ncell > 0, (Cm @ zgc[tr_pk]) / np.maximum(ncell, 1), 0)
zm_c = np.where(ncell > 0, (Cm @ zmu[tr_pk]) / np.maximum(ncell, 1), 0)


def slopes(SD, mask):
    """Joint least-squares slopes of the deviation on standardized GC and strength over the peaks of the cells in mask
    (cell means as covariates, cells weighted by their number of peaks). Returns (gc slope, strength slope) per column."""
    X = np.column_stack([np.ones(mask.sum()), zg_c[mask], zm_c[mask]])
    beta = np.linalg.solve(X.T @ (X * ncell[mask, None]), X.T @ SD[mask])
    return beta[1], beta[2]


def by_group(SD, key, mask):
    """Mean deviation of the peaks in mask by group key (per cell): (groups x columns) means and peaks per group."""
    G = sps.csr_matrix((np.ones(mask.sum()), (key[mask], np.where(mask)[0])), shape=(int(key.max()) + 1, NC))
    cnt = G @ ncell
    return (G @ SD) / np.maximum(cnt, 1)[:, None], cnt


def contrast(SD, a, b, min_peaks=30):
    """Mean deviation of class a minus class b within the same GC x strength cell, averaged over cells that hold at
    least min_peaks of each (weight n_a n_b / (n_a + n_b)). Also the unmatched difference of the two class means."""
    key = c_gcb * NB + c_mub
    ma, na = by_group(SD, key, a)
    mb, nb_ = by_group(SD, key, b)
    ok = (na >= min_peaks) & (nb_ >= min_peaks)
    w = na[ok] * nb_[ok] / (na[ok] + nb_[ok])
    return (w @ (ma[ok] - mb[ok])) / w.sum(), SD[a].sum(axis=0) / ncell[a].sum() - SD[b].sum(axis=0) / ncell[b].sum(), int(ok.sum()), int(na[ok].sum()), int(nb_[ok].sum())


ALL = ncell > 0
SETS = {"all": ALL, "odd": ALL & (c_par == 1), "even": ALL & (c_par == 0), "non-island distal": ALL & (c_isl == 0) & (c_pro == 0), "island": ALL & (c_isl == 1),
        "promoter": ALL & (c_pro == 1), "non-promoter": ALL & (c_pro == 0), "non-island": ALL & (c_isl == 0)}
SETS.update({f"{k}, {h}": SETS[k] & (c_par == p) for k in ["non-island distal", "island", "promoter"] for h, p in [("odd", 1), ("even", 0)]})
tum = pd.DataFrame({"sample15": samples.sample15, "cancer_type": ctype})
for k, m in SETS.items():
    tum[f"gc_slope|{k}"], tum[f"st_slope|{k}"] = slopes(Sdev, m)
dec_g, _ = by_group(Sdev, c_gcb // 2, ALL)
dec_m, _ = by_group(Sdev, c_mub // 2, ALL)
for i in range(10):
    tum[f"gc_dec{i + 1}"], tum[f"st_dec{i + 1}"] = dec_g[i], dec_m[i]
CON = {}
for name, a, b in [("island vs non-island", c_isl == 1, c_isl == 0), ("promoter vs non-promoter", c_pro == 1, c_pro == 0)]:
    for half, pm in [("", np.ones(NC, bool)), ("|odd", c_par == 1), ("|even", c_par == 0)]:
        m_, u_, k_, na_, nb_ = contrast(Sdev, ALL & a & pm, ALL & b & pm)
        tum[f"matched {name}{half}"], tum[f"unmatched {name}{half}"] = m_, u_
        if not half:
            CON[name] = (k_, na_, nb_)
lib = pd.DataFrame({"library": libs[lib_col], "tumor": lib_tum, "sample15": samples.sample15.to_numpy()[lib_tum]})
lib["gc_slope"], lib["st_slope"] = slopes(SLdev, ALL)
ldg, _ = by_group(SLdev, c_gcb // 2, ALL)
ldm, _ = by_group(SLdev, c_mub // 2, ALL)
for i in range(10):
    lib[f"gc_dec{i + 1}"], lib[f"st_dec{i + 1}"] = ldg[i], ldm[i]

# ---------- helpers: within-cancer-type association with a group bootstrap ----------
rows = []


def add(section, quantity, subset, value, lo=np.nan, hi=np.nan, n_=np.nan, note=""):
    rows.append((section, quantity, subset, value, lo, hi, n_, note))


def wt_r(x, y, Wb=W, T=T1):
    """Within-cancer-type Pearson r of two per-tumor vectors (NaN allowed), with a 95% interval over resamples of tumor groups."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, Wb, T = x[ok], y[ok], Wb[ok], T[ok]
    T = T[:, T.sum(axis=0) > 0]
    nt = np.maximum(T.T @ Wb, 1e-12)
    xc, yc = x[:, None] - T @ ((T.T @ (Wb * x[:, None])) / nt), y[:, None] - T @ ((T.T @ (Wb * y[:, None])) / nt)
    r = (Wb * xc * yc).sum(axis=0) / np.sqrt((Wb * xc ** 2).sum(axis=0) * (Wb * yc ** 2).sum(axis=0))
    return float(r[0]), float(np.nanpercentile(r[1:], 2.5)), float(np.nanpercentile(r[1:], 97.5)), int(ok.sum())


def wt_center(M):
    """Columns centered within cancer type over the rows without NaN (rows with NaN are returned as NaN)."""
    M = np.array(M, float).reshape(len(M), -1)
    ok = np.isfinite(M).all(axis=1)
    out = np.full(M.shape, np.nan)
    for t in types:
        m = ok & (ctype == t)
        if m.sum() >= 2:
            out[m] = M[m] - M[m].mean(axis=0)
    return out


def wt_sd(x):
    xc = wt_center(x)[:, 0]
    return float(np.sqrt(np.nanmean(xc ** 2)))


def wt_ols(y, X, n_boot=1000):
    """Standardized coefficients of y on the columns of X, all centered within cancer type; R^2; group-bootstrap intervals."""
    M = wt_center(np.column_stack([y, X]))
    ok = np.isfinite(M).all(axis=1)
    out = []
    for b in range(n_boot + 1):
        w = W[ok, b]
        Z = M[ok] - (w @ M[ok]) / w.sum()
        Z = Z / np.sqrt((w[:, None] * Z ** 2).sum(axis=0) / w.sum())
        beta = np.linalg.lstsq(Z[:, 1:] * np.sqrt(w)[:, None], Z[:, 0] * np.sqrt(w), rcond=None)[0]
        out.append(np.append(beta, 1 - (w * (Z[:, 0] - Z[:, 1:] @ beta) ** 2).sum() / (w * Z[:, 0] ** 2).sum()))
    out = np.array(out)
    return out[0], np.percentile(out[1:], 2.5, axis=0), np.percentile(out[1:], 97.5, axis=0), int(ok.sum())


MAIN = ["gc_slope|all", "st_slope|all"]
print("\n== summaries ==")
for k in MAIN:
    r = wt_r(tum[k.replace("all", "odd")], tum[k.replace("all", "even")])
    add("summaries", "within-type sd across tumors (log2 units per sd of the peak covariate)", k, wt_sd(tum[k]), n_=n)
    add("summaries", "odd against even chromosomes, within-type r", k, *r)
    print(f"{k:14s} within-type sd {wt_sd(tum[k]):.4f} | odd vs even chromosomes r {r[0]:.3f} ({r[1]:.3f} to {r[2]:.3f})")
r = wt_r(tum[MAIN[0]], tum[MAIN[1]])
add("summaries", "within-type r of gc_slope with st_slope", "all", *r)
print(f"gc_slope with st_slope: {r[0]:+.3f} ({r[1]:+.3f} to {r[2]:+.3f})")
print("within-type sd of the decile summaries, GC:", np.round([wt_sd(tum[f'gc_dec{i + 1}']) for i in range(10)], 3), "| strength:", np.round([wt_sd(tum[f'st_dec{i + 1}']) for i in range(10)], 3))

# ---------- size: variance explained on validation peaks, three forms ----------
key2 = c_gcb * NB + c_mub
mean2, n2 = by_group(Sdev, key2, ALL)  # 400 cells x tumors
mean2L, _ = by_group(SLdev, key2, ALL)
Xadd = np.column_stack([(np.arange(NB * NB) // NB == i) for i in range(NB)] + [(np.arange(NB * NB) % NB == i) for i in range(1, NB)]).astype(float)
solve_add = lambda M2: Xadd @ np.linalg.solve(Xadd.T @ (Xadd * n2[:, None]), Xadd.T @ (M2 * n2[:, None]))  # additive fit, cells weighted by peaks
add2, add2L = solve_add(mean2), solve_add(mean2L)
X3 = np.column_stack([np.ones(ALL.sum()), zg_c[ALL], zm_c[ALL]])
beta3 = np.linalg.solve(X3.T @ (X3 * ncell[ALL, None]), X3.T @ Sdev[ALL])
beta3L = np.linalg.solve(X3.T @ (X3 * ncell[ALL, None]), X3.T @ SLdev[ALL])
Dva = Y[va_pk].astype(np.float64)
Dva -= (Dva @ Tm) @ T1.T
cva = gcb[va_pk] * NB + mub[va_pk]
Xva = np.column_stack([np.ones(len(va_pk)), zgc[va_pk], zmu[va_pk]])
surface = lambda M2, A2, k: A2 + (M2 - A2) * (n2 / (n2 + k))[:, None]
FORMS = {"two slopes": Xva @ beta3, "additive bins": add2[cva], **{f"surface, prior count {k}": surface(mean2, add2, k)[cva] for k in SHRINK}}
print("\n== size on validation peaks (not used for the fit) ==")
tot_t, tot_p = (Dva ** 2).sum(axis=0), (Dva ** 2).sum(axis=1)
best = None
for name, F in FORMS.items():
    res = Dva - F
    pooled = 1 - (res ** 2).sum() / (Dva ** 2).sum()
    per_t, per_p = 1 - (res ** 2).sum(axis=0) / tot_t, 1 - (res ** 2).sum(axis=1) / tot_p
    add("size", "share of within-type variance explained on validation peaks, pooled", name, pooled, n_=len(va_pk))
    add("size", "the same per tumor, median (10th and 90th percentile in the interval columns)", name, np.median(per_t), np.percentile(per_t, 10), np.percentile(per_t, 90), n)
    add("size", "the same per peak across tumors, median (10th and 90th percentile)", name, np.median(per_p), np.percentile(per_p, 10), np.percentile(per_p, 90), len(va_pk))
    print(f"{name:26s} pooled {pooled:.4f} | per tumor median {np.median(per_t):.3f} (10th {np.percentile(per_t, 10):.3f}, 90th {np.percentile(per_t, 90):.3f}) | per peak median {np.median(per_p):.4f} (10th {np.percentile(per_p, 10):.3f}, 90th {np.percentile(per_p, 90):.3f})")
    if best is None or pooled > best[1]:
        best = (name, pooled, per_t)
print("form with the highest pooled share:", best[0])
tum["heldout_share_explained"] = best[2]
kbest = int(best[0].split()[-1]) if best[0].startswith("surface") else None
np.savez(P + "arrays/gc_strength_fit.npz", gc_edges=gc_edges, mu_edges=mu_edges, form=best[0], libraries=libs[lib_col], lib_tumor=lib_tum,
         surface=surface(mean2, add2, kbest if kbest is not None else 1e12), surface_lib=surface(mean2L, add2L, kbest if kbest is not None else 1e12),
         beta_slopes=beta3, beta_slopes_lib=beta3L, zgc=np.array(zs["gc"]), zmu=np.array(zs["mu"]))

# leading components of the within-type accessibility (train peaks, all tumors, in-sample): how much of each is a function of the summaries?
G = np.zeros((n, n))
for s in range(0, len(tr_pk), 40000):
    x = Y[tr_pk[s:s + 40000]].astype(np.float64)
    x -= (x @ Tm) @ T1.T
    G += x.T @ x
lam, U = np.linalg.eigh(G)
lam, U = lam[::-1], U[:, ::-1]
qc = pd.read_csv(P + "atac_qc.tsv", sep="\t")
assert (qc.sample15 == samples.sample15).all()
QCOLS = ["tss", "frip", "log10_reads", "dup_frac", "mito_frac"]
DEC = [f"gc_dec{i + 1}" for i in range(10)] + [f"st_dec{i + 1}" for i in range(10)]
dof = n - len(types)


def adj_r2(y, X):
    Xc, yc = wt_center(X), wt_center(y)[:, 0]
    r2 = 1 - ((yc - Xc @ np.linalg.lstsq(Xc, yc, rcond=None)[0]) ** 2).sum() / (yc ** 2).sum()
    return 1 - (1 - r2) * dof / (dof - np.linalg.matrix_rank(Xc))


print("\n== leading within-type components of accessibility (train peaks, in-sample), adjusted R^2 on ==")
for k in range(8):
    v = [adj_r2(U[:, k], tum[MAIN].to_numpy()), adj_r2(U[:, k], tum[DEC].to_numpy()), adj_r2(U[:, k], qc[QCOLS].to_numpy(float))]
    for nm, x in zip(["two slopes", "20 decile summaries", "5 quality scores"], v):
        add("components", f"adjusted R^2 of component {k + 1} on the {nm} (within type, in-sample)", f"variance share {lam[k] / lam.sum():.3f}", x, n_=n)
    print(f"component {k + 1} (in-sample variance share {lam[k] / lam.sum():.3f}): two slopes {v[0]:.2f} | 20 deciles {v[1]:.2f} | 5 quality scores {v[2]:.2f}")

# peak loadings: is the effect of a component, or of a summary, on a peak a function of the peak's GC and strength?
# A technical GC or strength effect has loadings that are such a function. Loadings of the leading components carry
# little noise (each is a sum over all tumors). Loadings on a summary are noisier, so the share is taken across two
# disjoint halves of the tumors: covariance of the function fitted in half A with the loadings of half B, over the
# covariance of the loadings of the two halves.
Dtr = Y[tr_pk]
Dtr = Dtr - (Dtr @ Tm.astype(np.float32)) @ T1.T.astype(np.float32)
key_gs, key_cls = gcb[tr_pk] * NB + mub[tr_pk], (gcb[tr_pk] * NB + mub[tr_pk]) * 4 + island[tr_pk] * 2 + promoter[tr_pk]


def cell_fit(v, key):
    """Each peak's value replaced by the mean of its cell."""
    return (np.bincount(key, v) / np.maximum(np.bincount(key), 1))[key]


print("\n== loadings: share of a component's peak loadings that is a function of GC and strength ==")
L = Dtr.astype(np.float64) @ U[:, :8]
for k in range(8):
    l = L[:, k] - L[:, k].mean()
    r2a, r2b = [1 - ((l - cell_fit(l, key)) ** 2).sum() / (l ** 2).sum() for key in (key_gs, key_cls)]
    add("loadings", f"component {k + 1}: R^2 across train peaks of the loading on the GC x strength cells", "400 cells", r2a, n_=len(tr_pk))
    add("loadings", f"component {k + 1}: the same with island and promoter class added", "1,600 cells", r2b, n_=len(tr_pk))
    print(f"component {k + 1}: loading R^2 on GC x strength cells {r2a:.3f} | with island and promoter class {r2b:.3f}")
hA, hB = np.isin(fold, [0, 1]), np.isin(fold, [2, 3, 4])
for k in MAIN + ["gc_dec10", "st_dec1", "st_dec10"]:
    sc = wt_center(tum[k])[:, 0]
    bA, bB = [(Dtr[:, h].astype(np.float64) @ sc[h]) / (sc[h] @ sc[h]) for h in (hA, hB)]
    cAB = np.cov(bA, bB)[0, 1]
    sh = [np.cov(cell_fit(bA, key), bB)[0, 1] / cAB for key in (key_gs, key_cls)]
    add("loadings", f"{k}: share of the reproducible per-peak loading that is a function of GC and strength (two halves of the tumors)", "400 cells", sh[0], n_=len(tr_pk), note=f"r of the loadings between halves {np.corrcoef(bA, bB)[0, 1]:.3f}")
    add("loadings", f"{k}: the same with island and promoter class added", "1,600 cells", sh[1], n_=len(tr_pk))
    print(f"{k:14s} loadings reproducible between halves of the tumors at r {np.corrcoef(bA, bB)[0, 1]:.3f} | share that is a function of GC and strength {sh[0]:.3f} | with island and promoter class {sh[1]:.3f}")
# island against non-island peaks with finer matching: GC bins of width 0.02 between 0.50 and 0.80, strength deciles
# of those peaks, cells with at least 20 peaks of each class (the quantile cells above are wide at high GC)
inr = np.where((gc[tr_pk] >= 0.5) & (gc[tr_pk] < 0.8))[0]
fkey = np.floor((gc[tr_pk][inr] - 0.5) / 0.02 + 1e-9).astype(int) * 10 + np.searchsorted(np.quantile(mu[tr_pk][inr], np.linspace(0, 1, 11)[1:-1]), mu[tr_pk][inr], "right")
for half, hm in [("", np.ones(len(inr), bool)), ("|odd", parity[tr_pk][inr] == 1), ("|even", parity[tr_pk][inr] == 0)]:
    ia, ib = hm & island[tr_pk][inr], hm & ~island[tr_pk][inr]
    na, nb_ = np.bincount(fkey[ia], minlength=150), np.bincount(fkey[ib], minlength=150)
    okc = np.where((na >= 20) & (nb_ >= 20))[0]
    w = (na * nb_ / np.maximum(na + nb_, 1))[okc]
    Ma = sps.csr_matrix((np.ones(ia.sum(), np.float32), (fkey[ia], inr[ia])), shape=(150, len(tr_pk)))
    Mn = sps.csr_matrix((np.ones(ib.sum(), np.float32), (fkey[ib], inr[ib])), shape=(150, len(tr_pk)))
    diff = (Ma @ Dtr)[okc] / na[okc, None] - (Mn @ Dtr)[okc] / nb_[okc, None]
    tum["fine-matched island vs non-island" + half] = (w @ diff) / w.sum()
    if not half:
        dg = (w @ ((Ma @ gc[tr_pk])[okc] / na[okc] - (Mn @ gc[tr_pk])[okc] / nb_[okc])) / w.sum()
        dm = (w @ ((Ma @ mu[tr_pk])[okc] / na[okc] - (Mn @ mu[tr_pk])[okc] / nb_[okc])) / w.sum()
        FINE = f"{len(okc)} cells, {int(na[okc].sum())} island and {int(nb_[okc].sum())} non-island peaks; mean GC difference within cells {dg:+.4f}, mean strength difference {dm:+.3f} log2 units"
del Dtr, L
print(f"[{time.time() - t0:.0f} s]", flush=True)

# ---------- technical side ----------
print("\n== technical: quality scores, batch, source site ==")
tum["batch"], tum["tss_site"] = qc.batch.to_numpy(), samples.sample15.str[5:7].to_numpy()
for k in MAIN:
    for q in QCOLS:
        r = wt_r(tum[k], qc[q])
        add("technical", f"within-type r with {q}", k, *r)
    print(f"{k:14s} r with " + " | ".join(f"{q} {wt_r(tum[k], qc[q])[0]:+.2f}" for q in QCOLS))
from sklearn.ensemble import GradientBoostingRegressor
Qc = wt_center(qc[QCOLS].to_numpy(float))
for k in MAIN + ["gc_dec10", "st_dec1", "st_dec10"]:
    yc = wt_center(tum[k])[:, 0]
    pl, pg = np.zeros(n), np.zeros(n)
    for f in range(5):
        tr, te = fold != f, fold == f
        pl[te] = Qc[te] @ np.linalg.lstsq(Qc[tr], yc[tr], rcond=None)[0]
        pg[te] = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0).fit(Qc[tr], yc[tr]).predict(Qc[te])
    for nm, p in [("linear", pl), ("gradient boosting", pg)]:
        r = wt_r(p, yc)
        add("technical", f"held-out folds, 5 quality scores -> summary, {nm}: within-type r (R^2 in note)", k, *r, note=f"R^2 {1 - ((yc - p) ** 2).sum() / (yc ** 2).sum():.3f}")
    print(f"{k:14s} from 5 quality scores, held-out folds: linear r {wt_r(pl, yc)[0]:.3f} (R^2 {1 - ((yc - pl) ** 2).sum() / (yc ** 2).sum():.3f}) | boosting r {wt_r(pg, yc)[0]:.3f} (R^2 {1 - ((yc - pg) ** 2).sum() / (yc ** 2).sum():.3f})")


def eta2(yc, lab):
    """Share of the within-type sum of squares of yc that lies between the levels of lab (within cancer type)."""
    key = pd.Series(ctype + "|" + lab.astype(str))
    return float(((pd.Series(yc).groupby(key.to_numpy()).transform("mean")) ** 2).sum() / (yc ** 2).sum())


for labname in ["batch", "tss_site"]:
    lab = tum[labname].to_numpy()
    nlev = pd.Series(ctype + "|" + lab.astype(str)).nunique()
    for k in MAIN + QCOLS:
        yc = wt_center(tum[k] if k in tum else qc[k])[:, 0]
        obs = eta2(yc, lab)
        null = []
        for _ in range(1000):
            pl_ = lab.copy()
            for t in types:
                m = np.where(ctype == t)[0]
                pl_[m] = lab[rng.permutation(m)]
            null.append(eta2(yc, pl_))
        pval = (1 + np.sum(np.array(null) >= obs)) / 1001
        add("technical", f"share of within-type variance between levels of {labname} (interval: 2.5 to 97.5 percentile of the label-permutation null)", k, obs, np.percentile(null, 2.5), np.percentile(null, 97.5), n, f"levels within type {nlev}; permutation p {pval:.4f}")
        print(f"{labname:9s} {k:14s} between-level share {obs:.3f} | null {np.mean(null):.3f} ({np.percentile(null, 2.5):.3f} to {np.percentile(null, 97.5):.3f}) | p {pval:.4f}")

# the two libraries of a tumor
print("\n== technical: the two libraries of a tumor ==")
raw = pd.read_excel("data/raw/corces_s1/DataS1.xlsx", sheet_name="Sequencing Statistics", header=None)
head = int(np.where(raw[0] == "Library_Name")[0][0])
ls = pd.read_excel("data/raw/corces_s1/DataS1.xlsx", sheet_name="Sequencing Statistics", header=head)
ls["tss"], ls["frip"], ls["log10_reads"] = ls.TSS_Enrichment_Score, ls.FRIP, np.log10(ls.Final_DeDup_reads)
ls["dup_frac"], ls["mito_frac"] = ls.Picard_Duplicate_reads / ls.Aligned_reads, ls.Aligned_reads_rCRSd / ls.Trimmed_reads
ls = ls.set_index("Library_Name")
names = pd.Series(lib.library).str.replace(r"_P[A-Z0-9]+$", "", regex=True)
lq = ls.reindex(names.to_numpy())[QCOLS].to_numpy(float)
print("libraries of the cohort tumors:", len(lib), "| matched to the quality table:", int(np.isfinite(lq).all(axis=1).sum()))
for i, q in enumerate(QCOLS):
    lib[q] = lq[:, i]
i1, i2 = np.array([np.where(lib_tum == j)[0][0] for j in two]), np.array([np.where(lib_tum == j)[0][1] for j in two])
full = lambda v: (lambda o: (o.__setitem__(two, v), o)[1])(np.full(n, np.nan))  # values of the two-library tumors placed in a cohort vector
for k in ["gc_slope", "st_slope"] + DEC:
    a, b = lib[k].to_numpy()[i1], lib[k].to_numpy()[i2]
    r = wt_r(full(a), full(b))
    noise = np.mean((a - b) ** 2) / 2  # variance of one library around the tumor's mean
    add("technical", "library 1 against library 2, within-type r", k, *r, note=f"library-specific sd {np.sqrt(noise):.4f}; within-type sd of the tumor value {wt_sd(full((a + b) / 2)):.4f}")
    if k in ["gc_slope", "st_slope", "gc_dec10", "st_dec1"]:
        print(f"{k:9s} library 1 vs library 2: r {r[0]:.3f} ({r[1]:.3f} to {r[2]:.3f}) | library-specific sd {np.sqrt(noise):.4f} against between-tumor within-type sd {wt_sd(full((a + b) / 2)):.4f}")
dQ = lq[i1] - lq[i2]
okp = np.isfinite(dQ).all(axis=1)
Qtum = qc[QCOLS].to_numpy(float)
print(f"two-library tumors {len(two)} (with quality scores for both libraries: {okp.sum()}) | sd of the library difference in quality scores, relative to the within-type sd between tumors:",
      {q: round(float(dQ[okp, i].std() / wt_sd(Qtum[:, i])), 2) for i, q in enumerate(QCOLS)})
for k, kt in [("gc_slope", MAIN[0]), ("st_slope", MAIN[1])]:
    dS = (lib[k].to_numpy()[i1] - lib[k].to_numpy()[i2])
    yb, Qb = wt_center(tum[kt])[:, 0], wt_center(Qtum)
    out = []
    for b in range(W.shape[1]):
        w2 = W[two, b] * okp
        Xw = np.column_stack([np.ones(len(two)), dQ]) * np.sqrt(w2)[:, None]
        bw = np.linalg.lstsq(np.nan_to_num(Xw), np.nan_to_num(dS * np.sqrt(w2)), rcond=None)[0]
        dc = dS - np.nan_to_num(np.column_stack([np.ones(len(two)), dQ])) @ bw
        r2_within = 1 - (w2 * dc ** 2).sum() / (w2 * (dS - (w2 @ dS) / w2.sum()) ** 2).sum()
        w = W[:, b]
        bb = np.linalg.lstsq(Qb * np.sqrt(w)[:, None], yb * np.sqrt(w), rcond=None)[0]
        r2_between = 1 - (w * (yb - Qb @ bb) ** 2).sum() / (w * yb ** 2).sum()
        pred = Qb @ bw[1:]  # the within-tumor (technical) slopes applied to the between-tumor quality scores
        share = 1 - (w * (yb - pred) ** 2).sum() / (w * yb ** 2).sum()
        rr = (w * yb * pred).sum() / np.sqrt((w * yb ** 2).sum() * (w * pred ** 2).sum())
        out.append(np.concatenate([[r2_within, r2_between, share, rr], bw[1:], bb]))
    out = np.array(out)
    ci = lambda j: (float(out[0, j]), float(np.percentile(out[1:, j], 2.5)), float(np.percentile(out[1:, j], 97.5)))
    add("technical", "within tumor: R^2 of the library difference in the summary on the library difference in 5 quality scores", k, *ci(0), int(okp.sum()))
    add("technical", "between tumors, within type: R^2 of the summary on 5 quality scores (in-sample)", k, *ci(1), n)
    add("technical", "between tumors: share of the summary explained when the within-tumor slopes are applied to the tumors' quality scores", k, *ci(2), n)
    add("technical", "between tumors: within-type r of the summary with that within-tumor-calibrated prediction", k, *ci(3), n)
    for j, q in enumerate(QCOLS):
        add("technical", f"slope on {q}: within tumor (between libraries)", k, *ci(4 + j), int(okp.sum()))
        add("technical", f"slope on {q}: between tumors within type", k, *ci(9 + j), n)
    print(f"{k:9s} within tumor R^2 {ci(0)[0]:.3f} ({ci(0)[1]:.3f} to {ci(0)[2]:.3f}) | between tumors R^2 {ci(1)[0]:.3f} | within-tumor slopes applied between tumors: share {ci(2)[0]:.3f} ({ci(2)[1]:.3f} to {ci(2)[2]:.3f}), r {ci(3)[0]:.3f} ({ci(3)[1]:.3f} to {ci(3)[2]:.3f})")
    print("          slopes within tumor :", {q: f"{ci(4 + j)[0]:+.4f} ({ci(4 + j)[1]:+.4f} to {ci(4 + j)[2]:+.4f})" for j, q in enumerate(QCOLS)})
    print("          slopes between tumors:", {q: f"{ci(9 + j)[0]:+.4f} ({ci(9 + j)[1]:+.4f} to {ci(9 + j)[2]:+.4f})" for j, q in enumerate(QCOLS)})
print(f"[{time.time() - t0:.0f} s]", flush=True)

# ---------- biological side: array-side traits ----------
Tc = pd.read_csv(P + "sample_composition.tsv", sep="\t")
cf = pd.read_csv(P + "atac_cancer_fraction.tsv", sep="\t")
assert (Tc.sample15 == samples.sample15).all() and (cf.sample15 == samples.sample15).all()
Rna = pd.read_parquet(P + "rna.parquet")[samples.sample15]
PROLIF = ["MKI67", "TOP2A", "CCNB1", "BUB1", "CDK1", "AURKA", "PLK1", "CCNA2", "BIRC5", "CDC20", "TYMS", "RRM2"]
have = [g for g in PROLIF if g in Rna.index]
pz = Rna.loc[have].to_numpy(float)
prolif = np.nanmean((pz - np.nanmean(pz, axis=1, keepdims=True)) / np.nanstd(pz, axis=1, keepdims=True), axis=0)
# CpG-island methylation index: mean beta over probes in CpG-dense sequence that are unmethylated on average
from pyfaidx import Fasta
probes = pd.read_csv(P + "arrays/probes.tsv", sep="\t")
fa = Fasta("data/raw/hg38.fa", as_raw=True)
pgc, poe = np.zeros(len(probes)), np.zeros(len(probes))
for c, g in probes.groupby("chrom", sort=False):
    seq = fa[c][:].upper()
    for i, p_ in zip(g.index, g.pos.astype(int)):
        w = seq[max(p_ - 250, 0):p_ + 250]
        gcf = (w.count("G") + w.count("C")) / max(len(w), 1)
        pgc[i], poe[i] = gcf, (w.count("CG") / max(len(w), 1)) / max((gcf / 2) ** 2, 1e-9)
    del seq
complete = ~np.isnan(B).any(axis=1)
bmean = np.nanmean(B, axis=1)
isl_probe = complete & (pgc >= 0.55) & (poe >= 0.65) & (bmean < 0.25)
open_sea = complete & (poe < 0.4)
cimp, glob = B[isl_probe].mean(axis=0, dtype=np.float64), B[open_sea].mean(axis=0, dtype=np.float64)
CNm = np.load(P + "arrays/cn.npy", mmap_mode="r")
burden = np.nanmean(np.abs(np.asarray(CNm[tr_pk[::20]], dtype=np.float64)), axis=0)
print(f"\nproliferation genes found {len(have)} of {len(PROLIF)} | island probes (CpG-dense, mean beta < 0.25) {isl_probe.sum()} | CpG-poor probes {open_sea.sum()}")
tum["cimp_index"], tum["global_methylation"], tum["proliferation"], tum["cn_burden"] = cimp, glob, prolif, burden
TRAITS = {"array purity": samples.purity, "leukocyte fraction (methylation)": Tc.leukocyte_meth, "immune score (RNA-seq)": Tc.rna_immune, "stromal score (RNA-seq)": Tc.rna_stromal,
          "proliferation (RNA-seq)": prolif, "CpG-island methylation index": cimp, "global methylation (CpG-poor probes)": glob, "copy-number burden": burden,
          "ploidy": Tc.ploidy, "genome doublings": Tc.genome_doublings, "ATAC-seq immune score (same sample)": Tc.atac_immune, "ATAC-seq stromal score (same sample)": Tc.atac_stromal,
          "ATAC-seq cancer fraction from dosage (fitted tumors)": Tc.atac_fraction.where(Tc.fitted)}
print("\n== biological: within-type r with traits (array-side unless marked same sample) ==")
MATCHED = ["matched island vs non-island", "matched promoter vs non-promoter", "fine-matched island vs non-island"]
for tname, tv in TRAITS.items():
    msg = []
    for k in MAIN + MATCHED:
        r = wt_r(tum[k], tv)
        add("biological", f"within-type r with {tname}", k, *r)
        msg.append(f"{k.split('|')[0]} {r[0]:+.2f} ({r[1]:+.2f} to {r[2]:+.2f})")
    print(f"{tname:52s} " + " | ".join(msg))
pam = ls.reindex(names.to_numpy()).BRCA_pam50.to_numpy()
pam_t = np.array([pam[np.where(lib_tum == j)[0][0]] for j in range(n)], dtype=object)
br = (ctype == "BRCA") & pd.notna(pam_t) & (pam_t != "NA")
print("PAM50 in BRCA:", pd.Series(pam_t[br]).value_counts().to_dict())
for k in MAIN:
    y = tum[k].to_numpy()[br]
    y = y - y.mean()
    obs = float((pd.Series(y).groupby(pam_t[br]).transform("mean") ** 2).sum() / (y ** 2).sum())
    null = [float((pd.Series(y).groupby(rng.permutation(pam_t[br])).transform("mean") ** 2).sum() / (y ** 2).sum()) for _ in range(2000)]
    add("biological", "share of variance between PAM50 subtypes in BRCA (interval: permutation null)", k, obs, np.percentile(null, 2.5), np.percentile(null, 97.5), int(br.sum()), f"permutation p {(1 + np.sum(np.array(null) >= obs)) / 2001:.4f}")
    print(f"PAM50, {k}: between-subtype share {obs:.3f} | null {np.mean(null):.3f} (to {np.percentile(null, 97.5):.3f}) | p {(1 + np.sum(np.array(null) >= obs)) / 2001:.4f}")

# ---------- biological side: prediction from the arrays in held-out tumors ----------
A = float(json.load(open(P + "preds/fold/penalties.json"))["alpha"])
WTS = json.load(open(P + "preds/fold/kernel_weights.json"))["Kmr"]
TR, TE = [np.where(fold != f)[0] for f in range(5)], [np.where(fold == f)[0] for f in range(5)]
BASE = [type_purity(samples, tr) for tr in TR]


def lin_kernel(M, tr):
    """Linear kernel of tumors x features, centered on the training tumors that have data, mean diagonal 1 over them (20_kernel_ridge.py)."""
    has = ~np.isnan(M).all(axis=1)
    M = np.nan_to_num(M - np.nanmean(M[tr[has[tr]]], axis=0))
    K = M @ M.T
    K *= np.outer(has, has)
    return K / np.mean(np.diag(K)[tr[has[tr]]])


Mb = B[complete].T.astype(np.float64)
Rv = Rna.to_numpy(np.float64)
has_rna = ~np.isnan(Rv).all(axis=0)
Mr = Rv[~np.isnan(Rv[:, has_rna]).any(axis=1)].T
KA = [(BASE[f] / A) @ BASE[f].T + WTS["w_meth"] * lin_kernel(Mb, TR[f]) + WTS["w_rna"] * lin_kernel(Mr, TR[f]) for f in range(5)]
KB = [(BASE[f] / A) @ BASE[f].T for f in range(5)]  # cancer type and purity only
del Mb, Mr, Rv
GROUPS = [g for g in cells_of(ctype, fold) if len(g) >= 2]
Wg = np.array([W[g[0]] for g in GROUPS])  # resample count of each group


def held_out(Tg, K):
    """Out-of-fold kernel-ridge predictions of the columns of Tg (tumors x targets, no NaN)."""
    out = np.empty_like(Tg)
    for f in range(5):
        tr, te = TR[f], TE[f]
        m = Tg[tr].mean(axis=0)
        out[te] = K[f][np.ix_(te, tr)] @ np.linalg.solve(K[f][np.ix_(tr, tr)] + np.eye(len(tr)), Tg[tr] - m) + m
    return out


def pooled_r(pred, y):
    """Within-group r pooled over the cancer type x fold groups of held-out tumors, per column, for every resample."""
    num, dx, dy = [np.zeros((len(GROUPS), y.shape[1])) for _ in range(3)]
    for i, g in enumerate(GROUPS):
        pc, yc = pred[g] - pred[g].mean(axis=0), y[g] - y[g].mean(axis=0)
        num[i], dx[i], dy[i] = (pc * yc).sum(axis=0), (pc ** 2).sum(axis=0), (yc ** 2).sum(axis=0)
    return (Wg.T @ num) / np.sqrt((Wg.T @ dx) * (Wg.T @ dy))  # (resamples, targets)


def perm_within_type(M):
    out = M.copy()
    for t in types:
        m = np.where(ctype == t)[0]
        out[m] = M[rng.permutation(m)]
    return out


resid_qc = lambda v: (lambda vc: vc - Qc @ np.linalg.lstsq(Qc, vc, rcond=None)[0])(wt_center(v)[:, 0])  # within type, quality scores regressed out (all tumors)
TARGETS = {**{k: tum[k].to_numpy() for k in MAIN + DEC + MATCHED}, **{"quality score: " + q: qc[q].to_numpy(float) for q in QCOLS},
           "ATAC-seq immune score (same sample)": Tc.atac_immune.to_numpy(float), "ATAC-seq stromal score (same sample)": Tc.atac_stromal.to_numpy(float),
           **{k + ", quality scores regressed out": resid_qc(tum[k]) for k in MAIN},
           **{f"within-type component {k + 1} of accessibility": U[:, k] for k in range(5)}}
TG = np.column_stack(list(TARGETS.values()))
assert np.isfinite(TG).all()
TG = (TG - TG.mean(axis=0)) / TG.std(axis=0)
print("\n== biological: predicted from the arrays in held-out tumors (within-type r; permutation null within cancer type) ==")
for kname, K in [("methylome + RNA-seq kernels", KA), ("cancer type and purity only", KB)]:
    rr = pooled_r(held_out(TG, K), TG)
    null = np.array([pooled_r(held_out(Tp, K), Tp)[0] for Tp in (perm_within_type(TG) for _ in range(300))])
    for j, tname in enumerate(TARGETS):
        add("biological", f"predicted in held-out tumors from {kname}: within-type r", tname, rr[0, j], np.nanpercentile(rr[1:, j], 2.5), np.nanpercentile(rr[1:, j], 97.5), n,
            f"permutation null 2.5 to 97.5 percentile: {np.nanpercentile(null[:, j], 2.5):+.3f} to {np.nanpercentile(null[:, j], 97.5):+.3f}")
        if kname.startswith("meth") and not tname[:6] in ["gc_dec", "st_dec"] or tname in MAIN:
            print(f"{kname:28s} {tname:52s} r {rr[0, j]:+.3f} ({np.nanpercentile(rr[1:, j], 2.5):+.3f} to {np.nanpercentile(rr[1:, j], 97.5):+.3f}) | null {np.nanpercentile(null[:, j], 2.5):+.3f} to {np.nanpercentile(null[:, j], 97.5):+.3f}")
    if kname.startswith("meth"):
        j0 = [list(TARGETS).index(d_) for d_ in DEC]
        print("   decile summaries, GC 1-10:", np.round(rr[0, j0[:10]], 2), "| strength 1-10:", np.round(rr[0, j0[10:]], 2))
        pa = held_out(TG, K)
        for j, k in enumerate(MAIN):  # does the array prediction of a summary follow the quality scores of the ATAC-seq sample?
            r = wt_r(pa[:, j], Qc @ np.linalg.lstsq(Qc, wt_center(tum[k])[:, 0], rcond=None)[0])
            add("biological", "within-type r of the array prediction of the summary with the part of the summary that the 5 quality scores explain", k, *r)
            print(f"   array prediction of {k} against its quality-score part: r {r[0]:+.3f} ({r[1]:+.3f} to {r[2]:+.3f})")
print(f"[{time.time() - t0:.0f} s]", flush=True)

# ---------- matched sets ----------
print("\n== matched sets: does a contrast remain at matched GC and strength? ==")
for name in ["island vs non-island", "promoter vs non-promoter"]:
    k_, na_, nb_ = CON[name]
    sm, su = wt_sd(tum["matched " + name]), wt_sd(tum["unmatched " + name])
    rel = wt_r(tum[f"matched {name}|odd"], tum[f"matched {name}|even"])
    add("matched", "within-type sd of the per-tumor contrast at matched GC and strength", name, sm, n_=n, note=f"{k_} cells, {na_} and {nb_} peaks")
    add("matched", "within-type sd of the unmatched contrast (difference of the two class means)", name, su, n_=n)
    add("matched", "matched contrast, odd against even chromosomes, within-type r", name, *rel)
    msg = f"{name:26s} cells {k_}, peaks {na_} vs {nb_} | sd matched {sm:.4f}, unmatched {su:.4f} (variance ratio {(sm / su) ** 2:.3f}) | odd vs even r {rel[0]:.3f} |"
    for k in MAIN + ["unmatched " + name]:
        r = wt_r(tum["matched " + name], tum[k])
        add("matched", f"within-type r of the matched contrast with {k}", name, *r)
        msg += f" r with {k.split('|')[0]} {r[0]:+.2f} ({r[1]:+.2f} to {r[2]:+.2f});"
    print(msg)
    c, lo, hi, nn = wt_ols(tum["matched " + name], tum[MAIN].to_numpy())
    add("matched", "R^2 of the matched contrast on the two slopes (within type)", name, c[-1], lo[-1], hi[-1], nn)
    for q in ["tss", "frip"]:
        r = wt_r(tum["matched " + name], qc[q])
        add("matched", f"within-type r of the matched contrast with {q}", name, *r)
    print(f"{'':26s} R^2 on the two slopes {c[-1]:.3f} ({lo[-1]:.3f} to {hi[-1]:.3f}) | r with TSS enrichment {wt_r(tum['matched ' + name], qc.tss)[0]:+.2f}, FRiP {wt_r(tum['matched ' + name], qc.frip)[0]:+.2f}, CpG-island methylation index {wt_r(tum['matched ' + name], cimp)[0]:+.2f}")
name = "fine-matched island vs non-island"
rel = wt_r(tum[name + "|odd"], tum[name + "|even"])
add("matched", "within-type sd of the per-tumor contrast, GC matched to 0.02", name, wt_sd(tum[name]), n_=n, note=FINE)
add("matched", "odd against even chromosomes, within-type r", name, *rel)
print(f"{name}: {FINE} | sd {wt_sd(tum[name]):.4f} | odd vs even r {rel[0]:.3f}")
for lab_, v_ in [("gc_slope", tum[MAIN[0]]), ("st_slope", tum[MAIN[1]]), ("matched island vs non-island (quantile cells)", tum["matched island vs non-island"]), ("TSS enrichment", qc.tss), ("FRiP", qc.frip),
                 ("CpG-island methylation index", cimp), ("ATAC-seq immune score", Tc.atac_immune), ("array purity", samples.purity)]:
    r = wt_r(tum[name], v_)
    add("matched", f"within-type r of the fine-matched contrast with {lab_}", name, *r)
    print(f"   r with {lab_:46s} {r[0]:+.3f} ({r[1]:+.3f} to {r[2]:+.3f})")
print("quality scores against composition (within-type r):")
for q in ["tss", "frip"]:
    msg = []
    for lab_, v_ in [("ATAC-seq immune score", Tc.atac_immune), ("ATAC-seq stromal score", Tc.atac_stromal), ("leukocyte fraction (methylation)", Tc.leukocyte_meth), ("array purity", samples.purity),
                     ("cancer fraction from dosage", Tc.atac_fraction.where(Tc.fitted)), ("CpG-island methylation index", cimp)]:
        r = wt_r(qc[q], v_)
        add("technical", f"within-type r of {q} with {lab_}", q, *r)
        msg.append(f"{lab_} {r[0]:+.2f} ({r[1]:+.2f} to {r[2]:+.2f})")
    print(f"   {q}: " + " | ".join(msg))
print("slopes fit on one class of peaks (a technical effect should give the same slope in every class):")
for s_ in ["gc_slope", "st_slope"]:
    for a, b in [("non-island distal", "island"), ("non-island distal", "promoter"), ("non-promoter", "promoter")]:
        xa, xb = tum[f"{s_}|{a}"], tum[f"{s_}|{b}"]
        r = wt_r(xa, xb)
        ra = wt_r(tum[f"{s_}|{a}, odd"], tum[f"{s_}|{a}, even"]) if f"{s_}|{a}, odd" in tum else (np.nan,) * 4
        rb = wt_r(tum[f"{s_}|{b}, odd"], tum[f"{s_}|{b}, even"]) if f"{s_}|{b}, odd" in tum else (np.nan,) * 4
        c, lo, hi, nn = wt_ols(xb, xa.to_numpy()[:, None])
        ratio = wt_sd(xb) / wt_sd(xa)
        add("matched", f"{s_}: within-type r between the slope from {a} peaks and from {b} peaks", f"{a} | {b}", *r, note=f"split-half reliability {ra[0]:.3f} and {rb[0]:.3f}; sd {wt_sd(xa):.4f} and {wt_sd(xb):.4f}")
        add("matched", f"{s_}: regression slope of the {b}-peak slope on the {a}-peak slope (1 = same effect size)", f"{a} | {b}", c[0] * ratio, lo[0] * ratio, hi[0] * ratio, nn)
        print(f"   {s_} {a:18s} vs {b:9s}: r {r[0]:.3f} ({r[1]:.3f} to {r[2]:.3f}) | split-half reliabilities {ra[0]:.3f}, {rb[0]:.3f} | sd {wt_sd(xa):.4f}, {wt_sd(xb):.4f} | regression slope {c[0] * ratio:.2f}")
    print(f"   {s_} peaks per class:", {k: int(ncell[SETS[k]].sum()) for k in ["non-island distal", "island", "promoter", "non-promoter"]})

# ---------- dosage ----------
print("\n== dosage: does the strength slope predict the dosage response? ==")
frac, pur = Tc.atac_fraction.where(Tc.fitted).to_numpy(float), Tc.purity_array.to_numpy(float)
ratio = frac / pur
st_nat = tum[MAIN[1]].to_numpy() / zs["mu"][1]  # strength slope in natural units: change of the deviation per log2 unit of peak strength
DES = {"cancer fraction from dosage ~ array purity + strength slope + GC slope": (frac, [pur, tum[MAIN[1]], tum[MAIN[0]]], ["array purity", "st_slope", "gc_slope"]),
       "the same + ATAC-seq immune and stromal scores": (frac, [pur, tum[MAIN[1]], tum[MAIN[0]], Tc.atac_immune, Tc.atac_stromal], ["array purity", "st_slope", "gc_slope", "ATAC immune", "ATAC stromal"]),
       "the same + TSS enrichment and FRiP": (frac, [pur, tum[MAIN[1]], tum[MAIN[0]], qc.tss, qc.frip], ["array purity", "st_slope", "gc_slope", "tss", "frip"]),
       "fraction / array purity ~ strength slope + GC slope": (ratio, [tum[MAIN[1]], tum[MAIN[0]]], ["st_slope", "gc_slope"]),
       "breakpoint response ~ cancer fraction from dosage + strength slope + GC slope": (cf.breakpoint_response.to_numpy(float), [frac, tum[MAIN[1]], tum[MAIN[0]]], ["cancer fraction", "st_slope", "gc_slope"]),
       "breakpoint response ~ array purity + strength slope + GC slope": (cf.breakpoint_response.to_numpy(float), [pur, tum[MAIN[1]], tum[MAIN[0]]], ["array purity", "st_slope", "gc_slope"])}
for name, (y, X, labs) in DES.items():
    c, lo, hi, nn = wt_ols(y, np.column_stack(X))
    for j, l in enumerate(labs + ["R^2"]):
        add("dosage", name, l, c[j], lo[j], hi[j], nn, "standardized coefficient, within cancer type" if l != "R^2" else "")
    print(f"{name} (n = {nn}): " + " | ".join(f"{l} {c[j]:+.2f} ({lo[j]:+.2f} to {hi[j]:+.2f})" for j, l in enumerate(labs + ["R^2"])))
# the compression reading in natural units: a sample whose deviations shrink by a share s along peak strength should show a dosage response of (1 + s)
M = wt_center(np.column_stack([ratio, st_nat]))
ok = np.isfinite(M).all(axis=1)
bs = [np.sum(W[ok, b] * M[ok, 0] * M[ok, 1]) / np.sum(W[ok, b] * M[ok, 1] ** 2) for b in range(W.shape[1])]
add("dosage", "slope of fraction / array purity on the strength slope in natural units (compression reading predicts about the mean ratio)", "fitted tumors", bs[0], np.percentile(bs[1:], 2.5), np.percentile(bs[1:], 97.5), int(ok.sum()),
    f"mean ratio {np.nanmean(ratio):.2f}; within-type sd of the natural strength slope {wt_sd(st_nat):.4f}")
print(f"fraction / purity on the natural strength slope: {bs[0]:+.2f} ({np.percentile(bs[1:], 2.5):+.2f} to {np.percentile(bs[1:], 97.5):+.2f}); compression predicts about {np.nanmean(ratio):.2f}; within-type sd of the natural slope {wt_sd(st_nat):.4f}")
for cls, m in [("no positive response (12)", cf.no_positive_response.to_numpy(bool)), ("fraction at most 0.1 (19)", cf.low_fraction.to_numpy(bool))]:
    for k in MAIN + QCOLS:
        v = wt_center(tum[k] if k in tum else qc[k])[:, 0]
        v = v / np.sqrt(np.nanmean(v ** 2))
        fit = Tc.fitted.to_numpy(bool)
        obs = v[m].mean() - v[fit & ~m].mean()
        null = []
        for _ in range(2000):
            pm = np.zeros(n, bool)
            for t in types:
                ii = np.where((ctype == t) & fit)[0]
                pm[rng.choice(ii, int(m[ii].sum()), replace=False)] = True
            null.append(v[pm].mean() - v[fit & ~pm].mean())
        pval = (1 + np.sum(np.abs(null) >= abs(obs))) / 2001
        add("dosage", f"{cls}: mean of the within-type standardized value minus the other fitted tumors (interval: permutation null within type)", k, obs, np.percentile(null, 2.5), np.percentile(null, 97.5), int(m.sum()), f"two-sided permutation p {pval:.4f}")
    print(f"{cls}: " + " | ".join(f"{r_[2].split('|')[0]} {r_[3]:+.2f} (p {r_[7].split()[-1]})" for r_ in rows[-len(MAIN + QCOLS):]))

tum.to_csv(P + "sample_gc_strength_tumors.tsv", sep="\t", index=False, float_format="%.5f")
lib.to_csv(P + "sample_gc_strength_libraries.tsv", sep="\t", index=False, float_format="%.5f")
pd.DataFrame(rows, columns=["section", "quantity", "subset", "value", "ci_lo", "ci_hi", "n", "note"]).to_csv(P + "sample_gc_strength.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.4f")
print(f"done  [{time.time() - t0:.0f} s]")
