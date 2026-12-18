# Does accessibility within a cancer type follow copy number, and is the link passive dosage? Descriptive, no model is fit.
# Run from repo root: .venv/bin/python src/25_copy_number.py   (about 5 minutes, one GPU for the slopes, after 06_copy_number_arrays.py)
#
#   chromosomes  For each autosome: r across tumors between the chromosome's mean accessibility and its mean copy
#                number (log2 ratio) over the same peaks, both centered within cancer type. Control: the same r
#                against the copy number of each other autosome. All peaks, all tumors with copy number.
#   bins         The same r as for chromosomes, for 10 Mb bins with at least 50 peaks.
#   single peaks r across tumors between a peak's accessibility and its local copy number, centered within cancer
#                type, for all autosomal peaks, by annotation and by the peak's mean accessibility.
#   slopes       Per autosomal peak, the slope of accessibility on local copy number (both centered within cancer
#                type). More copies of a region give more reads whatever the chromatin state (dosage), and dosage
#                shifts every peak in a segment alike, apart from one known effect: a weak peak has few reads, so the
#                +5 pseudo-count in log2((count + 5) per million) flattens its response. The test: promoter minus
#                all other peaks, as the difference of median slopes inside 20 quantile bins of mean accessibility,
#                averaged over bins. Interval from 200 resamples of tumors within cancer type. The printed reading:
#                a difference of at least 0.05 with an interval that excludes zero is read as a response that
#                depends on peak class, and an interval inside +-0.05 as no sign of anything but dosage.
#                Beside it, tighter matchings (100 bins; 20 bins x 5 bins of within-type sd; a regression per bin),
#                and the expected slope under pure dosage with the pseudo-count floor, 1 - 2^(floor - y).
# The single-peak score on the test peaks, with the models' tumor groups and intervals, is the "CN" row of
# 13_evaluate.py.
# Reads the accessibility matrix and peaks through common.load (05_arrays.py) and data/processed/arrays/cn.npy
#       (06_copy_number_arrays.py).
# Writes data/processed/cn_chromosomes.tsv, cn_bins.tsv, cn_peaks.tsv (per-peak r), cn_slope_curve.tsv (slopes by
#        bin of mean accessibility, promoters and other peaks), cn_slope_tests.tsv
import numpy as np
import pandas as pd
import torch

from common import P, load, rowcorr

samples, peaks, Y, B, idx, offset, dist = load()
CN = np.load(P + "arrays/cn.npy")
have = ~np.isnan(CN).all(axis=0)
ctype = samples.cancer_type.to_numpy(dtype=str)[have]
Y, CN = Y[:, have].astype(np.float64), CN[:, have].astype(np.float64)
print("tumors with copy number:", int(have.sum()), "of", len(have))
pd.set_option("display.width", 250)


def within(M):
    """Center the columns (tumors) of M within cancer type, for each row."""
    M = M.copy()
    for t in np.unique(ctype):
        M[..., ctype == t] -= M[..., ctype == t].mean(axis=-1, keepdims=True)
    return M


def corr(a, b):
    return rowcorr(a[None], b[None])[0]


# ---------- chromosomes ----------
chroms = [f"chr{i}" for i in range(1, 23)]
acc = np.array([within(Y[(peaks.chrom == c).to_numpy()].mean(axis=0)) for c in chroms])
cn = np.array([within(CN[(peaks.chrom == c).to_numpy()].mean(axis=0)) for c in chroms])
R = np.array([[corr(acc[i], cn[j]) for j in range(22)] for i in range(22)])
off = R[~np.eye(22, dtype=bool)].reshape(22, 21)
chrom_tab = pd.DataFrame({"chrom": chroms, "n_peaks": [int((peaks.chrom == c).sum()) for c in chroms], "sd_accessibility": acc.std(axis=1),
                          "sd_copy_number": cn.std(axis=1), "r_same_chromosome": np.diag(R), "r_other_chromosomes_median": np.median(off, axis=1),
                          "slope": [(a @ k) / (k @ k) for a, k in zip(acc, cn)]})
chrom_tab.to_csv(P + "cn_chromosomes.tsv", sep="\t", index=False, float_format="%.4f")
print("\nchromosome mean accessibility vs. chromosome mean copy number, across tumors, within cancer type:")
print(chrom_tab.round(3).to_string(index=False))
print("median r over 22 autosomes: same chromosome %.3f (min %.3f, max %.3f) | other chromosomes %.3f"
      % (np.median(np.diag(R)), np.diag(R).min(), np.diag(R).max(), np.median(off)))

# ---------- 10 Mb bins ----------
auto = peaks.chrom.isin(chroms).to_numpy()
key = peaks.chrom + ":" + (peaks.start // 10_000_000).astype(str)
rows = []
for k, g in pd.Series(np.arange(len(peaks)))[auto].groupby(key[auto].to_numpy()):
    if len(g) >= 50:
        a, c = within(Y[g.to_numpy()].mean(axis=0)), within(CN[g.to_numpy()].mean(axis=0))
        rows.append((k, len(g), a.std(), c.std(), corr(a, c), (a @ c) / (c @ c)))
bins = pd.DataFrame(rows, columns=["bin", "n_peaks", "sd_accessibility", "sd_copy_number", "r", "slope"])
bins.to_csv(P + "cn_bins.tsv", sep="\t", index=False, float_format="%.4f")
print("\n10 Mb bins with at least 50 peaks: %d bins, median r %.3f (5th to 95th percentile %.3f to %.3f), median slope %.3f"
      % (len(bins), bins.r.median(), bins.r.quantile(0.05), bins.r.quantile(0.95), bins.slope.median()))

# ---------- single peaks ----------
r = np.full(len(peaks), np.nan)
slope = np.full(len(peaks), np.nan)
for s in range(0, len(peaks), 20000):
    a, c = within(Y[s:s + 20000]), within(CN[s:s + 20000])
    r[s:s + 20000] = rowcorr(a, c)
    slope[s:s + 20000] = (a * c).sum(axis=1) / (c * c).sum(axis=1)
level = Y.mean(axis=1)
pk = peaks.assign(r=r, slope=slope, mean_accessibility=level, promoter=peaks.annotation == "Promoter",
                  level_fifth=pd.qcut(level, 5, labels=["lowest", "2", "3", "4", "highest"]))[auto]
pk[["name", "chrom", "start", "r", "slope", "mean_accessibility"]].to_csv(P + "cn_peaks.tsv", sep="\t", index=False, float_format="%.4f")
summ = lambda g: pd.Series({"n_peaks": len(g), "median_r": g.r.median(), "median_r2": (g.r ** 2).median(), "mean_r2": (g.r ** 2).mean(),
                            "frac_r_above_0": (g.r > 0).mean(), "median_slope": g.slope.median()})
print("\nsingle autosomal peaks, r between accessibility and local copy number across tumors, within cancer type:")
print(pd.concat([summ(pk).to_frame("all autosomal peaks").T, pk.groupby("promoter").apply(summ).rename(index={True: "promoter", False: "distal"}),
                 pk.groupby("level_fifth", observed=True).apply(summ).rename(index=lambda v: f"mean accessibility, {v} fifth")]).round(3).to_string())
del Y, CN, acc, cn

# ---------- slopes: does the response to copy number depend on the kind of peak? ----------
N_BOOT = 200
samples, peaks, Y, B, idx, offset, dist = load()
del B, idx, offset, dist
CN = np.load(P + "arrays/cn.npy", mmap_mode="r")
have = ~np.isnan(CN[0])
auto = np.where(peaks.chrom.isin([f"chr{i}" for i in range(1, 23)]).to_numpy())[0]
ctype = samples.cancer_type.to_numpy(dtype=str)[have]
types = np.unique(ctype)
cols = np.where(have)[0]
print("\nslopes: tumors with copy number", len(cols), "| autosomal peaks", len(auto))


# resample counts: within each cancer type, draw n_t tumors with replacement. Column 0 = the data as observed.
rng = np.random.default_rng(0)
W = np.ones((len(cols), 1 + N_BOOT))
for t in types:
    g = np.where(ctype == t)[0]
    for b in range(1, 1 + N_BOOT):
        W[g, b] = np.bincount(rng.integers(0, len(g), len(g)), minlength=len(g))

dev = "cuda"
Wt = torch.tensor(W, device=dev)
groups = [torch.tensor(np.where(ctype == t)[0], device=dev) for t in types]
onehot = torch.tensor((ctype[:, None] == types[None]).astype(float), device=dev)  # tumors x types
slope = np.empty((len(auto), 1 + N_BOOT), np.float32)
level = np.empty(len(auto))
sd_acc = np.empty(len(auto))
sd_cn = np.empty(len(auto))
floor = float(Y.min())
exp_slope = np.empty(len(auto))  # expected slope under pure dosage with the pseudo-count floor: mean of 1 - 2^(floor - y)

for s in range(0, len(auto), 20000):
    rows = auto[s:s + 20000]
    y = Y[rows][:, cols].astype(np.float64)
    c = CN[rows][:, cols].astype(np.float64)
    level[s:s + len(rows)] = y.mean(axis=1)
    exp_slope[s:s + len(rows)] = (1 - 2.0 ** (floor - y)).mean(axis=1)
    A, C = torch.tensor(y, device=dev), torch.tensor(c, device=dev)
    # weighted within-type sums of squares and products, for every column of resample counts
    cxy = torch.zeros(len(rows), W.shape[1], device=dev, dtype=torch.float64)
    cxx = torch.zeros_like(cxy)
    for g in groups:
        a, k, w = A[:, g], C[:, g], Wt[g]
        n = w.sum(dim=0)
        sa, sk = a @ w, k @ w
        cxy += (a * k) @ w - sa * sk / n
        cxx += (k * k) @ w - sk * sk / n
    slope[s:s + len(rows)] = (cxy / cxx).cpu().numpy()
    # observed within-type sd of accessibility and copy number (for the matching checks)
    Ac = A - (A @ onehot / onehot.sum(0)) @ onehot.T
    Cc = C - (C @ onehot / onehot.sum(0)) @ onehot.T
    sd_acc[s:s + len(rows)] = Ac.std(dim=1).cpu().numpy()
    sd_cn[s:s + len(rows)] = Cc.std(dim=1).cpu().numpy()
print("pseudo-count floor (matrix minimum): %.3f | median slope: %.3f" % (floor, np.nanmedian(slope[:, 0])))

S, E = slope, exp_slope
prom = (peaks.annotation.to_numpy()[auto] == "Promoter")
bin20 = pd.qcut(level, 20, labels=False)
bin100 = pd.qcut(level, 100, labels=False)
ci = lambda v: (np.nanpercentile(v[1:], 2.5), np.nanpercentile(v[1:], 97.5))
fmt = lambda v: "%+.3f (%+.3f to %+.3f)" % (v[0], *ci(v))
med = lambda M: np.nanmedian(M, axis=0)
tests = []


def matched(x, bins, Sm=S, min_n=20):
    """Per resample: mean over bins of median slope in class x minus median slope in the rest of the peaks given."""
    d = []
    for b in np.unique(bins):
        i, j = (bins == b) & x, (bins == b) & ~x
        if i.sum() >= min_n and j.sum() >= min_n:
            d.append(med(Sm[i]) - med(Sm[j]))
    return np.mean(d, axis=0), len(d)


def add(name, v, n_bins, note=""):
    tests.append((name, v[0], *ci(v), n_bins, note))
    print(f"{name:70s} {fmt(v)}  [{n_bins} bins] {note}", flush=True)


v, n = matched(prom, bin20)
add("promoter - other, 20 level bins (the test)", v, n)
lo, hi = ci(v)
if abs(v[0]) >= 0.05 and (lo > 0 or hi < 0):
    print("reading: the response depends on peak class")
elif lo > -0.05 and hi < 0.05:
    print("reading: no sign of anything but dosage at this resolution")
else:
    print("reading: neither rule met (inconclusive)")

# the whole curve
rows = []
for b in range(20):
    i, j = (bin20 == b) & prom, (bin20 == b) & ~prom
    rows.append((b, i.sum(), j.sum(), level[bin20 == b].mean(), np.median(S[i, 0]), *ci(med(S[i])), np.median(S[j, 0]), *ci(med(S[j])),
                 level[i].mean() - level[j].mean(), np.median(sd_acc[i]) - np.median(sd_acc[j]), np.median(sd_cn[i]) - np.median(sd_cn[j]),
                 np.median(E[i]), np.median(E[j]), np.median(S[bin20 == b, 0]) / np.median(E[bin20 == b]), *ci(med(S[bin20 == b]) / np.median(E[bin20 == b]))))
curve = pd.DataFrame(rows, columns=["bin", "n_promoter", "n_other", "mean_level", "slope_promoter", "lo_p", "hi_p", "slope_other", "lo_o", "hi_o",
                                    "level_diff", "sd_acc_diff", "sd_cn_diff", "expected_promoter", "expected_other", "obs_over_exp", "lo_ratio", "hi_ratio"])
curve.to_csv(P + "cn_slope_curve.tsv", sep="\t", index=False, float_format="%.4f")
print(curve.round(3).to_string(index=False))

# tighter matching
v, n = matched(prom, bin100)
add("promoter - other, 100 level bins", v, n)
q = np.zeros(len(level), int)
for b in range(20):
    m = bin20 == b
    q[m] = pd.qcut(sd_acc[m], 5, labels=False)
v, n = matched(prom, bin20 * 5 + q)
add("promoter - other, 20 level bins x 5 sd(accessibility) bins", v, n)
co = []
for b in range(20):
    m = bin20 == b
    X = np.column_stack([np.ones(m.sum()), prom[m], level[m], sd_acc[m], sd_cn[m]])
    X[:, 2:] -= X[:, 2:].mean(axis=0)
    Sm = np.nan_to_num(S[m])
    co.append((np.linalg.pinv(X) @ Sm)[1])
add("OLS promoter coefficient (+level, sd acc, sd cn) per bin, mean", np.mean(co, axis=0), 20, "means, not medians")
pd.DataFrame(tests, columns=["test", "estimate", "lo", "hi", "n_bins", "note"]).to_csv(P + "cn_slope_tests.tsv", sep="\t", index=False, float_format="%.4f")
