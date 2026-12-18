# The dosage response of accessibility, measured against the exact pseudo-count expectation and by the cancer-cell
# content of the ATAC-seq sample.
# Run from the repo root: .venv/bin/python src/34_dosage_exact.py   (about 15 minutes, CPU, under 14 GB; after 33_sample_composition.py)
#
# 25_copy_number.py and 26_cn_breakpoints.py compare the accessibility response to copy number with a linear
# expectation: a peak whose reads are a share e = 1 - 2^(floor - y) of its pseudo-counted value should change by
# e x for a copy-number log ratio x. With the +5 pseudo-count the response is not linear. A peak with read share e
# at log ratio x sits at log2(1 + e (2^x - 1)) above its copy-neutral value, which is more than e x for gains and
# less than e x in size for losses. This script computes the dosage ratios with both the linear and the exact form,
# and then asks how the response depends on the cancer-cell fraction of the ATAC-seq sample
# (33_sample_composition.py) relative to the purity of the array sample.
# Estimand throughout: observed accessibility response / response expected if every read scaled with the copy
# number that the ARRAY sample shows (1 = the ATAC-seq sample responds as the array sample would).
# Reads the ATAC-seq matrix and samples through common.load, data/processed/arrays/cn.npy and cn_samples.tsv and
# the copy-number segment files of data/raw/copy_number/ (all from 06_copy_number_arrays.py),
# cn_breakpoints_summary.tsv (26_cn_breakpoints.py), preds/fold/te_pk.npy (08_linear_baselines.py),
# sample_composition.tsv (33_sample_composition.py), arrays/abs_cn.npz (32_absolute_copy_number.py), and
# data/raw/TCGA_absolute_purity.txt.
#
#   slopes       Tumors are split into two halves by alternating within cancer type. On one half, each peak gets a
#                purity association (the within-cancer-type r of accessibility with array purity). On the other
#                half, the pooled slope of accessibility on local copy number is measured, with values centered
#                within cancer type. The halves then swap (cross-fitting), so a peak is never binned on the tumors
#                that measure its slope. Reported: the pooled slope over the expected slope, for all autosomal
#                peaks, for 20 bins of mean accessibility, and for 100 bins of the purity association. Expected
#                slope: linear (e) and exact (the regression slope of log2(1 + e (2^x - 1)) on x over the same tumors).
#   breakpoints  As 26_cn_breakpoints.py (same breakpoints, same resamples; no ABSOLUTE call enters the first two
#                expectations): observed over expected step on the high-copy side, for gains and losses.
#                exact: log2(1 + e (2^v - 1)) with v the segment's array log ratio, relative to the baseline bins.
#                own fraction: the same form with v replaced by the log ratio expected in the ATAC-seq sample,
#                log2((p C + 2 (1 - p)) / (p ploidy + 2 (1 - p))), where C is the segment's copy number in the
#                cancer cells (from v, ABSOLUTE purity, and ploidy) and p is the ATAC-seq fraction. If the
#                single-fraction mixture describes a sample, observed / own-fraction expectation is 1 for gains
#                and for losses alike.
#                Cross-fitting: a breakpoint on an odd chromosome is grouped by, and takes p from, the ATAC-seq
#                fraction fit on even chromosomes, and the reverse. Given for all peaks and for strong peaks only
#                (e >= 0.8, the class the fraction is fit on).
#   levels       Per tumor, accessibility (minus the mean of the other tumors of the cancer type) and the array log
#                ratio (same subtraction) are averaged over the peaks at each integer copy number of clonal segments
#                (32_absolute_copy_number.py), relative to the tumor's most common level. Observed over expected
#                (exact form, with the array's own log-ratio difference as x) is pooled over tumors and levels as
#                sum(n obs exp) / sum(n exp^2), for levels above (gains) and below (losses) the most common one.
#                Cross-fitting as for breakpoints. Peaks are split by read share e (strong >= 0.8, middle 0.5 to
#                0.8, weak < 0.5) and by thirds of the purity association (within-cancer-type r of accessibility
#                with array purity).
# Exclusions: chrX; subclonal segments and segments above 8 copies (levels); tumors in cancer types with fewer than
# 3 tumors (breakpoints); the grouping by fraction covers only the tumors that 33_sample_composition.py could fit.
# Intervals: 1,000 resamples of tumors.
# Writes data/processed/dosage_exact.tsv (all ratios), dosage_levels.tsv (level contrasts per tumor), and
#        dosage_breakpoints_tumors.tsv (per tumor: breakpoints and their observed and expected steps)
import numpy as np
import pandas as pd

from common import P, load

NB, NL, CHUNK = 100, 20, 50_000
samples, peaks, Y, B, idx, offset, dist = load()
del B, idx, offset, dist
n = len(samples)
CN = np.load(P + "arrays/cn.npy")
ctype = samples.cancer_type.to_numpy(dtype=str)
have_cn = ~np.isnan(CN).all(axis=0)
purity = samples.purity.to_numpy()
auto = np.where(~peaks.chrom.isin(["chrX", "chrY"]).to_numpy())[0]
floor = float(Y.min())
e_all = np.concatenate([(1 - 2.0 ** (floor - Y[s:s + CHUNK].astype(np.float64))).mean(axis=1) for s in range(0, len(Y), CHUNK)])
level = np.concatenate([Y[s:s + CHUNK].mean(axis=1, dtype=np.float64) for s in range(0, len(Y), CHUNK)])
out = []
ci = lambda v: (float(np.percentile(v[1:], 2.5)), float(np.percentile(v[1:], 97.5)))


def single(part, name, expectation, v, extra=""):
    out.append((part, name, expectation, v[0], *ci(v), extra))
    print(f"{part:11s} {name:66s} {expectation} {v[0]:.3f} ({ci(v)[0]:.3f} to {ci(v)[1]:.3f}) {extra}", flush=True)


def report(part, name, lin, exact, extra=""):
    out.append((part, name, "linear", lin[0], *ci(lin), extra))
    out.append((part, name, "exact", exact[0], *ci(exact), extra))
    print(f"{part:11s} {name:66s} linear {lin[0]:.3f} ({ci(lin)[0]:.3f} to {ci(lin)[1]:.3f}) | exact {exact[0]:.3f} ({ci(exact)[0]:.3f} to {ci(exact)[1]:.3f}) {extra}", flush=True)


# ---------- slopes ----------
half = np.zeros(n, int)  # tumors are split into two halves by alternating within cancer type
for t in np.unique(ctype):
    j = np.where(ctype == t)[0]
    half[j] = np.arange(len(j)) % 2


def groups_of(tumors):
    return [g for g in (tumors[ctype[tumors] == t] for t in np.unique(ctype[tumors])) if len(g) >= 2]


def center(M, cols, groups):
    res = np.empty((M.shape[0], len(cols)))
    pos = {t: k for k, t in enumerate(cols)}
    for g in groups:
        k = [pos[t] for t in g]
        v = M[:, g].astype(np.float64)
        res[:, k] = v - v.mean(axis=1, keepdims=True)
    return res


lev_bin = np.minimum((np.argsort(np.argsort(level[auto])) * NL) // len(auto), NL - 1)
acc = {k: np.zeros((n, NB + NL)) for k in "ADEX"}  # per tumor and bin: sum y c, sum c c, sum e c c, sum g c  (100 purity bins, then 20 level bins)
assoc = np.zeros(len(auto))  # purity association of each peak, mean of the two halves (used by the levels part)
exact_slope = np.zeros(len(auto))
for h in (0, 1):
    g_score = groups_of(np.where((half == h) & np.isfinite(purity))[0])
    g_slope = groups_of(np.where((half == 1 - h) & have_cn)[0])
    t_score, t_slope = np.concatenate(g_score), np.concatenate(g_slope)
    xc = center(purity[None, :], t_score, g_score)[0]
    r = np.empty(len(auto))
    for s in range(0, len(auto), CHUNK):
        yc = center(Y[auto[s:s + CHUNK]], t_score, g_score)
        r[s:s + CHUNK] = (yc @ xc) / np.sqrt((yc ** 2).sum(axis=1) * (xc ** 2).sum())
    assoc += r / 2
    b = np.minimum((np.argsort(np.argsort(r)) * NB) // len(r), NB - 1)
    for s in range(0, len(auto), CHUNK):
        rows_ = auto[s:s + CHUNK]
        e = e_all[rows_]
        x = CN[rows_].astype(np.float64)
        yc, cc = center(Y[rows_], t_slope, g_slope), center(x, t_slope, g_slope)
        gc = center(np.log2(1 + e[:, None] * (2.0 ** x - 1)), t_slope, g_slope)
        exact_slope[s:s + CHUNK] += (gc * cc).sum(axis=1) / (cc * cc).sum(axis=1) / 2
        for o_bins, shift in [(b[s:s + CHUNK], 0), (lev_bin[s:s + CHUNK], NB)]:
            o = np.zeros((len(rows_), NB + NL))
            o[np.arange(len(rows_)), o_bins + shift] = 1
            acc["A"][t_slope] += (yc * cc).T @ o
            acc["D"][t_slope] += (cc * cc).T @ o
            acc["E"][t_slope] += (cc * cc * e[:, None]).T @ o
            acc["X"][t_slope] += (gc * cc).T @ o
    print("slopes: half", h, "done", flush=True)
rng = np.random.default_rng(0)
W = np.ones((n, 1001))
W[:, 1:] = rng.multinomial(n, np.full(n, 1 / n), 1000).T
a, d, el, ex = (W.T @ acc[k] for k in "ADEX")
pur = slice(0, NB)
report("slopes", "all autosomal peaks", a[:, pur].sum(1) / el[:, pur].sum(1), a[:, pur].sum(1) / ex[:, pur].sum(1))
for k, name in [(0, "1% of peaks falling most with array purity"), (NB - 1, "1% of peaks rising most with array purity")]:
    report("slopes", name, a[:, k] / el[:, k], a[:, k] / ex[:, k])
for k, name in [(NB, "weakest 5% of peaks (mean accessibility)"), (NB + NL // 2, "bin 11 of 20 by mean accessibility"), (NB + NL - 1, "strongest 5% of peaks")]:
    report("slopes", name, a[:, k] / el[:, k], a[:, k] / ex[:, k])
te = np.load(P + "preds/fold/te_pk.npy")
pos = np.full(len(peaks), -1)
pos[auto] = np.arange(len(auto))
m = pos[te][pos[te] >= 0]
print(f"slopes: expected slope per peak, autosomal test peaks: median linear {np.median(e_all[auto][m]):.3f}, median exact {np.median(exact_slope[m]):.3f}, "
      f"median of exact / linear {np.median(exact_slope[m] / e_all[auto][m]):.3f} (all autosomal peaks {np.median(exact_slope / e_all[auto]):.3f})")
out.append(("slopes", "expected slope per peak, autosomal test peaks, median", "linear", np.median(e_all[auto][m]), np.nan, np.nan, ""))
out.append(("slopes", "expected slope per peak, autosomal test peaks, median", "exact", np.median(exact_slope[m]), np.nan, np.nan, ""))

# ---------- samples: the two cancer fractions of 33_sample_composition.py ----------
T = pd.read_csv(P + "sample_composition.tsv", sep="\t")
assert (T.sample15 == samples.sample15).all()
fitted = T.fitted.to_numpy()
ratio_all = np.where(fitted, T.atac_fraction / T.purity_array, np.nan)
GROUPS = ["ATAC-seq fraction below 0.7 of array purity", "fractions within 0.7 to 1.3", "ATAC-seq fraction above 1.3 of array purity"]
grp_i = lambda r: np.where(np.isnan(r), 3, np.where(r < 0.7, 0, np.where(r <= 1.3, 1, 2)))  # 3 = not fitted
grp = lambda r: np.array(GROUPS + ["not fitted"])[grp_i(r)]
pp = pd.read_csv("data/raw/TCGA_absolute_purity.txt", sep="\t").set_index("array").reindex(samples.sample15)
alpha, ploidy = pp.purity.to_numpy(), pp.ploidy.to_numpy()
frac_other = {1: T.atac_fraction_even.to_numpy(), 0: T.atac_fraction_odd.to_numpy()}  # by parity of the chromosome scored: the fraction from the other chromosomes

# ---------- breakpoints (26_cn_breakpoints.py with the exact expectation) ----------
RAW = "data/raw/copy_number/"
MIN_STEP, MIN_LEN, MIN_PROBES, MAX_GAP, REACH = 0.2, 1_000_000, 100, 100_000, 1_000_000
EDGES = np.array([-1000, -700, -400, -200, -100, -50, -25, -10, 0, 10, 25, 50, 100, 200, 400, 700, 1000]) * 1000
BASE = EDGES[1:] <= -200_000
HIGH = EDGES[:-1] >= 0  # bins of the high-copy side
rng = np.random.default_rng(0)
info = pd.read_csv(P + "cn_samples.tsv", sep="\t").set_index("sample15")
files = pd.read_csv(RAW + "files.tsv", sep="\t").drop_duplicates("file_name").set_index("file_name")
mid, chrom = ((peaks.start + peaks.end) // 2).to_numpy(), peaks.chrom.to_numpy()
rows_of = {c: np.where(chrom == c)[0] for c in np.unique(chrom)}
rows_of = {c: r[np.argsort(mid[r], kind="stable")] for c, r in rows_of.items()}
types = sorted(set(ctype))
S = np.column_stack([Y[:, ctype == t].sum(axis=1, dtype=np.float64) for t in types])
n_type = np.array([(ctype == t).sum() for t in types])
nb = len(EDGES) - 1
KINDS, SETS = ["all", "gain", "loss"], ["all peaks", "strong peaks"]
# per peak set, kind, fraction group (cross-fitted), and tumor: sum over breakpoints of the high-side step, observed and expected (linear, exact, own fraction)
bp = {(s, k): np.zeros((4, n, 4)) for s in SETS for k in KINDS}
n_bp = {(s, k): np.zeros((4, n), int) for s in SETS for k in KINDS}


def high_side(v, b, sel, baseline=True):
    """Sum over the high-side bins of the mean of v over the peaks sel of each bin, relative to the mean over the baseline peaks if asked."""
    if baseline:
        v = v - v[BASE[b] & sel].mean()
    cnt = np.bincount(b[sel], minlength=nb)
    hb = (cnt > 0) & HIGH
    return (np.bincount(b[sel], weights=v[sel], minlength=nb)[hb] / cnt[hb]).sum()


def atac_log_ratio(v, j, p):
    """Log ratio expected in an ATAC-seq sample with cancer fraction p, for a segment whose array log ratio is v."""
    D = alpha[j] * ploidy[j] + 2 * (1 - alpha[j])
    C = max((2.0 ** v * D - 2 * (1 - alpha[j])) / alpha[j], 0.0)
    return np.log2((p * C + 2 * (1 - p)) / (p * ploidy[j] + 2 * (1 - p)))


for j, s15 in enumerate(samples.sample15):
    if n_type[types.index(ctype[j])] < 3 or s15 not in info.index or not isinstance(info.file_name[s15], str):
        continue
    seg = pd.read_csv(RAW + files.file_id[info.file_name[s15]] + ".seg.txt", sep="\t")
    others = np.where((ctype == ctype[j]) & (np.arange(n) != j))[0]
    seg["chrom"] = "chr" + seg.Chromosome.astype(str)
    kt = types.index(ctype[j])
    for c, g in seg.groupby("chrom"):
        if c not in rows_of:
            continue
        par = int(c[3:]) % 2 if c[3:].isdigit() else 1
        p_own = frac_other[par][j] if fitted[j] and np.isfinite(alpha[j]) else np.nan
        gi = int(grp_i(np.array(p_own / T.purity_array[j] if fitted[j] else np.nan)))
        g = g.sort_values("Start")
        st, en, val, npr = g.Start.to_numpy(), g.End.to_numpy(), g.Segment_Mean.to_numpy(), g.Num_Probes.to_numpy()
        ok = (en - st >= MIN_LEN) & (npr >= MIN_PROBES)
        for q in np.where(ok[:-1] & ok[1:] & (st[1:] - en[:-1] <= MAX_GAP) & (np.abs(val[1:] - val[:-1]) >= MIN_STEP))[0]:
            step, where = val[q + 1] - val[q], (en[q] + st[q + 1]) / 2
            r = rows_of[c]
            r = r[np.searchsorted(mid[r], where - REACH):np.searchsorted(mid[r], where + REACH, "right")]
            r = r[(mid[r] < en[q]) | (mid[r] > st[q + 1])]
            dd = (mid[r] - where) * np.sign(step)
            b = np.digitize(dd, EDGES) - 1
            keep = (b >= 0) & (b < nb)
            r, b, dd = r[keep], b[keep], dd[keep]
            if BASE[b].sum() < 5:
                continue
            rng.choice(others)  # the placebo draw of 26_cn_breakpoints.py, kept so that the resamples below are the same
            y = Y[r, j].astype(np.float64)
            z = y - (S[r, kt] - y) / (n_type[kt] - 1)
            lo_v, hi_v = min(val[q], val[q + 1]), max(val[q], val[q + 1])
            e = e_all[r]
            xg = np.log2(1 + e * (2.0 ** np.where(dd < 0, lo_v, hi_v) - 1))
            own = np.log2(1 + e * (2.0 ** np.where(dd < 0, atac_log_ratio(lo_v, j, p_own), atac_log_ratio(hi_v, j, p_own)) - 1)) if np.isfinite(p_own) else np.full(len(r), np.nan)
            kind = "gain" if abs(lo_v) < 0.1 else "loss" if abs(hi_v) < 0.1 else None
            for sname, sel in [("all peaks", np.ones(len(r), bool)), ("strong peaks", e >= 0.8)]:
                if (BASE[b] & sel).sum() < 5:
                    continue
                add = np.array([high_side(z, b, sel) * abs(step), high_side(e, b, sel, baseline=False) * step ** 2, high_side(xg, b, sel) * abs(step), high_side(own, b, sel) * abs(step)])
                for k in ["all"] + ([kind] if kind else []):
                    bp[sname, k][gi, j] += np.nan_to_num(add)
                    n_bp[sname, k][gi, j] += 1
W = np.ones((n, 1001))
W[:, 1:] = rng.multinomial(n, np.full(n, 1 / n), 1000).T
old = pd.read_csv(P + "cn_breakpoints_summary.tsv", sep="\t").set_index("quantity").estimate
for k, name in [("all", "observed / expected from dosage, high side 0 to 1 Mb"), ("gain", "observed / expected from dosage, gains, high side 0 to 1 Mb"), ("loss", "observed / expected from dosage, losses, high side 0 to 1 Mb")]:
    t = bp["all peaks", k].sum(axis=(0, 1))
    assert abs(t[0] / t[1] - old[name]) < 2e-4, (k, t[0] / t[1], old[name])  # reproduces 26_cn_breakpoints.py
print("breakpoints: the linear ratios reproduce cn_breakpoints_summary.tsv")
for sname in SETS:
    for gname, gs in [("all tumors", [0, 1, 2, 3]), ("fitted tumors", [0, 1, 2])] + [(g, [i]) for i, g in enumerate(GROUPS)]:
        t = {k: W.T @ bp[sname, k][gs].sum(axis=0) for k in KINDS}  # (1 + resamples, 4)
        cnt = {k: n_bp[sname, k][gs].sum(axis=0) for k in KINDS}
        for k in KINDS:
            report("breakpoints", f"{sname}, {gname}: {k}", t[k][:, 0] / t[k][:, 1], t[k][:, 0] / t[k][:, 2], f"[{int(cnt[k].sum())} breakpoints in {int((cnt[k] > 0).sum())} tumors]")
        report("breakpoints", f"{sname}, {gname}: gains minus losses", t["gain"][:, 0] / t["gain"][:, 1] - t["loss"][:, 0] / t["loss"][:, 1], t["gain"][:, 0] / t["gain"][:, 2] - t["loss"][:, 0] / t["loss"][:, 2])
        if gname != "all tumors":  # the own-fraction expectation exists for fitted tumors only
            for k in KINDS:
                single("breakpoints", f"{sname}, {gname}: {k}", "own fraction", t[k][:, 0] / t[k][:, 3])
            single("breakpoints", f"{sname}, {gname}: gains minus losses", "own fraction", t["gain"][:, 0] / t["gain"][:, 3] - t["loss"][:, 0] / t["loss"][:, 3])
tot = bp["all peaks", "all"].sum(axis=0)
tot_s = bp["strong peaks", "all"].sum(axis=0)
with np.errstate(invalid="ignore", divide="ignore"):
    pd.DataFrame({"sample15": samples.sample15, "breakpoints": n_bp["all peaks", "all"].sum(axis=0), "observed_step": tot[:, 0], "expected_step_linear": tot[:, 1], "expected_step_exact": tot[:, 2],
                  "response_all_peaks": tot[:, 0] / tot[:, 2], "response_strong_peaks": tot_s[:, 0] / tot_s[:, 2]}).to_csv(P + "dosage_breakpoints_tumors.tsv", sep="\t", index=False, float_format="%.4f", na_rep="NaN")
del S

# ---------- levels ----------
ab = np.load(P + "arrays/abs_cn.npz")
C, SUB = ab["total"][auto], ab["subclonal"][auto]
Ya, Xa, ea = Y[auto], CN[auto], e_all[auto]
del Y, CN
odd = (np.array([int(c[3:]) for c in peaks.chrom.to_numpy()[auto]]) % 2 == 1).astype(int)
e_cls = np.where(ea >= 0.8, 0, np.where(ea >= 0.5, 1, 2))
a_cls = np.minimum((np.argsort(np.argsort(assoc)) * 3) // len(assoc), 2)  # 0 = falls with array purity, 2 = rises
cell0 = (e_cls * 3 + a_cls) * 2 + odd  # 18 cells of peaks
E_NAMES, A_NAMES = ["strong peaks", "middle peaks", "weak peaks"], ["falling with purity", "middle third", "rising with purity"]
rows = []
for j in range(n):
    same = np.where((ctype == ctype[j]) & (np.arange(n) != j))[0]
    if len(same) < 2 or np.isnan(C[:, j]).all() or np.isnan(Xa[:, j]).all():
        continue
    oth = same[~np.isnan(Xa[:, same]).all(axis=0)]
    c = C[:, j]
    ok = ~np.isnan(c) & ~SUB[:, j] & (c <= 8) & ~np.isnan(Xa[:, j])
    dz = Ya[ok, j].astype(np.float64) - Ya[ok][:, same].mean(axis=1, dtype=np.float64)
    xo = Xa[ok, j].astype(np.float64) - (np.nan_to_num(Xa[ok][:, oth]).mean(axis=1, dtype=np.float64) if len(oth) else 0)
    cell = cell0[ok] * 9 + c[ok].astype(int)
    cnt = np.bincount(cell, minlength=18 * 9)
    with np.errstate(invalid="ignore"):
        mz, mx = np.bincount(cell, weights=dz, minlength=18 * 9) / cnt, np.bincount(cell, weights=xo, minlength=18 * 9) / cnt
    cnt2, mz, mx = cnt.reshape(18, 9), mz.reshape(18, 9), mx.reshape(18, 9)
    modal = np.argmax(np.where(cnt2 >= 300, cnt2, 0), axis=1)  # most common level of each cell
    dx_cell = (mx - mx[np.arange(18), modal][:, None]).reshape(-1)
    with np.errstate(invalid="ignore"):
        mg = (np.bincount(cell, weights=np.log2(1 + ea[ok] * (2.0 ** dx_cell[cell] - 1)), minlength=18 * 9) / cnt).reshape(18, 9)
        ml = (np.bincount(cell, weights=ea[ok] * dx_cell[cell], minlength=18 * 9) / cnt).reshape(18, 9)
    for k in range(18):
        if cnt2[k, modal[k]] < 300:
            continue
        for l in np.where(cnt2[k] >= 300)[0]:
            if l != modal[k]:
                rows.append((j, k // 6, (k // 2) % 3, k % 2, l - modal[k], cnt2[k, l], mz[k, l] - mz[k, modal[k]], mx[k, l] - mx[k, modal[k]], ml[k, l], mg[k, l]))
R = pd.DataFrame(rows, columns=["j", "e_cls", "a_cls", "odd", "dC", "n_peaks", "dz", "dx", "linear", "exact"])
R = R[R.dx.abs() >= 0.1]
R["ratio"] = ratio_all[R.j]
other_half = np.where(R.odd == 1, T.atac_fraction_even.to_numpy()[R.j], T.atac_fraction_odd.to_numpy()[R.j])  # fraction from the chromosomes not scored
R["ratio_cross"] = np.where(fitted[R.j], other_half / T.purity_array.to_numpy()[R.j], np.nan)
R.to_csv(P + "dosage_levels.tsv", sep="\t", index=False, float_format="%.4f")
print(f"levels: {len(R)} level contrasts in {R.j.nunique()} tumors")
Wl = np.ones((n, 1001))
Wl[:, 1:] = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), 1000).T


def pooled(d):
    """Observed over expected, pooled as sum(n obs exp) / sum(n exp^2), for both expectations and every resample."""
    res = []
    for col in ["linear", "exact"]:
        num, den = np.zeros(n), np.zeros(n)
        np.add.at(num, d.j.to_numpy(), (d.n_peaks * d.dz * d[col]).to_numpy())
        np.add.at(den, d.j.to_numpy(), (d.n_peaks * d[col] ** 2).to_numpy())
        res.append((Wl.T @ num) / (Wl.T @ den))
    return res


def both(part, name, d):
    for sign, lab in [(1, "gains"), (-1, "losses")]:
        dd = d[np.sign(d.dC) == sign]
        if dd.j.nunique() >= 5:
            report(part, f"{name}: {lab}", *pooled(dd), f"[{dd.j.nunique()} tumors]")


strong = R[R.e_cls == 0]
both("levels", "strong peaks, all tumors", strong)
for g in GROUPS:
    both("levels", f"strong peaks, {g} (same chromosomes)", strong[grp(strong.ratio.to_numpy()) == g])
for g in GROUPS:
    both("levels", f"strong peaks, {g} (cross-fitted)", strong[grp(strong.ratio_cross.to_numpy()) == g])
agree = R[grp(R.ratio_cross.to_numpy()) == GROUPS[1]]
for k in (1, 2):
    both("levels", f"{E_NAMES[k]}, fractions within 0.7 to 1.3 (cross-fitted)", agree[agree.e_cls == k])
for k in range(3):
    for q in range(3):
        d = agree[(agree.e_cls == k) & (agree.a_cls == q)]
        report("levels", f"{E_NAMES[k]}, {A_NAMES[q]}, fractions within 0.7 to 1.3: gains and losses", *pooled(d), f"[{d.j.nunique()} tumors]")
pd.DataFrame(out, columns=["part", "quantity", "expectation", "observed_over_expected", "ci_lo", "ci_hi", "note"]).to_csv(P + "dosage_exact.tsv", sep="\t", index=False, float_format="%.4f")
