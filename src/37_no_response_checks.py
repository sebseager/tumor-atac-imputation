# Three checks on the ATAC-seq samples that show little or no response to their tumor's copy-number profile.
# Run from the repo root: .venv/bin/python src/37_no_response_checks.py   (CPU, about 15 minutes; after 36_sample_evidence.py)
#
# 19 fitted tumors have an ATAC-seq cancer fraction of at most 0.1, and 12 of them show no positive response to copy
# number (fit of 33_sample_composition.py; classes in atac_cancer_fraction.tsv from 36_sample_evidence.py). The cause
# is not known. The three checks below do not repeat that fit:
#   sex     Recorded sex of the donor (GDC) against the accessibility of the XIST promoter region on chrX in the
#           ATAC-seq sample (4 peaks at the 5' end of XIST; the peak set has no chrY). This identity check does
#           not use copy number. Limits: female tumors can lose the inactive X and XIST, and some male tumors
#           (testicular germ cell) express XIST, so only a clear pattern across the low-response tumors would mean
#           a sample swap. A second score uses the chrX peaks that differ most between the recorded sexes, chosen
#           without the scored tumor.
#   match   Does the tumor's accessibility deviation follow another tumor's copy-number profile better than its own?
#           Strong autosomal non-test peaks in bins of 100 consecutive peaks. The deviation is taken three ways:
#           from the cohort mean, from the mean of the other tumors of the cancer type, and from the copy-neutral
#           tumors of the type (the reference of 33_sample_composition.py). Each tumor's binned deviation is
#           correlated with every tumor's binned array log ratio (for the type-mean form, minus the type's mean
#           log ratio). A swap inside the cohort would show as a high correlation with one other tumor. Tumors that
#           are the best match of many others ("hubs") are listed. Only the 332 cohort tumors can be tested; a swap
#           with a donor outside the cohort cannot.
#   arms    The same cancer-fraction fit as 33_sample_composition.py, restricted to arm-level events (an arm on which
#           at least 90% of the called peaks share one clonal integer copy number; chromosome arms from the UCSC
#           hg38 cytoBand table), and to the remaining segments. Arm-level events are mostly early, clonal events
#           that every part of a tumor should carry. A sample with few cancer cells shows no response at either.
#           A part of the tumor that lacks later, sub-arm alterations would respond at arm-level events only.
# Reads the outputs of common.load(), data/processed/atac_cancer_fraction.tsv, data/processed/arrays/cn.npy,
# data/processed/arrays/abs_cn.npz, data/raw/d_gdc_sex/cases_sex.tsv (GDC demographic sex per case), and
# data/raw/cytoband/cytoBand.txt.gz from https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/cytoBand.txt.gz
# (md5 6677dd50caf19b0c3626b99ce67ca073, downloaded 2026-12-17).
# Writes data/processed/no_response_checks.tsv (results) and data/processed/no_response_checks_tumors.tsv (one row per tumor)
import time

import numpy as np
import pandas as pd

from common import P, load

t0 = time.time()
E_MIN, NEUTRAL, MIN_NEUTRAL, MIN_PEAKS = 0.8, 0.1, 2, 500  # as 33_sample_composition.py
GRID = np.concatenate([[0.0], np.linspace(0.02, 1.5, 149)])
samples, peaks, Y, B, idx, offset, dist = load()
del B
n = len(samples)
ctype = samples.cancer_type.to_numpy(dtype=str)
cf = pd.read_csv(P + "atac_cancer_fraction.tsv", sep="\t")
assert (cf.sample15 == samples.sample15).all()
low, nores, fitted = cf.low_fraction.to_numpy(bool), cf.no_positive_response.to_numpy(bool), cf.fitted.to_numpy(bool)
sub = cf.low_fraction_subgroup.fillna("").to_numpy()
pchrom = peaks.chrom.to_numpy()
auto, not_test = pchrom != "chrX", (peaks.enformer_split != "test").to_numpy()
mid = ((peaks.start + peaks.end) // 2).to_numpy()
rows = []
add = lambda check, quantity, group, value, n_=np.nan, note="": rows.append((check, quantity, group, value, n_, note))
out = pd.DataFrame({"sample15": samples.sample15, "cancer_type": ctype, "fitted": fitted, "atac_fraction": cf.atac_fraction, "low_fraction": low, "no_positive_response": nores, "low_fraction_subgroup": sub})
rng = np.random.default_rng(0)

# ---------- sex ----------
sex = pd.read_csv("data/raw/d_gdc_sex/cases_sex.tsv", sep="\t").drop_duplicates("submitter_id").set_index("submitter_id")["demographic.sex_at_birth"].reindex(samples.patient12).to_numpy()
female, male = sex == "female", sex == "male"
xist = np.where((pchrom == "chrX") & (peaks.start >= 73850000) & (peaks.end <= 73853000) & not_test)[0]
xs = Y[xist].mean(axis=0)
auc = lambda s, a, b: float((s[a][:, None] > s[b][None, :]).mean() + 0.5 * (s[a][:, None] == s[b][None, :]).mean())
cut = (np.median(xs[female]) + np.median(xs[male])) / 2
call_f = xs > cut
out["recorded_sex"], out["xist_score"], out["xist_call"] = sex, xs, np.where(call_f, "female", "male")
xp = np.where((pchrom == "chrX") & not_test)[0]
Yx = Y[xp].astype(np.float64)
score2 = np.zeros(n)
for j in range(n):  # chrX peaks that differ most between the recorded sexes, chosen without tumor j
    f_, m_ = female & (np.arange(n) != j), male & (np.arange(n) != j)
    d = Yx[:, f_].mean(axis=1) - Yx[:, m_].mean(axis=1)
    t = d / np.sqrt(Yx[:, f_].var(axis=1) / f_.sum() + Yx[:, m_].var(axis=1) / m_.sum())
    top = np.argsort(-np.abs(t))[:50]
    mu_, sd_ = Yx[top][:, f_ | m_].mean(axis=1), Yx[top][:, f_ | m_].std(axis=1)
    score2[j] = np.mean(np.sign(t[top]) * (Yx[top, j] - mu_) / sd_)
out["chrx_score"] = score2
cut2 = (np.median(score2[female]) + np.median(score2[male])) / 2
call2 = score2 > cut2
print(f"== sex ==\nrecorded: {female.sum()} female, {male.sum()} male, {n - female.sum() - male.sum()} missing | XIST peaks used: {len(xist)} ({', '.join(peaks.name.to_numpy()[xist])})")
for nm, s, c in [("XIST region score", xs, call_f), ("50 most sex-specific chrX peaks (chosen without the tumor)", score2, call2)]:
    dis = (c != female) & (female | male)
    add("sex", f"{nm}: area under the curve for recorded sex", "all tumors", auc(s, female, male), int((female | male).sum()))
    add("sex", f"{nm}: tumors whose call differs from the recorded sex", "all tumors", int(dis.sum()), int((female | male).sum()), "recorded female called male: %d; recorded male called female: %d" % ((dis & female).sum(), (dis & male).sum()))
    for g, m in [("fraction at most 0.1 (19)", low), ("no positive response (12)", nores), ("other fitted tumors", fitted & ~low)]:
        add("sex", f"{nm}: tumors whose call differs from the recorded sex", g, int((dis & m).sum()), int(m.sum()), "; ".join(f"{a} {b} recorded {c_}" for a, b, c_ in zip(samples.sample15[dis & m], ctype[dis & m], sex[dis & m])))
    print(f"{nm}: AUC {auc(s, female, male):.3f} | discordant {dis.sum()} of {(female | male).sum()} (recorded female called male {(dis & female).sum()}, recorded male called female {(dis & male).sum()}) | among the 19 low-fraction: {(dis & low).sum()} | among the 12 with no response: {(dis & nores).sum()} | other fitted: {(dis & fitted & ~low).sum()} of {(fitted & ~low).sum()}")
    print("   discordant by cancer type:", pd.Series(ctype[dis]).value_counts().to_dict())
both = (call_f != female) & (call2 != female) & (female | male)
out["sex_discordant_both_scores"] = both
add("sex", "tumors discordant on both scores", "all tumors", int(both.sum()), n, "; ".join(f"{a} {b} recorded {c_}" for a, b, c_ in zip(samples.sample15[both], ctype[both], sex[both])))
add("sex", "tumors discordant on both scores", "fraction at most 0.1 (19)", int((both & low).sum()), int(low.sum()), "; ".join(samples.sample15[both & low]))
print(f"discordant on both scores: {both.sum()} ({'; '.join(f'{a} {b} recorded {c_}' for a, b, c_ in zip(samples.sample15[both], ctype[both], sex[both]))}) | among the 19 low-fraction: {(both & low).sum()}")
del Yx

# ---------- shared: strong autosomal non-test peaks, deviations under three baselines ----------
floor = float(Y.min())
e = np.concatenate([(1 - 2.0 ** (floor - Y[s:s + 50000].astype(np.float64))).mean(axis=1) for s in range(0, len(Y), 50000)])
main = np.where(auto & not_test & (e >= E_MIN))[0]
Ys, es = Y[main].astype(np.float64), e[main]
X = np.asarray(np.load(P + "arrays/cn.npy", mmap_mode="r")[main], dtype=np.float64)
ab = np.load(P + "arrays/abs_cn.npz")
Cs, SUB = ab["total"][main], ab["subclonal"][main]
has_cn = ~np.isnan(X).all(axis=0)
ch = pchrom[main]
bins, cur = np.zeros(len(main), int), 0
for c in pd.unique(ch):
    m = np.where(ch == c)[0]
    bins[m] = cur + np.arange(len(m)) // 100
    cur = bins[m].max() + 1


def binmean(M):
    o = np.zeros((cur, M.shape[1]))
    np.add.at(o, bins, np.nan_to_num(M))
    return o / np.maximum(np.bincount(bins, minlength=cur)[:, None] - np.zeros((cur, M.shape[1])), 1)


def unit(M):
    M = M - M.mean(axis=0)
    return M / np.maximum(np.linalg.norm(M, axis=0), 1e-12)


dev_type, dev_neu = np.full(Ys.shape, np.nan), np.full(Ys.shape, np.nan)
Xtype = np.zeros(Ys.shape)  # mean log ratio of the other tumors of the type
for j in range(n):
    same = np.where((ctype == ctype[j]) & (np.arange(n) != j))[0]
    if len(same) < 2:
        continue
    dev_type[:, j] = Ys[:, j] - Ys[:, same].mean(axis=1)
    oth = same[has_cn[same]]
    Xtype[:, j] = np.nan_to_num(X[:, oth]).mean(axis=1) if len(oth) else 0
    neu = np.abs(X[:, same]) < NEUTRAL
    k = neu.sum(axis=1)
    dev_neu[:, j] = Ys[:, j] - np.where(k >= MIN_NEUTRAL, np.where(neu, Ys[:, same], 0).sum(axis=1) / np.maximum(k, 1), np.nan)
print(f"\nstrong autosomal non-test peaks {len(main)} | bins {cur}  [{time.time() - t0:.0f} s]", flush=True)

# ---------- match ----------
print("\n== match: own copy-number profile against every other tumor's ==")
Xb = binmean(X)
FORMS = {"cohort mean": (unit(binmean(Ys - Ys.mean(axis=1, keepdims=True))), lambda j: unit(binmean(X - np.nanmean(X, axis=1, keepdims=True)))),
         "mean of the other tumors of the type": (unit(binmean(dev_type)), None), "copy-neutral tumors of the type": (unit(binmean(dev_neu)), lambda j: unit(Xb))}
ok_t = has_cn & ~np.isnan(dev_type).all(axis=0)
for form, (Yd, xf) in FORMS.items():
    C = np.full((n, n), np.nan)
    if xf is not None:
        C = Yd.T @ xf(0)
    else:  # the candidate's log ratio minus the mean log ratio of the scored tumor's cancer type
        for j in np.where(ok_t)[0]:
            C[j] = Yd[:, j] @ unit(Xb - binmean(Xtype[:, [j]]))
    C[:, ~has_cn] = np.nan
    C[~ok_t] = np.nan
    own = np.diag(C).copy()
    Cn = C.copy()
    np.fill_diagonal(Cn, np.nan)
    best = np.where(ok_t, np.nanargmax(np.where(np.isnan(Cn), -9, Cn), axis=1), -1)
    best_r = np.where(ok_t, np.nanmax(np.where(np.isnan(Cn), -9, Cn), axis=1), np.nan)
    rank = np.where(ok_t, (Cn > own[:, None]).sum(axis=1), -1)
    tag = form.split()[0]
    out[f"own_r|{tag}"], out[f"best_other_r|{tag}"], out[f"best_other|{tag}"], out[f"rank_own|{tag}"] = own, best_r, np.where(best >= 0, samples.sample15.to_numpy()[best], ""), rank
    ref = fitted & ~low & ok_t
    hub = pd.Series(best[ok_t & (rank > 0)]).value_counts()
    q99 = float(np.nanpercentile(best_r[ref], 99))
    add("match", "own profile is the best match", f"{form} | other fitted tumors", float((rank[ref] == 0).mean()), int(ref.sum()), f"median own r {np.nanmedian(own[ref]):.3f}; median best other r {np.nanmedian(best_r[ref]):.3f}; 99th percentile of best other r {q99:.3f}")
    for g, m in [("fraction at most 0.1 (19)", low & ok_t), ("no positive response (12)", nores & ok_t)]:
        add("match", "own profile is the best match", f"{form} | {g}", float((rank[m] == 0).mean()), int(m.sum()), f"median own r {np.nanmedian(own[m]):.3f}; median best other r {np.nanmedian(best_r[m]):.3f}; best other r above the 99th percentile of the other fitted tumors: {int((best_r[m] > q99).sum())}; "
            f"best other tumor of the same cancer type: {int((ctype[best[m]] == ctype[m]).sum())}")
    add("match", "tumors that are the best other match of at least 5 tumors (hubs)", form, int((hub >= 5).sum()), int(ok_t.sum()), "; ".join(f"{samples.sample15[i]} {ctype[i]} x{k}" for i, k in hub[hub >= 5].items()))
    print(f"-- deviation from the {form} --")
    print(f"other fitted tumors (n = {ref.sum()}): own is best {(rank[ref] == 0).mean():.3f} | median own r {np.nanmedian(own[ref]):.3f} | best other r median {np.nanmedian(best_r[ref]):.3f}, 99th percentile {q99:.3f}")
    print(f"19 low-fraction: own is best {(rank[low & ok_t] == 0).sum()} of {(low & ok_t).sum()} | median own r {np.nanmedian(own[low & ok_t]):.3f} | median best other r {np.nanmedian(best_r[low & ok_t]):.3f} | best other above that 99th percentile: {(best_r[low & ok_t] > q99).sum()}"
          f" | best other is of the same cancer type: {(ctype[best[low & ok_t]] == ctype[low & ok_t]).sum()}")
    print("hubs (best other match of at least 5 tumors):", "; ".join(f"{samples.sample15[i]} {ctype[i]} x{k}" for i, k in hub[hub >= 5].items()) or "none")
    if form.startswith("mean of"):  # is the deviation of a low-response tumor the negative of its type's mean dosage pattern?
        neg = np.array([float(unit(binmean(dev_type[:, [j]]))[:, 0] @ unit(-binmean(Xtype[:, [j]]))[:, 0]) if ok_t[j] else np.nan for j in range(n)])
        out["r_with_minus_type_mean_log_ratio"] = neg
        for g, m in [("fraction at most 0.1 (19)", low & ok_t), ("other fitted tumors", ref)]:
            add("match", "r of the deviation (from the type mean) with minus the type's mean log ratio, median", g, float(np.nanmedian(neg[m])), int(m.sum()))
        print(f"r of the deviation with minus the type's mean log ratio: 19 low-fraction median {np.nanmedian(neg[low & ok_t]):+.3f} | other fitted {np.nanmedian(neg[ref]):+.3f}")
print(out.loc[low, ["sample15", "cancer_type", "atac_fraction", "low_fraction_subgroup", "own_r|copy-neutral", "best_other_r|copy-neutral", "best_other|copy-neutral", "rank_own|copy-neutral", "own_r|mean", "best_other_r|mean", "rank_own|mean"]].round(3).to_string(index=False))
print(f"[{time.time() - t0:.0f} s]", flush=True)

# ---------- arms ----------
print("\n== arms: the cancer-fraction fit at arm-level events and at the remaining segments ==")
cb = pd.read_csv("data/raw/cytoband/cytoBand.txt.gz", sep="\t", header=None, names=["chrom", "start", "end", "band", "stain"])
cen = cb[cb.stain == "acen"].groupby("chrom").agg(lo=("start", "min"), hi=("end", "max"))
pm = mid[main]
arm = np.array([c + ("p" if p_ < (cen.lo[c] + cen.hi[c]) / 2 else "q") for c, p_ in zip(ch, pm)])
arms = pd.unique(arm)
z = dev_neu / es[:, None]


def level_fit(val, c, m):
    m = m & ~np.isnan(val)
    lev, cnt = np.unique(c[m], return_counts=True)
    lev, cnt = lev[cnt >= MIN_PEAKS], cnt[cnt >= MIN_PEAKS]
    if len(lev) < 2:
        return np.nan, np.nan
    zb, w = np.array([val[m & (c == l)].mean() for l in lev]), cnt / cnt.sum()
    resid = zb[None, :] - np.log2(np.maximum(GRID[:, None] * lev[None, :] + 2 * (1 - GRID[:, None]), 1e-3))
    sse = (w * (resid - (w * resid).sum(axis=1, keepdims=True)) ** 2).sum(axis=1)
    return GRID[int(np.argmin(sse))], 1 - w.max()


arm_idx = {a: np.where(arm == a)[0] for a in arms}
res = np.full((n, 6), np.nan)
for j in np.where(fitted)[0]:
    c = Cs[:, j]
    ok = ~np.isnan(c) & ~SUB[:, j] & (c <= 8)
    al = np.zeros(len(main), bool)
    n_arm = 0
    for a, ii in arm_idx.items():
        called = ii[~np.isnan(c[ii])]
        if len(called) < 200:
            continue
        lev, cnt = np.unique(c[called][~SUB[called, j]], return_counts=True)
        if len(lev) and cnt.max() >= 0.9 * len(called):
            al[called[(c[called] == lev[np.argmax(cnt)]) & ~SUB[called, j]]] = True
            n_arm += 1
    res[j, 0], res[j, 1] = level_fit(z[:, j], c, ok)
    res[j, 2], res[j, 3] = level_fit(z[:, j], c, ok & al)
    res[j, 4], res[j, 5] = level_fit(z[:, j], c, ok & ~al)
out["fraction_refit"], out["fraction_arm_level"], out["off_modal_arm_level"], out["fraction_other_segments"], out["off_modal_other_segments"] = res[:, 0], res[:, 2], res[:, 3], res[:, 4], res[:, 5]
print(f"refit against the saved fraction of 33_sample_composition.py: largest absolute difference {np.nanmax(np.abs(res[:, 0] - cf.atac_fraction.to_numpy())):.3f}")
fa, fo = res[:, 2], res[:, 4]
okb = np.isfinite(fa) & np.isfinite(fo)
wc = lambda a, b, m: float(np.corrcoef(*[v[m] - pd.Series(v[m]).groupby(ctype[m]).transform("mean").to_numpy() for v in (a, b)])[0, 1])
bs = []
for _ in range(2000):
    ii = rng.choice(np.where(okb & ~low)[0], int((okb & ~low).sum()))
    bs.append(wc(fa, fo, ii))
add("arms", "fitted tumors with an arm-level fit / a fit on the other segments / both", "all fitted", int(np.isfinite(fa).sum()), int(fitted.sum()), f"other segments {int(np.isfinite(fo).sum())}; both {int(okb.sum())}")
add("arms", "within-type r of the arm-level fraction with the fraction from the other segments", "fitted tumors with both, fraction above 0.1", wc(fa, fo, okb & ~low), int((okb & ~low).sum()), f"95% interval over resamples of tumors {np.percentile(bs, 2.5):.3f} to {np.percentile(bs, 97.5):.3f}")
print(f"fitted tumors {fitted.sum()} | with an arm-level fit {np.isfinite(fa).sum()} | with a fit on the other segments {np.isfinite(fo).sum()} | both {okb.sum()}")
print(f"tumors with fraction above 0.1 and both fits: within-type r of the two fractions {wc(fa, fo, okb & ~low):.3f} ({np.percentile(bs, 2.5):.3f} to {np.percentile(bs, 97.5):.3f}) | median arm-level {np.nanmedian(fa[okb & ~low]):.2f}, other segments {np.nanmedian(fo[okb & ~low]):.2f}")
for g, m in [("fraction at most 0.1 (19)", low), ("no positive response (12)", nores), ("other fitted tumors", fitted & ~low)]:
    a_, o_ = fa[m], fo[m]
    add("arms", "arm-level fraction: tumors with a fit, median, and count at most 0.1", g, float(np.nanmedian(a_)) if np.isfinite(a_).any() else np.nan, int(np.isfinite(a_).sum()), f"at most 0.1: {int((a_ <= 0.1).sum())}; at least 0.3: {int((a_ >= 0.3).sum())}")
    add("arms", "fraction from the other segments: tumors with a fit, median, and count at most 0.1", g, float(np.nanmedian(o_)) if np.isfinite(o_).any() else np.nan, int(np.isfinite(o_).sum()), f"at most 0.1: {int((o_ <= 0.1).sum())}; at least 0.3: {int((o_ >= 0.3).sum())}")
    print(f"{g:28s} arm-level: fit in {np.isfinite(a_).sum()}, median {np.nanmedian(a_) if np.isfinite(a_).any() else np.nan:.2f}, at most 0.1 in {(a_ <= 0.1).sum()}, at least 0.3 in {(a_ >= 0.3).sum()} | other segments: fit in {np.isfinite(o_).sum()}, median {np.nanmedian(o_) if np.isfinite(o_).any() else np.nan:.2f}, at most 0.1 in {(o_ <= 0.1).sum()}, at least 0.3 in {(o_ >= 0.3).sum()}")
print(out.loc[low, ["sample15", "cancer_type", "low_fraction_subgroup", "atac_fraction", "fraction_arm_level", "off_modal_arm_level", "fraction_other_segments", "recorded_sex", "xist_call", "sex_discordant_both_scores"]].round(2).to_string(index=False))
out.to_csv(P + "no_response_checks_tumors.tsv", sep="\t", index=False, float_format="%.4f")
pd.DataFrame(rows, columns=["check", "quantity", "group", "value", "n", "note"]).to_csv(P + "no_response_checks.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.4f")
print(f"done  [{time.time() - t0:.0f} s]")
