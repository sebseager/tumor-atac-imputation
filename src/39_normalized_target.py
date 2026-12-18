# Scores on a target normalized for per-sample GC and strength trends, and a like-for-like control for
# "summaries of the ATAC-seq sample as covariates".
# Run from the repo root: .venv/bin/python src/39_normalized_target.py   (one GPU, about 30 minutes; after 38_sample_gc_strength.py)
#
# 38_sample_gc_strength.py fits, for each tumor, a function of a peak's GC content and strength to the tumor's
# deviation from its cancer type (a 20 x 20 surface, fit on Enformer-train autosomal peaks only). Here that
# function is subtracted from the accessibility of every peak (in the spirit of conditional quantile normalization),
# and the models are scored on the normalized target next to the raw one.
#   rescored   Saved predictions (test peaks) against the raw and the normalized truth. For the reference models
#              built from the tumor's own accessibility, the prediction is also normalized, because their input
#              holds the tumor's own function.
#   retrained  The array models (weights of 20_kernel_ridge.py) and the reference models from the tumor's own
#              accessibility (input also normalized, weight picked again on validation peaks) fit to the
#              normalized target.
#   ceiling    The replicate ceiling of 19_replicate_ceiling.py with each library normalized by its own function.
#   covariates 20 decile summaries of GC and strength, given to the array model as covariates, lift its score a
#              lot. Controls of the same size that have nothing to do with GC or strength: 20 single
#              landmark peaks of the tumor (random Enformer-train peaks on other chromosomes), the mean deviation
#              in 23 sets of peaks by the cancer type that called the peak, and the mean deviation in 20 random sets
#              of peaks. If the controls lift the array model as much, the lift shows that any 20 numbers from the
#              same ATAC-seq sample carry its tumor-wide state, and says nothing specific about GC or strength.
#              The control blocks are not built from GC or strength, but across tumors they overlap with the
#              decile summaries, because any set of peaks has its own mix of GC and strength. So one more block is
#              the 23 calling-type summaries computed from the normalized matrix, in which each tumor's
#              GC x strength function has been removed.
#              Also: each block regressed out of prediction and truth for the array model and for the reference
#              model from the tumor's own accessibility, and the size of each block (columns; share of the
#              within-type variance of test-peak accessibility that a regression on it holds, next to the same
#              with the block's tumors shuffled within their group).
# What is fit where: the normalization uses train peaks only, so validation and test peaks are outside its fit.
# Weights are picked by squared error on the 5,000 validation peaks of 20_kernel_ridge.py. Test peaks are scored once
# for each fixed form. The solver is checked against the saved predictions Kmr (20_kernel_ridge.py), and Otw and
# Oreg10kb (27_own_accessibility.py).
# Reads data/processed/preds/fold/ (kernel_weights.json, te_pk.npy, and the saved predictions listed below),
# arrays/gc_strength_fit.npz, sample_gc_strength_tumors.tsv, peak_features.tsv, and arrays/atac_reps_test.npz
# (in data/processed/), and data/raw/TCGA_ATAC_identifier_mapping.txt.
# Writes data/processed/normalized_target.tsv and data/processed/preds/fold/{Kmr,Kmrcn,Otw,Otwcn,Oreg10kb}_norm.npy
# (autosomal test peaks, trained on the normalized target)
import json
import time

import numpy as np
import pandas as pd

from common import P, boot_across_tumor, boot_weights, cells_of, interval, metrics
from dual_ridge import Dual

t0 = time.time()
D = P + "preds/fold/"
dr = Dual("fold")
Y, n, ctype, fold = dr.Y, dr.n, dr.ctype, dr.fold
WTS = json.load(open(D + "kernel_weights.json"))
te_all = np.load(D + "te_pk.npy")
te_auto = dr.auto[te_all]
te = te_all[te_auto]
va = np.sort(np.random.default_rng(0).choice(np.where((dr.sp == "valid") & dr.auto)[0], 5000, replace=False))  # as 20_kernel_ridge.py
rows = []
add = lambda section, peaks, model, target, value, lo=np.nan, hi=np.nan, note="": rows.append((section, peaks, model, target, value, lo, hi, note))

# ---------- the normalized matrix ----------
fit = np.load(P + "arrays/gc_strength_fit.npz")
feat = pd.read_csv(P + "peak_features.tsv", sep="\t")
mu = Y.mean(axis=1, dtype=np.float64)
cellp = np.searchsorted(fit["gc_edges"], feat.gc.to_numpy(), "right") * 20 + np.searchsorted(fit["mu_edges"], mu, "right")
Fs = fit["surface"].astype(np.float32)
Yn = np.empty_like(Y)
for s in range(0, len(Y), 50000):
    Yn[s:s + 50000] = Y[s:s + 50000] - Fs[cellp[s:s + 50000]]
dv = Y[va].astype(np.float64)
for g in np.unique(ctype):
    dv[:, ctype == g] -= dv[:, ctype == g].mean(axis=1, keepdims=True)
print(f"normalization form: {fit['form']} | validation peaks: sd of the subtracted function {Fs[cellp[va]].std():.3f}, sd of the within-type deviation {dv.std():.3f}", flush=True)
del dv
dr.add_input("raw", Y)
dr.add_input("norm", Yn)

# ---------- identity of the solver: saved predictions of 20_kernel_ridge.py and 27_own_accessibility.py on 200 test peaks (no score is computed) ----------
chk = np.sort(np.random.default_rng(1).choice(len(te), 200, replace=False))
w = WTS["Kmr"]
KMR = {"wm": w["w_meth"], "wr": w["w_rna"], "th": w["theta_cis"]}
w = WTS["Kmrcn"]
KMRCN = {"wm": w["w_meth"], "wr": w["w_rna"], "th": w["theta_cis"]}
OTW, OTWCN = {"own": ("raw", False, 3000.0)}, {"own": ("raw", False, 30.0)}  # weights picked by 27_own_accessibility.py
OREG = {"own": ("raw", False, 3000.0), "reg": ("raw", 300.0)}
p = dr.predict(te[chk], Y, False, [KMR, OTW, OREG])
for nm, q in zip(["Kmr", "Otw", "Oreg10kb"], p):
    ref = np.load(D + nm + ".npy", mmap_mode="r")
    ref = ref[np.where(te_auto)[0][chk]] if len(ref) == len(te_all) else ref[chk]
    d = float(np.abs(q - ref).max())
    print(f"solver check, {nm}: largest absolute difference from the saved predictions {d:.2e}", flush=True)
    assert d < 2e-3, nm
del p

# ---------- scoring ----------
W = boot_weights(ctype, fold)
one = lambda k: {"a": np.ones(k, bool)}
truth = {"raw": Y[te].astype(np.float64), "norm": Yn[te].astype(np.float64)}
Fte = Fs[cellp[te]].astype(np.float64)


def score(pred, tgt):
    """Median within-type r over peaks for every resample of tumor groups (column 0 = observed)."""
    return boot_across_tumor(np.asarray(pred, np.float64), tgt, ctype, fold, W, one(len(tgt)))["within_type_r"]["a"]


def report(section, peaks, model, target, v, ref=None, note=""):
    add(section, peaks, model, target, v[0], *interval(v), note)
    msg = f"{section:10s} | {model:58s} | {target:44s} r {v[0]:.4f} ({interval(v)[0]:.4f} to {interval(v)[1]:.4f})"
    if ref is not None:
        dv = v - ref
        add(section, peaks, model, target + ", minus the raw score", dv[0], *interval(dv), note)
        msg += f" | minus raw {dv[0]:+.4f} ({interval(dv)[0]:+.4f} to {interval(dv)[1]:+.4f})"
    print(msg + (f"  [{note}]" if note else ""), flush=True)


print("\n== rescored: saved predictions against the raw and the normalized truth (test peaks, autosomes) ==")
RAW = {}
for m in ["M1pc", "Km", "Kmr", "M1pccn", "Kmrcn", "M1acc", "Otw", "Otwcn", "Oreg10kb", "Oreg10kbcn"]:
    pr = np.load(D + m + ".npy")
    pr = (pr[te_auto] if len(pr) == len(te_all) else pr).astype(np.float64)
    RAW[m] = score(pr, truth["raw"])
    report("rescored", "test", m, "raw truth", RAW[m])
    report("rescored", "test", m, "normalized truth", score(pr, truth["norm"]), RAW[m])
    if m[0] == "O" or m == "M1acc":
        report("rescored", "test", m, "normalized truth, prediction also normalized", score(pr - Fte, truth["norm"]), RAW[m])
    del pr
print(f"[{time.time() - t0:.0f} s]", flush=True)

# ---------- validation peaks: retrain on the normalized target ----------
print("\n== validation peaks: models fit to the raw and to the normalized target ==")
Yva = {"raw": Y[va].astype(np.float64), "norm": Yn[va].astype(np.float64)}
wt = lambda p_, k: float(np.nanmedian(metrics(p_.astype(np.float64), Yva[k], ctype, fold)["within_type_r"]))
mse = lambda p_, k: float(((p_ - Yva[k]) ** 2).mean())
for cn, base, nm in [(False, KMR, "Kmr"), (True, KMRCN, "Kmrcn")]:
    pr, pn = dr.predict(va, Y, cn, [base])[0], dr.predict(va, Yn, cn, [base])[0]
    for lab, p_, k in [("fit raw, scored raw", pr, "raw"), ("fit raw, scored normalized", pr, "norm"), ("fit normalized, scored normalized", pn, "norm")]:
        add("retrained", "validation", nm, lab, wt(p_, k), note=f"weights of 20_kernel_ridge.py; MSE {mse(p_, k):.5f}")
        print(f"{nm:6s} {lab:36s} r {wt(p_, k):.4f}  MSE {mse(p_, k):.5f}", flush=True)
    grid = [{"wm": a, "wr": b, "th": base["th"]} for a in [0.1, 0.3, 1, 3] for b in [0.3, 1, 3]]
    e = [mse(p_, "norm") for p_ in dr.predict(va, Yn, cn, grid)]
    i = int(np.argmin(e))
    add("retrained", "validation", nm, "fit normalized: weights with the lowest error on the normalized target", e[i], note=f"w_meth {grid[i]['wm']}, w_rna {grid[i]['wr']}; error at the weights of 20_kernel_ridge.py: {mse(pn, 'norm'):.5f}")
    print(f"{nm:6s} normalized target, error over (w_meth, w_rna): lowest {e[i]:.5f} at {grid[i]['wm']}, {grid[i]['wr']} | at the weights of 20_kernel_ridge.py: {mse(pn, 'norm'):.5f}", flush=True)
W_OWN = [3, 10, 30, 100, 300, 1000, 3000, 10000, 30000]
THETA = [30, 100, 300, 1000, 3000]
PICK = {}
for cn in [False, True]:
    tag = "with copy number" if cn else "no copy number"
    for inp, Yt, k in [("raw", Y, "raw"), ("norm", Yn, "norm")]:
        ps = dr.predict(va, Yt, cn, [{"own": (inp, False, w_)} for w_ in W_OWN])
        e = [mse(p_, k) for p_ in ps]
        i = int(np.argmin(e))
        PICK[cn, inp] = W_OWN[i]
        edge = "" if 0 < i < len(W_OWN) - 1 else " (edge of the grid)"
        add("retrained", "validation", f"tumor-wide bound, {tag}", f"input and target {k}", wt(ps[i], k), note=f"weight {W_OWN[i]}{edge}; MSE {e[i]:.5f}")
        print(f"bound, {tag}, input and target {k:4s}: r {wt(ps[i], k):.4f} | weight {W_OWN[i]}{edge} | MSE by weight {dict(zip(W_OWN, np.round(e, 5)))}", flush=True)
        del ps
for inp, Yt, k in [("raw", Y, "raw"), ("norm", Yn, "norm")]:
    ps = dr.predict(va, Yt, False, [{"own": (inp, False, PICK[False, inp]), "reg": (inp, th)} for th in THETA])
    e = [mse(p_, k) for p_ in ps]
    i = int(np.argmin(e))
    PICK["reg", inp] = THETA[i]
    edge = "" if 0 < i < len(THETA) - 1 else " (edge of the grid)"
    add("retrained", "validation", "regional bound, within 10 kb, no copy number", f"input and target {k}", wt(ps[i], k), note=f"theta {THETA[i]}{edge}; MSE {e[i]:.5f}")
    print(f"regional bound, input and target {k:4s}: r {wt(ps[i], k):.4f} | theta {THETA[i]}{edge} | MSE by theta {dict(zip(THETA, np.round(e, 5)))}", flush=True)
    del ps
print(f"[{time.time() - t0:.0f} s]", flush=True)

# ---------- test peaks, once: models fit to the normalized target ----------
print("\n== retrained: fit to the normalized target, test peaks (autosomes) ==")
for cn, cfgs, names, refs in [(False, [KMR, {"own": ("norm", False, PICK[False, "norm"])}, {"own": ("norm", False, PICK[False, "norm"]), "reg": ("norm", PICK["reg", "norm"])}], ["Kmr", "Otw", "Oreg10kb"], ["Kmr", "Otw", "Oreg10kb"]),
                              (True, [KMRCN, {"own": ("norm", False, PICK[True, "norm"])}], ["Kmrcn", "Otwcn"], ["Kmrcn", "Otwcn"])]:
    for nm, ref, p_ in zip(names, refs, dr.predict(te, Yn, cn, cfgs)):
        assert np.isfinite(p_).all()
        np.save(D + nm + "_norm.npy", p_)
        report("retrained", "test", nm, "fit normalized, scored normalized", score(p_, truth["norm"]), RAW[ref], f"weight {PICK[cn, 'norm']}" if nm.startswith("Otw") else "")
if PICK[True, "norm"] != 30:  # an extra row: the copy-number reference model at weight 30, the lower edge of a narrower weight grid
    p_ = dr.predict(te, Yn, True, [{"own": ("norm", False, 30)}])[0]
    report("retrained", "test", "Otwcn, weight 30 (superseded)", "fit normalized, scored normalized", score(p_, truth["norm"]), RAW["Otwcn"],
           f"superseded: first test score of this model, with weight 30 at the lower edge of the first weight grid; the grid was widened and the pick became {PICK[True, 'norm']}")
print(f"[{time.time() - t0:.0f} s]", flush=True)

# ---------- replicate ceiling on the normalized target ----------
print("\n== ceiling: the two libraries of a tumor, raw and normalized (test peaks, autosomes) ==")
z = np.load(P + "arrays/atac_reps_test.npz")
idmap = pd.read_csv("data/raw/TCGA_ATAC_identifier_mapping.txt", sep="\t")
tumor_of = dict(zip(idmap.bam_prefix.str.replace("-", "_"), idmap.Case_ID.str[:16]))
lib_tumor = np.array([tumor_of[l] for l in z["libraries"]])
cols_of = [np.where(lib_tumor == a)[0] for a in dr.samples.atac_col]
two = np.where([len(c) == 2 for c in cols_of])[0]
reps = z["reps"][te_auto]
pos_in_fit = {l: i for i, l in enumerate(fit["libraries"])}
FL = fit["surface_lib"][cellp[te]]
R, RnL, RnT = [], [], []
for k in range(2):
    c = [cols_of[j][k] for j in two]
    raw_ = reps[:, c].astype(np.float64)
    R.append(raw_)
    RnL.append(raw_ - FL[:, [pos_in_fit[z["libraries"][i]] for i in c]])  # each library by its own function
    RnT.append(raw_ - Fte[:, two])  # each library by the function of the merged tumor
W2 = boot_weights(ctype[two], fold[two])
for lab, (a, b) in [("raw", R), ("each library normalized by its own function", RnL), ("each library normalized by the function of the merged tumor", RnT)]:
    r12 = boot_across_tumor(a, b, ctype[two], fold[two], W2, one(len(te)))["within_type_r"]["a"]
    ceil = np.sqrt(2 * r12 / (1 + r12))
    add("ceiling", "test", "replicate ceiling, sqrt(2 r12 / (1 + r12))", lab, ceil[0], *interval(ceil), f"r12 {r12[0]:.4f} ({interval(r12)[0]:.4f} to {interval(r12)[1]:.4f}); {len(two)} tumors")
    print(f"ceiling, {lab:58s} r12 {r12[0]:.4f} | ceiling {ceil[0]:.4f} ({interval(ceil)[0]:.4f} to {interval(ceil)[1]:.4f})", flush=True)
del reps, R, RnL, RnT, FL

# ---------- covariates: 20 GC and strength summaries against controls of the same size ----------
print("\n== covariates: blocks of numbers from the same ATAC-seq sample, given to the array model ==")
tum = pd.read_csv(P + "sample_gc_strength_tumors.tsv", sep="\t")
assert (tum.sample15 == dr.samples.sample15).all()
T1 = (ctype[:, None] == np.unique(ctype)[None, :]).astype(float)
Tm = T1 / T1.sum(axis=0)
rng = np.random.default_rng(0)
tr_pk = dr.train_auto
caller = dr.peaks.name.str.rsplit("_", n=1).str[0].to_numpy()[tr_pk]
rset = rng.integers(0, 20, len(tr_pk))
call_sum, rand_sum, call_sum_n = np.zeros((len(np.unique(caller)), n)), np.zeros((20, n)), np.zeros((len(np.unique(caller)), n))
cid = pd.factorize(caller, sort=True)[0]
for s in range(0, len(tr_pk), 50000):
    x = Y[tr_pk[s:s + 50000]].astype(np.float64)
    x -= (x @ Tm) @ T1.T
    np.add.at(call_sum, cid[s:s + 50000], x)
    np.add.at(rand_sum, rset[s:s + 50000], x)
    x = Yn[tr_pk[s:s + 50000]].astype(np.float64)  # the same from the normalized matrix: the tumor's GC x strength function is gone
    x -= (x @ Tm) @ T1.T
    np.add.at(call_sum_n, cid[s:s + 50000], x)
call_mean, rand_mean, call_mean_n = call_sum / np.bincount(cid)[:, None], rand_sum / np.bincount(rset)[:, None], call_sum_n / np.bincount(cid)[:, None]
land = rng.permutation(tr_pk)[:60]  # landmark peaks: for a scored chromosome, the first 20 of these on other chromosomes
dr.extra = {"20 GC and strength decile summaries": tum[[f"gc_dec{i + 1}" for i in range(10)] + [f"st_dec{i + 1}" for i in range(10)]].to_numpy(),
            "2 slopes (GC, strength)": tum[["gc_slope|all", "st_slope|all"]].to_numpy(),
            "20 landmark peaks of the tumor (other chromosomes)": lambda c: Y[np.sort(land[dr.pchrom[land] != c][:20])].T.astype(np.float64),
            f"{len(call_mean)} summaries by the cancer type that called the peak": call_mean.T, "20 summaries over random peak sets": rand_mean.T,
            f"{len(call_mean)} summaries by calling cancer type, from the normalized matrix": call_mean_n.T}
print("peaks per calling cancer type:", dict(zip(*np.unique(caller, return_counts=True))))
WG = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3]
base_v = dr.predict(va, Y, False, [KMR])[0]
add("covariates", "validation", "arrays (Kmr)", "raw", wt(base_v, "raw"), note=f"MSE {mse(base_v, 'raw'):.5f}")
print(f"arrays (Kmr), validation: r {wt(base_v, 'raw'):.4f}  MSE {mse(base_v, 'raw'):.5f}")
CH = {}
for e_ in dr.extra:
    ps = dr.predict(va, Y, False, [{**KMR, "extra": [(e_, w_)]} for w_ in WG])
    er = [mse(p_, "raw") for p_ in ps]
    i = int(np.argmin(er))
    CH[e_] = WG[i]
    edge = "" if 0 < i < len(WG) - 1 else " (edge of the grid)"
    add("covariates", "validation", "arrays + " + e_, "raw", wt(ps[i], "raw"), note=f"weight {WG[i]}{edge}; MSE {er[i]:.5f}")
    print(f"arrays + {e_:58s} validation r {wt(ps[i], 'raw'):.4f} | weight {WG[i]}{edge} | MSE {er[i]:.5f}", flush=True)
    del ps
names = list(dr.extra)
kmr_raw = np.load(D + "Kmr.npy")[te_auto].astype(np.float64)
for e_, p_ in zip(names, dr.predict(te, Y, False, [{**KMR, "extra": [(e_, CH[e_])]} for e_ in names])):
    report("covariates", "test", "arrays + " + e_, "raw truth", score(p_, truth["raw"]), RAW["Kmr"], f"weight {CH[e_]}")

# each block regressed out of prediction and truth: within each cancer type x fold group, prediction, truth, and block
# are centered; the block is then projected out of the pooled tumors, and r is taken per peak (median over peaks)
print("\n== covariates: each block regressed out of prediction and truth (test peaks) ==")
cells = [g for g in cells_of(ctype, fold) if len(g) >= 2]
keep = np.concatenate(cells)
otw = np.load(D + "Otw.npy").astype(np.float64)
tchrom = dr.pchrom[te]


def removed_r(pred, Zfun):
    pc, yc = pred.copy(), truth["raw"].copy()
    for g in cells:
        pc[:, g] -= pc[:, g].mean(axis=1, keepdims=True)
        yc[:, g] -= yc[:, g].mean(axis=1, keepdims=True)
    pc, yc = pc[:, keep], yc[:, keep]
    r = np.full(len(pc), np.nan)
    for c in (pd.unique(tchrom) if callable(Zfun) else [None]):
        m = tchrom == c if c is not None else np.ones(len(pc), bool)
        Z = (Zfun(c) if callable(Zfun) else Zfun).astype(np.float64).copy()
        for g in cells:
            Z[g] -= Z[g].mean(axis=0)
        Zk = Z[keep] / Z[keep].std(axis=0)
        H = np.eye(len(keep)) - Zk @ np.linalg.pinv(Zk)
        a, b = pc[m] @ H, yc[m] @ H
        r[m] = (a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return float(np.nanmedian(r))


def block_size(Zfun, shuffle):
    """Columns of a block, and the share of the within-type variance of the test-peak truth that a regression on the block
    holds (in-sample, pooled over peaks); with shuffle, the tumors of the block are permuted within their group first."""
    yc = truth["raw"].copy()
    for g in cells:
        yc[:, g] -= yc[:, g].mean(axis=1, keepdims=True)
    yc = yc[:, keep]
    prm = np.arange(n)
    if shuffle:
        r_ = np.random.default_rng(1)
        for g in cells:
            prm[g] = r_.permutation(g)
    num = 0.0
    for c in (pd.unique(tchrom) if callable(Zfun) else [None]):
        m = tchrom == c if c is not None else np.ones(len(yc), bool)
        Z = (Zfun(c) if callable(Zfun) else Zfun).astype(np.float64)[prm]
        for g in cells:
            Z[g] -= Z[g].mean(axis=0)
        Zk = Z[keep] / Z[keep].std(axis=0)
        num += ((yc[m] @ (Zk @ np.linalg.pinv(Zk))) ** 2).sum()
    return Z.shape[1], float(num / (yc ** 2).sum())


for e_ in names:
    k_, sh_ = block_size(dr.extra[e_], False)
    sh0 = block_size(dr.extra[e_], True)[1]
    add("covariates", "test", "block size: columns", e_, k_)
    add("covariates", "test", "block size: share of the within-type variance of accessibility on test peaks held by a regression on the block", e_, sh_, note=f"in-sample regression over the scored tumors; the same with the block's tumors shuffled within their group: {sh0:.4f}")
    print(f"size: {e_:58s} columns {k_} | share of the within-type variance of test-peak accessibility {sh_:.4f} (tumors shuffled within group {sh0:.4f})", flush=True)
    a_, b_ = removed_r(kmr_raw, dr.extra[e_]), removed_r(otw, dr.extra[e_])
    add("covariates", "test", "Kmr, block regressed out of prediction and truth", e_, a_)
    add("covariates", "test", "Otw (bound), block regressed out of prediction and truth", e_, b_)
    add("covariates", "test", "bound minus arrays, block regressed out of prediction and truth", e_, b_ - a_)
    print(f"removed: {e_:58s} arrays {a_:.4f} | bound {b_:.4f} | gap {b_ - a_:.4f}   (nothing removed: {RAW['Kmr'][0]:.4f}, {RAW['Otw'][0]:.4f}, gap {RAW['Otw'][0] - RAW['Kmr'][0]:.4f})", flush=True)
pd.DataFrame(rows, columns=["section", "peaks", "model", "target", "value", "ci_lo", "ci_hi", "note"]).to_csv(P + "normalized_target.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.4f")
print(f"done  [{time.time() - t0:.0f} s]")
