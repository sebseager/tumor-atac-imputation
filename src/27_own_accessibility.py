# Reference scores from the tumor's own accessibility: the within-cancer-type score reached when the model is given
# the held-out tumor's own measured accessibility at other peaks, by class of input (tumor-wide or regional).
# Run from repo root: .venv/bin/python src/27_own_accessibility.py   (about 40 minutes on one GPU; after 21_evaluate_kernel_ridge.py and 33_sample_composition.py)
#
# An input that describes the tumor as a whole (a methylome, a transcriptome) can at best recover the tumor-wide
# structure of accessibility. An input that describes the region around a peak can at best recover what the peak
# shares with its neighbors. The reference scores here give the model the held-out tumor's own measured
# accessibility at other peaks, as a stand-in for each class of input, in the per-peak ridge of
# 20_kernel_ridge.py (cancer type + purity + the 10 nearest probes [+ local copy number] + kernels, dual form).
#   tumor-wide  A linear kernel on the tumor's accessibility at the Enformer-train peaks of all OTHER chromosomes
#               than the scored peak (so that it carries no regional signal and no test peak). Given cut to its
#               top k components with equal weight per component (k = 5, 10, 20, 50, 100, 200; the form of M1acc,
#               08_linear_baselines.py, which uses 20), and at full rank with weight by variance. Components are
#               fit on the training tumors of the fold, across cancer types or within cancer type (training tumors
#               centered on their type's mean), and held-out tumors are projected.
#   landmarks   The same full-rank kernel on K random Enformer-train peaks (K = 100, 1,000, 10,000; other
#               chromosomes only), which is the landmark-panel question of 23_kernel_checks.py with the settings of
#               this script. K = all is the full-rank tumor-wide kernel, so the two curves share one end point.
#   regional    The best tumor-wide model plus linear kernels on the tumor's accessibility at the other peaks whose
#               midpoint lies within 10 kb, 100 kb, and 1 Mb of the scored peak's midpoint (the scored peak itself
#               is left out; peaks do not overlap in this peak set). The three kernels are added one after the other.
#   remainder   What neither reaches. Given as a share of the repeatable within-cancer-type variance, tumors with
#               exactly two libraries. The repeatable variance is the part shared by the two libraries of a tumor:
#               sum(dev1 dev2), where dev1 and dev2 are the two libraries' deviations from the mean of the tumor's
#               cancer type x fold group. The share explained is 1 - sum(res1 res2) / sum(dev1 dev2), where res1 and
#               res2 are the residuals of the prediction against each library.
# Libraries kept apart: the input above comes from the same libraries as the target, so noise that the two share
# counts as predictable. Every model is therefore run a second time with the input taken from library 1 of each
# tumor with two libraries, and scored against library 2 at the scored peak (313 tumors). The merged-input
# predictions are scored against library 2 as well, so the two columns differ in the input only. Scores against
# one library are lower than the paper's metric for every model, because one library is noisier than two. For the
# library-1 input the share of repeatable variance is (2 sum(p dev2) - sum(p p)) / sum(dev1 dev2), which noise in
# the input cannot inflate. The two libraries still share one nuclei preparation of one tissue piece, so
# sample-level technical variation and the cell composition of the ATAC-seq sample stay in every reference score.
# What is fit where: the kernel weights and component penalties are picked by squared error on 5,000 autosomal
# Enformer-validation peaks (the peaks of 20_kernel_ridge.py), with the same leave-one-chromosome-out kernels and the
# merged input. Test peaks are scored once with those values. The accessibility of a held-out tumor at the scored
# peak is never an input.
# No regional signal in the tumor-wide kernels: their peaks are Enformer-train peaks (no validation or test peak)
# on other chromosomes than the scored peak, so neither the dosage of the scored peak's own segment nor a neighbor's
# accessibility can enter. Copy-number changes that co-occur across chromosomes can, as they can for any tumor-wide
# input; the scores with local copy number in the model and with copy number regressed out show that part.
# Reading: the reference scores use measured accessibility of the same ATAC-seq sample, so they apply to inputs that
# act through tumor-wide or regional chromatin state of that sample. They hold at this cohort size (265 training
# tumors) and for a linear model. They say nothing about a measurement at the scored peak itself.
# Scores: the paper's metric (median over autosomal test peaks of the within-cancer-type r, held-out patients), the
# same with local copy number regressed out (within_type_cn_r), each on all tumors and on the tumors whose ATAC-seq
# sample and array sample agree in cancer-cell fraction (ratio 0.8 to 1.2, 33_sample_composition.py; groups are
# rebuilt within the subset). Intervals: resamples of tumor groups (common.boot_weights).
# Reads data/raw/replicates/TCGA-ATAC_PanCan_Log2Norm_Counts.rds once (as 19_replicate_ceiling.py) and caches
# data/processed/arrays/atac_lib1.npy (all peaks x tumors; library 1 for tumors with two libraries, else merged).
# Writes data/processed/own_accessibility.tsv and data/processed/preds/fold/O*.npy (autosomal test peaks, rows as
# te_pk[autosomal]; the tumor-wide and regional reference models, merged input).
# Also reads data/processed/arrays/atac_reps_test.npz (19_replicate_ceiling.py), sample_composition.tsv
# (33_sample_composition.py), data/raw/TCGA_ATAC_identifier_mapping.txt, and data/processed/preds/fold/.
import json
import os
import time

import numpy as np
import pandas as pd
import pyreadr
import torch

from common import P, boot_across_tumor, boot_weights, cells_of, interval, load, load_preds, metrics, peak_ridge, type_purity

t0 = time.time()
D = P + "preds/fold/"
RANKS = [5, 10, 20, 50, 100, 200]
PENS = [0.01, 0.1, 1, 10, 100, 1000, 10000]  # penalty per unit-variance component (the grid of 08_linear_baselines.py, extended downward)
W_FULL = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000]
THETA = [0, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000]
WINDOWS = [10_000, 100_000, 1_000_000]
LANDMARKS = [100, 1000, 10000]
CENTERINGS = ["across cancer types", "within cancer type"]
dev = "cuda"

samples, peaks, Y, B, idx, offset, dist = load()
n_tum = len(samples)
ctype, fold = samples.cancer_type.to_numpy(dtype=str), samples.fold.to_numpy()
TR, TE = [np.where(fold != f)[0] for f in range(5)], [np.where(fold == f)[0] for f in range(5)]
A = float(json.load(open(D + "penalties.json"))["alpha"])
BASE = [type_purity(samples, tr) for tr in TR]
CN = np.load(P + "arrays/cn.npy", mmap_mode="r")
sp, pchrom = peaks.enformer_split.to_numpy(), peaks.chrom.to_numpy()
auto = pchrom != "chrX"
mid = ((peaks.start + peaks.end) // 2).to_numpy()
assert all((np.diff(mid[pchrom == c]) > 500).all() for c in np.unique(pchrom)), "peaks are sorted and do not overlap"
te_all = np.load(D + "te_pk.npy")
te_auto = auto[te_all]
te = te_all[te_auto]
va = np.sort(np.random.default_rng(0).choice(np.where((sp == "valid") & auto)[0], 5000, replace=False))  # as 20_kernel_ridge.py
print(f"M1 penalty {A} | autosomal test peaks {len(te)} | validation peaks {len(va)}", flush=True)

# ---------- the tumor's accessibility as input: merged, or library 1 only ----------
z = np.load(P + "arrays/atac_reps_test.npz")  # the libraries at test peaks (19_replicate_ceiling.py)
assert np.array_equal(z["te_pk"], te_all)
idmap = pd.read_csv("data/raw/TCGA_ATAC_identifier_mapping.txt", sep="\t")
tumor_of = dict(zip(idmap.bam_prefix.str.replace("-", "_"), idmap.Case_ID.str[:16]))
lib_tumor = np.array([tumor_of[l] for l in z["libraries"]])
cols_of = [np.where(lib_tumor == a)[0] for a in samples.atac_col]
two = np.where([len(c) == 2 for c in cols_of])[0]
LIB1 = P + "arrays/atac_lib1.npy"
if not os.path.exists(LIB1):
    d = pyreadr.read_r("data/raw/replicates/TCGA-ATAC_PanCan_Log2Norm_Counts.rds")[None]
    assert (d.name.to_numpy() == peaks.name.to_numpy()).all() and (np.array(d.columns[7:], dtype=str) == z["libraries"]).all()
    L1 = Y.copy()
    for j in two:
        L1[:, j] = d[z["libraries"][cols_of[j][0]]].to_numpy(dtype=np.float32)
    np.save(LIB1, L1)
    del d
L1 = np.load(LIB1)
assert all(np.allclose(L1[te_all, j], z["reps"][:, cols_of[j][0]], atol=1e-4) for j in two[:20])
print(f"tumors with two libraries: {len(two)} | library 1 against merged, r over test peaks x those tumors: {np.corrcoef(L1[te_all][:, two].ravel(), Y[te_all][:, two].ravel())[0, 1]:.3f}", flush=True)


def on_gpu(M):
    """Rows centered over all tumors (inputs only; kernels are recentered on training tumors below), plus a zero row that pads short windows."""
    return torch.tensor(np.vstack([M - M.mean(axis=1, keepdims=True), np.zeros((1, n_tum), np.float32)]), device=dev)


INP = {"merged": on_gpu(Y), "library 1": on_gpu(L1)}
del L1
PAD = len(Y)
chroms = [c for c in pd.unique(pchrom) if c != "chrX"]
train_auto = np.where((sp == "train") & auto)[0]
perm = np.random.default_rng(0).permutation(train_auto)
SETS = {"all": train_auto, **{k: np.sort(perm[:k]) for k in LANDMARKS}}  # peak sets of the tumor-wide kernels (nested landmark panels)
GC = {}  # Gram of each peak set by chromosome, per input
for inp, M in INP.items():
    for name, rows_ in SETS.items():
        for c in chroms:
            r = torch.tensor(rows_[pchrom[rows_] == c], device=dev)
            GC[inp, name, c] = sum(((x := M[r[s:s + 20000]].double()).T @ x for s in range(0, len(r), 20000)), torch.zeros((n_tum, n_tum), device=dev, dtype=torch.float64))
GT = {(inp, name): sum(GC[inp, name, c] for c in chroms) for inp in INP for name in SETS}
print("Enformer-train autosomal peaks in the tumor-wide kernel:", len(train_auto), flush=True)

CEN = {}  # centering matrices: a tumor minus the mean of the fold's training tumors (all, or those of its cancer type)
for name in CENTERINGS:
    CEN[name] = []
    for f in range(5):
        C = np.eye(n_tum)
        for j in range(n_tum):
            ref = TR[f] if name == CENTERINGS[0] else TR[f][ctype[TR[f]] == ctype[j]]
            ref = ref if len(ref) else TR[f]
            C[j, ref] -= 1 / len(ref)
        CEN[name].append(torch.tensor(C, device=dev))
TRt, TEt = [torch.tensor(t, device=dev) for t in TR], [torch.tensor(t, device=dev) for t in TE]


def tumor_kernels(c, keys, inp):
    """{(centering, rank, peak set): [kernel per fold]} from the peaks of the set on all chromosomes but c.
    rank 'full' is the kernel itself, scaled to a mean diagonal of 1 over training tumors. rank k keeps the top k
    components of the training tumors with equal weight (unit-variance scores, held-out tumors projected), same scaling."""
    out = {k: [] for k in keys}
    for cen, pset in sorted({(k[0], k[2]) for k in keys}, key=str):
        G = GT[inp, pset] - GC[inp, pset, c]
        mine = [k for k in keys if (k[0], k[2]) == (cen, pset)]
        for f in range(5):
            Kc = CEN[cen][f] @ G @ CEN[cen][f].T
            tr = TRt[f]
            if any(k[1] != "full" for k in mine):
                lam, U = torch.linalg.eigh(Kc[tr][:, tr])
                lam, U = lam.flip(0), U.flip(1)
            for key in mine:
                if key[1] == "full":
                    out[key].append(Kc / torch.diagonal(Kc)[tr].mean())
                else:
                    S = Kc[:, tr] @ U[:, :key[1]] / lam[:key[1]]
                    out[key].append((len(tr) / key[1]) * S @ S.T)
    return out


def window(pk, half):
    """First and one-past-last peak row with a midpoint within half of each peak's midpoint (same chromosome)."""
    lo, hi = np.zeros(len(pk), int), np.zeros(len(pk), int)
    for c in np.unique(pchrom[pk]):
        rows = np.where(pchrom == c)[0]  # contiguous and sorted by position
        m = pchrom[pk] == c
        lo[m], hi[m] = rows[0] + np.searchsorted(mid[rows], mid[pk[m]] - half, "left"), rows[0] + np.searchsorted(mid[rows], mid[pk[m]] + half, "right")
    return lo, hi


def neighbor_gram(pk, lo, hi, M):
    """(peaks, tumors, tumors) Gram of the tumor's accessibility at the other peaks of each window."""
    ar = lo[:, None] + np.arange(max(int((hi - lo).max()), 1))[None, :]
    ar = np.where((ar < hi[:, None]) & (ar != pk[:, None]), ar, PAD)  # the scored peak itself is left out
    X = M[torch.tensor(ar, device=dev)]
    return torch.einsum("bmi,bmj->bij", X, X).double()


def center_scale(G, tr):
    """Center a batch of Gram matrices on the training tumors tr and scale each to a mean diagonal of 1 over them."""
    u = G[:, :, tr].mean(dim=2, keepdim=True)
    G = G - u - u.transpose(1, 2) + G[:, tr][:, :, tr].mean(dim=(1, 2), keepdim=True)
    d = torch.diagonal(G, dim1=1, dim2=2)[:, tr].mean(dim=1).clamp(min=1e-12)
    return G / d[:, None, None]


def predict(pk, cn, configs, inp="merged", batch=192):
    """Out-of-fold predictions (len(pk), n_tum) for each config = (tumor-kernel key or None, its weight, (theta of
    the 10 kb, 100 kb, and 1 Mb kernels)). inp names the input: the merged accessibility or library 1."""
    cov = [torch.tensor((c / A) @ c.T, device=dev) for c in BASE]
    out = [np.empty((len(pk), n_tum), np.float32) for _ in configs]
    eye = torch.eye(n_tum, device=dev, dtype=torch.float64)
    need = [i for i in range(3) if any(c[2][i] > 0 for c in configs)]
    keys = sorted({c[0] for c in configs if c[0] is not None}, key=str)
    for c in pd.unique(pchrom[pk]):
        KT = tumor_kernels(c, keys, inp)
        sel = np.where(pchrom[pk] == c)[0]
        sel = sel[np.argsort(mid[pk[sel]])]
        s = 0
        while s < len(sel):
            pos = sel[s:s + batch]
            if need:
                lo, hi = window(pk[pos], WINDOWS[need[-1]])
                if int((hi - lo).max()) * len(pos) > 300000:  # keep the gathered tensor small
                    pos = pos[:max(8, 300000 // int((hi - lo).max()))]
            s += len(pos)
            G = {i: neighbor_gram(pk[pos], *window(pk[pos], WINDOWS[i]), INP[inp]) for i in need}
            x = np.where((idx[pk[pos]] >= 0)[:, :, None], B[np.maximum(idx[pk[pos]], 0)], np.nan)
            if cn:
                x = np.concatenate([x, CN[pk[pos]][:, None, :]], axis=1)
            x = torch.tensor(x, device=dev, dtype=torch.float64)
            y = torch.tensor(Y[pk[pos]], device=dev, dtype=torch.float64)
            for f in range(5):
                tr, tt = TRt[f], TEt[f]
                xc = torch.nan_to_num(x - x[:, :, tr].nanmean(dim=2, keepdim=True))
                K0 = cov[f][None] + torch.einsum("bki,bkj->bij", xc, xc) / A
                Kn = {i: center_scale(G[i], tr) for i in need}
                ytr = y[:, tr]
                ybar = ytr.mean(dim=1, keepdim=True)
                for i, (key, w, th) in enumerate(configs):
                    K = K0 if key is None else K0 + w * KT[key][f][None]
                    for j in need:
                        if th[j] > 0:
                            K = K + th[j] * Kn[j]
                    a = torch.linalg.solve(K[:, tr][:, :, tr] + eye[tr][:, tr], (ytr - ybar)[:, :, None])
                    out[i][np.ix_(pos, TE[f])] = ((K[:, tt][:, :, tr] @ a)[:, :, 0] + ybar).cpu().numpy()
    return out


# check: with no kernel the dual solution is common.peak_ridge
chk = va[:200]
feats = lambda pos: np.concatenate([np.where((idx[chk[pos]] >= 0)[:, :, None], B[np.maximum(idx[chk[pos]], 0)], np.nan), CN[chk[pos]][:, None, :]], axis=1)
assert np.abs(predict(chk, True, [(None, 0, (0, 0, 0))])[0] - peak_ridge(Y[chk], fold, BASE, np.full(BASE[0].shape[1], A), feats, A)).max() < 1e-3
print("dual solver matches common.peak_ridge on 200 peaks", flush=True)

# ---------- weights on validation peaks ----------
Yva = Y[va].astype(np.float64)
mse = lambda p: float(((p - Yva) ** 2).mean())
wt = lambda p: float(np.nanmedian(metrics(p.astype(np.float64), Yva, ctype, fold)["within_type_r"]))
rows, chosen = [], {}
label = lambda key: f"tumor-wide, {key[0]}, rank {key[1]}" if key[2] == "all" else f"landmarks, {key[0]}, K = {key[2]}"
for cn in [False, True]:
    tag = "yes" if cn else "no"
    base = predict(va, cn, [(None, 0, (0, 0, 0))])[0]
    rows.append(("validation", "no kernel", tag, "all tumors", "within_type_r", "merged input, merged target", wt(base), np.nan, np.nan, f"MSE {mse(base):.5f}"))
    cands = [((cen, k, "all"), w) for cen in CENTERINGS for k in RANKS + ["full"] for w in ([k / p for p in PENS] if k != "full" else W_FULL)]
    cands += [((cen, "full", k), w) for cen in CENTERINGS for k in LANDMARKS for w in W_FULL]
    ps = predict(va, cn, [(key, w, (0, 0, 0)) for key, w in cands])
    err = np.array([mse(p) for p in ps])
    best = {}
    for key in dict.fromkeys(k for k, _ in cands):
        ii = [i for i, (k, _) in enumerate(cands) if k == key]
        i = ii[int(np.argmin(err[ii]))]
        best[key] = (cands[i][1], err[i], wt(ps[i]))
        edge = "" if 0 < ii.index(i) < len(ii) - 1 else " (edge of the grid)"
        how = f"weight {cands[i][1]:.4g}" if key[1] == "full" else f"penalty per component {key[1] / cands[i][1]:.4g}"
        rows.append(("validation", label(key), tag, "all tumors", "within_type_r", "merged input, merged target", best[key][2], np.nan, np.nan, f"{how}{edge}, MSE {err[i]:.5f}"))
        print(f"validation | copy number {tag:3s} | {label(key):60s} r {best[key][2]:.4f}  MSE {err[i]:.5f}  {how}{edge}", flush=True)
    del ps
    top = min((k for k in best if k[2] == "all"), key=lambda k: best[k][1])  # the tumor-wide reference model: lowest validation error over centering and rank
    th = [0, 0, 0]
    for j in range(3):  # the three regional kernels, one after the other
        grid = [tuple(th[:j] + [t] + [0] * (2 - j)) for t in THETA]
        ps = predict(va, cn, [(top, best[top][0], g) for g in grid])
        e = [mse(p) for p in ps]
        i = int(np.argmin(e))
        th[j] = THETA[i]
        edge = "" if i < len(THETA) - 1 else " (edge of the grid)"
        rows.append(("validation", f"regional, within {WINDOWS[j] // 1000} kb", tag, "all tumors", "within_type_r", "merged input, merged target", wt(ps[i]), np.nan, np.nan, f"thetas {tuple(th)}{edge}, MSE {e[i]:.5f}"))
        print(f"validation | copy number {tag:3s} | + neighbors within {WINDOWS[j] // 1000:5d} kb: r {wt(ps[i]):.4f}  MSE by theta {dict(zip(THETA, [round(float(v), 5) for v in e]))}{edge}", flush=True)
        del ps
    chosen[cn] = {"top": top, "best": best, "theta": tuple(th)}
    print(f"copy number {tag}: tumor-wide bound = {top}, thetas {tuple(th)}  [{time.time() - t0:.0f} s]", flush=True)

# ---------- test peaks ----------
truth = np.load(D + "truth.npy").astype(np.float64)[te_auto]
cnz = CN[te].astype(np.float64)
for j in np.where(np.isnan(cnz).all(axis=0))[0]:  # as 13_evaluate.py: a tumor with no copy-number file gets its cancer type's mean
    cnz[:, j] = np.nanmean(cnz[:, ctype == ctype[j]], axis=1)
T = pd.read_csv(P + "sample_composition.tsv", sep="\t")
assert (T.sample15 == samples.sample15).all()
ratio = np.where(T.fitted, T.atac_fraction / T.purity_array, np.nan)
COHORTS = {"all tumors": np.arange(n_tum), "ATAC-seq fraction / array purity of 0.8 to 1.2": np.where((ratio >= 0.8) & (ratio <= 1.2))[0]}
BW = {k: boot_weights(ctype[s], fold[s]) for k, s in COHORTS.items()}
one = {"autosomes": np.ones(len(te), bool)}

# the two libraries of a tumor at the test peaks: library 2 as the target, and the share of the repeatable variance
# (deviations from the cancer type x fold group mean, tumors with two libraries in groups of at least two)
groups = [two[g] for g in cells_of(ctype[two], fold[two]) if len(g) >= 2]
keep = np.concatenate(groups)
gid = np.concatenate([np.full(len(g), i) for i, g in enumerate(groups)])
reps = z["reps"][te_auto]
R1 = np.column_stack([reps[:, cols_of[j][0]] for j in keep]).astype(np.float64)
R2 = np.column_stack([reps[:, cols_of[j][1]] for j in keep]).astype(np.float64)
truth2 = np.column_stack([reps[:, cols_of[j][1]] for j in two]).astype(np.float64)  # library 2 of the tumors with two libraries
BW2 = boot_weights(ctype[two], fold[two])
del reps, z


def centered(M):
    out = M.copy()
    for i in range(len(groups)):
        out[:, gid == i] -= out[:, gid == i].mean(axis=1, keepdims=True)
    return out


Wg = np.ones((len(groups), 1001))
Wg[:, 1:] = np.random.default_rng(0).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), 1000).T
Wr = Wg[gid]
d1, d2 = centered(R1), centered(R2)
tot = (d1 * d2).sum(axis=0) @ Wr
del R1, R2


def score(name, tag, pred, pred1=None, note=""):
    """pred: predictions from the merged input (or from the arrays). pred1: the same model with the input from library 1."""
    pred = pred.astype(np.float64)
    for cname, sub in COHORTS.items():
        bt = boot_across_tumor(pred[:, sub], truth[:, sub], ctype[sub], fold[sub], BW[cname], one, z=cnz[:, sub])
        for k in ["within_type_r", "within_type_cn_r"]:
            v = bt[k]["autosomes"]
            rows.append(("test", name, tag, cname, k, "merged input, merged target", v[0], *interval(v), note))
    p = centered(pred[:, keep])
    v = 1 - (((d1 - p) * (d2 - p)).sum(axis=0) @ Wr) / tot
    rows.append(("test", name, tag, "tumors with two libraries", "share of repeatable within-type variance explained", "merged input, merged target", v[0], *interval(v), note))
    msg = f"r {rows[-5][6]:.3f} ({rows[-5][7]:.3f} to {rows[-5][8]:.3f}) | copy number removed {rows[-4][6]:.3f} | concordant {rows[-3][6]:.3f}, copy number removed {rows[-2][6]:.3f} | repeatable share {v[0]:.3f}"
    v = boot_across_tumor(pred[:, two], truth2, ctype[two], fold[two], BW2, one)["within_type_r"]["autosomes"]
    rows.append(("test", name, tag, "tumors with two libraries", "within_type_r", "merged input, library 2 target", v[0], *interval(v), note))
    msg += f" || against library 2: {v[0]:.3f}"
    if pred1 is not None:
        pred1 = pred1.astype(np.float64)
        v = boot_across_tumor(pred1[:, two], truth2, ctype[two], fold[two], BW2, one)["within_type_r"]["autosomes"]
        rows.append(("test", name, tag, "tumors with two libraries", "within_type_r", "library 1 input, library 2 target", v[0], *interval(v), note))
        p = centered(pred1[:, keep])
        s_ = ((2 * (p * d2).sum(axis=0) - (p * p).sum(axis=0)) @ Wr) / tot
        rows.append(("test", name, tag, "tumors with two libraries", "share of repeatable within-type variance explained", "library 1 input, library 2 target", s_[0], *interval(s_), note))
        msg += f", input from library 1: {v[0]:.3f}, repeatable share {s_[0]:.3f}"
    print(f"test | copy number {tag:3s} | {name:52s} {msg}  [{time.time() - t0:.0f} s]", flush=True)


for cn in [False, True]:
    tag = "yes" if cn else "no"
    ch = chosen[cn]
    cen = ch["top"][0]
    curve = [(cen, k, "all") for k in RANKS + ["full"]] + [(cen, "full", k) for k in LANDMARKS]
    th = ch["theta"]
    regional = [(th[0], 0, 0), (th[0], th[1], 0), th]
    configs = [(None, 0, (0, 0, 0))] + [(key, ch["best"][key][0], (0, 0, 0)) for key in curve] + [(ch["top"], ch["best"][ch["top"]][0], g) for g in regional]
    ps, ps1 = predict(te, cn, configs), predict(te, cn, configs, inp="library 1")
    assert all(np.isfinite(p).all() for p in ps + ps1)
    score("no kernel (probes" + (" + copy number)" if cn else ")"), tag, ps[0])
    for key, p, p1 in zip(curve, ps[1:1 + len(curve)], ps1[1:1 + len(curve)]):
        score(label(key), tag, p, p1, f"weight {ch['best'][key][0]:.4g}" + ("; the tumor-wide bound" if key == ch["top"] else ""))
        if key == ch["top"]:
            np.save(D + ("Otwcn" if cn else "Otw") + ".npy", p)
    for j, (p, p1) in enumerate(zip(ps[1 + len(curve):], ps1[1 + len(curve):])):
        score(f"regional, within {WINDOWS[j] // 1000} kb", tag, p, p1, f"tumor-wide {ch['top']}, thetas {regional[j]}")
        np.save(D + f"Oreg{WINDOWS[j] // 1000}kb" + ("cn" if cn else "") + ".npy", p)
    del ps, ps1
for m, p in load_preds(D, fold, ["M1pc", "M1pcqc", "Km", "Kmr", "M1pccn", "Kmrcn", "M1acc"]).items():  # the models of the paper, scored the same way
    score(m, "yes" if m.endswith("cn") else "no", p[te_auto], note="reference")
out = pd.DataFrame(rows, columns=["peaks", "model", "local_copy_number", "cohort", "metric", "input_and_target", "value", "ci_lo", "ci_hi", "note"])
out.to_csv(P + "own_accessibility.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.4f")
