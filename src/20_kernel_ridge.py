# Per-peak ridge with whole-profile kernels: the whole methylome, the whole transcriptome, and every probe within
# 100 kb of the peak, in place of 20 tumor-wide components.
# Run from repo root: .venv/bin/python src/20_kernel_ridge.py [fold|type_fold]   (about 10 minutes on one GPU, after 08_linear_baselines.py)
#
# The per-peak ridge with methylation PCs (M1pc, 08_linear_baselines.py) describes a tumor by 20 pan-cancer
# components. Most of those separate cancer types, which the cancer-type term already holds. Here each peak's
# ridge gets the full similarity between tumors instead (kernel ridge regression, as in genomic prediction):
#   accessibility = cancer type + purity + the 10 nearest probes within 4 kb [+ local copy number] + g(tumor),
#   where g has covariance  w_m K_meth + w_r K_rna + theta K_cis  across tumors.
#   K_meth  linear kernel on the betas of all probes with no missing value
#   K_rna   linear kernel on log2 expression of all genes (07_rna.py). A tumor with no RNA-seq gets no K_rna term.
#   K_cis   linear kernel on the betas of every probe within 100 kb of the peak midpoint, one kernel per peak
# The model is solved in its dual form, which is the per-peak ridge of common.peak_ridge when all weights are 0
# (checked below on 300 peaks).
# Models written (test peaks, out-of-fold over tumors):
#   Km     probes + K_meth + K_cis                  methylation array only
#   Kmcn   Km + local copy number
#   Kmr    probes + K_meth + K_rna + K_cis          methylation array and RNA-seq
#   Kmrcn  Kmr + local copy number
# What is fit where:
#   - Accessibility of held-out tumors is never used. Every kernel is centered on the training tumors of the fold
#     and scaled to a mean diagonal of 1 over them. A missing beta takes the probe's mean over all tumors, which
#     uses inputs only.
#   - M1's penalty (penalties.json of 08_linear_baselines.py) is kept for cancer type, purity, probes, and copy number.
#   - The weights w_m, w_r, and theta are picked per model by squared error on a random 5,000 of the autosomal
#     Enformer-validation peaks, in the held-out tumors of those peaks (as the penalties of 08_linear_baselines.py
#     are picked). Test peaks are not used. w_m and w_r are picked first, with theta = 0, and are not revisited once theta is
#     picked. On held-out patients, Kmr and Kmrcn take w_m = 0.3, the lowest value of the grid; the error is nearly
#     flat there (0.3526 against 0.3529 for Kmr). The window of 100 kb is fixed; this script compares no other size.
# Reads the arrays of 05_arrays.py (through common.load), data/processed/arrays/probes.tsv (05_arrays.py),
#       arrays/cn.npy (06_copy_number_arrays.py), rna.parquet (07_rna.py), and preds/{split}/penalties.json and
#       te_pk.npy (08_linear_baselines.py).
# Writes data/processed/preds/{split}/{Km,Kmcn,Kmr,Kmrcn}.npy and kernel_weights.json
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from common import P, load, metrics, peak_ridge, type_purity

t0 = time.time()
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "fold"
assert SPLIT in ["fold", "type_fold"]
D = P + "preds/" + SPLIT + "/"
HALF = 100_000  # half-width of the cis window around the peak midpoint, bp
W_METH, W_RNA, THETA = [0.3, 1, 3, 10], [0.3, 1, 3], [0, 0.03, 0.1, 0.3, 1]
dev = "cuda"

samples, peaks, Y, B, idx, offset, dist = load()
n_tum = len(samples)
fold = samples[SPLIT].to_numpy()
TR, TE = [np.where(fold != f)[0] for f in range(5)], [np.where(fold == f)[0] for f in range(5)]
A = float(json.load(open(D + "penalties.json"))["alpha"])
BASE = [type_purity(samples, tr) for tr in TR]
CN = np.load(P + "arrays/cn.npy", mmap_mode="r")
te_pk = np.load(D + "te_pk.npy")
sp, auto = peaks.enformer_split.to_numpy(), (peaks.chrom != "chrX").to_numpy()
va_all = np.where((sp == "valid") & auto)[0]
va = np.sort(np.random.default_rng(0).choice(va_all, 5000, replace=False))
print("split", SPLIT, "| M1 penalty", A, "| test peaks", len(te_pk), "| validation peaks used for the weights", len(va), flush=True)


# ---------- tumor-level kernels, one per fold ----------
def tumor_kernel(M, tr):
    """Linear kernel of tumors x features, centered on the training tumors tr that have data and scaled to a mean
    diagonal of 1 over them. A tumor whose row is all NaN gets a zero row and column."""
    has = ~np.isnan(M).all(axis=1)
    M = np.nan_to_num(M - np.nanmean(M[tr[has[tr]]], axis=0))
    K = M @ M.T
    K *= np.outer(has, has)
    return K / np.mean(np.diag(K)[tr[has[tr]]])


Mb = B[~np.isnan(B).any(axis=1)].T.astype(np.float64)
R = pd.read_parquet(P + "rna.parquet")[samples.sample15].to_numpy(np.float64)
has_rna = ~np.isnan(R).all(axis=0)
Mr = R[~np.isnan(R[:, has_rna]).any(axis=1)].T
print("probes in K_meth:", Mb.shape[1], "| genes in K_rna:", Mr.shape[1], "| tumors with RNA-seq:", int(has_rna.sum()), flush=True)
KM = [torch.tensor(tumor_kernel(Mb, tr), device=dev) for tr in TR]
KR = [torch.tensor(tumor_kernel(Mr, tr), device=dev) for tr in TR]
del Mb, Mr, R

# ---------- cis kernel: every probe within HALF of the peak midpoint ----------
probes = pd.read_csv(P + "arrays/probes.tsv", sep="\t")
assert len(probes) == B.shape[0]
Bc = np.nan_to_num(B - np.nanmean(B, axis=1, keepdims=True))  # a missing beta takes the probe's mean over all tumors
Bc = torch.tensor(np.vstack([Bc, np.zeros((1, n_tum), np.float32)]), device=dev, dtype=torch.float32)  # last row pads short windows
PAD = B.shape[0]
mid, pchrom = ((peaks.start + peaks.end) // 2).to_numpy(), peaks.chrom.to_numpy()
by_chrom = {c: (g.index.to_numpy(), g.pos.to_numpy()) for c, g in probes.groupby("chrom", sort=False)}
for ix, pos in by_chrom.values():  # probes.tsv is sorted by chromosome and position
    assert (np.diff(ix) == 1).all() and (np.diff(pos) >= 0).all()


def window(pk):
    """First and one-past-last probe row within HALF of each peak's midpoint."""
    lo, hi = np.zeros(len(pk), int), np.zeros(len(pk), int)
    for c in np.unique(pchrom[pk]):
        if c in by_chrom:
            m, (ix, pos) = pchrom[pk] == c, by_chrom[c]
            lo[m], hi[m] = ix[0] + np.searchsorted(pos, mid[pk[m]] - HALF, "left"), ix[0] + np.searchsorted(pos, mid[pk[m]] + HALF, "right")
    return lo, hi


def cis_gram(lo, hi):
    """(peaks, tumors, tumors) Gram matrix of the probes in each window (not yet centered on a fold's training tumors)."""
    m = max(int((hi - lo).max()), 1)
    ar = np.arange(m)[None, :]
    X = Bc[torch.tensor(np.where(ar < (hi - lo)[:, None], lo[:, None] + ar, PAD), device=dev)]
    return torch.einsum("bmi,bmj->bij", X, X).double()


def center_scale(G, tr):
    """Center a batch of Gram matrices on the training tumors tr and scale each to a mean diagonal of 1 over them."""
    u = G[:, :, tr].mean(dim=2, keepdim=True)
    G = G - u - u.transpose(1, 2) + G[:, tr][:, :, tr].mean(dim=(1, 2), keepdim=True)
    d = torch.diagonal(G, dim1=1, dim2=2)[:, tr].mean(dim=1).clamp(min=1e-12)
    return G / d[:, None, None]


# ---------- the per-peak ridge in dual form ----------
def predict(pk, cn, configs, batch=192):
    """Out-of-fold predictions (len(pk), n_tum) for each (w_m, w_r, theta) in configs."""
    order = np.lexsort((mid[pk], pchrom[pk]))  # neighbors together, so the windows of a batch have similar sizes
    cov = [torch.tensor((c / A) @ c.T, device=dev) for c in BASE]  # ridge on cancer type and purity as a kernel
    out = [np.empty((len(pk), n_tum), np.float32) for _ in configs]
    eye = torch.eye(n_tum, device=dev, dtype=torch.float64)
    use_cis = any(c[2] > 0 for c in configs)
    s = 0
    while s < len(pk):
        pos = order[s:s + batch]
        lo, hi = window(pk[pos])
        if use_cis and int((hi - lo).max()) * len(pos) > 400000:  # keep the gathered probe tensor small
            pos = pos[:max(8, 400000 // int((hi - lo).max()))]
            lo, hi = window(pk[pos])
        s += len(pos)
        G = cis_gram(lo, hi) if use_cis else None
        x = np.where((idx[pk[pos]] >= 0)[:, :, None], B[np.maximum(idx[pk[pos]], 0)], np.nan)
        if cn:
            x = np.concatenate([x, CN[pk[pos]][:, None, :]], axis=1)
        x = torch.tensor(x, device=dev, dtype=torch.float64)
        y = torch.tensor(Y[pk[pos]], device=dev, dtype=torch.float64)
        for f in range(5):
            tr, te = torch.tensor(TR[f], device=dev), torch.tensor(TE[f], device=dev)
            xc = torch.nan_to_num(x - x[:, :, tr].nanmean(dim=2, keepdim=True))  # as common.peak_ridge: centered on training tumors, not scaled
            K0 = cov[f][None] + torch.einsum("bki,bkj->bij", xc, xc) / A
            Kc = center_scale(G, tr) if use_cis else None
            ytr = y[:, tr]
            ybar = ytr.mean(dim=1, keepdim=True)
            for i, (wm, wr, theta) in enumerate(configs):
                K = K0 + wm * KM[f][None] + wr * KR[f][None]
                if theta > 0:
                    K = K + theta * Kc
                a = torch.linalg.solve(K[:, tr][:, :, tr] + eye[tr][:, tr], (ytr - ybar)[:, :, None])
                out[i][np.ix_(pos, TE[f])] = ((K[:, te][:, :, tr] @ a)[:, :, 0] + ybar).cpu().numpy()
    return out


# check: with all weights 0 the dual solution is common.peak_ridge (M1, and M1 with copy number)
chk = va[:300]
feats = lambda cn: (lambda pos: np.concatenate([np.where((idx[chk[pos]] >= 0)[:, :, None], B[np.maximum(idx[chk[pos]], 0)], np.nan)]
                                               + ([CN[chk[pos]][:, None, :]] if cn else []), axis=1))
for cn in [False, True]:
    ref = peak_ridge(Y[chk], fold, BASE, np.full(BASE[0].shape[1], A), feats(cn), A)
    assert np.abs(predict(chk, cn, [(0, 0, 0)])[0] - ref).max() < 1e-3
print("dual solver matches common.peak_ridge on 300 peaks, with and without copy number", flush=True)

# ---------- weights: lowest squared error on validation peaks, one model at a time ----------
mse = lambda p: float(((p - Y[va]) ** 2).mean())
weights = {}
for name, cn, rna in [("Km", False, False), ("Kmcn", True, False), ("Kmr", False, True), ("Kmrcn", True, True)]:
    grid = [(wm, wr, 0) for wm in W_METH for wr in (W_RNA if rna else [0])]
    e1 = [mse(p) for p in predict(va, cn, grid)]
    wm, wr, _ = grid[int(np.argmin(e1))]
    grid2 = [(wm, wr, th) for th in THETA]
    e2 = [mse(p) for p in predict(va, cn, grid2)]
    weights[name] = dict(zip(["w_meth", "w_rna", "theta_cis"], grid2[int(np.argmin(e2))]))
    print(f"{name}: validation MSE by (w_meth, w_rna):", {str(g[:2]): round(e, 5) for g, e in zip(grid, e1)}, flush=True)
    print(f"{name}: validation MSE by theta_cis:", dict(zip(THETA, np.round(e2, 5))), "->", weights[name], f"| no kernels: {mse(predict(va, cn, [(0, 0, 0)])[0]):.5f}  [{time.time() - t0:.0f} s]", flush=True)
json.dump(weights, open(D + "kernel_weights.json", "w"))
ctype = samples.cancer_type.to_numpy(dtype=str)
wt = lambda p: float(np.nanmedian(metrics(p.astype(np.float64), Y[va].astype(np.float64), ctype, fold)["within_type_r"]))
for cn, names in [(False, ["Km", "Kmr"]), (True, ["Kmcn", "Kmrcn"])]:
    ps = predict(va, cn, [tuple(weights[m].values()) for m in names] + [(0, 0, 0)])
    print("validation peaks, median within-cancer-type r:", {m: round(wt(q), 4) for m, q in zip(names + ["no kernels" + (", with copy number" if cn else "")], ps)}, flush=True)

# ---------- test peaks ----------
for cn, names in [(False, ["Km", "Kmr"]), (True, ["Kmcn", "Kmrcn"])]:
    for name, pred in zip(names, predict(te_pk, cn, [tuple(weights[m].values()) for m in names])):
        assert np.isfinite(pred).all()
        np.save(D + name + ".npy", pred)
        print(f"{name} done, prediction range {pred.min():.2f} to {pred.max():.2f} (truth {Y[te_pk].min():.2f} to {Y[te_pk].max():.2f})  [{time.time() - t0:.0f} s]", flush=True)
