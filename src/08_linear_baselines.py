# Linear baselines, genome-wide: predict ATAC-seq accessibility per peak per tumor, and write out-of-fold
# predictions for the Enformer-test peaks. These models set the reference points for the network
# (11_train_network.py). Metrics are computed by 13_evaluate.py.
# Run from the repo root: .venv/bin/python src/08_linear_baselines.py [fold|type_fold]
#   fold       5 patient-level folds stratified by cancer type (default)
#   type_fold  5 folds of whole cancer types (held-out cancer types)
# Normally run by run_models.sh, after 05_arrays.py, 06_copy_number_arrays.py, and 04_enformer_embeddings.py.
#
# Models
# M0     cancer-type mean of training tumors (per peak)
# M1     per-peak ridge across training tumors on [cancer-type one-hot, purity, the 10 or fewer nearest probes within 4 kb]
# M1pc   M1 plus the top 20 methylation PCs, the same PCs the network gets (common.meth_pcs). The PCs have their own penalty.
# M1pccn M1pc plus the local copy number of the peak, as one more per-peak feature. A reference for what copy number
#        adds, since no other model here sees it.
# M1acc  M1 plus the top 20 PCs of the tumor's own accessibility at Enformer-train peaks. A reference score from
#        the tumor's own accessibility: a held-out tumor is projected from its own ATAC-seq data, which a real
#        prediction would not have.
# M1qc   M1 plus the tumor's ATAC-seq quality scores (05_arrays.py). Shows how much of M1acc could be data quality.
# M1pcqc M1 plus the methylation PCs and the quality scores, each block with the penalty picked for it alone. Shows
#        whether the two blocks carry overlapping information.
# M2     ridge from the Enformer embedding to the peak's mean over training tumors (fit on Enformer-train peaks)
# M3     ridge from the Enformer embedding to per-cancer-type means over training tumors (fit on Enformer-train peaks)
# M0, M1, and M1pc are fit per peak, so they see each test peak's accessibility in the training tumors. M2 and M3
# do not. M1pc is a reference for the network, not a like-for-like baseline: it has the network's tumor inputs and
# also sees the test peak.
# With whole cancer types held out, M0 and M3 have no tumor-specific input left (they equal the training mean and
# M2), so they are not written for the type_fold split.
#
# Ridge penalties are chosen on the autosomal Enformer-validation peaks, never on test peaks. chrX validation peaks
# are not used: no model that shares parameters across peaks has chrX training peaks (see 13_evaluate.py).
# Each run also prints controls with permuted training data, and checks the batched solver against scikit-learn.
#
# Reads data/processed/ (arrays from 05_arrays.py, arrays/cn.npy, atac_qc.tsv, Enformer embeddings).
# Writes data/processed/preds/{split}/{te_pk,truth,M0,M1,M1pc,M1pccn,M1acc,M1qc,M1pcqc,M2,M3}.npy,
# preds/{split}/penalties.json (the penalties of M1 and M1pc), and caches the embedding ridge decomposition in
# data/processed/models/seq_ridge.npz (shared by both splits and read by 09_shared_linear.py).
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from common import EMB_CLIP, P, load, load_emb, meth_pcs, peak_ridge, rowcorr, type_purity

t0 = time.time()
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "fold"
assert SPLIT in ["fold", "type_fold"]
ALPHAS = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6]  # M2, M3
M1_ALPHAS = [0.01, 0.1, 1, 10, 100]
PC_ALPHAS = [1, 10, 100, 1000, 10000]  # M1pc, M1acc, M1qc: the added block. Its columns have unit sd over about 265 training tumors, so 10000 is close to off.

samples, peaks, Y, B, idx, offset, dist = load()
emb, have = load_emb(peaks)
OUT = P + ("preds/" if have.all() else "preds_partial/") + SPLIT + "/"
os.makedirs(OUT, exist_ok=True)
sp = peaks.enformer_split.to_numpy()
tr_pk, va_pk, te_pk = [np.where((sp == s) & have)[0] for s in ["train", "valid", "test"]]
va_pk = va_pk[(peaks.chrom[va_pk] != "chrX").to_numpy()]
print("split", SPLIT, "| peaks train/valid/test:", len(tr_pk), len(va_pk), len(te_pk))

n_tum = len(samples)
ctype = samples.cancer_type.to_numpy(dtype=str)
types = sorted(set(ctype))
fold = samples[SPLIT].to_numpy()
N_BASE = len(types) + 1  # columns of the base covariates: cancer-type one-hot and purity
# Blocks of tumor-level covariates, one matrix per fold, each fit or standardized on that fold's training tumors only.
PCS = [meth_pcs(B, np.where(fold != f)[0])[0] for f in range(5)]
# Accessibility PCs: the same recipe on accessibility (20,000 most variable Enformer-train peaks). Validation and
# test peaks are not part of the PCA.
Ytr_pk = Y[tr_pk]
ACC = [meth_pcs(Ytr_pk, np.where(fold != f)[0])[0] for f in range(5)]
del Ytr_pk
qc = pd.read_csv(P + "atac_qc.tsv", sep="\t")[["tss", "frip", "log10_reads", "dup_frac", "mito_frac"]].to_numpy()
QC = [(qc - qc[fold != f].mean(axis=0)) / qc[fold != f].std(axis=0) for f in range(5)]

# Averaging weights over training tumors. Column j belongs to held-out tumor j and has weight only on tumors
# outside j's fold: W_all = all training tumors, W_type = training tumors of j's cancer type (all, if none).
W_all, W_type = np.zeros((n_tum, n_tum)), np.zeros((n_tum, n_tum))
for j in range(n_tum):
    tr = fold != fold[j]
    same = tr & (ctype == ctype[j])
    W_all[tr, j] = 1 / tr.sum()
    W_type[:, j] = same / same.sum() if same.any() else W_all[:, j]
for W in [W_all, W_type]:  # leak guard: no weight on any tumor of the held-out fold
    assert all(W[fold == fold[j], j].sum() == 0 for j in range(n_tum)) and np.allclose(W.sum(axis=0), 1)

np.save(OUT + "te_pk.npy", te_pk)
np.save(OUT + "truth.npy", Y[te_pk])


# ---------- M1, M1pc: per-peak ridge, solved in batches ----------
def design(f):
    """Cancer-type one-hot and purity for fold f, standardized on its training tumors."""
    return type_purity(samples, np.where(fold != f)[0])


def probe_betas(pk):
    """Function for common.peak_ridge: betas of the stored probes of peaks pk, NaN where a peak has fewer than 10."""
    return lambda pos: np.where((idx[pk[pos]] >= 0)[:, :, None], B[np.maximum(idx[pk[pos]], 0)], np.nan)


def m1(pk, alpha, block=None, alpha_block=None, permute=False, seed=0, feats=probe_betas):
    """Out-of-fold per-peak ridge predictions (len(pk), n_tum). alpha penalizes cancer type, purity, and the probes.
    block=None is M1. A block of tumor-level covariates (PCS, ACC, or QC) is added with its own penalty alpha_block
    (one number, or one per column of the block).
    permute=True shuffles accessibility among training tumors (control)."""
    cov = [design(f) if block is None else np.column_stack([design(f), block[f]]) for f in range(5)]
    pen = np.full(cov[0].shape[1], float(alpha))
    if block is not None:
        pen[N_BASE:] = alpha_block
    return peak_ridge(Y[pk], fold, cov, pen, feats(pk), alpha, permute, seed)


# check the batched solver against scikit-learn on a few peaks (fold 0, peaks with 10 probes)
chk = te_pk[(idx[te_pk] >= 0).all(axis=1)][:5]
tr, te = np.where(fold != 0)[0], np.where(fold == 0)[0]
for a_pc in [None, 30.0]:
    cov = design(0) if a_pc is None else np.column_stack([design(0), PCS[0]])
    # sklearn has one penalty, so a feature with penalty p is divided by sqrt(p), which is the same problem
    scale = np.ones(cov.shape[1] + idx.shape[1])
    if a_pc is not None:
        scale[N_BASE:cov.shape[1]] = np.sqrt(a_pc)
    for i, pred in zip(chk, m1(chk, 1.0, None if a_pc is None else PCS, a_pc)):
        beta = B[idx[i]].T.astype(np.float64)
        Z = np.column_stack([cov, np.nan_to_num(beta - np.nanmean(beta[tr], axis=0))]) / scale
        ref = Ridge(alpha=1.0).fit(Z[tr], Y[i, tr].astype(np.float64)).predict(Z[te])
        assert np.abs(ref - pred[te]).max() < 1e-4, np.abs(ref - pred[te]).max()
print("batched solver matches sklearn Ridge on 5 peaks, for M1 and M1pc")

# penalty: lowest squared error on validation peaks (held-out tumors of these peaks are used here, test peaks are not)
mse = [float(((m1(va_pk, a) - Y[va_pk]) ** 2).mean()) for a in M1_ALPHAS]
a1 = M1_ALPHAS[int(np.argmin(mse))]
print("M1 validation-peak MSE by alpha:", dict(zip(M1_ALPHAS, np.round(mse, 4))), "-> alpha", a1)
P1 = m1(te_pk, a1)
np.save(OUT + "M1.npy", P1)
print(f"M1 done, prediction range {P1.min():.2f} to {P1.max():.2f} (truth {Y[te_pk].min():.2f} to {Y[te_pk].max():.2f})  [{time.time() - t0:.0f} s]")
ctrl = np.sort(np.random.default_rng(0).choice(len(te_pk), min(2000, len(te_pk)), replace=False))
print("control M1, training accessibility permuted (%d test peaks): median across-tumor r = %.4f | unpermuted, same peaks: %.4f"
      % (len(ctrl), np.nanmedian(rowcorr(m1(te_pk[ctrl], a1, permute=True), Y[te_pk[ctrl]])), np.nanmedian(rowcorr(P1[ctrl], Y[te_pk[ctrl]]))))

# M1pc: M1 with its penalty unchanged, plus the PCs with their own penalty, picked by the same rule. The two are not
# picked jointly, because a joint search moves alpha to the top of its grid, which switches the probes off (betas
# are not scaled, so alpha 100 shrinks their weights to a few percent). The model would no longer be M1 plus PCs.
mse_pc = [float(((m1(va_pk, a1, PCS, b) - Y[va_pk]) ** 2).mean()) for b in PC_ALPHAS]
b1 = PC_ALPHAS[int(np.argmin(mse_pc))]
print(f"M1pc validation-peak MSE by PC alpha (alpha {a1} as in M1):", dict(zip(PC_ALPHAS, np.round(mse_pc, 4))), "-> PC alpha", b1)
P1pc = m1(te_pk, a1, PCS, b1)
np.save(OUT + "M1pc.npy", P1pc)
json.dump({"alpha": a1, "alpha_pc": b1}, open(OUT + "penalties.json", "w"))  # read by 10_probe_masking.py
print(f"M1pc done, prediction range {P1pc.min():.2f} to {P1pc.max():.2f}  [{time.time() - t0:.0f} s]")
print("control M1pc, training accessibility permuted (same %d test peaks): median across-tumor r = %.4f | unpermuted: %.4f"
      % (len(ctrl), np.nanmedian(rowcorr(m1(te_pk[ctrl], a1, PCS, b1, permute=True), Y[te_pk[ctrl]])), np.nanmedian(rowcorr(P1pc[ctrl], Y[te_pk[ctrl]]))))

# M1pccn: M1pc plus the local copy number of the peak (06_copy_number_arrays.py). Copy number enters like one more probe: centered on the training tumors, not scaled,
# the probe penalty. Nothing is tuned for it. A tumor with no copy-number file gets the training mean.
CN = np.load(P + "arrays/cn.npy", mmap_mode="r")
with_cn = lambda pk: (lambda pos: np.concatenate([probe_betas(pk)(pos), CN[pk[pos]][:, None, :]], axis=1))
P1cn = m1(te_pk, a1, PCS, b1, feats=with_cn)
np.save(OUT + "M1pccn.npy", P1cn)
print(f"M1pccn done, prediction range {P1cn.min():.2f} to {P1cn.max():.2f}  [{time.time() - t0:.0f} s]")

# M1acc and M1qc: references that use the held-out tumor's own ATAC-seq data. M1's penalty is unchanged and the added
# block gets its own, picked as for M1pc.
for name, block in [("M1acc", ACC), ("M1qc", QC)]:
    mse_b = [float(((m1(va_pk, a1, block, b) - Y[va_pk]) ** 2).mean()) for b in PC_ALPHAS]
    bb = PC_ALPHAS[int(np.argmin(mse_b))]
    print(f"{name} validation-peak MSE by block alpha (alpha {a1} as in M1):", dict(zip(PC_ALPHAS, np.round(mse_b, 4))), "-> block alpha", bb)
    Pb = m1(te_pk, a1, block, bb)
    np.save(OUT + name + ".npy", Pb)
    print(f"{name} done, prediction range {Pb.min():.2f} to {Pb.max():.2f}  [{time.time() - t0:.0f} s]")
# M1pcqc: both blocks side by side, each with the penalty picked above (bb is now the quality block's)
both = [np.column_stack([PCS[f], QC[f]]) for f in range(5)]
np.save(OUT + "M1pcqc.npy", m1(te_pk, a1, both, np.r_[np.full(PCS[0].shape[1], float(b1)), np.full(QC[0].shape[1], float(bb))]))
print(f"M1pcqc done  [{time.time() - t0:.0f} s]")

# ---------- M0 ----------
if SPLIT == "fold":
    np.save(OUT + "M0.npy", (Y[te_pk] @ W_type).astype(np.float32))

# ---------- M2, M3: ridge on embeddings via the normal equations ----------
# Ridge is linear in its targets, so one decomposition serves every fold: with G = X_q (X'X + aI)^-1 X'Y
# (train-peak X, all tumors' Y), predictions for targets Y W are G W + (train-peak mean of Y) W.
# The decomposition does not depend on the tumor split. It is cached in data/processed/models/seq_ridge.npz.
CACHE = P + "models/seq_ridge.npz"
perms = [np.random.default_rng(k).permutation(len(tr_pk)) for k in range(5)]  # control: embeddings paired with the wrong peaks
if have.all() and os.path.exists(CACHE):
    z = np.load(CACHE)
    assert np.array_equal(z["tr_pk"], tr_pk)
    mu, sd, ev, V, XtY, XtY_perm, ybar = z["mu"], z["sd"], z["ev"], z["V"], z["XtY"], list(z["XtY_perm"]), z["ybar"]
else:
    Xtr = emb[tr_pk].astype(np.float32)
    mu, sd = Xtr.mean(axis=0, dtype=np.float64), Xtr.std(axis=0, dtype=np.float64)
    XtX, XtY, XtY_perm = np.zeros((3072, 3072)), np.zeros((3072, n_tum)), [np.zeros((3072, n_tum)) for _ in perms]
    for s in range(0, len(tr_pk), 20000):
        Xs = np.clip((Xtr[s:s + 20000].astype(np.float64) - mu) / sd, -EMB_CLIP, EMB_CLIP)  # see common.EMB_CLIP
        XtX += Xs.T @ Xs
        XtY += Xs.T @ Y[tr_pk[s:s + 20000]]
        for k, perm in enumerate(perms):
            XtY_perm[k] += Xs.T @ Y[tr_pk[perm[s:s + 20000]]]
    del Xtr
    ybar = Y[tr_pk].mean(axis=0, dtype=np.float64)
    ev, V = np.linalg.eigh(XtX)
    if have.all():
        os.makedirs(P + "models", exist_ok=True)
        np.savez(CACHE, tr_pk=tr_pk, mu=mu, sd=sd, ev=ev, V=V, XtY=XtY, XtY_perm=np.stack(XtY_perm), ybar=ybar)
XV = {q: np.clip((emb[pk].astype(np.float64) - mu) / sd, -EMB_CLIP, EMB_CLIP) @ V for q, pk in [("va", va_pk), ("te", te_pk)]}
print(f"normal equations done  [{time.time() - t0:.0f} s]")


def seq_ridge(XtY_, W):
    """Test-peak predictions (n_test, n_tum) for per-tumor targets Y W, penalty chosen per fold on validation peaks."""
    VtXtY = V.T @ XtY_
    G = {q: [(XV[q] / (ev + a)) @ VtXtY for a in ALPHAS] for q in XV}
    out, chosen = np.empty((len(te_pk), n_tum), np.float32), []
    for f in range(5):
        te = np.where(fold == f)[0]
        T_va = Y[va_pk] @ W[:, te]  # validation-peak targets, from training tumors only
        mse = [((g @ W[:, te] + ybar @ W[:, te] - T_va) ** 2).mean() for g in G["va"]]
        k = int(np.argmin(mse))
        out[:, te] = G["te"][k] @ W[:, te] + ybar @ W[:, te]
        chosen.append(ALPHAS[k])
    return out, chosen


P2, a2 = seq_ridge(XtY, W_all)
np.save(OUT + "M2.npy", P2)
print("M2 alphas by fold:", a2)
if SPLIT == "fold":
    P3, a3 = seq_ridge(XtY, W_type)
    np.save(OUT + "M3.npy", P3)
    print("M3 alphas by fold:", a3)
# One permutation gives one prediction vector shared by all tumors, so its r is a single noisy draw. Five are reported.
r_perm = [float(np.nanmedian(rowcorr(seq_ridge(x, W_all)[0].T, Y[te_pk].T))) for x in XtY_perm]
print("control M2, embeddings paired with the wrong training peaks, 5 permutations: median across-peak r =", np.round(r_perm, 3),
      "| real M2: %.4f" % np.nanmedian(rowcorr(P2.T, Y[te_pk].T)))
print(f"total runtime {time.time() - t0:.0f} s")
