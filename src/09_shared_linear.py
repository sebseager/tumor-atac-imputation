# Linear model shared across peaks: can a peak never seen in training be predicted for a new tumor without a network?
# Run from the repo root: .venv/bin/python src/09_shared_linear.py [fold|type_fold]
#   (after 08_linear_baselines.py, which caches the ridge decomposition, and 07_rna.py). Normally run by run_models.sh.
# Reads data/processed/models/seq_ridge.npz, preds/{split}/te_pk.npy and M2.npy, peak_features.tsv, rna.parquet,
# and the arrays of 05_arrays.py.
#
# prediction(peak, tumor) = M2(peak) + x' W c
#   M2  the sequence-only ridge of 08_linear_baselines.py (embedding -> mean over training tumors), penalty chosen as there
#   x   a descriptor of the peak, standardized on Enformer-train peaks
#   c   tumor covariates, standardized on the training tumors: cancer-type one-hot, purity, methylation PCs
#       (the network's inputs). The one-hot is dropped when whole cancer types are held out, as in the network.
#   W   ridge fit on Enformer-train peaks x training tumors, one penalty for all of W, in closed form:
#       with x'x = V diag(e) V' and c'c = U diag(d) U' over the training set, W = V [V' x'Y c U / (e d' + lambda)] U'.
# c is centered on the training tumors, so the two parts separate exactly and each keeps its own penalty.
# Only training-tumor columns of the cached x'Y are used. No per-tumor intercept is fit beyond M2's.
#
# Variants (only x or c changes)
#   Lemb     x = Enformer embedding (3,072-d). The shared linear model.
#   Lsimple  x = GC content, CpG density, promoter flag (05_arrays.py)
#   Lopen    x = one number, M2's sequence-predicted mean level (the embedding squeezed to one number)
#   Lobs     x = one number, the peak's observed mean over training tumors. Patient split only. Sees the test peak.
#   Ltype    x = embedding, c = cancer type and purity only (no methylation PCs)
#   Lemb5, Lemb10, Lemb50   x = embedding, c with 5, 10, or 50 methylation PCs (Lemb has 20)
#   Lemb100, Lemb200        the same with 100 and 200 PCs, to see whether the score keeps rising past 50 PCs
#   Lrna     x = embedding, c with 20 RNA-seq PCs in place of the 20 methylation PCs (common.rna_pcs). Asks whether
#            the signal is specific to methylation. The 11 tumors with no RNA-seq get the training median of each PC.
#   Lcomp    x = embedding, c with an immune score and a stromal score in place of the 20 methylation PCs. Asks
#            whether the signal is cell composition. A score is the mean z-score of a fixed marker list in RNA-seq
#            (z across the cohort tumors). Tumors with no RNA-seq get the training median.
#   Lperm    control: Lemb with the interaction fit on embeddings paired with the wrong training peaks
# The penalty lambda is one value for all folds, chosen by raw squared error on autosomal Enformer-validation peaks
# x held-out tumors (as for M1pc in 08_linear_baselines.py). The held-out tumors' accessibility at validation peaks
# thus enters the choice of one number per variant. Test peaks are not used.
# Also printed, never used to choose: within-type r on test peaks across the grid, and the lambda that squared
# error centered within cancer type x fold would choose.
# Writes data/processed/preds/{split}/{variant}.npy and data/processed/shared_linear_{split}.tsv
import sys
import time

import numpy as np
import pandas as pd

from common import BINS, EMB_CLIP, P, cells_of, load, load_emb, meth_pcs, rna_pcs, rowcorr

t0 = time.time()
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "fold"
assert SPLIT in ["fold", "type_fold"]
ALPHAS = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6]  # M2, as in 08_linear_baselines.py
LAMBDAS = [1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10]
IMMUNE = "PTPRC CD2 CD3D CD3E CD5 CD7 CD19 CD79A MS4A1 CD14 CD68 CSF1R ITGAM ITGB2 LCP2 CORO1A LAPTM5 CD53 CD37 CD48 IKZF1 LCK CD52 CCL5 GZMK".split()
STROMAL = "COL1A1 COL1A2 COL3A1 COL5A1 COL6A3 DCN LUM FAP PDGFRB THY1 POSTN SPARC FBN1 TAGLN ACTA2 MMP2 FN1 BGN COL5A2 CDH11".split()
OUT = P + "preds/" + SPLIT + "/"

samples, peaks, Y, B, idx, offset, dist = load()
emb, have = load_emb(peaks)
assert have.all()
sp = peaks.enformer_split.to_numpy()
tr_pk, va_pk, te_pk = [np.where(sp == s)[0] for s in ["train", "valid", "test"]]
va_pk = va_pk[(peaks.chrom[va_pk] != "chrX").to_numpy()]
assert np.array_equal(te_pk, np.load(OUT + "te_pk.npy"))
Q = {"va": va_pk, "te": te_pk}
n_tum = len(samples)
ctype = samples.cancer_type.to_numpy(dtype=str)
fold = samples[SPLIT].to_numpy()
purity = samples.purity.to_numpy()
onehot = (ctype[:, None] == np.array(sorted(set(ctype)))[None, :]).astype(float)
TR = [np.where(fold != f)[0] for f in range(5)]
TE = [np.where(fold == f)[0] for f in range(5)]
PCS = [meth_pcs(B, TR[f], 200)[0] for f in range(5)]  # the first n columns are the n-PC fit
rna = pd.read_parquet(P + "rna.parquet")[samples.sample15]
RNA = rna.to_numpy(dtype=np.float64)
RPC = [rna_pcs(RNA, TR[f]) for f in range(5)]


def marker_score(genes):
    """Mean z-score of the listed genes per tumor (z across the cohort tumors with RNA-seq). NaN with no RNA-seq."""
    X = rna.loc[[g for g in genes if g in rna.index]].to_numpy(dtype=np.float64)
    return np.nanmean((X - np.nanmean(X, axis=1, keepdims=True)) / np.nanstd(X, axis=1, keepdims=True), axis=0)


comp = np.column_stack([marker_score(IMMUNE), marker_score(STROMAL)])
COMP = [np.where(np.isnan(comp), np.nanmedian(comp[TR[f]], axis=0), comp) for f in range(5)]
del rna, RNA

z = np.load(P + "models/seq_ridge.npz")
assert np.array_equal(z["tr_pk"], tr_pk)
mu, sd, ev, V, ybar = z["mu"], z["sd"], z["ev"], z["V"], z["ybar"]
VtXtY, VtXtY_perm = V.T @ z["XtY"], V.T @ z["XtY_perm"][0]
standardize = lambda rows: np.clip((emb[rows].astype(np.float64) - mu) / sd, -EMB_CLIP, EMB_CLIP)
XV = {q: standardize(pk) @ V for q, pk in Q.items()}
print(f"split {SPLIT} | peaks train/valid/test {len(tr_pk)} {len(va_pk)} {len(te_pk)} | embeddings rotated  [{time.time() - t0:.0f} s]", flush=True)

# ---------- mean-level part: M2, recomputed here because it is also needed on validation peaks ----------
main, w0 = {q: np.empty((len(pk), n_tum)) for q, pk in Q.items()}, []
for f in range(5):
    target = VtXtY[:, TR[f]].mean(axis=1)
    y_va = Y[va_pk][:, TR[f]].mean(axis=1)
    b = ybar[TR[f]].mean()
    a = ALPHAS[int(np.argmin([((XV["va"] @ (target / (ev + a)) + b - y_va) ** 2).mean() for a in ALPHAS]))]
    w0.append(V @ (target / (ev + a)))
    for q in Q:
        main[q][:, TE[f]] = (XV[q] @ (target / (ev + a)) + b)[:, None]
assert np.abs(main["te"] - np.load(OUT + "M2.npy")).max() < 1e-3  # same model as M2 of 08_linear_baselines.py
truth = {q: Y[pk].astype(np.float64) for q, pk in Q.items()}


# ---------- peak descriptors: fold -> (eigenvalues of x'x, rotated x'Y for all tumors, rotated x on valid and test peaks) ----------
def small(F):
    """Descriptor from a few features F (all peaks x k), standardized on the Enformer-train peaks."""
    Fs = (F - F[tr_pk].mean(axis=0)) / F[tr_pk].std(axis=0)
    e, U = np.linalg.eigh(Fs[tr_pk].T @ Fs[tr_pk])
    FtY = np.zeros((F.shape[1], n_tum))
    for s in range(0, len(tr_pk), 50000):
        FtY += Fs[tr_pk[s:s + 50000]].T @ Y[tr_pk[s:s + 50000]]
    return e, U.T @ FtY, {q: Fs[pk] @ U for q, pk in Q.items()}


feat = pd.read_csv(P + "peak_features.tsv", sep="\t")
assert (feat.name == peaks.name).all()
simple = small(feat[["gc", "cpg", "promoter"]].to_numpy(dtype=np.float64))
# M2's predicted level of every peak (fitted values on the train peaks), one column per fold
level = np.empty((len(peaks), 5))
W0 = np.column_stack(w0)
for s in range(0, len(peaks), 20000):
    level[s:s + 20000] = standardize(np.arange(s, min(s + 20000, len(peaks)))) @ W0
print(f"sequence-predicted level for all peaks  [{time.time() - t0:.0f} s]", flush=True)
DESC = {"emb": lambda f: (ev, VtXtY, XV), "perm": lambda f: (ev, VtXtY_perm, XV), "simple": lambda f: simple,
        "open": lambda f: small(level[:, [f]]), "obs": lambda f: small(Y[:, TR[f]].mean(axis=1, dtype=np.float64)[:, None])}


def covariates(f, block):
    """Tumor covariates for fold f, standardized on its training tumors: cancer type (patient split only), purity,
    and one block of tumor-wide scores. block is a number of methylation PCs, "rna", or "comp"."""
    extra = RPC[f] if block == "rna" else COMP[f] if block == "comp" else PCS[f][:, :block]
    cols = ([onehot] if SPLIT == "fold" else []) + [np.where(np.isnan(purity), np.nanmedian(purity[TR[f]]), purity)[:, None], extra]
    cov = np.column_stack(cols)
    s = cov[TR[f]].std(axis=0)
    return (cov - cov[TR[f]].mean(axis=0)) / np.where(s == 0, 1, s)


VARIANTS = {"Lemb": ("emb", 20), "Lsimple": ("simple", 20), "Lopen": ("open", 20), "Lobs": ("obs", 20), "Ltype": ("emb", 0),
            "Lemb5": ("emb", 5), "Lemb10": ("emb", 10), "Lemb50": ("emb", 50), "Lemb100": ("emb", 100), "Lemb200": ("emb", 200),
            "Lrna": ("emb", "rna"), "Lcomp": ("emb", "comp")}
if SPLIT == "type_fold":
    del VARIANTS["Lobs"]

# scoring helpers: within-type centering as in common.metrics
cells = [g for g in cells_of(ctype, fold) if len(g) >= 2]
keep = np.concatenate(cells)
auto_te = (peaks.chrom[te_pk] != "chrX").to_numpy()
none_te = auto_te & (peaks.bin[te_pk] == BINS[3]).to_numpy()


def center(A):
    A = A.copy()
    for g in cells:
        A[:, g] -= A[:, g].mean(axis=1, keepdims=True)
    return A[:, keep]


yc = {q: center(truth[q]) for q in Q}


def fit(desc, block, lambdas):
    """Out-of-fold interaction term on validation and test peaks for each lambda: {lambda: {q: (peaks, tumors)}}."""
    out = {lam: {q: np.empty((len(pk), n_tum)) for q, pk in Q.items()} for lam in lambdas}
    for f in range(5):
        e, R, Fq = DESC[desc](f)
        C = covariates(f, block)
        d, U = np.linalg.eigh(C[TR[f]].T @ C[TR[f]])
        d = np.maximum(d, 0)
        M = R[:, TR[f]] @ C[TR[f]] @ U
        for lam in lambdas:
            A = M / (e[:, None] * d[None, :] + lam)
            for q in Q:
                out[lam][q][:, TE[f]] = Fq[q] @ (A @ (C[TE[f]] @ U).T)
    return out


rows, chosen = [], {}
for name, (desc, block) in VARIANTS.items():
    inter = fit(desc, block, LAMBDAS)
    mse, mse_c, wt = [], [], []
    for lam in LAMBDAS:
        mse.append(((main["va"] + inter[lam]["va"] - truth["va"]) ** 2).mean())
        mse_c.append(((center(inter[lam]["va"]) - yc["va"]) ** 2).mean())
        r = rowcorr(center(inter[lam]["te"]), yc["te"])  # M2 is constant within a fold, so it drops out of within-type r
        wt.append((np.nanmedian(r[auto_te]), np.nanmedian(r[none_te])))
    k = int(np.argmin(mse))
    chosen[name] = LAMBDAS[k]
    np.save(OUT + name + ".npy", (main["te"] + inter[LAMBDAS[k]]["te"]).astype(np.float32))
    for i, lam in enumerate(LAMBDAS):
        rows.append((name, desc, block, lam, mse[i], mse_c[i], wt[i][0], wt[i][1], i == k, i == int(np.argmin(mse_c))))
    edge = "  <-- AT GRID EDGE" if k in (0, len(LAMBDAS) - 1) else ""
    print(f"{name}: lambda {LAMBDAS[k]:.0e} (validation MSE {mse[k]:.4f}; type-centered error would pick {LAMBDAS[int(np.argmin(mse_c))]:.0e}){edge} | "
          f"test within-type r, autosomes {wt[k][0]:.3f}, no probe within 4 kb {wt[k][1]:.3f}  [{time.time() - t0:.0f} s]", flush=True)

# control: the interaction fit on embeddings paired with the wrong training peaks, at Lemb's penalty
perm = fit("perm", 20, [chosen["Lemb"]])[chosen["Lemb"]]
np.save(OUT + "Lperm.npy", (main["te"] + perm["te"]).astype(np.float32))
r = rowcorr(center(perm["te"]), yc["te"])
print(f"Lperm (control): test within-type r, autosomes {np.nanmedian(r[auto_te]):.3f}, no probe within 4 kb {np.nanmedian(r[none_te]):.3f}")

grid = pd.DataFrame(rows, columns=["variant", "descriptor", "tumor_block", "lambda", "valid_mse", "valid_mse_type_centered", "test_within_type_r_autosomes",
                                   "test_within_type_r_autosomes_no_probe", "chosen", "chosen_by_centered_error"])
grid.to_csv(P + f"shared_linear_{SPLIT}.tsv", sep="\t", index=False, float_format="%.5g")
pd.set_option("display.width", 250)
print("\nvalidation MSE by lambda (chosen = lowest):\n", grid.pivot(index="variant", columns="lambda", values="valid_mse").round(4).to_string())
print("\ntest within-type r on autosomes by lambda (sensitivity, not used to choose):\n", grid.pivot(index="variant", columns="lambda", values="test_within_type_r_autosomes").round(3).to_string())
print(f"total runtime {time.time() - t0:.0f} s")
