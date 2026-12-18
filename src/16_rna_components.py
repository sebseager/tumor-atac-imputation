# Tumor-wide methylation PCs against RNA-seq PCs in the per-peak ridge: is the tumor-wide signal specific to methylation?
# Run from the repo root: .venv/bin/python src/16_rna_components.py   (about 3 minutes, after run_models.sh and 07_rna.py)
# Reads data/processed/preds/fold/penalties.json and te_pk.npy, rna.parquet, and the arrays of 05_arrays.py.
#
# Held-out patients, all autosomal test peaks. Every model is fit and scored on the 321 tumors with RNA-seq only.
#   M1     cancer type, purity, probes (M1's penalty from 08_linear_baselines.py)
#   M1pc   M1 + 20 methylation PCs (common.meth_pcs on the fold's training tumors, M1pc's saved PC penalty)
#   M1rpc  M1 + 20 RNA-seq PCs (common.rna_pcs). Own penalty, picked by squared error on the autosomal validation
#          peaks with M1's penalty fixed (the rule of 08_linear_baselines.py for M1pc).
#   M1pcr  M1 + both PC sets, each block with its own penalty
# The shared linear model with RNA-seq PCs (Lrna) is in 09_shared_linear.py.
# Scores: median within-cancer-type r with tumor-group bootstrap intervals (common.boot_across_tumor).
# Writes data/processed/rna_components.tsv
import json

import numpy as np
import pandas as pd

from common import P, boot_across_tumor, boot_weights, interval, load, meth_pcs, peak_ridge, rna_pcs, type_purity

PC_ALPHAS = [1, 10, 100, 1000, 10000, 100000]
pen = json.load(open(P + "preds/fold/penalties.json"))
A, A_PC = float(pen["alpha"]), float(pen["alpha_pc"])

samples, peaks, Y, B, idx, offset, dist = load()
R = pd.read_parquet(P + "rna.parquet")[samples.sample15].to_numpy(np.float64)
cols = np.where(~np.isnan(R).all(axis=0))[0]  # tumors with RNA-seq
R = R[:, cols]
samples = samples.iloc[cols].reset_index(drop=True)
Y, B = Y[:, cols], B[:, cols]
fold, ctype = samples.fold.to_numpy(), samples.cancer_type.to_numpy(dtype=str)
TR = [np.where(fold != f)[0] for f in range(5)]
BASE = [type_purity(samples, tr) for tr in TR]
auto = (peaks.chrom != "chrX").to_numpy()
te_all = np.load(P + "preds/fold/te_pk.npy")
te = te_all[auto[te_all]]
va = np.where((peaks.enformer_split == "valid").to_numpy() & auto)[0]
print("autosomal test peaks", len(te), "| autosomal validation peaks", len(va), "| tumors", len(cols))

MPC = [meth_pcs(B, tr)[0] for tr in TR]
RPC = [rna_pcs(R, tr) for tr in TR]
del R


def fit(pk, blocks=(), alphas=()):
    cov = [np.column_stack([BASE[f]] + [b[f] for b in blocks]) for f in range(5)]
    p = np.concatenate([np.full(BASE[0].shape[1], A)] + [np.full(b[0].shape[1], float(a)) for b, a in zip(blocks, alphas)])
    probes = lambda pos: np.where((idx[pk[pos]] >= 0)[:, :, None], B[np.maximum(idx[pk[pos]], 0)], np.nan)
    return peak_ridge(Y[pk], fold, cov, p, probes, A).astype(np.float32)


mse = [float(((fit(va, [RPC], [b]) - Y[va]) ** 2).mean()) for b in PC_ALPHAS]
a_r = PC_ALPHAS[int(np.argmin(mse))]
edge = int(np.argmin(mse)) in (0, len(PC_ALPHAS) - 1)
print("M1rpc validation MSE by RNA PC alpha:", dict(zip(PC_ALPHAS, np.round(mse, 5))), "-> alpha", a_r, "AT GRID EDGE" if edge else "(inside grid)")
assert not edge

preds = {"M1": fit(te), "M1pc": fit(te, [MPC], [A_PC]), "M1rpc": fit(te, [RPC], [a_r]), "M1pcr": fit(te, [MPC, RPC], [A_PC, a_r])}
W = boot_weights(ctype, fold)
masks = {"autosomes": np.ones(len(te), bool)}
truth = Y[te].astype(np.float64)
b = {k: boot_across_tumor(p.astype(np.float64), truth, ctype, fold, W, masks)["within_type_r"]["autosomes"] for k, p in preds.items()}
rows = [(name, len(te), len(cols), v[0], *interval(v)) for name, v in [
    *b.items(), ("M1pc - M1", b["M1pc"] - b["M1"]), ("M1rpc - M1", b["M1rpc"] - b["M1"]), ("M1rpc - M1pc", b["M1rpc"] - b["M1pc"]),
    ("M1pcr - M1pc", b["M1pcr"] - b["M1pc"]), ("M1pcr - M1rpc", b["M1pcr"] - b["M1rpc"])]]
res = pd.DataFrame(rows, columns=["quantity", "n_peaks", "n_tumors", "within_type_r", "ci_lo", "ci_hi"])
res.to_csv(P + "rna_components.tsv", sep="\t", index=False, float_format="%.4f")
print(res.round(4).to_string(index=False))
