# Checks on the kernel ridge models of 20_kernel_ridge.py: what the tumor-wide kernels read, and why they beat 20 components.
# Run from repo root: .venv/bin/python src/23_kernel_checks.py   (about 40 minutes on one GPU; reads data/raw/replicates/TCGA-ATAC_PanCan_Log2Norm_Counts.rds once and caches arrays/atac_reps_landmarks.npz)
#
# All numbers here are diagnostic and use Enformer-validation peaks only (the 5,000 autosomal validation peaks of
# 20_kernel_ridge.py, split in two halves; every score is the median within-cancer-type r on the second half).
# Held-out patients split. The cis kernel is left out, so that every model differs from the next in one tumor-wide
# kernel only.
# Weights: "mechanism" and "landmarks" pick their kernel weight on the first half of the validation peaks.
# "controls" and "learning" take the weights that 20_kernel_ridge.py picked (on all 5,000 validation peaks, with
# the cis kernel present); the RNA-seq kernel alone (a model that 20_kernel_ridge.py does not fit) and the kernels
# of "karyotype" take a weight of 1. The RNA kernel here is built from the 14,582 genes with a nearest peak, against
# 17,428 genes in 20_kernel_ridge.py.
#
#   controls    Does dosage of the features themselves drive the kernels? Each gene (each probe) has its own local
#               copy number regressed out (within-cancer-type slope on the training tumors, applied to all tumors)
#               before the kernel is built. Local copy number of a gene is the array log ratio at the peak nearest
#               its TSS, and of a probe at the nearest peak. The kernels are compared with and without local copy
#               number in the model.
#               What this control shows: whether the linear effect of a feature's own copy number matters. For
#               probes it is negligible to begin with (median slope -0.006). It does NOT show that a kernel is free
#               of karyotype: the adjusted kernels still predict local copy number (karyotype section). The evidence
#               on that point is the score with local copy number regressed out (within_type_cn_r of
#               21_evaluate_kernel_ridge.py). The adjusted kernels take the held-out tumor's copy-number array as
#               an input, so these rows are not array-only (methylation-only) models.
#   karyotype   The same ridge with the peak's local copy number as the target in place of accessibility
#               (cancer type + purity + one kernel): can the kernel predict a tumor's copy-number profile?
#               For the adjusted kernels the target enters the held-out tumor's adjusted features (its copy number
#               was subtracted from them), so those rows can overstate what an adjusted kernel carries.
#   mechanism   Why does the methylome kernel beat the 20 methylation components of M1pc? The kernel is cut to its
#               top k components (k = 20, 50, 100, all), with components fit across cancer types or within cancer
#               type (training tumors centered on their type's mean), and with equal weight per component (as M1pc)
#               or weight by variance (as the kernel).
#   learning    The score against the number of training tumors (25%, 50%, 75%, 100% of each fold's training
#               tumors, drawn within cancer type, 3 draws), for the per-peak ridge and the kernel models. The kernel
#               weights are those chosen with all training tumors, which favors the 100% point slightly.
#   landmarks   A different task: the tumor's own accessibility is measured at K other peaks (Enformer-train
#               peaks, random or the most variable within cancer type), and a linear kernel on those values joins
#               the model. This shows how much a small accessibility panel on the same sample would add to the
#               arrays. The landmark peaks come from the same library as the target, so the kernel also carries
#               library-level technical variation. Control: for tumors with two libraries, the landmark values are
#               taken from library 1 and every score is computed against library 2, so noise of one library cannot
#               link input and target. The two libraries still share the nuclei preparation of one tissue piece.
#               The landmark weight reaches the top of its grid (10) at K = 3,000 and K = 10,000, so those two
#               scores may be slightly low.
# Reads data/processed/preds/fold/penalties.json and kernel_weights.json, arrays/cn.npy, arrays/probes.tsv,
#       rna.parquet, peak_genes.tsv (07_rna.py), data/raw/TCGA_ATAC_identifier_mapping.txt, and the replicate file above.
# Writes data/processed/kernel_checks.tsv
import json
import os

import numpy as np
import pandas as pd
import pyreadr
import torch

from common import P, boot_across_tumor, boot_weights, interval, load, metrics, type_purity

D = P + "preds/fold/"
dev = "cuda"
samples, peaks, Y, B, idx, offset, dist = load()
n = len(samples)
ctype, fold = samples.cancer_type.to_numpy(dtype=str), samples.fold.to_numpy()
TR, TE = [np.where(fold != f)[0] for f in range(5)], [np.where(fold == f)[0] for f in range(5)]
A = float(json.load(open(D + "penalties.json"))["alpha"])
WTS = json.load(open(D + "kernel_weights.json"))
CN = np.load(P + "arrays/cn.npy")
has_cn = ~np.isnan(CN).all(axis=0)
sp, auto = peaks.enformer_split.to_numpy(), (peaks.chrom != "chrX").to_numpy()
va = np.sort(np.random.default_rng(0).choice(np.where((sp == "valid") & auto)[0], 5000, replace=False))  # as 20_kernel_ridge.py
va_a, va_b = np.arange(len(va)) % 2 == 0, np.arange(len(va)) % 2 == 1
Wb = boot_weights(ctype, fold)
out = []


def score(pred, truth=None):
    truth = Y[va] if truth is None else truth
    return float(np.nanmedian(metrics(pred[va_b].astype(np.float64), truth[va_b].astype(np.float64), ctype, fold)["within_type_r"]))


def boot(pred):
    return boot_across_tumor(pred[va_b].astype(np.float64), Y[va][va_b].astype(np.float64), ctype, fold, Wb, {"v": np.ones(int(va_b.sum()), bool)})["within_type_r"]["v"]


def kernel(M, tr, within_type=False):
    """Linear kernel of tumors x features, centered on the training tumors tr that have data (on their cancer type's
    training mean if within_type; a type with no training tumor takes the overall training mean) and scaled to a
    mean diagonal of 1 over them. A tumor whose row is all NaN gets a zero row and column."""
    has = ~np.isnan(M).all(axis=1)
    t = tr[has[tr]]
    M = M - M[t].mean(axis=0)
    if within_type:
        for c in np.unique(ctype):
            tc = t[ctype[t] == c]
            if len(tc):
                M[ctype == c] -= M[tc].mean(axis=0)
    M = np.nan_to_num(M)
    K = M @ M.T
    K *= np.outer(has, has)
    return K / np.mean(np.diag(K)[t])


def dosage_free(M, X, tr):
    """Each column of M (tumors x features) minus its within-cancer-type slope on the matching column of X (local
    copy number), fit on the training tumors with both values. A tumor without copy number is left as it is."""
    t = tr[~np.isnan(M[tr]).all(axis=1) & ~np.isnan(X[tr]).all(axis=1)]
    Mc, Xc = M[t].copy(), X[t].copy()
    for c in np.unique(ctype[t]):
        m = ctype[t] == c
        Mc[m] -= Mc[m].mean(axis=0)
        Xc[m] -= Xc[m].mean(axis=0)
    b = np.nan_to_num((Mc * Xc).sum(axis=0) / np.maximum((Xc ** 2).sum(axis=0), 1e-12))
    return M - np.nan_to_num(X) * b, b


def solve(pk, target, kern, cn=False, probes=True, TRs=None, batch=256):
    """Out-of-fold predictions (len(pk), n) of target (len(pk), n) by the per-peak ridge in dual form.
    kern: per fold, a (n, n) tensor added to the base kernel (cancer type and purity, and if asked the 10 nearest
    probes and local copy number, all with M1's penalty). TRs: training tumors per fold (default: all other folds)."""
    TRs = TR if TRs is None else TRs
    cov = [torch.tensor((c / A) @ c.T, device=dev) for c in (type_purity(samples, tr) for tr in TRs)]
    res = np.empty((len(pk), n), np.float32)
    eye = torch.eye(n, device=dev, dtype=torch.float64)
    for s in range(0, len(pk), batch):
        rows = pk[s:s + batch]
        parts = []
        if probes:
            parts.append(np.where((idx[rows] >= 0)[:, :, None], B[np.maximum(idx[rows], 0)], np.nan))
        if cn:
            parts.append(CN[rows][:, None, :])
        x = torch.tensor(np.concatenate(parts, axis=1), device=dev, dtype=torch.float64) if parts else None
        y = torch.tensor(target[s:s + batch], device=dev, dtype=torch.float64)
        for f in range(5):
            tr, te = torch.tensor(TRs[f], device=dev), torch.tensor(TE[f], device=dev)
            K = (cov[f] + kern[f])[None].expand(len(rows), n, n)
            if x is not None:
                xc = torch.nan_to_num(x - x[:, :, tr].nanmean(dim=2, keepdim=True))
                K = K + torch.einsum("bki,bkj->bij", xc, xc) / A
            ytr = y[:, tr]
            ok = ~torch.isnan(ytr)  # a target can be missing (copy number of a tumor with no array)
            ybar = (torch.nan_to_num(ytr) * ok).sum(dim=1, keepdim=True) / ok.sum(dim=1, keepdim=True)
            rhs = torch.where(ok, ytr - ybar, torch.zeros_like(ytr))
            a = torch.linalg.solve(K[:, tr][:, :, tr] + eye[tr][:, tr], rhs[:, :, None])
            res[s:s + len(rows), TE[f]] = ((K[:, te][:, :, tr] @ a)[:, :, 0] + ybar).cpu().numpy()
    return res


T = lambda K: torch.tensor(K, device=dev)
zero = [torch.zeros((n, n), device=dev, dtype=torch.float64) for _ in range(5)]

# ---------- features and their local copy number ----------
mid, pchrom = ((peaks.start + peaks.end) // 2).to_numpy(), peaks.chrom.to_numpy()
full = np.where(~np.isnan(B).any(axis=1))[0]
Mb = B[full].T.astype(np.float64)  # tumors x probes
probes = pd.read_csv(P + "arrays/probes.tsv", sep="\t").iloc[full]
near = np.zeros(len(full), int)  # nearest peak of each probe
for c in probes.chrom.unique():
    m, pk_c = (probes.chrom == c).to_numpy(), np.where(pchrom == c)[0]
    pk_c = pk_c[np.argsort(mid[pk_c])]
    j = np.clip(np.searchsorted(mid[pk_c], probes.pos.to_numpy()[m]), 1, len(pk_c) - 1)
    left = np.abs(mid[pk_c[j - 1]] - probes.pos.to_numpy()[m]) <= np.abs(mid[pk_c[j]] - probes.pos.to_numpy()[m])
    near[m] = np.where(left, pk_c[j - 1], pk_c[j])
Xb = CN[near].T.astype(np.float64)
R = pd.read_parquet(P + "rna.parquet")[samples.sample15]
has_rna = ~np.isnan(R.to_numpy()).all(axis=0)
pg = pd.read_csv(P + "peak_genes.tsv", sep="\t")
tss_peak = pg.assign(row=np.arange(len(pg)), d=pg.tss_dist.abs()).dropna(subset=["gene"]).sort_values("d").drop_duplicates("gene").set_index("gene").row
genes = [g for g in R.index[~np.isnan(R.to_numpy()[:, has_rna]).any(axis=1)] if g in tss_peak.index]
Mr = R.loc[genes].to_numpy(np.float64).T
Xr = CN[tss_peak[genes].to_numpy()].T.astype(np.float64)
print(f"probes {Mb.shape[1]} | genes with a value in every RNA-seq tumor and a nearest peak {Mr.shape[1]} | tumors with RNA-seq {int(has_rna.sum())}, with copy number {int(has_cn.sum())}", flush=True)

bank = {k: [] for k in ["meth", "meth_df", "rna", "rna_df", "meth_within"]}
slopes = {"meth": [], "rna": []}
for tr in TR:
    bank["meth"].append(T(kernel(Mb, tr)))
    bank["meth_within"].append(T(kernel(Mb, tr, within_type=True)))
    bank["rna"].append(T(kernel(Mr, tr)))
    m, b = dosage_free(Mb, Xb, tr)
    bank["meth_df"].append(T(kernel(m, tr)))
    slopes["meth"].append(np.median(b))
    m, b = dosage_free(Mr, Xr, tr)
    bank["rna_df"].append(T(kernel(m, tr)))
    slopes["rna"].append(np.median(b))
del m
print("median within-type slope on own copy number: probes %.3f (beta per unit log ratio), genes %.3f (log2 expression per unit log ratio)" % (np.mean(slopes["meth"]), np.mean(slopes["rna"])), flush=True)
mix = lambda terms: [sum(w * bank[k][f] for k, w in terms) for f in range(5)] if terms else zero

# ---------- controls ----------
print("\ncontrols: within-cancer-type r on validation peaks (difference from the row named, paired over tumor groups)")
for cn, wm1, (wm2, wr2) in [(False, WTS["Km"]["w_meth"], (WTS["Kmr"]["w_meth"], WTS["Kmr"]["w_rna"])), (True, WTS["Kmcn"]["w_meth"], (WTS["Kmrcn"]["w_meth"], WTS["Kmrcn"]["w_rna"]))]:
    tag = "with local copy number" if cn else "without local copy number"
    cfgs = {"probes only": [], "methylome kernel": [("meth", wm1)], "methylome kernel, dosage-free": [("meth_df", wm1)],
            "RNA-seq kernel": [("rna", 1)], "RNA-seq kernel, dosage-free": [("rna_df", 1)],
            "methylome + RNA-seq kernels": [("meth", wm2), ("rna", wr2)], "methylome + RNA-seq kernels, dosage-free": [("meth_df", wm2), ("rna_df", wr2)]}
    bs = {k: boot(solve(va, Y[va], mix(t), cn=cn)) for k, t in cfgs.items()}
    for k, v in bs.items():
        ref = "probes only" if "dosage-free" not in k else k.replace(", dosage-free", "")
        d = v - bs[ref]
        out.append(("controls", tag, k, v[0], *interval(v), ref, d[0], *interval(d)))
        print(f"   {tag:27s} {k:42s} {v[0]:.3f} ({interval(v)[0]:.3f} to {interval(v)[1]:.3f}) | minus {ref}: {d[0]:+.3f} ({interval(d)[0]:+.3f} to {interval(d)[1]:+.3f})", flush=True)

# ---------- karyotype ----------
print("\nkaryotype: within-cancer-type r between predicted and observed local copy number (cancer type + purity + one kernel)")
cn_va = CN[va].astype(np.float64)
for k in ["meth", "meth_df", "rna", "rna_df"]:
    p = solve(va, cn_va, bank[k], probes=False)
    r = metrics(p[va_b][:, has_cn].astype(np.float64), cn_va[va_b][:, has_cn], ctype[has_cn], fold[has_cn])["within_type_r"]
    out.append(("karyotype", "target: local copy number", k, float(np.nanmedian(r)), np.nan, np.nan, "", np.nan, np.nan, np.nan))
    print(f"   {k:10s} {np.nanmedian(r):+.3f}", flush=True)

# ---------- mechanism ----------
print("\nmechanism: the methylome kernel cut to its top k components (weight picked on the other half of the validation peaks)")
GRID = [0.03, 0.1, 0.3, 1, 3, 10]
mse = lambda p: float(((p[va_a] - Y[va][va_a]) ** 2).mean())


def truncated(K, tr, k, whiten):
    """The kernel K (centered on tr) cut to its top k components over the training tumors, with equal weight per
    component (whiten) or weight by variance, scaled to a mean diagonal of 1 over the training tumors."""
    if k >= len(tr):
        return K
    lam, U = torch.linalg.eigh(K[tr][:, tr])
    lam, U = lam.flip(0)[:k], U.flip(1)[:, :k]
    Z = K[:, tr] @ U / lam.sqrt()  # component scores of every tumor
    Kk = (Z / lam.sqrt()) @ (Z / lam.sqrt()).T if whiten else Z @ Z.T
    return Kk / torch.diagonal(Kk)[tr].mean()


for cn in [False, True]:
    tag = "with local copy number" if cn else "without local copy number"
    for name, src in [("across cancer types", "meth"), ("within cancer type", "meth_within")]:
        for whiten in [True, False]:
            for k in [20, 50, 100, 10_000]:
                if whiten and k == 10_000:
                    continue  # equal weight on every component of the training tumors is the identity on them
                Kk = [truncated(bank[src][f], torch.tensor(TR[f], device=dev), k, whiten) for f in range(5)]
                ps = [solve(va, Y[va], [w * K for K in Kk], cn=cn) for w in GRID]
                e = [mse(p) for p in ps]
                i = int(np.argmin(e))
                label = f"components fit {name}, {'equal weight' if whiten else 'weight by variance'}, k = {'all' if k == 10_000 else k}"
                out.append(("mechanism", tag, label, score(ps[i]), np.nan, np.nan, f"weight {GRID[i]}", np.nan, np.nan, np.nan))
                print(f"   {tag:27s} {label:75s} {score(ps[i]):.3f}  (weight {GRID[i]})", flush=True)

# ---------- learning curve ----------
print("\nlearning: within-cancer-type r on validation peaks against the share of each fold's training tumors used (mean of 3 draws; range)")
MODELS = {"probes + local copy number": (True, []), "methylome kernel + local copy number": (True, [("meth", WTS["Kmcn"]["w_meth"])]),
          "methylome + RNA-seq kernels + local copy number": (True, [("meth", WTS["Kmrcn"]["w_meth"]), ("rna", WTS["Kmrcn"]["w_rna"])]),
          "methylome kernel": (False, [("meth", WTS["Km"]["w_meth"])])}
for share in [0.25, 0.5, 0.75, 1.0]:
    res = {k: [] for k in MODELS}
    for draw in range(1 if share == 1 else 3):
        rng = np.random.default_rng(draw)
        TRs = []
        for tr in TR:  # the same share of every cancer type, at least one tumor of each
            TRs.append(np.sort(np.concatenate([rng.choice(tr[ctype[tr] == c], max(1, int(round(share * (ctype[tr] == c).sum()))), replace=False) for c in np.unique(ctype[tr])])))
        sub = {"meth": [T(kernel(Mb, t)) for t in TRs], "rna": [T(kernel(Mr, t)) for t in TRs]}
        for k, (cn, terms) in MODELS.items():
            kern = [sum(w * sub[a][f] for a, w in terms) for f in range(5)] if terms else zero
            res[k].append(score(solve(va, Y[va], kern, cn=cn, TRs=TRs)))
    for k, v in res.items():
        out.append(("learning", f"{share:.0%} of training tumors (about {int(round(share * np.mean([len(t) for t in TR])))})", k, float(np.mean(v)), float(np.min(v)), float(np.max(v)), "range over draws", np.nan, np.nan, np.nan))
        print(f"   {share:4.0%}  {k:50s} {np.mean(v):.3f} ({np.min(v):.3f} to {np.max(v):.3f})", flush=True)
# ---------- landmarks ----------
del Mb, Xb, Mr, Xr
print("\nlandmarks: accessibility measured at K other peaks of the same tumor as one more kernel (weight picked on the other half of the validation peaks)")
train_pk = np.where((sp == "train") & auto)[0]
Yc = Y[train_pk].astype(np.float64)
for c in np.unique(ctype):
    Yc[:, ctype == c] -= Yc[:, ctype == c].mean(axis=1, keepdims=True)
order = {"random": np.random.default_rng(0).permutation(len(train_pk)), "most variable within cancer type": np.argsort(-(Yc ** 2).mean(axis=1))}
del Yc
BASES = {"probes + local copy number": [], "methylome + RNA-seq kernels + local copy number": [("meth", WTS["Kmrcn"]["w_meth"]), ("rna", WTS["Kmrcn"]["w_rna"])]}
for how, o in order.items():
    for k in [10, 30, 100, 300, 1000, 3000, 10000]:
        L = Y[train_pk[o[:k]]].T.astype(np.float64)  # tumors x landmark peaks
        KL = [T(kernel(L, tr)) for tr in TR]
        for bname, terms in BASES.items():
            base = mix(terms)
            ps = [solve(va, Y[va], [base[f] + w * KL[f] for f in range(5)], cn=True) for w in GRID]
            i = int(np.argmin([mse(p) for p in ps]))
            out.append(("landmarks", f"{how}, K = {k}", bname + " + landmark kernel", score(ps[i]), np.nan, np.nan, f"weight {GRID[i]}", np.nan, np.nan, np.nan))
            print(f"   {how:34s} K = {k:5d}  {bname:48s} + landmarks {score(ps[i]):.3f}  (weight {GRID[i]})", flush=True)
# the two libraries of a tumor kept apart: landmarks from library 1, truth from library 2 (tumors with exactly two libraries)
CACHE = P + "arrays/atac_reps_landmarks.npz"
lm = train_pk[order["random"][:1000]]
if not os.path.exists(CACHE):
    d = pyreadr.read_r("data/raw/replicates/TCGA-ATAC_PanCan_Log2Norm_Counts.rds")[None]  # as 19_replicate_ceiling.py
    assert (d.name.to_numpy() == peaks.name.to_numpy()).all()
    np.savez(CACHE, reps=d.iloc[np.concatenate([lm, va]), 7:].to_numpy(dtype=np.float32), libraries=np.array(d.columns[7:], dtype=str), rows=np.concatenate([lm, va]))
    del d
zr = np.load(CACHE)
assert np.array_equal(zr["rows"], np.concatenate([lm, va]))
idmap = pd.read_csv("data/raw/TCGA_ATAC_identifier_mapping.txt", sep="\t")
tumor_of = dict(zip(idmap.bam_prefix.str.replace("-", "_"), idmap.Case_ID.str[:16]))
lib_tumor = np.array([tumor_of[l] for l in zr["libraries"]])
cols_of = [np.where(lib_tumor == a)[0] for a in samples.atac_col]
two = np.array([len(c) == 2 for c in cols_of])
L_merged, L_one, truth2 = Y[lm].T.astype(np.float64), Y[lm].T.astype(np.float64), Y[va].astype(np.float64)
for j in np.where(two)[0]:
    L_one[j] = zr["reps"][:len(lm), cols_of[j][0]]
    truth2[:, j] = zr["reps"][len(lm):, cols_of[j][1]]
score2 = lambda p: float(np.nanmedian(metrics(p[va_b][:, two].astype(np.float64), truth2[va_b][:, two], ctype[two], fold[two])["within_type_r"]))
print(f"\nlandmarks, libraries kept apart ({int(two.sum())} tumors with two libraries; every score is against library 2 only):")
for bname, terms in BASES.items():
    base = mix(terms)
    v = score2(solve(va, Y[va], base, cn=True))
    out.append(("landmarks, libraries apart", "no landmarks", bname, v, np.nan, np.nan, "scored against library 2", np.nan, np.nan, np.nan))
    print(f"   {bname:48s} no landmarks {v:.3f}", flush=True)
    for k in [30, 100, 1000]:
        for lname, L in [("landmarks from both libraries (merged)", L_merged), ("landmarks from library 1", L_one)]:
            KL = [T(kernel(L[:, :k], tr)) for tr in TR]
            ps = [solve(va, Y[va], [base[f] + w * KL[f] for f in range(5)], cn=True) for w in GRID]
            i = int(np.argmin([mse(p) for p in ps]))
            out.append(("landmarks, libraries apart", f"random, K = {k}, {lname}", bname + " + landmark kernel", score2(ps[i]), np.nan, np.nan, f"scored against library 2, weight {GRID[i]}", np.nan, np.nan, np.nan))
            print(f"   {bname:48s} K = {k:5d}  {lname:40s} {score2(ps[i]):.3f}  (weight {GRID[i]})", flush=True)
pd.DataFrame(out, columns=["section", "setting", "model", "within_type_r", "lo", "hi", "reference", "diff", "diff_lo", "diff_hi"]).to_csv(P + "kernel_checks.tsv", sep="\t", index=False, float_format="%.4f", na_rep="NaN")
