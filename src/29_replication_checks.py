# Two checks on the per-peak models, held-out patients.
# Run from repo root: .venv/bin/python src/29_replication_checks.py   (one GPU, about 15 minutes; after 20_kernel_ridge.py,
#                     27_own_accessibility.py, and 22_local_expression.py)
#
# A. Do the scores hold at peaks outside the test regions? Of the 36,224 autosomal test peaks, 91% lie on chr14,
#    chr19, chr3, and chr11. The per-peak models use no DNA sequence, so the Enformer split of the genome matters to
#    them only through the validation peaks that set their weights. Part A refits every model at 20,000 random
#    autosomal peaks of the Enformer-train regions (seed 7), with all weights kept as saved by the earlier scripts.
#    No per-peak model is scored on these peaks anywhere else. The models are the ridges with 20 methylation
#    components (08_linear_baselines.py), the array kernel models (20_kernel_ridge.py), the array model with the
#    nearest-gene kernel (22_local_expression.py), the own-accessibility models (27_own_accessibility.py), and local
#    copy number alone. The within-cancer-type r is given for all 20,000 peaks, by chromosome, and for the peaks on
#    chr3, chr11, and chr19 against the other autosomes (chr14 has no peak in the Enformer-train regions). The
#    kernel on the tumor's own accessibility leaves out the whole chromosome of the scored peak, as in
#    27_own_accessibility.py.
# B. What do the arrays add to the tumor's own accessibility? Part B starts from the own-accessibility models of
#    27_own_accessibility.py, which are given the held-out tumor's accessibility on other chromosomes. It adds
#    (1) the whole-methylome and whole-transcriptome kernels to the model without copy number, with their two
#    weights picked again on a 5 x 5 grid, and (2) the kernel on the expression of the nearest gene
#    (22_local_expression.py) to the model with copy number and to the model that also has the tumor's own peaks
#    within 10 kb, with its weight picked again. Each model is scored on the autosomal test peaks against the same
#    model without the addition, as a paired difference.
# Weights are picked by squared error on the 5,000 validation peaks of 20_kernel_ridge.py.
# Reads data/processed/preds/fold/ (kernel_weights.json, local_expression.json, penalties.json, te_pk.npy, and
#       Otw.npy), rna.parquet, and data/raw/genes/ncbiRefSeqCurated.txt.gz.
# Writes data/processed/replication_checks.tsv
import json
import time

import numpy as np
import pandas as pd

from common import P, boot_across_tumor, boot_weights, interval, meth_pcs, metrics, peak_ridge, type_purity
from dual_ridge import Dual

t0 = time.time()
D = P + "preds/fold/"
dr = Dual("fold")
Y, ctype, fold, n = dr.Y, dr.ctype, dr.fold, dr.n
WTS = json.load(open(D + "kernel_weights.json"))
GENE = json.load(open(D + "local_expression.json"))["Kmrcn"]
assert GENE["form"] == "nearest gene"
PEN = json.load(open(D + "penalties.json"))
OWN, OWN_CN, REG_CN = 3000, 30, 3  # weights that 27_own_accessibility.py picked on validation peaks (printed in its log): own accessibility without and with copy number, neighbors within 10 kb with copy number
va = np.sort(np.random.default_rng(0).choice(np.where((dr.sp == "valid") & dr.auto)[0], 5000, replace=False))  # as 20_kernel_ridge.py
te_all = np.load(D + "te_pk.npy")
te_auto = dr.auto[te_all]
te = te_all[te_auto]
gw = np.sort(np.random.default_rng(7).choice(dr.train_auto, 20000, replace=False))
dr.add_input("raw", Y)
rows = []

# ---------- the nearest gene of every peak that is used (as 22_local_expression.py) ----------
R = pd.read_parquet(P + "rna.parquet")[dr.samples.sample15]
Rv, has = R.to_numpy(np.float64), dr.has_rna
sd = np.nanstd(Rv[:, has], axis=1)
ok = (np.nanmean(Rv[:, has] > 0, axis=1) >= 0.1) & (sd > 0)
E = np.nan_to_num((Rv - np.nanmean(Rv[:, has], axis=1, keepdims=True)) / np.where(sd > 0, sd, 1)[:, None])
E[~ok] = 0
cols = ["bin", "name", "chrom", "strand", "txStart", "txEnd", "cdsStart", "cdsEnd", "exonCount", "exonStarts", "exonEnds", "score", "name2", "cdsStartStat", "cdsEndStat", "exonFrames"]
g = pd.read_csv("data/raw/genes/ncbiRefSeqCurated.txt.gz", sep="\t", names=cols, usecols=["chrom", "strand", "txStart", "txEnd", "name2"])
g["tss"] = np.where(g.strand == "+", g.txStart, g.txEnd - 1)
g = g[g.name2.isin(R.index[ok])].drop_duplicates(["chrom", "tss", "name2"])
g["row"] = pd.Series(np.arange(len(R)), index=R.index)[g.name2].to_numpy()
TSS = {c: (s.tss.to_numpy(), s.row.to_numpy()) for c, s in ((c, s.sort_values("tss")) for c, s in g.groupby("chrom"))}
NEAR = {}
for p_ in np.unique(np.concatenate([va, te, gw])):
    pos, gr = TSS[dr.pchrom[p_]]
    k = np.searchsorted(pos, dr.mid[p_])
    j = min((q for q in (k - 1, k) if 0 <= q < len(pos)), key=lambda q: abs(pos[q] - dr.mid[p_]))
    NEAR[int(p_)] = np.array([gr[j]])
dr.add_local("nearest gene", E, NEAR)
del Rv, R


def copy_number(pk):
    """Local copy number of the peaks, with a tumor that has no file set to its cancer type's mean (as 13_evaluate.py)."""
    z = np.asarray(dr.CN[pk], dtype=np.float64)
    for j in np.where(np.isnan(z).all(axis=0))[0]:
        z[:, j] = np.nanmean(z[:, ctype == ctype[j]], axis=1)
    return z


W = boot_weights(ctype, fold)
cfg = lambda m: {"wm": WTS[m]["w_meth"], "wr": WTS[m]["w_rna"], "th": WTS[m]["theta_cis"]}

# ---------- A. random peaks of the Enformer-train regions ----------
truth, z = Y[gw].astype(np.float64), copy_number(gw)
chrom = dr.pchrom[gw]
masks = {"all": np.ones(len(gw), bool), **{c: chrom == c for c in dr.chroms}}
TEST_CHROMS = np.isin(chrom, ["chr3", "chr11", "chr19"])  # the test chromosomes that have Enformer-train peaks
masks["chr3, chr11, chr19"], masks["other autosomes"] = TEST_CHROMS, ~TEST_CHROMS
masks = {k: v for k, v in masks.items() if v.sum() >= 50}  # drops chromosomes with fewer than 50 sampled peaks (chr14 has none)
PCS = [meth_pcs(dr.B, tr)[0] for tr, _ in dr.splits]
cov = [np.column_stack([type_purity(dr.samples, tr), PCS[f]]) for f, (tr, _) in enumerate(dr.splits)]
pen = np.r_[np.full(cov[0].shape[1] - 20, float(PEN["alpha"])), np.full(20, float(PEN["alpha_pc"]))]
probes = lambda pos: np.where((dr.idx[gw[pos]] >= 0)[:, :, None], dr.B[np.maximum(dr.idx[gw[pos]], 0)], np.nan)
with_cn = lambda pos: np.concatenate([probes(pos), dr.CN[gw[pos]][:, None, :]], axis=1)
preds = {"copy number alone": z,
         "probes + 20 methylation components": peak_ridge(Y[gw], fold, cov, pen, probes, PEN["alpha"]),
         "probes + 20 methylation components + copy number": peak_ridge(Y[gw], fold, cov, pen, with_cn, PEN["alpha"])}
names = ["probes", "methylation kernel", "methylation + RNA-seq kernels", "own accessibility, other chromosomes", "own accessibility + own peaks within 10 kb"]
preds.update(zip(names, dr.predict(gw, Y, False, [{}, cfg("Km"), cfg("Kmr"), {"own": ("raw", False, OWN)}, {"own": ("raw", False, OWN), "reg": ("raw", 300)}])))
names = ["probes + copy number", "methylation kernel + copy number", "methylation + RNA-seq kernels + copy number", "methylation + RNA-seq kernels + copy number + nearest gene", "own accessibility, other chromosomes + copy number"]
preds.update(zip(names, dr.predict(gw, Y, True, [{}, cfg("Kmcn"), cfg("Kmrcn"), {**cfg("Kmrcn"), "loc": ("nearest gene", GENE["weight"])}, {"own": ("raw", False, OWN_CN)}])))
print(f"A. {len(gw)} random autosomal peaks of the Enformer-train regions; {int(TEST_CHROMS.sum())} on chr3, chr11, chr19  [{time.time() - t0:.0f} s]", flush=True)
for name, p in preds.items():
    assert np.isfinite(p).all(), name
    bt = boot_across_tumor(np.asarray(p, dtype=np.float64), truth, ctype, fold, W, masks, z=None if name == "copy number alone" else z)
    for k in bt:
        if k in ("within_type_r", "within_type_cn_r"):
            for mk in masks:
                v = bt[k][mk]
                rows.append(("A", "train-region peaks", name, k, mk, int(masks[mk].sum()), v[0], *interval(v)))
    v, per = bt["within_type_r"]["all"], [bt["within_type_r"][c][0] for c in dr.chroms if c in masks]
    print(f"A | {name:60s} r {v[0]:.4f} ({interval(v)[0]:.4f} to {interval(v)[1]:.4f}) | test chromosomes {bt['within_type_r']['chr3, chr11, chr19'][0]:.4f}, others {bt['within_type_r']['other autosomes'][0]:.4f} | "
          f"by chromosome {min(per):.3f} to {max(per):.3f}", flush=True)
del preds, truth, z

# ---------- B. what adds to the tumor's own accessibility ----------
Yva = Y[va].astype(np.float64)
mse = lambda p: float(((p - Yva) ** 2).mean())
wt = lambda p: float(np.nanmedian(metrics(p.astype(np.float64), Yva, ctype, fold)["within_type_r"]))
own, owncn, regcn = {"own": ("raw", False, OWN)}, {"own": ("raw", False, OWN_CN)}, {"own": ("raw", False, OWN_CN), "reg": ("raw", REG_CN)}
GRID_A = [(a, b) for a in [0, 1, 10, 100, 1000] for b in [0, 1, 10, 100, 1000]]
ps = dr.predict(va, Y, False, [{**own, "wm": a, "wr": b} for a, b in GRID_A])
e = [mse(p) for p in ps]
i = int(np.argmin(e))
pick_a = GRID_A[i]
for (a, b), v, p in zip(GRID_A, e, ps):
    rows.append(("B", "validation peaks", "own accessibility + array kernels", f"MSE, w_meth {a}, w_rna {b}", "all", len(va), v, np.nan, np.nan))
print(f"B | validation | own accessibility {wt(ps[0]):.4f} (MSE {e[0]:.5f}) | + array kernels: lowest MSE {e[i]:.5f} at (w_meth, w_rna) = {pick_a}, r {wt(ps[i]):.4f}  [{time.time() - t0:.0f} s]", flush=True)
del ps
WL = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
pick = {}
for label, base in [("own accessibility + copy number", owncn), ("own accessibility + own peaks within 10 kb + copy number", regcn)]:
    ps = dr.predict(va, Y, True, [base] + [{**base, "loc": ("nearest gene", w)} for w in WL])
    e = [mse(p) for p in ps]
    i = int(np.argmin(e[1:]))
    pick[label] = WL[i]
    for w, v in zip([0] + WL, e):
        rows.append(("B", "validation peaks", label + " + nearest gene", f"MSE, weight {w}", "all", len(va), v, np.nan, np.nan))
    print(f"B | validation | {label}: {wt(ps[0]):.4f} (MSE {e[0]:.5f}) | + nearest gene: lowest MSE {e[1 + i]:.5f} at weight {WL[i]}{'' if 0 < i < len(WL) - 1 else ' (edge of the grid)'}, r {wt(ps[1 + i]):.4f}  [{time.time() - t0:.0f} s]", flush=True)
    del ps

truth, z = Y[te].astype(np.float64), copy_number(te)
one = {"all": np.ones(len(te), bool)}
saved = np.load(D + "Otw.npy").astype(np.float64)
p0, p1 = dr.predict(te, Y, False, [own, {**own, "wm": pick_a[0], "wr": pick_a[1]}])
assert np.abs(p0 - saved).max() < 2e-3, "the solver reproduces the saved own-accessibility predictions"
cfgs = [owncn, {**owncn, "loc": ("nearest gene", pick["own accessibility + copy number"])}, regcn, {**regcn, "loc": ("nearest gene", pick["own accessibility + own peaks within 10 kb + copy number"])}]
q = dr.predict(te, Y, True, cfgs)
TESTS = [("own accessibility", p0, f"own accessibility + array kernels (w_meth {pick_a[0]}, w_rna {pick_a[1]})", p1),
         ("own accessibility + copy number", q[0], f"own accessibility + copy number + nearest gene (weight {pick['own accessibility + copy number']})", q[1]),
         ("own accessibility + own peaks within 10 kb + copy number", q[2], f"own accessibility + own peaks within 10 kb + copy number + nearest gene (weight {pick['own accessibility + own peaks within 10 kb + copy number']})", q[3])]
for na, pa, nb, pb in TESTS:
    ba, bb = (boot_across_tumor(np.asarray(p, dtype=np.float64), truth, ctype, fold, W, one, z=z) for p in (pa, pb))
    for k in ["within_type_r", "within_type_cn_r"]:
        va_, vb_ = ba[k]["all"], bb[k]["all"]
        rows += [("B", "test peaks", na, k, "all", len(te), va_[0], *interval(va_)), ("B", "test peaks", nb, k, "all", len(te), vb_[0], *interval(vb_)),
                 ("B", "test peaks", f"{nb} minus {na}", k + ", paired difference", "all", len(te), (vb_ - va_)[0], *interval(vb_ - va_))]
    va_, vb_ = ba["within_type_r"]["all"], bb["within_type_r"]["all"]
    print(f"B | test | {na}: {va_[0]:.4f} | {nb}: {vb_[0]:.4f} | difference {(vb_ - va_)[0]:+.4f} ({interval(vb_ - va_)[0]:+.4f} to {interval(vb_ - va_)[1]:+.4f})", flush=True)
pd.DataFrame(rows, columns=["part", "peaks", "model", "quantity", "peak_set", "n_peaks", "value", "ci_lo", "ci_hi"]).to_csv(P + "replication_checks.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.5f")
print(f"done  [{time.time() - t0:.0f} s]")
