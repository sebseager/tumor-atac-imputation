# Expression of the genes near a peak as per-peak features of the array model.
# Run from repo root: .venv/bin/python src/22_local_expression.py [fold|type_fold]   (one GPU, about 15 minutes;
#                     after 20_kernel_ridge.py; type_fold needs the fold run first, which fixes the form)
#
# The residual of the best array model of 20_kernel_ridge.py is correlated with the expression of the gene nearest
# the peak, yet those models use RNA-seq only through one kernel on the whole transcriptome. Here the per-peak
# ridge gets one more kernel across tumors: a linear kernel on the RNA-seq expression (array sample) of the genes
# near the peak, centered on the training tumors and scaled to a mean diagonal of 1 (as the cis methylation kernel).
#   genes      RefSeq curated transcripts (07_rna.py) of genes in the RNA table that are expressed (above zero) in
#              at least 10% of the tumors with RNA-seq. Expression is log2(x + 1), standardized per gene over the
#              tumors with RNA-seq (inputs only). A tumor without RNA-seq takes the gene's mean.
#   forms      the nearest gene (by TSS, any distance), or all genes with a TSS within 10 kb, 50 kb, 100 kb, 500 kb,
#              or 1 Mb of the peak center. A peak with no gene in the window keeps the base model.
#   validation The form and the kernel weight are picked together by squared error on the 5,000 validation peaks of
#              20_kernel_ridge.py, for Kmr and for Kmrcn, with the other weights (kernel_weights.json of
#              20_kernel_ridge.py) held fixed. At the picked form: the
#              model with and without the cis methylation kernel (does expression help beyond it?), and the control
#              with gene labels permuted (every gene replaced by a fixed random other gene, so the count of genes
#              per peak and the sharing between neighboring peaks stay the same).
#   test       Autosomal test peaks, scored once with the picked form and once with its permuted control: all peaks
#              and by class, with paired differences against the saved Kmr and Kmrcn (group bootstrap), and the
#              score with copy number regressed out (expression carries dosage).
# With type_fold, the forms picked on the fold split are kept and only the weights are picked again.
# The solver is src/dual_ridge.py, checked here against the saved Kmr and Kmrcn.
# Reads data/processed/rna.parquet (07_rna.py), data/raw/genes/ncbiRefSeqCurated.txt.gz (01_download.sh), and
#       data/processed/preds/{split}/kernel_weights.json, te_pk.npy, Kmr.npy, and Kmrcn.npy.
# Writes data/processed/local_expression_{split}.tsv, preds/{split}/{Kmr,Kmrcn}_gene.npy (autosomal test peaks),
#        and preds/{split}/local_expression.json (picked forms and weights)
import json
import sys
import time

import numpy as np
import pandas as pd

from common import BINS, P, boot_across_tumor, boot_weights, interval, metrics
from dual_ridge import Dual

t0 = time.time()
split = sys.argv[1] if len(sys.argv) > 1 else "fold"
D = P + f"preds/{split}/"
dr = Dual(split)
Y, ctype, fold, n = dr.Y, dr.ctype, dr.fold, dr.n
WTS = json.load(open(D + "kernel_weights.json"))
va = np.sort(np.random.default_rng(0).choice(np.where((dr.sp == "valid") & dr.auto)[0], 5000, replace=False))  # as 20_kernel_ridge.py
te_all = np.load(D + "te_pk.npy")
te_auto = dr.auto[te_all]
te = te_all[te_auto]
rows = []

# ---------- genes ----------
R = pd.read_parquet(P + "rna.parquet")[dr.samples.sample15]
has = dr.has_rna
Rv = R.to_numpy(np.float64)
expressed = np.nanmean(Rv[:, has] > 0, axis=1) >= 0.1
sd = np.nanstd(Rv[:, has], axis=1)
ok = expressed & (sd > 0)
E = np.nan_to_num((Rv - np.nanmean(Rv[:, has], axis=1, keepdims=True)) / np.where(sd > 0, sd, 1)[:, None])
E[~ok] = 0
row_of = pd.Series(np.arange(len(R)), index=R.index)
cols = ["bin", "name", "chrom", "strand", "txStart", "txEnd", "cdsStart", "cdsEnd", "exonCount", "exonStarts", "exonEnds", "score", "name2", "cdsStartStat", "cdsEndStat", "exonFrames"]
g = pd.read_csv("data/raw/genes/ncbiRefSeqCurated.txt.gz", sep="\t", names=cols, usecols=["chrom", "strand", "txStart", "txEnd", "name2"])
g["tss"] = np.where(g.strand == "+", g.txStart, g.txEnd - 1)
g = g[g.name2.isin(R.index[ok])].drop_duplicates(["chrom", "tss", "name2"])
g["row"] = row_of[g.name2].to_numpy()
print(f"genes in the RNA table {len(R)} | expressed in at least 10% of the {int(has.sum())} tumors with RNA-seq: {int(ok.sum())} | of those with a RefSeq TSS: {g.row.nunique()} ({len(g)} TSS)", flush=True)
TSS = {c: (s.tss.to_numpy(), s.row.to_numpy()) for c, s in ((c, s.sort_values("tss")) for c, s in g.groupby("chrom"))}
WINDOWS = {"genes with a TSS within 10 kb": 10_000, "genes with a TSS within 50 kb": 50_000, "genes with a TSS within 100 kb": 100_000, "genes with a TSS within 500 kb": 500_000, "genes with a TSS within 1 Mb": 1_000_000}
FORMS = ["nearest gene"] + list(WINDOWS)
need = np.union1d(va, te)
ROWS = {f: {} for f in FORMS}
tss_dist = np.full(len(dr.peaks), np.inf)
for p_ in need:
    c, m = dr.pchrom[p_], dr.mid[p_]
    if c not in TSS:
        for f in FORMS:
            ROWS[f][int(p_)] = np.zeros(0, int)
        continue
    pos, gr = TSS[c]
    k = np.searchsorted(pos, m)
    cand = [j for j in (k - 1, k) if 0 <= j < len(pos)]
    j = min(cand, key=lambda q: abs(pos[q] - m))
    tss_dist[p_] = abs(pos[j] - m)
    ROWS["nearest gene"][int(p_)] = np.array([gr[j]])
    for f, w in WINDOWS.items():
        ROWS[f][int(p_)] = np.unique(gr[np.searchsorted(pos, m - w, "left"):np.searchsorted(pos, m + w, "right")])
perm = np.random.default_rng(3).permutation(np.where(ok)[0])
shuffle = np.arange(len(R))
shuffle[np.where(ok)[0]] = perm  # a fixed random other gene for every gene
for f in FORMS:
    dr.add_local(f, E, ROWS[f])
    dr.add_local(f + " | permuted", E, {k: shuffle[v] for k, v in ROWS[f].items()})
    cnt_v, cnt_t = np.array([len(ROWS[f][int(q)]) for q in va]), np.array([len(ROWS[f][int(q)]) for q in te])
    rows.append(("scope", "", f, "share of autosomal test peaks with at least one gene", float((cnt_t > 0).mean()), np.nan, np.nan, f"median genes per peak with any: {np.median(cnt_t[cnt_t > 0]):.0f}; largest {cnt_t.max()}; validation peaks: {(cnt_v > 0).mean():.3f}"))
    print(f"{f:32s} test peaks with at least one gene {(cnt_t > 0).mean():.3f} | median genes {np.median(cnt_t[cnt_t > 0]):.0f}, largest {cnt_t.max()} | validation peaks {(cnt_v > 0).mean():.3f}", flush=True)
del Rv

# ---------- validation ----------
Yva = Y[va].astype(np.float64)
mse = lambda p: float(((p - Yva) ** 2).mean())
wt = lambda p: float(np.nanmedian(metrics(p.astype(np.float64), Yva, ctype, fold)["within_type_r"]))
WL = [0.003, 0.01, 0.03, 0.1, 0.3, 1]
MODELS = [("Kmr", False), ("Kmrcn", True)]
fixed = json.load(open(P + "preds/fold/local_expression.json")) if split != "fold" else None
PICK = {}
for name, cn in MODELS:
    w30 = WTS[name]
    base = {"wm": w30["w_meth"], "wr": w30["w_rna"], "th": w30["theta_cis"]}
    forms = FORMS if fixed is None else [fixed[name]["form"]]
    grid = [(f, w) for f in forms for w in WL]
    ps = dr.predict(va, Y, cn, [base] + [{**base, "loc": fw} for fw in grid])
    e0, r0 = mse(ps[0]), wt(ps[0])
    e = [mse(p) for p in ps[1:]]
    for (f, w), v, p in zip(grid, e, ps[1:]):
        rows.append(("validation", name, f, f"weight {w}", wt(p), np.nan, np.nan, f"MSE {v:.5f}; base model r {r0:.4f}, MSE {e0:.5f}"))
    for f in forms:
        k = [i for i, fw in enumerate(grid) if fw[0] == f]
        i = k[int(np.argmin([e[j] for j in k]))]
        edge = "" if 0 < WL.index(grid[i][1]) < len(WL) - 1 else " (edge of the grid)"
        print(f"validation | {name:5s} + {f:32s} lowest MSE {e[i]:.5f} at weight {grid[i][1]}{edge} | r {wt(ps[1 + i]):.4f}   (base {r0:.4f}, MSE {e0:.5f})", flush=True)
    i = int(np.argmin(e))
    PICK[name] = {"form": grid[i][0], "weight": grid[i][1]}
    del ps
    f, w = grid[i]
    # the picked form: with and without the cis kernel, and the permuted control (its own weight)
    nocis = {**base, "th": 0}
    ps = dr.predict(va, Y, cn, [nocis, {**nocis, "loc": (f, w)}, base, {**base, "loc": (f, w)}] + [{**base, "loc": (f + " | permuted", w_)} for w_ in WL])
    for lab, p in zip(["no cis kernel", "no cis kernel, with local expression", "cis kernel", "cis kernel, with local expression"], ps[:4]):
        rows.append(("validation", name, f, lab, wt(p), np.nan, np.nan, f"MSE {mse(p):.5f}"))
    ep = [mse(p) for p in ps[4:]]
    j = int(np.argmin(ep))
    PICK[name]["weight_permuted"] = WL[j]
    rows.append(("validation", name, f + " | permuted", f"weight {WL[j]}", wt(ps[4 + j]), np.nan, np.nan, f"MSE {ep[j]:.5f}"))
    print(f"validation | {name}: picked {f}, weight {w} | no cis kernel {wt(ps[0]):.4f} -> with expression {wt(ps[1]):.4f} | cis kernel {wt(ps[2]):.4f} -> with expression {wt(ps[3]):.4f} | "
          f"gene labels permuted (weight {WL[j]}{'' if 0 < j < len(WL) - 1 else ', edge of the grid'}) {wt(ps[4 + j]):.4f}  [{time.time() - t0:.0f} s]", flush=True)
    del ps
json.dump(PICK, open(D + "local_expression.json", "w"))

# ---------- test peaks, once ----------
truth = Y[te].astype(np.float64)
cnz = np.asarray(dr.CN[te], dtype=np.float64)
for j in np.where(np.isnan(cnz).all(axis=0))[0]:  # as 13_evaluate.py: a tumor with no copy-number file gets its cancer type's mean
    cnz[:, j] = np.nanmean(cnz[:, ctype == ctype[j]], axis=1)
W = boot_weights(ctype, fold)
d_te, bin_te = tss_dist[te], dr.peaks.bin.to_numpy()[te]
MASKS = {"all peaks": np.ones(len(te), bool), "promoter (peak annotation)": dr.peaks.promoter.to_numpy()[te], "TSS within 1 kb": d_te <= 1000, "TSS 1 to 10 kb (promoter-proximal)": (d_te > 1000) & (d_te <= 10_000),
         "TSS 10 to 100 kb": (d_te > 10_000) & (d_te <= 100_000), "TSS beyond 100 kb": d_te > 100_000, **{"nearest probe: " + b: bin_te == b for b in BINS}}
chk = np.sort(np.random.default_rng(1).choice(len(te), 200, replace=False))
for name, cn in MODELS:
    w30 = WTS[name]
    base = {"wm": w30["w_meth"], "wr": w30["w_rna"], "th": w30["theta_cis"]}
    f, w, wp = PICK[name]["form"], PICK[name]["weight"], PICK[name]["weight_permuted"]
    saved = np.load(D + name + ".npy")[te_auto].astype(np.float64)
    dd = float(np.abs(dr.predict(te[chk], Y, cn, [base])[0] - saved[chk]).max())
    print(f"\n{name}: solver check against the saved predictions: largest absolute difference {dd:.2e}", flush=True)
    assert dd < 2e-3
    new, ctl = dr.predict(te, Y, cn, [{**base, "loc": (f, w)}, {**base, "loc": (f + " | permuted", wp)}])
    assert np.isfinite(new).all() and np.isfinite(ctl).all()
    np.save(D + name + "_gene.npy", new)
    has_gene = np.array([len(ROWS[f][int(q)]) > 0 for q in te])
    masks = {**MASKS, "with a gene in the picked form": has_gene, "without a gene in the picked form": ~has_gene}
    masks = {k: v for k, v in masks.items() if v.sum() >= 50}
    BT = {lab: boot_across_tumor(p.astype(np.float64), truth, ctype, fold, W, masks, z=cnz) for lab, p in [("base", saved), ("local expression", new), ("gene labels permuted", ctl)]}
    for mk, mv in masks.items():
        for key in ["within_type_r", "within_type_cn_r"]:
            b_, n_, c_ = BT["base"][key][mk], BT["local expression"][key][mk], BT["gene labels permuted"][key][mk]
            for lab, v in [(name, b_), (f"{name} + {f}", n_), (f"{name} + {f}, gene labels permuted", c_), (f"{name} + {f} minus {name}", n_ - b_), (f"{name} + {f}, gene labels permuted, minus {name}", c_ - b_), (f"{name} + {f} minus the same with gene labels permuted", n_ - c_)]:
                rows.append(("test", name, lab, f"{key} | {mk}", v[0], *interval(v), f"peaks {int(mv.sum())}; weight {w}; permuted weight {wp}"))
        b_, n_, c_ = (BT[k]["within_type_r"][mk] for k in ["base", "local expression", "gene labels permuted"])
        bz, nz = BT["base"]["within_type_cn_r"][mk], BT["local expression"]["within_type_cn_r"][mk]
        print(f"test | {name:5s} | {mk:36s} peaks {int(mv.sum()):6d} | base {b_[0]:.4f} | with expression {n_[0]:.4f} ({interval(n_)[0]:.4f} to {interval(n_)[1]:.4f}) | difference {(n_ - b_)[0]:+.4f} ({interval(n_ - b_)[0]:+.4f} to {interval(n_ - b_)[1]:+.4f}) | "
              f"permuted {(c_ - b_)[0]:+.4f} ({interval(c_ - b_)[0]:+.4f} to {interval(c_ - b_)[1]:+.4f}) | copy number removed: {bz[0]:.4f} -> {nz[0]:.4f}, difference {(nz - bz)[0]:+.4f} ({interval(nz - bz)[0]:+.4f} to {interval(nz - bz)[1]:+.4f})", flush=True)
    del new, ctl, saved, BT
pd.DataFrame(rows, columns=["section", "model", "form", "quantity", "value", "ci_lo", "ci_hi", "note"]).to_csv(P + f"local_expression_{split}.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.5f")
print(f"done  [{time.time() - t0:.0f} s]")
