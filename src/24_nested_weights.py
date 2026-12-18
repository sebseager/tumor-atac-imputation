# Does picking the kernel weights on the held-out tumors' validation peaks inflate the test scores?
# Run from repo root: .venv/bin/python src/24_nested_weights.py   (one GPU, about 20 minutes; after 22_local_expression.py)
#
# 20_kernel_ridge.py and 22_local_expression.py pick the kernel weights by squared error on validation peaks, in the
# same held-out tumors that are later scored on test peaks (out-of-fold predictions over all tumors). No test peak
# enters the choice, but the accessibility of a held-out tumor at validation peaks does. Here the weights are
# picked without the held-out tumors. For each outer fold, the model is cross-validated inside the training
# tumors (the four other folds serve as inner folds), the weights with the lowest squared error on the 5,000
# validation peaks in those inner predictions are taken, and the held-out tumors of the outer fold are predicted at
# the test peaks with them. The grids and the staged search are those of 20_kernel_ridge.py and
# 22_local_expression.py: methylome and RNA-seq weights first, then the cis weight, then the weight of the
# nearest-gene kernel (the grid of 22_local_expression.py plus 0; the form stays the nearest gene).
# Models: the methylation-only model (Km) and the best array model (Kmrcn with the nearest gene), held-out patients.
# The nested scores are compared, with paired intervals, against the saved predictions Km.npy and Kmrcn_gene.npy.
# Reads data/processed/rna.parquet, data/raw/genes/ncbiRefSeqCurated.txt.gz, and data/processed/preds/fold/.
# Writes data/processed/nested_weights.tsv
import time

import numpy as np
import pandas as pd

from common import P, boot_across_tumor, boot_weights, interval
from dual_ridge import Dual

t0 = time.time()
D = P + "preds/fold/"
W_METH, W_RNA, THETA, W_GENE = [0.3, 1, 3, 10], [0.3, 1, 3], [0, 0.03, 0.1, 0.3, 1], [0, 0.003, 0.01, 0.03, 0.1, 0.3, 1]
dr = Dual("fold")
Y, ctype, fold, n = dr.Y, dr.ctype, dr.fold, dr.n
va = np.sort(np.random.default_rng(0).choice(np.where((dr.sp == "valid") & dr.auto)[0], 5000, replace=False))  # as 20_kernel_ridge.py
te_all = np.load(D + "te_pk.npy")
te_auto = dr.auto[te_all]
te = te_all[te_auto]

# the nearest gene of every validation and test peak (as 22_local_expression.py)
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
for p_ in np.union1d(va, te):
    pos, gr = TSS[dr.pchrom[p_]]
    k = np.searchsorted(pos, dr.mid[p_])
    j = min((q for q in (k - 1, k) if 0 <= q < len(pos)), key=lambda q: abs(pos[q] - dr.mid[p_]))
    NEAR[int(p_)] = np.array([gr[j]])
dr.add_local("nearest gene", E, NEAR)
del Rv, R

Yva = Y[va].astype(np.float64)


def inner_best(cn, configs, splits):
    """The config with the lowest squared error on the validation peaks over the inner held-out tumors."""
    e = []
    for p in dr.predict(va, Y, cn, configs, splits=splits):
        m = np.isfinite(p)
        e.append(float(((p - Yva)[m] ** 2).mean()))
    return configs[int(np.argmin(e))], e


MODELS = {"Km": (False, False, False, "Km.npy"), "Kmrcn + nearest gene": (True, True, True, "Kmrcn_gene.npy")}  # copy number, RNA-seq kernel, gene kernel, saved predictions
rows, pred = [], {m: np.full((len(te), n), np.nan, np.float32) for m in MODELS}
for f in range(5):
    tr, held = dr.splits[f]
    inner = [(tr[fold[tr] != k], tr[fold[tr] == k]) for k in range(5) if k != f]
    for m, (cn, rna, gene, _) in MODELS.items():
        c, _ = inner_best(cn, [{"wm": a, "wr": b} for a in W_METH for b in (W_RNA if rna else [0])], inner)
        c, _ = inner_best(cn, [{**c, "th": th} for th in THETA], inner)
        if gene:
            c, _ = inner_best(cn, [{**c, "loc": ("nearest gene", w)} for w in W_GENE], inner)
        pred[m][:, held] = dr.predict(te, Y, cn, [c], splits=[(tr, held)])[0][:, held]
        note = f"w_meth {c['wm']}, w_rna {c['wr']}, theta_cis {c['th']}" + (f", nearest gene {c['loc'][1]}" if gene else "")
        rows.append((m, f"weights picked inside the training tumors of fold {f}", np.nan, np.nan, np.nan, note))
        print(f"fold {f} | {m:22s} | {note}  [{time.time() - t0:.0f} s]", flush=True)

truth = Y[te].astype(np.float64)
W = boot_weights(ctype, fold)
one = {"all": np.ones(len(te), bool)}
for m, (_, _, _, path) in MODELS.items():
    assert np.isfinite(pred[m]).all()
    saved = np.load(D + path).astype(np.float64)
    saved = saved[te_auto] if len(saved) == len(te_all) else saved
    a = boot_across_tumor(pred[m].astype(np.float64), truth, ctype, fold, W, one)["within_type_r"]["all"]
    b = boot_across_tumor(saved, truth, ctype, fold, W, one)["within_type_r"]["all"]
    rows += [(m, "within_type_r, weights picked inside the training tumors", a[0], *interval(a), ""),
             (m, "within_type_r, weights picked on validation peaks in the held-out tumors (as reported)", b[0], *interval(b), ""),
             (m, "within_type_r, difference (nested minus reported)", (a - b)[0], *interval(a - b), "")]
    print(f"test | {m:22s} | nested {a[0]:.4f} ({interval(a)[0]:.4f} to {interval(a)[1]:.4f}) | as reported {b[0]:.4f} | difference {(a - b)[0]:+.4f} ({interval(a - b)[0]:+.4f} to {interval(a - b)[1]:+.4f})", flush=True)
pd.DataFrame(rows, columns=["model", "quantity", "value", "ci_lo", "ci_hi", "note"]).to_csv(P + "nested_weights.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.5f")
print(f"done  [{time.time() - t0:.0f} s]")
