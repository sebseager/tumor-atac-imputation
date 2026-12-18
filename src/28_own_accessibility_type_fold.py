# Reference scores from the tumor's own accessibility (27_own_accessibility.py) for held-out cancer types (the
# type_fold split).
# Run from repo root: .venv/bin/python src/28_own_accessibility_type_fold.py   (one GPU, about 15 minutes; after 20_kernel_ridge.py type_fold)
#
# 27_own_accessibility.py gives the per-peak ridge the held-out tumor's own accessibility on other chromosomes (the
# tumor-wide reference) and at neighboring peaks within 10 kb (the regional reference), for held-out patients. Here
# the same two reference scores are computed when whole cancer types are held out, so that the array models of that
# split have their own reference.
#   tumor-wide  full-rank linear kernel on the tumor's accessibility at Enformer-train autosomal peaks of other
#               chromosomes, centered on the training tumors (all of them, or those of the tumor's cancer type; for a
#               held-out type there are none, so the second form also falls back to all training tumors for the
#               held-out tumors and differs only in how training tumors are centered).
#   regional    the tumor-wide kernel plus a kernel on the tumor's other peaks within 10 kb.
# What is fit where: centering, kernel weight, and theta are picked by squared error on the 5,000 validation peaks of
# 20_kernel_ridge.py in the held-out tumors of the type_fold split. Test peaks are scored once. The solver is
# src/dual_ridge.py; it is checked against the saved type_fold Kmr predictions of 20_kernel_ridge.py.
# The table also scores the saved array models of the split (M1pc, Km, Kmr, M1pccn, Kmcn, Kmrcn, and M1acc) and
# gives paired differences between the tumor-wide reference and Kmr, Kmrcn, and M1acc.
# Reads data/processed/preds/type_fold/ (te_pk.npy, kernel_weights.json, and the saved predictions).
# Writes data/processed/own_accessibility_type_fold.tsv and data/processed/preds/type_fold/{Otw,Otwcn,Oreg10kb,Oreg10kbcn}.npy
# (autosomal test peaks). The fold outputs of 27_own_accessibility.py are not touched.
import json
import time

import numpy as np
import pandas as pd

from common import P, boot_across_tumor, boot_weights, interval, load_preds, metrics
from dual_ridge import Dual

t0 = time.time()
D = P + "preds/type_fold/"
W_FULL = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000]
THETA = [0, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000]
dr = Dual("type_fold")
Y, n, ctype, fold = dr.Y, dr.n, dr.ctype, dr.fold
te_all = np.load(D + "te_pk.npy")
te_auto = dr.auto[te_all]
te = te_all[te_auto]
va = np.sort(np.random.default_rng(0).choice(np.where((dr.sp == "valid") & dr.auto)[0], 5000, replace=False))
dr.add_input("raw", Y)
WTS = json.load(open(D + "kernel_weights.json"))
chk = np.sort(np.random.default_rng(1).choice(len(te), 200, replace=False))
w = WTS["Kmr"]
d = float(np.abs(dr.predict(te[chk], Y, False, [{"wm": w["w_meth"], "wr": w["w_rna"], "th": w["theta_cis"]}])[0] - np.load(D + "Kmr.npy", mmap_mode="r")[np.where(te_auto)[0][chk]]).max())
print(f"M1 penalty {dr.A} | autosomal test peaks {len(te)} | solver check against the saved Kmr (type_fold): largest absolute difference {d:.2e}", flush=True)
assert d < 2e-3

rows = []
Yva = Y[va].astype(np.float64)
mse = lambda p: float(((p - Yva) ** 2).mean())
wt = lambda p: float(np.nanmedian(metrics(p.astype(np.float64), Yva, ctype, fold)["within_type_r"]))
CEN = {False: "across cancer types", True: "within cancer type"}
chosen = {}
for cn in [False, True]:
    tag = "yes" if cn else "no"
    base = dr.predict(va, Y, cn, [{}])[0]
    rows.append(("validation", "no kernel", tag, "within_type_r", wt(base), np.nan, np.nan, f"MSE {mse(base):.5f}"))
    best = None
    for wtc in [False, True]:
        ps = dr.predict(va, Y, cn, [{"own": ("raw", wtc, w_)} for w_ in W_FULL])
        e = [mse(p) for p in ps]
        i = int(np.argmin(e))
        edge = "" if 0 < i < len(W_FULL) - 1 else " (edge of the grid)"
        rows.append(("validation", f"tumor-wide, {CEN[wtc]}", tag, "within_type_r", wt(ps[i]), np.nan, np.nan, f"weight {W_FULL[i]}{edge}, MSE {e[i]:.5f}"))
        print(f"validation | copy number {tag:3s} | tumor-wide, {CEN[wtc]:20s} r {wt(ps[i]):.4f} | weight {W_FULL[i]}{edge} | MSE by weight {dict(zip(W_FULL, np.round(e, 5).tolist()))}", flush=True)
        if best is None or e[i] < best[2]:
            best = (wtc, W_FULL[i], e[i])
        del ps
    ps = dr.predict(va, Y, cn, [{"own": ("raw", best[0], best[1]), "reg": ("raw", th)} for th in THETA[1:]])
    e = [mse(p) for p in ps]
    i = int(np.argmin(e))
    edge = "" if i < len(e) - 1 else " (edge of the grid)"
    rows.append(("validation", "regional, within 10 kb", tag, "within_type_r", wt(ps[i]), np.nan, np.nan, f"theta {THETA[1:][i]}{edge}, MSE {e[i]:.5f}"))
    print(f"validation | copy number {tag:3s} | regional, within 10 kb: r {wt(ps[i]):.4f} | theta {THETA[1:][i]}{edge} | MSE by theta {dict(zip(THETA[1:], np.round(e, 5).tolist()))}", flush=True)
    chosen[cn] = (best[0], best[1], THETA[1:][i] if e[i] < best[2] else 0)
    del ps
    print(f"copy number {tag}: tumor-wide bound = {CEN[best[0]]}, weight {best[1]}; theta {chosen[cn][2]}  [{time.time() - t0:.0f} s]", flush=True)

# ---------- test peaks, once ----------
truth = Y[te].astype(np.float64)
cnz = np.asarray(dr.CN[te], dtype=np.float64)
for j in np.where(np.isnan(cnz).all(axis=0))[0]:  # as 13_evaluate.py: a tumor with no copy-number file gets its cancer type's mean
    cnz[:, j] = np.nanmean(cnz[:, ctype == ctype[j]], axis=1)
W = boot_weights(ctype, fold)
one = {"a": np.ones(len(te), bool)}
BOOT = {}


def score(name, tag, pred, note=""):
    bt = boot_across_tumor(pred.astype(np.float64), truth, ctype, fold, W, one, z=cnz)
    for k in ["within_type_r", "within_type_cn_r"]:
        v = bt[k]["a"]
        rows.append(("test", name, tag, k, v[0], *interval(v), note))
    BOOT[name, tag] = bt["within_type_r"]["a"]
    v, c = bt["within_type_r"]["a"], bt["within_type_cn_r"]["a"]
    print(f"test | copy number {tag:3s} | {name:44s} r {v[0]:.4f} ({interval(v)[0]:.4f} to {interval(v)[1]:.4f}) | copy number removed {c[0]:.4f}  [{time.time() - t0:.0f} s]", flush=True)


for cn in [False, True]:
    tag = "yes" if cn else "no"
    wtc, w_, th = chosen[cn]
    ps = dr.predict(te, Y, cn, [{}, {"own": ("raw", wtc, w_)}, {"own": ("raw", wtc, w_), "reg": ("raw", th)}])
    assert all(np.isfinite(p).all() for p in ps)
    score("no kernel (probes" + (" + copy number)" if cn else ")"), tag, ps[0])
    score("tumor-wide bound", tag, ps[1], f"{CEN[wtc]}, weight {w_}")
    score("regional bound, within 10 kb", tag, ps[2], f"theta {th}")
    np.save(D + ("Otwcn" if cn else "Otw") + ".npy", ps[1])
    np.save(D + ("Oreg10kbcn" if cn else "Oreg10kb") + ".npy", ps[2])
    del ps
for m, p in load_preds(D, fold, ["M1pc", "Km", "Kmr", "M1pccn", "Kmcn", "Kmrcn", "M1acc"]).items():
    score(m, "yes" if m.endswith("cn") else "no", p[te_auto], "reference")
for a, b in [(("tumor-wide bound", "no"), ("Kmr", "no")), (("tumor-wide bound", "yes"), ("Kmrcn", "yes")), (("tumor-wide bound", "no"), ("M1acc", "no"))]:
    dv = BOOT[a] - BOOT[b]
    rows.append(("test", f"{a[0]} minus {b[0]}", a[1], "within_type_r, paired difference", dv[0], *interval(dv), ""))
    print(f"test | {a[0]} minus {b[0]} (copy number {a[1]}): {dv[0]:+.4f} ({interval(dv)[0]:+.4f} to {interval(dv)[1]:+.4f})")
pd.DataFrame(rows, columns=["peaks", "model", "local_copy_number", "metric", "value", "ci_lo", "ci_hi", "note"]).to_csv(P + "own_accessibility_type_fold.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.4f")
print(f"done  [{time.time() - t0:.0f} s]")
