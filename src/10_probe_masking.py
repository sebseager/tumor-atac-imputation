# Probe masking on the per-peak ridge: is the gain from probes about distance to the probe, and do more probes help?
# Run from the repo root: .venv/bin/python src/10_probe_masking.py [fold|type_fold]   (after 08_linear_baselines.py;
# normally run by run_models.sh)
#
# The per-peak ridge (M1, and M1pc with the methylation PCs) is refit on autosomal test peaks with some probes
# hidden. Penalties are the ones 08_linear_baselines.py chose (preds/{split}/penalties.json). Probe lists are rebuilt from
# arrays/probes.tsv with no cap before filtering: the stored lists keep the 10 nearest probes, which hides distant
# probes at probe-rich peaks. Each fit sees up to 10 of the nearest probes it is allowed.
#   A. distance  Peaks with a probe inside and at least one probe 1 kb or farther: all probes / only probes 1 kb or
#                farther / no probes. Beside it, peaks whose nearest probe is 1 to 4 kb away: all probes / no probes.
#   B. number    Peaks with 3 or more probes inside: 0, 1, 2, or 3 of the peak's own inside probes, drawn at random
#                once per peak (seed 0), and all probes.
# B shows whether more probes help where probes exist. It cannot show that a probe would help at a peak with none.
# Scores are the median within-type r with tumor-group bootstrap intervals (common.boot_across_tumor), and each fit's
# paired difference to the no-probe fit. More paired contrasts are printed: in A, the gain with distant probes only
# as a share of the gain with all probes, and the gain with distant probes only minus one third of the gain with
# all probes (below zero means that most of the gain needs a nearby probe); in B, the gain of each added inside probe.
# Reads data/processed/preds/{split}/ (penalties.json, te_pk.npy, M1.npy, M1pc.npy), arrays/probes.tsv, and the
# arrays of 05_arrays.py. Writes data/processed/probe_masking_{split}.tsv
import json
import sys

import numpy as np
import pandas as pd

from common import BINS, P, boot_across_tumor, boot_weights, interval, load, meth_pcs, peak_ridge, type_purity

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "fold"
K, MAXD = 10, 4000
D = P + "preds/" + SPLIT + "/"
pen = json.load(open(D + "penalties.json"))
samples, peaks, Y, B, idx, offset, dist = load()
ctype, fold = samples.cancer_type.to_numpy(dtype=str), samples[SPLIT].to_numpy()
te_pk = np.load(D + "te_pk.npy")
te_pk = te_pk[(peaks.chrom[te_pk] != "chrX").to_numpy()]
probes = pd.read_csv(P + "arrays/probes.tsv", sep="\t")

# every probe within 4 kb of each autosomal test peak, nearest first: (rows of meth.npy, distance as in 05_arrays.py)
near = {}
for c in peaks.chrom[te_pk].unique():
    prow = np.where(probes.chrom == c)[0]
    ppos = probes.pos.to_numpy()[prow]
    for i in te_pk[(peaks.chrom[te_pk] == c).to_numpy()]:
        s, e = peaks.start[i], peaks.end[i]
        lo, hi = np.searchsorted(ppos, s - MAXD), np.searchsorted(ppos, e - 1 + MAXD, side="right")
        d = np.maximum(np.maximum(s - ppos[lo:hi], ppos[lo:hi] - (e - 1)), 0)
        o = np.argsort(d, kind="stable")
        near[i] = (prow[lo:hi][o], d[o])
n_in = np.array([(near[i][1] == 0).sum() for i in te_pk])
n_far = np.array([(near[i][1] >= 1000).sum() for i in te_pk])
print(f"split {SPLIT} | autosomal test peaks {len(te_pk)} | with a probe inside {(n_in > 0).sum()} | of those, with a probe 1 kb or farther {((n_in > 0) & (n_far > 0)).sum()}"
      f" | with a probe inside but none among the 10 stored that is 1 kb or farther {((n_in > 0) & (n_far > 0) & ((dist[te_pk] == 0) & ~((np.abs(offset[te_pk]) >= 1250) & (idx[te_pk] >= 0)).any(axis=1))).sum()}"
      f" | with 3 or more inside {(n_in >= 3).sum()}")
rng = np.random.default_rng(0)
order = {i: rng.permutation(np.where(near[i][1] == 0)[0]) for i in te_pk}  # random order of each peak's inside probes


def table(pk, choose):
    """(len(pk), K) rows of meth.npy, -1 = none. choose(peak) -> positions into that peak's nearest-first probe list."""
    out = np.full((len(pk), K), -1)
    for r, i in enumerate(pk):
        sel = near[i][0][choose(i)][:K]
        out[r, :len(sel)] = sel
    return out


TR = [np.where(fold != f)[0] for f in range(5)]
BASE = [type_purity(samples, tr) for tr in TR]
PCS = [meth_pcs(B, tr)[0] for tr in TR]
W = boot_weights(ctype, fold)


def fit(pk, tab, pcs):
    cov = [np.column_stack([BASE[f], PCS[f]]) if pcs else BASE[f] for f in range(5)]
    p = np.full(cov[0].shape[1], float(pen["alpha"]))
    if pcs:
        p[BASE[0].shape[1]:] = pen["alpha_pc"]
    feats = lambda pos: np.where((tab[pos] >= 0)[:, :, None], B[np.maximum(tab[pos], 0)], np.nan)
    return peak_ridge(Y[pk], fold, cov, p, feats, pen["alpha"]).astype(np.float64)


A = te_pk[(n_in > 0) & (n_far > 0)]
FAR = te_pk[(peaks.bin[te_pk] == BINS[2]).to_numpy()]
Bset = te_pk[n_in >= 3]
everything, nothing = lambda i: slice(None), lambda i: slice(0, 0)
EXPERIMENTS = [
    ("A. probe inside and a probe 1 kb or farther", A, {"all probes": everything, "only probes 1 kb or farther": lambda i: near[i][1] >= 1000, "no probes": nothing}),
    ("A. nearest probe 1 to 4 kb away (as they are)", FAR, {"all probes": everything, "no probes": nothing}),
    ("B. 3 or more probes inside", Bset, {"all probes": everything, "3 inside probes": lambda i: order[i][:3], "2 inside probes": lambda i: order[i][:2],
                                           "1 inside probe": lambda i: order[i][:1], "no probes": nothing}),
]
rows, contrasts = [], []
for model, pcs in [("M1", False), ("M1pc", True)]:
    saved = np.load(D + model + ".npy")
    te_all = np.load(D + "te_pk.npy")
    for title, pk, conds in EXPERIMENTS:
        truth = Y[pk].astype(np.float64)
        boot = {}
        for cname, choose in conds.items():
            pred = fit(pk, table(pk, choose), pcs)
            if cname == "all probes":  # the rebuilt lists must reproduce the saved model
                assert np.abs(pred - saved[np.searchsorted(te_all, pk)]).max() < 1e-3, (model, title)
            boot[cname] = boot_across_tumor(pred, truth, ctype, fold, W, {"x": np.ones(len(pk), bool)})["within_type_r"]["x"]
        for cname, b in boot.items():
            d = b - boot["no probes"]
            rows.append((model, title, len(pk), cname, b[0], *interval(b), d[0], *interval(d)))
        gain = {c: b - boot["no probes"] for c, b in boot.items()}
        if "only probes 1 kb or farther" in boot:
            contrasts.append((model, "A. gain with distant probes only, as a share of the gain with all probes", gain["only probes 1 kb or farther"] / gain["all probes"]))
            contrasts.append((model, "A. gain with distant probes only minus one third of the gain with all probes", gain["only probes 1 kb or farther"] - gain["all probes"] / 3))
        if "1 inside probe" in boot:
            contrasts += [(model, "B. second inside probe", boot["2 inside probes"] - boot["1 inside probe"]), (model, "B. third inside probe", boot["3 inside probes"] - boot["2 inside probes"]),
                          (model, "B. all probes over 3 inside probes", boot["all probes"] - boot["3 inside probes"])]
    print("done", model, flush=True)
res = pd.DataFrame(rows, columns=["model", "peak_set", "n_peaks", "probes_used", "within_type_r", "ci_lo", "ci_hi", "gain_over_no_probes", "gain_lo", "gain_hi"])
res.to_csv(P + f"probe_masking_{SPLIT}.tsv", sep="\t", index=False, float_format="%.4f")
pd.set_option("display.width", 250)
res["r"] = res.apply(lambda r: f"{r.within_type_r:.3f} ({r.ci_lo:.3f} to {r.ci_hi:.3f})", axis=1)
res["gain"] = res.apply(lambda r: "" if r.probes_used == "no probes" else f"{r.gain_over_no_probes:+.3f} ({r.gain_lo:+.3f} to {r.gain_hi:+.3f})", axis=1)
print(res[["model", "peak_set", "n_peaks", "probes_used", "r", "gain"]].to_string(index=False))
print("\npaired contrasts:")
for model, name, d in contrasts:
    print(f"  {model:5s} {name}: {d[0]:+.3f} ({interval(d)[0]:+.3f} to {interval(d)[1]:+.3f})")
