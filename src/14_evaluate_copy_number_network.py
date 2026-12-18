# Scores of the copy-number network (12_network_copy_number.py, "fullcn") next to the models it extends.
# Run from the repo root: .venv/bin/python src/14_evaluate_copy_number_network.py [fold|type_fold]
# (run_models.sh runs it, after all five folds of 12_network_copy_number.py for the split)
#
# Same test peaks, tumor groups, metrics, and bootstrap resamples as 13_evaluate.py (common.boot_weights with its
# default seed), so every number here is comparable with results_{split}.tsv and the differences are paired.
# Models: fullcn, the full network, the network without probes, the per-peak ridge with methylation PCs (M1pc), the
# same with local copy number (M1pccn), and local copy number scored as if it were a prediction (CN). If present,
# also fullcnseen, the copy-number network fit with the test peaks among its training peaks (--train-on-test-peaks).
# Also scored: "fullcn, dosage term only", the term s(h) * cn of the network alone. Its within-type r equals that
# of CN wherever the learned slope is positive. And the learned slope against the slope expected under pure
# dosage, 1 - 2^(floor - y) averaged over tumors (25_copy_number.py).
# Training noise: if fold 0 was also trained with seeds 1 and 2 (12_network_copy_number.py --fold 0 --seed 1), the
# within-type r of fold 0's held-out tumors is printed for each seed.
# Reads data/processed/preds/{split}/. Writes data/processed/results_cn_network_{split}.tsv (scores),
# results_cn_network_{split}_diff.tsv (paired differences), and prints the slope comparison and the seed check.
import os
import sys

import numpy as np
import pandas as pd

from common import BINS, P, boot_across_tumor, boot_median, boot_weights, interval, load, load_preds, metrics, rowcorr

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "fold"
D = P + "preds/" + SPLIT + "/"
MODELS = ["fullcn", "fullcnseen", "full", "noprobe", "M1pc", "M1pccn"]
PAIRS = [("fullcn", "full"), ("fullcn", "CN"), ("fullcn", "M1pc"), ("fullcn", "M1pccn"), ("fullcn", "dosage term"),
         ("fullcnseen", "fullcn"), ("fullcnseen", "M1pccn")]
R = ["across_peak_r", "across_peak_meansub_r", "across_tumor_r", "within_type_r", "within_type_cn_r"]

samples, peaks, Y, B, idx, offset, dist = load()
ctype, fold = samples.cancer_type.to_numpy(dtype=str), samples[SPLIT].to_numpy()
te_pk = np.load(D + "te_pk.npy")
truth = np.load(D + "truth.npy").astype(np.float64)
pk = peaks.iloc[te_pk]
preds = load_preds(D, fold, MODELS)
assert "fullcn" in preds, "no fullcn predictions in " + D
cn = np.load(P + "arrays/cn.npy", mmap_mode="r")[te_pk].astype(np.float64)
missing = np.where(np.isnan(cn).all(axis=0))[0]
slope = np.column_stack([np.load(D + f"fullcn.f{f}.slope.npy") for f in range(5)])  # (test peaks, folds)
term = np.empty_like(truth)
for f in range(5):
    term[:, fold == f] = slope[:, [f]] * np.nan_to_num(cn[:, fold == f])  # as the network saw it: no file = 0
for j in missing:  # as in 13_evaluate.py: a tumor with no copy-number file gets its cancer type's mean
    cn[:, j] = np.nanmean(cn[:, ctype == ctype[j]], axis=1)
preds = {"CN": cn, "dosage term": term, **preds}
print("split", SPLIT, "| test peaks", len(te_pk), "| models:", list(preds))

chrom = pk.chrom.to_numpy()
groups = {"all": np.ones(len(pk), bool), "autosomes": chrom != "chrX", "promoter": pk.promoter.to_numpy(), "distal": ~pk.promoter.to_numpy()}
for b in BINS:
    groups["autosomes, " + b] = (pk.bin == b).to_numpy() & groups["autosomes"]
UNDEFINED = {"CN": ["across_peak", "within_type_cn"], "dosage term": ["across_peak", "within_type_cn"]}

W = boot_weights(ctype, fold)
rows, boot = [], {}
for m, pred in preds.items():
    bt = boot_across_tumor(pred, truth, ctype, fold, W, groups, z=cn)
    for g, mask in groups.items():
        for k, v in metrics(pred[mask], truth[mask], ctype, fold, z=cn[mask]).items():
            if k not in R:
                continue
            if any(k.startswith(u) for u in UNDEFINED.get(m, [])):
                boot[g, m, k] = np.full(W.shape[1], np.nan)
            else:
                boot[g, m, k] = bt[k][g] if k in bt else boot_median(v, W)
            rows.append((g, m, k, boot[g, m, k][0], *interval(boot[g, m, k]), int(mask.sum())))
    print("scored", m, flush=True)
res = pd.DataFrame(rows, columns=["peak_set", "model", "metric", "median", "ci_lo", "ci_hi", "n_peaks"])
res.to_csv(P + f"results_cn_network_{SPLIT}.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.4f")
rows = [(g, a, b, k, (d := boot[g, a, k] - boot[g, b, k])[0], *interval(d)) for g in groups for a, b in PAIRS if a in preds and b in preds for k in R]
diff = pd.DataFrame(rows, columns=["peak_set", "model_a", "model_b", "metric", "diff", "ci_lo", "ci_hi"])
diff.to_csv(P + f"results_cn_network_{SPLIT}_diff.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.4f")

pd.set_option("display.width", 250)
fmt = lambda r: "NaN" if np.isnan(r["median"]) else f"{r['median']:.3f} ({r.ci_lo:.3f} to {r.ci_hi:.3f})"
for g in ["all", "autosomes"]:
    t = res[res.peak_set == g]
    print(f"\n{g} test peaks (n={int(groups[g].sum())}):\n", t.assign(v=t.apply(fmt, axis=1)).pivot(index="model", columns="metric", values="v").loc[list(preds), R].to_string())
t = res[res.peak_set.str.startswith("autosomes") & (res.metric == "within_type_r")]
print("\nwithin-cancer-type r by distance to the nearest probe (autosomes):\n",
      t.assign(v=t.apply(fmt, axis=1)).pivot(index="model", columns="peak_set", values="v").loc[list(preds)].to_string())
d = diff[diff.metric.isin(["within_type_r", "across_tumor_r"]) & diff.peak_set.isin(["all", "autosomes"])]
print("\npaired differences:\n", d.assign(v=d.apply(lambda r: f"{r['diff']:+.3f} ({r.ci_lo:+.3f} to {r.ci_hi:+.3f})", axis=1), pair=d.model_a + " - " + d.model_b)
      .pivot(index="pair", columns=["metric", "peak_set"], values="v").to_string())

# learned slope against the slope expected under pure dosage
floor = float(Y.min())
expected = (1 - 2.0 ** (floor - Y[te_pk].astype(np.float64))).mean(axis=1)
s = slope.mean(axis=1)
print(f"\nlearned copy-number slope (mean over folds): median {np.median(s):.3f}, 5th to 95th percentile {np.percentile(s, 5):.3f} to {np.percentile(s, 95):.3f}, "
      f"negative at {np.mean(s < 0):.1%} of test peaks")
print(f"expected under pure dosage: median {np.median(expected):.3f} | Pearson r between learned and expected over test peaks: {rowcorr(s[None], expected[None])[0]:.3f} "
      f"| median learned / expected: {np.median(s / expected):.3f}")

# training noise: fold 0 of the main run (seed 0) against other seeds, on fold 0's held-out tumors
runs = {0: D + "fullcn.f0.npy", **{k: D + f"fullcn.f0.s{k}.npy" for k in (1, 2)}}
runs = {k: f for k, f in runs.items() if os.path.exists(f)}
if len(runs) > 1:
    t, a = fold == 0, groups["autosomes"]
    v = {k: float(np.nanmedian(metrics(np.load(f).astype(np.float64)[a], truth[a][:, t], ctype[t], np.zeros(int(t.sum()), int))["within_type_r"])) for k, f in runs.items()}
    print("\nwithin-cancer-type r of fold 0 alone, autosomal test peaks, by seed:", {k: round(x, 4) for k, x in v.items()},
          f"| range {max(v.values()) - min(v.values()):.4f}")
