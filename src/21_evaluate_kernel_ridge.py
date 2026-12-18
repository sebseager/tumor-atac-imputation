# Scores of the kernel ridge models (20_kernel_ridge.py) next to the models they extend.
# Run from repo root: .venv/bin/python src/21_evaluate_kernel_ridge.py [fold|type_fold]   (about 10 minutes)
#
# Same test peaks, tumor groups, metrics, and bootstrap resamples as 13_evaluate.py (common.boot_weights with its
# default seed), so every number is comparable with results_{split}.tsv and the differences are paired.
# Models: Km, Kmcn, Kmr, Kmrcn (20_kernel_ridge.py), the per-peak ridges M1, M1pc, M1pccn, and M1acc
# (08_linear_baselines.py), the networks full and fullcn (11_train_network.py, 12_network_copy_number.py), and local
# copy number scored as if it were a prediction (CN).
# For held-out patients the within-cancer-type r is also given on tumor groups of at least 4 and at least 5 tumors
# (the rescoring of 15_checks.py, section 4).
# Reads data/processed/preds/{split}/. Writes data/processed/results_kernel_{split}.tsv (scores),
# results_kernel_{split}_diff.tsv (paired differences), and, for held-out patients, results_kernel_large_groups.tsv
import sys

import numpy as np
import pandas as pd

from common import BINS, P, boot_across_tumor, boot_median, boot_weights, cells_of, interval, load, load_preds, metrics

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "fold"
D = P + "preds/" + SPLIT + "/"
MODELS = ["Km", "Kmcn", "Kmr", "Kmrcn", "M1", "M1pc", "M1pccn", "M1acc", "full", "fullcn"]
PAIRS = [("Km", "M1pc"), ("Km", "M1"), ("Kmcn", "M1pccn"), ("Kmr", "Km"), ("Kmrcn", "Kmcn"), ("Kmrcn", "M1pccn"), ("Kmr", "M1pc"), ("Km", "full"), ("Kmcn", "fullcn"),
         ("Kmcn", "CN"), ("Km", "CN"), ("Kmr", "CN"), ("Kmcn", "Km"), ("Kmrcn", "Kmr"), ("Km", "M1acc"), ("Kmr", "M1acc")]
R = ["across_peak_r", "across_peak_meansub_r", "across_tumor_r", "within_type_r", "within_type_r2", "within_type_cn_r"]

samples, peaks, Y, B, idx, offset, dist = load()
ctype, fold = samples.cancer_type.to_numpy(dtype=str), samples[SPLIT].to_numpy()
te_pk = np.load(D + "te_pk.npy")
truth = np.load(D + "truth.npy").astype(np.float64)
pk = peaks.iloc[te_pk]
preds = load_preds(D, fold, MODELS)
assert all(m in preds for m in MODELS[:4]), "run 20_kernel_ridge.py first"
cn = np.load(P + "arrays/cn.npy", mmap_mode="r")[te_pk].astype(np.float64)
for j in np.where(np.isnan(cn).all(axis=0))[0]:  # as in 13_evaluate.py: a tumor with no copy-number file gets its cancer type's mean
    cn[:, j] = np.nanmean(cn[:, ctype == ctype[j]], axis=1)
preds = {"CN": cn, **preds}
print("split", SPLIT, "| test peaks", len(te_pk), "| models:", list(preds))

chrom = pk.chrom.to_numpy()
groups = {"all": np.ones(len(pk), bool), "autosomes": chrom != "chrX", "promoter": pk.promoter.to_numpy(), "distal": ~pk.promoter.to_numpy()}
for b in BINS:
    groups["autosomes, " + b] = (pk.bin == b).to_numpy() & groups["autosomes"]
UNDEFINED = {"CN": ["across_peak", "within_type_cn", "within_type_r2"]}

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
res.to_csv(P + f"results_kernel_{SPLIT}.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.4f")
rows = [(g, a, b, k, (d := boot[g, a, k] - boot[g, b, k])[0], *interval(d)) for g in groups for a, b in PAIRS if a in preds and b in preds for k in R]
diff = pd.DataFrame(rows, columns=["peak_set", "model_a", "model_b", "metric", "diff", "ci_lo", "ci_hi"])
diff.to_csv(P + f"results_kernel_{SPLIT}_diff.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.4f")

pd.set_option("display.width", 280)
fmt = lambda r: "NaN" if np.isnan(r["median"]) else f"{r['median']:.3f} ({r.ci_lo:.3f} to {r.ci_hi:.3f})"
for g in ["all", "autosomes"]:
    t = res[res.peak_set == g]
    print(f"\n{g} test peaks (n={int(groups[g].sum())}):\n", t.assign(v=t.apply(fmt, axis=1)).pivot(index="model", columns="metric", values="v").loc[list(preds), R].to_string())
t = res[res.peak_set.str.startswith("autosomes") & (res.metric == "within_type_r")]
print("\nwithin-cancer-type r by distance to the nearest probe (autosomes):\n",
      t.assign(v=t.apply(fmt, axis=1)).pivot(index="model", columns="peak_set", values="v").loc[list(preds)].to_string())
d = diff[diff.metric.isin(["within_type_r", "within_type_r2"]) & (diff.peak_set == "autosomes")]
print("\npaired differences, autosomal test peaks:\n", d.assign(v=d.apply(lambda r: f"{r['diff']:+.3f} ({r.ci_lo:+.3f} to {r.ci_hi:+.3f})", axis=1), pair=d.model_a + " - " + d.model_b)
      .pivot(index="pair", columns="metric", values="v").to_string())

# larger groups: within-cancer-type r on cancer type x fold groups of at least 4 and at least 5 tumors (held-out patients)
if SPLIT == "fold":
    sets = {g: groups[g] for g in ["all", "autosomes", "autosomes, inside peak"]}
    rows = []
    for min_size in [2, 4, 5]:
        cells = [g for g in cells_of(ctype, fold) if len(g) >= min_size]
        keep = np.sort(np.concatenate(cells))
        Wk = boot_weights(ctype[keep], fold[keep])
        b = {m: boot_across_tumor(p[:, keep], truth[:, keep], ctype[keep], fold[keep], Wk, sets)["within_type_r"] for m, p in preds.items()}
        size = (min_size, len(cells), len(keep), len(set(ctype[keep])))
        for g in sets:
            rows += [(*size, g, m, "", b[m][g][0], *interval(b[m][g])) for m in preds]
            rows += [(*size, g, a, c, (dd := b[a][g] - b[c][g])[0], *interval(dd)) for a, c in PAIRS if a in preds and c in preds]
    big = pd.DataFrame(rows, columns=["min_group_size", "groups", "tumors", "cancer_types", "peak_set", "model", "minus_model", "within_type_r", "ci_lo", "ci_hi"])
    big.to_csv(P + "results_kernel_large_groups.tsv", sep="\t", index=False, float_format="%.4f")
    t = big[(big.minus_model == "") & (big.peak_set == "autosomes")]
    t = t.assign(v=t.apply(lambda r: f"{r.within_type_r:.3f} ({r.ci_lo:.3f} to {r.ci_hi:.3f})", axis=1), col=t.apply(lambda r: f"groups >= {r.min_group_size} (n = {r.groups})", axis=1))
    print("\nwithin-cancer-type r by minimum group size, autosomal test peaks:\n", t.pivot(index="model", columns="col", values="v").loc[list(preds)].to_string())
