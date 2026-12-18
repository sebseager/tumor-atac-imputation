# Checks and summaries after 13_evaluate.py, for both splits. Nothing here selects a model.
# Run from the repo root: .venv/bin/python src/15_checks.py   (after run_models.sh has trained and scored both
# splits; run_models.sh runs it as its last step). Reads data/processed/preds/{split}/ and results_{split}_boot.npz.
#
# 1. Tumor groups   Sizes of the cancer type x fold groups that the within-cancer-type score centers on.
# 2. Training noise Is the gap between the full network and the no-probes network larger than what retraining
#    changes? The intervals in 13_evaluate.py treat each trained network as fixed, so they do not include training
#    noise. Three checks, each on held-out tumors x Enformer-test peaks:
#      by fold  The gap in each of the 5 folds, scored on that fold's held-out tumors. Each fold is a separate
#               training run. In the type_fold split the folds also hold different cancer types, so the gap can
#               differ between folds for biological reasons, not only through noise.
#      by seed  The gap on fold 0 for seeds 0, 1, and 2 (run_models.sh trains seeds 1 and 2), and each network's
#               own range over seeds. Fold 0 of the type_fold split is BRCA + PRAD.
#      floor    The "none within 4 kb" rows. Both networks get the same input at those peaks, so the gap there is
#               training noise plus spillover through the shared weights. A real probe effect should be larger
#               where a probe is near ("inside peak", "<1 kb") than at this floor.
#    Gap = median over peaks of r(full) minus median of r(no probes), over peaks where both are defined.
#    Three seeds give a rough range, not an interval.
# 3. Ratios         Ratios between model scores that the paper quotes as percentages. Every ratio uses the median
#    within-cancer-type r on autosomal test peaks and is computed inside every resample of
#    results_{split}_boot.npz, so its interval is paired, like the differences in results_{split}_diff.tsv.
# 4. Larger groups  The within-cancer-type score of the held-out patients split, rescored on the larger cancer
#    type x fold groups only. Most of its groups are pairs or triples (see 1), and a score centered on so few tumors
#    is noisy. Tumors in groups below the minimum size are left out, and the bootstrap resamples the groups that remain.
#    Minimum 4 leaves out exactly the pairs and triples. Minimum 5 is given as well.
# Writes data/processed/checks_groups.tsv, results_noise.tsv, results_ratios.tsv, results_large_groups.tsv
import os

import numpy as np
import pandas as pd

from common import BINS, P, boot_across_tumor, boot_weights, cells_of, interval, load, load_preds, metrics

KEYS = ["within_type_r", "across_tumor_r"]

samples, peaks, Y, B, idx, offset, dist = load()
ctype = samples.cancer_type.to_numpy(dtype=str)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 80)

# ---------- 1. tumor groups ----------
rows = []
for split in ["fold", "type_fold"]:
    n = np.array([len(g) for g in cells_of(ctype, samples[split].to_numpy())])
    scored = n[n >= 2]
    never = sorted(set(ctype) - {ctype[g[0]] for g in cells_of(ctype, samples[split].to_numpy()) if len(g) >= 2})
    rows.append((split, len(n), int((n == 1).sum()), len(scored), int(scored.min()), int(np.median(scored)), int(scored.max()), int((scored <= 3).sum()),
                 int(scored.sum()), ",".join(never)))
groups_tab = pd.DataFrame(rows, columns=["split", "groups", "groups_of_one_dropped", "groups_scored", "min_size", "median_size", "max_size",
                                         "groups_of_2_or_3", "tumors_scored", "cancer_types_never_scored"])
groups_tab.to_csv(P + "checks_groups.tsv", sep="\t", index=False)
print("cancer type x fold groups behind the within-cancer-type score:\n", groups_tab.to_string(index=False))

# ---------- 2. training noise ----------
out = []
for split in ["fold", "type_fold"]:
    D = P + f"preds/{split}/"
    fold = samples[split].to_numpy()
    te_pk = np.load(D + "te_pk.npy")
    truth = np.load(D + "truth.npy").astype(np.float64)
    pk = peaks.iloc[te_pk]
    groups = {"all": np.ones(len(pk), bool), "autosomes": (pk.chrom != "chrX").to_numpy()}
    groups.update({b: (pk.bin == b).to_numpy() for b in BINS})

    def score(model, run, f):
        """Per-peak metric vectors of one trained network (file {model}.{run}.npy) on fold f's held-out tumors."""
        t = fold == f
        pred = np.load(D + f"{model}.{run}.npy").astype(np.float64)
        assert pred.shape == (len(te_pk), t.sum()) and np.isfinite(pred).all(), (split, model, run)
        return metrics(pred, truth[:, t], ctype[t], fold[t])

    seeds = [0] + [s for s in [1, 2] if all(os.path.exists(D + f"{m}.f0.s{s}.npy") for m in ["full", "noprobe"])]
    if len(seeds) < 3:
        print(f"WARNING: seed runs missing for the {split} split, by-seed check uses seeds", seeds)
    runs = [("fold", f, f"f{f}", f) for f in range(5)] + [("seed", s, "f0" + (f".s{s}" if s else ""), 0) for s in seeds]

    rows, cache = [], {}
    for check, unit, run, f in runs:
        if run not in cache:
            cache[run] = score("full", run, f), score("noprobe", run, f)
        a, b = cache[run]
        for g, mask in groups.items():
            for k in KEYS:
                va, vb = a[k][mask], b[k][mask]
                ok = ~np.isnan(va) & ~np.isnan(vb)
                rows.append((split, check, unit, g, k, np.median(va[ok]), np.median(vb[ok]), np.median(va[ok]) - np.median(vb[ok]), int(ok.sum())))
    res = pd.DataFrame(rows, columns=["split", "check", "run", "peak_set", "metric", "full", "noprobe", "gap", "n_peaks"])
    out.append(res)

    for k in KEYS:
        r = res[res.metric == k]
        by_fold = r[r.check == "fold"].pivot(index="peak_set", columns="run", values="gap").loc[list(groups)]
        by_fold.columns = [f"fold {c}" for c in by_fold.columns]
        by_fold["folds with gap > 0"] = (by_fold > 0).sum(axis=1)
        print(f"\n{split} split, {k}: gap (full - no probes) by fold, seed 0\n", by_fold.round(4).to_string())
        s = r[r.check == "seed"]
        by_seed = s.pivot(index="peak_set", columns="run", values="gap").loc[list(groups)]
        by_seed.columns = [f"seed {c}" for c in by_seed.columns]
        for m in ["full", "noprobe"]:  # how far one network moves between seeds
            by_seed[f"{m} range"] = s.groupby("peak_set")[m].agg(lambda v: v.max() - v.min())
        print(f"\n{split} split, {k}: gap by seed on fold 0, and each network's own range over seeds\n", by_seed.round(4).to_string())

pd.concat(out).to_csv(P + "results_noise.tsv", sep="\t", index=False, float_format="%.4f")
print("\nRead the 'none within 4 kb' row as the noise floor (same input to both networks).")

# ---------- 3. ratios ----------
# Lemb, Lsimple, Lopen, Lrna, Lcomp are shared linear models (09_shared_linear.py) on the embedding with methylation
# PCs, on simple peak features, on predicted mean accessibility, with RNA-seq PCs, and with composition scores.
# M1 is the per-peak ridge, M1pc adds methylation PCs, M1qc adds ATAC quality scores, M1pcqc adds both, and M1acc
# adds PCs of the tumor's own accessibility (the reference score from the tumor's own accessibility).
RATIOS = [
    ("simple features / embedding", lambda g: g("Lsimple") / g("Lemb")),
    ("simple features - 0.8 x embedding", lambda g: g("Lsimple") - 0.8 * g("Lemb")),
    ("predicted mean accessibility / embedding", lambda g: g("Lopen") / g("Lemb")),
    ("RNA-seq PCs / methylation PCs, shared linear model", lambda g: g("Lrna") / g("Lemb")),
    ("composition scores / methylation PCs, shared linear model", lambda g: g("Lcomp") / g("Lemb")),
    ("methylation PCs / oracle, in r", lambda g: g("M1pc") / g("M1acc")),
    ("methylation PCs / oracle, in r squared", lambda g: (g("M1pc") / g("M1acc")) ** 2),
    ("gain from methylation PCs / gain from oracle", lambda g: (g("M1pc") - g("M1")) / (g("M1acc") - g("M1"))),
    ("gain from quality scores / gain from oracle", lambda g: (g("M1qc") - g("M1")) / (g("M1acc") - g("M1"))),
    ("gain from PCs and quality together / sum of the two gains", lambda g: (g("M1pcqc") - g("M1")) / (g("M1pc") + g("M1qc") - 2 * g("M1"))),
]
rows = []
for split in ["fold", "type_fold"]:
    z = np.load(P + f"results_{split}_boot.npz")
    g = lambda m: z[f"autosomes|{m}|within_type_r"].astype(np.float64)
    for name, f in RATIOS:
        v = f(g)
        rows.append((split, name, v[0], *interval(v)))
res = pd.DataFrame(rows, columns=["split", "ratio", "value", "ci_lo", "ci_hi"])
res.to_csv(P + "results_ratios.tsv", sep="\t", index=False, float_format="%.4f")
print("\nratios of within-cancer-type r on autosomal test peaks:\n", res.round(3).to_string(index=False))

# ---------- 4. larger groups ----------
MODELS = ["M1", "M1pc", "M1pccn", "M1acc", "Lemb", "noseq", "noprobe", "nopc", "full", "fullcn"]  # codes as in 13_evaluate.py; fullcn from 12_network_copy_number.py
PAIRS = [("full", "noprobe"), ("full", "Lemb"), ("M1pc", "full"), ("M1pc", "M1"), ("CN", "full"), ("fullcn", "full"), ("fullcn", "CN")]
D = P + "preds/fold/"
fold = samples["fold"].to_numpy()
te_pk = np.load(D + "te_pk.npy")
truth = np.load(D + "truth.npy").astype(np.float64)
pk = peaks.iloc[te_pk]
auto = (pk.chrom != "chrX").to_numpy()
groups = {"all": np.ones(len(pk), bool), "autosomes": auto}
groups.update({"autosomes, " + b: auto & (pk.bin == b).to_numpy() for b in BINS})
cn = np.load(P + "arrays/cn.npy", mmap_mode="r")[te_pk].astype(np.float64)  # local copy number, scored as in 13_evaluate.py
for j in np.where(np.isnan(cn).all(axis=0))[0]:
    cn[:, j] = np.nanmean(cn[:, ctype == ctype[j]], axis=1)
preds = {"CN": cn, **load_preds(D, fold, MODELS)}
rows = []
for min_size in [2, 4, 5]:
    cells = [g for g in cells_of(ctype, fold) if len(g) >= min_size]
    keep = np.sort(np.concatenate(cells))
    W = boot_weights(ctype[keep], fold[keep])
    boot = {m: boot_across_tumor(p[:, keep], truth[:, keep], ctype[keep], fold[keep], W, groups)["within_type_r"] for m, p in preds.items()}
    size = (min_size, len(cells), len(keep), len(set(ctype[keep])))
    for g in groups:
        rows += [(*size, g, m, "", boot[m][g][0], *interval(boot[m][g])) for m in preds]
        rows += [(*size, g, a, b, (d := boot[a][g] - boot[b][g])[0], *interval(d)) for a, b in PAIRS]
res = pd.DataFrame(rows, columns=["min_group_size", "groups", "tumors", "cancer_types", "peak_set", "model", "minus_model", "within_type_r", "ci_lo", "ci_hi"])
res.to_csv(P + "results_large_groups.tsv", sep="\t", index=False, float_format="%.4f")
t = res[(res.minus_model == "") & res.peak_set.isin(["autosomes", "autosomes, inside peak"])]
t = t.assign(v=t.apply(lambda r: f"{r.within_type_r:.3f} ({r.ci_lo:.3f} to {r.ci_hi:.3f})", axis=1),
             col=t.apply(lambda r: f"{r.peak_set}, groups >= {r.min_group_size} (n = {r.groups})", axis=1))
print("\nheld-out patients, within-cancer-type r by minimum group size:\n", t.pivot(index="model", columns="col", values="v").loc[list(preds)].to_string())
