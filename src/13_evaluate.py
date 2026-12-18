# Metrics for every model with out-of-fold predictions on the Enformer-test peaks. Figures are drawn by 43_figures.py.
# Run from the repo root: .venv/bin/python src/13_evaluate.py [fold|type_fold]   (normally run by run_models.sh)
# Reads data/processed/preds/{split}/ (08_linear_baselines.py, 09_shared_linear.py, 11_train_network.py) and
# arrays/cn.npy. Models with no prediction file are skipped. Writes
#   data/processed/results_{split}.tsv        median and 95% bootstrap interval of each metric, per model and peak group
#   data/processed/results_{split}_diff.tsv   paired differences between models
#   data/processed/results_{split}_boot.npz   the resampled medians behind the intervals of the r metrics, keyed
#                                             "peak set|model|metric" (first value = the data as observed), so any
#                                             other paired contrast can be computed later (15_checks.py, 43_figures.py)
# "CN" is not a model: it is the local copy number of each peak (06_copy_number_arrays.py), scored as if it were a
# prediction, to show how much of the variation between tumors follows copy number. within_type_cn_r is each
# model's within-type r as a partial correlation given local copy number.
# Metric definitions are in common.metrics. Intervals resample cancer type x fold groups of held-out tumors
# (common.boot_weights), with one set of resamples for every model, metric, and peak set, so differences are paired.
# Peaks are treated as fixed. For the across-peak metrics each tumor's value is kept as computed and only the
# median over tumors is resampled. Intervals do not include training noise (one seed, see 15_checks.py).
import os
import sys

import numpy as np
import pandas as pd

from common import BINS, P, boot_across_tumor, boot_median, boot_weights, interval, load, load_preds, metrics

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "fold"
D = P + "preds/" + SPLIT + "/"
TAG = SPLIT
if not os.path.exists(D + "M2.npy"):  # development: predictions from a partial extraction
    D, TAG = P + "preds_partial/" + SPLIT + "/", SPLIT + "_partial"
    print("WARNING: using PARTIAL predictions in", D)

LABELS = {"CN": "local copy number (not a model)", "M0": "cancer-type mean (per peak)", "M1": "methylation ridge (per peak)",
          "M1pc": "methylation ridge + PCs (per peak)", "M1pccn": "methylation ridge + PCs + copy number (per peak)",
          "M1qc": "methylation ridge + ATAC quality scores (per peak)", "M1pcqc": "methylation ridge + PCs + ATAC quality scores (per peak)", "M1acc": "methylation ridge + accessibility PCs (per peak, oracle)",
          "M2": "sequence only (ridge)", "M3": "sequence + cancer type (ridge)",
          "Lemb": "shared linear: embedding x tumor covariates", "Lsimple": "shared linear: GC, CpG, promoter x covariates",
          "Lopen": "shared linear: predicted mean level x covariates", "Lobs": "shared linear: observed mean level x covariates",
          "Ltype": "shared linear: embedding x cancer type and purity", "Lemb5": "shared linear, 5 PCs", "Lemb10": "shared linear, 10 PCs",
          "Lemb50": "shared linear, 50 PCs", "Lemb100": "shared linear, 100 PCs", "Lemb200": "shared linear, 200 PCs",
          "Lrna": "shared linear, 20 RNA-seq PCs in place of the methylation PCs",
          "Lcomp": "shared linear, immune and stromal scores in place of the methylation PCs",
          "Lperm": "shared linear, wrong training peaks (control)",
          "noseq": "network, no sequence", "noprobe": "network, no probes", "nopc": "network, no methylation PCs", "full": "network, all inputs",
          "fullseen": "network, all inputs, test peaks among the training peaks"}
R = ["across_peak_r", "across_peak_meansub_r", "across_tumor_r", "within_type_r"]
R_ALL = R + ["across_peak_foldc_r", "across_tumor_foldc_r", "within_type_cn_r"]
# Metrics with no variation in the prediction by construction. M2 predicts one value per peak (it differs between
# folds only through the training mean). M0 and M3 predict one value per cancer type and fold.
# Copy number is not a prediction of the level, so only its correlations across tumors mean anything.
UNDEFINED = {"M2": ["across_peak_meansub", "across_peak_foldc", "across_tumor", "within_type"], "M0": ["within_type"], "M3": ["within_type"],
             "CN": ["across_peak", "across_tumor_r2", "across_tumor_foldc_r2", "within_type_r2", "within_type_cn"]}
PAIRS = [("full", "noprobe"), ("full", "nopc"), ("full", "noseq"), ("noprobe", "M3"), ("full", "M1"), ("full", "M0"),
         ("fullseen", "full"), ("fullseen", "M1"), ("fullseen", "M1pc"),
         ("full", "M1pc"), ("M1pc", "M1"), ("M1pccn", "M1pc"), ("CN", "full"), ("CN", "M1pc"),
         ("Lemb", "noprobe"), ("Lemb", "full"), ("Lemb", "M1pc"), ("Lsimple", "Lemb"), ("Lopen", "Lemb"), ("Lobs", "Lemb"), ("Ltype", "Lemb"),
         ("Lemb50", "Lemb"), ("Lrna", "Lemb"), ("Lcomp", "Lemb"), ("M1qc", "M1"), ("M1acc", "M1"), ("M1acc", "M1pc"), ("M1acc", "M1qc"), ("M1pcqc", "M1pc"), ("M1pcqc", "M1qc")]

samples, peaks, Y, B, idx, offset, dist = load()
ctype, fold = samples.cancer_type.to_numpy(dtype=str), samples[SPLIT].to_numpy()
te_pk = np.load(D + "te_pk.npy")
truth = np.load(D + "truth.npy").astype(np.float64)
pk = peaks.iloc[te_pk]

preds = load_preds(D, fold, LABELS)
# local copy number of the test peaks. A tumor with no copy-number file gets its cancer type's mean.
cn = np.load(P + "arrays/cn.npy", mmap_mode="r")[te_pk].astype(np.float64)
for j in np.where(np.isnan(cn).all(axis=0))[0]:
    cn[:, j] = np.nanmean(cn[:, ctype == ctype[j]], axis=1)
preds = {"CN": cn, **preds}
assert all(p.shape == truth.shape for p in preds.values())
print("split", SPLIT, "| test peaks", len(te_pk), "| models:", list(preds))

# The sequence models and the network are fit on autosomal peaks only (Enformer has no training intervals on chrX),
# and on chrX methylation differences between tumors of one cancer type mostly follow sex. So chrX is also reported apart.
# chr14 and chr19 hold 60% of the test peaks, so they and the other autosomes are reported apart as well.
chrom = pk.chrom.to_numpy()
groups = {"all": np.ones(len(pk), bool), "promoter": pk.promoter.to_numpy(), "distal": ~pk.promoter.to_numpy(),
          "autosomes": chrom != "chrX", "chrX": chrom == "chrX", "chr14": chrom == "chr14", "chr19": chrom == "chr19",
          "other autosomes": ~np.isin(chrom, ["chrX", "chr14", "chr19"])}
for b in BINS:
    groups[b] = (pk.bin == b).to_numpy()
    groups["distal, " + b] = groups[b] & groups["distal"]
    groups["autosomes, " + b] = groups[b] & groups["autosomes"]
for c in ["chr14", "chr19", "other autosomes"]:
    groups[c + ", " + BINS[3]] = groups[BINS[3]] & groups[c]

W = boot_weights(ctype, fold)
rows, boot = [], {}
for m, pred in preds.items():
    bt = boot_across_tumor(pred, truth, ctype, fold, W, groups, z=cn)
    for g, mask in groups.items():
        for k, v in metrics(pred[mask], truth[mask], ctype, fold, z=cn[mask]).items():
            if any(k.startswith(u) for u in UNDEFINED.get(m, [])):
                boot[g, m, k] = np.full(W.shape[1], np.nan)
            else:
                boot[g, m, k] = bt[k][g] if k in bt else boot_median(v, W)
                # column 0 of the resamples is the data as observed and must reproduce the plain median
                assert np.isclose(boot[g, m, k][0], np.nanmedian(v), atol=1e-9, equal_nan=True), (g, m, k, boot[g, m, k][0], np.nanmedian(v))
            rows.append((g, m, k, boot[g, m, k][0], *interval(boot[g, m, k]), int(mask.sum())))
    print("scored", m, flush=True)
res = pd.DataFrame(rows, columns=["peak_set", "model", "metric", "median", "ci_lo", "ci_hi", "n_peaks"])
res.to_csv(P + f"results_{TAG}.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.4f")

# difference of medians, each over the units where that model is defined (all units, for every metric not in UNDEFINED)
rows = [(g, a, b, k, (d := boot[g, a, k] - boot[g, b, k])[0], *interval(d))
        for g in groups for a, b in PAIRS if a in preds and b in preds for k in R_ALL]
diff = pd.DataFrame(rows, columns=["peak_set", "model_a", "model_b", "metric", "diff", "ci_lo", "ci_hi"])
diff.to_csv(P + f"results_{TAG}_diff.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.4f")
np.savez_compressed(P + f"results_{TAG}_boot.npz", **{"|".join(k): v.astype(np.float32) for k, v in boot.items() if k[2] in R_ALL + ["within_type_r2"]})

pd.set_option("display.width", 250)
for g in ["all", "autosomes", "chrX", "chr14", "chr19", "other autosomes", "promoter", "distal"]:
    t = res[res.peak_set == g].pivot(index="model", columns="metric", values="median").loc[list(preds)]
    print(f"\n{g} test peaks (n={int(groups[g].sum())}), median r:\n", t[R_ALL].round(3).to_string())
    print("median R^2:\n", t[[k + "2" for k in R_ALL if k + "2" in t]].round(3).to_string())
has_wt = [m for m in preds if "within_type" not in UNDEFINED.get(m, [])]
fmt = lambda r: f"{r['median']:.3f} ({r.ci_lo:.3f} to {r.ci_hi:.3f})"
for prefix, label in [("", "all test peaks"), ("autosomes, ", "autosomes only")]:
    sets = [prefix + b for b in BINS]
    t = res[res.peak_set.isin(sets) & (res.metric == "within_type_r")]
    t = t.assign(v=t.apply(fmt, axis=1)).pivot(index="model", columns="peak_set", values="v")
    print(f"\nwithin-cancer-type r by distance to the nearest probe, {label} (n = {[int(groups[g].sum()) for g in sets]}):\n",
          t.loc[has_wt, sets].to_string())
sets = ["autosomes", "chr14", "chr19", "other autosomes"] + [c + ", " + BINS[3] for c in ["autosomes", "chr14", "chr19", "other autosomes"]]
for k, label in [("within_type_r", "within-cancer-type r"), ("within_type_cn_r", "within-cancer-type r given local copy number (partial correlation)")]:
    t = res[res.peak_set.isin(sets) & (res.metric == k)]
    t = t.assign(v=t.apply(fmt, axis=1)).pivot(index="model", columns="peak_set", values="v")
    print(f"\n{label} by chromosome (n = %s):\n" % [int(groups[g].sum()) for g in sets], t.loc[[m for m in has_wt if k == "within_type_r" or m != "CN"], sets].to_string())
d = diff[(diff.metric == "within_type_r") & diff.peak_set.isin(["all", "autosomes"] + sets + BINS)]
d = d.assign(v=d.apply(lambda r: f"{r['diff']:+.3f} ({r.ci_lo:+.3f} to {r.ci_hi:+.3f})", axis=1), pair=d.model_a + " - " + d.model_b)
print("\npaired differences in within-cancer-type r:\n", d.pivot(index="pair", columns="peak_set", values="v").to_string())
