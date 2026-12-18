# Noise ceiling from technical replicates: how well could any prediction score, given assay noise in the target?
# Run from repo root: .venv/bin/python src/19_replicate_ceiling.py
# Reads data/raw/replicates/TCGA-ATAC_PanCan_Log2Norm_Counts.rds (01_download.sh): normalized insertion counts in the
# pan-cancer peak set with one column per technical replicate, from the GDC publication page of Corces et al. 2018.
# The text version on the same page is cut off at 3.1 GB (214,229 of 562,709 peaks), so the RDS file is read with pyreadr.
#
# Technical replicates are separate ATAC reactions on nuclei from the same piece of tissue. So this ceiling covers
# assay noise only. It does not cover which part of the tumor was sampled, and the methylation array, RNA-seq, and
# the copy-number array were run on a different tissue portion (30_tissue_portions.py). It is a loose (too high) ceiling.
#   check    Does the mean of a tumor's replicates reproduce the merged matrix that the models predict?
#   ceiling  Tumors with exactly two replicates. r12 = per-peak r across tumors between replicate 1 and replicate 2,
#            centered within the same cancer type x fold groups as the models. The merged value averages two
#            replicates, so its reliability is 2 r12 / (1 + r12) (Spearman-Brown). A perfect prediction of the
#            noise-free signal would reach r = sqrt(reliability) and R^2 = reliability against the merged value.
# Writes data/processed/arrays/atac_reps_test.npz (replicate-level values of the test peaks, cached) and
#        data/processed/replicate_ceiling.tsv
import os

import numpy as np
import pandas as pd
import pyreadr

from common import BINS, P, boot_across_tumor, boot_weights, interval, load, rowcorr

RAW = "data/raw/replicates/TCGA-ATAC_PanCan_Log2Norm_Counts.rds"
CACHE = P + "arrays/atac_reps_test.npz"
samples, peaks, Y, B, idx, offset, dist = load()
te_pk = np.load(P + "preds/fold/te_pk.npy")
pk = peaks.iloc[te_pk]

if not os.path.exists(CACHE):
    d = pyreadr.read_r(RAW)[None]  # 562,709 peaks x (7 annotation columns + 796 replicates)
    assert (d.name.to_numpy() == peaks.name.to_numpy()).all()
    np.savez(CACHE, reps=d.iloc[te_pk, 7:].to_numpy(dtype=np.float32), libraries=np.array(d.columns[7:], dtype=str), te_pk=te_pk)
    del d
z = np.load(CACHE)
reps, libs = z["reps"].astype(np.float64), z["libraries"]
assert np.array_equal(z["te_pk"], te_pk)

# library -> tumor, through the identifier mapping (bam_prefix is the library name with hyphens)
idmap = pd.read_csv("data/raw/TCGA_ATAC_identifier_mapping.txt", sep="\t")
tumor_of = dict(zip(idmap.bam_prefix.str.replace("-", "_"), idmap.Case_ID.str[:16]))
lib_tumor = np.array([tumor_of[l] for l in libs])
cols_of = [np.where(lib_tumor == a)[0] for a in samples.atac_col]
n_rep = np.array([len(c) for c in cols_of])
print("libraries:", len(libs), "| cohort tumors by number of replicates:", dict(zip(*np.unique(n_rep, return_counts=True))))

# ---------- check: averaged replicates vs. the merged matrix ----------
truth = Y[te_pk].astype(np.float64)
avg = np.column_stack([reps[:, c].mean(axis=1) for c in cols_of])
r = rowcorr(avg, truth)
print("mean of replicates vs. merged matrix, per test peak across the 332 tumors: median r %.4f (5th percentile %.4f) | mean abs difference %.3f, mean difference %+.3f (truth sd %.2f)"
      % (np.nanmedian(r), np.nanpercentile(r, 5), np.abs(avg - truth).mean(), (avg - truth).mean(), truth.std()))
one = n_rep == 1
print("tumors with one replicate (replicate should equal the merged value): median r %.4f, mean abs difference %.3f"
      % (np.nanmedian(rowcorr(avg[:, one], truth[:, one])), np.abs(avg[:, one] - truth[:, one]).mean()))

# ---------- ceiling ----------
two = np.where(n_rep == 2)[0]
R1, R2 = np.column_stack([reps[:, cols_of[j][0]] for j in two]), np.column_stack([reps[:, cols_of[j][1]] for j in two])
chrom = pk.chrom.to_numpy()
auto = chrom != "chrX"
masks = {"all": np.ones(len(pk), bool), "autosomes": auto, "chr14": chrom == "chr14", "chr19": chrom == "chr19", "other autosomes": auto & ~np.isin(chrom, ["chr14", "chr19"]),
         "promoter": pk.promoter.to_numpy(), "distal": ~pk.promoter.to_numpy(), **{"autosomes, " + b: auto & (pk.bin == b).to_numpy() for b in BINS}}
ctype = samples.cancer_type.to_numpy(dtype=str)[two]
rows = []
for split in ["fold", "type_fold"]:
    fold = samples[split].to_numpy()[two]
    bt = boot_across_tumor(R1, R2, ctype, fold, boot_weights(ctype, fold), masks)
    for key, label in [("within_type_r", "within type"), ("across_tumor_r", "across all tumors")]:
        for g in masks:
            r12 = bt[key][g]
            rel = 2 * r12 / (1 + r12)
            rows.append((split, label, g, int(masks[g].sum()), r12[0], *interval(r12), rel[0], *interval(rel), np.sqrt(rel[0]), *interval(np.sqrt(rel))))
res = pd.DataFrame(rows, columns=["split", "centering", "peak_set", "n_peaks", "r12", "r12_lo", "r12_hi", "reliability", "reliability_lo", "reliability_hi", "ceiling_r", "ceiling_r_lo", "ceiling_r_hi"])
res.to_csv(P + "replicate_ceiling.tsv", sep="\t", index=False, float_format="%.4f")
pd.set_option("display.width", 250)
print(f"\nceiling from {len(two)} tumors with two technical replicates (medians over peaks, tumor-group bootstrap intervals):")
show = res.assign(r12=res.apply(lambda r: f"{r.r12:.3f} ({r.r12_lo:.3f} to {r.r12_hi:.3f})", axis=1),
                  reliability=res.apply(lambda r: f"{r.reliability:.3f} ({r.reliability_lo:.3f} to {r.reliability_hi:.3f})", axis=1),
                  ceiling_r=res.apply(lambda r: f"{r.ceiling_r:.3f} ({r.ceiling_r_lo:.3f} to {r.ceiling_r_hi:.3f})", axis=1))
print(show[["split", "centering", "peak_set", "n_peaks", "r12", "reliability", "ceiling_r"]].to_string(index=False))
