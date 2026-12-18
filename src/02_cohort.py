# Cohort and matrices: match the ATAC-seq, 450K, and purity samples, assign patient folds, and cut both matrices to
# the cohort. Every later script works on this cohort.
# Run from the repo root: .venv/bin/python src/02_cohort.py   (about 4 minutes, after 01_download.sh)
# Samples are matched on the first 15 barcode characters. Primary tumors (sample type 01) with 450K data are kept.
# Patients are dealt into 5 folds, stratified by cancer type, so a patient's samples never span two folds.
# Reads  data/raw/TCGA_ATAC_peak_Log2Counts_dedup_sample.gz, TCGA_ATAC_identifier_mapping.txt,
#        PANCAN_HumanMethylation450.betaValue_whitelisted.xena.gz, and TCGA_absolute_purity.txt
# Writes data/processed/samples.tsv   one row per tumor: columns of both matrices, patient, cancer type, purity, fold
#        data/processed/meth.parquet  450K beta values, probes x cohort tumors (streamed from the 14 GB matrix)
#        data/processed/atac.parquet  log2 accessibility, peaks x cohort tumors
import gzip
import os
import time

import numpy as np
import pandas as pd

RAW = "data/raw/"
OUT = "data/processed/"
os.makedirs(OUT, exist_ok=True)
t0 = time.time()

# ---------- cohort ----------
with gzip.open(RAW + "TCGA_ATAC_peak_Log2Counts_dedup_sample.gz", "rt") as f:
    atac_cols = f.readline().rstrip("\n").split("\t")[1:]
with gzip.open(RAW + "PANCAN_HumanMethylation450.betaValue_whitelisted.xena.gz", "rt") as f:
    meth_cols = f.readline().rstrip("\n").split("\t")[1:]
print("ATAC columns:", len(atac_cols), "unique:", len(set(atac_cols)), "example:", atac_cols[0])
print("450K columns:", len(meth_cols), "unique:", len(set(meth_cols)), "example:", meth_cols[0])
print("450K barcode lengths:", pd.Series(meth_cols).str.len().value_counts().to_dict())

df = pd.DataFrame({"atac_col": atac_cols})
df["sample15"] = df.atac_col.str[:15]
df["patient12"] = df.atac_col.str[:12]
df["type_code"] = df.atac_col.str[13:15]
print("ATAC sample type codes:", df.type_code.value_counts().to_dict())
print("ATAC unique sample15:", df.sample15.nunique(), "unique patients:", df.patient12.nunique())

# cancer type from the Corces mapping file (bam_prefix starts with the cancer code, e.g. BRCA-, GBMx-)
m = pd.read_csv(RAW + "TCGA_ATAC_identifier_mapping.txt", sep="\t")
m["cancer_type"] = m.bam_prefix.str.split("-").str[0].str.rstrip("x")
m["sample16"] = m.Case_ID.str[:16]
ct = m.groupby("sample16").cancer_type.agg(lambda s: sorted(set(s)))
print("mapping file: samples with >1 cancer type:", int((ct.str.len() > 1).sum()))
df["cancer_type"] = df.atac_col.map(ct.str[0])
print("ATAC columns without cancer type in mapping file:", int(df.cancer_type.isna().sum()))

# 450K: one column per sample15 (report duplicates, keep first in sorted order)
meth = pd.DataFrame({"meth_col": sorted(meth_cols)})
meth["sample15"] = meth.meth_col.str[:15]
print("450K sample15 with >1 column:", int(meth.sample15.duplicated().sum()))
meth = meth.drop_duplicates("sample15")
df = df.merge(meth, on="sample15", how="left")

pur = pd.read_csv(RAW + "TCGA_absolute_purity.txt", sep="\t")[["array", "purity"]]
print("purity rows:", len(pur), "duplicated array ids:", int(pur.array.duplicated().sum()))
pur = pur.drop_duplicates("array").rename(columns={"array": "sample15"})
df = df.merge(pur, on="sample15", how="left")

# where samples drop out
print("\n--- dropout ---")
print("ATAC columns:", len(df))
is01 = df.type_code == "01"
print("not primary tumor (type != 01):", int((~is01).sum()), df[~is01].atac_col.tolist())
print("primary tumor:", int(is01.sum()))
has_meth = df.meth_col.notna()
print("primary tumor without 450K:", int((is01 & ~has_meth).sum()))
print("  by cancer type:", df[is01 & ~has_meth].cancer_type.value_counts().to_dict())
print("  of those, patient has 450K under another sample15:",
      int(df[is01 & ~has_meth].patient12.isin(pd.Series(meth_cols).str[:12]).sum()))
print("primary tumor with 450K:", int((is01 & has_meth).sum()))

c = df[is01 & has_meth].copy()
print("duplicated sample15 in cohort (e.g. 01A and 01B):", int(c.sample15.duplicated().sum()))
print("cohort samples:", len(c), "patients:", c.patient12.nunique())
print("with purity:", int(c.purity.notna().sum()), "missing purity:", int(c.purity.isna().sum()))

# 5 folds by patient, stratified by cancer type: shuffle patients within each type, deal round-robin
rng = np.random.default_rng(0)
pat = c.drop_duplicates("patient12")[["patient12", "cancer_type"]]
fold = {}
i = 0
for t in sorted(pat.cancer_type.unique()):
    for p in rng.permutation(pat.patient12[pat.cancer_type == t].values):
        fold[p] = i % 5
        i += 1
c["fold"] = c.patient12.map(fold)

c = c[["atac_col", "meth_col", "sample15", "patient12", "cancer_type", "purity", "fold"]]
c.to_csv(OUT + "samples.tsv", sep="\t", index=False, na_rep="NaN")
print("\nsamples per cancer type:\n", c.cancer_type.value_counts().sort_index().to_string())
print("\nsamples per fold:", c.fold.value_counts().sort_index().to_dict())
print("cancer type x fold:\n", pd.crosstab(c.cancer_type, c.fold).to_string())

# ---------- methylation: chunked read of only the cohort columns ----------
s = pd.read_csv(OUT + "samples.tsv", sep="\t")

meth_file = RAW + "PANCAN_HumanMethylation450.betaValue_whitelisted.xena.gz"
# 25 sample barcodes appear twice in the header (2 of them in the cohort); select by position, first occurrence
header = list(pd.read_csv(meth_file, sep="\t", nrows=0).columns)
pos = [header.index(c) for c in s.meth_col]
chunks = []
n_rows = 0
for ch in pd.read_csv(meth_file, sep="\t", header=None, skiprows=1, usecols=[0] + pos, index_col=0,
                      dtype={i: "float32" for i in pos}, chunksize=20000):
    ch = ch[pos]
    ch.columns = list(s.meth_col)
    chunks.append(ch)
    n_rows += len(ch)
    print("meth rows read:", n_rows, f"{time.time() - t0:.0f}s", flush=True)
meth = pd.concat(chunks)
meth.index.name = "probe"
del chunks
print("meth shape (probes x samples):", meth.shape, "unique probe ids:", meth.index.nunique())
nan = meth.isna().values
print("overall NaN fraction:", nan.mean())
row_nan = nan.mean(axis=1)
col_nan = nan.mean(axis=0)
print("probes all-NaN:", int((row_nan == 1).sum()), " probes with any NaN:", int((row_nan > 0).sum()),
      " probes with >20% NaN:", int((row_nan > 0.2).sum()))
print("per-probe NaN fraction: median %.4f mean %.4f max %.4f" % (np.median(row_nan), row_nan.mean(), row_nan.max()))
print("per-sample NaN fraction: min %.4f median %.4f max %.4f" % (col_nan.min(), np.median(col_nan), col_nan.max()))
v = meth.values
print("beta min/median/max:", np.nanmin(v), np.nanmedian(v), np.nanmax(v))
meth.reset_index().to_parquet(OUT + "meth.parquet", index=False)
print("wrote meth.parquet", f"{time.time() - t0:.0f}s", flush=True)
del meth, nan, v

# ---------- ATAC restricted to cohort samples ----------
atac_file = RAW + "TCGA_ATAC_peak_Log2Counts_dedup_sample.gz"
atac = pd.read_csv(atac_file, sep="\t", usecols=["sample"] + list(s.atac_col), index_col=0,
                   dtype={c: "float32" for c in s.atac_col})[s.atac_col]
atac.index.name = "peak"
print("atac shape (peaks x samples):", atac.shape, "NaN count:", int(atac.isna().values.sum()))
atac.to_parquet(OUT + "atac.parquet")
print("wrote atac.parquet", f"{time.time() - t0:.0f}s")
