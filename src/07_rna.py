# RNA-seq of the cohort tumors, and the gene at each promoter peak. The expression matrix is an input of the RNA-seq
# models and kernels; the peak-gene table links a promoter peak to the expression of its own gene.
# Run from the repo root: .venv/bin/python src/07_rna.py   (about 2 minutes, after 04_enformer_embeddings.py has written peaks.tsv)
# Reads  data/processed/samples.tsv, data/processed/enformer/peaks.tsv,
#        data/raw/rnaseq/EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv (PanCanAtlas batch-corrected matrix,
#        genes x 11,069 aliquots, normalized RSEM) and data/raw/genes/ncbiRefSeqCurated.txt.gz (UCSC hg38 table)
# Writes data/processed/rna.parquet      genes (symbol) x tumors, log2(x + 1), columns = sample15 in samples.tsv order.
#                                        A tumor with no RNA-seq is an all-NaN column. Negative values (from the
#                                        batch correction) are set to zero before the log. Genes with no symbol
#                                        ("?") are dropped.
#        data/processed/peak_genes.tsv   for every peak, the nearest transcription start site (TSS) of a usable gene
#                                        (symbol in the RNA table, nonzero variance over the tumors with RNA-seq):
#                                        gene, gene row in rna.parquet, distance from the peak midpoint, and
#                                        qualifies = promoter annotation and distance <= 1000 bp.
import numpy as np
import pandas as pd

P = "data/processed/"

# ---------- expression of the cohort tumors ----------
RAW = "data/raw/rnaseq/EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv"
samples = pd.read_csv("data/processed/samples.tsv", sep="\t")
header = pd.read_csv(RAW, sep="\t", nrows=0).columns
first = {}
for c in header[1:]:  # one aliquot per tumor: the first in file order
    first.setdefault(c[:15], c)
cols = [first[s] for s in samples.sample15 if s in first]
print("aliquots in file:", len(header) - 1, "| cohort tumors with RNA-seq:", len(cols), "of", len(samples))
print("cohort tumors with more than one aliquot:", sum(sum(c[:15] == s for c in header[1:]) > 1 for s in samples.sample15))
df = pd.read_csv(RAW, sep="\t", usecols=[header[0]] + cols, index_col=0)
df.columns = [c[:15] for c in df.columns]
sym = df.index.str.split("|").str[0]
df = df[sym != "?"]
df.index = sym[sym != "?"]
df = df[~df.index.duplicated()]
out = np.log2(df.clip(lower=0) + 1).reindex(columns=samples.sample15).astype(np.float32)
out.index.name = "gene"
print("genes:", len(out), "| NaN share among tumors with data: %.4f" % out.loc[:, out.notna().any()].isna().mean().mean())
print("missing tumors:", list(out.columns[out.isna().all()]))
print(out.loc[["MKI67", "PTPRC", "COL1A1", "PCNA"]].T.describe().round(2).to_string())
out.to_parquet(P + "rna.parquet")

# ---------- nearest TSS of each peak ----------
cols = ["bin", "name", "chrom", "strand", "txStart", "txEnd", "cdsStart", "cdsEnd", "exonCount", "exonStarts", "exonEnds",
        "score", "name2", "cdsStartStat", "cdsEndStat", "exonFrames"]
g = pd.read_csv("data/raw/genes/ncbiRefSeqCurated.txt.gz", sep="\t", names=cols, usecols=["chrom", "strand", "txStart", "txEnd", "name2"])
g["tss"] = np.where(g.strand == "+", g.txStart, g.txEnd - 1)  # 0-based TSS base
print("transcripts:", len(g), "| symbols:", g.name2.nunique())

rna = out
R = rna.to_numpy(np.float64)
has = ~np.isnan(R).all(axis=0)
var = np.nanvar(R[:, has], axis=1)
row = pd.Series(np.arange(len(rna)), index=rna.index)
in_rna = g.name2.isin(rna.index)
print("symbols in RNA table:", g.name2[in_rna].nunique(), "of", g.name2.nunique())
usable = in_rna & g.name2.map(lambda s: var[row[s]] > 0 if s in row.index else False)
print("symbols in RNA table with nonzero variance over the 321 tumors:", g.name2[usable].nunique())
t = g[usable].drop_duplicates(["chrom", "tss", "name2"])

peaks = pd.read_csv(P + "enformer/peaks.tsv", sep="\t")
mid = (peaks.start + peaks.end) // 2  # 501 bp peaks, so the center base
gene, gdist = np.full(len(peaks), "", object), np.full(len(peaks), np.inf)
for c, sub in t.groupby("chrom"):
    sub = sub.sort_values("tss")
    pos, names = sub.tss.to_numpy(), sub.name2.to_numpy()
    rows = np.where(peaks.chrom == c)[0]
    m = mid.to_numpy()[rows]
    k = np.searchsorted(pos, m)
    lo, hi = np.clip(k - 1, 0, len(pos) - 1), np.clip(k, 0, len(pos) - 1)
    dlo, dhi = np.abs(m - pos[lo]), np.abs(m - pos[hi])
    pick = np.where(dlo <= dhi, lo, hi)
    gene[rows], gdist[rows] = names[pick], np.minimum(dlo, dhi)
pg = pd.DataFrame({"gene": gene, "rna_row": [row[s] if s else -1 for s in gene], "tss_dist": gdist})
pg["qualifies"] = (peaks.annotation == "Promoter").to_numpy() & (gdist <= 1000)
pg.to_csv(P + "peak_genes.tsv", sep="\t", index=False)
auto_test = ((peaks.chrom != "chrX") & (peaks.enformer_split == "test")).to_numpy()
print("promoter peaks with a usable gene TSS within 1 kb: %d of %d promoter peaks | autosomal test peaks among them: %d"
      % (pg.qualifies.sum(), (peaks.annotation == "Promoter").sum(), (pg.qualifies.to_numpy() & auto_test).sum()))
