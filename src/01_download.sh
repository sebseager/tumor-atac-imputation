#!/usr/bin/env bash
# Download the raw inputs into data/raw/ (about 22 GB). Every later script reads its raw files from there.
# Resumable: rerun to continue partial downloads.
# Run from the repo root: bash src/01_download.sh
# Not downloaded here: copy-number segments (06_copy_number_arrays.py fetches them through the GDC API), the
# MethylSeqNet inputs (40_methylseqnet_setup.sh), and Supplementary Table 2 of Heide et al. 2022 (see the end).
set -u
mkdir -p data/raw
cd data/raw

get() {  # get <output path> <url>
  mkdir -p "$(dirname "$1")"
  curl -L --fail --retry 5 --retry-delay 10 -C - -sS -o "$1" "$2" || echo "FAILED (or already complete): $1"
}
GDC=https://api.gdc.cancer.gov/data

# TCGA ATAC-seq (Corces et al. 2018): peak set, sample mapping, merged matrix, quality scores (Data S1), and the
# matrix with one column per technical replicate (RDS, 706 MB; the text version on the GDC page is cut off)
get TCGA-ATAC_PanCancer_PeakSet.txt $GDC/116ebba2-d284-485b-9121-faf73ce0a4ec
get TCGA_ATAC_identifier_mapping.txt $GDC/7a3d7067-09d6-4acf-82c8-a1a81febf72c
get TCGA_ATAC_peak_Log2Counts_dedup_sample.gz https://tcgaatacseq.s3.us-east-1.amazonaws.com/download/TCGA_ATAC_peak_Log2Counts_dedup_sample.gz
get corces_s1/DataS1.xlsx $GDC/148b8d1e-a132-48f6-8e40-9ca96aa2f9b2
get replicates/TCGA-ATAC_PanCan_Log2Norm_Counts.rds $GDC/a544ed6f-4a27-4430-8f99-48b657da11fe

# PanCanAtlas: purity, 450K beta values (14 GB), RNA-seq (1.8 GB), and the aliquot table (which tissue portion each
# assay used)
get TCGA_absolute_purity.txt $GDC/4f277128-f793-4354-a13d-30cc7fe9f6b5
get PANCAN_HumanMethylation450.betaValue_whitelisted.xena.gz https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download/jhu-usc.edu_PANCAN_HumanMethylation450.betaValue_whitelisted.tsv.synapse_download_5096262.xena.gz
get rnaseq/EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv $GDC/3586c0da-64d0-4b74-a449-5ff4d9136611
get pancan_annotations/merged_sample_quality_annotations.tsv $GDC/1a7d7be8-675d-4e60-a105-19d4121bdebf
# PanCanAtlas ABSOLUTE segments with integer copy numbers (hg19, 253 MB; 32_absolute_copy_number.py and later) and
# the leukocyte fraction from DNA methylation (33_sample_composition.py)
get absolute/TCGA_mastercalls.abs_segtabs.fixed.txt $GDC/0f4f5701-7b61-41ae-bda9-2805d1ca9781
get leukocyte_fraction/TCGA_all_leuk_estimate.masked.20170107.tsv $GDC/6f75c9d7-5134-4ed1-b8f3-72856c98a4e8

# 450K probe coordinates on hg38 (Zhou et al. 2017), gene models, hg38, and Enformer's train/validation/test intervals
get HM450.hg38.manifest.tsv.gz https://github.com/zhou-lab/InfiniumAnnotationData/raw/main/Anno/HM450/HM450.hg38.manifest.tsv.gz
# EPIC and EPIC v2 manifests, for the coverage comparison (17_epic_coverage.py) and the EPIC conditions of 42_methylseqnet_sparse.py
get EPIC.hg38.manifest.tsv.gz https://github.com/zhou-lab/InfiniumAnnotationData/raw/main/Anno/EPIC/EPIC.hg38.manifest.tsv.gz
get EPICv2.hg38.manifest.tsv.gz https://github.com/zhou-lab/InfiniumAnnotationData/raw/main/Anno/EPICv2/EPICv2.hg38.manifest.tsv.gz
get genes/ncbiRefSeqCurated.txt.gz https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/ncbiRefSeqCurated.txt.gz
get gencode/gencode.v44.basic.annotation.gtf.gz https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_44/gencode.v44.basic.annotation.gtf.gz
get human_intervals.tsv https://huggingface.co/datasets/Genentech/enformer-data/resolve/main/human_intervals.tsv
# hg38 to hg19 liftover chain (32_absolute_copy_number.py) and hg38 cytogenetic bands (37_no_response_checks.py)
get liftover/hg38ToHg19.over.chain.gz https://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/hg38ToHg19.over.chain.gz
get cytoband/cytoBand.txt.gz https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/cytoBand.txt.gz
if [ ! -f hg38.fa ]; then
  get hg38.fa.gz https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz && gunzip hg38.fa.gz
fi
# The index hg38.fa.fai, which 41_methylseqnet_check.py and 42_methylseqnet_sparse.py read
test -f hg38.fa.fai || ../../.venv/bin/python -c "import pyfaidx; pyfaidx.Faidx('hg38.fa')"

# Recorded sex of every TCGA donor, from the GDC cases endpoint (37_no_response_checks.py)
mkdir -p d_gdc_sex
test -s d_gdc_sex/cases_sex.tsv || curl -sS --fail --retry 5 -G https://api.gdc.cancer.gov/cases \
  --data-urlencode 'filters={"op":"=","content":{"field":"project.program.name","value":"TCGA"}}' \
  --data-urlencode 'fields=submitter_id,project.project_id,demographic.sex_at_birth' \
  --data-urlencode 'format=TSV' --data-urlencode 'size=20000' -o d_gdc_sex/cases_sex.tsv || echo "FAILED: d_gdc_sex/cases_sex.tsv"

# Multi-region colorectal data (Heide et al. 2022, Mendeley Data 10.17632/7wx3chtsxx.2, CC BY-NC 3.0): ATAC-seq
# insertion counts (peaks x samples) and variance-stabilized expression (genes x samples)
MEN=https://data.mendeley.com/public-files/datasets/7wx3chtsxx/files
get heide2022/data_matrix.rds $MEN/b27f6dc9-5b18-4ef1-9882-60484227dc8d/file_downloaded
get heide2022/allgenes.vsd.ensembl.rds $MEN/1fcecc2f-e503-49be-85af-aeed7761a52f/file_downloaded
# By hand: Supplementary Table 2 of Heide et al. 2022 (Nature 611, 733-743), from the journal page, saved as
# data/raw/heide2022/41586_2022_5202_MOESM4_ESM.xlsx. It gives the tissue type of every ATAC-seq sample.

ls -l . heide2022
