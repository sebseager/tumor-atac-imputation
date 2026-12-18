#!/usr/bin/env bash
# MethylSeqNet: a separate environment (it does not touch the project .venv) and the inputs of
# 41_methylseqnet_check.py and 42_methylseqnet_sparse.py. About 6 GB of downloads. Resumable.
# Run from the repo root: bash src/40_methylseqnet_setup.sh
# Writes external/methylseq-net and external/methylseq-net-reproducibility (code, cloned), envs/methylseqnet
# (Python 3.12 environment), data/raw/methylseqnet/GSE186458/*.hg38.bigwig (methylation), and
# data/raw/methylseqnet/*.bw (ATAC). The model checkpoint is unpacked by hand (see the end of this file).
set -euo pipefail

# ---------- environment ----------
mkdir -p external envs
[ -d external/methylseq-net ] || git clone --depth 1 https://github.com/OberonDixon/methylseq-net external/methylseq-net
[ -d external/methylseq-net-reproducibility ] || git clone --depth 1 https://github.com/OberonDixon/methylseq-net-reproducibility external/methylseq-net-reproducibility

uv venv envs/methylseqnet --python 3.12
PY=envs/methylseqnet/bin/python

# The GPU used for the paper (RTX 5070 Ti) needs a cu128 build of torch; methylseqnet pins torch<2.7.0, so that
# pin is overridden.
# pyarrow: 42_methylseqnet_sparse.py reads the probe list from data/processed/meth.parquet.
OVERRIDES=$(mktemp)
echo "torch==2.11.0+cu128" > "$OVERRIDES"
uv pip install --python $PY \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
    --overrides "$OVERRIDES" \
    -e external/methylseq-net pyarrow
rm "$OVERRIDES"

$PY -c "import torch, methylseqnet; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# ---------- inputs ----------
# Per-donor methylation bigwigs (hg38) from the Loyfer atlas (GSE186458) and the matching CATlas pseudobulk ATAC
# bigwigs, for six cell types.
METH=data/raw/methylseqnet/GSE186458
ATAC=data/raw/methylseqnet
mkdir -p "$METH"

# Every GSE186458 hg38 bigwig whose name contains the cell type name (the rule the training preprocessing used).
for f in \
    GSM5652319_Blood-B-Mem-Z0000041J GSM5652320_Blood-B-Mem-Z0000041K \
    GSM5652299_Blood-NK-Z000000TM GSM5652300_Blood-NK-Z000000U1 GSM5652301_Blood-NK-Z000000UF \
    GSM5652233_Liver-Hepatocytes-Z000000R3 GSM5652234_Liver-Hepatocytes-Z000000T3 GSM5652235_Liver-Hepatocytes-Z0000043Q \
    GSM5652236_Liver-Hepatocytes-Z0000044H GSM5652237_Liver-Hepatocytes-Z0000044M GSM5652238_Liver-Hepatocytes-Z00000431 \
    GSM5652243_Pancreas-Acinar-Z000000QX GSM5652244_Pancreas-Acinar-Z0000043W GSM5652245_Pancreas-Acinar-Z0000043X \
    GSM5652246_Pancreas-Acinar-Z0000043Y \
    GSM5652373_Colon-Left-Epithelial-Z000000VA GSM5652376_Colon-Left-Epithelial-Z0000043B GSM5652377_Colon-Left-Epithelial-Z0000043C \
    GSM5652219_Oligodendrocytes-Z000000TK GSM5652220_Oligodendrocytes-Z0000042E GSM5652221_Oligodendrocytes-Z0000042L \
    GSM5652222_Oligodendrocytes-Z0000042N; do
    gsm=${f%%_*}
    curl -fL -sS -C - -o "$METH/$f.hg38.bigwig" \
        "https://ftp.ncbi.nlm.nih.gov/geo/samples/${gsm:0:7}nnn/$gsm/suppl/$f.hg38.bigwig"
    echo "ok $f"
done

# CATlas ATAC tracks matched to those cell types in configs/cell_type_matching_atac-cage.tsv.
for f in Memory_B Natural_Killer_T Hepatocyte Acinar Colon_Epithelial_1 Colon_Epithelial_2 Colon_Epithelial_3 Oligodendrocyte; do
    curl -fL -sS -C - -o "$ATAC/$f.bw" "https://decoder-genetics.wustl.edu/catlasv1/humanenhancer/data/bw/$f.bw"
    echo "ok $f"
done

# Checkpoint used by both scripts (after checkpoints.zip from Zenodo 20275120 is in data/raw/methylseqnet/):
#   cd data/raw/methylseqnet && unzip checkpoints.zip 'checkpoints/*/description.txt' 'checkpoints/slurm32260895task0/checkpoints/*'
