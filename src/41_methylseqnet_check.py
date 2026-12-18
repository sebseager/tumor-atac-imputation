"""Check that the released MethylSeqNet checkpoint runs as published: predicted vs. observed ATAC per 128 bp bin on
chr22, memory B cells. Its predictions are the reference that 42_methylseqnet_sparse.py checks its own inference against.

Run from the repo root (inputs and environment from src/40_methylseqnet_setup.sh; needs a CUDA GPU):
    envs/methylseqnet/bin/python src/41_methylseqnet_check.py

Reads the checkpoint, the two memory B cell methylation bigwigs (GSE186458), the CATlas Memory_B ATAC bigwig,
data/raw/hg38.fa (and its .fai index), and the Borzoi splits bed of methylseq-net-reproducibility.
Writes data/processed/methylseqnet/chr22_memoryB.npz (predictions, targets, and split of each bin) and prints
Pearson r by split.

Inputs are built the way the training preprocessing built them (methylseqnet/builders.py):
  methylation (MultiBigWigCpGHandler): per donor bigwig, values < 0 (-1 = uncovered CpG) -> 1,
    positions with no bigwig entry -> 0, then mean over the two donors; the valid channel is the
    fraction of donors with a bigwig entry (so uncovered CpGs count as valid).
  labels (MultiBigWigLabelHandler, soft_clip=True): per-base NaN -> 0, mean per 128 bp bin,
    then x > 32 -> 32 + sqrt(x - 32). No scaling (the ATAC_scale column is unused when soft-clipping).
"""
import time

import gin
import numpy as np
import pyBigWig
import pysam
import torch

import methylseqnet.train  # noqa: F401  (registers the gin configurables named in the checkpoint config)
from methylseqnet.encoding import one_hot_encode_dna
from methylseqnet.model import ConditionedSeqNN

CKPT = ("data/raw/methylseqnet/checkpoints/slurm32260895task0/checkpoints/"
        "best-checkpoint-train-factorized-pretrained-embeddings-v1.ckpt")
FASTA = "data/raw/hg38.fa"
METH = ["data/raw/methylseqnet/GSE186458/GSM5652319_Blood-B-Mem-Z0000041J.hg38.bigwig",
        "data/raw/methylseqnet/GSE186458/GSM5652320_Blood-B-Mem-Z0000041K.hg38.bigwig"]
ATAC = "data/raw/methylseqnet/Memory_B.bw"
SPLITS = "external/methylseq-net-reproducibility/reference/borzoi-human-splits/sequences_human.bed"
OUT = "data/processed/methylseqnet/chr22_memoryB.npz"
CHROM, IN_LEN, OUT_LEN, BIN, CLIP = "chr22", 524_288, 196_608, 128, 32.0
PAD = (IN_LEN - OUT_LEN) // 2  # 163,840 bp of input on each side of the output span
TRAIN_FOLDS, VALID_FOLDS, TEST_FOLDS = {0, 1, 2, 5, 6, 7}, {4}, {3}  # from the run's description.txt
dev = torch.device("cuda")
t0 = time.time()

# --- assembly check: every chromosome name shared by a bigwig and hg38.fa.fai must have the same length
fai = {l.split("\t")[0]: int(l.split("\t")[1]) for l in open(FASTA + ".fai")}
for path in [ATAC] + METH:
    chroms = pyBigWig.open(path).chroms()
    shared = [c for c in chroms if c in fai]
    bad = [c for c in shared if chroms[c] != fai[c]]
    print(f"{path}: {len(chroms)} chroms, {len(shared)} shared with hg38.fa.fai, {len(bad)} length mismatches")
    assert chroms[CHROM] == fai[CHROM] and not bad
chrom_len = fai[CHROM]

# --- model: weights_only=True load, built from the gin config stored in the checkpoint
ck = torch.load(CKPT, map_location="cpu", weights_only=True)
gin.parse_config(ck["operative_config_str"])
model = ConditionedSeqNN()
model.set_io_mappings(ck["io_mappings_str"])
print("load_state_dict:", model.load_state_dict(ck["state_dict"], strict=True))
print(f"checkpoint epoch {ck['epoch']}, global_step {ck['global_step']}, "
      f"true_conditioning_state_weight {model.true_conditioning_state_weight}")
model.eval().to(dev)
io = model.get_io_mappings_df()
print(io[["absolute_channel", "absolute_cell_type", "data_type", "methylation_files", "label_files"]].to_string(index=False))
print(io.groupby(["dataset_key", "data_type"]).size())
row = io[(io.methylation_files == "['Blood-B-Mem']") & (io.data_type == "ATAC-seq")]
assert len(row) == 1
CH = int(row.absolute_channel.iloc[0])
print("memory B ATAC channel:", CH)


def fetch(bw, start, end, pad_value):
    """Per-base bigwig values for [start, end), padded outside the chromosome."""
    s, e = max(start, 0), min(end, chrom_len)
    return np.array([pad_value] * (s - start) + bw.values(CHROM, s, e) + [pad_value] * (end - e), dtype=float)


fa = pysam.FastaFile(FASTA)
meth_bws = [pyBigWig.open(p) for p in METH]
atac_bw = pyBigWig.open(ATAC)
starts, preds, obs, obs_raw = [], [], [], []
n_skipped = 0
torch.cuda.reset_peak_memory_stats()
for out_start in range(0, chrom_len - OUT_LEN + 1, OUT_LEN):  # output spans tile the chromosome
    out_end = out_start + OUT_LEN
    if fa.fetch(CHROM, out_start, out_end).upper().count("N") > OUT_LEN / 2:
        n_skipped += 1
        continue
    start, end = out_start - PAD, out_end + PAD
    s, e = max(start, 0), min(end, chrom_len)
    seq = "N" * (s - start) + fa.fetch(CHROM, s, e) + "N" * (end - e)
    fractions, valids = [], []
    for bw in meth_bws:
        raw = fetch(bw, start, end, 0.0)  # training pads with 0, not NaN
        raw[raw < 0] = 1  # uncovered CpG (-1) -> 1, as in training
        valids.append(~np.isnan(raw))
        fractions.append(np.nan_to_num(raw, nan=0.0))
    x = one_hot_encode_dna(seq, np.mean(fractions, axis=0), np.mean(valids, axis=0))  # (L, 7)
    x = torch.tensor(x, dtype=torch.float32).T.unsqueeze(0).to(dev)
    with torch.no_grad():
        y = model(x[:, :4], x[:, 4:].unsqueeze(1))  # (1, 65, 1536)
    assert y.shape == (1, 65, OUT_LEN // BIN)
    raw = np.nan_to_num(fetch(atac_bw, out_start, out_end, 0.0), nan=0.0).reshape(-1, BIN).mean(axis=1)
    starts.append(out_start + BIN * np.arange(OUT_LEN // BIN))
    preds.append(y[0, CH].cpu().numpy())
    obs_raw.append(raw)
    obs.append(np.where(raw > CLIP, CLIP + np.sqrt(np.maximum(raw - CLIP, 0)), raw))
n_windows = len(preds)
bin_start, pred, target, target_raw = map(np.concatenate, (starts, preds, obs, obs_raw))
vram = torch.cuda.max_memory_allocated() / 2**30
print(f"{n_windows} windows predicted, {n_skipped} skipped (>50% N in output span), "
      f"last {chrom_len - (n_windows + n_skipped) * OUT_LEN} bp of {CHROM} not covered")
print(f"peak VRAM allocated {vram:.2f} GB")

# --- split of each bin: its center lies inside a (196,608 bp) region of that fold group in the splits bed
center = bin_start + BIN // 2
in_split = {k: np.zeros(len(center), bool) for k in ("train", "valid", "test")}
for line in open(SPLITS):
    c, s, e, fold = line.split()
    if c != CHROM:
        continue
    fold = int(fold.replace("fold", ""))
    key = "train" if fold in TRAIN_FOLDS else "valid" if fold in VALID_FOLDS else "test"
    assert fold in TRAIN_FOLDS | VALID_FOLDS | TEST_FOLDS
    in_split[key] |= (center >= int(s)) & (center < int(e))
split = np.full(len(center), "none", dtype="U8")
split[in_split["train"]] = "train"
split[in_split["valid"]] = "valid"
split[in_split["test"]] = "test"
split[in_split["train"] & in_split["valid"]] = "both"

np.savez_compressed(OUT, chrom=CHROM, bin_start=bin_start, pred=pred, target=target,
                    target_raw=target_raw, split=split, channel=CH)


def r(a, b):
    return np.corrcoef(a, b)[0, 1]


print(f"target: raw max {target_raw.max():.1f}, bins soft-clipped (raw > {CLIP:g}): {(target_raw > CLIP).sum()}, "
      f"bins == 0: {(target_raw == 0).sum()}; pred min/mean/max {pred.min():.3f}/{pred.mean():.3f}/{pred.max():.3f}; "
      f"target mean {target.mean():.3f}")
print(f"Pearson r, all bins (n={len(pred)}): {r(pred, target):.4f}   (vs raw unclipped target: {r(pred, target_raw):.4f})")
for k in ("train", "valid", "both", "test", "none"):
    m = split == k
    print(f"  {k:5s} n={m.sum():7d}  r={r(pred[m], target[m]):.4f}" if m.sum() > 1 else f"  {k:5s} n={m.sum():7d}")
rng = np.random.default_rng(0)
print(f"control, predicted bins shuffled (seed 0): r={r(rng.permutation(pred), target):.4f}")

print(f"wrote {OUT}; total {time.time() - t0:.0f} s")
