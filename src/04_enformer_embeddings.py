# Extract frozen Enformer trunk embeddings for every peak, genome-wide, and tag each peak with its Enformer split.
# The embeddings are the sequence input of 08_linear_baselines.py, 09_shared_linear.py, and 11_train_network.py. The split tags let every model be
# scored on peaks whose sequence Enformer never trained on, and peaks.tsv fixes the peak order of all later arrays.
# Run from the repo root: .venv/bin/python src/04_enformer_embeddings.py [chrom ...]   (default: all chromosomes)
# Resumable: finished shards are skipped. Takes about 15 h for all 562,709 peaks on one 16 GB GPU (about 3 GB used).
# Downloads the EleutherAI/enformer-official-rough weights from Hugging Face on first use.
# Reads  data/raw/TCGA-ATAC_PanCancer_PeakSet.txt, data/raw/human_intervals.tsv, and data/raw/hg38.fa
#
# Window: 196,608 bp centered on the peak midpoint, forward strand, uppercase, N-padded off chromosome ends.
# Enformer outputs 896 bins of 128 bp covering the central 114,688 bp, so bin i covers window
# positions [40960 + 128*i, 40960 + 128*(i+1)). The peak midpoint sits at window position 98,304
# and the 501 bp peak covers [98054, 98554]:
#   (98054 - 40960) / 128 = 446.05 -> bin 446;  (98554 - 40960) / 128 = 449.95 -> bin 449.
# So bins 446,447,448,449 are exactly the bins overlapping the peak.
#
# Enformer split: a peak belongs to an Enformer interval if the peak midpoint lies in the interval's central
# 114,688 bp (the part Enformer had targets for). If several: test > valid > train. Otherwise "none".
#
# Writes data/processed/enformer/
#   peaks.tsv            all peaks sorted by chromosome then start: name, chrom, start, end, annotation, enformer_split
#   {chrom}/shard_*.npy  (<=1000, 4, 3072) float16, the 4 center bins, peaks of that chromosome in peaks.tsv order
#   emb_mean.npy         (n_peaks, 3072) float16, mean of the 4 bins, rows in peaks.tsv order (written once all shards exist)
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from enformer_pytorch import from_pretrained
from pyfaidx import Fasta

SEQ_LEN = 196_608
HALF = SEQ_LEN // 2
TRIM = (SEQ_LEN - 114_688) // 2  # 40,960 bp trimmed from each side of an interval
BINS = slice(446, 450)
SHARD = 1000
# Batch 1 in half precision was the fastest setting on a 16 GB GPU (about 0.09 s per window, against 0.16 s in full
# precision; batch 2 was no faster). Half-precision embeddings match full precision closely (r = 0.999997).
BATCH = 1
FP16 = True
OUT = "data/processed/enformer"
# Extraction order: chromosomes holding most of Enformer's test and validation intervals first.
ORDER = ["chr22", "chr14", "chrX", "chr19", "chr11", "chr20", "chr13", "chr2", "chr3", "chr6", "chr18", "chr7",
         "chr21", "chr15", "chr5", "chr12", "chr1", "chr8", "chr10", "chr16", "chr17", "chr4", "chr9"]
CANON = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
assert sorted(ORDER) == sorted(CANON)

# enformer-pytorch takes integer indices with A=0 C=1 G=2 T=3 N=4 (N becomes an all-zero one-hot row).
LUT = np.full(256, 4, dtype=np.int64)
for i, base in enumerate("ACGT"):
    LUT[ord(base)] = i

# ---------- peak table with Enformer split ----------
peaks = pd.read_csv("data/raw/TCGA-ATAC_PanCancer_PeakSet.txt", sep="\t").rename(columns={"seqnames": "chrom"})
assert set(peaks.chrom) == set(CANON) and ((peaks.end - peaks.start) == 501).all() and peaks.name.is_unique
peaks["chrom"] = pd.Categorical(peaks.chrom, CANON, ordered=True)
peaks = peaks.sort_values(["chrom", "start"]).reset_index(drop=True)
peaks["chrom"] = peaks.chrom.astype(str)
iv = pd.read_csv("data/raw/human_intervals.tsv", sep="\t")
assert ((iv.end - iv.start) == SEQ_LEN).all()
mid_all = ((peaks.start + peaks.end) // 2).to_numpy()
split = np.full(len(peaks), "none", dtype=object)
for c in CANON:
    rows = np.where(peaks.chrom == c)[0]
    for name in ["train", "valid", "test"]:  # later ones overwrite earlier ones
        s = iv[(iv.chrom == c) & (iv.split == name)]
        lo, hi = s.start.to_numpy() + TRIM, s.end.to_numpy() - TRIM
        hit = ((mid_all[rows, None] >= lo[None, :]) & (mid_all[rows, None] < hi[None, :])).any(axis=1)
        split[rows[hit]] = name
peaks["enformer_split"] = split
os.makedirs(OUT, exist_ok=True)
peaks[["name", "chrom", "start", "end", "annotation", "enformer_split"]].to_csv(f"{OUT}/peaks.tsv", sep="\t", index=False)
print(len(peaks), "peaks |", peaks.enformer_split.value_counts().to_dict(), flush=True)

# ---------- extraction ----------
chroms = sys.argv[1:] or ORDER
assert set(chroms) <= set(CANON), chroms
fa = Fasta("data/raw/hg38.fa")


def window(chrom, mid, chrom_len):
    start, end = mid - HALF, mid + HALF
    seq = fa[chrom][max(start, 0):min(end, chrom_len)].seq.upper()
    seq = "N" * max(-start, 0) + seq + "N" * max(end - chrom_len, 0)
    assert len(seq) == SEQ_LEN
    return torch.from_numpy(LUT[np.frombuffer(seq.encode(), dtype=np.uint8)])


def shard_paths(chrom):
    n = int((peaks.chrom == chrom).sum())
    return [f"{OUT}/{chrom}/shard_{s // SHARD:04d}.npy" for s in range(0, n, SHARD)]


model = None
t0 = time.time()
done = 0
n_fp32 = 0  # windows redone in full precision in this invocation
for chrom in chroms:
    mids = mid_all[(peaks.chrom == chrom).to_numpy()]
    n, chrom_len = len(mids), len(fa[chrom])
    os.makedirs(f"{OUT}/{chrom}", exist_ok=True)
    for k, path in enumerate(shard_paths(chrom)):
        if os.path.exists(path):
            continue
        if model is None:
            model = from_pretrained("EleutherAI/enformer-official-rough").cuda().eval()
        lo, hi = k * SHARD, min((k + 1) * SHARD, n)
        out = []
        with torch.inference_mode():
            for i in range(lo, hi, BATCH):
                x = torch.stack([window(chrom, int(m), chrom_len) for m in mids[i:min(i + BATCH, hi)]]).cuda()
                with torch.autocast("cuda", dtype=torch.float16, enabled=FP16):
                    emb = model(x, return_only_embeddings=True)[:, BINS]  # (B, 4, 3072)
                if not torch.isfinite(emb).all():
                    # some windows overflow in half precision and come back all-NaN. Redo those in full precision.
                    emb = model(x, return_only_embeddings=True)[:, BINS]
                    n_fp32 += len(x)
                out.append(emb.to(torch.float16).cpu().numpy())
        out = np.concatenate(out)
        assert out.shape == (hi - lo, 4, 3072) and np.isfinite(out).all(), (path, out.shape)
        np.save(path + ".tmp.npy", out)
        os.rename(path + ".tmp.npy", path)  # only complete shards get the final name
        done += hi - lo
        el = time.time() - t0
        print(f"{path}  {done} peaks this run, {el:.0f} s, {el / done:.3f} s/peak, {n_fp32} redone in fp32", flush=True)
    print(chrom, "done", flush=True)

# ---------- merge (only when every chromosome is complete) ----------
missing = [p for c in CANON for p in shard_paths(c) if not os.path.exists(p)]
if missing:
    print(len(missing), "shards still missing, emb_mean.npy not written")
    sys.exit()
mm = np.lib.format.open_memmap(f"{OUT}/emb_mean.tmp.npy", mode="w+", dtype=np.float16, shape=(len(peaks), 3072))
row = 0
for c in CANON:
    for p in shard_paths(c):
        e = np.load(p)
        mm[row:row + len(e)] = e.astype(np.float32).mean(axis=1)
        row += len(e)
assert row == len(peaks)
mm.flush()
del mm
os.rename(f"{OUT}/emb_mean.tmp.npy", f"{OUT}/emb_mean.npy")
print("wrote emb_mean.npy", (len(peaks), 3072), f"total {time.time() - t0:.0f} s")
