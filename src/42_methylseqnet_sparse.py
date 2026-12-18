"""What MethylSeqNet loses when its methylation input is reduced to 450K or EPIC array positions.

Run from the repo root (inputs from src/40_methylseqnet_setup.sh; after 41_methylseqnet_check.py; needs a CUDA GPU):
    envs/methylseqnet/bin/python src/42_methylseqnet_sparse.py [n_windows=1000] [output_prefix]
Inference is skipped when {prefix}_preds.npz exists; the metrics and the figure are then rebuilt from that file.

Released checkpoint (the one checked by 41_methylseqnet_check.py), evaluated on its test fold (fold3 of the Borzoi splits) for six atlas cell types.
Windows: fold3 regions (196,608 bp output spans) in random order (seed 0), keeping those that do not overlap an
already kept one, until n_windows. Same inputs and labels as the training preprocessing (see 41_methylseqnet_check.py).

The frozen Borzoi encoder never sees methylation. The model turns methylation into one number per 128 bp bin
(linear interpolation between "valid" CpGs, then the bin mean), over the output span only. So one encoder pass per
window serves every cell type and condition. Conditions (how the methylation of the cell type is changed):
  dense             unchanged (as in training)
  array_uncovered   CpGs that are not 450K probe sites are marked uncovered, encoded as in training: value 1, valid
  array_interp      CpGs that are not probe sites are removed (not valid), so the model interpolates between probes
  random_uncovered  as array_uncovered, but keeping the same number of CpG sites chosen at random in the window
  random_interp     as array_interp, with those random sites
  epic_uncovered, epic_interp                  as the two array conditions, with EPIC probe sites
  random_epic_uncovered, random_epic_interp    as the two random conditions, with as many sites as EPIC has
  none              every CpG uncovered (value 1)
  wrong_cell_type   dense methylation of another cell type (the one 3 places later in CELLS)
  imputed           no measured methylation: the model's own sequence-imputed methylation for that cell type
Probe sites: cg probes that are in data/processed/meth.parquet (the TCGA matrix) and have an hg38 coordinate.
EPIC sites: every cg probe of the EPIC manifest with an hg38 coordinate (the designed content, no quality mask;
    manifest from github.com/zhou-lab/InfiniumAnnotationData, as in 17_epic_coverage.py).

Metrics (Pearson r across 128 bp bins, per cell type, then the mean over cell types; 95% CI from resampling windows):
  raw           predicted vs. observed
  differential  after subtracting, per bin, the mean over the six cell types from predictions and from targets
                (the MethylSeqNet paper's cell-type-differential r, which uses all 35 ATAC cell types instead of six)
  per_locus     for bins where the largest target over cell types is > 15: r across the six cell types, median
                over bins (the MethylSeqNet paper's per-locus r without its peak-calling step)
Bins are also split by distance to the nearest 450K probe, with the bins of src/03_probe_coverage.py, and bins
that contain an EPIC probe are reported as one more subset.

Reads the checkpoint, bigwigs, and splits listed below, data/raw/hg38.fa, data/raw/HM450.hg38.manifest.tsv.gz,
data/raw/EPIC.hg38.manifest.tsv.gz, data/processed/meth.parquet, and data/processed/methylseqnet/chr22_memoryB.npz.
Writes {prefix}_preds.npz, {prefix}_results.tsv, and figures/methylseqnet_sparse.{pdf,png} (with a custom prefix,
the figure is written as {prefix}.{pdf,png}). The default prefix is data/processed/methylseqnet/sparse.
"""
import os
import sys
import time

import gin
import matplotlib
import numpy as np
import pandas as pd
import pyBigWig
import pysam
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import methylseqnet.train  # noqa: F401  (registers the gin configurables named in the checkpoint config)
from methylseqnet.encoding import one_hot_encode_dna
from methylseqnet.model import ConditionedSeqNN

N_WINDOWS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
PREFIX = sys.argv[2] if len(sys.argv) > 2 else "data/processed/methylseqnet/sparse"
FIG = "figures/methylseqnet_sparse" if len(sys.argv) <= 2 else PREFIX
CKPT = ("data/raw/methylseqnet/checkpoints/slurm32260895task0/checkpoints/"
        "best-checkpoint-train-factorized-pretrained-embeddings-v1.ckpt")
FASTA = "data/raw/hg38.fa"
METH_DIR = "data/raw/methylseqnet/GSE186458/"
ATAC_DIR = "data/raw/methylseqnet/"
SPLITS = "external/methylseq-net-reproducibility/reference/borzoi-human-splits/sequences_human.bed"
CHECK = "data/processed/methylseqnet/chr22_memoryB.npz"
# (name in GSE186458 file names and in the checkpoint's io mapping, CATlas tracks, expected number of donors)
CELLS = [("Blood-B-Mem", ["Memory_B"], 2),
         ("Blood-NK", ["Natural_Killer_T"], 3),
         ("Liver-Hepatocytes", ["Hepatocyte"], 6),
         ("Pancreas-Acinar", ["Acinar"], 4),
         ("Colon-Left-Epithelial", ["Colon_Epithelial_1", "Colon_Epithelial_2", "Colon_Epithelial_3"], 3),
         ("Oligodendrocytes", ["Oligodendrocyte"], 4)]
CONDS = ["dense", "array_uncovered", "array_interp", "random_uncovered", "random_interp", "none", "wrong_cell_type", "imputed",
         "epic_uncovered", "epic_interp", "random_epic_uncovered", "random_epic_interp"]
SUBSETS = ["all", "contains probe", "<1 kb", "1-4 kb", ">4 kb", "contains EPIC probe"]
TEST_FOLD = "fold3"  # the run's description.txt trains on folds 0,1,2,5,6,7 and validates on fold 4
IN_LEN, OUT_LEN, BIN, CLIP = 524_288, 196_608, 128, 32.0
PAD = (IN_LEN - OUT_LEN) // 2
NB = OUT_LEN // BIN
K = len(CELLS)
t0 = time.time()


def log(*a):
    print(*a, flush=True)


# ====================================================================================================
# inference (skipped when the predictions file exists)
# ====================================================================================================
def run_inference():
    dev = torch.device("cuda")
    fai = {l.split("\t")[0]: int(l.split("\t")[1]) for l in open(FASTA + ".fai")}
    fa = pysam.FastaFile(FASTA)

    # --- files per cell type; assembly check as in 41_methylseqnet_check.py
    meth_bws, atac_bws = [], []
    for name, atac, n_donors in CELLS:
        files = sorted(f for f in os.listdir(METH_DIR) if name in f and f.endswith(".hg38.bigwig"))  # the training rule
        assert len(files) == n_donors, (name, files)
        meth_bws.append([pyBigWig.open(METH_DIR + f) for f in files])
        atac_bws.append([pyBigWig.open(f"{ATAC_DIR}{a}.bw") for a in atac])
        for bw in meth_bws[-1] + atac_bws[-1]:
            assert all(n == fai[c] for c, n in bw.chroms().items() if c in fai)
        log(f"{name}: {n_donors} methylation donors, ATAC {atac}")

    # --- probe sites: cg probes in the TCGA matrix with an hg38 coordinate; position = CpG_beg (0-based C of the CpG)
    man = pd.read_csv("data/raw/HM450.hg38.manifest.tsv.gz", sep="\t", usecols=["CpG_chrm", "CpG_beg", "Probe_ID"])
    in_tcga = set(pd.read_parquet("data/processed/meth.parquet", columns=["probe"]).probe)
    man = man[man.CpG_chrm.notna() & man.Probe_ID.str.startswith("cg") & man.Probe_ID.isin(in_tcga)]
    probes = {c: np.sort(g.CpG_beg.to_numpy(np.int64)) for c, g in man.groupby("CpG_chrm")}
    log("probe sites used:", len(man))
    epic = pd.read_csv("data/raw/EPIC.hg38.manifest.tsv.gz", sep="\t", usecols=["CpG_chrm", "CpG_beg", "Probe_ID"])
    epic = epic[epic.CpG_chrm.notna() & epic.Probe_ID.str.startswith("cg")].drop_duplicates(["CpG_chrm", "CpG_beg"])
    epic_probes = {c: np.sort(g.CpG_beg.to_numpy(np.int64)) for c, g in epic.groupby("CpG_chrm")}
    log("EPIC probe sites:", len(epic))

    # --- windows
    regions = [l.split() for l in open(SPLITS)]
    regions = [(c, int(s), int(e)) for c, s, e, f in regions if f == TEST_FOLD]
    assert all(e - s == OUT_LEN for _, s, e in regions)
    rng = np.random.default_rng(0)
    rng_epic = np.random.default_rng(1)  # a separate stream, so the 450K random sites do not depend on the EPIC draws
    windows, n_overlap, n_skipped = [], 0, 0
    for i in rng.permutation(len(regions)):
        c, s, e = regions[i]
        if any(c == c2 and s < e2 and s2 < e for c2, s2, e2 in windows):
            n_overlap += 1
            continue
        if s < 0 or e > fai[c] or fa.fetch(c, s, e).upper().count("N") > OUT_LEN / 2:
            n_skipped += 1
            continue
        windows.append((c, s, e))
        if len(windows) == N_WINDOWS:
            break
    W = len(windows)
    log(f"{len(regions)} {TEST_FOLD} regions; kept {W} non-overlapping windows "
        f"({n_overlap} overlapping and {n_skipped} off-chromosome or >50% N skipped before reaching {W})")

    # --- model, as in 41_methylseqnet_check.py
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    gin.parse_config(ck["operative_config_str"])
    model = ConditionedSeqNN()
    model.set_io_mappings(ck["io_mappings_str"])
    log("load_state_dict:", model.load_state_dict(ck["state_dict"], strict=True))
    model.eval().to(dev)
    io = model.get_io_mappings_df()
    chan, state = [], []
    for name, atac, _ in CELLS:
        row = io[(io.methylation_files == f"['{name}']") & (io.data_type == "ATAC-seq")]
        assert len(row) == 1 and row.label_files.iloc[0] == str([a.replace("_", " ") for a in atac]), row
        chan.append(int(row.absolute_channel.iloc[0]))
        state.append(int(row.absolute_cell_type.iloc[0]))
    log("ATAC channels:", chan, "| cell-type indices:", state)

    def load_seq(c, s, e):
        """One-hot (1, 4, IN_LEN) for the window whose output span is [s, e), N-padded off the chromosome."""
        a, b = max(s - PAD, 0), min(e + PAD, fai[c])
        seq = "N" * (a - (s - PAD)) + fa.fetch(c, a, b) + "N" * ((e + PAD) - b)
        return torch.tensor(one_hot_encode_dna(seq)[:, :4], dtype=torch.float32).T.unsqueeze(0).to(dev)

    def encode(x):
        emb = model._sequence_encoder_forward(x)
        return (emb, model._embeddings_to_unconditional_seq_rep_forward(emb),
                model._embeddings_to_conditional_seq_rep_forward(emb))

    def methyl_rep(x, emb, frac, valid):
        """The model's per-bin methylation number, (1, 1, 1, NB), from per-base arrays over the output span."""
        cs = torch.zeros(1, 3, IN_LEN, device=dev)
        frac, valid = (torch.tensor(v, dtype=torch.float32, device=dev) for v in (frac, valid))
        cs[0, 0, PAD:PAD + OUT_LEN] = frac * x[0, 1, PAD:PAD + OUT_LEN]  # as one_hot_encode_dna: methylation on C
        cs[0, 1, PAD:PAD + OUT_LEN] = frac * x[0, 2, PAD:PAD + OUT_LEN]  # and on G
        cs[0, 2, PAD:PAD + OUT_LEN] = valid
        return model._conditioning_state_encoder_forward(x, cs.unsqueeze(1), emb, "all")

    def head(unc, con, m):
        assert m.shape == (1, 1, 1, NB), m.shape
        y = model._split_reps_to_output_forward(unc, con, m, "all")
        assert y.shape == (1, 65, NB)
        return y[0]

    def build(raws, keep, mode):
        """Training preprocessing (MultiBigWigCpGHandler) after dropping CpGs outside `keep` (None = keep all)."""
        fr, va = [], []
        for raw in raws:
            r = raw.copy()
            if keep is not None and mode == "uncovered":
                r[~keep & ~np.isnan(r)] = -1
            elif keep is not None:
                r[~keep] = np.nan
            r[r < 0] = 1  # uncovered CpG (-1) -> 1, as in training
            va.append(~np.isnan(r))
            fr.append(np.nan_to_num(r, nan=0.0))
        return np.mean(fr, axis=0), np.mean(va, axis=0)

    # --- check against 41_methylseqnet_check.py: the split encoder/head path with dense memory B methylation must give its predictions
    ref = np.load(CHECK)
    with torch.no_grad():
        for i in (60, 120, 180):  # three of its chr22 windows
            sl = slice(i * NB, (i + 1) * NB)
            s = int(ref["bin_start"][sl][0])
            x = load_seq("chr22", s, s + OUT_LEN)
            emb, unc, con = encode(x)
            raws = [np.array(bw.values("chr22", s, s + OUT_LEN)) for bw in meth_bws[0]]
            y = head(unc, con, methyl_rep(x, emb, *build(raws, None, None)))[chan[0]].cpu().numpy()
            log(f"check, chr22:{s}: max abs diff {np.abs(y - ref['pred'][sl]).max():.2e}, "
                f"r {np.corrcoef(y, ref['pred'][sl])[0, 1]:.6f} (reference pred max {ref['pred'][sl].max():.2f})")
            assert np.allclose(y, ref['pred'][sl], atol=1e-2, rtol=1e-3)

    # --- main loop
    pred = np.zeros((len(CONDS), K, W, NB), np.float32)
    target = np.zeros((K, W, NB), np.float32)
    probe_dist = np.zeros((W, NB), np.float32)
    epic_dist = np.zeros((W, NB), np.float32)
    # CpG sites, probe sites at a reference CpG, probes in the span, probes not at a CpG, EPIC sites at a reference CpG
    counts = np.zeros((W, 5), np.int64)
    torch.cuda.reset_peak_memory_stats()
    for w, (c, s, e) in enumerate(windows):
        x = load_seq(c, s, e)
        is_c, is_g = (x[0, j, PAD:PAD + OUT_LEN + 1].cpu().numpy() > 0 for j in (1, 2))
        cpg_start = is_c[:-1] & is_g[1:]  # reference CpGs: C at p, G at p + 1
        pos = probes[c]
        in_span = pos[(pos >= s) & (pos < e)] - s
        site = in_span[cpg_start[in_span]]
        pos_e = epic_probes[c]
        in_span_e = pos_e[(pos_e >= s) & (pos_e < e)] - s
        site_e = in_span_e[cpg_start[in_span_e]]
        sites = {"array": site, "random": np.sort(rng.choice(np.flatnonzero(cpg_start), len(site), replace=False)),
                 "epic": site_e, "random_epic": np.sort(rng_epic.choice(np.flatnonzero(cpg_start), len(site_e), replace=False))}
        keep = {}
        for k, v in sites.items():
            keep[k] = np.zeros(OUT_LEN + 1, bool)
            keep[k][v] = keep[k][v + 1] = True
            keep[k] = keep[k][:OUT_LEN]
        counts[w] = cpg_start.sum(), len(site), len(in_span), len(in_span) - len(site), len(site_e)
        # distance from each bin to the nearest probe (0 if the bin contains one), as in 03_probe_coverage.py
        b0 = s + BIN * np.arange(NB)
        for out, q in ((probe_dist, pos), (epic_dist, pos_e)):
            j = np.searchsorted(q, b0)
            d_left = np.where(j > 0, b0 - q[np.clip(j - 1, 0, len(q) - 1)], np.inf)
            d_right = np.where(j < len(q), np.maximum(q[np.clip(j, 0, len(q) - 1)] - (b0 + BIN - 1), 0), np.inf)
            out[w] = np.minimum(d_left, d_right)

        with torch.no_grad():
            emb, unc, con = encode(x)
            imputed = model._embeddings_to_conditioning_state_rep_forward(emb, "all")  # (1, 43, 1, NB)
            none = entry = None
            for k in range(K):
                raws = [np.array(bw.values(c, s, e)) for bw in meth_bws[k]]
                entry = entry if k else ~np.isnan(raws[0])
                assert all((~np.isnan(r) == entry).all() for r in raws)  # every donor file lists the same CpGs
                if none is None:  # all CpGs uncovered: the same input for every cell type
                    none = head(unc, con, methyl_rep(x, emb, *build(raws, np.zeros(OUT_LEN, bool), "uncovered")))
                dense = head(unc, con, methyl_rep(x, emb, *build(raws, None, None)))
                pred[CONDS.index("dense"), k, w] = dense[chan[k]].cpu().numpy()
                k2 = (k - 3) % K  # this methylation is the wrong one for cell type k2
                pred[CONDS.index("wrong_cell_type"), k2, w] = dense[chan[k2]].cpu().numpy()
                pred[CONDS.index("none"), k, w] = none[chan[k]].cpu().numpy()
                pred[CONDS.index("imputed"), k, w] = head(unc, con, imputed[:, [state[k]]])[chan[k]].cpu().numpy()
                for which in ("array", "random", "epic", "random_epic"):
                    for mode in ("uncovered", "interp"):
                        # no anchor to interpolate from (no probe site in the window): fall back to all uncovered
                        m = mode if len(sites[which]) else "uncovered"
                        y = head(unc, con, methyl_rep(x, emb, *build(raws, keep[which], m)))
                        pred[CONDS.index(f"{which}_{mode}"), k, w] = y[chan[k]].cpu().numpy()
                raw = np.mean([np.nan_to_num(np.array(bw.values(c, s, e)), nan=0.0) for bw in atac_bws[k]], axis=0)
                raw = raw.reshape(NB, BIN).mean(axis=1)
                target[k, w] = np.where(raw > CLIP, CLIP + np.sqrt(np.maximum(raw - CLIP, 0)), raw)
        if w < 3 or (w + 1) % 50 == 0:
            log(f"window {w + 1}/{W} {c}:{s}  {time.time() - t0:.0f} s")
    log(f"peak VRAM allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    assert np.isfinite(pred).all() and np.isfinite(target).all()
    np.savez_compressed(PREFIX + "_preds.npz", pred=pred.astype(np.float16), target=target.astype(np.float16),
                        probe_dist=probe_dist, epic_dist=epic_dist, counts=counts, conds=CONDS, cells=[c[0] for c in CELLS],
                        chrom=[w[0] for w in windows], start=[w[1] for w in windows])


if not os.path.exists(PREFIX + "_preds.npz"):
    run_inference()

# ====================================================================================================
# metrics (always from the saved float16 predictions)
# ====================================================================================================
z = np.load(PREFIX + "_preds.npz")
assert list(z["conds"]) == CONDS and list(z["cells"]) == [c[0] for c in CELLS]
P, T, dist, counts = z["pred"].astype(np.float64), z["target"].astype(np.float64), z["probe_dist"], z["counts"]
W = T.shape[1]
log(f"\n{W} windows, {W * NB} bins per cell type, {K} cell types")
log(f"CpG sites in the output spans: {counts[:, 0].sum()}; probe sites kept: {counts[:, 1].sum()} "
    f"({100 * counts[:, 1].sum() / counts[:, 0].sum():.2f}% of CpG sites); probes not at a reference CpG (dropped): "
    f"{counts[:, 3].sum()} of {counts[:, 2].sum()}; windows with no probe site: {(counts[:, 1] == 0).sum()}")
log(f"probe sites per window: median {np.median(counts[:, 1]):.0f}, min {counts[:, 1].min()}, max {counts[:, 1].max()}")
log(f"EPIC sites kept: {counts[:, 4].sum()} ({100 * counts[:, 4].sum() / counts[:, 0].sum():.2f}% of CpG sites); "
    f"per window: median {np.median(counts[:, 4]):.0f}, min {counts[:, 4].min()}, max {counts[:, 4].max()}")
masks = {"all": np.ones_like(dist, bool), "contains probe": dist == 0, "<1 kb": (dist > 0) & (dist < 1000),
         "1-4 kb": (dist >= 1000) & (dist <= 4000), ">4 kb": dist > 4000, "contains EPIC probe": z["epic_dist"] == 0}
log("bins by distance to nearest probe:", {k: f"{v.mean():.3f}" for k, v in masks.items()})
log(f"target: bins == 0: {(T == 0).mean():.3f}, soft-clipped (> {CLIP:g}): {(T > CLIP).mean():.5f}, "
    f"max over cell types > 15: {(T.max(axis=0) > 15).mean():.5f}")
rng = np.random.default_rng(0)
boot = rng.integers(0, W, (1000, W))  # windows resampled with replacement


def sums(p, t, m):
    """Per-window sums needed for Pearson r over the bins in mask m. p, t, m: (W, NB). Returns (W, 6)."""
    p, t = p * m, t * m
    return np.stack([m.sum(1), p.sum(1), t.sum(1), (p * p).sum(1), (t * t).sum(1), (p * t).sum(1)], axis=1)


def r_of(s):
    n, sp, st, spp, stt, spt = np.moveaxis(s, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):  # NaN when a resample has no variance
        return (n * spt - sp * st) / np.sqrt((n * spp - sp ** 2) * (n * stt - st ** 2))


def score(p, t, m):
    """Per-cell-type r over all bins in m, their mean, and a 95% CI of the mean from resampled windows."""
    s = np.stack([sums(p[k], t[k], m) for k in range(K)])  # (K, W, 6)
    per_cell = r_of(s.sum(axis=1))
    b = r_of(s[:, boot].sum(axis=2)).mean(axis=0)  # (1000,)
    return per_cell, per_cell.mean(), np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)


def per_locus(p, t, m):
    """Median over bins (largest target > 15, in m) of r across the cell types."""
    sel = m & (t.max(axis=0) > 15)
    p, t = p[:, sel], t[:, sel]
    p, t = p - p.mean(0), t - t.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (p * t).sum(0) / np.sqrt((p ** 2).sum(0) * (t ** 2).sum(0))
    return np.nanmedian(r), int(sel.sum())


Td = T - T.mean(axis=0)
perm = rng.permutation(W * NB)
shuffled = P[CONDS.index("dense")].reshape(K, -1)[:, perm].reshape(K, W, NB)  # control: dense predictions, bins shuffled
rows = []
for cond, p in list(zip(CONDS, P)) + [("shuffled_control", shuffled)]:
    pd_ = p - p.mean(axis=0)
    for sub in SUBSETS:
        m = masks[sub]
        for metric, a, b in [("raw", p, T), ("differential", pd_, Td)]:
            per_cell, mean, lo, hi = score(a, b, m)
            rows.append((cond, sub, metric, "mean", mean, lo, hi, int(m.sum())))
            rows += [(cond, sub, metric, CELLS[k][0], per_cell[k], np.nan, np.nan, int(m.sum())) for k in range(K)]
        med, n = per_locus(p, T, m)
        rows.append((cond, sub, "per_locus", "median", med, np.nan, np.nan, n))
res = pd.DataFrame(rows, columns=["condition", "bins", "metric", "cell_type", "r", "ci_lo", "ci_hi", "n_bins"])
res.to_csv(PREFIX + "_results.tsv", sep="\t", index=False, na_rep="NaN", float_format="%.4f")

pd.set_option("display.width", 250)
mean = res[res.cell_type.isin(["mean", "median"])]
log("\nmean over cell types (per_locus: median over bins), all bins, with 95% CI:")
log(mean[mean.bins == "all"].drop(columns=["bins", "cell_type"]).round(3).to_string(index=False))
for metric in ["raw", "differential", "per_locus"]:
    log(f"\n{metric} r by distance to the nearest probe:")
    log(mean[mean.metric == metric].pivot(index="condition", columns="bins", values="r").loc[CONDS + ["shuffled_control"], SUBSETS].round(3).to_string())
log("\nn bins per_locus:", mean[(mean.metric == "per_locus") & (mean.condition == "dense")].set_index("bins").n_bins.to_dict())
for metric in ["raw", "differential"]:
    log(f"\n{metric} r per cell type, all bins:")
    sub = res[(res.metric == metric) & (res.bins == "all") & (res.cell_type != "mean")]
    log(sub.pivot(index="condition", columns="cell_type", values="r").loc[CONDS, [c[0] for c in CELLS]].round(3).to_string())

# ====================================================================================================
# figure
# ====================================================================================================
# The *_uncovered conditions (sites outside the kept set marked uncovered, value 1) are left out of the figure
# (they are in the results table).
labels = {"dense": "Dense (bisulfite)", "epic_interp": "EPIC sites", "random_epic_interp": "Random sites, as many as EPIC",
          "array_interp": "450K sites", "random_interp": "Random sites, as many as 450K", "imputed": "Imputed from sequence",
          "none": "No methylation", "wrong_cell_type": "Other cell type"}
order = ["dense", "epic_interp", "random_epic_interp", "array_interp", "random_interp", "imputed", "none", "wrong_cell_type"]
# Horizontal bars at the size the paper prints the figure (three quarters of the text width), so the labels stay readable.
plt.rcParams.update({"font.size": 8})
fig, ax = plt.subplots(figsize=(4.9, 2.3))
m = mean[mean.bins == "all"].set_index(["condition", "metric"])
ypos = np.arange(len(order))[::-1]
for j, (metric, color, label) in enumerate([("raw", "#2a78d6", "across bins"), ("differential", "#eb6834", "cell-type mean subtracted")]):
    v = np.array([m.loc[(c, metric), "r"] for c in order])
    err = np.array([[v[i] - m.loc[(c, metric), "ci_lo"], m.loc[(c, metric), "ci_hi"] - v[i]] for i, c in enumerate(order)]).T
    ax.barh(ypos + (0.5 - j) * 0.4, v, 0.38, color=color, label=label, xerr=err, error_kw={"lw": 0.8})
ax.set_yticks(ypos, [labels[c] for c in order])
ax.set_xlabel(f"Mean r over {K} cell types")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0, columnspacing=1.0, handlelength=1.2)
fig.tight_layout()
fig.savefig(FIG + ".pdf")
fig.savefig(FIG + ".png", dpi=200)
log(f"\nwrote {PREFIX}_results.tsv, {FIG}.pdf/.png; total {time.time() - t0:.0f} s")
