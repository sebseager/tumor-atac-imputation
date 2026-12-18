# The full network of 11_train_network.py with local copy number as an explicit input (model "fullcn").
# Run from the repo root, once per fold (0 to 4) and split: .venv/bin/python src/12_network_copy_number.py --fold 0 [--split type_fold] [--seed 1]
# (about 2 minutes and 3 GB of GPU memory per run on a CUDA GPU). run_models.sh runs seed 0 of every fold and split.
# --max-steps N is a smoke test that stops after N steps and writes nothing. Results are not bit-identical across
# GPUs and PyTorch versions. Fold 0 run on two machines gave the same score to three decimals.
#
# The prediction is f(sequence, tumor, probes) + s(h) * cn. f is the full network, unchanged. cn is the copy-number
# segment mean at the peak (06_copy_number_arrays.py, log2(copy number / 2) of the bulk sample). The slope s is a
# linear function of the peak vector h, because the slope of accessibility on copy number rises with the mean
# accessibility of a peak (25_copy_number.py), which the peak vector encodes. A tumor with no copy-number file
# gets cn = 0 (copy-neutral). Architecture, optimizer, epochs, learning rate, peaks, and tumor splits are those
# of 11_train_network.py, and nothing was tuned for this model: it is fit on Enformer-train peaks and scored on
# Enformer-test peaks in held-out tumors.
# Reads the arrays of 05_arrays.py, arrays/cn.npy, and enformer/emb_mean.npy.
# Writes data/processed/preds/{split}/fullcn.f{fold}.npy (predictions), fullcn.f{fold}.slope.npy (the learned slope
# of each test peak, read by 14_evaluate_copy_number_network.py), and data/processed/models/{split}/fullcn.f{fold}.pt.
# A seed other than 0 adds .s{seed} to each file name.
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

from common import EMB_CLIP, P, load, meth_pcs, metrics

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="fold", choices=["fold", "type_fold"])
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--batch", type=int, default=128, help="peaks per step (each with every training tumor)")
ap.add_argument("--n-pc", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--train-on-test-peaks", action="store_true", help="also fit on the test peaks in the training tumors (model fullcnseen), as in 11_train_network.py")
ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after this many steps and write nothing")
args = ap.parse_args()
print(vars(args))
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
dev = "cuda"
t0 = time.time()

samples, peaks, Y, B, idx, offset, dist = load()
emb = np.load(P + "enformer/emb_mean.npy")  # in memory: random rows of a memory map are slow on a network file system
CN = np.nan_to_num(np.load(P + "arrays/cn.npy"))
sp = peaks.enformer_split.to_numpy()
tr_pk, va_pk, te_pk = [np.where(sp == s)[0] for s in ["train", "valid", "test"]]
if args.train_on_test_peaks:
    tr_pk = np.sort(np.concatenate([tr_pk, te_pk]))
va_pk = va_pk[(peaks.chrom[va_pk] != "chrX").to_numpy()]
ctype = samples.cancer_type.to_numpy(dtype=str)
fold = samples[args.split].to_numpy()
te = np.where(fold == args.fold)[0]
tr = np.setdiff1d(np.arange(len(samples)), te)
print(f"peaks train/valid/test {len(tr_pk)}/{len(va_pk)}/{len(te_pk)} | tumors train/test {len(tr)}/{len(te)}")

# ---------- tumor covariates, fit on training tumors only (as in 11_train_network.py) ----------
cov = []
if args.split == "fold":
    cov.append((ctype[:, None] == np.array(sorted(set(ctype)))[None, :]).astype(np.float32))
pur = samples.purity.to_numpy()
cov.append(np.column_stack([np.where(np.isnan(pur), np.nanmedian(pur[tr]), pur) - np.nanmedian(pur[tr]), np.isnan(pur)]))
pcs, pca = meth_pcs(B, tr, args.n_pc)
cov.append(pcs)
cov = torch.tensor(np.column_stack(cov), dtype=torch.float32, device=dev)

sub = np.sort(rng.choice(tr_pk, min(50000, len(tr_pk)), replace=False))
mu = torch.tensor(emb[sub].astype(np.float32).mean(axis=0), device=dev)
sd = torch.tensor(emb[sub].astype(np.float32).std(axis=0), device=dev)
assert sd.min() > 0
B_missing = np.isnan(B)
B0 = np.nan_to_num(B)


class Model(nn.Module):
    def __init__(self, n_cov, d=512, dp=64):
        super().__init__()
        self.peak = nn.Sequential(nn.Linear(3072, d), nn.GELU())
        self.tumor = nn.Sequential(nn.Linear(n_cov, dp), nn.GELU())
        self.token = nn.Sequential(nn.Linear(5, dp), nn.GELU(), nn.Linear(dp, dp))
        self.summary = nn.Parameter(torch.randn(dp) * 0.02)
        self.layer = nn.TransformerEncoderLayer(dp, 4, dim_feedforward=2 * dp, dropout=0.0, batch_first=True, norm_first=True)
        self.film = nn.Linear(2 * dp, 2 * d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.cn_slope = nn.Linear(d, 1)

    def forward(self, x, cov, tok, absent, cn):
        """x (P, 3072), cov (T, n_cov), tok (P, T, K, 5), absent (P, K) True = no probe, cn (P, T).
        Returns (P, T) float32 predictions and the (P,) copy-number slopes."""
        n_p, n_t = tok.shape[:2]
        h = self.peak(x)
        z = self.tumor(cov)
        seq = torch.cat([self.summary.expand(n_p * n_t, 1, -1), self.token(tok).flatten(0, 1)], dim=1)
        pad = torch.cat([torch.zeros_like(absent[:, :1]), absent], dim=1).repeat_interleave(n_t, dim=0)
        m = self.layer(seq, src_key_padding_mask=pad)[:, 0].view(n_p, n_t, -1)
        g, b = self.film(torch.cat([z.expand(n_p, -1, -1), m], dim=2)).chunk(2, dim=2)
        slope = self.cn_slope(h).float()
        return self.head(h[:, None, :] * (1 + g) + b)[:, :, 0].float() + slope * cn, slope[:, 0]


def batch(pk, tum):
    """Model inputs and targets for peaks pk (sorted row indices) x tumors tum."""
    x = ((torch.tensor(emb[pk].astype(np.float32), device=dev) - mu) / sd).clamp(-EMB_CLIP, EMB_CLIP)
    pi = np.maximum(idx[pk], 0)
    beta = torch.tensor(B0[pi][:, :, tum], device=dev).transpose(1, 2)
    miss = torch.tensor(B_missing[pi][:, :, tum], device=dev).transpose(1, 2).float()
    off = torch.tensor(offset[pk] / 4000, dtype=torch.float32, device=dev)[:, None, :].expand_as(beta)
    tok = torch.stack([beta, miss, off, off.abs(), (off.abs() <= 250 / 4000).float()], dim=3)
    absent = torch.tensor(idx[pk] < 0, device=dev)
    return (x, cov[tum], tok, absent, torch.tensor(CN[pk][:, tum], device=dev)), torch.tensor(Y[pk][:, tum], device=dev)


@torch.no_grad()
def predict(pk, tum):
    """(predictions (len(pk), len(tum)), copy-number slope of each peak)."""
    model.eval()
    out, slopes = [], []
    for s in range(0, len(pk), 1024):
        inp, _ = batch(pk[s:s + 1024], tum)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p, sl = model(*inp)
        out.append(p.cpu().numpy())
        slopes.append(sl.cpu().numpy())
    model.train()
    return np.concatenate(out), np.concatenate(slopes)


def report(name, pk, tum):
    (pred, slope), y = predict(pk, tum), Y[pk][:, tum]
    m = metrics(pred, y, ctype[tum], np.zeros(len(tum), int))
    print(f"  {name}: mse {((pred - y) ** 2).mean():.4f}", " ".join(
        f"{k} {np.nanmedian(m[k]):.3f}" for k in ["across_peak_r", "across_peak_meansub_r", "across_tumor_r", "within_type_r"]),
        f"| copy-number slope: median {np.median(slope):.3f}, 5th to 95th percentile {np.percentile(slope, 5):.3f} to {np.percentile(slope, 95):.3f}", flush=True)


model = Model(cov.shape[1]).to(dev)
steps = args.epochs * (len(tr_pk) // args.batch)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
print("parameters:", sum(p.numel() for p in model.parameters()), "| steps:", steps)

va_sub = np.sort(rng.choice(va_pk, min(10000, len(va_pk)), replace=False))
step, stop = 0, False
for ep in range(args.epochs):
    order = rng.permutation(tr_pk)
    tot = 0.0
    for s in range(0, len(order) - args.batch + 1, args.batch):
        inp, y = batch(np.sort(order[s:s + args.batch]), tr)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, _ = model(*inp)
        loss = ((pred - y) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item()
        step += 1
        if step % 200 == 0:
            print(f"  step {step}/{steps} train mse {tot / (s // args.batch + 1):.4f}  [{time.time() - t0:.0f} s]", flush=True)
        if step == args.max_steps:
            stop = True
            break
    print(f"epoch {ep + 1}: train mse {tot / (s // args.batch + 1):.4f}  [{time.time() - t0:.0f} s]", flush=True)
    report("validation peaks x training tumors (first 60)", va_sub, tr[:60])
    if stop:
        break

if args.max_steps:
    print("smoke test: nothing written")
else:
    out, mdir = P + f"preds/{args.split}/", P + f"models/{args.split}/"
    os.makedirs(out, exist_ok=True)
    os.makedirs(mdir, exist_ok=True)
    name = ("fullcnseen" if args.train_on_test_peaks else "fullcn") + f".f{args.fold}" + (f".s{args.seed}" if args.seed else "")
    torch.save({"args": vars(args), "state_dict": model.state_dict(), "emb_mean": mu.cpu(), "emb_sd": sd.cpu(), "emb_clip": EMB_CLIP,
                "cov": cov.cpu(), "tumors": samples.sample15.tolist(), "train_tumors": tr, "test_tumors": te,
                "purity_median": float(np.nanmedian(pur[tr])), "pca": pca}, mdir + name + ".pt")
    print("wrote", mdir + name + ".pt")
    pred, slope = predict(te_pk, te)
    np.save(out + name + ".slope.npy", slope)  # (test peaks,) learned copy-number slope
    np.save(out + name + ".tmp.npy", pred)  # written last: its presence marks a finished run
    os.rename(out + name + ".tmp.npy", out + name + ".npy")
    print("wrote", out + name + ".npy")
print(f"total runtime {time.time() - t0:.0f} s | peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
