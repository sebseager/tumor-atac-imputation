# Full network and ablations: predict accessibility y(peak, tumor) from (1) the frozen Enformer embedding of the peak,
# (2) tumor covariates, (3) the 450K probes within 4 kb of the peak.
# Run from the repo root: .venv/bin/python src/11_train_network.py --variant full --fold 0 [--split type_fold] [--inner] [--epochs 3] [--seed 1]
# One run per variant, split, and fold. run_models.sh runs all of them. Needs a CUDA GPU: a run takes about 1 to 5
# minutes and about 3 GB of GPU memory. Reads the arrays of 05_arrays.py and the Enformer embeddings.
#
# Model
#   peak:    embedding (3,072-d, standardized on training peaks, clipped to +-100 sd) -> linear -> GELU -> h (512-d)
#   tumor:   [cancer-type one-hot, purity, purity-missing flag, top 20 methylation PCs] -> linear -> GELU -> z (64-d)
#   probes:  up to 10 nearest probes within 4 kb. Token = MLP([beta, beta-missing flag, signed offset, |offset|,
#            inside-peak flag]). A learned summary token is prepended, one transformer layer runs over the tokens,
#            and the summary token's output is the probe summary m (64-d). With no probe, m depends on the summary token alone.
#   FiLM:    [z, m] -> linear -> (gamma, beta).  y = MLP(h * (1 + gamma) + beta).  Loss: mean squared error.
# Variants (ablations)
#   full     all inputs
#   noprobe  no probes (m is the summary token alone for every peak)
#   nopc     no methylation PCs
#   noseq    no sequence (h is one learned vector shared by all peaks)
# Splits
#   --split fold       held-out tumors, cancer types shared with training (default)
#   --split type_fold  held-out cancer types. The cancer-type one-hot is dropped (the test type is never in training).
# Peaks: fit on Enformer-train peaks, monitor on autosomal Enformer-validation peaks, predict Enformer-test peaks.
#   --train-on-test-peaks  also fit on the Enformer-test peaks, in the training tumors. The held-out tumors stay
#            held out, so the network then has to generalize only to new tumors, like the per-peak models of
#            08_linear_baselines.py. The run is saved as model "{variant}seen" (run_models.sh trains "fullseen").
#   chrX validation peaks are not used (no chrX training peaks exist, see 13_evaluate.py).
#   --inner  model selection only. The test fold is not touched: fold+1 is held out as validation tumors,
#            the other 3 folds train, and metrics on validation peaks x validation tumors are printed per epoch.
#            The learning-rate schedule spans the whole run, so compare runs with different --epochs by their
#            last epoch. An intermediate epoch of a long run is not the end of a shorter run.
#   default  train on the 4 training folds for --epochs, write predictions for test peaks x held-out tumors to
#            data/processed/preds/{split}/{variant}.f{fold}.npy (13_evaluate.py assembles the folds), and save the
#            trained weights with everything needed to rebuild the inputs (embedding scale, covariate matrix,
#            PCA loadings) to data/processed/models/{split}/{variant}.f{fold}.pt
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

from common import EMB_CLIP, P, load, load_emb, meth_pcs, metrics

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="full", choices=["full", "noprobe", "nopc", "noseq"])
ap.add_argument("--split", default="fold", choices=["fold", "type_fold"])
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--inner", action="store_true")
ap.add_argument("--train-on-test-peaks", action="store_true")
# Epochs and learning rate were chosen on fold 0's inner validation (full network, autosomal validation peaks x
# validation tumors, lowest squared error): epochs from 1, 3, 5 at lr 1e-3, then lr from 1e-3, 3e-4, 1e-4 at 1 epoch.
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--batch", type=int, default=128, help="peaks per step (each with every training tumor)")
ap.add_argument("--n-pc", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
print(vars(args))
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
dev = "cuda"
t0 = time.time()

samples, peaks, Y, B, idx, offset, dist = load()
emb, have = load_emb(peaks)
sp = peaks.enformer_split.to_numpy()
tr_pk, va_pk, te_pk = [np.where((sp == s) & have)[0] for s in ["train", "valid", "test"]]
va_pk = va_pk[(peaks.chrom[va_pk] != "chrX").to_numpy()]
if args.train_on_test_peaks:
    tr_pk = np.sort(np.concatenate([tr_pk, te_pk]))
ctype = samples.cancer_type.to_numpy(dtype=str)
fold = samples[args.split].to_numpy()
te = np.where(fold == args.fold)[0]
va = np.where(fold == (args.fold + 1) % 5)[0] if args.inner else np.array([], int)
tr = np.setdiff1d(np.arange(len(samples)), np.concatenate([te, va]))
assert len(set(tr) & set(te)) == 0 and len(set(tr) & set(va)) == 0
print(f"peaks train/valid/test {len(tr_pk)}/{len(va_pk)}/{len(te_pk)} | tumors train/valid/test {len(tr)}/{len(va)}/{len(te)}")

# ---------- tumor covariates, fit on training tumors only ----------
cov, pca = [], None
if args.split == "fold":
    types = sorted(set(ctype))
    cov.append((ctype[:, None] == np.array(types)[None, :]).astype(np.float32))
pur = samples.purity.to_numpy()
cov.append(np.column_stack([np.where(np.isnan(pur), np.nanmedian(pur[tr]), pur) - np.nanmedian(pur[tr]), np.isnan(pur)]))
if args.variant != "nopc":
    pcs, pca = meth_pcs(B, tr, args.n_pc)  # fit on training tumors only
    cov.append(pcs)
cov = torch.tensor(np.column_stack(cov), dtype=torch.float32, device=dev)  # (tumors, n_cov)

# embedding scale from training peaks (a 50,000-peak sample is enough for a mean and sd)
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
        self.no_seq = nn.Parameter(torch.zeros(d))
        self.tumor = nn.Sequential(nn.Linear(n_cov, dp), nn.GELU())
        self.token = nn.Sequential(nn.Linear(5, dp), nn.GELU(), nn.Linear(dp, dp))
        self.summary = nn.Parameter(torch.randn(dp) * 0.02)
        self.layer = nn.TransformerEncoderLayer(dp, 4, dim_feedforward=2 * dp, dropout=0.0, batch_first=True, norm_first=True)
        self.film = nn.Linear(2 * dp, 2 * d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, x, cov, tok, absent):
        """x (P, 3072) peak embeddings, cov (T, n_cov), tok (P, T, K, 5) probe tokens, absent (P, K) True = no probe.
        Returns (P, T) predictions."""
        n_p, n_t = tok.shape[:2]
        h = self.no_seq.expand(n_p, -1) if args.variant == "noseq" else self.peak(x)
        z = self.tumor(cov)
        if args.variant == "noprobe":
            m = self.layer(self.summary[None, None, :])[:, 0].expand(n_p, n_t, -1)
        else:
            seq = torch.cat([self.summary.expand(n_p * n_t, 1, -1), self.token(tok).flatten(0, 1)], dim=1)  # (P*T, 1+K, dp)
            pad = torch.cat([torch.zeros_like(absent[:, :1]), absent], dim=1).repeat_interleave(n_t, dim=0)
            m = self.layer(seq, src_key_padding_mask=pad)[:, 0].view(n_p, n_t, -1)
        g, b = self.film(torch.cat([z.expand(n_p, -1, -1), m], dim=2)).chunk(2, dim=2)
        return self.head(h[:, None, :] * (1 + g) + b)[:, :, 0]


def batch(pk, tum):
    """Model inputs and targets for peaks pk (sorted row indices) x tumors tum."""
    x = ((torch.tensor(emb[pk].astype(np.float32), device=dev) - mu) / sd).clamp(-EMB_CLIP, EMB_CLIP)
    pi = np.maximum(idx[pk], 0)  # (P, K)
    beta = torch.tensor(B0[pi][:, :, tum], device=dev).transpose(1, 2)  # (P, T, K)
    miss = torch.tensor(B_missing[pi][:, :, tum], device=dev).transpose(1, 2).float()
    off = torch.tensor(offset[pk] / 4000, dtype=torch.float32, device=dev)[:, None, :].expand_as(beta)
    tok = torch.stack([beta, miss, off, off.abs(), (off.abs() <= 250 / 4000).float()], dim=3)
    absent = torch.tensor(idx[pk] < 0, device=dev)
    return x, cov[tum], tok, absent, torch.tensor(Y[pk][:, tum], device=dev)


@torch.no_grad()
def predict(pk, tum):
    model.eval()
    out = []
    for s in range(0, len(pk), 1024):
        x, c, tok, absent, _ = batch(pk[s:s + 1024], tum)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(x, c, tok, absent).float().cpu().numpy())
    model.train()
    return np.concatenate(out)


def report(name, pk, tum):
    pred, y = predict(pk, tum), Y[pk][:, tum]
    m = metrics(pred, y, ctype[tum], np.zeros(len(tum), int))
    print(f"  {name}: mse {((pred - y) ** 2).mean():.4f}", " ".join(
        f"{k} {np.nanmedian(m[k]):.3f}" for k in ["across_peak_r", "across_peak_meansub_r", "across_tumor_r", "within_type_r"]), flush=True)


model = Model(cov.shape[1]).to(dev)
steps = args.epochs * (len(tr_pk) // args.batch)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
print("parameters:", sum(p.numel() for p in model.parameters()), "| steps:", steps)

va_sub = np.sort(rng.choice(va_pk, min(10000, len(va_pk)), replace=False)) if len(va_pk) else va_pk
step = 0
for ep in range(args.epochs):
    order = rng.permutation(tr_pk)
    tot = 0.0
    for s in range(0, len(order) - args.batch + 1, args.batch):
        x, c, tok, absent, y = batch(np.sort(order[s:s + args.batch]), tr)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x, c, tok, absent)
        loss = ((pred.float() - y) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item()
        step += 1
        if step % 200 == 0:
            print(f"  step {step}/{steps} train mse {tot / (s // args.batch + 1):.4f}  [{time.time() - t0:.0f} s]", flush=True)
    print(f"epoch {ep + 1}: train mse {tot / (len(order) // args.batch):.4f}  [{time.time() - t0:.0f} s]", flush=True)
    if len(va_sub):
        report("validation peaks x training tumors (first 60)", va_sub, tr[:60])
        if args.inner:
            report("validation peaks x validation tumors", va_sub, va)

if not args.inner:
    out = P + ("preds/" if have.all() else "preds_partial/") + args.split + "/"
    mdir = out.replace("preds", "models", 1)
    os.makedirs(out, exist_ok=True)
    os.makedirs(mdir, exist_ok=True)
    # Seed 0 is the main run. Other seeds get their own files, which 13_evaluate.py does not read.
    name = args.variant + ("seen" if args.train_on_test_peaks else "") + f".f{args.fold}" + (f".s{args.seed}" if args.seed else "")
    torch.save({"args": vars(args), "state_dict": model.state_dict(), "emb_mean": mu.cpu(), "emb_sd": sd.cpu(), "emb_clip": EMB_CLIP,
                "cov": cov.cpu(), "tumors": samples.sample15.tolist(), "train_tumors": tr, "test_tumors": te,
                "purity_median": float(np.nanmedian(pur[tr])), "pca": pca}, mdir + name + ".pt")
    print("wrote", mdir + name + ".pt")
    # The prediction file is written last: run_models.sh treats it as the sign that the run finished.
    np.save(out + name + ".tmp.npy", predict(te_pk, te))
    os.rename(out + name + ".tmp.npy", out + name + ".npy")
    print("wrote", out + name + ".npy")
print(f"total runtime {time.time() - t0:.0f} s | peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
