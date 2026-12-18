# The per-peak ridge in dual form with tumor-level and regional kernels, as one importable solver. It is not run on
# its own. Imported by 22_local_expression.py, 24_nested_weights.py, 28_own_accessibility_type_fold.py,
# 29_replication_checks.py, and 39_normalized_target.py. It restates the models of 20_kernel_ridge.py (array kernels
# and the cis kernel) and of 27_own_accessibility.py (kernels on the tumor's own accessibility) with three things made
# free: the target matrix, the matrix that supplies the tumor's own accessibility, and the tumor splits. Most scripts
# that use it first check that it reproduces saved predictions of 20_kernel_ridge.py or 27_own_accessibility.py.
# Reads, besides the arrays of common.load: data/processed/preds/{split}/penalties.json, arrays/cn.npy, rna.parquet,
# and arrays/probes.tsv (penalties.json from 08_linear_baselines.py). Needs a CUDA GPU.
#   accessibility = cancer type + purity + the 10 nearest probes [+ local copy number] + g(tumor), where g has covariance
#     wm K_meth + wr K_rna + th K_cis + w K_own + theta K_neighbors + sum_e w_e Z_e Z_e' + w_l K_local   across tumors.
#   K_meth, K_rna   linear kernels on the whole methylome and transcriptome
#   K_cis           linear kernel on every probe within 100 kb of the peak
#   K_own           linear kernel on the tumor's own accessibility (a named input matrix) at Enformer-train autosomal
#                   peaks of all other chromosomes than the scored peak
#   K_neighbors     linear kernel on the tumor's own accessibility at the other peaks within 10 kb
#   Z_e             a block of tumor-level covariates, standardized on the training tumors
#   K_local         linear kernel on a set of features chosen per peak from a registered matrix (for example the
#                   expression of the genes near the peak; 22_local_expression.py). A peak with no feature gets no kernel.
# Every kernel is centered on the training tumors of a split and scaled to a mean diagonal of 1 over them. The
# accessibility of a held-out tumor at the scored peak is never an input.
import json

import numpy as np
import pandas as pd
import torch

from common import P, load, type_purity

HALF = 100_000  # half-width of the cis window, bp (20_kernel_ridge.py)


class Dual:
    def __init__(self, split="fold"):
        self.dev = dev = "cuda"
        self.samples, self.peaks, self.Y, self.B, self.idx, _, _ = load()
        self.n = n = len(self.samples)
        self.ctype, self.fold = self.samples.cancer_type.to_numpy(dtype=str), self.samples[split].to_numpy()
        self.splits = [(np.where(self.fold != f)[0], np.where(self.fold == f)[0]) for f in range(5)]
        self.A = float(json.load(open(P + f"preds/{split}/penalties.json"))["alpha"])
        self.CN = np.load(P + "arrays/cn.npy", mmap_mode="r")
        self.sp, self.pchrom = self.peaks.enformer_split.to_numpy(), self.peaks.chrom.to_numpy()
        self.auto = self.pchrom != "chrX"
        self.mid = ((self.peaks.start + self.peaks.end) // 2).to_numpy()
        self.train_auto = np.where((self.sp == "train") & self.auto)[0]
        self.chroms = [c for c in pd.unique(self.pchrom) if c != "chrX"]
        B = self.B
        Mb = B[~np.isnan(B).any(axis=1)].T.astype(np.float64)
        self.G_meth, self.has_meth = Mb @ Mb.T, np.ones(n, bool)
        R = pd.read_parquet(P + "rna.parquet")[self.samples.sample15].to_numpy(np.float64)
        self.has_rna = ~np.isnan(R).all(axis=0)
        Mr = np.nan_to_num(R[~np.isnan(R[:, self.has_rna]).any(axis=1)].T)
        self.G_rna = Mr @ Mr.T
        del Mb, Mr, R
        probes = pd.read_csv(P + "arrays/probes.tsv", sep="\t")
        Bc = np.nan_to_num(B - np.nanmean(B, axis=1, keepdims=True))  # a missing beta takes the probe's mean over all tumors
        self.Bc = torch.tensor(np.vstack([Bc, np.zeros((1, n), np.float32)]), device=dev, dtype=torch.float32)
        self.by_chrom = {c: (g.index.to_numpy(), g.pos.to_numpy()) for c, g in probes.groupby("chrom", sort=False)}
        self.inputs, self.GC, self.GT, self.extra, self.local = {}, {}, {}, {}, {}
        self.eye = torch.eye(n, device=dev, dtype=torch.float64)

    # ---------- tumor-level kernels ----------
    def center_kernel(self, G, has, tr):
        """Kernel from an uncentered Gram matrix, centered on the training tumors tr that have data and scaled to a
        mean diagonal of 1 over them. Tumors without data get a zero row and column (20_kernel_ridge.py)."""
        trh = tr[has[tr]]
        C = np.eye(self.n)
        C[:, trh] -= 1 / len(trh)
        K = C @ G @ C.T
        K *= np.outer(has, has)
        return K / np.mean(np.diag(K)[trh])

    def add_input(self, name, M):
        """Register a peaks x tumors matrix as a source of the tumor's own accessibility."""
        Mc = M - M.mean(axis=1, keepdims=True)  # per-peak constants vanish when a kernel is centered on training tumors
        self.inputs[name] = torch.tensor(np.vstack([Mc, np.zeros((1, self.n), np.float32)]), device=self.dev)
        for c in self.chroms:
            r = torch.tensor(self.train_auto[self.pchrom[self.train_auto] == c], device=self.dev)
            self.GC[name, c] = sum(((x := self.inputs[name][r[s:s + 20000]].double()).T @ x for s in range(0, len(r), 20000)), torch.zeros((self.n, self.n), device=self.dev, dtype=torch.float64))
        self.GT[name] = sum(self.GC[name, c] for c in self.chroms)

    def add_local(self, name, M, rows_of):
        """Register per-peak features. M: features x tumors, centered per feature, 0 where a tumor has no value.
        rows_of: peak index -> array of rows of M (may be empty)."""
        self.local[name] = (torch.tensor(np.vstack([M, np.zeros((1, self.n))]), device=self.dev, dtype=torch.float32), rows_of)

    def centering(self, tr, within_type):
        """Matrix that subtracts from every tumor the mean of the training tumors (all, or those of its cancer type)."""
        C = np.eye(self.n)
        for j in range(self.n):
            ref = tr[self.ctype[tr] == self.ctype[j]] if within_type else tr
            ref = ref if len(ref) else tr
            C[j, ref] -= 1 / len(ref)
        return torch.tensor(C, device=self.dev)

    def block(self, Z, tr):
        """Covariates standardized on the training tumors; a missing value becomes the training mean."""
        sd = np.nanstd(Z[tr], axis=0)
        return np.nan_to_num((Z - np.nanmean(Z[tr], axis=0)) / np.where(sd > 0, sd, 1))

    # ---------- windows ----------
    def probe_window(self, pk):
        lo, hi = np.zeros(len(pk), int), np.zeros(len(pk), int)
        for c in np.unique(self.pchrom[pk]):
            if c in self.by_chrom:
                m, (ix, pos) = self.pchrom[pk] == c, self.by_chrom[c]
                lo[m], hi[m] = ix[0] + np.searchsorted(pos, self.mid[pk[m]] - HALF, "left"), ix[0] + np.searchsorted(pos, self.mid[pk[m]] + HALF, "right")
        return lo, hi

    def peak_window(self, pk, half):
        lo, hi = np.zeros(len(pk), int), np.zeros(len(pk), int)
        for c in np.unique(self.pchrom[pk]):
            rows = np.where(self.pchrom == c)[0]
            m = self.pchrom[pk] == c
            lo[m], hi[m] = rows[0] + np.searchsorted(self.mid[rows], self.mid[pk[m]] - half, "left"), rows[0] + np.searchsorted(self.mid[rows], self.mid[pk[m]] + half, "right")
        return lo, hi

    @staticmethod
    def center_scale(G, tr):
        u = G[:, :, tr].mean(dim=2, keepdim=True)
        G = G - u - u.transpose(1, 2) + G[:, tr][:, :, tr].mean(dim=(1, 2), keepdim=True)
        d = torch.diagonal(G, dim1=1, dim2=2)[:, tr].mean(dim=1).clamp(min=1e-12)
        return G / d[:, None, None]

    # ---------- the solver ----------
    def predict(self, pk, Yt, cn, configs, splits=None, batch=192, half_reg=10_000):
        """Out-of-split predictions (len(pk), n_tumors) for each config; tumors in no test part stay NaN.
        Yt       peaks x tumors target matrix (rows indexed by pk).
        configs  dicts with optional keys: wm, wr, th (cis kernel), own = (input name, within-type centering?, weight),
                 reg = (input name, theta) for the neighbors within half_reg, extra = [(covariate block name, weight)],
                 loc = (per-peak feature set name, weight).
                 A covariate block is a tumors x k array, or a function of the scored chromosome that returns one."""
        dev, n, A = self.dev, self.n, self.A
        splits = self.splits if splits is None else splits
        out = [np.full((len(pk), n), np.nan, np.float32) for _ in configs]
        use_cis = any(c.get("th", 0) > 0 for c in configs)
        regs = sorted({c["reg"][0] for c in configs if c.get("reg")})
        owns = sorted({c["own"][:2] for c in configs if c.get("own")})
        exs = sorted({e[0] for c in configs for e in c.get("extra", [])})
        locs = sorted({c["loc"][0] for c in configs if c.get("loc")})
        TRt, TEt = [torch.tensor(tr, device=dev) for tr, _ in splits], [torch.tensor(te, device=dev) for _, te in splits]
        base = [type_purity(self.samples, tr) for tr, _ in splits]
        cov = [torch.tensor((b / A) @ b.T, device=dev) for b in base]
        KM = [torch.tensor(self.center_kernel(self.G_meth, self.has_meth, tr), device=dev) for tr, _ in splits]
        KR = [torch.tensor(self.center_kernel(self.G_rna, self.has_rna, tr), device=dev) for tr, _ in splits]
        CEN = {wt: [self.centering(tr, wt) for tr, _ in splits] for wt in {o[1] for o in owns}}
        for c in pd.unique(self.pchrom[pk]):
            KO = {}
            for inp, wt in owns:
                G = self.GT[inp] - self.GC[inp, c]
                KO[inp, wt] = [(lambda K, tr: K / torch.diagonal(K)[tr].mean())(CEN[wt][i] @ G @ CEN[wt][i].T, TRt[i]) for i in range(len(splits))]
            KX = {}
            for e in exs:
                Z = self.extra[e](c) if callable(self.extra[e]) else self.extra[e]
                KX[e] = [torch.tensor((lambda z: z @ z.T)(self.block(Z, tr)), device=dev) for tr, _ in splits]
            sel = np.where(self.pchrom[pk] == c)[0]
            sel = sel[np.argsort(self.mid[pk[sel]])]
            s = 0
            while s < len(sel):
                pos = sel[s:s + batch]
                if use_cis:
                    lo, hi = self.probe_window(pk[pos])
                    if int((hi - lo).max()) * len(pos) > 400000:
                        pos = pos[:max(8, 400000 // int((hi - lo).max()))]
                        lo, hi = self.probe_window(pk[pos])
                    m = max(int((hi - lo).max()), 1)
                    ar = np.arange(m)[None, :]
                    X = self.Bc[torch.tensor(np.where(ar < (hi - lo)[:, None], lo[:, None] + ar, self.B.shape[0]), device=dev)]
                    Gcis = torch.einsum("bmi,bmj->bij", X, X).double()
                s += len(pos)
                Greg = {}
                for inp in regs:
                    lo, hi = self.peak_window(pk[pos], half_reg)
                    ar = lo[:, None] + np.arange(max(int((hi - lo).max()), 1))[None, :]
                    ar = np.where((ar < hi[:, None]) & (ar != pk[pos][:, None]), ar, len(self.Y))  # the scored peak itself is left out
                    X = self.inputs[inp][torch.tensor(ar, device=dev)]
                    Greg[inp] = torch.einsum("bmi,bmj->bij", X, X).double()
                Gloc = {}
                for nm in locs:
                    Mt, rows_of = self.local[nm]
                    lst = [rows_of[int(q)] for q in pk[pos]]
                    ar = np.full((len(pos), max(max(len(a) for a in lst), 1)), Mt.shape[0] - 1)
                    for k, a in enumerate(lst):
                        ar[k, :len(a)] = a
                    X = Mt[torch.tensor(ar, device=dev)]
                    Gloc[nm] = torch.einsum("bmi,bmj->bij", X, X).double()
                x = np.where((self.idx[pk[pos]] >= 0)[:, :, None], self.B[np.maximum(self.idx[pk[pos]], 0)], np.nan)
                if cn:
                    x = np.concatenate([x, self.CN[pk[pos]][:, None, :]], axis=1)
                x = torch.tensor(x, device=dev, dtype=torch.float64)
                y = torch.tensor(Yt[pk[pos]], device=dev, dtype=torch.float64)
                for i in range(len(splits)):
                    tr, te = TRt[i], TEt[i]
                    xc = torch.nan_to_num(x - x[:, :, tr].nanmean(dim=2, keepdim=True))
                    K0 = cov[i][None] + torch.einsum("bki,bkj->bij", xc, xc) / A
                    Kc = self.center_scale(Gcis, tr) if use_cis else None
                    Kn = {inp: self.center_scale(Greg[inp], tr) for inp in regs}
                    Kl = {nm: self.center_scale(Gloc[nm], tr) for nm in locs}
                    ytr = y[:, tr]
                    ybar = ytr.mean(dim=1, keepdim=True)
                    for j, cf in enumerate(configs):
                        K = K0
                        if cf.get("wm", 0) > 0:
                            K = K + cf["wm"] * KM[i][None]
                        if cf.get("wr", 0) > 0:
                            K = K + cf["wr"] * KR[i][None]
                        if cf.get("th", 0) > 0:
                            K = K + cf["th"] * Kc
                        if cf.get("own"):
                            K = K + cf["own"][2] * KO[cf["own"][:2]][i][None]
                        if cf.get("reg") and cf["reg"][1] > 0:
                            K = K + cf["reg"][1] * Kn[cf["reg"][0]]
                        if cf.get("loc") and cf["loc"][1] > 0:
                            K = K + cf["loc"][1] * Kl[cf["loc"][0]]
                        for e, w in cf.get("extra", []):
                            K = K + w * KX[e][i][None]
                        a = torch.linalg.solve(K[:, tr][:, :, tr] + self.eye[tr][:, tr], (ytr - ybar)[:, :, None])
                        out[j][np.ix_(pos, splits[i][1])] = ((K[:, te][:, :, tr] @ a)[:, :, 0] + ybar).cpu().numpy()
        return out
