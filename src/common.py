# Shared code imported by the numbered scripts: loading of the model arrays, the per-peak ridge solver, the
# evaluation metrics, and the bootstrap over tumor groups. It is not run on its own.
# Reads (through load and load_emb) data/processed/samples.tsv, type_folds.tsv, enformer/peaks.tsv, enformer/emb_mean.npy,
# and arrays/{atac.npy, meth.npy, peak_probes.npz}, written by 02_cohort.py, 04_enformer_embeddings.py, and 05_arrays.py.
# peak_ridge and the bootstrap use a GPU through torch (boot_across_tumor falls back to the CPU).
import os
import warnings

import numpy as np
import pandas as pd

P = "data/processed/"
BINS = ["inside peak", "<1 kb", "1-4 kb", "none within 4 kb"]  # distance from a peak to its nearest probe, as in 03_probe_coverage.py
# Embedding channels are standardized on training peaks, then clipped to +-EMB_CLIP sd. A few channels are almost
# always off (sd about 0.001), so a handful of peaks reach values in the thousands without the clip. That made the
# training loss spike. The clip changes 0.25% of peaks (1 in a million values).
EMB_CLIP = 100
warnings.filterwarnings("ignore", category=RuntimeWarning)  # NaN from zero-variance correlations is intended


def load():
    """samples (with type_fold), peaks, Y (peaks x tumors), B (probes x tumors), idx, offset (peaks x 10 nearest probes), dist. See 05_arrays.py."""
    samples = pd.read_csv(P + "samples.tsv", sep="\t")
    samples["type_fold"] = samples.cancer_type.map(pd.read_csv(P + "type_folds.tsv", sep="\t").set_index("cancer_type").type_fold)
    peaks = pd.read_csv(P + "enformer/peaks.tsv", sep="\t")
    pp = np.load(P + "arrays/peak_probes.npz")
    d = pp["dist"]
    peaks["bin"] = np.select([d == 0, (d > 0) & (d < 1000), d >= 1000], BINS[:3], default=BINS[3])
    peaks["promoter"] = peaks.annotation == "Promoter"
    return samples, peaks, np.load(P + "arrays/atac.npy"), np.load(P + "arrays/meth.npy"), pp["idx"], pp["offset"], d


def load_emb(peaks):
    """(emb, have). emb: (n_peaks, 3072) float16 mean-of-4-bins Enformer embeddings in peaks.tsv order.
    have[i] is False for peaks not extracted yet (only while 04_enformer_embeddings.py is still running)."""
    if os.path.exists(P + "enformer/emb_mean.npy"):
        return np.load(P + "enformer/emb_mean.npy", mmap_mode="r"), np.ones(len(peaks), bool)
    emb = np.zeros((len(peaks), 3072), np.float16)
    have = np.zeros(len(peaks), bool)
    for c in peaks.chrom.unique():
        rows = np.where(peaks.chrom == c)[0]
        paths = [P + f"enformer/{c}/shard_{k:04d}.npy" for k in range((len(rows) + 999) // 1000)]
        if all(os.path.exists(p) for p in paths):
            emb[rows] = np.concatenate([np.load(p).astype(np.float32).mean(axis=1) for p in paths])
            have[rows] = True
    print(f"WARNING: emb_mean.npy missing, PARTIAL embeddings for {have.sum()} of {len(peaks)} peaks (development only)")
    return emb, have


def load_preds(D, fold, names):
    """{model: (test peaks x tumors) float64 out-of-fold predictions} for the models in names that have files in D.
    Baselines are one file ({model}.npy). Networks are one file per fold ({model}.f{fold}.npy), assembled here."""
    import sys
    preds = {}
    for m in names:
        if os.path.exists(D + m + ".npy"):
            preds[m] = np.load(D + m + ".npy").astype(np.float64)
        elif any(os.path.exists(D + f"{m}.f{f}.npy") for f in range(5)):
            missing = [f for f in range(5) if not os.path.exists(D + f"{m}.f{f}.npy")]
            if missing:
                sys.exit(f"ERROR: {m} has predictions for some folds but not {missing} in {D}")
            parts = [np.load(D + f"{m}.f{f}.npy") for f in range(5)]
            preds[m] = np.full((len(parts[0]), len(fold)), np.nan)
            for f in range(5):
                preds[m][:, fold == f] = parts[f]
        if m in preds:
            assert np.isfinite(preds[m]).all(), m
    return preds


def meth_pcs(B, tr, n_pc=20):
    """Top methylation PCs for every tumor, fit on the training tumors tr only: PCA of the 20,000 most variable
    probes (variance over training tumors, probes with no missing value). Returns (scores scaled to unit sd over
    training tumors, what is needed to project a new tumor). Used by the network and by the linear models."""
    full = np.where(~np.isnan(B).any(axis=1))[0]
    top = full[np.argsort(B[full][:, tr].var(axis=1))[-20000:]]
    M = B[top].T.astype(np.float64)
    M -= M[tr].mean(axis=0)
    _, _, Vt = np.linalg.svd(M[tr], full_matrices=False)
    pc = M @ Vt[:n_pc].T
    sd = pc[tr].std(axis=0)
    return pc / sd, {"probe_rows": top, "mean": B[top][:, tr].mean(axis=1), "components": Vt[:n_pc], "score_sd": sd}


def rna_pcs(R, tr, n_pc=20):
    """Top RNA-seq PCs for every tumor, fit on the training tumors tr only: PCA of log2 expression of the 5,000 most
    variable genes (variance over the training tumors, genes with a value in every tumor that has RNA-seq). Scores
    are scaled to unit sd over the training tumors. R is genes x tumors (07_rna.py), with an all-NaN column for a
    tumor with no RNA-seq. Such a tumor is left out of the fit and gets the training median of each score."""
    has = ~np.isnan(R).all(axis=0)
    R = R[~np.isnan(R[:, has]).any(axis=1)]
    tr = tr[has[tr]]
    top = np.argsort(R[:, tr].var(axis=1))[-5000:]
    M = R[top].T.copy()
    M -= M[tr].mean(axis=0)
    _, _, Vt = np.linalg.svd(M[tr], full_matrices=False)
    pc = np.where(has[:, None], M, 0) @ Vt[:n_pc].T
    pc /= pc[tr].std(axis=0)
    pc[~has] = np.median(pc[tr], axis=0)
    return pc


def type_purity(samples, tr):
    """Cancer-type one-hot and purity for every tumor, standardized on the training tumors tr. A missing purity
    becomes the training median. Covariates of the per-peak ridge models."""
    ctype, purity = samples.cancer_type.to_numpy(dtype=str), samples.purity.to_numpy()
    onehot = (ctype[:, None] == np.array(sorted(set(ctype)))[None, :]).astype(float)
    cov = np.column_stack([onehot, np.where(np.isnan(purity), np.nanmedian(purity[tr]), purity)])
    sd = cov[tr].std(axis=0)
    return (cov - cov[tr].mean(axis=0)) / np.where(sd == 0, 1, sd)


def peak_ridge(Yrows, fold, cov, pen_cov, feats=None, pen_feat=1.0, permute=False, seed=0, batch=2048):
    """Out-of-fold ridge fit separately for each peak, across training tumors. Returns (n_peaks, n_tumors) float32.
    Yrows   (n_peaks, n_tumors) accessibility of the peaks to fit.
    cov     one (n_tumors, c) covariate matrix per fold, already standardized on that fold's training tumors.
    pen_cov (c,) ridge penalty of each covariate column.
    feats   optional function: positions into Yrows -> (len(positions), k, n_tumors) features that differ by peak
            (probe betas, local copy number). NaN = missing value or no such feature at this peak. They are centered
            on the training tumors and not scaled (scaling by the training sd makes near-constant probes explode in
            held-out tumors). A missing value becomes the training mean. Penalty pen_feat for all.
    permute shuffles accessibility among training tumors (control)."""
    import torch
    dev = "cuda"
    rng = np.random.default_rng(seed)
    out = np.empty(Yrows.shape, np.float32)
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        c = torch.tensor(cov[f], device=dev, dtype=torch.float64)
        perm = rng.permutation(len(tr)) if permute else np.arange(len(tr))
        for s in range(0, len(Yrows), batch):
            pos = np.arange(s, min(s + batch, len(Yrows)))
            Z, pen = c.expand(len(pos), -1, -1), torch.tensor(pen_cov, device=dev, dtype=torch.float64)
            if feats is not None:
                x = torch.tensor(feats(pos), device=dev, dtype=torch.float64)  # (peaks, k, tumors)
                x = torch.nan_to_num(x - x[:, :, tr].nanmean(dim=2, keepdim=True))
                Z = torch.cat([Z, x.transpose(1, 2)], dim=2)
                pen = torch.cat([pen, torch.full((x.shape[1],), float(pen_feat), device=dev, dtype=torch.float64)])
            y = torch.tensor(Yrows[pos][:, tr[perm]], device=dev, dtype=torch.float64)
            ybar = y.mean(dim=1, keepdim=True)
            Ztr = Z[:, tr]
            w = torch.linalg.solve(Ztr.transpose(1, 2) @ Ztr + torch.diag(pen), Ztr.transpose(1, 2) @ (y - ybar)[:, :, None])
            out[np.ix_(pos, te)] = ((Z[:, te] @ w)[:, :, 0] + ybar).cpu().numpy()
    return out


def rowcorr(A, C):
    """Pearson r between matching rows of A and C. NaN where either row has zero variance."""
    A = A - A.mean(axis=1, keepdims=True)
    C = C - C.mean(axis=1, keepdims=True)
    return (A * C).sum(axis=1) / np.sqrt((A ** 2).sum(axis=1) * (C ** 2).sum(axis=1))


def rowr2(pred, y):
    """R^2 (fraction of variance explained) of each row of y by the matching row of pred."""
    return 1 - ((y - pred) ** 2).sum(axis=1) / ((y - y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)


def cells_of(ctype, fold):
    """Cancer type x fold groups of held-out tumors, as a list of tumor index arrays."""
    cell = pd.Series([f"{t}_{f}" for t, f in zip(ctype, fold)])
    return [np.where(cell == g)[0] for g in cell.unique()]


def partial_r(cxy, cxx, cyy, cxz, cyz, czz):
    """Correlation of x and y after regressing z out of both, from sums of squares and products of centered values.
    Where z does not vary it is the plain correlation."""
    ok = czz > 0
    d = np.where(ok, czz, 1) if isinstance(czz, np.ndarray) else czz.clamp(min=1e-300)
    bx, by = cxz / d * ok, cyz / d * ok
    return (cxy - bx * cyz) / ((cxx - bx * cxz) * (cyy - by * cyz)) ** 0.5


def metrics(pred, y, ctype, fold, z=None):
    """Per-unit metric vectors for pred and y (peaks x tumors, out-of-fold predictions).
    Across peaks, one value per tumor: raw, after subtracting each peak's mean over all tumors (meansub), and after
    subtracting each peak's mean over the tumors of the same held-out fold (foldc).
    Across tumors, one value per peak: raw, centered within the held-out fold (foldc), and centered within
    (cancer type, fold) cells of held-out tumors (within_type; cells with one tumor are dropped).
    The foldc versions matter when whole cancer types are held out: a mean over all tumors then mixes tumors
    predicted by different models from different training types, which biases meansub and the raw across-tumor r.
    With z (peaks x tumors, local copy number), within_type_cn_r is the within-type r as a partial correlation given
    z: prediction, truth, and z are centered within the same cells, and z is regressed out of prediction and truth.
    r is NaN where the prediction has no variation."""
    pm, ym = pred - pred.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
    pf, yf = pred.copy(), y.copy()
    for f in np.unique(fold):
        pf[:, fold == f] -= pf[:, fold == f].mean(axis=1, keepdims=True)
        yf[:, fold == f] -= yf[:, fold == f].mean(axis=1, keepdims=True)
    cells = [g for g in cells_of(ctype, fold) if len(g) >= 2]
    pc, yc = pred.copy(), y.copy()
    for g in cells:
        pc[:, g] -= pc[:, g].mean(axis=1, keepdims=True)
        yc[:, g] -= yc[:, g].mean(axis=1, keepdims=True)
    keep = np.concatenate(cells)
    pc, yc = pc[:, keep], yc[:, keep]
    extra = {}
    if z is not None:
        zc = z.copy()
        for g in cells:
            zc[:, g] -= zc[:, g].mean(axis=1, keepdims=True)
        zc = zc[:, keep]
        s = lambda a, b: (a * b).sum(axis=1)
        r = partial_r(s(pc, yc), s(pc, pc), s(yc, yc), s(pc, zc), s(yc, zc), s(zc, zc))
        extra["within_type_cn_r"] = np.where(np.isfinite(r), r, np.nan)
    return {**extra,
        "across_peak_r": rowcorr(pred.T, y.T), "across_peak_r2": rowr2(pred.T, y.T),
        "across_peak_meansub_r": rowcorr(pm.T, ym.T), "across_peak_meansub_r2": rowr2(pm.T, ym.T),
        "across_peak_foldc_r": rowcorr(pf.T, yf.T), "across_peak_foldc_r2": rowr2(pf.T, yf.T),
        "across_tumor_r": rowcorr(pred, y), "across_tumor_r2": rowr2(pred, y),
        "across_tumor_foldc_r": rowcorr(pf, yf), "across_tumor_foldc_r2": rowr2(pf, yf),
        "within_type_r": rowcorr(pc, yc), "within_type_r2": rowr2(pc, yc),
    }


# ---------- intervals: bootstrap over tumor groups ----------
# Every peak is scored on the same held-out tumors, so resampling peaks understates the uncertainty of an
# across-tumor metric (by a factor of 8 to 14 here). The sampling unit is the tumor. Tumors are resampled as whole
# cancer type x fold groups, because within-type centering needs whole groups. Peaks are treated as fixed.
def boot_weights(ctype, fold, n_boot=1000, seed=0):
    """(n_tumors, 1 + n_boot) resample counts. Column 0 is all ones (the tumors as observed). Every other column
    draws the cancer type x fold groups with replacement: a tumor's count is how often its group was drawn."""
    cells = cells_of(ctype, fold)
    rng = np.random.default_rng(seed)
    W = np.ones((len(ctype), 1 + n_boot))
    for b in range(1, 1 + n_boot):
        for g, k in zip(cells, np.bincount(rng.integers(0, len(cells), len(cells)), minlength=len(cells))):
            W[g, b] = k
    return W


def _nanmedian0(M):
    """Median over dim 0 of a torch matrix, ignoring NaN, averaging the two middle values as numpy does."""
    s = M.sort(dim=0).values  # NaN sorts last
    n = (~M.isnan()).sum(dim=0)
    lo, hi = ((n - 1) // 2).clamp(min=0), (n // 2).clamp(max=M.shape[0] - 1)
    med = (s.gather(0, lo[None]) + s.gather(0, hi[None]))[0] / 2
    med[n == 0] = float("nan")
    return med


def boot_across_tumor(pred, y, ctype, fold, W, masks, z=None, batch=200):
    """Medians over peaks of the across-tumor metrics, for every column of resample counts W (see boot_weights).
    masks: {name: boolean mask over peaks}. Returns {metric: {name: (n_columns,) array}}. Column 0 reproduces
    metrics(). Per resample, every sum over tumors is weighted by the counts, and means are recomputed.
    z (local copy number) adds within_type_cn_r, as in metrics()."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = lambda a: torch.tensor(np.asarray(a, dtype=np.float64), device=dev)
    cells = [g for g in cells_of(ctype, fold) if len(g) >= 2]
    keep = np.concatenate(cells)
    X, Y = pred - pred.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)  # centering first keeps the sums exact
    Xc, Yc = pred.copy(), y.copy()
    for g in cells:  # a group's tumors share one count, so its weighted mean is its plain mean
        Xc[:, g] -= Xc[:, g].mean(axis=1, keepdims=True)
        Yc[:, g] -= Yc[:, g].mean(axis=1, keepdims=True)
    X, Y, Xc, Yc, E2 = t(X), t(Y), t(Xc[:, keep]), t(Yc[:, keep]), t((y - pred) ** 2)
    rows = {k: torch.tensor(np.where(m)[0], device=dev) for k, m in masks.items()}
    folds = [torch.tensor(np.where(fold == f)[0], device=dev) for f in np.unique(fold)]
    keys = ["across_tumor_r", "across_tumor_r2", "across_tumor_foldc_r", "across_tumor_foldc_r2", "within_type_r", "within_type_r2"]
    if z is not None:
        keys.append("within_type_cn_r")
        Zc = z.copy()
        for g in cells:
            Zc[:, g] -= Zc[:, g].mean(axis=1, keepdims=True)
        Zc = t(Zc[:, keep])
    out = {k: {g: [] for g in masks} for k in keys}

    def centered_sums(cols, Wb):
        """Sums of squares and products about the weighted mean of the tumors cols."""
        w = Wb[cols]
        n = w.sum(dim=0).clamp(min=1)  # a fold with no group drawn adds zero
        x, yy = X[:, cols], Y[:, cols]
        sx, sy = x @ w, yy @ w
        return (x * yy) @ w - sx * sy / n, (x * x) @ w - sx * sx / n, (yy * yy) @ w - sy * sy / n

    for s in range(0, W.shape[1], batch):
        Wb = t(W[:, s:s + batch])
        cxy, cxx, cyy = centered_sums(torch.arange(X.shape[1], device=dev), Wb)
        res = {"across_tumor_r": cxy / (cxx * cyy).sqrt(), "across_tumor_r2": 1 - (E2 @ Wb) / cyy}
        cxy, cxx, cyy = [sum(v) for v in zip(*[centered_sums(f, Wb) for f in folds])]
        res["across_tumor_foldc_r"], res["across_tumor_foldc_r2"] = cxy / (cxx * cyy).sqrt(), 1 - (cxx - 2 * cxy + cyy) / cyy
        cxy, cxx, cyy = (Xc * Yc) @ Wb[keep], (Xc * Xc) @ Wb[keep], (Yc * Yc) @ Wb[keep]
        res["within_type_r"], res["within_type_r2"] = cxy / (cxx * cyy).sqrt(), 1 - (cxx - 2 * cxy + cyy) / cyy
        if z is not None:
            res["within_type_cn_r"] = partial_r(cxy, cxx, cyy, (Xc * Zc) @ Wb[keep], (Yc * Zc) @ Wb[keep], (Zc * Zc) @ Wb[keep])
        for k in keys:
            res[k][~torch.isfinite(res[k])] = float("nan")
            for g, r in rows.items():
                out[k][g].append(_nanmedian0(res[k][r]).cpu().numpy())
    return {k: {g: np.concatenate(v) for g, v in d.items()} for k, d in out.items()}


def boot_median(v, W):
    """Median of the per-tumor values v for every column of resample counts W, ignoring NaN."""
    return np.array([np.nanmedian(np.repeat(v, W[:, b].astype(int))) for b in range(W.shape[1])])


def interval(boot):
    """95% percentile interval from the resampled columns (column 0, the observed data, is left out)."""
    b = boot[1:]
    return (np.nan, np.nan) if np.isnan(b).all() else (float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5)))
