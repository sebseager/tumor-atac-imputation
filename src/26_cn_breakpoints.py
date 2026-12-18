# Does accessibility step at copy-number breakpoints? A test of DNA dosage at the scale of single peaks.
# Run from the repo root: .venv/bin/python src/26_cn_breakpoints.py   (about 1 minute, CPU)
#
# 25_copy_number.py shows that accessibility follows copy number across tumors, for whole chromosomes and for single
# peaks. That leaves open whether the link is the dosage of the DNA template or a tumor-wide or domain-wide state that
# accompanies copy-number change. Dosage makes a sharp prediction: at the boundary between two copy-number segments
# of one tumor, accessibility must change by the full amount within the distance between two peaks, and stay flat on
# either side. No model is fit, so all peaks are used.
#
# Breakpoints: in each tumor's masked copy-number segments (06_copy_number_arrays.py), two adjacent segments on one
# chromosome, each at least 1 Mb long with at least 100 array probes, at most 100 kb apart, whose segment means
# (log2 ratios) differ by at least MIN_STEP. The breakpoint is the middle of the gap. Peaks in the gap are left out.
# Accessibility: z = the tumor's accessibility at a peak minus the mean of the other tumors of its cancer type.
# For each breakpoint, z of the peaks within 1 Mb is taken relative to the low-copy side 0.2 to 1 Mb away (the
# baseline), and regressed through the origin on the size of the copy-number step, per bin of signed distance
# (negative = low-copy side). The result is the change in accessibility per unit of copy-number log ratio, by
# distance from the breakpoint. The bins of the baseline are near zero by construction.
# expected: the same quantity if every read scaled with copy number, 1 - 2^(floor - y) per peak, which allows for
#           the pseudo-count in the normalization (25_copy_number.py).
# placebo:  the same breakpoints scored with z of another random tumor of the same cancer type (the tumor with the
#           breakpoint is left out of that tumor's cancer-type mean, which it would otherwise shift).
# The summary also splits breakpoints into gains (low-copy side within 0.1 of copy-neutral) and losses (high-copy
# side within 0.1 of copy-neutral).
# Intervals: 1,000 resamples of tumors. Peaks and breakpoints are treated as fixed within a tumor.
# Reads the segment files in data/raw/copy_number/ with their index files.tsv and data/processed/cn_samples.tsv
#       (all from 06_copy_number_arrays.py), and the accessibility matrix through common.load.
# Writes data/processed/cn_breakpoints.tsv (profile, drawn by 43_figures.py) and cn_breakpoints_summary.tsv
import numpy as np
import pandas as pd

from common import P, load

RAW = "data/raw/copy_number/"
MIN_STEP, MIN_LEN, MIN_PROBES, MAX_GAP, REACH = 0.2, 1_000_000, 100, 100_000, 1_000_000
EDGES = np.array([-1000, -700, -400, -200, -100, -50, -25, -10, 0, 10, 25, 50, 100, 200, 400, 700, 1000]) * 1000
BASE = EDGES[1:] <= -200_000  # bins of the baseline: low-copy side, 0.2 to 1 Mb away
rng = np.random.default_rng(0)

samples, peaks, Y, B, idx, offset, dist = load()
ctype = samples.cancer_type.to_numpy(dtype=str)
info = pd.read_csv(P + "cn_samples.tsv", sep="\t").set_index("sample15")
files = pd.read_csv(RAW + "files.tsv", sep="\t").drop_duplicates("file_name").set_index("file_name")
mid = ((peaks.start + peaks.end) // 2).to_numpy()
chrom = peaks.chrom.to_numpy()
rows_of = {c: np.where(chrom == c)[0] for c in np.unique(chrom)}
rows_of = {c: r[np.argsort(mid[r], kind="stable")] for c, r in rows_of.items()}  # by position within a chromosome
types = sorted(set(ctype))
S = np.column_stack([Y[:, ctype == t].sum(axis=1, dtype=np.float64) for t in types])  # (peaks, types) sums
n_type = np.array([(ctype == t).sum() for t in types])
floor = float(Y.min())
expected = np.concatenate([(1 - 2.0 ** (floor - Y[s:s + 50000].astype(np.float64))).mean(axis=1) for s in range(0, len(Y), 50000)])


def z_of(rows, j, without=None):
    """Accessibility of tumor j at the peaks rows, minus the mean of the other tumors of its cancer type
    (also leaving out the tumor without, if given)."""
    k = types.index(ctype[j])
    y = Y[rows, j].astype(np.float64)
    if without is None:
        return y - (S[rows, k] - y) / (n_type[k] - 1)
    return y - (S[rows, k] - y - Y[rows, without]) / (n_type[k] - 2)


nb = len(EDGES) - 1
keys = ["obs", "placebo", "exp", "den", "n", "obs_gain", "exp_gain", "obs_loss", "exp_loss"]
per_tumor = {k: np.zeros((len(samples), nb)) for k in keys}  # sums over a tumor's breakpoints, per distance bin
n_break = np.zeros(len(samples), int)
steps, n_kind = [], {"gain": 0, "loss": 0}
for j, s15 in enumerate(samples.sample15):
    if n_type[types.index(ctype[j])] < 3 or s15 not in info.index or not isinstance(info.file_name[s15], str):
        continue
    seg = pd.read_csv(RAW + files.file_id[info.file_name[s15]] + ".seg.txt", sep="\t")
    others = np.where((ctype == ctype[j]) & (np.arange(len(samples)) != j))[0]
    seg["chrom"] = "chr" + seg.Chromosome.astype(str)
    for c, g in seg.groupby("chrom"):
        if c not in rows_of:
            continue
        g = g.sort_values("Start")
        st, en, val, npr = g.Start.to_numpy(), g.End.to_numpy(), g.Segment_Mean.to_numpy(), g.Num_Probes.to_numpy()
        ok = (en - st >= MIN_LEN) & (npr >= MIN_PROBES)
        for a in np.where(ok[:-1] & ok[1:] & (st[1:] - en[:-1] <= MAX_GAP) & (np.abs(val[1:] - val[:-1]) >= MIN_STEP))[0]:
            step, bp = val[a + 1] - val[a], (en[a] + st[a + 1]) / 2
            r = rows_of[c]
            r = r[np.searchsorted(mid[r], bp - REACH):np.searchsorted(mid[r], bp + REACH, "right")]
            r = r[(mid[r] < en[a]) | (mid[r] > st[a + 1])]  # not in the gap
            d = (mid[r] - bp) * np.sign(step)  # negative = low-copy side
            b = np.digitize(d, EDGES) - 1
            keep = (b >= 0) & (b < nb)
            r, b = r[keep], b[keep]
            if BASE[b].sum() < 5:
                continue
            z, zp = z_of(r, j), z_of(r, rng.choice(others), without=j)
            z, zp = z - z[BASE[b]].mean(), zp - zp[BASE[b]].mean()
            # each bin enters as its mean over peaks, so a breakpoint in a peak-dense region does not weigh more
            cnt = np.bincount(b, minlength=nb)
            has = cnt > 0
            mean = lambda v: np.bincount(b, weights=v, minlength=nb)[has] / cnt[has]
            per_tumor["obs"][j, has] += mean(z) * abs(step)
            per_tumor["placebo"][j, has] += mean(zp) * abs(step)
            per_tumor["exp"][j, has] += mean(expected[r]) * step ** 2
            per_tumor["den"][j, has] += step ** 2
            per_tumor["n"][j] += cnt
            kind = "gain" if abs(min(val[a], val[a + 1])) < 0.1 else "loss" if abs(max(val[a], val[a + 1])) < 0.1 else None
            if kind:
                per_tumor["obs_" + kind][j, has] += mean(z) * abs(step)
                per_tumor["exp_" + kind][j, has] += mean(expected[r]) * step ** 2
                n_kind[kind] += 1
            n_break[j] += 1
            steps.append(abs(step))
print(f"breakpoints: {n_break.sum()} in {(n_break > 0).sum()} tumors | |step| median {np.median(steps):.2f}, "
      f"5th to 95th percentile {np.percentile(steps, 5):.2f} to {np.percentile(steps, 95):.2f}")

W = np.ones((len(samples), 1001))
W[:, 1:] = rng.multinomial(len(samples), np.full(len(samples), 1 / len(samples)), 1000).T
tot = {k: W.T @ v for k, v in per_tumor.items()}  # (1 + resamples, bins)
ci = lambda v: (float(np.percentile(v[1:], 2.5)), float(np.percentile(v[1:], 97.5)))
rows = []
for b in range(nb):
    row = {"bin_start_kb": EDGES[b] // 1000, "bin_end_kb": EDGES[b + 1] // 1000, "baseline": bool(BASE[b]), "peak_observations": int(per_tumor["n"][:, b].sum())}
    for k in ["obs", "placebo", "exp"]:
        v = tot[k][:, b] / tot["den"][:, b]
        row[k], (row[k + "_lo"], row[k + "_hi"]) = v[0], ci(v)
    rows.append(row)
prof = pd.DataFrame(rows)
prof.to_csv(P + "cn_breakpoints.tsv", sep="\t", index=False, float_format="%.4f")
pd.set_option("display.width", 250)
print(prof.round(4).to_string(index=False))


def pooled(k, lo, hi):
    """Step per unit copy-number log ratio over the bins from lo to hi kb, for the data and every resample."""
    m = (EDGES[:-1] >= lo * 1000) & (EDGES[1:] <= hi * 1000)
    return tot[k][:, m].sum(axis=1) / tot["den"][:, m].sum(axis=1)


summ = []
for name, v in [("high-copy side, 0 to 10 kb", pooled("obs", 0, 10)), ("high-copy side, 0 to 50 kb", pooled("obs", 0, 50)),
                ("high-copy side, 200 kb to 1 Mb", pooled("obs", 200, 1000)), ("low-copy side, 0 to 10 kb", pooled("obs", -10, 0)),
                ("low-copy side, 0 to 50 kb", pooled("obs", -50, 0)),
                ("ratio: high side 0 to 50 kb / high side 200 kb to 1 Mb", pooled("obs", 0, 50) / pooled("obs", 200, 1000)),
                ("ratio: high side 0 to 10 kb / high side 200 kb to 1 Mb", pooled("obs", 0, 10) / pooled("obs", 200, 1000)),
                ("observed / expected from dosage, high side 0 to 1 Mb", pooled("obs", 0, 1000) / pooled("exp", 0, 1000)),
                ("observed / expected from dosage, gains, high side 0 to 1 Mb", pooled("obs_gain", 0, 1000) / pooled("exp_gain", 0, 1000)),
                ("observed / expected from dosage, losses, high side 0 to 1 Mb", pooled("obs_loss", 0, 1000) / pooled("exp_loss", 0, 1000)),
                ("placebo (other tumor of the type), high side 0 to 1 Mb", pooled("placebo", 0, 1000))]:
    summ.append((name, v[0], *ci(v)))
summ = pd.DataFrame(summ, columns=["quantity", "estimate", "lo", "hi"])
summ.loc[len(summ)] = ("breakpoints", n_break.sum(), np.nan, np.nan)
summ.loc[len(summ)] = ("tumors with a breakpoint", (n_break > 0).sum(), np.nan, np.nan)
summ.loc[len(summ)] = ("breakpoints that are gains", n_kind["gain"], np.nan, np.nan)
summ.loc[len(summ)] = ("breakpoints that are losses", n_kind["loss"], np.nan, np.nan)
summ.to_csv(P + "cn_breakpoints_summary.tsv", sep="\t", index=False, float_format="%.4f", na_rep="NaN")
print(summ.round(4).to_string(index=False))
