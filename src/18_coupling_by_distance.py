# How far does the coupling between a probe's methylation and a peak's accessibility reach?
# Run from the repo root: .venv/bin/python src/18_coupling_by_distance.py   (about 5 minutes, CPU, under 6 GB)
#
# For pairs of one peak and one 450K probe, the within-cancer-type correlation between the peak's accessibility and
# the probe's beta value across tumors, by distance between the two. No model is fit, so all peaks are used.
# Within-cancer-type means what it means for the model scores (common.metrics): both variables are centered within
# cancer type x fold groups of tumors, groups of one tumor are dropped, and a tumor with a missing beta value is
# left out of that pair.
# Distance is the gap from the probe to the nearest edge of the peak, 0 inside (03_probe_coverage.py). Pairs are
# drawn uniformly at random within each distance bin and peak class (promoter or distal), up to N_PAIRS each:
#   bins up to 100 kb   from all pairs of a peak and a probe that far apart
#   "0.1 to 1 Mb"       a random peak and a random probe 0.1 to 1 Mb from it on the same chromosome
#   "other chromosome"  a random peak and a random probe on another chromosome. This is the background: a probe
#                       that cannot act locally still correlates with accessibility through tumor-wide state.
# A correlation that is zero in truth still has mean r^2 of about 1 / (tumors - groups) = 0.0045.
# Intervals: bootstrap over the tumor groups with the resamples of common.boot_weights, the same for every bin,
# so the difference from the background is paired. Pairs are treated as fixed. A resample holds fewer distinct
# groups, which raises the chance level of r^2, so a resampled mean r^2 is biased upward and gets no interval.
# Its difference from the background, where the bias cancels, does.
# Reads the arrays of 05_arrays.py and data/processed/arrays/probes.tsv.
# Writes data/processed/coupling_by_distance.tsv (drawn by 43_figures.py)
import numpy as np
import pandas as pd

from common import P, boot_weights, cells_of, interval, load

N_PAIRS, CHUNK, REACH = 200_000, 20_000, 100_000
EDGES = [1, 250, 500, 1000, 2000, 4001, 10_001, 30_001, REACH + 1]
BIN_NAMES = ["inside peak", "1-250 bp", "250-500 bp", "0.5-1 kb", "1-2 kb", "2-4 kb", "4-10 kb", "10-30 kb", "30-100 kb"]
FAR, BG = "0.1-1 Mb", "other chromosome"
rng = np.random.default_rng(0)

samples, peaks, Y, B, idx, offset, dist = load()
probes = pd.read_csv(P + "arrays/probes.tsv", sep="\t")
assert len(probes) == len(B)
ctype, fold = samples.cancer_type.to_numpy(dtype=str), samples.fold.to_numpy()
cells = [g for g in cells_of(ctype, fold) if len(g) >= 2]
keep = np.concatenate(cells)
G = np.zeros((len(keep), len(cells)))
G[np.arange(len(keep)), np.repeat(np.arange(len(cells)), [len(g) for g in cells])] = 1
Wg = boot_weights(ctype, fold)[[g[0] for g in cells]]  # (groups, 1 + resamples): how often each group is drawn
print(f"{len(keep)} tumors in {len(cells)} groups | {len(peaks)} peaks | {len(probes)} probes")
promoter = peaks.promoter.to_numpy()

# ---------- draw the pairs ----------
strata = {}  # (bin, class) -> (peak rows, probe rows, random keys): the N_PAIRS pairs with the smallest keys


def add(name, pk, pr):
    for cls, m in [("promoter", promoter[pk]), ("distal", ~promoter[pk])]:
        p, q, k = pk[m], pr[m], rng.random(int(m.sum()))
        if (name, cls) in strata:
            p0, q0, k0 = strata[name, cls]
            p, q, k = np.concatenate([p0, p]), np.concatenate([q0, q]), np.concatenate([k0, k])
        o = np.argsort(k)[:N_PAIRS]
        strata[name, cls] = (p[o], q[o], k[o])


totals = {}
for c, pk in peaks.groupby("chrom"):
    rows = pk.index.to_numpy()
    start, last = pk.start.to_numpy(), pk.end.to_numpy() - 1
    pr_rows = np.where(probes.chrom == c)[0]
    pos = probes.pos.to_numpy()[pr_rows].astype(np.int64)
    assert (np.diff(pos) >= 0).all()
    lo, hi = np.searchsorted(pos, start - REACH), np.searchsorted(pos, last + REACH, "right")
    n = hi - lo
    i = np.repeat(np.arange(len(rows)), n)  # peak of each pair
    j = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)  # probe of each pair
    gap = np.maximum(np.maximum(start[i] - pos[j], pos[j] - last[i]), 0)
    b = np.digitize(gap, EDGES)
    for k, name in enumerate(BIN_NAMES):
        m = b == k
        totals[name] = totals.get(name, 0) + int(m.sum())
        add(name, rows[i[m]], pr_rows[j[m]])
    # 0.1 to 1 Mb: per peak, one probe drawn uniformly from the two flanks
    a0, a1 = np.searchsorted(pos, start - 1_000_000), np.searchsorted(pos, start - REACH)
    b0, b1 = np.searchsorted(pos, last + REACH, "right"), np.searchsorted(pos, last + 1_000_000, "right")
    nl, nr = a1 - a0, b1 - b0
    u = (rng.random(len(rows)) * (nl + nr)).astype(np.int64)
    ok = (nl + nr) > 0
    j = np.where(u < nl, a0 + u, b0 + u - nl)[ok]
    add(FAR, rows[ok], pr_rows[j])
    # other chromosome: per peak, one probe drawn uniformly from the other chromosomes
    other = np.where(probes.chrom != c)[0]
    add(BG, rows, other[rng.integers(0, len(other), len(rows))])
print("pairs within 100 kb by bin:", totals)


# ---------- within-type correlation of every pair, for the data and every resample ----------
def group_sums(pk, pr):
    """Sums of squares and products within each tumor group, (pairs, groups) each, for accessibility of peaks pk
    and beta values of probes pr. A tumor with a missing beta value is left out. A group with fewer than two
    tumors left adds nothing."""
    y, b = Y[pk][:, keep].astype(np.float64), B[pr][:, keep].astype(np.float64)
    m = ~np.isnan(b)
    b = np.where(m, b, 0)
    ym = y * m
    ng, sb, sy = m @ G, b @ G, ym @ G
    ok, d = ng >= 2, np.maximum(ng, 1)
    return (np.where(ok, (ym * b) @ G - sy * sb / d, 0), np.where(ok, (b * b) @ G - sb * sb / d, 0), np.where(ok, (ym * y) @ G - sy * sy / d, 0))


stats = {}
for key, (pk, pr, _) in strata.items():
    r0, sum_r, sum_r2, cnt = [], 0, 0, 0
    for s in range(0, len(pk), CHUNK):
        cxy, cxx, cyy = group_sums(pk[s:s + CHUNK], pr[s:s + CHUNK])
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (cxy @ Wg) / np.sqrt((cxx @ Wg) * (cyy @ Wg))  # (pairs, 1 + resamples)
        r[~np.isfinite(r)] = np.nan
        r0.append(r[:, 0])
        sum_r, sum_r2, cnt = sum_r + np.nansum(r, axis=0), sum_r2 + np.nansum(r * r, axis=0), cnt + np.isfinite(r).sum(axis=0)
    r0 = np.concatenate(r0)
    stats[key] = {"n": len(pk), "median_r": float(np.nanmedian(r0)), "mean_r": sum_r / cnt, "mean_r2": sum_r2 / cnt,
                  "frac_r_below_-0.2": float(np.nanmean(r0 < -0.2))}
    print(key, len(pk), f"mean r {stats[key]['mean_r'][0]:+.4f}  mean r2 {stats[key]['mean_r2'][0]:.4f}", flush=True)

rows = []
for (name, cls), s in stats.items():
    bg = stats[BG, cls]
    row = {"bin": name, "peak_class": cls, "pairs": s["n"], "pairs_available": totals.get(name, np.nan), "median_r": s["median_r"],
           "frac_r_below_-0.2": s["frac_r_below_-0.2"]}
    row["mean_r2"] = s["mean_r2"][0]
    for k, v in [("mean_r", s["mean_r"]), ("mean_r_minus_background", s["mean_r"] - bg["mean_r"]),
                 ("mean_r2_minus_background", s["mean_r2"] - bg["mean_r2"])]:
        row[k], (row[k + "_lo"], row[k + "_hi"]) = v[0], interval(v)
    rows.append(row)
res = pd.DataFrame(rows)
res["order"] = res.bin.map({n: k for k, n in enumerate(BIN_NAMES + [FAR, BG])})
res = res.sort_values(["peak_class", "order"]).drop(columns="order")
res.to_csv(P + "coupling_by_distance.tsv", sep="\t", index=False, float_format="%.4f")
pd.set_option("display.width", 250)
print(res.round(4).to_string(index=False))
