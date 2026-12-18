# Multi-region colorectal data (Heide et al. 2022): how much of an accessibility pattern do two regions of one tumor
# share, and what does a cross-assay comparison lose when the two assays come from different tissue?
# Run from the repo root: .venv/bin/python -I src/31_colorectal_regions.py [--simulate]   (about 5 minutes)
# Reads  data/raw/heide2022/ (01_download.sh; Mendeley Data 10.17632/7wx3chtsxx.2, CC BY-NC 3.0): data_matrix.rds (raw
#        ATAC-seq insertion counts, peaks x samples), allgenes.vsd.ensembl.rds (variance-stabilized expression),
#        Supplementary Table 2 (tissue type per sample), and data/raw/gencode/ (TSS positions).
# Each cancer has regions A to D, with single glands and small bulks sampled from each. Nuclei of a gland went to
# ATAC-seq and its cytosol to RNA-seq, so some samples have both assays on the same tissue.
# Samples: carcinoma glands and small bulks with at least 50,000 reads in autosomal peaks. Autosomal peaks.
#
# Counts are too low for logs (a median of about 3 reads per peak and sample), so:
#   deviation   count / (depth x pooled rate of the peak in carcinoma samples of OTHER patients) - 1
#   weights     the pooled rate (strong peaks count more; counting noise at weak peaks is large)
#   levels      raw | local = raw minus the weighted mean of the other peaks within 1 Mb (holds copy number)
#               | local_pur = local with the tumor-against-normal axis regressed out (purity differs between regions)
# Counting noise is independent between samples, so it does not bias a covariance between two different samples.
#
# 1. Regions (accessibility alone). Per patient and level: weighted covariance across peaks between every pair of
#    that patient's samples. ratio = mean over pairs from different regions / mean over pairs of different samples
#    from the same region. Summary: median ratio over patients, 95% interval from 2,000 resamples of patients, and
#    the number of patients with a ratio of at least 0.8 (regions agree) and of at most 0.5 (a predictor built on
#    another region would recover half or less of the region's pattern).
#    Reference: pairs of samples from different patients, which should give about zero.
#    --simulate replaces the counts by Poisson draws with a planted pattern: per patient a tumor-wide pattern (variance
#    0.6 of the region-shared part) plus a region pattern (0.4), with the real depths and pooled rates. A correct
#    script returns a ratio near 0.6 at the raw level. In this mode it stops after part 1 and writes no table.
# 2. Cross-assay (expression against promoter accessibility). Each gene is paired with the peak nearest its TSS,
#    within 1 kb (one peak per gene, one gene per peak). The expression deviation of a gene in a sample is its value
#    minus the mean over the carcinoma samples of other patients (patients averaged first). Score for an ATAC-seq
#    sample and an RNA-seq sample of one patient: weighted covariance across genes. Classes: same gland | another
#    sample of the same region | a sample of another region. Patients need at least 3 samples with both assays.
#    Summary: each class over the same-gland class, pooled over patients (sum over sum, which is stable when one
#    patient's same-gland score is near zero) and as the median of per-patient ratios, with intervals from 2,000
#    resamples of patients. Control: genes shuffled in the expression table (every class should be about zero).
# Limits: one cancer type. A region is one tissue piece and one processing session, so what samples of a region
# share may include handling effects. Regions were taken at notionally 12, 3, 6, and 9 o'clock around the tumor
# periphery (Heide et al. 2022, Methods), so they are about as far apart as a tumor allows. TCGA portions are 100 to
# 120 mg subdivisions of one submitted sample (GDC TCGA barcode documentation). The distance between portions is not
# documented, so the statement that TCGA portions lie closer together than these regions is an inference, not a
# measured fact.
# Writes data/processed/regions_accessibility.tsv (per patient and level), regions_cross_assay.tsv (per patient and
#        level), regions_summary.tsv
import dataclasses
import gzip
import re
import sys

import numpy as np
import pandas as pd
import pyreadr
import rdata

P = "data/processed/"
RAW = "data/raw/heide2022/"
MIN_DEPTH = 50_000
LEVELS = ["raw", "local", "local_pur"]
SIM = "--simulate" in sys.argv


def load_atac():
    """counts (autosomal peaks x samples, float32, peaks sorted by chromosome and start), peaks table, sample table.
    The sample table has every parsed sample; `use` marks carcinoma glands and small bulks with enough reads."""
    A = pyreadr.read_r(RAW + "data_matrix.rds")[None]
    pk = pd.DataFrame({"name": A.index})
    pk[["chrom", "start", "end"]] = pk.name.str.extract(r"^(chr\w+):(\d+)-(\d+)$")
    pk["start"], pk["end"] = pk.start.astype(int), pk.end.astype(int)
    pk["cnum"] = pd.to_numeric(pk.chrom.str[3:], errors="coerce")
    keep = pk.cnum.notna().to_numpy()
    order = np.lexsort((pk.start.to_numpy()[keep], pk.cnum.to_numpy()[keep]))
    C = A.to_numpy(dtype=np.float32)[keep][order]
    pk = pk[keep].iloc[order].reset_index(drop=True)
    s = pd.DataFrame({"col": A.columns})
    s[["patient", "region", "fragment", "kind", "num"]] = s.col.str.extract(r"EPICC_(C\d+)_([A-Z])(\d+)_([GBL])(\d+)_")
    s["sample"] = s.patient + "_" + s.region + s.fragment + "_" + s.kind + s.num  # matches the RNA sample names
    s["depth"] = C.sum(axis=0)
    # Tissue type, purity, and quality per sample: Supplementary Table 2 of Heide et al. 2022. Regions A to D are
    # carcinoma except in patient C516, whose regions C and D are adenoma (9 samples).
    ann = pd.read_excel(RAW + "41586_2022_5202_MOESM4_ESM.xlsx", sheet_name="ATAC-seq").set_index("sample_barcode")
    bc = s.col.str.split("-").str[-1]
    assert bc.isin(ann.index).all()
    for c in ["tissue_type", "sample_type", "tsse_nf", "apparent_purity", "n_reads_nf"]:
        s[c] = ann[c].reindex(bc).to_numpy()
    glands_bulks = s.sample_type.isin(["gland", "bulk"])
    s["carcinoma"] = (s.tissue_type == "cancer") & s.region.isin(list("ABCD")) & glands_bulks
    s["normal"] = (s.tissue_type == "normal") & glands_bulks
    s["use"] = s.carcinoma & (s.depth >= MIN_DEPTH)
    return C, pk, s


def windows(pk, half=1_000_000):
    """For peaks sorted within chromosome: index range [lo, hi) of peaks whose midpoint is within `half` of each peak."""
    mid = ((pk.start + pk.end) // 2).to_numpy()
    lo, hi = np.empty(len(pk), int), np.empty(len(pk), int)
    for c in pk.chrom.unique():
        r = np.where(pk.chrom == c)[0]
        assert (np.diff(r) == 1).all() and (np.diff(mid[r]) >= 0).all()
        lo[r] = r[0] + np.searchsorted(mid[r], mid[r] - half, "left")
        hi[r] = r[0] + np.searchsorted(mid[r], mid[r] + half, "right")
    return lo, hi


def make_local(dev, w, lo, hi):
    """dev (peaks x k) minus the weighted mean of the other peaks in the window. Peaks with no weighted neighbor get NaN."""
    z = np.zeros((1, dev.shape[1]))
    cs = np.concatenate([z, np.cumsum(dev * w[:, None], axis=0)])
    cw = np.concatenate([[0.0], np.cumsum(w)])
    den = cw[hi] - cw[lo] - w
    num = cs[hi] - cs[lo] - dev * w[:, None]
    return np.where(den[:, None] > 0, dev - num / np.where(den > 0, den, 1)[:, None], np.nan)


def wcov(X, w, Y=None):
    """Weighted covariance across peaks between the columns of X (and of Y). Rows with any NaN or zero weight are dropped."""
    Y = X if Y is None else Y
    ok = (w > 0) & ~np.isnan(X).any(axis=1) & ~np.isnan(Y).any(axis=1)
    X, Y, w = X[ok], Y[ok], w[ok] / w[ok].sum()
    X = X - (w @ X)
    Y = Y - (w @ Y)
    return (X * w[:, None]).T @ Y


def patient_levels(C, s, lo, hi, patient):
    """Deviations of one patient's usable samples at the three levels, the peak weights, and the sample rows used.
    Pooled rates leave this patient out."""
    car = s.use.to_numpy()
    oth = car & (s.patient != patient).to_numpy()
    q = C[:, oth].sum(axis=1, dtype=np.float64) / s.depth[oth].sum()
    nrm = (s.normal & (s.patient != patient) & (s.depth >= MIN_DEPTH)).to_numpy()
    qn = C[:, nrm].sum(axis=1, dtype=np.float64) / s.depth[nrm].sum()
    w = q.copy()
    rows = np.where(car & (s.patient == patient).to_numpy())[0]
    safe = np.where(q > 0, q, 1)
    raw = np.where(q[:, None] > 0, C[:, rows].astype(np.float64) / (s.depth.to_numpy()[rows][None, :] * safe[:, None]) - 1, np.nan)
    w = np.where(q > 0, w, 0.0)
    raw0 = np.nan_to_num(raw)
    local = make_local(raw0, w, lo, hi)
    axis = make_local(np.where(q > 0, qn / safe - 1, 0.0)[:, None], w, lo, hi)[:, 0]  # normal over carcinoma, minus 1, made local
    ok = (w > 0) & ~np.isnan(axis) & ~np.isnan(local).any(axis=1)
    a = axis[ok] - np.average(axis[ok], weights=w[ok])
    beta = ((local[ok] - np.average(local[ok], axis=0, weights=w[ok])) * (w[ok] * a)[:, None]).sum(axis=0) / (w[ok] * a * a).sum()
    local_pur = local - np.outer(np.where(np.isnan(axis), 0.0, axis - np.average(axis[ok], weights=w[ok])), beta)
    return {"raw": np.where(w[:, None] > 0, raw, np.nan), "local": local, "local_pur": local_pur}, w, rows, beta


def load_expression():
    """Variance-stabilized expression, genes (Ensembl id) x samples. The file holds an R object (DESeqTransform) that
    pyreadr cannot read, so it is parsed with rdata and the one large numeric matrix is taken with its names."""
    stack, seen, mats, names = [rdata.parser.parse_file(RAW + "allgenes.vsd.ensembl.rds").object], set(), [], []
    while stack:
        o = stack.pop()
        if o is None or id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, np.ndarray):
            if o.dtype == np.float64 and o.size > 100_000:
                mats.append(o)
        elif dataclasses.is_dataclass(o) and not isinstance(o, type):
            if getattr(getattr(o, "info", None), "type", None) == rdata.parser.RObjectType.STR:
                names.append([x.value.decode() if x.value is not None else "" for x in o.value])
            else:
                stack += [getattr(o, f.name) for f in dataclasses.fields(o)]
        elif isinstance(o, (list, tuple)):
            stack += list(o)
    assert len(mats) == 1
    genes = next(n for n in names if len(n) > 1000 and all(x.startswith("ENSG") for x in n))
    cols = next(n for n in names if len(n) * len(genes) == mats[0].size and all(re.match(r"C\d+_", x) for x in n))
    return pd.DataFrame(mats[0].reshape(len(genes), len(cols), order="F").astype(np.float32), index=genes, columns=cols)  # R stores columns first


def boot(v, rng, stat=np.median, n=2000):
    """95% interval of stat over the rows of v (one row per patient), from n resamples of patients drawn with rng."""
    b = np.array([stat(rng.choice(v, len(v))) for _ in range(n)])
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


# ---------- 1. regions: accessibility alone ----------
C, pk, s = load_atac()
lo, hi = windows(pk)
print("autosomal peaks:", len(pk), "| samples parsed:", int(s.patient.notna().sum()), "| carcinoma glands and bulks:", int(s.carcinoma.sum()),
      "| with at least %d reads:" % MIN_DEPTH, int(s.use.sum()), "| patients:", s.patient[s.use].nunique())

if SIM:
    rng = np.random.default_rng(0)
    use = s.use.to_numpy()
    q = C[:, use].sum(axis=1, dtype=np.float64) / s.depth[use].sum()
    for p in s.patient[use].unique():
        tumor = rng.normal(0, np.sqrt(0.6) * 0.3, len(pk))
        for r in "ABCD":
            cols = np.where(use & (s.patient == p).to_numpy() & (s.region == r).to_numpy())[0]
            if len(cols):
                f = np.clip(1 + tumor + rng.normal(0, np.sqrt(0.4) * 0.3, len(pk)), 0.05, None)
                C[:, cols] = rng.poisson(np.outer(q * f, s.depth.to_numpy()[cols])).astype(np.float32)
    s["depth"] = C.sum(axis=0)
    print("SIMULATED counts with a planted ratio of 0.6")

rows, keep = [], {}
for p in sorted(s.patient[s.use].unique()):
    L, w, cols, beta = patient_levels(C, s, lo, hi, p)
    reg, kind = s.region.to_numpy()[cols], s.kind.to_numpy()[cols]
    same = reg[:, None] == reg[None, :]
    off = ~np.eye(len(cols), dtype=bool)
    for lv in LEVELS:
        K = wcov(L[lv], w)
        gl = (kind[:, None] == "G") & (kind[None, :] == "G")
        rows.append({"patient": p, "level": lv, "n_samples": len(cols), "n_regions": len(set(reg)), "cov_same": K[same & off].mean(), "cov_different": K[~same].mean(),
                     "ratio": K[~same].mean() / K[same & off].mean(), "ratio_glands_only": K[~same & gl].mean() / K[same & off & gl].mean() if (same & off & gl).any() else np.nan})
    keep[p] = (L["local"][:, :6].astype(np.float32), w)  # a few samples per patient for the cross-patient reference
    print(p, "samples %d, regions %d | ratio raw %.2f, local %.2f, local_pur %.2f" % (len(cols), len(set(reg)), *[r["ratio"] for r in rows[-3:]]), flush=True)
res = pd.DataFrame(rows)

# reference: different patients (local level), weights of the first patient of each pair
ps = sorted(keep)
ref = [wcov(np.nan_to_num(keep[a][0]), np.where(np.isnan(keep[a][0]).any(axis=1) | np.isnan(keep[b][0]).any(axis=1), 0, keep[a][1]), np.nan_to_num(keep[b][0])).mean()
       for i, a in enumerate(ps) for b in ps[i + 1:]]
print("\nreference, pairs from different patients (local): mean covariance %.5f | median same-region covariance %.5f" % (np.mean(ref), res[res.level == "local"].cov_same.median()))

rng = np.random.default_rng(0)
summ = []
for lv in LEVELS:
    for col in ["ratio", "ratio_glands_only"]:
        v = res[res.level == lv][col].dropna().to_numpy()
        summ.append({"analysis": "regions", "level": lv, "measure": col, "n_patients": len(v), "value": np.median(v), **dict(zip(["lo", "hi"], boot(v, rng))),
                     "patients_at_least_0.8": int((v >= 0.8).sum()), "patients_at_most_0.5": int((v <= 0.5).sum()), "min": v.min(), "max": v.max()})
pd.set_option("display.width", 250)
print("\n" + pd.DataFrame(summ).round(3).to_string(index=False))
if SIM:
    sys.exit()
res.to_csv(P + "regions_accessibility.tsv", sep="\t", index=False, float_format="%.5f")

# ---------- 2. cross-assay: expression against promoter accessibility ----------
rna = load_expression()
rs = pd.DataFrame({"sample": rna.columns})
rs[["patient", "region"]] = rs["sample"].str.extract(r"^(C\d+)_([A-Z])")
rs["carcinoma"] = rs.region.isin(list("ABCD")) & ~((rs.patient == "C516") & rs.region.isin(["C", "D"]))  # C516 C and D are adenoma
rs["normal"] = rs.region == "E"

# TSS per gene
g = []
with gzip.open("data/raw/gencode/gencode.v44.basic.annotation.gtf.gz", "rt") as f:
    for line in f:
        if line.startswith("#"):
            continue
        a = line.split("\t", 9)
        if a[2] == "gene":
            g.append((re.search(r'gene_id "(ENSG\d+)', a[8]).group(1), a[0], int(a[3]) if a[6] == "+" else int(a[4])))
g = pd.DataFrame(g, columns=["gene", "chrom", "tss"]).drop_duplicates("gene")
g = g[g.gene.isin(rna.index) & g.chrom.isin(pk.chrom.unique())]
mid = ((pk.start + pk.end) // 2).to_numpy()
pairs = []
for c, gg in g.groupby("chrom"):
    r = np.where(pk.chrom == c)[0]
    j = np.clip(np.searchsorted(mid[r], gg.tss.to_numpy()), 1, len(r) - 1)
    j = np.where(np.abs(mid[r][j - 1] - gg.tss.to_numpy()) <= np.abs(mid[r][j] - gg.tss.to_numpy()), j - 1, j)
    d = np.abs(mid[r][j] - gg.tss.to_numpy())
    pairs.append(pd.DataFrame({"gene": gg.gene.to_numpy(), "peak": r[j], "dist": d}))
pairs = pd.concat(pairs)
pairs = pairs[pairs.dist <= 1000].sort_values("dist").drop_duplicates("peak").drop_duplicates("gene")
print("genes in the expression table with a TSS:", len(g), "| gene-peak pairs within 1 kb:", len(pairs))
X = rna.loc[pairs.gene].to_numpy(dtype=np.float64)  # pairs x RNA samples
pi = pairs.peak.to_numpy()

both = s[s.use & s["sample"].isin(rs["sample"][rs.carcinoma])]
n_both = both.groupby("patient").size()
ok_pat = sorted(n_both.index[n_both >= 3])
print("carcinoma samples with both assays:", len(both), "| patients with at least 3:", len(ok_pat), "| per patient:", n_both.to_dict())


def rna_dev(p, Xm, pur):
    """Expression deviations of patient p's carcinoma samples; other patients' means leave p out."""
    oth = rs.carcinoma & (rs.patient != p)
    mu = np.column_stack([Xm[:, (oth & (rs.patient == q)).to_numpy()].mean(axis=1) for q in rs.patient[oth].unique()]).mean(axis=1)
    cols = np.where((rs.carcinoma & (rs.patient == p)).to_numpy())[0]
    D = Xm[:, cols] - mu[:, None]
    if pur:
        nrm = (rs.normal & (rs.patient != p)).to_numpy()
        ax = Xm[:, nrm].mean(axis=1) - mu
        ax = ax - ax.mean()
        D = D - np.outer(ax, (ax @ (D - D.mean(axis=0))) / (ax @ ax))
    return D, cols


def run(Xm, label):
    rows = []
    for p in ok_pat:
        L, w, acols, _ = patient_levels(C, s, lo, hi, p)
        an, ar = s["sample"].to_numpy()[acols], s.region.to_numpy()[acols]
        for lv in LEVELS:
            D, rcols = rna_dev(p, Xm, lv == "local_pur")
            rn, rr = rs["sample"].to_numpy()[rcols], rs.region.to_numpy()[rcols]
            K = wcov(L[lv][pi], w[pi], D)  # ATAC samples x RNA samples
            same_gland = an[:, None] == rn[None, :]
            same_reg = (ar[:, None] == rr[None, :]) & ~same_gland
            diff_reg = ar[:, None] != rr[None, :]
            row = {"patient": p, "level": lv, "n_same_gland": int(same_gland.sum()), "same_gland": K[same_gland].mean(),
                   "same_region": K[same_reg].mean() if same_reg.any() else np.nan, "other_region": K[diff_reg].mean() if diff_reg.any() else np.nan}
            # reference: this patient's ATAC against other patients' expression (their deviations leave only them out)
            if label == "real" and lv == "raw":
                ref = []
                for q in [x for x in ok_pat if x != p][:8]:
                    Dq, _ = rna_dev(q, Xm, False)
                    ref.append(wcov(L[lv][pi], w[pi], Dq).mean())
                row["other_patient"] = float(np.mean(ref))
            rows.append(row)
        print(label, p, "same gland pairs %d" % rows[-1]["n_same_gland"], flush=True)
    res = pd.DataFrame(rows)
    res["ratio_same_region"] = res.same_region / res.same_gland
    res["ratio_other_region"] = res.other_region / res.same_gland
    return res


res2 = run(X, "real")
ctrl = run(X[np.random.default_rng(0).permutation(len(X))], "genes shuffled")
rng = np.random.default_rng(0)
for name, df in [("real", res2), ("genes shuffled", ctrl)]:
    for lv in LEVELS:
        d = df[df.level == lv]
        for col in ["same_gland", "same_region", "other_region", "ratio_same_region", "ratio_other_region"]:
            if name != "real" and col.startswith("ratio"):
                continue
            v = d[col].dropna().to_numpy()
            summ.append({"analysis": "cross-assay, " + name, "level": lv, "measure": col + ", median over patients", "n_patients": len(v), "value": np.median(v), **dict(zip(["lo", "hi"], boot(v, rng)))})
pooled = lambda a: a[:, 0].sum() / a[:, 1].sum()
for lv in LEVELS:
    for col in ["same_region", "other_region"]:
        v = res2[res2.level == lv][[col, "same_gland"]].dropna().to_numpy()
        summ.append({"analysis": "cross-assay, real", "level": lv, "measure": f"ratio_{col}, pooled over patients (sum over sum)", "n_patients": len(v), "value": pooled(v), **dict(zip(["lo", "hi"], boot(v, rng, pooled)))})
res2.to_csv(P + "regions_cross_assay.tsv", sep="\t", index=False, float_format="%.5f")
summ = pd.DataFrame(summ)
summ.to_csv(P + "regions_summary.tsv", sep="\t", index=False, float_format="%.5f")
print("\n" + summ[summ.analysis != "regions"].drop(columns=["patients_at_least_0.8", "patients_at_most_0.5", "min", "max"]).round(4).to_string(index=False))
print("\nreference, ATAC-seq against other patients' expression (raw): median %.5f" % res2[res2.level == "raw"].other_patient.median())
