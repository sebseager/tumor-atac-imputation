# Copy number for the 332 tumors: download segments from the GDC and map them to peaks. Copy number is an input of
# several models and the basis of the dosage analyses.
# Run from the repo root: .venv/bin/python src/06_copy_number_arrays.py   (after 02_cohort.py and the start of
# 04_enformer_embeddings.py; needs internet access unless the segment files are already in data/raw/copy_number/)
# Reads  data/processed/samples.tsv and data/processed/enformer/peaks.tsv
#
# Source: GDC open-access "Masked Copy Number Segment" files (Affymetrix SNP 6.0 arrays, DNAcopy segmentation,
# GRCh38, germline copy-number probes masked). One file per aliquot. Segment_Mean is log2(copy number / 2) of the
# bulk sample, so it is diluted by normal cells in the tumor. The arrays were run on a TCGA aliquot of the same
# tumor sample (15-character barcode), not on the tissue piece used for ATAC-seq.
# A tumor with several tumor aliquots keeps the one with the most probes.
# Writes data/raw/copy_number/{files.tsv, <file_id>.seg.txt}   (about 3 MB)
#        data/processed/arrays/cn.npy    (n_peaks, 332) float32, Segment_Mean of the segment over the peak midpoint.
#                                        A peak in a gap between segments takes the nearest segment on its
#                                        chromosome. NaN for a tumor with no file.
#        data/processed/cn_samples.tsv   per tumor: file, aliquot, segments, fraction of peaks inside a segment
import json
import os
import urllib.request

import numpy as np
import pandas as pd

RAW = "data/raw/copy_number/"
os.makedirs(RAW, exist_ok=True)
samples = pd.read_csv("data/processed/samples.tsv", sep="\t")
peaks = pd.read_csv("data/processed/enformer/peaks.tsv", sep="\t")

if not os.path.exists(RAW + "files.tsv"):
    filters = {"op": "and", "content": [
        {"op": "in", "content": {"field": "cases.submitter_id", "value": samples.patient12.tolist()}},
        {"op": "in", "content": {"field": "data_type", "value": ["Masked Copy Number Segment"]}},
        {"op": "in", "content": {"field": "access", "value": ["open"]}}]}
    body = json.dumps({"filters": filters, "size": 5000, "format": "JSON",
                       "fields": "file_id,file_name,file_size,md5sum,cases.samples.submitter_id,cases.samples.portions.analytes.aliquots.submitter_id"})
    req = urllib.request.Request("https://api.gdc.cancer.gov/files", data=body.encode(), headers={"Content-Type": "application/json"})
    hits = json.load(urllib.request.urlopen(req, timeout=120))["data"]["hits"]
    rows = []
    for h in hits:
        for c in h["cases"]:
            for s in c["samples"]:
                ali = [a["submitter_id"] for p in s.get("portions", []) for an in p.get("analytes", []) for a in an.get("aliquots", [])]
                rows.append((h["file_id"], h["file_name"], h["file_size"], h["md5sum"], s["submitter_id"], ";".join(ali)))
    pd.DataFrame(rows, columns=["file_id", "file_name", "file_size", "md5sum", "sample16", "aliquots"]).to_csv(RAW + "files.tsv", sep="\t", index=False)
files = pd.read_csv(RAW + "files.tsv", sep="\t")
files["sample15"] = files.sample16.str[:15]
files = files[files.sample15.isin(samples.sample15)].reset_index(drop=True)
print("masked segment files for cohort tumors:", len(files), "| tumors covered:", files.sample15.nunique(), "of", len(samples))

for fid in files.file_id:
    if not os.path.exists(RAW + fid + ".seg.txt"):
        data = urllib.request.urlopen("https://api.gdc.cancer.gov/data/" + fid, timeout=120).read()
        with open(RAW + fid + ".seg.tmp", "wb") as fh:
            fh.write(data)
        os.rename(RAW + fid + ".seg.tmp", RAW + fid + ".seg.txt")

mid = ((peaks.start + peaks.end) // 2).to_numpy()
chrom = peaks.chrom.to_numpy()
cn = np.full((len(peaks), len(samples)), np.nan, np.float32)
info = []
for j, s15 in enumerate(samples.sample15):
    best = None
    for _, f in files[files.sample15 == s15].iterrows():
        seg = pd.read_csv(RAW + f.file_id + ".seg.txt", sep="\t")
        if best is None or seg.Num_Probes.sum() > best[1].Num_Probes.sum():
            best = (f, seg)
    if best is None:
        info.append((s15, "", "", 0, np.nan))
        continue
    f, seg = best
    seg["chrom"] = "chr" + seg.Chromosome.astype(str)
    inside = 0
    for c, g in seg.groupby("chrom"):
        rows = np.where(chrom == c)[0]
        if len(rows) == 0:
            continue
        g = g.sort_values("Start")
        st, en, val = g.Start.to_numpy(), g.End.to_numpy(), g.Segment_Mean.to_numpy()
        k = np.clip(np.searchsorted(st, mid[rows], side="right") - 1, 0, len(g) - 1)  # last segment starting at or before the midpoint
        covered = (mid[rows] >= st[k]) & (mid[rows] <= en[k])
        # in a gap: the nearer of the segment before and the segment after
        nxt = np.clip(k + 1, 0, len(g) - 1)
        use_next = ~covered & (np.abs(st[nxt] - mid[rows]) < np.abs(mid[rows] - en[k]))
        cn[rows, j] = np.where(use_next, val[nxt], val[k])
        inside += covered.sum()
    info.append((s15, f.file_name, seg.GDC_Aliquot.iloc[0] if "GDC_Aliquot" in seg else "", len(seg), inside / len(peaks)))
info = pd.DataFrame(info, columns=["sample15", "file_name", "aliquot", "n_segments", "frac_peaks_inside_segment"])
info.to_csv("data/processed/cn_samples.tsv", sep="\t", index=False)
np.save("data/processed/arrays/cn.npy", cn)
have = ~np.isnan(cn).all(axis=0)
print("tumors with copy number:", int(have.sum()), "of", len(samples), "| without:", samples.sample15[~have].tolist())
print("peaks x tumors still NaN among tumors with a file: %.5f" % np.isnan(cn[:, have]).mean())
print("fraction of peaks inside a segment, per tumor: median %.4f, min %.4f" % (info.frac_peaks_inside_segment.median(), info.frac_peaks_inside_segment.min()))
print("segments per tumor: median %d, max %d" % (info.n_segments[have].median(), info.n_segments.max()))
print("Segment_Mean over peaks x tumors: median %.3f, 5th to 95th percentile %.3f to %.3f" % tuple(np.nanpercentile(cn[::50], [50, 5, 95])))
