# Predicting within-cancer-type variation in tumor chromatin accessibility

Code, result tables, and paper for a course project (machine learning for functional genomics) by Seb Seager and
Nikhil Aluru.

Chromatin accessibility (ATAC-seq) has been measured in about 400 tumors of The Cancer Genome Atlas (TCGA). This
project measures how well the assays that exist for many more tumors (450K methylation arrays, RNA-seq, and
copy-number arrays) predict the accessibility of a peak in a new tumor, relative to other tumors of the same cancer
type. The paper PDF is attached to
[release v1.0](https://github.com/sebseager/tumor-atac-imputation/releases/tag/v1.0), and its source is in
[`paper/main.tex`](paper/main.tex).

## Main results

The score is the within-cancer-type r: for each held-out peak, predictions and observations are centered within
cancer type, the Pearson r is taken across held-out tumors, and the median over 36,224 autosomal test peaks is
reported.

| Model | Held-out patients | Held-out cancer types |
|---|---|---|
| Sequence network (frozen Enformer embedding + nearby probes) | 0.146 | 0.102 |
| Per-peak ridge, nearest probes + 20 methylation components | 0.190 | 0.110 |
| Copy number at the peak, alone | 0.245 | 0.239 |
| Kernel ridge, whole methylome | 0.273 | 0.161 |
| Kernel ridge, methylome + transcriptome | 0.298 | 0.178 |
| The same + copy number | 0.375 | 0.275 |
| The same + expression of the nearest gene | 0.390 | 0.297 |
| Reference: the tumor's own accessibility on other chromosomes | 0.543 | 0.415 |
| Reference: the same + its own peaks within 10 kb | 0.702 | 0.649 |
| Ceiling from technical replicates | 0.876 | 0.878 |

Local methylation is informative only within about 1 kb of a peak, and the copy-number signal follows DNA dosage.

## Layout

```
src/              numbered scripts, in run order, plus common.py and dual_ridge.py (shared code),
                  run_models.sh, and the two release scripts
data/processed/   small result tables (*.tsv) and run logs (logs/); large arrays are not in git
figures/          figures of the paper, written by src/43_figures.py
paper/            LaTeX source of the paper (the PDF is attached to the release and is not in git)
```

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```
uv sync
```

The models need one CUDA GPU with 16 GB of memory and about 30 GB of RAM. `pyproject.toml` pins a CUDA 12.8 build of
PyTorch. MethylSeqNet runs in its own environment, which `src/40_methylseqnet_setup.sh` creates.

## Data

`bash src/01_download.sh` downloads the raw inputs (about 22 GB) into `data/raw/`. Two files are fetched by hand:
Supplementary Table 2 of Heide et al. 2022 (see the end of `01_download.sh`) and the MethylSeqNet checkpoint (see
`40_methylseqnet_setup.sh`). The large processed files that the scripts write under `data/processed/` (arrays,
Enformer embeddings, predictions, and model weights, about 13 GB) are not in git. They are attached to
[release v1.0](https://github.com/sebseager/tumor-atac-imputation/releases/tag/v1.0) as compressed archives in parts
of under 2 GB. `bash src/fetch_release.sh` downloads the parts, checks them, and unpacks them into `data/processed/`
(about 12 GB of download). With these files in place, any script from 08 on can be run without the earlier ones.
`src/pack_release.sh` is the script that made the archives.

## Pipeline

Every script is run from the repository root (`.venv/bin/python src/NAME.py`), and its header states what it reads,
what it writes, and how long it takes. Scripts run in numerical order, with one exception:
`32_absolute_copy_number.py` and `33_sample_composition.py` must run before `27_own_accessibility.py`, which reads
the sample composition table. `bash src/run_models.sh` runs scripts 08 to 15 for both splits.

| Script | Purpose | Paper |
|---|---|---|
| `01_download.sh` | Raw inputs | Methods |
| `02_cohort.py` | Cohort of 332 tumors, patient folds, matrices | Methods |
| `03_probe_coverage.py` | Distance from each peak to its nearest 450K probe (read by `05_arrays.py`) | Methods |
| `04_enformer_embeddings.py` | Frozen Enformer embedding of every peak, Enformer split of every peak | Methods |
| `05_arrays.py` | Model arrays (accessibility, probes near each peak, covariates) | Methods |
| `06_copy_number_arrays.py` | Copy-number segments mapped to peaks | Methods |
| `07_rna.py` | RNA-seq matrix | Methods |
| `08_linear_baselines.py` | Per-peak ridge models | Figures 2c and 3 |
| `09_shared_linear.py` | Linear model shared across peaks | Not in the paper |
| `10_probe_masking.py` | Per-peak ridge with probes masked by distance | Not in the paper |
| `11_train_network.py` | Sequence network and its ablations. With `--train-on-test-peaks`, only tumors are held out | Figures 2c and 3, Results |
| `12_network_copy_number.py` | Network with a copy-number term (same option) | Results, Table A1 |
| `13_evaluate.py` | Scores of the models of 08 to 11 | Figures 2c and 3 |
| `14_evaluate_copy_number_network.py` | Scores of the network with copy number | Results, Table A1 |
| `15_checks.py` | Paired differences, seeds, tumor-group sizes | Table A1, Appendix A |
| `16_rna_components.py` | RNA-seq components in place of methylation components | Results |
| `17_epic_coverage.py` | Probe coverage of peaks by the 450K, EPIC, and EPIC v2 arrays | Figure 2a |
| `18_coupling_by_distance.py` | Probe-to-peak correlation by distance | Figure 2b |
| `19_replicate_ceiling.py` | Ceiling from technical replicates | Figure 3 |
| `20_kernel_ridge.py` | Per-peak kernel ridge on the methylome, transcriptome, and copy number | Figure 3 |
| `21_evaluate_kernel_ridge.py` | Scores of the kernel models | Figure 3, Table A1 |
| `22_local_expression.py` | Kernel on the expression of genes near the peak | Figure 3 |
| `23_kernel_checks.py` | Rank, training-set size, and other controls of the kernel models | Results |
| `24_nested_weights.py` | Kernel weights chosen inside the training tumors | Results |
| `25_copy_number.py` | Accessibility against copy number by chromosome and by peak | Figure 4a |
| `26_cn_breakpoints.py` | Accessibility around copy-number breakpoints | Figure 4b |
| `27_own_accessibility.py` | Reference models on the tumor's own accessibility, shares of repeatable variance | Figure 3 |
| `28_own_accessibility_type_fold.py` | The same for held-out cancer types | Figure 3b |
| `29_replication_checks.py` | All models at 20,000 peaks outside the test regions, arrays added to own accessibility | Figure 3a, Results |
| `30_tissue_portions.py` | Tissue portion of each assay, from TCGA barcodes | Methods |
| `31_colorectal_regions.py` | Multi-region colorectal data (Heide et al. 2022) | Figure 5c |
| `32_absolute_copy_number.py` | Integer copy number (ABSOLUTE) at every peak | Methods |
| `33_sample_composition.py` | Cancer-cell fraction of each ATAC-seq sample | Figure 5a |
| `34_dosage_exact.py` | Dosage response against the exact expectation | Figure 4c |
| `35_prediction_by_composition.py` | Scores by agreement of the two cancer-cell fractions | Figure 5b |
| `36_sample_evidence.py` | Further evidence on the ATAC-seq samples with a weak dosage response | Not in the paper |
| `37_no_response_checks.py` | Identity checks on the samples with no dosage response | Not in the paper |
| `38_sample_gc_strength.py` | Per-sample effects of GC content and peak strength | Results |
| `39_normalized_target.py` | Models refit on a target with those effects removed | Results |
| `40_methylseqnet_setup.sh` | Environment and inputs for MethylSeqNet | Appendix |
| `41_methylseqnet_check.py` | Check that the released MethylSeqNet model runs as published | Appendix |
| `42_methylseqnet_sparse.py` | MethylSeqNet with methylation reduced to array positions | Figure A1 |
| `43_figures.py` | Figures 2 to 5 and Table A1, from the result tables | All figures |

Scripts marked "Not in the paper" are supporting analyses whose tables are in `data/processed/`.

## Notes on the tables and logs

- Tumor splits: `fold` is held-out patients and `type_fold` is held-out cancer types.
- Model codes: `full` (network), `noprobe`, `nopc`, `noseq` (ablations), `fullcn` (network with copy number), `M1`
  (ridge on nearest probes), `M1pc` (plus 20 methylation components), `M1pccn` (plus copy number), `CN` (copy number
  alone), `Km`, `Kmr`, `Kmrcn` (kernel models: methylome, plus transcriptome, plus copy number), `Otw` and
  `Oreg10kb` (reference models on the tumor's own accessibility).
- Some table labels call the reference models "oracle" or "bound". The paper calls them reference scores, because
  they are not strict upper bounds.
- The scripts were renumbered into run order when this repository was assembled. The logs in `data/processed/logs/`
  come from the original runs, and their file names and the script names inside them were updated to the new
  numbers. One local absolute path was shortened to a relative path, and one mislabeled list of chromosomes in the
  log of script 29 was corrected. The logs of `13_evaluate.py` and `14_evaluate_copy_number_network.py` for held-out
  patients, and those of the runs with `--train-on-test-peaks`, come from a later run with the renumbered scripts.

## Paper

```
.venv/bin/python src/43_figures.py
cd paper && latexmk -pdf main.tex
```

## License

MIT, see [`LICENSE`](LICENSE). The data come from TCGA and the other sources named in `src/01_download.sh`, under
their own terms.
