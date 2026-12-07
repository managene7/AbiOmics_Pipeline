# AbiOmics v1.2 — abiotic-stress class of a single Arabidopsis RNA-seq transcriptome

AbiOmics assigns one *Arabidopsis thaliana* leaf or seedling RNA-seq transcriptome to **control, salt, cold,
heat or drought**. Stress-specific marker genes are selected by differential expression (PyDESeq2) on
gene-level expected counts **inside each training fold**, and a single-layer perceptron on log2(TPM + 1),
min–max scaled per gene, returns an **independent sigmoid score for each class** (the scores do not sum to one).

Version 1.2 is the code that produced the classifier results of the accompanying article (see `CITATION.cff`).
Every change since v1.0 is listed in `CHANGELOG.md`.

---

## Contents

    AbiOmics/
    ├── run_AbiOmics.py                 entry point
    ├── config/config.yaml              the configuration used in the article
    ├── data/                           run labels and the run → BioSample map (expression matrices: see below)
    ├── pipeline/
    │   ├── common.py                   config, seeds, logging, provenance
    │   ├── data.py                     matrix + label loading and validation
    │   ├── cv.py                       split modes (holdout | holdout_biosample | group_kfold | loso)
    │   ├── deseq.py                    DE on counts for a given set of runs, marker selection
    │   ├── training.py                 per-fold features -> training -> evaluation -> exports
    │   └── shap_analysis.py            SHAP per fold, combined ranking with fold stability
    ├── utils/                          model, training loop, utilities
    ├── analysis/heldout_ensemble_stats.py   held-out soft-vote ensemble, bootstrap CI, permutation P
    ├── environment/                    full package list of the build environment
    ├── requirements.txt                pinned package versions
    ├── CHANGELOG.md, CITATION.cff, LICENSE

## Installation

Python 3.10 (tested with Python 3.10.12).

    python -m venv abiomics && source abiomics/bin/activate
    pip install -r requirements.txt

`requirements.txt` pins `torch==2.14.1`. The article's results were produced with the CUDA 12.6 build on an
NVIDIA Tesla V100 GPU (`pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126`).
A CPU-only build (`--index-url https://download.pytorch.org/whl/cpu`) runs the same code; the model is small.

## Input data (`data/`)

| file (config key) | content | where |
|---|---|---|
| `20260927_SRA_list_gene_TPM_all.csv` (`tpm_file`) | gene-level TPM, genes × runs, first column `Gene_ID` | Zenodo data deposit (record cited in the article) |
| `20260927_SRA_list_gene_Count_all.csv` (`count_file`) | gene-level RSEM expected counts (integers), same rows and columns as the TPM file | Zenodo data deposit |
| `20261102_sample_labels_v4_heat35_coldrec.csv` (`id_file`) | **no header**: `run, label, BioProject` | this repository |
| `20261031_run_biosample_map_v3.csv` (`split.biosample_file`) | header `Run,BioSample`, one row per run | this repository |

The two matrices (33,610 genes; quantified against the TAIR10 genome and the TAIR10 GFF3 annotation — see the
article's Experimental procedures) are too large for the repository: download them into `data/` before running.
Counts are used **only** for DESeq2; TPM is used for the max-TPM filter and as model input.

The label file lists the 1,098 analysed runs from 84 BioProjects (control 477, salt 130, cold 136, heat 171, drought 184).
Labels are lower case and must match `stress_types` exactly (case-sensitive).

## Reproducing the article's classifier run

Run from the repository folder; every output goes to `--outdir`.

    python run_AbiOmics.py --config config/config.yaml --outdir results/article_run --cuda-device 0
    python analysis/heldout_ensemble_stats.py --run results/article_run \
        --biosample-map data/20261031_run_biosample_map_v3.csv --out results/article_run_stats

`--cuda-device` selects the GPU (ignored when CUDA is unavailable). Other options:
`--mode {holdout,holdout_biosample,group_kfold,loso}`, `--nested / --no-nested`, `--dry-run` (folds and the first DE
only), `--max-folds N` (debugging), `--skip-shap`, `--log-file <path>`.

### Split modes (`split.mode`)

| mode | held-out / test set | cross-validation and validation |
|---|---|---|
| `holdout_biosample` (article) | Whole BioSamples are the sampling unit. Per class, BioSamples are taken in a seeded order and added whole to the CV pool until `n_*_training` runs, then single-class BioSamples of the rest are added whole to the held-out set until `n_*_testing` runs. A BioSample with runs in more than one class is never held out. | StratifiedGroupKFold by BioSample (`cv.n_folds`); each fold's evaluation part is split by BioSample into validation (early stopping) and internal test with StratifiedGroupKFold(2). The run stops with an assertion error if any BioSample is shared between held-out and CV runs, or between the training, validation and test parts of a fold. |
| `holdout` | `n_*_testing` random runs per class, held out before anything else (`test_overrides` sets a class's size) | StratifiedKFold on `n_*_training` runs per class; half of each fold's evaluation part is validation, the other half internal test |
| `group_kfold` | StratifiedGroupKFold by study (BioProject, `n_group_folds`): every run is tested once, by a model that never saw its study | validation studies drawn from the training studies (`val_fraction_groups`) |
| `loso` | one study per fold | as `group_kfold` |

In group modes the training part is subsampled to at most `n_control_training` / `n_samples_training` runs per class
when `balance_training` is true. A split that asks for more runs than a class holds stops with an error naming the class.

### Nested feature selection (`cv.nested`, default true)

DE, marker selection and min–max scaling are fitted **inside each fold's training part**; validation, test and
held-out runs never inform the features. `--no-nested` fits them once on the whole training pool (internal CV
estimates are then optimistic).

## Method details

- **Differential expression**: per stress, control vs stress runs of the fold's training part; genes with maximum
  TPM < `tpm_threshold` (20) over these runs removed; PyDESeq2 Wald test, design `~condition`, Cook's-distance refit;
  DEGs at |log2 fold change| ≥ 1 and Benjamini–Hochberg-adjusted P ≤ 0.001.
- **Markers**: a stress's up-regulated (down-regulated) candidates are its up (down) DEGs that are **not DEGs of any
  other stress in either direction**. `n_deg_per_direction` (15) up and 15 down candidates are drawn per stress with
  `random.Random(seed + fold)`: 4 stresses × 2 directions × 15 = **120 markers** per fold. Fold change and P value do
  not rank the markers.
- **Model** (`utils/models.py`, `SingleLayerPerceptron`): one linear layer from the markers to the five classes with a
  sigmoid on each output (one-vs-rest logistic units), trained with binary cross-entropy on one-hot targets, no class
  weights; NAdam (lr 0.005, betas 0.9/0.999); mini-batches of 84 runs in a fixed order, **ceil(n_train / 84)
  mini-batches per epoch** so that every training run is used in every epoch; up to 4,000 epochs; early stopping on
  validation loss after epoch 100 with patience 500. Reported metrics always come from the checkpoint with the lowest
  validation loss.
- **Held-out assignment**: `predictions.csv` holds every fold model's outputs for the held-out runs.
  `analysis/heldout_ensemble_stats.py` averages the five fold models' outputs per run (soft vote; the class with the
  highest mean is the prediction) and reports accuracy, macro-F1, per-class F1, a class-stratified bootstrap 95% CI of
  macro-F1 (10,000 resamples) and a label-permutation P (10,000 permutations, P = (n_null ≥ observed + 1) / (n + 1)),
  all from one `numpy.random.default_rng(1)` stream.
- **SHAP**: GradientExplainer per fold (fold checkpoint, 100 training runs as background); the combined ranking gives
  mean |SHAP| over folds and how many folds put the gene in the class top `top_n_genes`.

## Outputs (`--outdir`)

| file | content |
|---|---|
| `run_info.json`, `config_used.yaml`, `run.log` | version, command, settings, package versions, per-fold best epoch |
| `folds.csv` | run, label, label_int, group, fold, role (train / val / test / unused / holdout) |
| `predictions.csv` | per fold and run: set, true and predicted label, the 5 sigmoid outputs |
| `performance_cv_internal_test.csv` | per-fold metrics on the fold test runs + Mean / Std. |
| `performance_independent_test.csv` | holdout modes: each fold model on the held-out set + Mean / Std. |
| `performance_pooled.csv`, `performance_per_study.csv` | group modes: metrics pooled over all held-out studies, and per study |
| `fold_<k>/` | `marker_genes.txt`, `<stress>_DEG.csv`, DEG and unique-DEG lists, volcano plots, `deseq_samples.csv`, `deseq_input_summary.json`, SHAP values |
| `models/model_fold<k>.pth` | best checkpoint, with its marker list and min–max table |
| `SHAP_gene_ranking_per_fold.csv`, `SHAP_gene_ranking_combined.csv`, `SHAP_top_genes_combined.pdf` | SHAP |
| `confusion_matrix_*.pdf`, `loss_graph/` | figures (300 dpi) |

## Reproducibility

`random_seed` (1) seeds Python, NumPy and PyTorch, the splits, the marker draws (seed + fold) and the SHAP
background; deterministic PyTorch algorithms are enforced (`torch.use_deterministic_algorithms(True)`,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`). `run_info.json` records the command, configuration and package versions of
every run. Floating-point results on a different GPU model or on the CPU build of PyTorch may differ in the last
digits from those of the article run.

## Licence and citation

MIT licence (`LICENSE`). Please cite the article and this software version (`CITATION.cff`).
