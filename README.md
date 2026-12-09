# Pre-Release Box Office Forecasting

CS 441 final project: predict worldwide movie revenue and an 80% target prediction interval from movie metadata and text. Records were collected through our TMDB crawler; FRED CPI data provide inflation adjustments. The repository contains current experiments, saved predictions, and historical runs.

| Stage | Content | Current entry points |
|---|---|---|
| 1 | Data collection and cleaning | `tmdb_crawler.py`, `build_dataset.py`, `data_checks.py` |
| 2 | Feature engineering and selection | `src/features.py`, `scripts/improve_features.py` |
| 3 | Tabular models and within-2x optimization | `optimize_tabular.py`, `optimize_within2x.py` |
| 4 | Text, KNN and residual correction | `text_and_knn.py`, `residual_correction.py` |
| Analysis | Paired statistical comparison | `statistical_comparison.py` |

## Directory structure

```text
BoxOfficeForecast/
├── data_retrieval/       # TMDB crawler and dataset cleaning
├── src/                  # Shared feature, model, protocol and metric functions
├── scripts/              # Current and historical experiment entry points
├── tests/                # Leakage, temporal protocol, handoff and statistics
├── data/
│   ├── raw/              # Raw crawl, CPI, edit histories and MPNet cache
│   ├── splits/           # Original train/val/test CSVs
│   └── features/         # Original 101-feature handoff
├── outputs/
│   ├── features_v2/      # Current feature candidates, 105-feature selection, reports
│   ├── tabular_features_v2/  # Current tabular training and predictions
│   ├── stage4_features_v2/   # Direct text/KNN comparisons
│   ├── stage3_within2x/      # Within-2x extension
│   ├── stage4_residual/     # Residual correction
│   ├── statistical_comparison/  # Paired inference CSVs and input fingerprints
│   ├── tabular_proposal/  # Earlier proposal-protocol handoff
│   ├── final_stage4/      # Earlier text/KNN handoff
│   ├── tabular_legacy/    # Archived alternative fitting population
│   └── analysis/, predictions/, figures/, logs/  # Earlier evidence
├── evaluate.py
├── compute_text_embeddings.py
├── run_experiments.py    # Legacy orchestrator; not the current reproduction command
├── compare_runs.py       # Legacy controlled-run comparison
├── requirements.txt
├── requirements-embeddings.txt
├── TABULAR_MODELS.md     # Earlier handoff documentation
└── README.md
```

## Current handoff and output files

| Location | Purpose |
|---|---|
| `data/raw/`, `data/splits/` | Raw/support data and original cleaned splits |
| `data/features/` | Original feature handoff for compatibility |
| `outputs/features_v2/` | Current feature bundle, tuning evidence, leakage checks and reports |
| `outputs/tabular_features_v2/` | Updated tabular training, predictions and audits |
| `outputs/stage4_features_v2/` | Updated direct text/KNN comparison |
| `outputs/stage3_within2x/` | Latest within-2x-focused extension |
| `outputs/stage4_residual/` | Latest residual-correction comparison |
| `outputs/statistical_comparison/` | Paired statistics, CSVs and fingerprints |
| `src/`, `scripts/`, `data_retrieval/` | Shared functions and execution scripts |
| `tests/` | Leakage, temporal-protocol, handoff and statistical checks |

Current models use the 105-feature handoff. Results and conclusions are collected in the Results section below; older experiments are labeled separately.

## Setup

Use the same Python environment to install and run packages. On macOS, install OpenMP if LightGBM needs it (`brew install libomp`). `requirements.txt` lists minimum dependencies; saved run-specific `requirements-lock.txt` files record different training environments.

```powershell
# From the repository root, using the intended Python interpreter:
python -m pip install -r requirements.txt
python -m pytest tests -q
```

The latest local suite passed **64 tests**, including statistical-comparison tests. `requirements-embeddings.txt` is needed only to calculate missing embeddings; the supplied cache covers this dataset.

## How to run each stage

### Reproduce models from the supplied 105-feature bundle

All output directories below must be **new and empty**. These PowerShell commands preserve current reports and use the feature path explicitly required by the current residual script.

```powershell
$env:BOF_FEATURES_DIR = (Resolve-Path outputs/features_v2/features).Path

python scripts/optimize_tabular.py --jobs 4 --output-dir outputs/tabular_reproduction
python scripts/text_and_knn.py --jobs 4 --tabular-dir outputs/tabular_reproduction --output-dir outputs/text_reproduction
python scripts/optimize_within2x.py --jobs 4 --base-dir outputs/tabular_reproduction --output-dir outputs/within2x_reproduction
python scripts/residual_correction.py --tabular-dir outputs/tabular_reproduction --stage3-dir outputs/within2x_reproduction --output-dir outputs/residual_reproduction

Remove-Item Env:BOF_FEATURES_DIR
```

On bash/zsh, use `export BOF_FEATURES_DIR="$PWD/outputs/features_v2/features"`, run the same Python commands, then `unset BOF_FEATURES_DIR`. Training/search is CPU-based and takes time. Different package versions and numerical execution can change results.

### Rebuild feature candidates separately

```powershell
Remove-Item Env:BOF_FEATURES_DIR -ErrorAction SilentlyContinue
python scripts/improve_features.py --jobs 4 --output-dir outputs/features_v2_rebuilt
```

This creates a new bundle without changing original inputs. Compare its manifest/tuning evidence before use. The current residual script explicitly expects `outputs/features_v2/features`; using an alternative feature location there requires a corresponding code/configuration change. Do not overwrite supplied files while reproducing archived runs.

### Statistical analysis without training

```powershell
python scripts/statistical_comparison.py --output-dir outputs/statistical_comparison_reproduction --resamples 20000
```

By default this reads `outputs/stage4_residual/predictions/`. `--input-dir` accepts a compatible new residual-run directory of prediction CSVs. Films are aligned and checked against the original test cohort. Saved results are in [paired comparisons](outputs/statistical_comparison/paired_comparisons.csv) and [individual model metrics](outputs/statistical_comparison/model_metrics.csv).

## Stage 1: Data collection and cleaning

### Collection

`data_retrieval/tmdb_crawler.py` retrieves movie records and optional edit histories. `build_dataset.py` normalizes, cleans, deduplicates, adjusts inflation, and splits chronologically. `scripts/data_checks.py` contains earlier data-rule checks; evidence is saved in `outputs/analysis/`, separately from the latest model-selection experiments.

### Cleaning rules and chronological split

The raw crawl contains **40,759** records; **13,379** movies remain after cleaning. The test set was constructed using our own crawler and inclusion rules. Revenue labels are the values recorded by TMDB; no additional movie-revenue labels were manually annotated.

| Original split | Movies | Release dates |
|---|---:|---|
| Train | 9,365 | 1980-01-08–2016-07-21 |
| Validation | 2,007 | 2016-07-21–2021-08-12 |
| Test | 2,007 | 2021-08-12–2026-05-21 |

Cleaning removes missing release dates, records that do not satisfy the release-status rule, nominal revenue below $1 million, films released less than 180 days before the snapshot, and duplicates. Budgets below $1,000 and non-positive runtimes are treated as missing.

## Stage 2: Feature engineering and feature analysis

**This stage converts movie information into numerical inputs and compares which information to retain. It delivers feature tables for training, validation and test, together with the names of the 105 selected features.**

### Processing

1. **Prepare basic movie information.** Convert budget, runtime, genres, languages and release dates into numerical features. Encoding rules for genres and languages are established using only the 9,143 movies actually used for fitting, then reused for validation and test.
2. **Exclude information that may only be known after release.** Popularity, ratings, vote counts and keywords are not model inputs. Actual revenue is the prediction target and must not be used as an input.
3. **Use only past movies' revenues.** Actor, director and other historical statistics use movies released at least 180 days earlier, excluding the target movie, same-day movies and future movies. For example, a forecast for a July 2020 release cannot use its own revenue or the revenue of a 2021 movie.
4. **Record how much evidence supports historical performance.** Alongside mean and maximum historical revenue, record how many eligible revenue observations are available and whether history is missing. This lets a model distinguish a statistic based on one observation from one based on many.
5. **Select features using validation data.** Fit a fixed-configuration LightGBM on 9,143 movies and compare its predictions on 791 early-validation movies. The remaining validation data are reserved for interval calibration; test data do not participate in feature selection.

### Comparison results

The validation error below is **RMSLE used for feature selection; lower is better**. It is not the final test score.

| Configuration | Features | Validation RMSLE |
|---|---:|---:|
| Original features, used as the reference | 101 | 0.9608 |
| Establish encoding rules using official fitting data only | 101 | 0.9597 |
| Add eligible historical-revenue counts and missingness flags | 111 | 0.9582 |
| Additionally try historical-mean correction | 116 | 0.9574 |
| **Further select from the 111-column configuration; final choice** | **105** | **0.9504** |

## Stage 3: Tabular models and within-2x optimization

### Models and objectives

`scripts/optimize_tabular.py` trains the linear baseline, Ridge, random forest, LightGBM, a log-space ensemble and CQR-calibrated quantile LightGBM under the current time protocol. Updated 105-feature results are in **`outputs/tabular_features_v2/`**. The selected ensemble is 75% LightGBM and 25% Ridge in log space.

`scripts/optimize_within2x.py` maximizes early-validation within-2x subject to tuning RMSLE staying within 0.02 of the best tuning RMSLE. Its identifier is `ensemble_within2x`, but the selected strategy was a **single quantile-LightGBM point prediction with log-space offset −0.1**, not necessarily a multi-model blend. See [within-2x report](outputs/stage3_within2x/report.md).

### Model-selection and calibration protocol

The current model protocol preserves these splits but separates the roles:

| Role | Movies | Use |
|---|---:|---|
| Eligible fit | 9,143 | Fit models and learned feature transformations |
| Early-validation tuning | 791 | Select features, parameters, weights and correction settings |
| Late-validation calibration | 880 | Calibrate intervals after selection |
| Test | 2,007 | Report locked-model results |

The 180-day label rule excludes 222 original training films and 336 validation films from the corresponding fitting/tuning/calibration roles. Calibration starts on **2018-08-22**; test starts on **2021-08-12**. Models are not refitted after calibration. Each run saves exact roles and boundary audits in `split_membership.csv`, `protocol.json`, and `time_audit.csv`.

Validation prediction files contain all original 2,007 validation films, including tuning/calibration records; their aggregate metrics are diagnostic, not independent final assessments. Join prediction files by **`split` + `tmdb_id`**. `y_true`, `y_pred`, `lo`, and `hi` are nominal USD.

### Selected hyperparameters

| Model | Selected parameters | Early-validation RMSLE |
|---|---|---:|
| Ridge | `alpha=10` | 1.005188 |
| Random forest | `n_estimators=300, min_samples_leaf=4, max_features=0.5, max_depth=16` | 0.985429 |
| LightGBM | `num_leaves=31, min_child_samples=50, learning_rate=0.03, subsample=1.0, colsample_bytree=0.5, n_estimators=900` | 0.947767 |

## Stage 4: Text features, KNN and residual correction

`scripts/text_and_knn.py` reads cached **768-dimensional MPNet embeddings** of title, tagline and overview, with 100% cache coverage for all splits. It compares text-only Ridge, tabular + fit-only PCA histogram boosting, and standardized tabular/text KNN. Early validation selects settings; late validation calibrates frozen models. Updated direct-text results are in **`outputs/stage4_features_v2/`** and do not outperform the tabular ensemble on test RMSLE.

`scripts/residual_correction.py` adds text/KNN residual corrections to the within-2x strategy. Chronological out-of-fold predictions provide residual training targets. Tuning selected text Ridge with correction strength 0.25; late validation calibrated its interval.

### Selected text settings

In the updated 105-feature run, tuning preferred **k=0 (no text)** for histogram boosting. The reported text-ablation model deliberately retains the best positive dimension **k=8**, with learning rate 0.05, 300 iterations, 31 leaves, minimum leaf size 50, and L2 regularization 1.0. Its score must not be described as evidence that tuning chose text over no text.

Text-only Ridge uses alpha=1000. KNN uses 60 distance-weighted neighbors, text weight 1.0 and eight text components.

## Results

All results below use the same original **2,007-film chronological test cohort**. The updated tabular ensemble has the lowest RMSLE among these reported models; the within-2x-focused method has the highest within-2x point estimate. These are retrospective comparisons on a repeatedly inspected cohort, not a fresh blind test.

Within-2x accuracy is the fraction of predictions between **0.5 and 2 times** actual revenue.

| Model / saved identifier | Test RMSLE ↓ | Test within 2x ↑ | Test interval coverage |
|---|---:|---:|---:|
| Linear baseline (`lr_baseline`) | 1.347 | 36.6% | 77.8% |
| Ridge (`ridge_tabular`) | 1.088 | 46.6% | 79.7% |
| Random forest (`rf_tabular`) | 1.112 | 45.7% | 79.2% |
| LightGBM (`lgbm_tabular`) | 1.088 | 47.9% | 76.8% |
| Quantile LightGBM + CQR (`lgbm_quantile_tabular`) | 1.087 | 48.0% | 78.8% |
| Updated tabular ensemble (`ensemble_tabular`) | **1.063** | 48.1% | 77.8% |
| Within-2x-focused method (`ensemble_within2x`) | 1.065 | **49.2%** | 79.3% |
| Tabular + MPNet/PCA histogram boosting (`histgb_tabular_text`) | 1.085 | 47.3% | 77.4% |
| Tabular/text KNN (`knn`) | 1.252 | 38.9% | 79.9% |
| Text-only Ridge (`ridge_text_only`) | 1.624 | 30.4% | 78.7% |
| Text residual correction (`ensemble_residual`) | 1.068 | 49.0% | 79.0% |

### Conclusions

- **The tabular ensemble outperforms the simple baseline.** Test RMSLE decreases from **1.347 to 1.063**, and within-2x accuracy increases from **36.6% to 48.1%**. Both improvements remain detectable after multiplicity correction under the paired movie-level analysis assumptions.
- **Optimizing the target metric increases the number of successful predictions.** Within-2x hits rise from **966 to 988**, reaching **49.23%**, a gain of **1.10 percentage points**. The unadjusted paired 95% interval is **[−0.45, +2.64] points**, with Holm-adjusted p = **0.876**, so additional independent data are needed to establish a reliable extra gain.
- **Text experiments clarify the limits of additional information.** Neither direct text fusion nor residual correction exceeds the tabular ensemble's lowest RMSLE, indicating limited incremental value under the current data and methods. Relative to the within-2x-focused method, residual correction increases RMSLE by **0.00241**, with paired 95% interval **[0.00182, 0.00301]**; this detectable difference is small in absolute magnitude.
- **The results illustrate the uncertainty of box-office prediction.** The best within-2x accuracy is close to our original target of half of predictions.

## Evaluation metrics

- **RMSLE:** root mean squared difference of `log1p` predicted and true nominal revenue; lower is better. Evaluation clips negative predictions to zero.
- **Within 2x:** fraction predicted between half and twice true revenue; higher is better. It is not classification accuracy.
- **Interval coverage:** fraction inside an interval with nominal target 80%. Width is summarized by the median upper/lower ratio.
