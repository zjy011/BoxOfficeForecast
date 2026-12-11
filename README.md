# Pre-Release Box Office Forecasting

CS 441 final project. The application helps an independent theater decide which upcoming releases to book and how many screens to give them, by predicting each film's worldwide box office revenue before release, together with an 80% prediction interval. All data were collected with our own TMDB crawler; FRED CPI data are used for inflation adjustment. Films are sorted by release date and the most recent 15% form the test set. Results apply to films with a worldwide gross of at least $1 million.

## Pipeline

One pipeline produces every result in this repository. `python run_pipeline.py --jobs 4` runs all steps in order and writes each step's console output to `outputs/logs/`.

| Step | Script | Output |
|---|---|---|
| Stage 1: crawl TMDB | `data_retrieval/tmdb_crawler.py` | `data/raw/` |
| Stage 1: clean and split | `data_retrieval/build_dataset.py` | `data/splits/`, `data/DATA.md`, `data/cleaning_log.json` |
| Stage 1: data checks | `scripts/data_checks.py` | `outputs/analysis/` (revenue threshold, start year, run length, stop rule) |
| Stage 2: candidate features | `scripts/feature_engineering.py` | `data/features/` (101 candidate features) |
| Stage 2: feature-group analysis | `scripts/feature_analysis.py` | `data/features/selected_features.json`, `outputs/analysis/` |
| Stage 2: final feature selection | `scripts/improve_features.py` | `outputs/features_v2/` (105 selected features) |
| Stage 3: tabular models | `scripts/optimize_tabular.py` | `outputs/tabular_features_v2/` |
| Stage 3: within-2x method | `scripts/optimize_within2x.py` | `outputs/stage3_within2x/` |
| Stage 4: text and KNN | `scripts/text_and_knn.py` | `outputs/stage4_features_v2/` |
| Stage 4: residual correction | `scripts/residual_correction.py` | `outputs/stage4_residual/` |
| Analysis: paired statistics | `scripts/statistical_comparison.py` | `outputs/statistical_comparison/` |
| Analysis: budget availability | `scripts/budget_availability.py` | `outputs/budget_availability/` |
| Analysis: model without budgets | `scripts/budget_free_model.py` | `outputs/budget_free/` |
| Analysis: error breakdown | `scripts/error_analysis.py` | `outputs/error_analysis/` |

Shared code is in `src/` (configuration, record schema, features, text embeddings, model protocol, metrics); `evaluate.py` computes the metrics of a predictions directory; `compute_text_embeddings.py` adds sentence embeddings for films missing from the cache.

## Directory structure

```text
BoxOfficeForecast/
├── run_pipeline.py           # runs the complete pipeline
├── data_retrieval/           # TMDB crawler, cleaning and chronological split
├── src/                      # shared configuration, features, protocol and metrics
├── scripts/                  # one script per pipeline step (see the table above)
├── tests/                    # leakage and temporal-protocol checks
├── evaluate.py, compute_text_embeddings.py
├── requirements.txt, requirements-embeddings.txt
├── data/
│   ├── raw/                  # crawl (not committed), CPI, edit histories, sentence-embedding cache
│   ├── splits/               # cleaned train / val / test films
│   ├── features/             # 101 candidate features
│   ├── DATA.md, cleaning_log.json
└── outputs/
    ├── analysis/             # Stage 1 data checks and Stage 2 feature-group analysis
    ├── logs/                 # console output of the Stage 1 steps
    ├── features_v2/          # Stage 2: final 105-feature bundle and selection evidence
    ├── tabular_features_v2/  # Stage 3: tabular models (+ tabular_features_v2_run.log)
    ├── stage3_within2x/      # Stage 3: within-2x method
    ├── stage4_features_v2/   # Stage 4: text and KNN models (+ stage4_features_v2_run.log)
    ├── stage4_residual/      # Stage 4: residual correction
    ├── statistical_comparison/
    ├── budget_availability/
    ├── budget_free/
    └── error_analysis/
```

The model directories (`tabular_features_v2/`, `stage3_within2x/`, `stage4_features_v2/`, `stage4_residual/`) contain the predictions (`predictions/`, nominal USD, joined by `split` + `tmdb_id`), the locked choices (`selection.json`) and a `manifest.json` with input hashes; the first three also record the package versions (`requirements-lock.txt`). The analysis directories contain their CSV tables and a `report.md`.

## Setup and how to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q      # 44 tests
```

On macOS, LightGBM may need OpenMP (`brew install libomp`). `requirements-embeddings.txt` is only needed to embed films that are not in `data/raw/text_embedding_cache_mpnet.npz`; the cache covers every film in the dataset.

The crawler reads a TMDB API Read Access Token from the variable `TMDB_API_TOKEN` in a `.env` file at the project root. The raw crawl (`data/raw/tmdb_movies.jsonl`, 40,759 films, 690 MB) is not committed; everything from the cleaned splits on is in the repository.

```bash
python data_retrieval/tmdb_crawler.py --start-year 1980 --end-year 2026   # crawl (resumable)
python data_retrieval/tmdb_crawler.py --budget-history                   # budget edit histories (test films)
python data_retrieval/tmdb_crawler.py --revenue-history 300              # revenue edit histories (validation sample)
python data_retrieval/tmdb_crawler.py --stop-rule-check 12               # crawler stop-rule check
python run_pipeline.py --jobs 4                                          # every step after the crawl
```

`run_pipeline.py` sets `BOF_FEATURES_DIR=outputs/features_v2/features` for Stages 3 and 4. From `improve_features.py` on, each step refuses to write into an existing non-empty directory, so move the saved results elsewhere before a full rerun. Single steps can also be run on their own, e.g. `BOF_FEATURES_DIR=outputs/features_v2/features python scripts/optimize_tabular.py --jobs 4 --output-dir <new directory>`.

**Environment.** The saved results were produced on team members' machines; each training directory records its package versions in `requirements-lock.txt` (`tabular_features_v2/` and `stage4_features_v2/`: scikit-learn 1.5.1, pandas 2.2.2; `stage3_within2x/`: scikit-learn 1.9.1, pandas 3.1.1). The complete pipeline was rerun with the versions in `requirements.txt`. The data splits are identical, and from the saved feature bundle every final model (tabular ensemble, within-2x method, residual correction) and every LightGBM, Ridge, KNN and text-only model reproduces the saved test predictions (relative difference below 1e-6). Two results depend on the package versions. With another scikit-learn version, the random forest and the histogram-boosting text model select different hyperparameters; the random forest has weight 0 in the ensemble, so the final models do not change. With another pandas version, tied production companies are ordered differently in the one-hot vocabulary, which changes which borderline feature groups `feature_analysis.py` keeps: in the saved run, removing `company_onehot` or `hist_director` changed the cross-validated RMSLE by +0.0008 and +0.0031 (95% intervals [-0.0028, +0.0044] and [-0.0013, +0.0073], `outputs/analysis/group_ablation.csv`) and both were kept; with pandas 3.1.1, removing `company_onehot` changed it by -0.0010 and both groups were removed (68 instead of 101 features).

## Stage 1: Data collection and cleaning

`tmdb_crawler.py` queries TMDB month by month for theatrical releases sorted by revenue and downloads each film's details, credits, keywords and release dates; within a month it stops after the first page on which no film has revenue. The crawl of 2026-11-17 contains 40,759 films. `build_dataset.py` applies the inclusion rules (`data/cleaning_log.json`):

| Rule | Films removed / values set to missing |
|---|---:|
| No release date | 65 |
| Status is not Released | 8 |
| Worldwide revenue below $1,000,000 (nominal) | 27,154 |
| Released less than 180 days before the crawl (run may not be finished) | 153 |
| Duplicates | 0 |
| Budget below $1,000 set to missing (film kept) | 4,115 |
| Runtime <= 0 set to missing (film kept) | 111 |

13,379 films remain, sorted by release date and split 70 / 15 / 15, with the most recent 15% as the test set:

| Split | Films | Release dates |
|---|---:|---|
| Train | 9,365 | 1980-01-08 to 2016-07-21 |
| Validation | 2,007 | 2016-07-21 to 2021-08-12 |
| Test | 2,007 | 2021-08-12 to 2026-05-21 |

Budgets and revenues are converted to October 2026 dollars with the US CPI of the release month; predictions are converted back to nominal dollars for evaluation. Revenue labels are TMDB's values; no labels were added by hand.

### Data checks

`scripts/data_checks.py` gives the evidence for the cleaning rules (`outputs/analysis/`): the $1 million threshold was chosen among $1K / $10K / $100K / $1M on pre-test films (`revenue_threshold_val.csv`); the other files check the start year, the 180-day rule (`run_length.csv`, `revenue_history_summary.csv`), small budget values and the crawler's stop rule.

## Stage 2: Feature engineering and selection

### Candidate features

1. **Candidate features** (`feature_engineering.py`): budget, runtime, release-date components, genres, languages, countries, production companies, cast and crew counts, collection membership, simple text indicators, and the past revenue of the cast, writers, directors, companies and collection. Popularity, ratings, vote counts and keywords are excluded because they reflect activity after release.
2. **Only past revenue is used.** Historical statistics use films released at least 180 days earlier; the target film, same-day films and later films are excluded. A perturbation test confirms that changing later films' revenue leaves earlier films' features unchanged (`data/features/leakage_checks.csv`).

### Feature analysis

3. **Feature-group analysis** (`feature_analysis.py`): correlation, mutual information, permutation importance and group ablation on pre-test films; its selection is the reference set of 101 features for the next step.
4. **Final selection** (`improve_features.py`): encodings are fitted on the 9,143 fit films only, the number of eligible past-revenue observations and missing-history flags are added, and feature groups are removed if the early-validation RMSLE improves by at least 0.001 (at most 3 removals). It removed `hist_director` and `homepage`. Test and calibration labels are not used.

| Configuration (`outputs/features_v2/feature_comparison.csv`) | Features | Early-validation RMSLE |
|---|---:|---:|
| Reference features from step 3 | 101 | 0.9608 |
| Encodings fitted on fit films only | 101 | 0.9597 |
| + past-revenue counts and missing-history flags | 111 | 0.9582 |
| + shrunken historical means (not selected) | 116 | 0.9574 |
| **Final: 111 columns minus `hist_director` and `homepage`** | **105** | **0.9504** |

## Stage 3: Tabular models

### Protocol

The original splits are kept, and the validation split is divided into two roles:

| Role | Films | Use |
|---|---:|---|
| Fit | 9,143 | Fit models and feature encodings |
| Early-validation tuning | 791 | Select features, hyperparameters, ensemble weights and strategies |
| Late-validation calibration | 880 | Calibrate prediction intervals after every choice is locked |
| Test | 2,007 | Evaluate the locked models |

The 180-day label rule excludes 222 training and 336 validation films from these roles (their revenue would not have been final at the next boundary). Calibration starts on 2018-08-22 and the test period on 2021-08-12. Models are not refitted after calibration. Each run records the roles and boundary checks in `split_membership.csv`, `protocol.json` and `time_audit.csv`.

### Models and selected hyperparameters

`optimize_tabular.py` trains a linear-regression baseline on budget, genre and release timing (fixed by the proposal), Ridge, random forest, LightGBM, a log-space weighted ensemble of these three, and quantile LightGBM (10% / 50% / 90%) with conformalized (CQR) intervals; point models get split-conformal intervals. Hyperparameters are chosen on the tuning films (`outputs/tabular_features_v2/selection.json`):

| Model | Selected parameters | Tuning RMSLE |
|---|---|---:|
| Ridge | `alpha=10` | 1.0052 |
| Random forest | `n_estimators=300, min_samples_leaf=4, max_features=0.5, max_depth=16` | 0.9854 |
| LightGBM | `num_leaves=31, min_child_samples=50, learning_rate=0.03, subsample=1.0, colsample_bytree=0.5, n_estimators=900` | 0.9478 |
| Ensemble | 75% LightGBM + 25% Ridge (selected because it beat the best single model by at least 0.001) | |

`optimize_within2x.py` targets the proposal's metric: it maximizes tuning within-2x accuracy while keeping tuning RMSLE within 0.02 of the best. The selected strategy (`ensemble_within2x`) is the quantile-LightGBM median prediction shifted by -0.1 in log space ([report](outputs/stage3_within2x/report.md)).

## Stage 4: Text, KNN and residual correction

`text_and_knn.py` uses 768-dimensional all-mpnet-base-v2 embeddings of title, tagline and overview (cache coverage 100%). It compares text-only Ridge (alpha = 1000), histogram gradient boosting on tabular features plus a PCA of the embeddings fitted on the fit films, and KNN on standardized tabular and text features (60 distance-weighted neighbors, text weight 1.0, 8 text components). For histogram boosting, tuning preferred k = 0 text components (no text); the reported text model keeps the best positive k = 8 as a text ablation.

`residual_correction.py` corrects the within-2x predictions with a model of their residuals trained on chronological out-of-fold predictions; tuning selected a text Ridge correction with strength 0.25.

## Results

All models are evaluated on the same 2,007 test films. Within 2x is the share of predictions between 0.5 and 2 times the actual revenue; interval coverage is the share of actual revenues inside the 80% interval. Every model choice was locked on validation films (recorded in each `selection.json` as `chosen_without_test_or_calibration_labels` or `test_labels_used_for_selection: false`); the test set was scored more than once during development, e.g. to compare feature versions (`outputs/features_v2/final_comparison.csv`).

| Model (saved identifier) | Test RMSLE | Test within 2x | Interval coverage |
|---|---:|---:|---:|
| Linear baseline (`lr_baseline`) | 1.347 | 36.6% | 77.8% |
| Ridge (`ridge_tabular`) | 1.088 | 46.6% | 79.7% |
| Random forest (`rf_tabular`) | 1.112 | 45.7% | 79.2% |
| LightGBM (`lgbm_tabular`) | 1.088 | 47.9% | 76.8% |
| Quantile LightGBM + CQR (`lgbm_quantile_tabular`) | 1.087 | 48.0% | 78.8% |
| **Tabular ensemble (`ensemble_tabular`)** | **1.063** | 48.1% | 77.8% |
| **Within-2x method (`ensemble_within2x`)** | 1.065 | **49.2%** | 79.3% |
| Tabular + text, histogram boosting (`histgb_tabular_text`) | 1.085 | 47.3% | 77.4% |
| Tabular + text KNN (`knn`) | 1.252 | 38.9% | 79.9% |
| Text-only Ridge (`ridge_text_only`) | 1.624 | 30.4% | 78.7% |
| Text residual correction (`ensemble_residual`) | 1.068 | 49.0% | 79.0% |

Paired tests on the test films (`statistical_comparison.py`; 20,000 bootstrap resamples, Holm correction over 8 tests; `outputs/statistical_comparison/paired_comparisons.csv`):

- **The tabular ensemble is significantly better than the baseline:** RMSLE 1.347 -> 1.063 (difference -0.284, 95% interval [-0.319, -0.249]) and within-2x 36.6% -> 48.1% (+11.6 points [+9.1, +14.1]); both remain significant after Holm correction.
- **The within-2x method is not significantly better than the ensemble:** within-2x hits rise from 966 to 988 (+1.1 points, 95% interval [-0.4, +2.6], Holm-adjusted p = 0.876).
- **Text adds no measurable value:** the residual correction is slightly but significantly worse in RMSLE than the within-2x method it corrects (+0.0024 [+0.0018, +0.0030]) and not significantly different in within-2x accuracy; no text model has a lower test RMSLE than the tabular ensemble.

`error_analysis.py` breaks down the test errors of the tabular ensemble, the within-2x method and the budget-free model by revenue range, budget availability, US production and release year ([report](outputs/error_analysis/report.md)).

## Were the budgets available before release?

All features come from one TMDB snapshot (2026-11-17), so a budget used as a feature may have been entered after the film's release. TMDB's change history records every edit with a timestamp. `tmdb_crawler.py --budget-history` collected the budget edits from 365 days before to 365 days after release for all 1,086 test films with a budget, and `budget_availability.py` classifies them and re-scores the two final models ([report](outputs/budget_availability/report.md)).

| Budget entry time (test films with a budget) | Films | Share |
|---|---:|---:|
| Entered before release | 253 | 23.3% |
| Entered after release | 631 | 58.1% |
| Undetermined (no valid edit within 365 days of release) | 202 | 18.6% |

Of the 253 budgets entered before release, 60.9% of the last pre-release values are within 5% of the snapshot value. The two final models were refitted with their locked parameters on the same 9,143 fit films (the refitted test predictions equal the saved ones) and re-scored on all 2,007 test films with stricter budget inputs; training data are unchanged. Changes are relative to the snapshot budgets, with 95% paired bootstrap intervals.

| Model | Budgets used on the test set | Films with a budget | Test RMSLE | Test within 2x |
|---|---|---:|---:|---:|
| Tabular ensemble | Snapshot budgets | 1,086 | 1.063 | 48.1% |
| Tabular ensemble | After-release budgets removed | 455 | 1.101 (+0.038 [+0.016, +0.058]) | 45.8% (-2.3 [-3.9, -0.6] pts) |
| Tabular ensemble | Only verified pre-release budgets | 253 | 1.099 (+0.036 [+0.011, +0.060]) | 45.9% (-2.2 [-4.1, -0.3] pts) |
| Within-2x method | Snapshot budgets | 1,086 | 1.065 | 49.2% |
| Within-2x method | After-release budgets removed | 455 | 1.123 (+0.058 [+0.034, +0.082]) | 46.9% (-2.3 [-3.9, -0.8] pts) |
| Within-2x method | Only verified pre-release budgets | 253 | 1.122 (+0.057 [+0.030, +0.084]) | 47.3% (-1.9 [-3.7, -0.1] pts) |

**A model without budgets.** The entry time of training budgets cannot be checked: TMDB's change history starts on 2012-10-05, and 5,793 of the 6,800 training films with a budget (85.2%) were released before that date. `budget_free_model.py` therefore removes `log_budget` and `budget_missing` from the 105 features and re-runs the unchanged `optimize_tabular.py`, including its tuning ([report](outputs/budget_free/report.md)). Without budgets, tuning selects LightGBM alone (the best blend did not improve tuning RMSLE by the required 0.001), so the within-2x step, which builds on the selected ensemble, does not apply. The linear baseline is not compared, because its inputs are fixed by the proposal and include the budget in both runs.

| Stage 3 model (2,007 test films) | Test RMSLE: with -> without budget | Test within 2x: with -> without budget |
|---|---|---|
| Ridge | 1.088 -> 1.123 (+0.034 [+0.017, +0.053]) | 46.6% -> 45.7% (-0.9 [-2.5, +0.6] pts) |
| Random forest | 1.112 -> 1.178 (+0.066 [+0.044, +0.087]) | 45.7% -> 42.9% (-2.8 [-4.5, -1.0] pts) |
| LightGBM | 1.088 -> 1.132 (+0.043 [+0.025, +0.063]) | 47.9% -> 44.1% (-3.8 [-5.5, -2.0] pts) |
| Quantile LightGBM + CQR | 1.087 -> 1.139 (+0.052 [+0.031, +0.073]) | 48.0% -> 46.4% (-1.6 [-3.4, +0.1] pts) |
| Final tabular model (ensemble -> LightGBM) | 1.063 -> 1.132 (+0.069 [+0.050, +0.088]) | 48.1% -> 44.1% (-4.0 [-5.8, -2.2] pts) |

## Evaluation metrics

- **RMSLE:** root mean squared difference between `log1p` of predicted and actual nominal revenue; lower is better (negative predictions are clipped to zero).
- **Within 2x:** share of predictions between half and twice the actual revenue; higher is better.
- **Interval coverage:** share of actual revenues inside the 80% prediction interval; interval width is summarized by the median ratio of upper to lower bound.
