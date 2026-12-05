# Pre-Release Box Office Forecasting

CS 441 (Fall 2026) course project. The task is to predict a film's worldwide box office revenue, as log(revenue), from information available before release, together with an 80% prediction interval. All data come from the TMDB API through this project's own crawler. Model and feature selection use pre-test films; the test cohort has been evaluated in multiple retrospective experiments, as described below.

The project has four stages plus extension experiments:

| Stage | Content | Scripts |
|---|---|---|
| 1 | Data collection and cleaning | `data_retrieval/tmdb_crawler.py`, `data_retrieval/build_dataset.py`, `scripts/data_checks.py` |
| 2 | Feature engineering and feature analysis | `scripts/feature_engineering.py`, `scripts/feature_analysis.py` |
| 3 | Tabular models using the proposal split | `scripts/optimize_tabular.py` |
| 4 | Text features, KNN and unified evaluation | `scripts/text_and_knn.py`, `evaluate.py` |
| Extensions | Experiments E1-E7 | `scripts/extensions.py` |

## Directory structure

```
BoxOfficeForecast/
├── data_retrieval/
│   ├── tmdb_crawler.py          # TMDB API crawler and edit-history queries
│   └── build_dataset.py         # schema -> cleaning -> de-duplication -> inflation conversion -> chronological split
├── src/
│   ├── config.py                # paths and all rule parameters (some overridable by BOF_* environment variables)
│   ├── schema.py                # conversion of one TMDB record into a flat row
│   ├── features.py              # candidate features, feature groups, past-film revenue features, leakage check
│   ├── text.py                  # sentence embeddings (all-mpnet-base-v2) and TF-IDF + SVD
│   ├── models.py                # rolling-origin CV search, conformal / CQR intervals, training protocol
│   └── metrics.py               # RMSLE, within-2x accuracy, interval coverage and width, paired bootstrap
├── scripts/
│   ├── data_checks.py           # stage 1: evidence for the cleaning rules
│   ├── feature_engineering.py   # stage 2: candidate features + leakage checks
│   ├── feature_analysis.py      # stage 2: feature statistics and feature-group selection
│   ├── tabular_models.py        # stage 3: linear baseline, Ridge, random forest, LightGBM, LightGBM quantile
│   ├── text_and_knn.py          # stage 4: text-only Ridge, histogram boosting + text PCA, KNN, then evaluate.py
│   └── extensions.py            # extension experiments E1-E7
├── evaluate.py                  # unified evaluation -> outputs/model_comparison.{csv,md}
├── compute_text_embeddings.py   # fills the sentence-embedding cache for films that are not in it
├── run_experiments.py           # runs the main configuration and the controlled experiments r0-r4
├── compare_runs.py              # compares the runs -> outputs/experiments_summary.md
├── tests/
│   ├── test_crawler_offline.py  # crawler paging, stop rule, resume logic, field parsing (mocked TMDB responses)
│   └── test_pipeline.py         # history-feature leakage rule, rolling folds, search widening, feature groups
├── requirements.txt
├── requirements-embeddings.txt  # sentence-transformers, only needed to embed films missing from the cache
├── .env                         # TMDB_API_TOKEN (not committed; listed in .gitignore)
├── data/
│   ├── raw/
│   │   ├── tmdb_movies.jsonl                # raw crawl: 40,759 films (not committed; listed in .gitignore)
│   │   ├── CPIAUCSL.csv                     # FRED CPI-U, monthly
│   │   ├── text_embedding_cache_mpnet.npz   # all-mpnet-base-v2 vectors (21,008 films; covers every film in data/splits)
│   │   ├── budget_history.jsonl             # budget edit histories of the 1,086 test films with a budget
│   │   ├── credit_history.jsonl             # cast/crew/homepage edit counts of 300 sampled test films
│   │   ├── revenue_history.jsonl            # revenue edit histories of 300 sampled validation films
│   │   └── stop_rule_check.jsonl            # 12 months re-crawled without the stop rule (4,773 films)
│   ├── DATA.md, cleaning_log.json           # data description and rows removed per rule
│   ├── splits/{train,val,test}_raw.csv      # cleaned data
│   └── features/
│       ├── {train,val,test}_features.csv    # candidate features
│       ├── FEATURES.md                      # feature description and candidate groups
│       └── selected_features.json           # feature columns used by the models
└── outputs/
    ├── analysis/                # data checks, feature analysis and hyperparameter search tables (CSV / MD)
    ├── predictions/             # <model>.csv (val and test predictions with 80% intervals) and <model>.json
    ├── figures/                 # lgbm_feature_importance.png
    └── logs/                    # console output of each pipeline step
```

## Final tabular model handoff

The [official tabular results](outputs/tabular_proposal/report.md) follow the original 70/15/15 split. Models fit on eligible records from the original training split. The original validation split provides separate tuning and calibration periods. Each model publishes predictions for all 2,007 validation films and 2,007 test films. See the [handoff guide](TABULAR_MODELS.md) for the prediction files and evaluation interface.

```bash
python scripts/optimize_tabular.py --jobs 4 --output-dir outputs/tabular_proposal_rerun
```

Use a new empty output directory. The [archived run](outputs/tabular_legacy/report.md) used a different fitting population. The legacy reproduction command is in the [handoff guide](TABULAR_MODELS.md#reproduce-the-archived-run).

## Current Stage 2–4 results and evaluation status

The test set is our own application-specific evaluation: films were collected from the TMDB API with this project's crawler, filtered by our inclusion rules, and assigned to the most recent 15% by release date. It is not an existing machine-learning benchmark or a dataset prepared for machine learning. The original split contains 9,365 training, 2,007 validation, and 2,007 test films.

The [Stage 2 feature update](outputs/features_v2/report.md) selected features using only eligible training films and the earlier validation tuning block. The [Stage 3 within-factor-two experiment](outputs/stage3_within2x/report.md) locked its point-model choice on 791 tuning films and used 880 later validation films for interval calibration. Its test RMSLE is 1.065, and 988 of 2,007 predictions (49.2%) are within a factor of two of actual revenue, compared with 48.1% for the updated tabular ensemble. Thus the proposal's “most predictions” performance target is not yet met. The [Stage 4 residual experiment](outputs/stage4_residual/report.md) achieved 49.0% on the same test set and did not improve that metric.

Test scores from earlier project experiments have already been viewed. These subsequent scores are retrospective evaluations, not a fresh blind test; future model choices should use only training-time temporal cross-validation or the tuning subset before reporting test results. TMDB metadata were collected as a later snapshot, so the pre-release availability of every budget, credit, and text field cannot be verified for every film. The [known limitations](#known-limitations) and edit-history checks describe this constraint.

## Setup

On macOS, LightGBM requires the OpenMP runtime: `brew install libomp`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# only needed to embed films that are not yet in data/raw/text_embedding_cache_mpnet.npz:
pip install -r requirements-embeddings.txt
```

The crawler reads a TMDB API Read Access Token from the variable `TMDB_API_TOKEN` in a file `.env` at the project root (alternatively the environment variables `TMDB_API_TOKEN` or `TMDB_API_KEY`). The CPI file is downloaded from FRED:

```bash
curl -o data/raw/CPIAUCSL.csv "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"
```

The package versions used for the results are listed at the top of `requirements.txt`. The random seed is 441 (`src/config.py`).

## How to run each stage

All commands are run from the project root with the virtual environment active. Without `BOF_*` environment variables, every script uses the main configuration in `src/config.py`. To keep the console output, redirect it to `outputs/logs/<script name>.log`, as `run_experiments.py` does.

```bash
# Stage 1: data collection and cleaning
python data_retrieval/tmdb_crawler.py --start-year 1980 --end-year 2026   # raw crawl (resumable)
python data_retrieval/build_dataset.py                                   # cleaning and chronological split
python data_retrieval/tmdb_crawler.py --stop-rule-check 12               # evidence for the crawler's stop rule
python data_retrieval/tmdb_crawler.py --revenue-history 300              # evidence for the 180-day rule
python scripts/data_checks.py                                            # evidence for the cleaning rules

# Stage 2: feature engineering and feature analysis
python scripts/feature_engineering.py
python scripts/feature_analysis.py

# Stage 3: tabular models
python scripts/tabular_models.py

# Stage 4: official proposal protocol, text features, KNN and unified evaluation
python compute_text_embeddings.py        # only if films are missing from the embedding cache
python scripts/text_and_knn.py --jobs 4 --output-dir outputs/final_stage4_rerun

# Extensions (needs the stage 3 and 4 outputs)
python data_retrieval/tmdb_crawler.py --budget-history                   # input of E6
python data_retrieval/tmdb_crawler.py --credit-history 300               # input of E7
python scripts/extensions.py

# Controlled experiments and their comparison
python run_experiments.py                # main configuration and r0-r4; or name runs, e.g. python run_experiments.py main
python compare_runs.py

# Tests
python -m pytest tests -q
```

`run_experiments.py` runs, for the main configuration, `build_dataset.py`, `feature_engineering.py`, `data_checks.py`, `feature_analysis.py`, `tabular_models.py`, `text_and_knn.py` and `extensions.py` in this order, writes their console output to `outputs/logs/` and finally writes `outputs/RUN.txt`; the controlled experiments run `build_dataset.py`, `feature_engineering.py`, `tabular_models.py` and `text_and_knn.py` into `runs/<name>/`. The crawler steps are not part of `run_experiments.py`.

## Stage 1: Data collection and cleaning

### Collection

`tmdb_crawler.py` calls `/discover/movie` month by month, sorted by revenue and restricted to theatrical releases (release types 2 and 3), and then `/movie/{id}` with credits, keywords, external ids and per-country release dates for every film. Within a month, crawling stops after the first page on which no film has revenue. The raw crawl (snapshot date 2026-11-17) contains 40,759 films.

### Inclusion rules

Applied in this order (`data/cleaning_log.json`, `data/DATA.md`):

| Rule | Rows removed / set to missing |
|---|---|
| No release date | 65 |
| Released before 1980 | 0 |
| Status is not Released | 8 |
| Worldwide revenue < $1,000,000 (nominal) | 27,154 |
| Released less than 180 days before the snapshot | 153 |
| Duplicates (imdb_id, then tmdb_id, then title + release date) | 0 |
| Budget < $1,000 -> set to missing (row kept) | 4,115 |
| Runtime <= 0 -> set to missing (row kept) | 111 |

40,759 films -> 13,379 films, sorted by release date and split 70/15/15:

| Split | Films | Release dates | Median revenue (nominal) | Budget missing |
|---|---|---|---|---|
| train | 9,365 | 1980-01-08 to 2016-07-21 | $14.25M | 25.7% |
| val | 2,007 | 2016-07-21 to 2021-08-12 | $9.40M | 39.0% |
| test | 2,007 | 2021-08-12 to 2026-05-21 | $9.40M | 45.9% |

Because of the revenue threshold, all results apply to films with a worldwide gross of at least $1,000,000.

**Inflation adjustment**: `cpi_factor` = CPI(2026-10) / CPI(release month), from FRED CPIAUCSL (US CPI for all urban consumers, seasonally adjusted). 2025-10 is empty in the FRED series and is interpolated on the log scale from the neighboring months. Budget, revenue and the past-film revenue features are in 2026-10 dollars; predictions are converted back to nominal dollars before evaluation.

### Data checks

`scripts/data_checks.py` produces the evidence for the cleaning rules from pre-test films (train + val); its decision rules are written in the script before the results.

**Minimum revenue** (`outputs/analysis/revenue_threshold_val.csv`, `revenue_threshold_counts.csv`). Candidates: $1K, $10K, $100K and $1M. For each candidate the dataset is rebuilt and split, the candidate features are built, and a fixed LightGBM configuration (`LGB_ANALYSIS` in `src/models.py`) is evaluated by rolling-origin CV (see Stage 3). All candidates are compared on the same films: the films that fall into the CV validation windows of every candidate (5,318 films, all with revenue >= $1M). Decision rule: the lowest threshold whose RMSLE is not significantly worse than the best one (95% paired bootstrap interval of the difference includes 0).

| Candidate minimum revenue | Films after cleaning | CV RMSLE on the 5,318 common films | Within 2x | Difference to best [95% interval] |
|---|---|---|---|---|
| $1,000 | 21,006 | 1.417 | 44.8% | +0.423 [+0.390, +0.458] |
| $10,000 | 19,742 | 1.317 | 46.1% | +0.324 [+0.296, +0.353] |
| $100,000 | 17,366 | 1.125 | 49.8% | +0.132 [+0.114, +0.149] |
| $1,000,000 | 13,379 | 0.994 | 53.8% | best |

$1,000,000 is selected. The same comparison on the 7,230 films with revenue >= $100K that are common to the three lower candidates gives 1.462 ($1K), 1.378 ($10K) and 1.310 ($100K).

**Signs of placeholder revenue values** (`placeholder_stats.csv`, pre-test films with revenue >= $1K, 17,855 films). The share of films with revenue below $100K rises from 4.8% (releases 1980-1984) to 27.9% (2020 onward). The five most frequent revenue values are round numbers: $10,000 (109 films), $100,000 (81), $1,000 (75), $500,000 (61) and $1,000,000 (54). Revenue exactly equals budget for 219 films, 154 of them with revenue below $100K.

**Minimum budget** (`budget_small_values.csv`, raw budget values of pre-test films):

| Raw budget | Films | Median revenue / budget |
|---|---|---|
| 1-9 | 5 | 2,456,760 |
| 10-99 | 4 | 116,667 |
| 100-999 | 3 | 5,330 |
| 1,000-9,999 | 5 | 215 |
| 10,000-99,999 | 39 | 100 |
| >= 100,000 | 8,134 | 1.9 |

**Completed theatrical run (180 days)** (`run_length.csv`): days from release to the first digital (TMDB release type 4) and physical (type 5) release, for pre-test films with such a date on or after the release date.

| Release | Films released | Films with a date | Median days | Within 180 days |
|---|---|---|---|---|
| digital | 2010-2016 | 1,889 | 113 | 62.7% |
| digital | 2017 onward | 1,395 | 64.5 | 79.2% |
| physical | 2010-2016 | 1,854 | 146 | 63.7% |
| physical | 2017 onward | 1,104 | 124 | 71.4% |

In addition, `tmdb_crawler.py --revenue-history 300` retrieves the TMDB revenue edits during the first 540 days after release for 300 randomly sampled validation films; `revenue_history_summary.csv` compares the value entered by day 90, 180 and 365 with the current value.

**Start year 1980** (`start_year_val.csv`): restricting the training films to later start years (history features still use all earlier films) gives CV RMSLE 0.9932 (from 1980), 0.9964 (from 1990; difference +0.0033 [-0.0010, +0.0079]) and 1.0000 (from 2000; difference +0.0068 [+0.0007, +0.0131]). Decision rule: keep 1980 unless a later start year is significantly better.

**Crawler stop rule** (`stop_rule_check.csv`): for 12 randomly chosen months, every discover page up to page 20 was walked without the stop rule (4,773 films). In every month, all films with revenue were on pages before the stop page; no film with revenue was missing from the main crawl.

## Stage 2: Feature engineering and feature analysis

### Optional official-protocol feature experiment

`scripts/improve_features.py` builds an isolated feature handoff with vocabulary fitting restricted
to the official fit IDs and feature selection restricted to early validation. It tests eligible
historical-revenue counts/missingness and a past-only shrinkage prior, then runs at most three
group-removal rounds with a minimum tuning RMSLE improvement of 0.001. Late validation labels
and test labels are excluded from feature selection. The original `data/features/` is preserved.

```powershell
python scripts/improve_features.py --jobs 4 --output-dir outputs/features_v2
$env:BOF_FEATURES_DIR = (Resolve-Path outputs/features_v2/features).Path
python scripts/optimize_tabular.py --jobs 4 --output-dir outputs/tabular_features_v2
python scripts/text_and_knn.py --jobs 4 --tabular-dir outputs/tabular_features_v2 --output-dir outputs/stage4_features_v2
Remove-Item Env:BOF_FEATURES_DIR
```

Use new empty output directories for each run. Read `outputs/features_v2/report.md` for the
selection results; downstream comparisons appear in the new stage 3/4 directories. Candidate
features can be rejected: the method does not promise an improvement on the final test cohort,
which has already appeared in earlier retrospective reports.

### Candidate features (`scripts/feature_engineering.py`, `data/features/FEATURES.md`)

Run `python scripts/feature_engineering.py` to regenerate the three feature CSVs from
`data/splits/{train,val,test}_raw.csv`. The step also writes `data/features/feature_manifest.json`
(candidate input columns, separate identifier/label columns, vocabulary and history rules) and
`data/features/leakage_checks.csv` (the five revenue-perturbation checks). CSVs include `revenue`
and `log_revenue` as labels; use the manifest's `feature_columns` or `src.features.feature_columns`
when choosing model inputs. The latter applies the separately selected feature subset when enabled.

Historical revenues must come from a strictly earlier release and satisfy the configured lag;
even with lag 0, own and same-day revenues are excluded. Invalid source revenues are ignored.
The default rolling mode allows earlier validation/test revenues after the lag, assuming a forecast
at each target film's release date. Counts use earlier film appearances without looking at revenue.
Histories cover the cleaned dataset, not complete filmographies. The leakage checks verify historical
revenue timing, not the pre-release availability of snapshot metadata such as budgets or credits.

- Never used: `popularity`, `vote_count`, `vote_average` (values at collection time, reflecting post-release activity) and keywords (TMDB users can add them after release).
- Past-film revenue features (mean and maximum log revenue, and the number of earlier films) for directors, the top-3 cast, writers, production companies and collections. Entities are identified by TMDB ids. An earlier film's revenue is used only if it was released at least 180 days before the target film (`HISTORY_LAG_DAYS`).
- One-hot vocabularies (genres, the 10 most frequent original languages, the 30 most frequent production companies) are built from the training split only.
- Leakage check: for 5 cutoff dates, the revenue of every film released after cutoff - 180 days is replaced with random values and the history features are recomputed. The features of all films released on or before the cutoff are unchanged, and later films' features change (`outputs/logs/feature_engineering.log`: "Leakage checks passed").
- Share of films with a non-missing history feature (train / val / test): director 55.5% / 57.2% / 54.5%, cast 81.3% / 83.8% / 80.9%, company 85.0% / 86.9% / 86.6%, collection 10.8% / 15.5% / 16.1%, writer 58.7% / 64.7% / 61.0%.

There are 101 candidate features in 19 groups; the reason for each group is given in `src/features.FEATURE_GROUPS` and `FEATURES.md`.

### Feature analysis (`scripts/feature_analysis.py`, `outputs/analysis/`)

Only training and validation films are read. Methods:

- per feature, on the training split: coverage, Pearson and Spearman correlation and mutual information with log revenue, each computed on the rows where the feature is not missing (`feature_stats.csv`);
- permutation importance on val of the analysis LightGBM fitted on train, per feature (`feature_stats.csv`) and per group (`permutation_importance.csv`);
- redundancy: feature pairs with |Pearson| >= 0.8 on the training split (`redundancy.csv`, 21 pairs);
- group ablation: rolling-CV RMSLE with each group removed from all candidates, with 95% paired bootstrap intervals (`group_ablation.csv`);
- selection by backward elimination, fixed before the results: repeatedly remove the group whose removal lowers the pooled CV RMSLE the most, as long as removing it does not increase the CV RMSLE (`backward_elimination.csv`);
- a check whether month alone can replace the five date encodings (`season_reduction.csv`);
- sensitivity of the feature constants (`constant_sensitivity.csv`).

Of the 34 candidate features with |Pearson| < 0.05, 14 have permutation importance <= 0 and 30 have mutual information < 0.01 (`outputs/logs/feature_analysis.log`).

Group summary (`feature_group_summary.csv`; ablation = CV RMSLE increase when the group is removed from all candidates, positive = the group helps):

| Group | Features | Reason | Max \|Pearson\| | Group permutation importance | Ablation [95% interval] | Decision |
|---|---|---|---|---|---|---|
| budget | 2 | Production scale; proposal 3c | 0.665 | 0.3734 | +0.0600 [+0.0505, +0.0707] | keep |
| runtime | 1 | Larger productions; proposal 3c | 0.115 | 0.0315 | +0.0084 [+0.0035, +0.0133] | keep |
| year | 1 | Trends over time; proposal 3c | 0.134 | 0.0000 | +0.0230 [+0.0175, +0.0287] | keep |
| season | 5 | Release timing; proposal 3c | 0.083 | 0.0073 | +0.0038 [-0.0002, +0.0080] | keep |
| weekday | 1 | Release day; proposal 3c | 0.078 | -0.0001 | +0.0017 [-0.0019, +0.0053] | keep |
| genres | 20 | Genre; proposal 3c | 0.201 | 0.0116 | +0.0060 [+0.0018, +0.0102] | keep |
| language | 12 | Reachable markets; proposal 3c | 0.385 | 0.0639 | +0.0146 [+0.0098, +0.0201] | keep |
| country | 2 | Distribution reach | 0.426 | 0.0049 | +0.0021 [-0.0015, +0.0056] | keep |
| company_count | 1 | Co-production scale | 0.042 | 0.0013 | +0.0005 [-0.0029, +0.0040] | keep |
| company_onehot | 30 | Most frequent production companies; proposal 3c | 0.173 | 0.0016 | -0.0010 [-0.0046, +0.0026] | drop |
| text_simple | 4 | Marketing effort, translated release | 0.359 | 0.0103 | +0.0019 [-0.0026, +0.0064] | keep |
| homepage | 1 | Marketing effort (collection-time value) | 0.211 | 0.0007 | -0.0002 [-0.0044, +0.0041] | keep |
| collection | 1 | Franchise; proposal 3c | 0.232 | 0.0661 | +0.0179 [+0.0122, +0.0239] | keep |
| cast_crew_counts | 5 | Production size; proposal 3c (collection-time values) | 0.494 | 0.0515 | +0.0089 [+0.0026, +0.0154] | keep |
| hist_director | 3 | Director's past revenue; proposal 3c | 0.551 | 0.0185 | +0.0023 [-0.0020, +0.0064] | drop |
| hist_cast | 3 | Lead actors' past revenue; proposal 3c | 0.411 | 0.0171 | +0.0055 [+0.0007, +0.0102] | keep |
| hist_writer | 3 | Writers' past revenue | 0.547 | 0.0047 | +0.0012 [-0.0029, +0.0052] | keep |
| hist_company | 3 | Companies' past revenue | 0.594 | 0.1081 | +0.0178 [+0.0114, +0.0244] | keep |
| hist_collection | 3 | Earlier films of the collection | 0.865 | 0.0103 | +0.0020 [-0.0015, +0.0054] | keep |

Backward elimination removed `company_onehot` (CV RMSLE 0.9932 -> 0.9922) and then `hist_director` (-> 0.9920); removing any further group increased the CV RMSLE. Selected: 17 groups, 68 features (`data/features/selected_features.json`); selected vs all candidates: CV RMSLE 0.9920 vs 0.9932, difference -0.0012 [-0.0053, +0.0029]. Month alone instead of the five date encodings gave CV RMSLE 0.994 (+0.002 [-0.0018, +0.0054]), so the five encodings are kept (rule: drop them only if month alone is not worse).

Feature constants (decision rule: keep the configured value unless an alternative is better with a 95% interval that excludes 0; the history lag is a leakage-safety rule and is not chosen by performance):

| Constant | Values compared (CV RMSLE) | Configured |
|---|---|---|
| `TOP_CAST` | 1: 0.9978, **3: 0.9920**, 5: 0.9970, 10: 0.9996 | 3 |
| `TOP_LANGUAGES` | 5: 1.0042, **10: 0.9920**, 20: 0.9933 | 10 |
| `HISTORY_LAG_DAYS` | 90: 0.9897 (-0.0023 [-0.0059, +0.0012]), **180: 0.9920**, 365: 0.9980 | 180 |
| `HIST_STATS` | mean: 0.9950, max: 1.0054, **mean+max: 0.9920** | mean + max |

`TOP_COMPANIES` was not compared because the company one-hot group was not selected.

## Stage 3: Tabular models (`scripts/tabular_models.py`)

The results in this historical section describe the legacy pipeline. Use the
[official tabular report](outputs/tabular_proposal/report.md) and [handoff guide](TABULAR_MODELS.md)
for the selected temporal/calibration protocol and current release.

### Models

- **Linear regression** on budget, genres and release timing (24 features): the baseline defined in proposal 4c.
- **Ridge** on all selected features: correlated one-hot columns make ordinary least squares unstable; the L2 penalty shrinks correlated coefficients together.
- **Random forest** and **LightGBM**: the features mix numeric values, one-hot indicators and missing values; tree ensembles handle all three without scaling or imputation and model interactions between features.
- **LightGBM quantile regression** (10% / 50% / 90%): a revenue range instead of a single number (proposal 4c), using the tree settings selected for LightGBM.

### Model-selection protocol (`src/models.py`)

Rolling-origin cross-validation over the pre-test films: three consecutive validation windows of 2,007 films (the size of the test split), the last of which is the validation split; each fold trains on all films released before its window. The criterion is the pooled RMSLE over the three windows (`cv_RMSLE`).

| Fold | Training films | Validation window |
|---|---|---|
| 1 | 5,351 | 2007-03-07 to 2012-01-19 |
| 2 | 7,358 | 2012-01-20 to 2016-07-21 |
| 3 | 9,365 | 2016-07-21 to 2021-08-12 |

Search ranges are widened automatically (`cv_search`) whenever the selected value lies on the edge of the searched range, unless the edge is a bound of the allowed range; the result is printed as "boundary check" in `outputs/logs/tabular_models.log`. After selection, each model is refitted on train + val and predicts the test split once. 80% intervals: point models use split-conformal intervals (80% quantile of the absolute log residual of the train-only model on val); quantile models use their 10% and 90% predictions.

### Selected hyperparameters

| Model | Search | Selected | CV RMSLE | Boundary check |
|---|---|---|---|---|
| Ridge | alpha in {1, 10, 100, 1000, 10000} | alpha = 100 | 1.0355 | interior |
| Random forest | min_samples_leaf in {1, 2, 4, 8, 16} x max_features in {0.2, 0.33, 0.5, 0.7, 1.0} (100 trees); then max_depth in {None, 12, 20, 30}; then trees in {100, 200, 300, 500, 1000} | min_samples_leaf = 4, max_features = 0.5, max_depth = None, 500 trees | 1.0197 | interior; 500 trees is the smallest count within 0.001 of the best (1000 trees: 1.0192) |
| LightGBM, stage 1 | num_leaves in {7, 15, 31, 63, 127} x min_child_samples in {5, 10, 20, 50, 100, 200} (5 added automatically) at learning rate 0.03, subsample 0.8, colsample 0.8; trees 50-4000 | num_leaves = 63, min_child_samples = 10, 300 trees | 0.9880 | interior |
| LightGBM, stage 2 | learning rate in {0.01, 0.03, 0.1} x subsample in {0.48, 0.6, 0.8, 1.0} x colsample in {0.3, 0.5, 0.8, 1.0}; trees scaled by 0.03 / learning rate | learning rate = 0.01, subsample = 0.6, colsample = 0.5, 1200 trees | 0.9865 | interior, except learning rate = 0.01 (lower bound of the allowed range) |

The lower bound learning rate >= 0.01 is a compute bound: the number of trees scales with 1 / learning rate, and at 0.01 every grid point fits up to 12,000 trees per fold. The best CV RMSLE per learning rate is 0.9865 (0.01), 0.9880 (0.03) and 1.0018 (0.1) (`search_lgbm_tabular_stage2.csv`). The full search tables are `outputs/analysis/search_*.csv`.

### Results (`outputs/logs/tabular_models.log`, `outputs/predictions/`)

Test split (2,007 films, nominal dollars); val columns come from the models fitted on the training split only:

| Model | Test RMSLE | Test within 2x | Test 80% interval coverage | Interval width (upper / lower) | Val RMSLE | Val within 2x |
|---|---|---|---|---|---|---|
| LightGBM quantile regression | 1.013 | 51.8% | 67.0% | 8.98x | 1.024 | 54.6% |
| LightGBM | 1.016 | 51.1% | 79.5% | 11.59x | 1.010 | 54.1% |
| Random forest | 1.051 | 49.4% | 79.3% | 13.13x | 1.057 | 50.8% |
| Ridge | 1.070 | 48.2% | 79.3% | 13.00x | 1.069 | 50.9% |
| Linear regression baseline | 1.339 | 37.1% | 77.9% | 25.74x | 1.284 | 39.5% |

The interval width is the median ratio of the upper to the lower bound. The val coverage of the split-conformal intervals is not listed because val is their calibration set. `outputs/figures/lgbm_feature_importance.png` shows the 20 features with the largest share of split gain in the final LightGBM model.

## Stage 4: Text features, KNN and unified evaluation (`scripts/text_and_knn.py`)

- **Text representation** (`src/text.py`): all-mpnet-base-v2 sentence embeddings of "title:tagline:overview" (768 dimensions), cached in `data/raw/text_embedding_cache_mpnet.npz`, which covers all 13,379 films in `data/splits`.
- **Text-only Ridge** on the 768-dimensional embeddings. The early-validation tuning block selects alpha = 1000. Its final test RMSLE is 1.624 and 30.4% of predictions are within 2x.
- **Histogram gradient boosting on tabular features + a PCA of the embeddings** (PCA fitted on the official fit rows only). The number of components and tree settings are selected on the early-validation tuning block. k = 0 is included so the tuning comparison explicitly decides whether text helps.
- **KNN regression**: distance on standardized tabular features plus standardized text PCA columns multiplied by a weight w_text; the early-validation tuning block selects 30 distance-weighted neighbors and w_text = 1. Its test RMSLE is 1.250.
- The tabular+text boosting model selects 32 PCA components and has test RMSLE 1.101. Text helps slightly on the tuning block, but neither text model beats the official tabular ensemble (test RMSLE 1.065).
- At the end, `evaluate.py` computes RMSLE, within-2x accuracy, interval coverage and width for all copied official and new predictions and writes the comparison inside the requested output directory.

Files written by `text_and_knn.py`: `<output>/features/{train,val,test}_text.csv`, predictions `ridge_text_only`, `histgb_tabular_text`, `knn`, search tables `search_histgb_tabular_text.csv` and `search_knn.csv`, and the unified model comparison/report.

## Extension experiments (`scripts/extensions.py`)

| ID | Experiment | Files written by `extensions.py` (under `outputs/`) |
|---|---|---|
| E1 | Conformalized quantile regression (CQR) intervals for the tabular and tabular + text quantile models | `predictions/lgbm_quantile_tabular_cqr.*`, `predictions/lgbm_quantile_tabular_text_cqr.*` |
| E2 | Ablation of the selected feature groups and of text with the tuned LightGBM settings | `ablation.csv` |
| E3 | Leakage contrast: adding popularity / votes, and replacing history features by all-time entity means | `leakage_contrast.csv` |
| E4 | History features from all earlier films (rolling) vs training films only | `history_mode.csv` |
| E5 | Error analysis by revenue range, budget availability and release year; budget known vs missing | `error_analysis.csv`, `budget_group_analysis.csv`, `figures/test_predictions.png` |
| E6 | Whether test budgets were on TMDB before release (`budget_history.jsonl`), and the test metrics when only pre-release budgets are used | `budget_history_test.csv`, `budget_history_summary.csv`, `budget_strict_test.csv` |
| E7 | Cast, crew and homepage additions before vs after release (`credit_history.jsonl`) | `credit_history_summary.csv` |

## Controlled experiments (`run_experiments.py`, `compare_runs.py`)

Each controlled experiment changes one factor relative to `r0_baseline` and uses all candidate features:

| Run | Configuration |
|---|---|
| `r0_baseline` | TF-IDF + SVD text, minimum revenue $1,000, no company one-hot, nominal dollars |
| `r1_mpnet` | all-mpnet-base-v2 text embeddings |
| `r2_company_onehot` | one-hot for the 30 most frequent production companies |
| `r3_inflation` | budget and revenue in 2026-10 dollars |
| `r4_minrev_1m` | minimum revenue $1,000,000 |
| `main` | r1-r4 combined, plus feature-group selection |

`compare_runs.py` compares the runs on the films common to all validation splits (with 95% paired bootstrap intervals relative to `r0_baseline`) and on the films common to all test splits, and writes `outputs/experiments_summary.md` and `outputs/experiments_*.csv`.

## Evaluation metrics (`src/metrics.py`)

- RMSLE = sqrt(mean((log1p(predicted) - log1p(actual))^2)); the models predict log1p(revenue), so the RMSE in log space is the RMSLE.
- Within 2x: share of predictions between 0.5 and 2 times the actual revenue (proposal 3b, 3e).
- Interval coverage: share of actual values inside the 80% prediction interval; interval width: median ratio of upper to lower bound.

## Known limitations

- Budget, revenue and credits are TMDB values at collection time; the movie-details endpoint does not say when a value was entered. The edit-history queries (`--budget-history`, `--credit-history`, `--revenue-history`) give partial evidence.
- Revenue is worldwide gross in US dollars as recorded on TMDB; the inflation adjustment uses the US CPI of the release month.
- Past-film revenue features use only the films in this dataset, not complete filmographies.
- Results apply to films with a worldwide gross of at least $1,000,000.
