# Report

Archived tabular regression run on feature snapshot `a444f27`. The point model is LightGBM. The interval model is independently tuned LightGBM quantile regression with CQR calibration. The official handoff uses the [proposal split](../tabular_proposal/report.md).

## Final results

| model                 | group   | text   | interval              |   test_RMSLE | test_within_2x   | test_coverage   |   test_width_x |   val_RMSLE | val_within_2x   | val_coverage   |
|:----------------------|:--------|:-------|:----------------------|-------------:|:-----------------|:----------------|---------------:|------------:|:----------------|:---------------|
| lgbm_tabular          | tabular |        | split-conformal (val) |        1.061 | 48.8%            | 78.6%           |         12.773 |       1.077 | 52.3%           |                |
| lgbm_quantile_tabular | tabular |        | CQR (val)             |        1.066 | 49.7%            | 79.7%           |         16.238 |       1.092 | 52.6%           |                |
| ridge_tabular         | tabular |        | split-conformal (val) |        1.08  | 48.1%            | 81.8%           |         16.499 |       1.139 | 48.3%           |                |
| rf_tabular            | tabular |        | split-conformal (val) |        1.091 | 47.7%            | 79.9%           |         15.465 |       1.129 | 47.6%           |                |
| lr_baseline           | tabular |        | split-conformal (val) |        1.345 | 36.4%            | 78.2%           |         27.726 |       1.342 | 37.7%           |                |


The selected point model has test RMSLE 1.060768 and within-factor-two accuracy 48.83%.
The quantile model has 79.67% test interval coverage; the median upper/lower bound ratio is 16.24.
Results cover the same 2,007 test films in the supplied feature snapshot.
The linear baseline, Ridge, and random forest are retained for comparison, not as alternative
final selections based on the test scores.

## Training protocol

- Input columns are the 101 entries in selected_features.json; the linear baseline uses 24 basic predictors.
- Original train and validation files are reallocated internally without modifying any feature file.
- Fitting uses 10,366 records with releases through 2018-08-17.
- Calibration uses 651 records released from 2019-02-13 through 2021-02-12.
- Every fitting and CV boundary retains a 180-day label-availability interval and complete release dates.
- Three recent 24-month calendar folds select point models by pooled RMSLE.
- The 10th, 50th, and 90th percentile models are independently selected by CV pinball loss.
- Calibration is excluded from regressor selection and fitting. The fitted model remains unchanged after calibration.

Validation prediction files contain 775 reserved holdout films, including 124 whose labels are
unavailable at the calibration cutoff. Those 124 records do not calibrate intervals. No validation
output identifier belongs to the fitting population. Calibration-set coverage is not independent
evaluation evidence; the model comparison therefore omits validation coverage.

## Final configuration

LightGBM uses 31 leaves, minimum 20 samples per leaf, learning rate 0.01, row and column
sampling fractions of 0.8, 1,800 trees, and random seed 441. Exact settings for all models are
in selection.json and predictions/*.json. The independently tuned quantile models use
300, 1,200, and 600 trees for the 10th, 50th, and 90th percentiles, respectively.

A subsequent 41-configuration benchmark did not establish a reliable improvement over this
point model. Its compact comparison is retained under analysis/benchmark_summary.md and
analysis/benchmark_comparison.csv. No experimental blend replaces the selected LightGBM.

## Evaluation handoff

Use handoff.json as the release index. Predictions are under predictions/ with columns
imdb_id, tmdb_id, title, release_date, split, y_true, y_pred, lo, and hi. All monetary values
are nominal US dollars. Join on split and tmdb_id, not row position.

Use protocol.json, split_membership.csv, and cv_folds.csv to apply the same fitting,
calibration, and validation populations when comparing additional model families. Different
training or calibration protocols should be identified explicitly in comparison tables.
The existing legacy pipeline is retained for compatibility and is not the final training entry point.

## Reproduction

```bash
python scripts/reproduce_final.py --jobs 4 --output-dir outputs/tabular_reproduced
```

This refits the five locked configurations, checks input hashes, and compares point predictions
and interval bounds against this read-only bundle. It does not search or select new parameters.
Use an empty output directory. For a fresh development search instead, run:

```bash
python scripts/optimize_tabular.py --jobs 4 --output-dir outputs/tabular_new_search
```

Dependency versions are recorded in requirements-lock.txt. The standard requirements.txt is
sufficient for these models; no experimental CatBoost dependency is required. macOS LightGBM
also requires libomp. Numerical comparisons use rtol=1e-8 and atol=1e-6.

## Integrity and limits

All 41 final handoff tests passed. A fresh refit using the packaged code reproduced every point prediction and interval bound for all five models exactly (maximum absolute log-prediction difference 0.0). Evidence is in verification/reproduction_checks.csv and verification/reproduction.json. The verified primary estimator is saved in models/lgbm_tabular.joblib; use the feature order in selected_features.json for inference.

Time audits report zero same-day/future source records and zero immature source labels.
All prediction identifiers are unique, values are finite, and interval bounds are ordered.
Input fingerprints identify the exact supplied feature snapshot. Historical training-source hashes
are retained separately from packaged-source hashes because later documentation, naming, and
handoff preparation do not change the numerical model results.

External feature selection is fixed rather than reconstructed within CV folds. Temporal shifts
can affect coverage, and an 80% nominal interval is not an unconditional future guarantee.
The historical test cohort has been evaluated repeatedly; these are retrospective comparisons,
not a new unseen evaluation. The RMSLE target of 0.7 was not reached.
