# Stage 4 residual correction

Chronological out-of-fold tabular predictions generated the residual targets. Text Ridge and comparable-film KNN trained on those targets. Only the 791 early-validation films selected the correction; 880 late-validation films calibrated the interval. Test was opened after selection was saved.

```json
{
  "candidate": "text_ridge_1000",
  "strength": 0.25,
  "tuning_RMSLE": 0.9605976410454451,
  "tuning_within_2x": 0.5916561314791403,
  "best_tuning_RMSLE": 0.9474202282289528,
  "RMSLE_guardrail": 0.02,
  "fit_count": 9143,
  "oof_count": 5600,
  "tuning_count": 791,
  "calibration_count": 880,
  "test_labels_used_for_selection": false,
  "calibration_labels_used_for_selection": false
}
```

| model                 | group        | text              | interval              |   test_RMSLE | test_within_2x   | test_coverage   |   test_width_x |   val_RMSLE | val_within_2x   | val_coverage   |
|:----------------------|:-------------|:------------------|:----------------------|-------------:|:-----------------|:----------------|---------------:|------------:|:----------------|:---------------|
| ensemble_tabular      | tabular      |                   | split-conformal (val) |        1.063 | 48.1%            | 77.8%           |         12.552 |       1.01  | 53.9%           |                |
| ensemble_within2x     | tabular      |                   | split-conformal (val) |        1.065 | 49.2%            | 79.3%           |         13.338 |       1.015 | 55.2%           |                |
| ensemble_residual     | tabular+text | all-mpnet-base-v2 | split-conformal (val) |        1.068 | 49.0%            | 79.0%           |         13.247 |       1.016 | 55.3%           |                |
| lgbm_quantile_tabular | tabular      |                   | CQR (val)             |        1.087 | 48.0%            | 78.8%           |         17.537 |       1.024 | 54.2%           |                |
| ridge_tabular         | tabular      |                   | split-conformal (val) |        1.088 | 46.6%            | 79.7%           |         14.636 |       1.067 | 50.7%           |                |
| lgbm_tabular          | tabular      |                   | split-conformal (val) |        1.088 | 47.9%            | 76.8%           |         13.155 |       1.016 | 52.7%           |                |
| rf_tabular            | tabular      |                   | split-conformal (val) |        1.112 | 45.7%            | 79.2%           |         15.699 |       1.06  | 51.0%           |                |
| lr_baseline           | tabular      |                   | split-conformal (val) |        1.347 | 36.6%            | 77.8%           |         27.092 |       1.285 | 39.1%           |                |
