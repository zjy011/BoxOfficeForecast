# Within-factor-two Stage 3 extension

Selection objective: maximize early-validation within-2x subject to RMSLE no more than 0.02
above the best tuning RMSLE. Test and calibration labels were not used for selection.

```json
{
  "strategy": {
    "model": "lgbm_quantile_tabular",
    "offset": -0.1,
    "kind": "single"
  },
  "tuning_RMSLE": 0.9616569341333405,
  "tuning_within_2x": 0.5916561314791403,
  "best_tuning_RMSLE": 0.9419582517327446,
  "RMSLE_guardrail": 0.02,
  "combination_candidates": [
    "ensemble_tabular",
    "lgbm_tabular",
    "hist_squared_error_31_50_300",
    "hist_absolute_error_31_50_300",
    "lgbm_quantile_tabular"
  ],
  "fit_count": 9143,
  "tuning_count": 791,
  "calibration_count": 880,
  "chosen_without_test_or_calibration_labels": true
}
```

| model                 | group   | text   | interval              |   test_RMSLE | test_within_2x   | test_coverage   |   test_width_x |   val_RMSLE | val_within_2x   | val_coverage   |
|:----------------------|:--------|:-------|:----------------------|-------------:|:-----------------|:----------------|---------------:|------------:|:----------------|:---------------|
| ensemble_tabular      | tabular |        | split-conformal (val) |        1.063 | 48.1%            | 77.8%           |         12.552 |       1.01  | 53.9%           |                |
| ensemble_within2x     | tabular |        | split-conformal (val) |        1.065 | 49.2%            | 79.3%           |         13.338 |       1.015 | 55.2%           |                |
| lgbm_quantile_tabular | tabular |        | CQR (val)             |        1.087 | 48.0%            | 78.8%           |         17.537 |       1.024 | 54.2%           |                |
| ridge_tabular         | tabular |        | split-conformal (val) |        1.088 | 46.6%            | 79.7%           |         14.636 |       1.067 | 50.7%           |                |
| lgbm_tabular          | tabular |        | split-conformal (val) |        1.088 | 47.9%            | 76.8%           |         13.155 |       1.016 | 52.7%           |                |
| rf_tabular            | tabular |        | split-conformal (val) |        1.112 | 45.7%            | 79.2%           |         15.699 |       1.06  | 51.0%           |                |
| lr_baseline           | tabular |        | split-conformal (val) |        1.347 | 36.6%            | 77.8%           |         27.092 |       1.285 | 39.1%           |                |
