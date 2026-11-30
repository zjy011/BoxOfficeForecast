# Unified Stage 4 report

This run uses the proposal's chronological 70/15/15 protocol. Model and PCA choices use only the early
validation tuning block; late validation calibrates intervals; no model is refitted after calibration.
The 2,007 test labels are used only by the final unified evaluation.

Embedding coverage: {'train': 1.0, 'val': 1.0, 'test': 1.0}.

Selected settings:

```json
{
  "ridge_text_only": {
    "alpha": 1000
  },
  "histgb_tabular_text": {
    "params": {
      "learning_rate": 0.05,
      "max_iter": 300,
      "max_leaf_nodes": 31,
      "min_samples_leaf": 50,
      "l2_regularization": 1.0
    },
    "pca_k": 8,
    "text_selected_over_k0": false,
    "best_candidate_k": 0
  },
  "knn": {
    "n_neighbors": 60,
    "weights": "distance",
    "w_text": 1.0,
    "pca_k": 8
  },
  "selection_population": {
    "fit": 9143,
    "tuning": 791,
    "calibration": 880,
    "test": 2007
  },
  "chosen_without_test_or_calibration_labels": true
}
```

| model                 | group        | text              | interval              |   test_RMSLE | test_within_2x   | test_coverage   |   test_width_x |   val_RMSLE | val_within_2x   | val_coverage   |
|:----------------------|:-------------|:------------------|:----------------------|-------------:|:-----------------|:----------------|---------------:|------------:|:----------------|:---------------|
| ensemble_tabular      | tabular      |                   | split-conformal (val) |        1.063 | 48.1%            | 77.8%           |         12.552 |       1.01  | 53.9%           |                |
| histgb_tabular_text   | tabular+text | all-mpnet-base-v2 | split-conformal (val) |        1.085 | 47.3%            | 77.4%           |         13.722 |       1.017 | 53.2%           |                |
| lgbm_quantile_tabular | tabular      |                   | CQR (val)             |        1.087 | 48.0%            | 78.8%           |         17.537 |       1.024 | 54.2%           |                |
| ridge_tabular         | tabular      |                   | split-conformal (val) |        1.088 | 46.6%            | 79.7%           |         14.636 |       1.067 | 50.7%           |                |
| lgbm_tabular          | tabular      |                   | split-conformal (val) |        1.088 | 47.9%            | 76.8%           |         13.155 |       1.016 | 52.7%           |                |
| rf_tabular            | tabular      |                   | split-conformal (val) |        1.112 | 45.7%            | 79.2%           |         15.699 |       1.06  | 51.0%           |                |
| knn                   | tabular+text | all-mpnet-base-v2 | split-conformal (val) |        1.252 | 38.9%            | 79.9%           |         27.794 |       1.217 | 40.7%           |                |
| lr_baseline           | tabular      |                   | split-conformal (val) |        1.347 | 36.6%            | 77.8%           |         27.092 |       1.285 | 39.1%           |                |
| ridge_text_only       | text         | all-mpnet-base-v2 | split-conformal (val) |        1.624 | 30.4%            | 78.7%           |         67.35  |       1.535 | 32.9%           |                |
