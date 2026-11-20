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
      "learning_rate": 0.03,
      "max_iter": 500,
      "max_leaf_nodes": 15,
      "min_samples_leaf": 100,
      "l2_regularization": 1.0
    },
    "pca_k": 32,
    "text_selected_over_k0": true,
    "best_candidate_k": 32
  },
  "knn": {
    "n_neighbors": 30,
    "weights": "distance",
    "w_text": 1.0,
    "pca_k": 32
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
| ensemble_tabular      | tabular      |                   | split-conformal (val) |        1.065 | 48.2%            | 78.6%           |         13.477 |       1.011 | 53.8%           |                |
| lgbm_tabular          | tabular      |                   | split-conformal (val) |        1.089 | 47.2%            | 75.5%           |         12.547 |       1.016 | 53.4%           |                |
| ridge_tabular         | tabular      |                   | split-conformal (val) |        1.091 | 47.3%            | 80.2%           |         15.087 |       1.064 | 51.8%           |                |
| histgb_tabular_text   | tabular+text | all-mpnet-base-v2 | split-conformal (val) |        1.101 | 46.6%            | 78.1%           |         14.468 |       1.029 | 52.8%           |                |
| lgbm_quantile_tabular | tabular      |                   | CQR (val)             |        1.102 | 48.1%            | 77.8%           |         16.942 |       1.032 | 54.2%           |                |
| rf_tabular            | tabular      |                   | split-conformal (val) |        1.109 | 46.5%            | 78.7%           |         15.684 |       1.057 | 51.1%           |                |
| knn                   | tabular+text | all-mpnet-base-v2 | split-conformal (val) |        1.25  | 39.8%            | 79.0%           |         25.761 |       1.2   | 42.6%           |                |
| lr_baseline           | tabular      |                   | split-conformal (val) |        1.347 | 36.6%            | 77.8%           |         27.092 |       1.285 | 39.1%           |                |
| ridge_text_only       | text         | all-mpnet-base-v2 | split-conformal (val) |        1.624 | 30.4%            | 78.7%           |         67.35  |       1.535 | 32.9%           |                |
