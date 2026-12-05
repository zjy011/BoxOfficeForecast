| model                 | group   | text   | interval              |   test_RMSLE | test_within_2x   | test_coverage   |   test_width_x |   val_RMSLE | val_within_2x   | val_coverage   |
|:----------------------|:--------|:-------|:----------------------|-------------:|:-----------------|:----------------|---------------:|------------:|:----------------|:---------------|
| ensemble_tabular      | tabular |        | split-conformal (val) |        1.063 | 48.1%            | 77.8%           |         12.552 |       1.01  | 53.9%           |                |
| ensemble_within2x     | tabular |        | split-conformal (val) |        1.065 | 49.2%            | 79.3%           |         13.338 |       1.015 | 55.2%           |                |
| lgbm_quantile_tabular | tabular |        | CQR (val)             |        1.087 | 48.0%            | 78.8%           |         17.537 |       1.024 | 54.2%           |                |
| ridge_tabular         | tabular |        | split-conformal (val) |        1.088 | 46.6%            | 79.7%           |         14.636 |       1.067 | 50.7%           |                |
| lgbm_tabular          | tabular |        | split-conformal (val) |        1.088 | 47.9%            | 76.8%           |         13.155 |       1.016 | 52.7%           |                |
| rf_tabular            | tabular |        | split-conformal (val) |        1.112 | 45.7%            | 79.2%           |         15.699 |       1.06  | 51.0%           |                |
| lr_baseline           | tabular |        | split-conformal (val) |        1.347 | 36.6%            | 77.8%           |         27.092 |       1.285 | 39.1%           |                |
