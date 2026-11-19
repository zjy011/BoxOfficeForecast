| model                 | group   | text   | interval              |   test_RMSLE | test_within_2x   | test_coverage   |   test_width_x |   val_RMSLE | val_within_2x   | val_coverage   |
|:----------------------|:--------|:-------|:----------------------|-------------:|:-----------------|:----------------|---------------:|------------:|:----------------|:---------------|
| ensemble_tabular      | tabular |        | split-conformal (val) |        1.065 | 48.2%            | 78.6%           |         13.477 |       1.011 | 53.8%           |                |
| lgbm_tabular          | tabular |        | split-conformal (val) |        1.089 | 47.2%            | 75.5%           |         12.547 |       1.016 | 53.4%           |                |
| ridge_tabular         | tabular |        | split-conformal (val) |        1.091 | 47.3%            | 80.2%           |         15.087 |       1.064 | 51.8%           |                |
| lgbm_quantile_tabular | tabular |        | CQR (val)             |        1.102 | 48.1%            | 77.8%           |         16.942 |       1.032 | 54.2%           |                |
| rf_tabular            | tabular |        | split-conformal (val) |        1.109 | 46.5%            | 78.7%           |         15.684 |       1.057 | 51.1%           |                |
| lr_baseline           | tabular |        | split-conformal (val) |        1.347 | 36.6%            | 77.8%           |         27.092 |       1.285 | 39.1%           |                |
