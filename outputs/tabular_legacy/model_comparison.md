| model                 | group   | text   | interval              |   test_RMSLE | test_within_2x   | test_coverage   |   test_width_x |   val_RMSLE | val_within_2x   | val_coverage   |
|:----------------------|:--------|:-------|:----------------------|-------------:|:-----------------|:----------------|---------------:|------------:|:----------------|:---------------|
| lgbm_tabular          | tabular |        | split-conformal (val) |        1.061 | 48.8%            | 78.6%           |         12.773 |       1.077 | 52.3%           |                |
| lgbm_quantile_tabular | tabular |        | CQR (val)             |        1.066 | 49.7%            | 79.7%           |         16.238 |       1.092 | 52.6%           |                |
| ridge_tabular         | tabular |        | split-conformal (val) |        1.08  | 48.1%            | 81.8%           |         16.499 |       1.139 | 48.3%           |                |
| rf_tabular            | tabular |        | split-conformal (val) |        1.091 | 47.7%            | 79.9%           |         15.465 |       1.129 | 47.6%           |                |
| lr_baseline           | tabular |        | split-conformal (val) |        1.345 | 36.4%            | 78.2%           |         27.726 |       1.342 | 37.7%           |                |
