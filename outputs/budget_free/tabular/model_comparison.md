| model                 | group   | text   | interval              |   test_RMSLE | test_within_2x   | test_coverage   |   test_width_x |   val_RMSLE | val_within_2x   | val_coverage   |
|:----------------------|:--------|:-------|:----------------------|-------------:|:-----------------|:----------------|---------------:|------------:|:----------------|:---------------|
| ridge_tabular         | tabular |        | split-conformal (val) |        1.123 | 45.7%            | 82.6%           |         19.723 |       1.123 | 48.1%           |                |
| lgbm_tabular          | tabular |        | split-conformal (val) |        1.132 | 44.1%            | 80.5%           |         17.397 |       1.077 | 50.2%           |                |
| lgbm_quantile_tabular | tabular |        | CQR (val)             |        1.139 | 46.4%            | 80.9%           |         21.308 |       1.087 | 49.9%           |                |
| rf_tabular            | tabular |        | split-conformal (val) |        1.178 | 42.9%            | 81.6%           |         22.961 |       1.132 | 46.8%           |                |
| lr_baseline           | tabular |        | split-conformal (val) |        1.347 | 36.6%            | 77.8%           |         27.092 |       1.285 | 39.1%           |                |
