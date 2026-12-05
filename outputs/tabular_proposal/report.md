# Report

This run follows the proposal's original chronological 70/15/15 split. It uses the supplied tabular features and predicts the original 2,007 test films.

| Original split | Records | Role in this run |
|---|---:|---|
| Training | 9,365 | Fit all regressors on the 9,143 films whose labels were available before validation began |
| Validation | 2,007 | Select parameters on 791 earlier films and calibrate intervals on 880 later films. The remaining 336 are excluded from tuning and calibration by the label availability rule |
| Test | 2,007 | Score the locked models on the original test population |

Validation is divided at its midpoint release date, 2018-08-22. Films released on that date belong to the later block. The 180-day label availability rule applies at every boundary, including the training cutoff and the first test date. The fitted regressor stays fixed after calibration.

| model                 | group   | text   | interval              |   test_RMSLE | test_within_2x   | test_coverage   |   test_width_x |   val_RMSLE | val_within_2x   | val_coverage   |
|:----------------------|:--------|:-------|:----------------------|-------------:|:-----------------|:----------------|---------------:|------------:|:----------------|:---------------|
| ensemble_tabular      | tabular |        | split-conformal (val) |        1.065 | 48.2%            | 78.6%           |         13.477 |       1.011 | 53.8%           |                |
| lgbm_tabular          | tabular |        | split-conformal (val) |        1.089 | 47.2%            | 75.5%           |         12.547 |       1.016 | 53.4%           |                |
| ridge_tabular         | tabular |        | split-conformal (val) |        1.091 | 47.3%            | 80.2%           |         15.087 |       1.064 | 51.8%           |                |
| lgbm_quantile_tabular | tabular |        | CQR (val)             |        1.102 | 48.1%            | 77.8%           |         16.942 |       1.032 | 54.2%           |                |
| rf_tabular            | tabular |        | split-conformal (val) |        1.109 | 46.5%            | 78.7%           |         15.684 |       1.057 | 51.1%           |                |
| lr_baseline           | tabular |        | split-conformal (val) |        1.347 | 36.6%            | 77.8%           |         27.092 |       1.285 | 39.1%           |                |

The tuning subset selected a blend of 75% LightGBM and 25% Ridge in log space before test evaluation. Its test RMSLE is 1.065. Standalone LightGBM has test RMSLE 1.089 and 47.2% within a factor of two, compared with 1.061 and 48.8% in the previous run that used earlier validation records for fitting. The comparison changes both the training population and tuning procedure. Quantile LightGBM with CQR has 77.8% test interval coverage against the nominal 80% target.

The validation columns summarize all original validation predictions for diagnostic use. This population includes tuning and calibration films, so the reported validation point metrics are not independent model assessments. The source feature representation and upstream selection are fixed inputs. Separate tuning and calibration roles apply to this tabular run. The same original test cohort is used in the model comparison reports.

Run from the repository root to reproduce the search and fit:

```bash
python scripts/optimize_tabular.py --jobs 4 --output-dir outputs/tabular_proposal_rerun
```

Use `predictions/` for the evaluation handoff. Join by `split` and `tmdb_id`. Each file contains all 2,007 original validation and 2,007 original test predictions. Outputs are in nominal US dollars. See `protocol.json`, `split_membership.csv`, `time_audit.csv`, and `selection.json` for the exact roles, boundaries, and model settings.

All 46 tests passed. Post-run checks verified the input fingerprints, scoring population and labels, fitting and calibration memberships, zero unavailable-label violations, and finite, ordered predictions for all six models.
