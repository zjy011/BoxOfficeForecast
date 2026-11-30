# Feature improvement: final result

Fit-only vocabularies and early-validation-only feature selection are now available in an isolated handoff.
New candidates measure eligible historical revenue sample counts/missingness and past-only shrinkage (pseudocount 5).
The frozen selection retained 105 features, removed director history and homepage, and rejected the extra shrinkage columns under the minimum-gain rule.

Selection used 9,143 fit and 791 tuning films; 880 calibration films remained reserved.
The fixed analysis model's tuning RMSLE changed from 0.960831 (original handoff) to 0.950351.
This is a feature-selection result, not an independent generalization estimate.

## Final model comparison

| model               |   previous_test_RMSLE |   new_test_RMSLE |   previous_within_2x |   new_within_2x |
|:--------------------|----------------------:|-----------------:|---------------------:|----------------:|
| ensemble_tabular    |               1.06542 |          1.06315 |             0.481814 |        0.481315 |
| lgbm_tabular        |               1.08927 |          1.08839 |             0.472347 |        0.478824 |
| histgb_tabular_text |               1.101   |          1.08535 |             0.466368 |        0.473343 |
| knn                 |               1.24986 |          1.25181 |             0.398107 |        0.389138 |
| ridge_text_only     |               1.62446 |          1.62446 |             0.304434 |        0.304434 |

The ensemble's RMSLE improvement is small; its within-2x accuracy did not improve.
The tabular+text model improved, whereas KNN did not. No statistically significant test gain is claimed.
The majority-within-2x goal remains unmet. Feature decisions were locked before these new test scores.
This test cohort has been inspected in previous runs, so these are retrospective rather than fresh blind-test results.
Re-tuning and differences in execution environments mean the archived/new test comparison does not isolate a feature-only causal effect.

## Verification and limitations

50 tests passed. Both new training manifests completed and their recorded input/source hashes match.
Prediction IDs/labels align; all prediction values and intervals are finite and ordered.
Original feature inputs match Git after line-ending normalization; archived raw byte hashes are not cross-platform line-ending invariant.
All 3 extended-history perturbation checks passed.
Historical features retain rolling availability with a 180-day lag, including eligible earlier validation/test revenues.
Sample counts measure entity-film appearances; snapshot metadata availability is still incompletely verified.

## Handoff

- Feature datasets, manifest and selection: `outputs/features_v2/features/`
- Feature-selection experiments: `outputs/features_v2/report.md`
- New stage 3 comparison: `outputs/tabular_features_v2/model_comparison.md`
- New stage 4 report: `outputs/stage4_features_v2/report.md`
- Integrity summary: `outputs/features_v2/verification.json`

Set BOF_FEATURES_DIR to the new features directory when using this handoff.
Existing teammate reports were not overwritten. No budget imputation was introduced without tuning evidence.
