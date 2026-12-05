# Feature engineering v2

Fit-only vocabularies (9,143 films); selection uses 791 early validation films. Late validation is reserved for calibration. Test labels were not scored during feature selection.

| variant                    |   n_features |   tuning_RMSLE |
|:---------------------------|-------------:|---------------:|
| original_handoff_reference |          101 |       0.960831 |
| fit_vocab_baseline         |          101 |       0.959669 |
| history_support            |          111 |       0.958177 |
| history_support_shrink5    |          116 |       0.957391 |

Locked representation: history_support. Selected 105 features; removed groups: ['hist_director', 'homepage']. Final tuning RMSLE: 0.950351.

New candidates measure eligible historical revenue sample sizes/missingness and shrink entity means towards the eligible past-film global mean with a fixed pseudocount of 5. The prior obeys the same strict earlier-release and 180-day rules.

All 3 extended-history perturbation checks passed. Budget handling remains log-budget plus missingness; no speculative budget imputation was introduced.

These are tuning results, not independent generalization estimates. Test comparisons use the project's original held-out cohort. Snapshot metadata limitations still apply.
