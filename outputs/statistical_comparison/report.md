# Statistical comparison of current final models

Post-hoc analysis of 2007 official test films using 20,000 resamples (seed 441). No models were retrained or reselected. Four model pairs and two metrics define one family of eight tests.

## Model scores

| model             |   n_test |   RMSLE |   within_2x |   within_2x_count |   within_2x_Wilson95_low |   within_2x_Wilson95_high |
|:------------------|---------:|--------:|------------:|------------------:|-------------------------:|--------------------------:|
| lr_baseline       |     2007 | 1.34701 |    0.36572  |               734 |                 0.344924 |                  0.387029 |
| ensemble_tabular  |     2007 | 1.06315 |    0.481315 |               966 |                 0.459512 |                  0.50319  |
| ensemble_within2x |     2007 | 1.06509 |    0.492277 |               988 |                 0.47044  |                  0.514143 |
| ensemble_residual |     2007 | 1.0675  |    0.489786 |               983 |                 0.467956 |                  0.511655 |

## Paired differences

All differences are B minus A: negative RMSLE is better; positive within-2x is better. Within-2x changes below are percentage points (pp).

| A                 | B                 | metric         |     B-A | paired 95% CI      | quarter 95% CI     |   Holm p |
|:------------------|:------------------|:---------------|--------:|:-------------------|:-------------------|---------:|
| lr_baseline       | ensemble_tabular  | RMSLE          | -0.2839 | [-0.3188, -0.2493] | [-0.3143, -0.2518] |   0.0003 |
| lr_baseline       | ensemble_tabular  | within_2x (pp) | 11.5595 | [9.0683, 14.0508]  | [8.1814, 14.9218]  |   0      |
| ensemble_tabular  | ensemble_within2x | RMSLE          |  0.0019 | [-0.0090, 0.0130]  | [-0.0085, 0.0128]  |   1      |
| ensemble_tabular  | ensemble_within2x | within_2x (pp) |  1.0962 | [-0.4484, 2.6408]  | [-0.1412, 2.3679]  |   0.8756 |
| ensemble_within2x | ensemble_residual | RMSLE          |  0.0024 | [0.0018, 0.0030]   | [0.0016, 0.0032]   |   0.0003 |
| ensemble_within2x | ensemble_residual | within_2x (pp) | -0.2491 | [-0.6477, 0.1495]  | [-0.6727, 0.1369]  |   1      |
| ensemble_tabular  | ensemble_residual | RMSLE          |  0.0044 | [-0.0064, 0.0150]  | [-0.0060, 0.0150]  |   1      |
| ensemble_tabular  | ensemble_residual | within_2x (pp) |  0.847  | [-0.6477, 2.3418]  | [-0.2207, 1.9362]  |   1      |

## Method and interpretation

- Align all films by test split and TMDB ID; reject differing IDs, dates, targets or non-finite values.
- Resample the same movies jointly for both models; report percentile 95% confidence intervals.
- RMSLE p-values use a two-sided Monte Carlo paired model-label swap test on squared log errors with the add-one correction. Within-2x uses the exact two-sided McNemar test via the discordant-pair binomial distribution.
- Apply Holm correction jointly across all eight p-values. CSV also reports conservative Bonferroni familywise-95% bootstrap intervals; ordinary 95% intervals are unadjusted.
- Whole-release-quarter cluster bootstrap intervals are a sensitivity analysis for dependence among movies released close together. They do not account for all franchise or cross-quarter dependence.
- Individual within-2x proportions have Wilson 95% intervals, assuming independent films. A point estimate below 50% does not establish performance above the majority target.
- These are conditional comparisons of already fitted models on a repeatedly inspected test cohort. They omit training/selection uncertainty, do not restore an untouched holdout, and are not causal feature-effect estimates. Cluster intervals and iid p-values use different assumptions; interpret both, not only a significance flag.

## Evidence-based conclusions

- ensemble_tabular vs lr_baseline, RMSLE: observed improvement; difference -0.283861; detectable after Holm correction under movie-level assumptions.
- ensemble_tabular vs lr_baseline, within_2x: observed improvement; difference +0.115595; detectable after Holm correction under movie-level assumptions.
- ensemble_within2x vs ensemble_tabular, RMSLE: observed deterioration or no improvement; difference +0.001942; not established after Holm correction.
- ensemble_within2x vs ensemble_tabular, within_2x: observed improvement; difference +0.010962; not established after Holm correction.
- ensemble_residual vs ensemble_within2x, RMSLE: observed deterioration or no improvement; difference +0.002412; detectable after Holm correction under movie-level assumptions.
- ensemble_residual vs ensemble_within2x, within_2x: observed deterioration or no improvement; difference -0.002491; not established after Holm correction.
- ensemble_residual vs ensemble_tabular, RMSLE: observed deterioration or no improvement; difference +0.004354; not established after Holm correction.
- ensemble_residual vs ensemble_tabular, within_2x: observed improvement; difference +0.008470; not established after Holm correction.
