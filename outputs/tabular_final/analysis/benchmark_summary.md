# Benchmark Summary

The selected LightGBM was compared with 41 model-only configurations covering recency weights,
training windows, robust losses, feature views, budget experts, and additional tree algorithms.
Seventeen candidates were confirmed on the latest development fold before blend selection.
The best development blend did not improve test RMSLE (1.0621 versus 1.0608); its observed
within-factor-two gain (49.7% versus 48.8%) had a paired 95% interval containing zero.
The RMSLE target of 0.7 was not reached. The selected LightGBM remains the final point model.

The paired comparison is retained in benchmark_comparison.csv. Unselected implementations,
serialized experimental models, and detailed local runs are excluded from this release.
