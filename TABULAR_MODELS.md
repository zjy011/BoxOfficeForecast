# Tabular Model Handoff

## Official handoff under the proposal split

Use [outputs/tabular_proposal/report.md](outputs/tabular_proposal/report.md) for the original chronological split of 9,365 training, 2,007 validation, and 2,007 test films. All model fitting uses eligible films from the original training split. Earlier validation films select model parameters. Later validation films calibrate prediction intervals after model selection. The 180-day revenue availability rule applies at each boundary.

```bash
python scripts/optimize_tabular.py --jobs 4 --output-dir outputs/tabular_proposal_rerun
```

The output directory contains `protocol.json`, `split_membership.csv`, and `time_audit.csv` for the exact assignments. Prediction CSVs contain all 2,007 original validation and 2,007 original test films per model. Join on `split` and `tmdb_id`. Use validation metrics as diagnostics because that split supplies the tuning and calibration labels.

For the model comparison, use `predictions/ensemble_tabular.csv` for the point model selected on the tuning subset (75% LightGBM and 25% Ridge), `predictions/lgbm_tabular.csv` for the standalone LightGBM baseline, and `predictions/lgbm_quantile_tabular.csv` for CQR intervals. Use `split == 'test'` for final scores. The `y_true`, `y_pred`, `lo`, and `hi` columns are in nominal US dollars. Match the training, tuning, and calibration roles in `split_membership.csv` when comparing additional models under this protocol.

## Archived run

The previous release is [outputs/tabular_legacy/report.md](outputs/tabular_legacy/report.md). It reallocates some original validation records to fitting, so use its metrics only as a comparison under a different protocol.
That release selected LightGBM for point estimates and the CQR-calibrated quantile model for interval estimates.
The release also includes the linear baseline, Ridge, and random forest for comparison.

### Archive index

| Artifact | Purpose |
|---|---|
| outputs/tabular_legacy/handoff.json | Entry points, selected models, units, counts, and required files |
| outputs/tabular_legacy/predictions/ | Five prediction CSVs and their parameter/interval metadata |
| outputs/tabular_legacy/selection.json | Locked parameters selected using development CV |
| outputs/tabular_legacy/protocol.json | Calendar windows and label-availability rules |
| outputs/tabular_legacy/split_membership.csv | Actual fitting, calibration, and excluded-label identifiers |
| outputs/tabular_legacy/time_audit.csv | Checks of every relevant temporal boundary |
| outputs/tabular_legacy/model_comparison.csv | Model comparison metrics |
| outputs/tabular_legacy/report.md | Methods, final results, and limitations |
| outputs/tabular_legacy/manifest.json | Feature snapshot and source provenance |
| outputs/tabular_legacy/models/lgbm_tabular.joblib | Verified fitted primary estimator; feature order is in selected_features.json |
| outputs/tabular_legacy/verification/ | Exact locked-parameter reproduction evidence |

The selected LightGBM has test RMSLE **1.0608** and within-factor-two accuracy **48.8%**.
The quantile model has test coverage **79.7%** for its nominal 80% interval.

### Reproduce the archived run

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# macOS only, if OpenMP is missing: brew install libomp
python -m pytest tests -q
python scripts/reproduce_final.py --jobs 4 --output-dir outputs/tabular_reproduced
```

For exact dependency versions, use outputs/tabular_legacy/requirements-lock.txt.
The reproduction command reads the archived bundle, verifies the input
feature hashes, refits locked configurations, and compares all five models' point and interval
predictions. It writes reproduction_checks.csv and reproduction.json to the new directory.
Use a new empty output directory for each run. No API token or text-embedding download is needed.

To repeat the previous protocol's parameter search, run:

```bash
python scripts/optimize_tabular.py --recent-holdout --jobs 4 --output-dir outputs/tabular_new_search
```

The original scripts/tabular_models.py and legacy orchestrator remain unchanged for existing
imports and historical runs. They are not the final release entry point.

### Archived inputs and prediction interface

Inputs are data/features/{train,val,test}_features.csv and selected_features.json.
The input feature files are not modified. Identifiers and revenue labels are excluded from predictors.
The model target is the supplied inflation-adjusted log1p(revenue); outputs are nominal US dollars.

Prediction columns are:

```text
imdb_id, tmdb_id, title, release_date, split, y_true, y_pred, lo, hi
```

Join using **split + tmdb_id**. Each CSV contains **775 validation** and **2,007 test** predictions.
Validation output IDs do not occur in the fitting population. Of the 775 reserved validation
records, 651 calibrate intervals and 124 are excluded from calibration by the label cutoff.
Validation coverage is therefore not an independent evaluation metric.

### Reuse the archived protocol for historical comparisons

```python
from src.models import load_feature_sets
from src.tabular_optimization import recent_sets, calendar_folds
from src.tabular_protocol import partitions

sets = recent_sets(load_feature_sets())
fit, calibration, fit_cutoff, test_cutoff, lag = partitions(sets)
folds = calendar_folds(fit)
validation_output = sets['val']
test = sets['test']
```

Expected counts are 10,366 fitting, 651 calibration, 775 validation-output, and 2,007 test records.
Use fitting data only for model/transform selection. Each CV fold already purges unavailable labels.
Fit the final model on the eligible fitting population, calibrate it on the calibration population,
and keep that same fitted model fixed for prediction. Align any additional feature representation
by tmdb_id, fit its learned transforms within the corresponding training fold, and report protocol
differences rather than treating incompatible experiments as directly comparable.

### Archived scope and limitations

The release uses a 180-day label interval and three recent 24-month validation windows. Point
settings minimize development RMSLE; quantiles minimize their respective pinball losses.
The later exploratory model benchmark did not justify replacing the selected LightGBM.
Unselected implementations and local experiment histories are excluded from this handoff.

External feature vocabularies/selection are fixed inputs, and historical test scores have been
viewed repeatedly. Current results are retrospective; time shifts can affect future interval coverage.
