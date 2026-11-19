"""Temporal regression checks: real time boundaries, unseen labels, frozen calibration fits."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.tabular_proposal import proposal_partitions
from src.tabular_protocol import (date_folds, partitions, run_point, run_quantile,
                                  score_quantile, write_protocol_audit)


def data():
    n = 250
    d = pd.DataFrame({"tmdb_id": np.arange(n), "imdb_id": [f"tt{i}" for i in range(n)],
                      "title": "film", "release_date": pd.date_range("2000-01-01", periods=n, freq="7D"),
                      "x": np.arange(n), "log_revenue": 14 + np.arange(n) / 100,
                      "cpi_factor": 1.0})
    d["revenue"] = np.expm1(d.log_revenue)
    return {"train": d.iloc[:180].copy(), "val": d.iloc[180:220].copy().reset_index(drop=True),
            "test": d.iloc[220:].copy().reset_index(drop=True)}


@pytest.fixture
def output(tmp_path, monkeypatch):
    for name, path in (("OUTPUTS", tmp_path), ("PRED", tmp_path / "predictions"),
                       ("ANALYSIS", tmp_path / "analysis")):
        monkeypatch.setattr(config, name, path)
    monkeypatch.setattr(config, "N_JOBS", 1)
    return tmp_path


class SpyModel:
    fits = []

    def __init__(self, alpha=0.5):
        self.alpha = alpha

    def fit(self, X, y):
        self.fits.append((X.copy(), y.copy()))
        self.mean = y.mean()
        return self

    def predict(self, X):
        return np.full(len(X), self.mean + (self.alpha - 0.5) * 5)


def test_date_folds_keep_whole_days_and_mature_labels():
    # Nominal row boundaries intentionally cut a three-film day.
    f = pd.DataFrame({"release_date": np.repeat(pd.date_range("2000-01-01", periods=100, freq="7D"), 3)})
    folds = date_folds(f, window=41, n_folds=3, lag_days=180)
    covered = []
    for tr, va in folds:
        start = f.release_date.iloc[va].min()
        assert (f.release_date.iloc[tr] + pd.Timedelta(days=180) <= start).all()
        assert set(f.release_date.iloc[tr]).isdisjoint(f.release_date.iloc[va])
        for day in f.release_date.iloc[va].unique():
            assert set(np.flatnonzero(f.release_date == day)) <= set(va)
        covered.extend(va)
    assert len(covered) == len(set(covered))


def test_same_day_and_exact_lag_boundary():
    d = data()
    cutoff = d['val'].release_date.min()
    d['train'].loc[178, 'release_date'] = cutoff - pd.Timedelta(days=180)
    d['train'].loc[179, 'release_date'] = cutoff
    d['train'] = d['train'].sort_values('release_date').reset_index(drop=True)
    dev, _, _, _, _ = partitions(d)
    assert 178 in set(dev.tmdb_id)   # exactly mature is allowed
    assert 179 not in set(dev.tmdb_id)


def test_proposal_tuning_and_calibration_stay_out_of_fit(output, monkeypatch):
    monkeypatch.setattr(config, 'RUN_COMPLETE_DAYS', 30)
    sets = data()
    fit, tuning, cal, _, start, cutoff, lag = proposal_partitions(sets)
    assert set(fit.tmdb_id) <= set(sets['train'].tmdb_id)
    assert set(tuning.tmdb_id).isdisjoint(cal.tmdb_id)
    assert (tuning.release_date + pd.Timedelta(days=lag) <= start).all()
    assert (cal.release_date + pd.Timedelta(days=lag) <= cutoff).all()

    SpyModel.fits = []
    run_point('proposal', SpyModel, {}, sets, ['x'], 'tabular', calibration_start=start)
    np.testing.assert_array_equal(SpyModel.fits[0][0].ravel(), fit.x)
    scores = pd.read_csv(output / 'analysis/calibration_proposal.csv')
    assert scores.tmdb_id.tolist() == cal.tmdb_id.tolist()
    predictions = pd.read_csv(output / 'predictions/proposal.csv')
    for split in ('val', 'test'):
        assert predictions.loc[predictions.split == split, 'tmdb_id'].tolist() == sets[split].tmdb_id.tolist()


def test_tuning_and_membership_ignore_val_test_labels(output):
    d = data()
    before = write_protocol_audit(d)
    dev = partitions(d)[0]
    for name in ('val', 'test'):
        d[name]['log_revenue'] = 999
        d[name]['revenue'] = 1e100
    pd.testing.assert_frame_equal(dev, partitions(d)[0])
    assert write_protocol_audit(d) == before
    audit = pd.read_csv(output / 'time_audit.csv')
    assert not audit[['same_day_or_future_source', 'immature_source_labels']].to_numpy().any()


def test_point_model_fits_once_and_never_reads_test_labels(output):
    d = data()
    SpyModel.fits = []
    first_val, first_test, _ = run_point('point', SpyModel, {}, d, ['x'], 'tabular')
    assert len(SpyModel.fits) == 1
    np.testing.assert_array_equal(SpyModel.fits[0][0][:, 0], partitions(d)[0].x)
    original = pd.read_csv(output / 'predictions/point.csv')
    d['test']['log_revenue'] = 999
    d['test']['revenue'] = 1e100
    _, test, _ = run_point('changed', SpyModel, {}, d, ['x'], 'tabular')
    changed = pd.read_csv(output / 'predictions/changed.csv')
    np.testing.assert_array_equal(test, first_test)
    np.testing.assert_array_equal(original[['y_pred', 'lo', 'hi']], changed[['y_pred', 'lo', 'hi']])
    # Changing calibration labels may change width, but cannot change fitted point predictions.
    d['val']['log_revenue'] += 2
    val, _, _ = run_point('cal_changed', SpyModel, {}, d, ['x'], 'tabular')
    np.testing.assert_array_equal(val, first_val)


def test_quantile_models_fit_once_each_and_cqr_is_frozen(output):
    import json
    d = data()
    SpyModel.fits = []
    run_quantile('quantile', SpyModel, {}, d, ['x'], 'tabular')
    assert len(SpyModel.fits) == 3
    meta = json.loads((output / 'predictions/quantile.json').read_text())
    assert meta['model_refitted_after_calibration'] is False
    assert meta['interval'] == 'CQR (val)' and meta['cqr_q_log'] >= 0
    pred = pd.read_csv(output / 'predictions/quantile.csv')
    assert ((pred.lo <= pred.y_pred) & (pred.y_pred <= pred.hi)).all()
    d['test']['log_revenue'] += 100
    run_quantile('quantile_changed', SpyModel, {}, d, ['x'], 'tabular')
    after = pd.read_csv(output / 'predictions/quantile_changed.csv')
    np.testing.assert_array_equal(pred[['y_pred', 'lo', 'hi']], after[['y_pred', 'lo', 'hi']])
    d['val']['log_revenue'] += 4
    run_quantile('quantile_widened', SpyModel, {}, d, ['x'], 'tabular')
    widened_meta = json.loads((output / 'predictions/quantile_widened.json').read_text())
    widened = pd.read_csv(output / 'predictions/quantile_widened.csv')
    assert widened_meta['cqr_q_log'] > 0
    np.testing.assert_array_equal(pred.y_pred, widened.y_pred)
    assert (widened.lo <= pred.lo).all() and (widened.hi >= pred.hi).all()


def test_unavailable_calibration_labels_cannot_change_intervals(output):
    d = data()
    run_point('before', SpyModel, {}, d, ['x'], 'tabular')
    eligible = set(partitions(d)[1].tmdb_id)
    excluded = ~d['val'].tmdb_id.isin(eligible)
    assert excluded.any()
    d['val'].loc[excluded, 'log_revenue'] = 1000
    run_point('after', SpyModel, {}, d, ['x'], 'tabular')
    before = pd.read_csv(output / 'predictions/before.csv')
    after = pd.read_csv(output / 'predictions/after.csv')
    np.testing.assert_array_equal(before[['y_pred', 'lo', 'hi']], after[['y_pred', 'lo', 'hi']])


def test_finite_sample_order_statistic_and_invalid_calibration():
    assert score_quantile([1, 2, 3, 4, 5]) == 5
    for scores in ([], [1, 2], [1, 2, np.nan, 4, 5]):
        with pytest.raises(ValueError):
            score_quantile(scores)
    with pytest.raises(ValueError):
        date_folds(pd.DataFrame({'release_date': pd.date_range('2000', periods=10)}), 4, 3)
