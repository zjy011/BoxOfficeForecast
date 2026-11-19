"""Regression tests for recent-data use without calibration/test label leakage."""
import json

import numpy as np
import pandas as pd
import pytest

from src import config
from src.tabular_optimization import recent_sets, calendar_folds, blend_weights, pinball_loss, write_audit
from src.tabular_protocol import partitions, run_point


def films():
    n = 1000
    frame = pd.DataFrame({'tmdb_id': np.arange(n), 'imdb_id': [f'tt{i}' for i in range(n)],
                          'title': 'film', 'release_date': pd.date_range('2000-01-01', periods=n, freq='7D'),
                          'x': np.arange(n), 'log_revenue': 14 + np.arange(n) / 1000, 'cpi_factor': 1.0})
    frame['revenue'] = np.expm1(frame.log_revenue)
    return {'train': frame.iloc[:700].reset_index(drop=True),
            'val': frame.iloc[700:900].reset_index(drop=True),
            'test': frame.iloc[900:].reset_index(drop=True)}


def test_recent_holdout_reuses_only_eligible_early_val_rows():
    original = films()
    sets = recent_sets(original)
    dev, cal, cutoff, test_start, lag = partitions(sets)
    assert set(dev.tmdb_id) & set(original['val'].tmdb_id)
    assert set(dev.tmdb_id).isdisjoint(cal.tmdb_id)
    assert set(dev.tmdb_id).isdisjoint(sets['val'].tmdb_id)
    assert (dev.release_date + pd.Timedelta(days=lag) <= cutoff).all()
    assert (cal.release_date + pd.Timedelta(days=lag) <= test_start).all()
    assert len(dev) > len(partitions(original)[0])


def test_plan_and_development_ignore_reserved_and_test_labels():
    original = films()
    before = recent_sets(original)
    dev = partitions(before)[0]
    held_ids = set(before['val'].tmdb_id) | set(original['test'].tmdb_id)
    for frame in original.values():
        mask = frame.tmdb_id.isin(held_ids)
        frame.loc[mask, 'log_revenue'] = 999
        frame.loc[mask, 'revenue'] = 1e100
    after = recent_sets(original)
    pd.testing.assert_frame_equal(dev, partitions(after)[0])
    assert [(tr.tolist(), va.tolist()) for tr, va in calendar_folds(dev)] == [
        (tr.tolist(), va.tolist()) for tr, va in calendar_folds(partitions(after)[0])]


def test_calendar_boundaries_and_audit_keep_whole_days(tmp_path, monkeypatch):
    frame = pd.DataFrame({'release_date': np.repeat(pd.date_range('2000', periods=1100, freq='7D'), 2)})
    for tr, va in calendar_folds(frame):
        start = frame.release_date.iloc[va].min()
        assert (frame.release_date.iloc[tr] + pd.Timedelta(days=180) <= start).all()
        assert set(frame.release_date.iloc[tr]).isdisjoint(frame.release_date.iloc[va])
        for date in frame.release_date.iloc[va].unique():
            assert set(np.flatnonzero(frame.release_date == date)) <= set(va)
    monkeypatch.setattr(config, 'OUTPUTS', tmp_path)
    sets = recent_sets(films()); dev, cal, *_ = partitions(sets)
    info = write_audit(sets, dev, cal, calendar_folds(dev))
    audit = pd.read_csv(tmp_path / 'time_audit.csv')
    assert not audit[['same_day_or_future_source', 'immature_source_labels']].to_numpy().any()
    assert info['no_refit_after_calibration']


def test_blend_selection_and_pinball_objective():
    y = np.arange(10, dtype=float)
    weights, table = blend_weights({'a': y + 0.5, 'b': y - 0.5, 'c': y + 5}, y)
    assert weights == {'a': 0.5, 'b': 0.5, 'c': 0.0}
    assert len(table) == 15 and table.iloc[0].cv_RMSLE == 0
    assert pinball_loss([0, 0], [1, -3], 0.1) == pytest.approx(0.6)
    assert pinball_loss([0, 0], [1, -3], 0.9) == pytest.approx(1.4)
    with pytest.raises(ValueError):
        blend_weights({'a': [], 'b': [], 'c': []}, [])
    with pytest.raises(ValueError):
        pinball_loss([1], [np.nan], 0.1)


def test_recent_protocol_freezes_model_and_ignores_test_labels(tmp_path, monkeypatch):
    from sklearn.dummy import DummyRegressor
    monkeypatch.setattr(config, 'OUTPUTS', tmp_path)
    monkeypatch.setattr(config, 'PRED', tmp_path / 'predictions')
    monkeypatch.setattr(config, 'ANALYSIS', tmp_path / 'analysis')
    sets = recent_sets(films())
    run_point('before', DummyRegressor, {}, sets, ['x'], 'tabular')
    before = pd.read_csv(config.PRED / 'before.csv')
    sets['test']['log_revenue'] = 999
    sets['test']['revenue'] = 1e100
    run_point('after', DummyRegressor, {}, sets, ['x'], 'tabular')
    after = pd.read_csv(config.PRED / 'after.csv')
    np.testing.assert_array_equal(before[['y_pred', 'lo', 'hi']], after[['y_pred', 'lo', 'hi']])
    meta = json.loads((config.PRED / 'after.json').read_text())
    assert meta['model_refitted_after_calibration'] is False
    assert meta['n_fit'] == len(partitions(sets)[0])
    assert set(before[before.split == 'val'].tmdb_id).isdisjoint(partitions(sets)[0].tmdb_id)
