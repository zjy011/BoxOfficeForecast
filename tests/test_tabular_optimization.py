"""Regression tests for recent-data use without calibration/test label leakage."""
import json

import numpy as np
import pandas as pd
import pytest

from src import config
from src.tabular_optimization import blend_weights, pinball_loss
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


def test_protocol_freezes_model_and_ignores_test_labels(tmp_path, monkeypatch):
    from sklearn.dummy import DummyRegressor
    monkeypatch.setattr(config, 'OUTPUTS', tmp_path)
    monkeypatch.setattr(config, 'PRED', tmp_path / 'predictions')
    monkeypatch.setattr(config, 'ANALYSIS', tmp_path / 'analysis')
    sets = films()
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
