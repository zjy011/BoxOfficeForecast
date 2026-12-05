"""Boundary and selection checks for the isolated Stage 4 residual experiment."""
import numpy as np
import pandas as pd

from scripts.residual_correction import chronological_oof, comparable_matrix, selected_row


def test_selection_honors_rmsle_guardrail_and_within_two_priority():
    rows = [
        {"name": "baseline", "RMSLE": 1.0, "within_2x": 0.5, "complexity": 0},
        {"name": "valid", "RMSLE": 1.019, "within_2x": 0.6, "complexity": 1},
        {"name": "invalid", "RMSLE": 1.021, "within_2x": 0.8, "complexity": 1},
    ]
    chosen, _ = selected_row(rows)
    assert chosen["name"] == "valid"


def test_comparable_scaling_uses_only_residual_training_rows():
    def frame(budgets):
        return pd.DataFrame({"log_budget": budgets, "budget_missing": [0] * len(budgets),
                             "runtime": [100] * len(budgets), "year": [2000] * len(budgets),
                             "genre_Comedy": [1] * len(budgets)})

    train = frame([1, 2, 3])
    other = frame([1_000_000])
    emb_train = np.eye(3, dtype=float)
    emb_other = np.array([[1., 0., 0.]])
    before, transformed = comparable_matrix(train, {"later": other}, emb_train, {"later": emb_other})
    assert abs(before[:, 3].mean()) < 1e-12
    assert transformed["later"][0, 3] > 100


def test_oof_base_fits_only_mature_earlier_labels(monkeypatch):
    import sys
    import types

    seen = []

    class FakeQuantile:
        def __init__(self, **kwargs):
            pass

        def fit(self, X, y):
            seen.append(float(X[:, 0].max()))
            return self

        def predict(self, X):
            return np.full(len(X), 10.0)

    monkeypatch.setitem(sys.modules, "lightgbm", types.SimpleNamespace(LGBMRegressor=FakeQuantile))
    frame = pd.DataFrame({"release_date": pd.date_range("2000-01-01", periods=40, freq="30D"),
                          "index_feature": np.arange(40), "log_revenue": np.full(40, 10.0)})
    indices, predictions, audit = chronological_oof(
        frame, ["index_feature"], {"0.1": {}, "0.5": {}, "0.9": {}},
        lag=60, window=5, n_folds=2)
    assert len(indices) == len(predictions) == 10
    assert len(seen) == 6
    assert all(max_train < first_oof - 1 for max_train, first_oof in
               zip(seen[::3], indices[::5]))
    assert all(row["n_oof"] == 5 for row in audit)
