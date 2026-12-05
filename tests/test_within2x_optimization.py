"""Tests for the locked within-factor-two Stage 3 extension."""
import numpy as np

from scripts.optimize_within2x import apply_strategy, choose_strategy, log_metrics


def test_log_metrics_use_factor_two_boundary():
    y = np.zeros(4)
    pred = np.array([0.0, np.log(2), -np.log(2), np.log(2) + 1e-4])
    result = log_metrics(y, pred)
    assert result["within_2x"] == 0.75
    assert result["RMSLE"] > 0


def test_selection_maximizes_within_subject_to_rmsle_guardrail():
    rows = [
        {"strategy": "best_rmsle", "RMSLE": 0.90, "within_2x": 0.50, "complexity": 1},
        {"strategy": "selected", "RMSLE": 0.91, "within_2x": 0.55, "complexity": 1},
        {"strategy": "ineligible", "RMSLE": 0.93, "within_2x": 0.80, "complexity": 1},
    ]
    selected, _ = choose_strategy(rows, rmsle_guardrail=0.02)
    assert selected["strategy"] == "selected"


def test_frozen_strategy_application():
    predictions = {"a": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])}
    missing = np.array([False, True])
    blend = {"kind": "blend", "models": ["a", "b"], "weights": [0.25, 0.75], "offset": 0.1}
    np.testing.assert_allclose(apply_strategy(blend, predictions, missing), [2.6, 3.6])
    switch = {"kind": "budget_switch", "known_model": "a", "missing_model": "b", "offset": 0.0}
    np.testing.assert_allclose(apply_strategy(switch, predictions, missing), [1.0, 4.0])
