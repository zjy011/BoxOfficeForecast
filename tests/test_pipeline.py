"""Unit tests for the leakage rule of the history features, the rolling-origin folds, the automatic widening of the
hyperparameter search and the feature-group mapping. Synthetic data only; no files are read.

Run: python -m pytest tests/ -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import FEATURE_GROUPS, group_of, history_features  # noqa: E402
from src.models import cv_search, rolling_folds  # noqa: E402


def films():
    """Three films by director 7: released 2000-01-01, 2000-03-01 (60 days later) and 2001-01-01."""
    rows = []
    for d, rev in [("2000-01-01", 1e6), ("2000-03-01", 1e8), ("2001-01-01", 5e6)]:
        rows.append({"release_date": pd.Timestamp(d), "revenue": rev, "directors": [{"id": 7, "name": "D"}],
                     "cast_top": [], "production_companies": [], "writers": [], "collection_id": np.nan})
    return pd.DataFrame(rows)


def test_history_uses_only_films_older_than_lag():
    h = history_features(films(), lag_days=180)
    # film 1: no earlier film; film 2: the earlier film is only 60 days older -> revenue not yet known
    assert np.isnan(h.hist_director_mean[0]) and np.isnan(h.hist_director_mean[1])
    assert h.hist_director_count.tolist() == [0, 1, 2]            # counts only need the film to exist
    # film 3: both earlier films are more than 180 days older; its own revenue is never used
    assert np.isclose(h.hist_director_mean[2], np.mean(np.log1p([1e6, 1e8])))
    assert np.isclose(h.hist_director_max[2], np.log1p(1e8))


def test_history_ignores_own_and_future_revenue():
    a = history_features(films(), lag_days=180)
    f = films()
    f.loc[2, "revenue"] = 1e10                                    # change the last film's own revenue
    b = history_features(f, lag_days=180)
    pd.testing.assert_frame_equal(a, b)


def test_rolling_folds():
    folds = rolling_folds(100, 20, n_folds=3)
    assert [(len(tr), va[0], va[-1]) for tr, va in folds] == [(40, 40, 59), (60, 60, 79), (80, 80, 99)]
    assert all(tr.max() < va.min() for tr, va in folds)           # training films always precede the window


def test_cv_search_widens_range_until_interior():
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    y = X @ np.array([1.0, 0.5, 0, 0, 0]) + rng.normal(scale=3.0, size=300)
    best, tab, searched = cv_search(lambda alpha: Ridge(alpha=alpha), {"alpha": [0.001, 0.01]}, X, y,
                                    rolling_folds(300, 60, 3), expand={"alpha": 10}, n_jobs=1)
    assert len(searched["alpha"]) > 2                             # the optimum was at the upper edge -> widened
    assert best["alpha"] in searched["alpha"]


def test_every_candidate_feature_has_a_group():
    examples = ["log_budget", "genre_Action", "lang_en", "comp_Studio_A_1", "hist_cast_mean", "has_homepage",
                "week_of_year", "num_writers"]
    assert all(group_of(c) in FEATURE_GROUPS for c in examples)
