"""Regressions for the feature-engineering handoff, including temporal edge cases."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import build_features, candidate_columns, history_features
from src.schema import normalize_record


@pytest.fixture
def movies():
    start = pd.Timestamp("2000-01-01")
    rows = []
    for i, days in enumerate([0, 0, 1, 179, 180, 365]):
        person = {"id": 7, "name": "Person"}
        movie = normalize_record({
            "id": i + 1, "imdb_id": f"tt{i + 1:07d}", "title": f"Film {i}",
            "budget": 1e6, "revenue": (i + 1) * 1e6, "runtime": 100,
            "genres": [{"name": "Drama"}], "original_language": "en",
            "production_companies": [{"id": 9, "name": "Studio"}],
            "belongs_to_collection": {"id": 8, "name": "Series"},
            "credits": {"cast": [{**person, "order": 0}],
                        "crew": [{**person, "job": "Director"}, {**person, "job": "Writer"}]},
        }, "2002-01-01")
        movie["release_date"] = start + pd.Timedelta(days=days)
        movie["cpi_factor"] = 1.0
        rows.append(movie)
    return pd.DataFrame(rows)


def make_sets(movies, **kwargs):
    return build_features(movies.iloc[:3], movies.iloc[3:4], movies.iloc[4:], **kwargs)[0]


@pytest.mark.parametrize("kind", ["director", "cast", "writer", "company", "collection"])
def test_history_exact_lag_boundary_and_same_day_exclusion(movies, kind):
    h = history_features(movies, lag_days=180)
    assert np.isnan(h.loc[3, f"hist_{kind}_mean"])  # 179 days: no completed past film
    assert np.isclose(h.loc[4, f"hist_{kind}_mean"], np.log1p([1e6, 2e6]).mean())
    zero = history_features(movies, lag_days=0)
    assert zero.loc[:1, f"hist_{kind}_mean"].isna().all()  # no own or same-day revenues
    assert np.isclose(zero.loc[2, f"hist_{kind}_mean"], np.log1p([1e6, 2e6]).mean())


def test_history_is_independent_of_input_order(movies):
    expected = history_features(movies)
    actual = history_features(movies.sample(frac=1, random_state=441))
    pd.testing.assert_frame_equal(expected, actual.sort_index())


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0])
def test_bad_source_revenue_does_not_poison_later_history(movies, bad):
    movies.loc[0, "revenue"] = bad
    actual = history_features(movies)
    assert np.isclose(actual.loc[4, "hist_director_mean"], np.log1p(2e6))
    assert np.isfinite(actual.loc[5, "hist_director_mean"])


def test_cast_selection_uses_billing_order(movies):
    movies["cast_top"] = [[{"id": 99, "order": 10}, {"id": 7, "order": 0}]] * len(movies)
    movies.at[5, "cast_top"] = [{"id": 7, "order": 0}]
    actual = history_features(movies, top_cast=1)
    assert np.isclose(actual.loc[5, "hist_cast_mean"], np.log1p(movies.revenue.iloc[:5]).mean())


def test_all_feature_columns_ignore_own_and_future_revenues(movies):
    expected = make_sets(movies)
    cols = candidate_columns(expected["train"])
    for cutoff in movies.release_date.unique():
        changed = movies.copy()
        changed.loc[changed.release_date >= cutoff, "revenue"] = 9e12
        actual = make_sets(changed)
        for split in expected:
            keep = expected[split].release_date <= cutoff
            pd.testing.assert_frame_equal(expected[split].loc[keep, cols], actual[split].loc[keep, cols])


def test_post_release_fields_and_labels_are_never_candidates(movies):
    frame = make_sets(movies)["train"]
    forbidden = ["popularity", "vote_count", "vote_average", "keywords", "revenue_nominal"]
    assert not set(forbidden) & set(frame.columns)
    for col in forbidden:
        frame[col] = 999
    assert not set(forbidden + ["revenue", "log_revenue"]) & set(candidate_columns(frame))


def test_future_categories_do_not_change_vocabulary(movies):
    before = make_sets(movies)
    movies.at[5, "genres"] = ["FutureGenre"]
    movies.at[5, "production_companies"] = [{"id": 123, "name": "FutureStudio"}]
    movies.at[5, "original_language"] = "zz"
    after = make_sets(movies)
    for split in before:
        assert before[split].columns.tolist() == after[split].columns.tolist()
    pd.testing.assert_frame_equal(before["train"], after["train"])


def test_train_only_history_excludes_validation_revenues(movies):
    rolling = make_sets(movies)
    frozen = make_sets(movies, history_mode="train_only")
    assert rolling["test"].loc[1, "hist_director_mean"] > frozen["test"].loc[1, "hist_director_mean"]
    assert np.isclose(frozen["test"].loc[1, "hist_director_mean"], np.log1p(movies.revenue.iloc[:3]).mean())


@pytest.mark.parametrize("lag", [-1, 1.5])
def test_invalid_lag_rejected(movies, lag):
    with pytest.raises(ValueError, match="lag_days"):
        history_features(movies, lag_days=lag)


def test_missing_date_and_misaligned_pool_rejected(movies):
    with pytest.raises(ValueError, match="pool_mask"):
        history_features(movies, pool_mask=pd.Series(True, index=list(reversed(movies.index))))
    movies.loc[0, "release_date"] = pd.NaT
    with pytest.raises(ValueError, match="release_date"):
        history_features(movies)


def test_duplicate_films_and_unknown_modes_rejected(movies):
    with pytest.raises(ValueError, match="history_mode"):
        make_sets(movies, history_mode="rollling")
    movies.loc[5, "tmdb_id"] = movies.loc[0, "tmdb_id"]
    with pytest.raises(ValueError, match="tmdb_id"):
        make_sets(movies)


def test_support_counts_only_mature_valid_revenue(movies):
    movies.loc[0, 'revenue'] = np.nan
    h = history_features(movies, include_support=True)
    assert h.loc[3, 'hist_director_count'] == 3
    assert h.loc[3, 'hist_director_revenue_count'] == 0
    assert h.loc[3, 'hist_director_missing'] == 1
    assert h.loc[4, 'hist_director_revenue_count'] == 1
    assert h.loc[4, 'hist_director_missing'] == 0


def test_extended_history_excludes_own_future_and_same_day(movies):
    for lag in (0, 180):
        expected = history_features(movies, lag_days=lag, include_support=True)
        for cutoff in movies.release_date.unique():
            changed = movies.copy()
            changed.loc[changed.release_date >= cutoff, 'revenue'] = 1e15
            actual = history_features(changed, lag_days=lag, include_support=True)
            keep = movies.release_date <= cutoff
            pd.testing.assert_frame_equal(expected.loc[keep], actual.loc[keep])


def test_shrinkage_uses_past_global_prior(movies):
    movies.at[1, 'directors'] = [{'id': 99, 'name': 'Other'}]
    h = history_features(movies, include_support=True, shrinkage=5)
    prior = np.log1p([1e6, 2e6]).mean()
    assert np.isclose(h.loc[4, 'hist_director_mean_shrunk'], (np.log1p(1e6) + 5 * prior) / 6)


def test_vocabulary_can_be_fitted_on_official_fit_subset(movies):
    movies.at[2, 'genres'] = ['NotInFit']
    sets, vocab = build_features(movies.iloc[:3], movies.iloc[3:4], movies.iloc[4:],
                                vocabulary_train=movies.iloc[:2])
    assert 'NotInFit' not in vocab['genres']
    assert 'genre_NotInFit' not in sets['train']
