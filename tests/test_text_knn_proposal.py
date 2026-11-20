"""Stage-4 protocol and artifact checks."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from scripts.text_and_knn import (attach_embeddings, fit_text_pca,
                                  proposal_search_frame, verify_prediction_alignment)
from src.tabular_proposal import proposal_partitions


def small_sets():
    n = 72
    frame = pd.DataFrame({
        "tmdb_id": np.arange(n),
        "release_date": pd.date_range("2000-01-01", periods=n, freq="30D"),
        "log_revenue": np.linspace(10, 15, n),
        "revenue": np.expm1(np.linspace(10, 15, n)),
        "cpi_factor": 1.0,
    })
    return {"train": frame.iloc[:48].reset_index(drop=True),
            "val": frame.iloc[48:64].reset_index(drop=True),
            "test": frame.iloc[64:].reset_index(drop=True)}


def test_pca_is_fitted_only_on_official_fit_ids(monkeypatch):
    from src import config
    monkeypatch.setattr(config, "RUN_COMPLETE_DAYS", 30)
    sets = small_sets()
    fit = proposal_partitions(sets)[0]
    rng = np.random.default_rng(441)
    embeddings = {name: rng.normal(size=(len(frame), 6)) for name, frame in sets.items()}
    purged = ~sets["train"].tmdb_id.isin(fit.tmdb_id)
    embeddings["train"][purged] = 1e6
    transformed, pca = fit_text_pca(sets, embeddings, set(fit.tmdb_id), 3)
    mask = sets["train"].tmdb_id.isin(fit.tmdb_id).to_numpy()
    np.testing.assert_allclose(pca.mean_, embeddings["train"][mask].mean(axis=0))
    assert {name: value.shape for name, value in transformed.items()} == {
        name: (len(frame), 3) for name, frame in sets.items()
    }


def test_embedding_attachment_and_search_boundary(monkeypatch):
    from src import config
    monkeypatch.setattr(config, "RUN_COMPLETE_DAYS", 30)
    sets = small_sets()
    values = {name: np.ones((len(frame), 4)) for name, frame in sets.items()}
    augmented, columns = attach_embeddings(sets, values)
    plan = proposal_partitions(augmented)
    search, folds = proposal_search_frame(augmented, plan)
    tr, va = folds[0]
    assert columns == ["emb_0", "emb_1", "emb_2", "emb_3"]
    assert search.iloc[tr].tmdb_id.tolist() == plan[0].tmdb_id.tolist()
    assert search.iloc[va].tmdb_id.tolist() == plan[1].tmdb_id.tolist()
    assert set(search.iloc[tr].tmdb_id).isdisjoint(search.iloc[va].tmdb_id)


def test_prediction_alignment_rejects_wrong_ids_and_accepts_valid_files(tmp_path):
    rows = []
    for split, ids in (("val", [1, 2]), ("test", [3, 4])):
        for movie_id in ids:
            rows.append({"tmdb_id": movie_id, "split": split, "y_true": 100.0,
                         "y_pred": 110.0, "lo": 50.0, "hi": 200.0})
    reference = pd.DataFrame(rows)
    reference.to_csv(tmp_path / "ensemble_tabular.csv", index=False)
    reference.assign(y_pred=120.0).to_csv(tmp_path / "knn.csv", index=False)
    assert verify_prediction_alignment(tmp_path) == {"ensemble_tabular": 4, "knn": 4}
    bad = reference.copy()
    bad.loc[bad.split == "test", "tmdb_id"] = [4, 3]
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="IDs/order"):
        verify_prediction_alignment(tmp_path)


def test_published_stage4_bundle_is_complete_and_aligned():
    root = Path(__file__).resolve().parents[1]
    bundle = root / "outputs" / "final_stage4"
    manifest = json.loads((bundle / "manifest.json").read_text())
    selection = json.loads((bundle / "selection.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["test_labels_used_for_selection"] is False
    assert manifest["calibration_labels_used_for_selection"] is False
    assert manifest["embedding_coverage"] == {"train": 1.0, "val": 1.0, "test": 1.0}
    assert manifest["pca_fit_count"] == 9143
    assert selection["chosen_without_test_or_calibration_labels"] is True
    assert set(selection) >= {"ridge_text_only", "histgb_tabular_text", "knn"}
    aligned = verify_prediction_alignment(bundle / "predictions")
    assert set(aligned) >= {"ensemble_tabular", "histgb_tabular_text", "knn", "ridge_text_only"}
    assert set(aligned.values()) == {4014}
