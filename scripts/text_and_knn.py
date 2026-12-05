"""Stage 4 under the proposal's official chronological protocol.

Adds text-only Ridge, tabular+text histogram gradient boosting, and KNN to the locked tabular
handoff. Choices use only early validation. PCA/model preprocessing use fit
rows only; late validation calibrates 80% intervals; test is scored last.

Run from the repository root::

    python scripts/text_and_knn.py --jobs 4 --output-dir outputs/final_stage4
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _hashes(paths):
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def _ids(frame):
    return set(frame["tmdb_id"].tolist())


def _subset(frame, ids):
    """Select IDs while preserving chronological source order."""
    return frame.loc[frame.tmdb_id.isin(ids)].reset_index(drop=True)


def proposal_search_frame(sets, plan):
    """Return fit+tuning rows and the sole official tuning fold."""
    import numpy as np
    import pandas as pd

    fit, tuning = plan[:2]
    frame = pd.concat([fit, tuning], ignore_index=True)
    folds = [(np.arange(len(fit)), np.arange(len(fit), len(frame)))]
    return frame, folds


def attach_embeddings(sets, embeddings):
    """Attach embedding columns without changing split row order."""
    import pandas as pd

    out = {}
    for split, frame in sets.items():
        columns = [f"emb_{i}" for i in range(embeddings[split].shape[1])]
        out[split] = pd.concat(
            [frame.reset_index(drop=True), pd.DataFrame(embeddings[split], columns=columns)], axis=1
        )
    return out, [c for c in out["train"] if c.startswith("emb_")]


def fit_text_pca(sets, embeddings, fit_ids, n_components, seed=441):
    """Fit text PCA on official fit IDs only, then transform every split."""
    import numpy as np
    from sklearn.decomposition import PCA

    fit_ids = set(fit_ids)
    mask = sets["train"].tmdb_id.isin(fit_ids).to_numpy()
    if mask.sum() != len(fit_ids):
        raise ValueError("Every fit ID must occur exactly once in the training split")
    if n_components < 1 or n_components > min(mask.sum(), embeddings["train"].shape[1]):
        raise ValueError("Invalid PCA component count")
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    pca.fit(np.asarray(embeddings["train"])[mask])
    return {split: pca.transform(values) for split, values in embeddings.items()}, pca


def attach_pca(sets, transformed, k):
    """Attach the first k fit-only PCA columns to each feature split."""
    import pandas as pd

    cols = [f"txt_{i}" for i in range(k)]
    out = {}
    for split, frame in sets.items():
        text = pd.DataFrame(transformed[split][:, :k], columns=cols)
        out[split] = pd.concat([frame.reset_index(drop=True), text], axis=1)
    return out, cols


def _scale(values, weight=1.0):
    return values * weight


def make_knn(n_neighbors, weights, w_text, n_tab, n_text):
    """Build a leakage-safe KNN pipeline fitted by the official run function."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    parts = [
        ("tabular", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
         list(range(n_tab)))
    ]
    if n_text:
        parts.append(
            ("text", make_pipeline(StandardScaler(),
                                    FunctionTransformer(_scale, kw_args={"weight": w_text})),
             list(range(n_tab, n_tab + n_text)))
        )
    return make_pipeline(ColumnTransformer(parts),
                         KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights, n_jobs=1))


def verify_prediction_alignment(prediction_dir, reference_name="ensemble_tabular.csv"):
    """Validate IDs, labels, finiteness and interval ordering for every model."""
    import numpy as np
    import pandas as pd

    prediction_dir = Path(prediction_dir)
    reference_path = prediction_dir / reference_name
    if not reference_path.exists():
        raise ValueError(f"Missing reference predictions: {reference_path}")
    reference = pd.read_csv(reference_path)
    required = {"tmdb_id", "split", "y_true", "y_pred", "lo", "hi"}
    result = {}
    for path in sorted(prediction_dir.glob("*.csv")):
        frame = pd.read_csv(path)
        if not required <= set(frame):
            raise ValueError(f"{path.name} lacks required prediction columns")
        for split in ("val", "test"):
            ref = reference.loc[reference.split == split].reset_index(drop=True)
            got = frame.loc[frame.split == split].reset_index(drop=True)
            if got.tmdb_id.tolist() != ref.tmdb_id.tolist():
                raise ValueError(f"{path.name}: {split} IDs/order differ from the official handoff")
            if not np.allclose(got.y_true, ref.y_true, rtol=1e-10, atol=1e-6):
                raise ValueError(f"{path.name}: {split} labels/units differ from the official handoff")
            values = got[["y_pred", "lo", "hi"]].to_numpy(float)
            if not np.isfinite(values).all() or not ((got.lo <= got.y_pred) & (got.y_pred <= got.hi)).all():
                raise ValueError(f"{path.name}: non-finite or unordered predictions")
        result[path.stem] = len(frame)
    return result


def _write_report(out, summary, selection, coverage):
    from evaluate import to_markdown

    lines = [
        "# Unified Stage 4 report\n",
        "This run uses the proposal's chronological 70/15/15 protocol. Model and PCA choices use only the early",
        "validation tuning block; late validation calibrates intervals; no model is refitted after calibration.",
        "The 2,007 test labels are used only by the final unified evaluation.\n",
        f"Embedding coverage: {coverage}.\n",
        "Selected settings:\n",
        "```json",
        json.dumps(selection, indent=2),
        "```\n",
        to_markdown(summary),
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tabular-dir", type=Path, default=ROOT / "outputs" / "tabular_proposal")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    out = args.output_dir.resolve()
    tabular = args.tabular_dir.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Use a new empty output directory")
    if not (tabular / "predictions" / "ensemble_tabular.csv").exists():
        parser.error("--tabular-dir must contain the official proposal handoff")
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis").mkdir()
    (out / "features").mkdir()
    shutil.copytree(tabular / "predictions", out / "predictions")

    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from evaluate import evaluate, to_markdown
    from src import config
    from src.features import feature_columns
    from src.models import cv_search, load_feature_sets, save_search, xy
    from src.schema import load_split
    from src.tabular_proposal import PROTOCOL, proposal_partitions, write_proposal_audit
    from src.tabular_protocol import run_point
    from src.text import get_text_features

    config.N_JOBS = args.jobs
    config.OUTPUTS, config.PRED = out, out / "predictions"
    config.ANALYSIS, config.FIG = out / "analysis", out / "figures"
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv" / "matplotlib-cache"))

    input_paths = list(config.FEATURES.glob("*_features.csv")) + [
        config.FEATURES / "selected_features.json", config.RAW / "text_embedding_cache_mpnet.npz"
    ]
    source_paths = [ROOT / "scripts/text_and_knn.py", ROOT / "src/text.py", ROOT / "src/tabular_protocol.py",
                    ROOT / "src/tabular_proposal.py", ROOT / "src/models.py", ROOT / "evaluate.py"]
    manifest = {
        "protocol": PROTOCOL, "status": "running", "jobs": args.jobs, "seed": config.SEED,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "input_sha256": _hashes(input_paths), "source_sha256": _hashes(source_paths),
        "tabular_handoff": str(tabular.relative_to(ROOT)), "test_labels_used_for_selection": False,
        "calibration_labels_used_for_selection": False, "python": sys.version,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    packages = sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions())
    (out / "requirements-lock.txt").write_text("\n".join(f"{n}=={v}" for n, v in packages) + "\n")

    started = time.perf_counter()
    try:
        sets = load_feature_sets()
        raw = {split: load_split(config.SPLITS / f"{split}_raw.csv") for split in sets}
        for split in sets:
            if sets[split].tmdb_id.tolist() != raw[split].tmdb_id.tolist():
                raise ValueError(f"{split} raw/features row order mismatch")

        plan = proposal_partitions(sets)
        fit, tuning, calibration, _, calibration_start, _, _ = plan
        protocol_info = write_proposal_audit(sets, plan)
        fit_ids, tuning_ids = _ids(fit), _ids(tuning)

        embeddings, text_method, coverage = get_text_features(raw)
        if any(value < 1.0 for value in coverage.values()):
            raise RuntimeError(f"The committed embedding cache is incomplete: {coverage}")
        text_sets, emb_cols = attach_embeddings(sets, embeddings)
        transformed, pca = fit_text_pca(sets, embeddings, fit_ids, 64, config.SEED)

        def search_frame(candidate_sets):
            candidate_plan = (_subset(candidate_sets["train"], fit_ids),
                              _subset(candidate_sets["val"], tuning_ids), calibration, *plan[3:])
            return proposal_search_frame(candidate_sets, candidate_plan)

        text_search, folds = search_frame(text_sets)
        make_ridge = lambda alpha: make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        ridge_params, ridge_table, _ = cv_search(
            make_ridge, {"alpha": [10, 100, 1000, 10000, 100000]}, *xy(text_search, emb_cols), folds,
            n_jobs=args.jobs, expand={"alpha": 10}, max_rounds=1)
        save_search("ridge_text_only", ridge_table, ridge_params, [])

        tab_cols = feature_columns(fit)
        make_boost = lambda **params: HistGradientBoostingRegressor(random_state=config.SEED, **params)
        boost_grid = [
            {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 15,
             "min_samples_leaf": 50, "l2_regularization": 1.0},
            {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 31,
             "min_samples_leaf": 50, "l2_regularization": 1.0},
            {"learning_rate": 0.03, "max_iter": 500, "max_leaf_nodes": 15,
             "min_samples_leaf": 100, "l2_regularization": 1.0},
        ]
        k_rows, candidate_sets = [], {}
        for k in (0, 8, 16, 32, 64):
            current, txt_cols = attach_pca(sets, transformed, k)
            candidate_sets[k] = (current, txt_cols)
            frame, candidate_folds = search_frame(current)
            X, y = xy(frame, tab_cols + txt_cols)
            tr, va = candidate_folds[0]
            for params in boost_grid:
                model = make_boost(**params).fit(X[tr], y[tr])
                score = float(np.sqrt(np.mean((model.predict(X[va]) - y[va]) ** 2)))
                k_rows.append({"pca_k": k, **params, "tuning_RMSLE": score,
                               "pca_explained_variance": 0.0 if k == 0 else
                               float(pca.explained_variance_ratio_[:k].sum())})
        k_table = pd.DataFrame(k_rows).sort_values("tuning_RMSLE").reset_index(drop=True)
        k_table.to_csv(config.ANALYSIS / "search_histgb_tabular_text.csv", index=False)
        selected_k = int(k_table.iloc[0].pca_k)
        positive_k = int(k_table.loc[k_table.pca_k > 0].iloc[0].pca_k)
        model_k = selected_k if selected_k > 0 else positive_k
        chosen_row = k_table.loc[k_table.pca_k == model_k].iloc[0]
        boost_params = {name: (int(chosen_row[name]) if name in
                        {"max_iter", "max_leaf_nodes", "min_samples_leaf"} else float(chosen_row[name]))
                        for name in boost_grid[0]}
        model_sets, text_cols = candidate_sets[model_k]

        for split in sets:
            pd.DataFrame({"tmdb_id": sets[split].tmdb_id, **{
                col: transformed[split][:, i] for i, col in enumerate(text_cols)
            }}).to_csv(out / "features" / f"{split}_text.csv", index=False)

        knn_search, knn_folds = search_frame(model_sets)
        n_tab, n_text = len(tab_cols), len(text_cols)
        make_k = lambda n_neighbors, weights, w_text: make_knn(
            n_neighbors, weights, w_text, n_tab, n_text)
        knn_params, knn_table, _ = cv_search(
            make_k, {"n_neighbors": [10, 30, 60, 120], "weights": ["uniform", "distance"],
                     "w_text": [0.0, 0.25, 0.5, 1.0]},
            *xy(knn_search, tab_cols + text_cols), knn_folds, n_jobs=args.jobs)
        save_search("knn", knn_table, knn_params, [])

        selection = {
            "ridge_text_only": ridge_params,
            "histgb_tabular_text": {"params": boost_params, "pca_k": model_k,
                                     "text_selected_over_k0": selected_k > 0,
                                     "best_candidate_k": selected_k},
            "knn": {**knn_params, "pca_k": model_k},
            "selection_population": {"fit": len(fit), "tuning": len(tuning),
                                     "calibration": len(calibration), "test": len(sets["test"])},
            "chosen_without_test_or_calibration_labels": True,
        }
        (out / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")

        common = {"calibration_start": calibration_start}
        run_point("ridge_text_only", make_ridge, ridge_params, text_sets, emb_cols, "text",
                  extra_meta={"text_method": text_method, "selection_split": "early validation"}, **common)
        run_point("histgb_tabular_text", make_boost, boost_params, model_sets, tab_cols + text_cols,
                  "tabular+text", extra_meta={"text_method": text_method, "pca_k": model_k,
                  "text_selected_by_tuning": selected_k > 0}, **common)
        knn_group = "tabular+text" if knn_params["w_text"] > 0 else "tabular"
        run_point("knn", make_k, knn_params, model_sets, tab_cols + text_cols, knn_group,
                  extra_meta={"text_method": text_method if knn_params["w_text"] > 0 else "",
                              "pca_k": model_k}, **common)

        aligned = verify_prediction_alignment(config.PRED)
        summary = evaluate(config.PRED)
        summary.to_csv(out / "model_comparison.csv")
        (out / "model_comparison.md").write_text(to_markdown(summary) + "\n")
        _write_report(out, summary, selection, coverage)
        for bucket in ("input_sha256", "source_sha256"):
            for name, digest in manifest[bucket].items():
                if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                    raise RuntimeError(f"File changed during training: {name}")
        manifest.update(status="complete", protocol_info=protocol_info, embedding_method=text_method,
                        embedding_coverage=coverage, pca_fit_count=len(fit), prediction_rows=aligned)
        print(to_markdown(summary), flush=True)
    except BaseException as exc:
        manifest.update(status="failed", error=repr(exc))
        raise
    finally:
        manifest["elapsed_seconds"] = time.perf_counter() - started
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
