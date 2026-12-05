"""Stage 4 residual correction of the locked Stage 3 within-2x predictor.

Only chronological out-of-fold fit residuals train the correction. The 791
eligible early-validation films choose its family/strength; the 880 eligible
late-validation films calibrate intervals; test is opened after selection.json.

BOF_FEATURES_DIR=outputs/features_v2/features .venv/bin/python \
  scripts/residual_correction.py --output-dir outputs/stage4_residual

On macOS installations where LightGBM cannot find OpenMP, prefix the command
with DYLD_LIBRARY_PATH=.venv/lib/python3.11/site-packages/sklearn/.dylibs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GUARDRAIL = 0.02
OFFSET = -0.1
TEXT_ALPHAS = (10.0, 100.0, 1000.0)
NEIGHBORS = (25, 75, 150)
STRENGTHS = (0.25, 0.5, 1.0)


def selected_row(rows, guardrail=GUARDRAIL):
    """Choose within-2x, then RMSLE, then simplest eligible correction."""
    import pandas as pd

    table = pd.DataFrame(rows)
    eligible = table.loc[table.RMSLE <= table.RMSLE.min() + guardrail]
    chosen = eligible.sort_values(["within_2x", "RMSLE", "complexity", "name"],
                                  ascending=[False, True, True, True]).iloc[0]
    return chosen.to_dict(), table.sort_values(["within_2x", "RMSLE"], ascending=[False, True])


def chronological_oof(frame, columns, params, lag=180, window=1400, n_folds=4):
    """Return residual training positions/predictions, enforcing label maturity."""
    import numpy as np
    import pandas as pd
    from lightgbm import LGBMRegressor
    from src.tabular_protocol import date_folds

    folds = date_folds(frame, window=window, n_folds=n_folds, lag_days=lag)
    X = frame[columns].to_numpy(float)
    pred, indices, audit = [], [], []
    for i, (tr, va) in enumerate(folds, 1):
        boundary = frame.release_date.iloc[va[0]]
        if not (frame.release_date.iloc[tr] + pd.Timedelta(days=lag) <= boundary).all():
            raise ValueError("OOF fold has immature labels")
        members = []
        for alpha in ("0.1", "0.5", "0.9"):
            model = LGBMRegressor(objective="quantile", alpha=float(alpha), random_state=441,
                                  verbose=-1, n_jobs=1, subsample_freq=1, **params[alpha])
            model.fit(X[tr], frame.log_revenue.to_numpy()[tr])
            members.append(model.predict(X[va]))
        pred.append(np.sort(np.vstack(members), axis=0)[1] + OFFSET)
        indices.append(va)
        audit.append({"fold": i, "n_train": len(tr), "n_oof": len(va),
                      "latest_training_release": str(frame.release_date.iloc[tr].max().date()),
                      "first_oof_release": str(boundary.date()), "label_lag_days": lag})
    return np.concatenate(indices), np.concatenate(pred), audit


def embeddings_for(frame, cache):
    """Look up precomputed, target-independent MPNet vectors without fitting on later rows."""
    import numpy as np
    from src.text import _keys

    keys = _keys(frame)
    absent = [key for key in keys if key not in cache]
    if absent:
        raise ValueError(f"Missing {len(absent)} cached text embeddings")
    values = np.asarray([cache[key] for key in keys], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite text embedding")
    return values


def comparable_matrix(fit_frame, other_frames, fit_text, other_text):
    """Text cosine geometry plus budget, year and genre similarity; fit-only scaling."""
    import numpy as np
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, normalize

    numeric = ["log_budget", "budget_missing", "runtime", "year"]
    genre = [c for c in fit_frame if c.startswith("genre_")]
    columns = numeric + genre
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    tab_fit = scaler.fit_transform(imputer.fit_transform(fit_frame[columns]))
    # Restrict the non-text contribution so it cannot swamp normalized text.
    scale = 0.5 / np.sqrt(len(columns))
    train = np.hstack([normalize(fit_text), tab_fit * scale])
    others = {name: np.hstack([normalize(other_text[name]),
                              scaler.transform(imputer.transform(frame[columns])) * scale])
              for name, frame in other_frames.items()}
    return train, others


def log_from_prediction(path, frame, split):
    """Align stored nominal predictions to feature IDs and return real-dollar logs."""
    import numpy as np
    import pandas as pd

    data = pd.read_csv(path)
    part = data.loc[data.split == split].set_index("tmdb_id")
    if not part.index.is_unique or not set(frame.tmdb_id).issubset(set(part.index)):
        raise ValueError(f"{split} prediction IDs do not match features")
    values = part.loc[frame.tmdb_id, "y_pred"].to_numpy(float)
    return np.log1p(np.maximum(values, 0) * frame.cpi_factor.to_numpy(float))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage3-dir", type=Path, default=ROOT / "outputs/stage3_within2x")
    parser.add_argument("--tabular-dir", type=Path, default=ROOT / "outputs/tabular_features_v2")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    stage3 = args.stage3_dir.resolve()
    tabular = args.tabular_dir.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Use a new empty output directory")
    for path in (stage3 / "selection.json", stage3 / "predictions/ensemble_within2x.csv",
                 tabular / "predictions/lgbm_quantile_tabular.json"):
        if not path.exists():
            parser.error(f"Missing input: {path}")
    upstream = json.loads((stage3 / "selection.json").read_text())
    if upstream["strategy"] != {"model": "lgbm_quantile_tabular", "offset": OFFSET, "kind": "single"}:
        parser.error("This experiment requires the locked quantile median with -0.1 offset")

    import numpy as np
    import pandas as pd
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import normalize
    from evaluate import evaluate, to_markdown
    from src import config
    from src.features import feature_columns
    from src.metrics import rmsle, within_factor
    from src.models import save_predictions
    from src.tabular_proposal import proposal_partitions, write_proposal_audit
    from src.tabular_protocol import score_quantile
    from src.text import load_cache

    out.mkdir(parents=True)
    (out / "analysis").mkdir()
    config.OUTPUTS, config.PRED, config.ANALYSIS = out, out / "predictions", out / "analysis"
    feature_root = config.FEATURES
    if feature_root != (ROOT / "outputs/features_v2/features").resolve():
        parser.error("Set BOF_FEATURES_DIR=outputs/features_v2/features")
    train = pd.read_csv(feature_root / "train_features.csv", parse_dates=["release_date"])
    val = pd.read_csv(feature_root / "val_features.csv", parse_dates=["release_date"])
    # A structural test placeholder establishes the validation boundary without opening test labels.
    test_dates = pd.read_csv(feature_root / "test_features.csv", usecols=["tmdb_id", "release_date"],
                             parse_dates=["release_date"])
    sets = {"train": train, "val": val, "test": test_dates}
    plan = proposal_partitions(sets)
    fit, tuning, calibration, _, _, _, lag = plan
    protocol = write_proposal_audit(sets, plan)
    params = json.loads((tabular / "predictions/lgbm_quantile_tabular.json").read_text())["params"]["quantile_params"]
    cols = feature_columns(fit)
    idx, oof_base, folds = chronological_oof(fit, cols, params, lag=lag)
    oof = fit.iloc[idx].reset_index(drop=True)
    residual = oof.log_revenue.to_numpy(float) - oof_base
    cache = load_cache()
    fit_text = embeddings_for(oof, cache)
    tune_text = embeddings_for(tuning, cache)
    text_fit = normalize(fit_text)
    text_tune = normalize(tune_text)
    base_tune = log_from_prediction(stage3 / "predictions/ensemble_within2x.csv", tuning, "val")
    base_path = stage3 / "predictions/ensemble_within2x.csv"

    # Targets are clipped solely to stabilize the fit; no tuning/calibration data enter them.
    clipped = np.clip(residual, -2.0, 2.0)
    correction_models = {}
    correction_tune = {}
    for alpha in TEXT_ALPHAS:
        name = f"text_ridge_{int(alpha)}"
        model = Ridge(alpha=alpha).fit(text_fit, clipped)
        correction_models[name] = model
        correction_tune[name] = model.predict(text_tune)
    knn_train, knn_other = comparable_matrix(oof, {"tuning": tuning}, fit_text,
                                               {"tuning": tune_text})
    for n in NEIGHBORS:
        name = f"comparable_knn_{n}"
        model = KNeighborsRegressor(n_neighbors=n, weights="distance", n_jobs=1).fit(knn_train, clipped)
        correction_models[name] = model
        correction_tune[name] = model.predict(knn_other["tuning"])

    def metrics(pred):
        nominal = np.expm1(pred) / tuning.cpi_factor.to_numpy(float)
        actual = tuning.revenue.to_numpy(float) / tuning.cpi_factor.to_numpy(float)
        return {"RMSLE": rmsle(actual, nominal), "within_2x": within_factor(actual, nominal)}

    rows = [{"name": "baseline", "family": "none", "strength": 0.0, "complexity": 0,
             **metrics(base_tune)}]
    for name, correction in correction_tune.items():
        for strength in STRENGTHS:
            rows.append({"name": name, "family": name.split("_")[0], "strength": strength,
                         "complexity": 1, **metrics(base_tune + strength * correction)})
    chosen, search = selected_row(rows)
    search.to_csv(out / "analysis/search_residual.csv", index=False)
    pd.DataFrame(folds).to_csv(out / "analysis/oof_folds.csv", index=False)
    selection = {"candidate": chosen["name"], "strength": chosen["strength"],
                 "tuning_RMSLE": chosen["RMSLE"], "tuning_within_2x": chosen["within_2x"],
                 "best_tuning_RMSLE": float(search.RMSLE.min()), "RMSLE_guardrail": GUARDRAIL,
                 "fit_count": len(fit), "oof_count": len(oof), "tuning_count": len(tuning),
                 "calibration_count": len(calibration), "test_labels_used_for_selection": False,
                 "calibration_labels_used_for_selection": False}
    (out / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print("Locked selection:", json.dumps(selection), flush=True)

    # Only now read the full test table and prior test predictions.
    test = pd.read_csv(feature_root / "test_features.csv", parse_dates=["release_date"])
    if test.tmdb_id.tolist() != test_dates.tmdb_id.tolist():
        raise ValueError("Test IDs changed after selection")
    test_text = embeddings_for(test, cache)
    val_text = embeddings_for(val, cache)
    if chosen["name"] == "baseline":
        val_correction = np.zeros(len(val))
        test_correction = np.zeros(len(test))
    elif chosen["name"].startswith("text_ridge"):
        model = correction_models[chosen["name"]]
        val_correction = model.predict(normalize(val_text))
        test_correction = model.predict(normalize(test_text))
    else:
        _, other = comparable_matrix(oof, {"val": val, "test": test}, fit_text,
                                      {"val": val_text, "test": test_text})
        model = correction_models[chosen["name"]]
        val_correction = model.predict(other["val"])
        test_correction = model.predict(other["test"])
    pred_val = log_from_prediction(base_path, val, "val") + chosen["strength"] * val_correction
    pred_test = log_from_prediction(base_path, test, "test") + chosen["strength"] * test_correction
    cal_mask = val.tmdb_id.isin(calibration.tmdb_id).to_numpy()
    scores = np.abs(val.log_revenue.to_numpy()[cal_mask] - pred_val[cal_mask])
    q = score_quantile(scores)
    calibration[["tmdb_id", "release_date"]].assign(score_log=scores).to_csv(
        out / "analysis/calibration_residual.csv", index=False)
    shutil.copytree(stage3 / "predictions", config.PRED)
    meta = {"group": "tabular+text", "text_method": "all-mpnet-base-v2", "interval": "split-conformal (val)",
            "protocol": protocol["protocol"], "selected": selection, "conformal_q_log": q,
            "oof_lag_days": lag, "model_refitted_after_calibration": False}
    save_predictions("ensemble_residual", {
        "val": (val, pred_val, pred_val - q, pred_val + q),
        "test": (test, pred_test, pred_test - q, pred_test + q)}, meta)
    summary = evaluate(config.PRED)
    summary.to_csv(out / "model_comparison.csv")
    (out / "model_comparison.md").write_text(to_markdown(summary) + "\n")
    manifest = {"status": "complete", "protocol": protocol, "selection": selection,
                "stage3_selection_sha256": hashlib.sha256((stage3 / "selection.json").read_bytes()).hexdigest(),
                "features": str(feature_root.relative_to(ROOT)), "tabular_handoff": str(tabular.relative_to(ROOT)),
                "test_labels_used_for_selection": False, "calibration_labels_used_for_selection": False}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "report.md").write_text("# Stage 4 residual correction\n\n"
        "Chronological out-of-fold tabular predictions generated the residual targets. "
        "Text Ridge and comparable-film KNN trained on those targets. "
        "Only the 791 early-validation films selected the correction; 880 late-validation films "
        "calibrated the interval. Test was opened after selection was saved.\n\n"
        + "```json\n" + json.dumps(selection, indent=2) + "\n```\n\n" + to_markdown(summary) + "\n")
    print(to_markdown(summary), flush=True)


if __name__ == "__main__":
    main()
