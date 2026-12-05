"""Tune a tabular extension for the proposal's within-factor-two target.

The experiment is deliberately isolated from the published Stage 3 handoff.
Every model and strategy is selected on the 791-film early-validation tuning
block.  RMSLE is a guardrail: eligible strategies must be within 0.02 of the
best tuning RMSLE.  Late validation calibrates the interval after selection;
test predictions are not read or generated until ``selection.json`` exists.

Example::

    BOF_FEATURES_DIR=outputs/features_v2/features python \
      scripts/optimize_within2x.py --base-dir outputs/tabular_features_v2 \
      --output-dir outputs/stage3_within2x
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RMSLE_GUARDRAIL = 0.02
OFFSETS = tuple(round(x, 3) for x in (-0.10, -0.05, 0.0, 0.05, 0.10))


def log_metrics(y_log, pred_log):
    """RMSLE and factor-two accuracy on the log1p target scale."""
    import numpy as np

    error = np.asarray(pred_log, float) - np.asarray(y_log, float)
    return {"RMSLE": float(np.sqrt(np.mean(error ** 2))),
            "within_2x": float(np.mean(np.abs(error) <= np.log(2.0)))}


def choose_strategy(rows, rmsle_guardrail=RMSLE_GUARDRAIL):
    """Maximize within-2x subject to a predeclared RMSLE guardrail."""
    import pandas as pd

    table = pd.DataFrame(rows)
    best_rmsle = float(table.RMSLE.min())
    eligible = table[table.RMSLE <= best_rmsle + rmsle_guardrail]
    selected = eligible.sort_values(["within_2x", "RMSLE", "complexity"],
                                    ascending=[False, True, True]).iloc[0]
    return selected.to_dict(), table.sort_values(["within_2x", "RMSLE"], ascending=[False, True])


def apply_strategy(strategy, predictions, budget_missing):
    """Apply a frozen single, convex blend, or two-budget-group strategy."""
    import numpy as np

    kind = strategy["kind"]
    if kind == "single":
        result = np.asarray(predictions[strategy["model"]], float)
    elif kind == "blend":
        result = sum(float(w) * np.asarray(predictions[name], float)
                     for name, w in zip(strategy["models"], strategy["weights"]))
    elif kind == "budget_switch":
        missing = np.asarray(budget_missing, bool)
        result = np.where(missing, predictions[strategy["missing_model"]],
                          predictions[strategy["known_model"]]).astype(float)
    else:
        raise ValueError(f"Unknown strategy kind: {kind}")
    return result + float(strategy.get("offset", 0.0))


def _canonical_hash(path):
    content = path.read_bytes()
    if path.suffix.lower() in {".csv", ".json", ".md", ".txt", ".py"}:
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def _base_val_log(path, frame):
    """Load only validation predictions and restore the real-dollar log scale."""
    import numpy as np
    import pandas as pd

    pred = pd.read_csv(path)
    pred = pred[pred.split == "val"].set_index("tmdb_id")
    aligned = pred.loc[frame.tmdb_id]
    return np.log1p(np.maximum(aligned.y_pred.to_numpy(float), 0) * frame.cpi_factor.to_numpy(float))


def _base_split_log(path, frame, split):
    import numpy as np
    import pandas as pd

    pred = pd.read_csv(path)
    pred = pred[pred.split == split].set_index("tmdb_id")
    aligned = pred.loc[frame.tmdb_id]
    return np.log1p(np.maximum(aligned.y_pred.to_numpy(float), 0) * frame.cpi_factor.to_numpy(float))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    base_dir, out = args.base_dir.resolve(), args.output_dir.resolve()
    if not (base_dir / "predictions" / "ensemble_tabular.csv").exists():
        parser.error("--base-dir must contain the official proposal predictions")
    if out.exists() and any(out.iterdir()):
        parser.error("Use a new empty output directory")
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis").mkdir()
    shutil.copytree(base_dir / "predictions", out / "predictions")

    import numpy as np
    import pandas as pd
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    from evaluate import evaluate, to_markdown
    from src import config
    from src.features import TARGET, feature_columns
    from src.models import load_feature_sets, save_predictions, xy
    from src.tabular_proposal import proposal_partitions, write_proposal_audit
    from src.tabular_protocol import score_quantile

    config.N_JOBS = args.jobs
    config.OUTPUTS, config.PRED = out, out / "predictions"
    config.ANALYSIS, config.FIG = out / "analysis", out / "figures"
    sources = [ROOT / "scripts/optimize_within2x.py", ROOT / "src/tabular_proposal.py",
               ROOT / "src/tabular_protocol.py", ROOT / "src/models.py", ROOT / "src/metrics.py"]
    inputs = list(config.FEATURES.glob("*_features.csv")) + [config.FEATURES / "selected_features.json"]
    manifest = {
        "status": "running", "protocol": "proposal_chronological_70_15_15",
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "selection_objective": "maximize tuning within_2x subject to best_RMSLE + 0.02",
        "test_labels_used_for_selection": False, "calibration_labels_used_for_selection": False,
        "input_sha256": {str(p.relative_to(ROOT)): _canonical_hash(p) for p in inputs},
        "source_sha256": {str(p.relative_to(ROOT)): _canonical_hash(p) for p in sources},
        "base_handoff": str(base_dir.relative_to(ROOT)), "python": sys.version,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    packages = sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions())
    (out / "requirements-lock.txt").write_text("\n".join(f"{n}=={v}" for n, v in packages) + "\n")
    started = time.perf_counter()
    try:
        sets = load_feature_sets()
        plan = proposal_partitions(sets)
        fit, tuning, calibration, _, calibration_start, _, _ = plan
        protocol = write_proposal_audit(sets, plan)
        cols = feature_columns(fit)
        X_fit, y_fit = xy(fit, cols)
        X_tune, y_tune = xy(tuning, cols)

        # Published base models: read validation only before selection.
        base_names = ["ensemble_tabular", "lgbm_tabular", "ridge_tabular", "rf_tabular",
                      "lgbm_quantile_tabular"]
        tuning_predictions = {
            name: _base_val_log(base_dir / "predictions" / f"{name}.csv", tuning)
            for name in base_names
        }

        # New model family.  Model grids are fixed before any test prediction is read.
        specs = []
        for loss in ("squared_error", "absolute_error"):
            for leaves, child, iterations in ((15, 50, 300), (31, 50, 300), (15, 100, 500)):
                specs.append((f"hist_{loss}_{leaves}_{child}_{iterations}",
                              lambda loss=loss, leaves=leaves, child=child, iterations=iterations:
                              HistGradientBoostingRegressor(
                                  loss=loss, learning_rate=0.05 if iterations == 300 else 0.03,
                                  max_iter=iterations, max_leaf_nodes=leaves, min_samples_leaf=child,
                                  l2_regularization=1.0, random_state=config.SEED)))
        for leaf, features in ((2, 0.5), (4, 0.5), (8, 0.5), (4, 1.0)):
            specs.append((f"extra_leaf{leaf}_feat{features}",
                          lambda leaf=leaf, features=features: make_pipeline(
                              SimpleImputer(strategy="median", add_indicator=True),
                              ExtraTreesRegressor(n_estimators=500, min_samples_leaf=leaf,
                                                  max_features=features, n_jobs=args.jobs,
                                                  random_state=config.SEED))))

        fitted = {}
        rows = []
        for name, factory in specs:
            print(f"Fit candidate {name}", flush=True)
            model = factory().fit(X_fit, y_fit)
            fitted[name] = model
            tuning_predictions[name] = model.predict(X_tune)
        for name, pred in tuning_predictions.items():
            metrics = log_metrics(y_tune, pred)
            rows.append({"strategy": name, "kind": "single", "model": name,
                         "offset": 0.0, "complexity": 1, **metrics})
            for offset in OFFSETS:
                if offset:
                    metrics = log_metrics(y_tune, pred + offset)
                    rows.append({"strategy": f"{name}_offset_{offset:+.2f}", "kind": "single",
                                 "model": name, "offset": offset, "complexity": 2, **metrics})

        # Limit combination search to six strong, diverse candidates chosen without test labels.
        single_table = pd.DataFrame(rows)
        zero = single_table[single_table.offset == 0].copy()
        top_rmsle = zero.nsmallest(3, "RMSLE").model.tolist()
        top_within = zero.nlargest(3, "within_2x").model.tolist()
        combo_names = list(dict.fromkeys(top_rmsle + top_within))
        for i, left in enumerate(combo_names):
            for right in combo_names[i + 1:]:
                for weight in (0.25, 0.5, 0.75):
                    strategy = {"kind": "blend", "models": [left, right],
                                "weights": [weight, 1 - weight], "offset": 0.0}
                    pred = apply_strategy(strategy, tuning_predictions, tuning.budget_missing)
                    rows.append({"strategy": f"blend_{left}_{weight:.2f}_{right}",
                                 "complexity": 2, **strategy, **log_metrics(y_tune, pred)})

        # Two experts are allowed: one for known budgets and one for missing budgets.
        for known in combo_names:
            for missing in combo_names:
                strategy = {"kind": "budget_switch", "known_model": known,
                            "missing_model": missing, "offset": 0.0}
                pred = apply_strategy(strategy, tuning_predictions, tuning.budget_missing)
                rows.append({"strategy": f"budget_known_{known}_missing_{missing}",
                             "complexity": 2, **strategy, **log_metrics(y_tune, pred)})

        selected_row, search = choose_strategy(rows)
        search.to_csv(out / "analysis" / "search_within2x.csv", index=False)
        strategy_keys = {"kind", "model", "models", "weights", "known_model", "missing_model", "offset"}
        strategy = {key: selected_row[key] for key in strategy_keys
                    if key in selected_row and not (isinstance(selected_row[key], float) and pd.isna(selected_row[key]))}
        selection = {
            "strategy": strategy, "tuning_RMSLE": selected_row["RMSLE"],
            "tuning_within_2x": selected_row["within_2x"],
            "best_tuning_RMSLE": float(search.RMSLE.min()), "RMSLE_guardrail": RMSLE_GUARDRAIL,
            "combination_candidates": combo_names, "fit_count": len(fit), "tuning_count": len(tuning),
            "calibration_count": len(calibration), "chosen_without_test_or_calibration_labels": True,
        }
        # This file is the lock point: no test prediction file has been opened above.
        (out / "selection.json").write_text(json.dumps(selection, indent=2, default=str) + "\n")
        print("Locked selection:", json.dumps(selection, default=str), flush=True)

        # Generate val/test predictions only after the selection has been persisted.
        needed = set()
        for key in ("model", "known_model", "missing_model"):
            if key in strategy:
                needed.add(strategy[key])
        needed.update(strategy.get("models", []))
        split_predictions = {"val": {}, "test": {}}
        for split in ("val", "test"):
            frame = sets[split]
            X_split = xy(frame, cols)[0]
            for name in needed:
                if name in fitted:
                    split_predictions[split][name] = fitted[name].predict(X_split)
                else:
                    split_predictions[split][name] = _base_split_log(
                        base_dir / "predictions" / f"{name}.csv", frame, split)
        pred_val = apply_strategy(strategy, split_predictions["val"], sets["val"].budget_missing)
        pred_test = apply_strategy(strategy, split_predictions["test"], sets["test"].budget_missing)
        calibration_ids = set(calibration.tmdb_id)
        cal_mask = sets["val"].tmdb_id.isin(calibration_ids).to_numpy()
        scores = np.abs(sets["val"].loc[cal_mask, TARGET].to_numpy() - pred_val[cal_mask])
        q = score_quantile(scores)
        calibration[["tmdb_id", "release_date"]].assign(score_log=scores).to_csv(
            out / "analysis" / "calibration_ensemble_within2x.csv", index=False)
        meta = {"group": "tabular", "interval": "split-conformal (val)",
                "protocol": "proposal_chronological_70_15_15", "selection_metric": "within_2x",
                "RMSLE_guardrail": RMSLE_GUARDRAIL, "strategy": strategy,
                "n_fit": len(fit), "n_calibration": len(calibration), "conformal_q_log": q,
                "test_labels_used_for_selection": False, "model_refitted_after_calibration": False}
        save_predictions("ensemble_within2x", {
            "val": (sets["val"], pred_val, pred_val - q, pred_val + q),
            "test": (sets["test"], pred_test, pred_test - q, pred_test + q),
        }, meta)

        summary = evaluate(out / "predictions")
        summary.to_csv(out / "model_comparison.csv")
        (out / "model_comparison.md").write_text(to_markdown(summary) + "\n")
        report = ["# Within-factor-two Stage 3 extension\n",
                  "Selection objective: maximize early-validation within-2x subject to RMSLE no more than 0.02",
                  "above the best tuning RMSLE. Test and calibration labels were not used for selection.\n",
                  "```json", json.dumps(selection, indent=2, default=str), "```\n", to_markdown(summary)]
        (out / "report.md").write_text("\n".join(report) + "\n")
        for bucket in ("input_sha256", "source_sha256"):
            for name, digest in manifest[bucket].items():
                if _canonical_hash(ROOT / name) != digest:
                    raise RuntimeError(f"File changed during run: {name}")
        manifest.update(status="complete", protocol_info=protocol, selected_strategy=strategy,
                        prediction_locked_before_test=True)
        print(to_markdown(summary), flush=True)
    except BaseException as exc:
        manifest.update(status="failed", error=repr(exc))
        raise
    finally:
        manifest["elapsed_seconds"] = time.perf_counter() - started
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
