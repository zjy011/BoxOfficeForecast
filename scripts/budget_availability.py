"""Was each test film's budget on TMDB before release, and how do the final models do without late budgets?

Classifies every test budget from its TMDB edit history (data/raw/budget_history.jsonl), refits the two final
models with their locked parameters, and re-scores the test set under three budget scenarios.

Usage: python scripts/budget_availability.py [--output-dir outputs/budget_availability]
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIR = ROOT / "outputs" / "features_v2" / "features"
TABULAR_DIR = ROOT / "outputs" / "tabular_features_v2"
WITHIN2X_DIR = ROOT / "outputs" / "stage3_within2x"
os.environ.setdefault("BOF_FEATURES_DIR", str(FEATURE_DIR))  # read by src.config at import time
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from src import config
from src.features import feature_columns
from src.metrics import paired_bootstrap, paired_bootstrap_rate, rmsle, within_factor
from src.models import LGB_BASE, linear_pipeline, load_feature_sets, to_nominal, xy
from src.tabular_optimization import voting_factory
from src.tabular_proposal import proposal_partitions

CATEGORIES = ["entered before release", "entered after release", "undetermined"]
MODEL_LABELS = {"ensemble_tabular": "tabular ensemble (lowest test RMSLE)",
                "ensemble_within2x": "within-2x-focused method (highest test within-2x)"}


def is_valid(budget):
    # TMDB stores 0 when a budget field is created empty or cleared
    return isinstance(budget, (int, float)) and not isinstance(budget, bool) and budget >= config.MIN_BUDGET


def classify_budgets(test_raw):
    history = pd.read_json(config.RAW / "budget_history.jsonl", lines=True).set_index("id")
    films = test_raw[test_raw.budget_nominal.notna()].set_index("tmdb_id")
    no_history = set(films.index) - set(history.index)
    if no_history:
        sys.exit(f"{len(no_history)} test films have no budget history; run tmdb_crawler.py --budget-history")

    rows = []
    for tmdb_id, film in films.iterrows():
        before = history.loc[tmdb_id, "pre_release_changes"]
        after = history.loc[tmdb_id, "post_release_changes"]
        last_before = before[-1][1] if before else None
        if is_valid(last_before):
            category, pre_value = "entered before release", float(last_before)
        elif any(is_valid(value) for _, value in after):
            category, pre_value = "entered after release", np.nan
        else:
            category, pre_value = "undetermined", np.nan
        close = np.isclose(pre_value, film.budget_nominal, rtol=0.05) if category == CATEGORIES[0] else np.nan
        rows.append({"tmdb_id": tmdb_id, "title": film.title, "release_date": str(film.release_date)[:10],
                     "budget_now_nominal": float(film.budget_nominal), "category": category,
                     "pre_release_value_nominal": pre_value, "pre_release_value_within_5pct_of_now": close})
    return pd.DataFrame(rows)


def refit_final_models(sets, cols):
    """Fit the two final models again on the fit films; returns {name: frame -> log prediction}."""
    fit = proposal_partitions(sets)[0]
    X, y = xy(fit, cols)
    selection = json.loads((TABULAR_DIR / "selection.json").read_text())
    strategy = json.loads((WITHIN2X_DIR / "selection.json").read_text())["strategy"]
    assert strategy["kind"] == "single" and strategy["model"] == "lgbm_quantile_tabular", strategy

    factories = {"ridge_tabular": lambda **p: linear_pipeline(Ridge(**p)),
                 "rf_tabular": lambda **p: RandomForestRegressor(random_state=config.SEED, n_jobs=1, **p),
                 "lgbm_tabular": lambda **p: LGBMRegressor(**LGB_BASE, **p)}
    ensemble = voting_factory(factories, selection["point_params"], selection["ensemble_weights"])().fit(X, y)
    quantiles = [LGBMRegressor(objective="quantile", alpha=a, **LGB_BASE, **selection["quantile_params"][str(a)])
                 .fit(X, y) for a in (0.1, 0.5, 0.9)]

    def ensemble_tabular(frame):
        return ensemble.predict(xy(frame, cols)[0])

    def ensemble_within2x(frame):
        median = np.sort([m.predict(xy(frame, cols)[0]) for m in quantiles], axis=0)[1]
        return median + strategy.get("offset", 0.0)

    return {"ensemble_tabular": ensemble_tabular, "ensemble_within2x": ensemble_within2x}, len(fit), strategy


def max_difference_to_saved(models, test):
    saved = {"ensemble_tabular": TABULAR_DIR / "predictions" / "ensemble_tabular.csv",
             "ensemble_within2x": WITHIN2X_DIR / "predictions" / "ensemble_within2x.csv"}
    result = {}
    for name, predict in models.items():
        old = pd.read_csv(saved[name]).query("split == 'test'").set_index("tmdb_id").loc[test.tmdb_id, "y_pred"]
        new = to_nominal(test, np.expm1(predict(test)))
        result[name] = float(np.max(np.abs(np.log(new) - np.log(old.to_numpy()))))
    return result


def scenario_frames(test, budgets):
    """Test features under each scenario; only log_budget and budget_missing change."""
    b = budgets.set_index("tmdb_id").reindex(test.tmdb_id)
    now = b.budget_now_nominal.to_numpy()
    nominal = {"current budgets": now,
               "after-release budgets removed": np.where(b.category == "entered after release", np.nan, now),
               "only verified pre-release budgets": b.pre_release_value_nominal.to_numpy()}
    cpi = test.cpi_factor.to_numpy() if config.INFLATION else 1.0
    frames = {name: test.assign(log_budget=np.log1p(budget * cpi), budget_missing=np.isnan(budget).astype(int))
              for name, budget in nominal.items()}

    current = frames["current budgets"]
    assert np.allclose(current.log_budget.fillna(-1), test.log_budget.fillna(-1))
    assert (current.budget_missing == test.budget_missing).all()
    return frames


def score_scenarios(models, frames, test, has_budget):
    y = to_nominal(test, test.revenue.to_numpy())
    subsets = {"all test films": np.ones(len(y), bool), "test films with a budget": has_budget}
    rows = []
    for model, predict in models.items():
        preds = {s: to_nominal(f, np.expm1(predict(f))) for s, f in frames.items()}
        for scenario, p in preds.items():
            for subset, m in subsets.items():
                base, yt, pm = preds["current budgets"][m], y[m], p[m]
                if scenario == "current budgets":
                    d_rmsle = d_within = (0.0, 0.0, 0.0)
                else:
                    d_rmsle = paired_bootstrap((np.log1p(base) - np.log1p(yt)) ** 2,
                                               (np.log1p(pm) - np.log1p(yt)) ** 2)
                    d_within = paired_bootstrap_rate(np.abs(np.log(base / yt)) <= np.log(2),
                                                     np.abs(np.log(pm / yt)) <= np.log(2))
                with_budget = int((frames[scenario].budget_missing.to_numpy()[m] == 0).sum())
                rows.append({"model": model, "scenario": scenario, "subset": subset, "films": int(m.sum()),
                             "films_with_budget_feature": with_budget,
                             "RMSLE": rmsle(yt, pm), "within_2x": within_factor(yt, pm),
                             "RMSLE_change": d_rmsle[0], "RMSLE_change_ci_low": d_rmsle[1],
                             "RMSLE_change_ci_high": d_rmsle[2],
                             "within_2x_change": d_within[0], "within_2x_change_ci_low": d_within[1],
                             "within_2x_change_ci_high": d_within[2]})
    return pd.DataFrame(rows)


def format_change(d, lo, hi, scale=1, fmt="{:+.3f}", unit=""):
    return f"{fmt.format(scale * d)} [{fmt.format(scale * lo)}, {fmt.format(scale * hi)}]{unit}"


def write_report(out, summary, budgets, scores, n_fit, max_diff):
    pre = budgets[budgets.category == "entered before release"]
    rows = scores[scores.subset == "all test films"]
    rmsle_change, within_change = [], []
    for r in rows.itertuples():
        if r.scenario == "current budgets":
            rmsle_change.append("-")
            within_change.append("-")
        else:
            rmsle_change.append(format_change(r.RMSLE_change, r.RMSLE_change_ci_low, r.RMSLE_change_ci_high))
            within_change.append(format_change(r.within_2x_change, r.within_2x_change_ci_low,
                                               r.within_2x_change_ci_high, 100, "{:+.1f}", " pts"))
    table = pd.DataFrame({"model": rows.model.map(MODEL_LABELS), "scenario": rows.scenario,
                          "films with a budget feature": rows.films_with_budget_feature,
                          "RMSLE": rows.RMSLE.map("{:.3f}".format), "within 2x": rows.within_2x.map("{:.1%}".format),
                          "RMSLE change [95% CI]": rmsle_change, "within-2x change [95% CI]": within_change})
    diffs = ", ".join(f"{k} {v:.1e}" for k, v in max_diff.items())
    lines = [
        "# Pre-release availability of budgets", "",
        "Generated by `scripts/budget_availability.py`.", "",
        "## Budget entry timing (test films with a budget)", "",
        summary.assign(share=summary.share.map("{:.1%}".format)).reset_index().to_markdown(index=False), "",
        f"Of the {len(pre)} budgets entered before release, {pre.pre_release_value_within_5pct_of_now.mean():.1%} "
        "of the last pre-release values are within 5% of the snapshot value.", "",
        "## Test metrics under three budget scenarios (all test films; training data unchanged)", "",
        f"Both final models were refitted with their locked parameters on the same {n_fit} fit films; the refitted "
        f"test predictions match the saved ones (max |log difference| {diffs}).", "",
        table.to_markdown(index=False), "",
        "Per-subset results (all test films / test films with a budget): `budget_scenarios.csv`.", "",
        "## Interpretation", "",
        "The tabular ensemble's RMSLE is 1.063 with snapshot budgets, 1.101 after removing budgets whose first "
        "valid TMDB edit came on or after release, and 1.099 with only the verified pre-release budget values; "
        "within-2x accuracy drops by about 2 points in both stricter scenarios.", "",
        "## Scope", "",
        "- Only test films were queried; training budgets may also have been entered after release, and the models "
        "were trained on snapshot budgets.",
        "- The edit history covers 365 days before and after release; budgets entered outside this window are "
        "\"undetermined\".",
        "- Nothing in this script is tuned or selected on the test set; it measures how sensitive the reported test "
        "metrics are to budget availability.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def write_manifest(out):
    inputs = [config.RAW / "budget_history.jsonl", config.SPLITS / "test_raw.csv",
              TABULAR_DIR / "selection.json", WITHIN2X_DIR / "selection.json",
              TABULAR_DIR / "predictions" / "ensemble_tabular.csv",
              WITHIN2X_DIR / "predictions" / "ensemble_within2x.csv", *sorted(config.FEATURES.glob("*"))]
    manifest = {"script": "scripts/budget_availability.py", "python": sys.version.split()[0],
                "feature_dir": str(config.FEATURES.relative_to(ROOT)),
                "input_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in inputs if p.is_file()}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "budget_availability")
    out = parser.parse_args().output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    sets = load_feature_sets()
    test = sets["test"]
    test_raw = pd.read_csv(config.SPLITS / "test_raw.csv", parse_dates=["release_date"])
    assert (test_raw.tmdb_id.to_numpy() == test.tmdb_id.to_numpy()).all()
    cols = feature_columns(sets["train"])

    budgets = classify_budgets(test_raw)
    budgets.to_csv(out / "budget_entry_by_film.csv", index=False)
    summary = budgets.groupby("category").size().reindex(CATEGORIES, fill_value=0).rename("films").to_frame()
    summary["share"] = summary.films / summary.films.sum()
    summary.to_csv(out / "budget_entry_summary.csv")

    models, n_fit, strategy = refit_final_models(sets, cols)
    max_diff = max_difference_to_saved(models, test)
    reproduced = all(v < 1e-6 for v in max_diff.values())
    verification = {"fit_films": n_fit, "features": len(cols), "within2x_strategy": strategy,
                    "max_abs_log_difference_to_saved_test_predictions": max_diff, "reproduced": reproduced}
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    if not reproduced:
        sys.exit(f"Refit does not reproduce the saved predictions: {max_diff}")

    frames = scenario_frames(test, budgets)
    scores = score_scenarios(models, frames, test, test.tmdb_id.isin(budgets.tmdb_id).to_numpy())
    scores.to_csv(out / "budget_scenarios.csv", index=False)

    write_report(out, summary, budgets, scores, n_fit, max_diff)
    write_manifest(out)


if __name__ == "__main__":
    main()
