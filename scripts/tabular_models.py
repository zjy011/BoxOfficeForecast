"""Stage 3: tabular models.

Input:  <features>/*_features.csv (and selected_features.json in the main configuration)
Output: <predictions>/<model>.csv (point prediction + 80% interval) and <model>.json (hyperparameters, metadata),
        <analysis>/search_<model>*.csv (CV tables), <figures>/lgbm_feature_importance.png

Why these models (target: log1p(worldwide revenue); revenue in dollars is heavy-tailed, so the log is modelled):
- Linear regression on budget + genre + release timing: the baseline defined in proposal 4c, to show how much a
  few basic features explain on their own.
- Ridge on all features: many one-hot columns are correlated (e.g. genre and language indicators), which makes
  ordinary least squares unstable; the L2 penalty shrinks correlated coefficients together.
- Random forest and LightGBM: the features mix numeric values, one-hot indicators and missing values (budget is
  missing for a large share of films, history features for films without earlier films); tree ensembles handle all three
  without scaling or imputation and model interactions such as budget mattering differently across genres.
  The random forest averages deep trees and has few influential hyperparameters; boosting fits residuals sequentially
  and is usually more accurate on tabular data but more sensitive to its settings.
- LightGBM quantile regression (10% / 50% / 90%): a revenue range instead of a single number (proposal 4c).
All hyperparameters are selected by rolling-origin CV on pre-test films (src/models.py); the search ranges were
widened until every selected value is interior or at a bound of the allowed range (natural bounds such as
max_features <= 1.0, and the compute bound learning_rate >= 0.01 in LGB_NATURAL), printed as "boundary check".

Usage: python scripts/tabular_models.py
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression, Ridge  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.features import feature_columns  # noqa: E402
from src.metrics import summarize  # noqa: E402
from src.models import (LGB_BASE, boundary_report, cv_search, fold_description, folds_for,  # noqa: E402
                        linear_pipeline, load_feature_sets, pretest, run_point, run_quantile, save_search, xy)

warnings.filterwarnings("ignore")

RIDGE_GRID = {"alpha": [1, 10, 100, 1000, 10000]}
RF_GRID = {"min_samples_leaf": [1, 2, 4, 8, 16], "max_features": [0.2, 0.33, 0.5, 0.7, 1.0]}
RF_NATURAL = {"min_samples_leaf": (1, None), "max_features": (None, 1.0)}
# LightGBM, stage 1: tree structure at a moderate learning rate; stage 2: learning rate and row/column subsampling
# at the selected structure. The number of trees is selected in both stages from N_TREES (counts at learning rate
# 0.03, scaled by 0.03 / learning_rate for other learning rates; see src/models.cv_search).
LGB_STAGE1 = {"num_leaves": [7, 15, 31, 63, 127], "min_child_samples": [10, 20, 50, 100, 200],
              "learning_rate": [0.03], "subsample": [0.8], "colsample_bytree": [0.8]}
LGB_STAGE2 = {"learning_rate": [0.01, 0.03, 0.1], "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.3, 0.5, 0.8, 1.0]}
# learning_rate >= 0.01 is a compute bound, not a natural one: the number of trees scales with 1 / learning_rate, and
# at 0.01 every grid point already fits 12,000 trees per fold. If 0.01 is selected, the README reports how much it
# gains over 0.03.
LGB_NATURAL = {"num_leaves": (2, None), "min_child_samples": (1, None), "subsample": (None, 1.0),
               "colsample_bytree": (None, 1.0), "learning_rate": (0.01, 1.0)}
N_TREES = [50, 100, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000, 4000]


def make_lgb(**p):
    return LGBMRegressor(**LGB_BASE, **p)


def make_rf(**p):
    # Searches use 100 trees: more trees only reduce the variance of the forest and hardly change the ranking of
    # leaf size / feature fraction; the number of trees is chosen afterwards in a separate check.
    p.setdefault("n_estimators", 100)
    return RandomForestRegressor(n_jobs=1, random_state=config.SEED, **p)


def make_rf_par(**p):
    p.setdefault("n_estimators", 300)
    return RandomForestRegressor(n_jobs=config.N_JOBS, random_state=config.SEED, **p)


def _tree_check(best, tab):
    """Whether the selected number of trees is interior to the counts searched for the selected setting."""
    others = {k: v for k, v in best.items() if k != "n_estimators"}
    m = np.ones(len(tab), bool)
    for k, v in others.items():
        m &= tab[k].values == v
    counts = sorted(tab.loc[m, "n_estimators"].unique())
    n = best["n_estimators"]
    where = "interior to" if counts[0] < n < counts[-1] else "AT EDGE of"
    return [f"n_estimators={n} is {where} {[int(c) for c in counts]}"]


def tune_lgbm(X, y, folds, name, stage1=LGB_STAGE1, stage2=LGB_STAGE2):
    """Two-stage LightGBM search (see LGB_STAGE1 / LGB_STAGE2); every numeric range is widened automatically
    until the selected value is interior or at a bound of the allowed range (LGB_NATURAL). Returns the selected
    parameters."""
    b1, t1, g1 = cv_search(make_lgb, stage1, X, y, folds, n_estimators=N_TREES,
                           expand={"num_leaves": 2, "min_child_samples": 2}, natural=LGB_NATURAL)
    save_search(f"{name}_stage1", t1, b1, boundary_report(b1, g1, LGB_NATURAL) + _tree_check(b1, t1))
    g2 = {"num_leaves": [b1["num_leaves"]], "min_child_samples": [b1["min_child_samples"]], **stage2}
    b2, t2, g2 = cv_search(make_lgb, g2, X, y, folds, n_estimators=N_TREES,
                           expand={"learning_rate": 3, "subsample": 1.25, "colsample_bytree": 1.6},
                           natural=LGB_NATURAL)
    save_search(f"{name}_stage2", t2, b2, boundary_report(b2, g2, LGB_NATURAL) + _tree_check(b2, t2))
    return b2


def report(name):
    d = pd.read_csv(config.PRED / f"{name}.csv")
    res = pd.DataFrame({s: summarize(g.y_true, g.y_pred, g.lo, g.hi) for s, g in d.groupby("split")}).T
    print(f"\n{name}:\n" + res.round(3).to_string())


def main():
    sets = load_feature_sets()
    config.FIG.mkdir(parents=True, exist_ok=True)
    cols = feature_columns(sets["train"])
    pt = pretest(sets)
    X, y = xy(pt, cols)
    folds = folds_for(sets)
    print(f"{len(cols)} features (feature selection: {config.FEATURE_SELECTION});",
          {s: len(d) for s, d in sets.items()})
    print("Rolling-origin CV folds:\n" + fold_description(sets).to_string(index=False))

    # 1. Baseline (proposal 4c): linear regression on budget + genre + release timing; no hyperparameters.
    base_cols = (["log_budget", "budget_missing", "year", "month", "weekday"]
                 + [c for c in sets["train"].columns if c.startswith("genre_")])
    run_point("lr_baseline", lambda: linear_pipeline(LinearRegression()), {}, sets, base_cols, group="tabular")
    report("lr_baseline")

    # 2. Ridge regression on all tabular features.
    make_ridge = lambda alpha: linear_pipeline(Ridge(alpha=alpha))  # noqa: E731
    best, tab, g = cv_search(make_ridge, RIDGE_GRID, X, y, folds, expand={"alpha": 3})
    save_search("ridge_tabular", tab, best, boundary_report(best, g))
    run_point("ridge_tabular", make_ridge, best, sets, cols, group="tabular")
    report("ridge_tabular")

    # 3. Random forest (sklearn >= 1.4 handles NaN directly). Stage 1: leaf size x feature fraction with fully grown
    #    trees; stage 2 checks the two settings fixed in stage 1 (depth limit, number of trees).
    best_rf, tab, g = cv_search(make_rf, RF_GRID, X, y, folds, expand={"min_samples_leaf": 2, "max_features": 1.5},
                                natural=RF_NATURAL)
    save_search("rf_tabular_stage1", tab, best_rf, boundary_report(best_rf, g, RF_NATURAL))
    fixed = {k: [v] for k, v in best_rf.items()}
    depth = {**fixed, "max_depth": [None, 12, 20, 30]}
    b_depth, tab, _ = cv_search(make_rf, depth, X, y, folds)
    save_search("rf_tabular_depth", tab, b_depth, [f"max_depth={b_depth['max_depth']} (None = fully grown)"])
    trees = {**fixed, "max_depth": [b_depth["max_depth"]], "n_estimators": [100, 200, 300, 500, 1000]}
    _, tab, _ = cv_search(make_rf_par, trees, X, y, folds, n_jobs=1)
    tab = tab.sort_values("n_estimators").reset_index(drop=True)
    # More trees only reduce variance; use the smallest count within 0.001 of the best tested count.
    n_trees = int(tab.loc[tab.cv_RMSLE <= tab.cv_RMSLE.min() + 0.001, "n_estimators"].min())
    best_rf = {**best_rf, "max_depth": b_depth["max_depth"], "n_estimators": n_trees}
    save_search("rf_tabular_trees", tab, best_rf, [f"n_estimators={n_trees}: smallest count within 0.001 of the best"])
    run_point("rf_tabular", make_rf_par, best_rf, sets, cols, group="tabular")
    report("rf_tabular")

    # 4. Gradient-boosted trees (LightGBM).
    best_lgb = tune_lgbm(X, y, folds, "lgbm_tabular")
    _, _, lgb_model = run_point("lgbm_tabular", make_lgb, best_lgb, sets, cols, group="tabular")
    report("lgbm_tabular")

    imp = pd.Series(lgb_model.booster_.feature_importance("gain"), index=cols).sort_values()
    imp = imp / imp.sum()
    ax = imp.tail(20).plot.barh(figsize=(6, 6), color="#4C78A8")
    ax.set_xlabel("share of total split gain")
    ax.set_title("LightGBM (train+val) top-20 features by gain")
    plt.tight_layout()
    plt.savefig(config.FIG / "lgbm_feature_importance.png", dpi=150)
    plt.close()

    # 5. Quantile regression (LightGBM, alpha = 0.1 / 0.5 / 0.9) with the tree settings selected in step 4
    #    (re-tuning three quantile models with pinball loss would triple the search cost).
    make_q = lambda alpha, **p: LGBMRegressor(objective="quantile", alpha=alpha, **LGB_BASE, **p)  # noqa: E731
    run_quantile("lgbm_quantile_tabular", make_q, best_lgb, sets, cols, group="tabular")
    report("lgbm_quantile_tabular")


if __name__ == "__main__":
    main()
