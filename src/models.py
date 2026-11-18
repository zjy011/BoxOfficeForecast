"""Shared functions for model selection (rolling-origin cross-validation), training and saving predictions.

Protocol (identical for all models):
1. Model selection uses only the pre-test films (train + val). Rolling-origin CV: config.N_FOLDS consecutive
   validation windows at the end of the pre-test period, each as long as the validation split (= the test size); the
   last window is the validation split itself. Each fold trains on all films released before its window. The
   criterion is the pooled RMSLE over all validation windows ("cv_RMSLE").
2. Refit on train+val with the selected settings and predict the test set once.
3. Prediction intervals with 80% nominal coverage:
   - quantile models: the 10% / 90% quantile predictions (optionally widened by CQR);
   - point models: split conformal - q = 80% quantile of |log residual| of the train-only model on val,
     test interval = exp(log prediction +/- q). val is the calibration set, so val coverage is ~80% by
     construction and is not reported as evidence; only test coverage is an independent check.
"""
import itertools
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .features import TARGET

ALPHA_LO, ALPHA_HI = 0.10, 0.90
# Fixed LightGBM settings that are not hyperparameters of the model: seed, logging, threads (parallelism is across
# grid points instead, which is faster for data of this size).
LGB_BASE = dict(random_state=config.SEED, verbose=-1, n_jobs=1, subsample_freq=1)
# Fixed, moderate LightGBM configuration for decisions that precede hyperparameter tuning (revenue threshold,
# start year, feature groups, feature constants): tuning first would make those decisions depend on settings tuned
# for a different feature set. Hyperparameters are tuned afterwards on the selected data and features, and the
# final ablation (extension E2) re-checks the feature groups with the tuned settings.
LGB_ANALYSIS = dict(num_leaves=31, min_child_samples=50, learning_rate=0.03, n_estimators=600, subsample=0.8,
                    colsample_bytree=0.8)


def make_lgb_analysis(**p):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(**LGB_BASE, **{**LGB_ANALYSIS, **p})


def cv_oof(make_model, X, y, folds, n_jobs=config.N_JOBS):
    """Out-of-fold log predictions over all rolling-CV validation windows (concatenated in fold order) and the
    matching true values. Used for paired comparisons of feature sets on the same films."""
    def one(tr, va):
        return make_model().fit(X[tr], y[tr]).predict(X[va])
    preds = Parallel(n_jobs=n_jobs)(delayed(one)(tr, va) for tr, va in folds)
    idx = np.concatenate([va for _, va in folds])
    return np.concatenate(preds), y[idx], idx


def load_feature_sets():
    return {s: pd.read_csv(config.FEATURES / f"{s}_features.csv", parse_dates=["release_date"])
            for s in ["train", "val", "test"]}


def xy(df, cols):
    return df[cols].astype(float).values, df[TARGET].values


def linear_pipeline(model):
    """Impute missing values with training medians, add missing-indicator columns, then standardize."""
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), model)


def grid(param_grid):
    keys = list(param_grid)
    for vals in itertools.product(*[param_grid[k] for k in keys]):
        yield dict(zip(keys, vals))


# ---------------------------------------------------------------- rolling-origin cross-validation
def pretest(sets):
    """train + val in release-date order (both splits are already sorted)."""
    return pd.concat([sets["train"], sets["val"]], ignore_index=True)


def rolling_folds(n_pretest, window, n_folds=config.N_FOLDS):
    """[(train indices, validation indices)] for n_folds consecutive windows ending at n_pretest."""
    folds = []
    for k in range(n_folds, 0, -1):
        start, stop = n_pretest - k * window, n_pretest - (k - 1) * window
        folds.append((np.arange(0, start), np.arange(start, stop)))
    return folds


def folds_for(sets):
    return rolling_folds(len(sets["train"]) + len(sets["val"]), len(sets["val"]))


def fold_description(sets):
    pt = pretest(sets)
    rows = []
    for k, (tr, va) in enumerate(folds_for(sets), 1):
        rows.append({"fold": k, "n_train": len(tr), "train_end": pt.release_date.iloc[tr[-1]].date(),
                     "n_valid": len(va), "valid_start": pt.release_date.iloc[va[0]].date(),
                     "valid_end": pt.release_date.iloc[va[-1]].date()})
    return pd.DataFrame(rows)


def _fit_score(make_model, params, X, y, tr, va, n_iters):
    m = make_model(**params).fit(X[tr], y[tr])
    if n_iters:
        return [np.mean((m.predict(X[va], num_iteration=n) - y[va]) ** 2) for n in n_iters]
    return [np.mean((m.predict(X[va]) - y[va]) ** 2)]


def _key(p):
    return tuple(sorted((k, str(v)) for k, v in p.items()))


def cv_search(make_model, param_grid, X, y, folds, n_estimators=None, n_jobs=config.N_JOBS, expand=None,
              natural=None, max_rounds=4):
    """Grid search with rolling-origin CV and automatic widening of the search range.

    X, y        : pre-test design matrix and log target (rows in release-date order).
    n_estimators: for LightGBM, a list of tree counts at learning_rate 0.03; for another learning rate lr the counts
                  are multiplied by 0.03 / lr (a smaller learning rate needs proportionally more trees). Each grid
                  point is fitted once with its largest count and scored after each listed count (the first n trees
                  of a boosted model do not depend on later trees, so this equals fitting with n trees). If the best
                  count is the largest of its list, the list is extended by 1.5x and the search repeated.
    expand      : {param: multiplicative step}. If the selected value of such a parameter is the smallest or largest
                  value searched, a new value (divided or multiplied by the step) is added and the search repeated,
                  up to max_rounds times, unless the value is a natural bound.
    natural     : {param: (lowest allowed, highest allowed)} natural bounds (e.g. max_features <= 1.0).
    Returns (best parameter dict, table sorted by cv_RMSLE with one RMSLE column per fold, final searched grid).
    The target is log1p(revenue), so RMSE in log space equals RMSLE.
    """
    expand, natural = expand or {}, natural or {}
    g = {k: list(v) for k, v in param_grid.items()}
    base_iters = sorted(n_estimators) if n_estimators else None
    sizes = np.array([len(f[1]) for f in folds])

    def iters(p):
        if not base_iters:
            return None
        scale = 0.03 / p.get("learning_rate", 0.03)
        return sorted({max(1, int(round(n * scale))) for n in base_iters})

    cache = {}
    for rnd in range(max_rounds + 1):
        combos = list(grid(g))
        todo = [p for p in combos if _key(p) not in cache]
        fit_p = (lambda p: {**p, "n_estimators": max(iters(p))}) if base_iters else (lambda p: p)
        tasks = [(p, k) for p in todo for k in range(len(folds))]
        res = Parallel(n_jobs=n_jobs)(delayed(_fit_score)(make_model, fit_p(p), X, y, folds[k][0], folds[k][1],
                                                          iters(p)) for p, k in tasks)
        for ci, p in enumerate(todo):
            cache[_key(p)] = np.array([res[ci * len(folds) + k] for k in range(len(folds))])   # folds x n_iter
        rows = []
        for p in combos:
            per_fold, its = cache[_key(p)], iters(p)
            for j in range(per_fold.shape[1]):
                row = dict(p)
                if its:
                    row["n_estimators"] = its[j]
                for k in range(len(folds)):
                    row[f"fold{k + 1}_RMSLE"] = float(np.sqrt(per_fold[k, j]))
                row["cv_RMSLE"] = float(np.sqrt((per_fold[:, j] * sizes).sum() / sizes.sum()))
                rows.append(row)
        tab = pd.DataFrame(rows).sort_values("cv_RMSLE").reset_index(drop=True)
        best = {k: _py(tab.iloc[0][k]) for k in list(g) + (["n_estimators"] if base_iters else [])}
        changed = False
        for k, step in expand.items():
            vals, v = sorted(g[k]), best[k]
            lo_nat, hi_nat = natural.get(k, (None, None))
            new = None
            if v == vals[-1] and (hi_nat is None or v < hi_nat):
                new = v * step
                new = min(new, hi_nat) if hi_nat is not None else new
            elif v == vals[0] and len(vals) > 1 and (lo_nat is None or v > lo_nat):
                new = v / step
                new = max(new, lo_nat) if lo_nat is not None else new
            if new is not None:
                new = int(round(new)) if isinstance(v, int) else float(new)
                if new not in g[k]:
                    g[k].append(new)
                    changed = True
        if base_iters and best["n_estimators"] == max(iters(best)) and rnd < max_rounds:
            base_iters.append(int(max(base_iters) * 1.5))
            cache = {}
            changed = True
        if not changed:
            break
    if base_iters:
        g["n_estimators (at learning_rate 0.03)"] = base_iters
    return best, tab, g


def _py(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else (int(v) if float(v).is_integer() and abs(v) > 1.5 else float(v))
    return v


def boundary_report(best, searched, natural=None):
    """For every numeric hyperparameter searched over more than one value, report whether the selected value is at
    the edge of the searched range. natural: {param: (lowest allowed, highest allowed)} bounds that cannot be
    extended (e.g. max_features <= 1.0, min_samples_leaf >= 1) or are deliberately not extended (compute bounds,
    documented where they are defined)."""
    natural = natural or {}
    lines = []
    for k, vals in searched.items():
        nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None]
        if len(nums) < 2 or best.get(k) is None or not isinstance(best[k], (int, float)):
            continue
        lo, hi, v = min(nums), max(nums), best[k]
        if v in (lo, hi):
            nat = [b for b in natural.get(k, (None, None)) if b is not None]
            tag = "bound of the allowed range" if any(np.isclose(v, b) for b in nat) else "AT EDGE"
            lines.append(f"{k}={v} is the {'minimum' if v == lo else 'maximum'} of {sorted(nums)} ({tag})")
        else:
            lines.append(f"{k}={v} is interior to {sorted(nums)}")
    return lines


def save_search(name, tab, best, lines):
    config.ANALYSIS.mkdir(parents=True, exist_ok=True)
    tab.to_csv(config.ANALYSIS / f"search_{name}.csv", index=False)
    print(f"\n{name} CV search (top 8 of {len(tab)}):\n" + tab.head(8).round(4).to_string(index=False))
    print(f"{name}: selected {best}")
    for line in lines:
        print(f"  boundary check: {line}")


# ---------------------------------------------------------------- intervals, saving, training under the protocol
def conformal_q(y_log_true, y_log_pred, coverage=ALPHA_HI - ALPHA_LO):
    r = np.abs(y_log_true - y_log_pred)
    n = len(r)
    k = min(int(np.ceil((n + 1) * coverage)), n)
    return float(np.sort(r)[k - 1])


def cqr_q(y_log_true, lo_log, hi_log, coverage=ALPHA_HI - ALPHA_LO):
    """Conformalized Quantile Regression (Romano et al., 2019):
    score E = max(lo - y, y - hi); q = its (n+1)*coverage-th order statistic; interval becomes [lo - q, hi + q]."""
    e = np.maximum(lo_log - y_log_true, y_log_true - hi_log)
    n = len(e)
    k = min(int(np.ceil((n + 1) * coverage)), n)
    return float(np.sort(e)[k - 1])


def to_nominal(df, values):
    """Models predict on the revenue scale (real dollars when INFLATION=True); evaluation always converts back to
    nominal dollars so that metrics are comparable across experiments."""
    f = df["cpi_factor"].values if config.INFLATION else 1.0
    return np.asarray(values, float) / f


def save_predictions(name, parts, meta=None):
    """parts: {split: (df, pred_log, lo_log or None, hi_log or None)}; saved in nominal dollars."""
    config.PRED.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, (df, p, lo, hi) in parts.items():
        rows.append(pd.DataFrame({
            "imdb_id": df["imdb_id"].values, "tmdb_id": df["tmdb_id"].values, "title": df["title"].values,
            "release_date": df["release_date"].values, "split": split,
            "y_true": to_nominal(df, df["revenue"].values),
            "y_pred": to_nominal(df, np.expm1(p)),
            "lo": to_nominal(df, np.expm1(lo)) if lo is not None else np.nan,
            "hi": to_nominal(df, np.expm1(hi)) if hi is not None else np.nan,
        }))
    pd.concat(rows).to_csv(config.PRED / f"{name}.csv", index=False)
    if meta is not None:
        (config.PRED / f"{name}.json").write_text(json.dumps(meta, indent=2, default=str))


def run_point(name, make_model, params, sets, cols, group, extra_meta=None):
    """Train a point model under the common protocol and save its predictions (with split-conformal 80% intervals).
    Returns (val predictions, test predictions, final model)."""
    tr, va, te = sets["train"], sets["val"], sets["test"]
    Xtr, ytr = xy(tr, cols)
    Xva, yva = xy(va, cols)
    pva = make_model(**params).fit(Xtr, ytr).predict(Xva)
    q = conformal_q(yva, pva)
    m2 = make_model(**params).fit(*xy(pretest(sets), cols))
    pte = m2.predict(xy(te, cols)[0])
    meta = {"group": group, "interval": "split-conformal (val)", "params": params,
            "n_features": len(cols), "conformal_q_log": q, **(extra_meta or {})}
    save_predictions(name, {"val": (va, pva, pva - q, pva + q), "test": (te, pte, pte - q, pte + q)}, meta)
    return pva, pte, m2


def run_quantile(name, make_model, params, sets, cols, group, cqr=False, extra_meta=None):
    """Quantile regression: separate 10% / 50% / 90% quantile models. Point prediction = 50% quantile,
    interval = [10%, 90%]. With cqr=True the interval is widened (or narrowed) by the CQR score computed on val;
    test intervals come from the train+val refit +/- q."""
    tr, va, te = sets["train"], sets["val"], sets["test"]
    Xtr, ytr = xy(tr, cols)
    Xva, yva = xy(va, cols)
    Xtrva, ytrva = xy(pretest(sets), cols)
    Xte = xy(te, cols)[0]

    def fit_pred(X, y, Xp):
        preds = Parallel(n_jobs=3)(delayed(lambda a: make_model(alpha=a, **params).fit(X, y).predict(Xp))(a)
                                   for a in (ALPHA_LO, 0.5, ALPHA_HI))
        return np.sort(np.vstack(preds), axis=0)          # prevent quantile crossing
    lo_va, md_va, hi_va = fit_pred(Xtr, ytr, Xva)
    lo_te, md_te, hi_te = fit_pred(Xtrva, ytrva, Xte)
    q = 0.0
    if cqr:
        q = cqr_q(yva, lo_va, hi_va)
        lo_va, hi_va, lo_te, hi_te = lo_va - q, hi_va + q, lo_te - q, hi_te + q
    meta = {"group": group, "interval": "CQR (val)" if cqr else "quantile 10-90%", "params": params,
            "n_features": len(cols), "cqr_q_log": q, **(extra_meta or {})}
    save_predictions(name, {"val": (va, md_va, lo_va, hi_va), "test": (te, md_te, lo_te, hi_te)}, meta)
    return (lo_va, md_va, hi_va), (lo_te, md_te, hi_te)
