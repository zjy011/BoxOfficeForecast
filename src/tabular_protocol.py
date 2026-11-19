"""Tabular-model temporal fitting and calibration; shared legacy helpers stay unchanged.

The supplied feature tables and selected columns are treated as fixed external inputs.
Tune within eligible train rows, calibrate on eligible val rows, never refit after
calibration. All labels must have matured before the boundary where they are used.
Temporal dependence and upstream feature selection preclude an unconditional
finite-sample coverage claim for future films.
"""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config
from .features import TARGET
from .models import ALPHA_HI, ALPHA_LO, save_predictions, to_nominal, xy
from .models import cv_search as _shared_cv_search


def cv_search(make_model, *args, **kwargs):
    """Keep the shared search algorithm, but log dispatched fits for tabular training runs."""
    def logged_factory(**params):
        print(f"CV fit started [{make_model.__name__}]: {params}", flush=True)
        return make_model(**params)
    return _shared_cv_search(logged_factory, *args, **kwargs)


def _eligible(frame, cutoff, lag_days):
    dates = pd.to_datetime(frame.release_date)
    return (dates < cutoff) & (dates + pd.Timedelta(days=lag_days) <= cutoff)


def partitions(sets, lag_days=None, *, calibration_start=None):
    lag = config.RUN_COMPLETE_DAYS if lag_days is None else lag_days
    if lag < 0:
        raise ValueError("Label lag must be nonnegative")
    ids = []
    for name in ("train", "val", "test"):
        d = sets[name]
        if d.empty or d.release_date.isna().any() or not d.release_date.is_monotonic_increasing:
            raise ValueError(f"{name} must be nonempty, sorted and have valid dates")
        ids.extend(d.tmdb_id.tolist())
    if len(ids) != len(set(ids)):
        raise ValueError("Movie IDs must be unique across supplied splits")
    if sets['train'].release_date.max() > sets['val'].release_date.min():
        raise ValueError("train and val have interleaved dates")
    if sets['val'].release_date.max() > sets['test'].release_date.min():
        raise ValueError("val and test have interleaved dates")
    fit_cutoff = sets["val"].release_date.min()
    test_cutoff = sets["test"].release_date.min()
    dev = sets["train"].loc[_eligible(sets["train"], fit_cutoff, lag)].reset_index(drop=True)
    cal_mask = _eligible(sets["val"], test_cutoff, lag)
    if calibration_start is not None:
        cal_mask &= sets["val"].release_date >= calibration_start
    cal = sets["val"].loc[cal_mask].reset_index(drop=True)
    if dev.empty or cal.empty:
        raise ValueError("No eligible development/calibration rows after the label embargo")
    return dev, cal, fit_cutoff, test_cutoff, lag


def development(sets):
    return partitions(sets)[0]


def date_folds(frame, window, n_folds=None, lag_days=None):
    """Row-count-sized windows snapped to complete dates, with purged training labels."""
    n_folds = config.N_FOLDS if n_folds is None else n_folds
    lag = config.RUN_COMPLETE_DAYS if lag_days is None else lag_days
    if window < 1 or n_folds < 1 or lag < 0 or len(frame) <= n_folds * window:
        raise ValueError("Insufficient development rows or invalid fold settings")
    dates = pd.to_datetime(frame.release_date).reset_index(drop=True)
    if dates.isna().any() or not dates.is_monotonic_increasing:
        raise ValueError("CV dates must be sorted and valid")
    starts = [dates.iloc[len(frame) - k * window] for k in range(n_folds, 0, -1)]
    if len(set(starts)) != n_folds:
        raise ValueError("Too few distinct dates for separate CV windows")
    folds = []
    for i, start in enumerate(starts):
        stop = starts[i + 1] if i + 1 < len(starts) else None
        valid = (dates >= start) & ((dates < stop) if stop is not None else True)
        train = (dates < start) & (dates + pd.Timedelta(days=lag) <= start)
        tr, va = np.flatnonzero(train), np.flatnonzero(valid)
        if not len(tr) or not len(va):
            raise ValueError("Empty training/validation fold after label embargo")
        folds.append((tr, va))
    return folds


def folds_for(sets):
    return date_folds(development(sets), len(sets["val"]))


def fold_description(sets):
    dev = development(sets)
    return pd.DataFrame([
        {"fold": k, "n_train": len(tr), "train_end": dev.release_date.iloc[tr].max().date(),
         "n_valid": len(va), "valid_start": dev.release_date.iloc[va].min().date(),
         "valid_end": dev.release_date.iloc[va].max().date()}
        for k, (tr, va) in enumerate(folds_for(sets), 1)])


def score_quantile(scores, coverage=ALPHA_HI - ALPHA_LO):
    scores = np.asarray(scores, float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or not 0 < coverage < 1:
        raise ValueError("Finite nonempty scores and coverage in (0,1) are required")
    k = int(np.ceil((len(scores) + 1) * coverage))
    if k > len(scores):
        raise ValueError("Calibration sample too small for a finite corrected quantile")
    return float(np.sort(scores)[k - 1])


def _metadata(sets, cols, params, group, extra_meta=None, *, calibration_start=None):
    dev, cal, cutoff, test_cutoff, lag = partitions(sets, calibration_start=calibration_start)
    return {"group": group, "params": params, "n_features": len(cols),
            "protocol": "temporal_split_conformal_v1",
            "n_fit": len(dev), "n_calibration": len(cal), "label_lag_days": lag,
            "fit_cutoff": str(cutoff.date()), "calibration_label_cutoff": str(test_cutoff.date()),
            "model_refitted_after_calibration": False,
            "calibration_excluded_from_model_tuning": True,
            "upstream_features": "fixed supplied feature tables/selection; not rebuilt within folds",
            "coverage_claim": "nominal target; temporal exchangeability is not guaranteed",
            **(extra_meta or {})}


def _save_scores(name, cal, scores):
    config.ANALYSIS.mkdir(parents=True, exist_ok=True)
    cal[["tmdb_id", "release_date"]].assign(score_log=scores).to_csv(
        config.ANALYSIS / f"calibration_{name}.csv", index=False)


def run_point(name, make_model, params, sets, cols, group, extra_meta=None, *, calibration_start=None):
    dev, cal, _, _, _ = partitions(sets, calibration_start=calibration_start)
    model = make_model(**params).fit(*xy(dev, cols))
    # The exact fitted object below is used for calibration AND every output prediction.
    pcal = model.predict(xy(cal, cols)[0])
    scores = np.abs(cal[TARGET].to_numpy() - pcal)
    q = score_quantile(scores)
    _save_scores(name, cal, scores)
    parts = {}
    for split in ("val", "test"):
        frame = sets[split]
        pred = model.predict(xy(frame, cols)[0])
        parts[split] = (frame, pred, pred - q, pred + q)
    meta = _metadata(sets, cols, params, group, extra_meta, calibration_start=calibration_start)
    meta.update(interval="split-conformal (val)", conformal_q_log=q)
    save_predictions(name, parts, meta)
    return parts["val"][1], parts["test"][1], model


def run_quantile(name, make_model, params, sets, cols, group, extra_meta=None, *, calibration_start=None):
    dev, cal, _, _, _ = partitions(sets, calibration_start=calibration_start)
    X, y = xy(dev, cols)
    models = Parallel(n_jobs=min(3, config.N_JOBS))(
        delayed(lambda a: make_model(alpha=a, **params).fit(X, y))(a)
        for a in (ALPHA_LO, 0.5, ALPHA_HI))

    def predict(frame):
        return np.sort(np.vstack([m.predict(xy(frame, cols)[0]) for m in models]), axis=0)

    lo, _, hi = predict(cal)
    # Nonnegative CQR: widen if necessary, never shrink/cross an already broad interval.
    scores = np.maximum.reduce([lo - cal[TARGET].to_numpy(), cal[TARGET].to_numpy() - hi,
                                np.zeros(len(cal))])
    q = score_quantile(scores)
    _save_scores(name, cal, scores)
    parts, raw, result = {}, [], []
    for split in ("val", "test"):
        frame = sets[split]
        lo, md, hi = predict(frame)
        parts[split] = (frame, md, lo - q, hi + q)
        result.append((lo - q, md, hi + q))
        raw.append(pd.DataFrame({"split": split, "tmdb_id": frame.tmdb_id,
                                 "raw_lo": to_nominal(frame, np.expm1(lo)),
                                 "raw_hi": to_nominal(frame, np.expm1(hi))}))
    pd.concat(raw).to_csv(config.ANALYSIS / f"raw_intervals_{name}.csv", index=False)
    meta = _metadata(sets, cols, params, group, extra_meta, calibration_start=calibration_start)
    meta.update(interval="CQR (val)", cqr_q_log=q, cqr_nonnegative_scores=True)
    save_predictions(name, parts, meta)
    return tuple(result)


def write_protocol_audit(sets):
    dev, cal, cutoff, test_cutoff, lag = partitions(sets)
    pairs = [("fit->calibration", dev, sets["val"]), ("calibration->test", cal, sets["test"])]
    pairs += [(f"CV fold {k}", dev.iloc[tr], dev.iloc[va])
              for k, (tr, va) in enumerate(folds_for(sets), 1)]
    rows = []
    for name, source, target in pairs:
        boundary = target.release_date.min()
        rows.append({"boundary": name, "n_source": len(source), "n_target": len(target),
                     "source_end": source.release_date.max(), "target_start": boundary,
                     "same_day_or_future_source": int((source.release_date >= boundary).sum()),
                     "immature_source_labels": int((source.release_date + pd.Timedelta(days=lag) > boundary).sum())})
    audit = pd.DataFrame(rows)
    if audit[["same_day_or_future_source", "immature_source_labels"]].to_numpy().any():
        raise ValueError("Temporal audit failed")
    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    audit.to_csv(config.OUTPUTS / "time_audit.csv", index=False)
    membership = []
    for split, eligible_ids, role in (("train", set(dev.tmdb_id), "development"),
                                       ("val", set(cal.tmdb_id), "calibration")):
        frame = sets[split][["tmdb_id", "release_date"]].copy()
        frame["input_split"] = split
        frame["role"] = np.where(frame.tmdb_id.isin(eligible_ids), role, "purged_label_unavailable")
        membership.append(frame)
    pd.concat(membership).to_csv(config.OUTPUTS / "split_membership.csv", index=False)
    summary = {"fit_cutoff": str(cutoff.date()), "test_cutoff": str(test_cutoff.date()),
               "n_development": len(dev), "n_calibration": len(cal), "label_lag_days": lag,
               "n_purged_train": len(sets['train']) - len(dev),
               "n_purged_calibration": len(sets['val']) - len(cal),
               "no_refit_after_calibration": True}
    (config.OUTPUTS / "protocol.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
