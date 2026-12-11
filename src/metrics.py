"""Unified evaluation metrics. All inputs are revenue in USD (not log)."""
import numpy as np


def rmsle(y_true, y_pred):
    """Root Mean Squared Log Error = sqrt(mean((log1p(pred) - log1p(true))^2))."""
    y_true, y_pred = np.asarray(y_true, float), np.clip(np.asarray(y_pred, float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def within_factor(y_true, y_pred, factor=2.0):
    """Share of predictions within [1/factor, factor] times the actual value (the proposal's "within a factor of 2")."""
    y_true, y_pred = np.asarray(y_true, float), np.clip(np.asarray(y_pred, float), 1e-9, None)
    return float(np.mean(np.abs(np.log(y_pred / y_true)) <= np.log(factor)))


def interval_coverage(y_true, lo, hi):
    """Share of actual values inside [lo, hi]."""
    y_true = np.asarray(y_true, float)
    return float(np.mean((y_true >= np.asarray(lo, float)) & (y_true <= np.asarray(hi, float))))


def interval_width_factor(lo, hi):
    """Median interval width as a ratio, median(hi / lo); e.g. 10 means the upper bound is 10x the lower bound."""
    lo, hi = np.clip(np.asarray(lo, float), 1, None), np.clip(np.asarray(hi, float), 1, None)
    return float(np.exp(np.median(np.log(hi / lo))))


def summarize(y_true, y_pred, lo=None, hi=None):
    out = {"RMSLE": rmsle(y_true, y_pred), "within_2x": within_factor(y_true, y_pred)}
    if lo is not None and hi is not None and not np.all(np.isnan(lo)):
        out["coverage"] = interval_coverage(y_true, lo, hi)
        out["width_x"] = interval_width_factor(lo, hi)
    else:
        out["coverage"] = np.nan
        out["width_x"] = np.nan
    return out


def paired_bootstrap(sq_a, sq_b, n_boot=2000, seed=441):
    """sq_a, sq_b: squared log errors of two models on the same films. Returns RMSLE(b) - RMSLE(a) and the 95%
    percentile interval of that difference over n_boot paired bootstrap resamples of the films."""
    sq_a, sq_b = np.asarray(sq_a, float), np.asarray(sq_b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sq_a), size=(n_boot, len(sq_a)))
    d = np.sqrt(sq_b[idx].mean(1)) - np.sqrt(sq_a[idx].mean(1))
    return (float(np.sqrt(sq_b.mean()) - np.sqrt(sq_a.mean())), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)))


def paired_bootstrap_rate(hits_a, hits_b, n_boot=2000, seed=441):
    """Same as paired_bootstrap, for the difference in a hit rate (e.g. within-2x accuracy)."""
    hits_a, hits_b = np.asarray(hits_a, float), np.asarray(hits_b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(hits_a), size=(n_boot, len(hits_a)))
    d = hits_b[idx].mean(1) - hits_a[idx].mean(1)
    return float(hits_b.mean() - hits_a.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
