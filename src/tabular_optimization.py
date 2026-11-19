"""Tabular-model recent calibration holdout and calendar-based development CV.

All dates/settings are fixed before scoring test data. Original feature files and
other stages remain untouched. The v1 protocol supplies frozen-model calibration.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import VotingRegressor

from . import config
from .tabular_protocol import partitions

PROTOCOL = "recent_holdout_temporal_cv_v2"
CALIBRATION_MONTHS = 24
CV_MONTHS = 24
N_FOLDS = 3


def recent_sets(original, calibration_months=CALIBRATION_MONTHS):
    if calibration_months < 1:
        raise ValueError("Calibration duration must be positive")
    if original['test'].empty:
        raise ValueError("A nonempty test date range is required")
    test_start = original['test'].release_date.min()
    start = test_start - pd.Timedelta(days=config.RUN_COMPLETE_DAYS) - pd.DateOffset(months=calibration_months)
    pool = pd.concat([original['train'], original['val']], ignore_index=True)
    pool = pool.sort_values(['release_date', 'tmdb_id']).reset_index(drop=True)
    result = {'train': pool[pool.release_date < start].reset_index(drop=True),
              'val': pool[pool.release_date >= start].reset_index(drop=True),
              'test': original['test'].copy().reset_index(drop=True)}
    partitions(result)  # Check IDs, ordering, maturity and nonempty fit/calibration sets.
    return result


def calendar_folds(dev, months=CV_MONTHS, n_folds=N_FOLDS):
    if months < 1 or n_folds < 1 or dev.empty:
        raise ValueError("Positive CV settings and nonempty development data required")
    dates = dev.release_date
    if dates.isna().any() or not dates.is_monotonic_increasing:
        raise ValueError("Development dates must be valid and sorted")
    end = dates.max() + pd.Timedelta(days=1)
    boundaries = [end - pd.DateOffset(months=months * k) for k in range(n_folds, -1, -1)]
    folds = []
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        tr = np.flatnonzero((dates < start) &
                            (dates + pd.Timedelta(days=config.RUN_COMPLETE_DAYS) <= start))
        va = np.flatnonzero((dates >= start) & (dates < stop))
        if not len(tr) or not len(va):
            raise ValueError("Insufficient history for calendar CV")
        folds.append((tr, va))
    return folds


def describe_folds(dev, folds):
    return pd.DataFrame([{'fold': k, 'n_train': len(tr), 'n_valid': len(va),
                          'train_end': dev.release_date.iloc[tr].max(),
                          'valid_start': dev.release_date.iloc[va].min(),
                          'valid_end': dev.release_date.iloc[va].max()}
                         for k, (tr, va) in enumerate(folds, 1)])


def blend_weights(predictions, y, step=0.25):
    """Select nonnegative log-space ensemble weights using development OOF values only."""
    names = list(predictions)
    if len(names) != 3 or not 0 < step <= 1 or not np.isclose(round(1 / step) * step, 1):
        raise ValueError("Three models and a simplex step dividing one are required")
    P = np.column_stack([predictions[n] for n in names])
    if not len(y) or len(P) != len(y) or not np.isfinite(P).all() or not np.isfinite(y).all():
        raise ValueError("Finite aligned OOF predictions and labels required")
    divisions = int(round(1 / step))
    rows = []
    for i in range(divisions + 1):
        for j in range(divisions + 1 - i):
            w = np.array([i, j, divisions - i - j]) / divisions
            rows.append({**dict(zip(names, w)), 'cv_RMSLE': float(np.sqrt(np.mean((P @ w - y) ** 2)))})
    table = pd.DataFrame(rows).sort_values('cv_RMSLE', kind='stable').reset_index(drop=True)
    best = {n: float(table.iloc[0][n]) for n in names}
    return best, table


def pinball_loss(y, prediction, alpha):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    if (not 0 < alpha < 1 or y.ndim != 1 or y.shape != prediction.shape or not len(y)
            or not np.isfinite(y).all() or not np.isfinite(prediction).all()):
        raise ValueError("Aligned finite values and alpha in (0,1) required")
    residual = y - prediction
    return float(np.mean(np.maximum(alpha * residual, (alpha - 1) * residual)))


def voting_factory(factories, params, weights):
    def make():
        names = [n for n in factories if weights[n] > 0]
        return VotingRegressor([(n, factories[n](**params[n])) for n in names],
                               weights=[weights[n] for n in names], n_jobs=1)
    return make


def write_audit(sets, dev, cal, folds):
    pairs = [('fit->calibration', dev, sets['val']), ('calibration->test', cal, sets['test'])]
    pairs += [(f'CV fold {i}', dev.iloc[tr], dev.iloc[va]) for i, (tr, va) in enumerate(folds, 1)]
    rows = []
    for name, source, target in pairs:
        start = target.release_date.min()
        rows.append({'boundary': name, 'n_source': len(source), 'n_target': len(target),
                     'source_end': source.release_date.max(), 'target_start': start,
                     'same_day_or_future_source': int((source.release_date >= start).sum()),
                     'immature_source_labels': int((source.release_date + pd.Timedelta(days=config.RUN_COMPLETE_DAYS) > start).sum())})
    table = pd.DataFrame(rows)
    if table[['same_day_or_future_source', 'immature_source_labels']].to_numpy().any():
        raise ValueError("Temporal audit failed")
    table.to_csv(config.OUTPUTS / 'time_audit.csv', index=False)
    describe_folds(dev, folds).to_csv(config.OUTPUTS / 'cv_folds.csv', index=False)
    roles = []
    for split, source, ids, role in [('train', sets['train'], set(dev.tmdb_id), 'development'),
                                      ('val', sets['val'], set(cal.tmdb_id), 'calibration')]:
        frame = source[['tmdb_id', 'release_date']].copy()
        frame['internal_split'] = split
        frame['role'] = np.where(frame.tmdb_id.isin(ids), role, 'purged_label_unavailable')
        roles.append(frame)
    pd.concat(roles).to_csv(config.OUTPUTS / 'split_membership.csv', index=False)
    info = {'protocol': PROTOCOL, 'calibration_months': CALIBRATION_MONTHS, 'cv_months': CV_MONTHS,
            'n_development': len(dev), 'n_calibration': len(cal),
            'fit_cutoff': str(sets['val'].release_date.min().date()),
            'test_cutoff': str(sets['test'].release_date.min().date()),
            'label_lag_days': config.RUN_COMPLETE_DAYS, 'no_refit_after_calibration': True,
            'val_output': 'reserved holdout only, including uncalibrated embargo tail; no fit rows'}
    (config.OUTPUTS / 'protocol.json').write_text(json.dumps(info, indent=2) + '\n')
    return info
