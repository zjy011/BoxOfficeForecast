"""Helpers for the Stage 3 tabular models: log-space ensemble weights, pinball loss and the weighted ensemble."""
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingRegressor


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
