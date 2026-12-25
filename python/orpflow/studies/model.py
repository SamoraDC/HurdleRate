"""Fitting and evaluating the linear forecast.

Ridge regression of the forward mid return (bps) on standardized, clipped features. All
evaluation is walk-forward: a day is only ever predicted by a model fitted on earlier days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from orpflow.studies.dataset import FEATURES, LATENCY_MS, Panel

CLIP = 4.0
RIDGE = 1e-3
MIN_TRAIN_DAYS = 5
TARGET_CLIP_SD = 8.0


@dataclass(frozen=True)
class Fit:
    scale: np.ndarray
    coef: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.clip(x / self.scale, -CLIP, CLIP) @ self.coef

    def to_json(self, symbol: str, horizon_s: int) -> dict:
        """The model file read by the Rust engine."""
        return {
            "symbol": symbol,
            "horizon_ms": horizon_s * 1000,
            "features": list(FEATURES),
            "scale": [float(v) for v in self.scale],
            "coef": [float(v) for v in self.coef],
            "clip": CLIP,
        }


def expanding_fits(p: Panel, horizon_s: int, latency_ms: int = LATENCY_MS) -> dict[int, Fit]:
    """The model available at the start of each day, fitted on all earlier days.

    Key ``k`` is the model for day ``k``; key ``len(p.days)`` is the one fitted on the whole
    panel. Scales and outlier limits come from the first training days and stay fixed, so
    each day enters the normal equations once.
    """
    r = p.returns[latency_ms, horizon_s].astype(float)
    first = np.concatenate(p.rows[:MIN_TRAIN_DAYS])
    scale = p.x[first].std(axis=0, dtype=float)
    if not np.all(scale > 0):
        dead = [FEATURES[i] for i in np.flatnonzero(~(scale > 0))]
        raise ValueError(f"features do not vary in the first training days: {dead}")
    limit = TARGET_CLIP_SD * np.nanstd(r[first])
    n = p.x.shape[1]
    gram, moment, fits = np.zeros((n, n)), np.zeros(n), {}
    for k in range(len(p.days) + 1):
        if k >= MIN_TRAIN_DAYS:
            ridge = RIDGE * np.trace(gram) / n * np.eye(n)
            fits[k] = Fit(scale, np.linalg.solve(gram + ridge, moment))
        if k < len(p.days):
            i = p.rows[k][np.isfinite(r[p.rows[k]])]
            z = np.clip(p.x[i] / scale, -CLIP, CLIP)
            gram += z.T @ z
            moment += z.T @ np.clip(r[i], -limit, limit)
    return fits


def walk_forward(p: Panel, fits: dict[int, Fit]) -> np.ndarray:
    """Out-of-sample forecast for every row; NaN for the initial training days."""
    out = np.full(len(p.x), np.nan)
    for k in range(MIN_TRAIN_DAYS, len(p.days)):
        out[p.rows[k]] = fits[k].predict(p.x[p.rows[k]])
    return out


def daily_ic(p: Panel, forecast: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Correlation between forecast and outcome, one value per day."""
    ok = np.isfinite(forecast) & np.isfinite(r)
    days = [i[ok[i]] for i in p.rows]
    return np.array([np.corrcoef(forecast[i], r[i])[0, 1] for i in days if len(i) > 100])
