"""The factor model: what each exposure earned, and how much to trust it.

Every day the returns of the universe are regressed on the exposures of all factors at once, as
in a commercial risk model. The slope of a factor is the return of a portfolio that has that
exposure, none of the others, and no market exposure. The history of those slopes says how much
of each factor to hold. Only slopes that were already known are used.
"""

from __future__ import annotations

import numpy as np

from orpflow.factors.market import YEAR, Market

KNOWN_AFTER = 2  # a position chosen after day d is opened on d + 1 and valued on d + 2


def holding_return(m: Market) -> np.ndarray:
    """What a position chosen at the end of day d earns in its first day, funding included."""
    out = np.full(m.px.shape, np.nan)
    entry, leave = m.px[1:-1], m.px[2:]
    with np.errstate(invalid="ignore", divide="ignore"):
        out[:-2] = (leave - m.carry_cost[1:-1]) / entry - 1
    out[:-2][~m.alive[1:-1]] = np.nan
    return out


def factor_returns(
    exposures: np.ndarray, m: Market, member: np.ndarray, vol: np.ndarray, beta: np.ndarray
) -> np.ndarray:
    """[day, factor] slopes. ``exposures`` is [day, contract, factor]; a gap means no view.

    Returns are divided by each contract's own daily volatility, so that small coins do not
    decide the result. The market and a constant are always in the regression.
    """
    n_days, _, k = exposures.shape
    out = np.full((n_days, k), np.nan)
    y = holding_return(m)
    sigma = vol / np.sqrt(YEAR)
    for d in range(n_days):
        use = member[d] & np.isfinite(y[d]) & np.isfinite(sigma[d]) & np.isfinite(beta[d])
        if use.sum() < max(30, 2 * k):
            continue
        s = sigma[d, use]
        x = np.column_stack([np.nan_to_num(exposures[d, use]), 1 / s, beta[d, use] / s])
        out[d] = np.linalg.lstsq(x, y[d, use] / s, rcond=None)[0][:k]
    return out


def walk_forward(slopes: np.ndarray, least: int = 180) -> np.ndarray:
    """[day, factor] weights from the slopes known at the end of each day.

    The weights that would have been best for the past, with correlations halved because they
    are estimated from few days. Zero until ``least`` days are known.
    """
    out = np.zeros_like(slopes)
    known = np.isfinite(slopes).all(axis=1)
    for d in range(KNOWN_AFTER, len(slopes)):
        past = slopes[: d - KNOWN_AFTER + 1][known[: d - KNOWN_AFTER + 1]]
        if len(past) < least:
            continue
        cov = np.cov(past, rowvar=False)
        cov = 0.5 * cov + 0.5 * np.diag(np.diag(cov))
        w = np.linalg.solve(cov, past.mean(axis=0))
        out[d] = w / np.abs(w).sum()
    return out


def combine(exposures: np.ndarray, weights: np.ndarray, least: float = 0.5) -> np.ndarray:
    """Weighted sum of the exposures, for contracts where at least half of them are known."""
    known = np.isfinite(exposures)
    total = np.einsum("dnk,dk->dn", np.nan_to_num(exposures), weights)
    return np.where(known.mean(axis=2) >= least, total, np.nan)
