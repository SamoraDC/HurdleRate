"""From a signal to market-neutral target weights."""

from __future__ import annotations

import numpy as np

from orpflow.factors.market import YEAR, Market, rolling


def scores(signal: np.ndarray, member: np.ndarray) -> np.ndarray:
    """Cross-sectional ranks spread evenly over [-1, 1], NaN outside the universe.

    An infinite signal counts as unknown.
    """
    x = np.where(member & np.isfinite(signal), signal, np.nan)
    n = np.isfinite(x).sum(axis=1, keepdims=True)
    order = np.argsort(x, axis=1, kind="stable")  # NaN sorts last
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(x.shape[1])[None, :].repeat(len(x), 0), axis=1)
    # Equal signals share their average rank, or the order of the columns would be a signal.
    out = rank.astype(float)
    for d in np.flatnonzero(n[:, 0] > 1):
        row = x[d]
        values, inverse, count = np.unique(
            row[np.isfinite(row)], return_inverse=True, return_counts=True
        )
        if len(values) < n[d, 0]:
            top = np.cumsum(count)
            out[d, np.isfinite(row)] = (top - (count + 1) / 2)[inverse]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = 2 * out / (n - 1) - 1
    return np.where(np.isfinite(x) & (n > 1), out, np.nan)


def market_return(m: Market, member: np.ndarray) -> np.ndarray:
    """Equal-weighted return of yesterday's universe."""
    r = np.where(np.roll(member, 1, axis=0), m.returns, np.nan)
    r[0] = np.nan
    n = np.isfinite(r).sum(axis=1)
    return np.divide(np.nansum(r, axis=1), n, out=np.zeros(len(r)), where=n > 0)


def betas(m: Market, member: np.ndarray, days: int = 60, least: int = 30) -> np.ndarray:
    """Slope of each contract on the market, pulled halfway to one because it is noisy."""
    r = m.returns
    f = np.where(np.isfinite(r), market_return(m, member)[:, None], np.nan)
    rm, fm = rolling(r, days, "mean", least), rolling(f, days, "mean", least)
    cov = rolling(r * f, days, "mean", least) - rm * fm
    var = rolling(f * f, days, "mean", least) - fm**2
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = cov / var
    return 0.5 + 0.5 * np.clip(slope, -1, 3)


def neutral(raw: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Remove the net dollar and market exposure of each day's weights, then set gross to one.

    The correction is spread over the contracts in proportion to the size of their weight, so
    that a contract without a view stays at zero.
    """
    out = np.zeros_like(raw)
    for d in range(len(raw)):
        held = np.isfinite(raw[d]) & np.isfinite(beta[d]) & (raw[d] != 0)
        if held.sum() < 10:
            continue
        w, x = raw[d, held], np.stack([np.ones(held.sum()), beta[d, held]])
        size = np.abs(w)
        w = w - size * (np.linalg.lstsq((x * size) @ x.T, x @ w, rcond=None)[0] @ x)
        out[d, held] = w / np.abs(w).sum()
    return out


def smooth(weights: np.ndarray, days: int) -> np.ndarray:
    """Hold the average of the last ``days`` target books: one tranche is renewed each day."""
    c = np.cumsum(weights, axis=0)
    c[days:] = c[days:] - c[:-days]
    return c / days


def to_risk(
    m: Market, weights: np.ndarray, target: float, days: int = 60, max_gross: float = 2.0
) -> np.ndarray:
    """Scale each day's book to a yearly volatility, judged by its last ``days`` of returns.

    The estimate prices the current weights on past returns. It is floored at half of the
    volatility the book would have if its contracts were independent, and leverage is capped.
    """
    r = np.nan_to_num(m.returns)
    vol = np.nan_to_num(rolling(m.returns, days, "std", least=20))
    out = np.zeros_like(weights)
    for d in range(days, len(weights)):
        w = weights[d]
        gross = np.abs(w).sum()
        if gross == 0:
            continue
        past = r[d - days + 1 : d + 1] @ w
        alone = np.sqrt(np.sum((w * vol[d]) ** 2))
        risk = max(np.sqrt(np.mean(past**2)), 0.5 * alone) * np.sqrt(YEAR)
        out[d] = w * min(target / risk, max_gross / gross) if risk > 0 else 0.0
    return out
