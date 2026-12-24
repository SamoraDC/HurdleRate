"""The usual figures about a series of daily returns.

``net`` holds daily returns as fractions of a constant capital, after all costs. ``bills`` is what
Treasury bills paid on the same days. Returns are added up and not compounded, because the
capital is constant: gains are withdrawn and losses refilled.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, norm, skew

from orpflow.snooping import drawn
from orpflow.stats import DAYS_PER_YEAR, mean_test, probabilistic_sharpe, sharpe


def under_water(net: np.ndarray) -> np.ndarray:
    """Distance of the sum of returns from its highest point so far, zero or negative."""
    total = np.cumsum(net)
    return total - np.maximum.accumulate(np.maximum(total, 0.0))


def longest_wait(net: np.ndarray) -> int:
    """Most days in a row below an earlier high."""
    longest = run = 0
    for below in under_water(net) < 0:
        run = run + 1 if below else 0
        longest = max(longest, run)
    return longest


def days_needed(excess: np.ndarray, confidence: float = 0.95) -> float:
    """Days of the same quality after which the Sharpe ratio is above zero with ``confidence``.

    Minimum track record length of Bailey and Lopez de Prado (2012).
    """
    x = np.asarray(excess, float)
    sr = x.mean() / x.std(ddof=1)
    if sr <= 0:
        return float("inf")
    shape = 1 - skew(x) * sr + (kurtosis(x, fisher=False) - 1) / 4 * sr**2
    return float(1 + shape * (norm.ppf(confidence) / sr) ** 2)


def figures(net: np.ndarray, bills: np.ndarray, days: np.ndarray) -> dict[str, float]:
    """Return, risk and shape of a series. Yearly figures are per 365 days."""
    net, excess = np.asarray(net, float), np.asarray(net, float) - bills
    year = DAYS_PER_YEAR
    month = days.astype("datetime64[M]")
    months = np.array([net[month == k].sum() for k in np.unique(month)])
    fall = float(-under_water(net).min())
    below = float(np.sqrt(np.mean(np.minimum(excess, 0) ** 2)))
    tail = np.sort(net)[: max(int(np.ceil(0.05 * len(net))), 1)]
    losses = float(-net[net < 0].sum())
    t = mean_test(excess)
    return {
        "days": len(net),
        "return": float(net.mean() * year),
        "excess": float(excess.mean() * year),
        "excess_lo": t.lo * year,
        "excess_hi": t.hi * year,
        "t": t.t,
        "volatility": float(net.std(ddof=1) * np.sqrt(year)),
        "sharpe": sharpe(excess),
        "sharpe_net": sharpe(net),
        "sortino": float(excess.mean() / below * np.sqrt(year)) if below > 0 else 0.0,
        "calmar": float(net.mean() * year / fall) if fall > 0 else float("inf"),
        "max_drawdown": fall,
        "longest_wait": longest_wait(net),
        "worst_day": float(net.min()),
        "best_day": float(net.max()),
        "worst_month": float(months.min()),
        "best_month": float(months.max()),
        "months_up": float(np.mean(months > 0)),
        "days_up": float(np.mean(net > 0)),
        "profit_factor": float(net[net > 0].sum() / losses) if losses > 0 else float("inf"),
        "var_95": float(-tail[-1]),
        "cvar_95": float(-tail.mean()),
        "skew": float(skew(net)),
        "kurtosis": float(kurtosis(net, fisher=False)),
        "above_zero": probabilistic_sharpe(excess),
        "days_needed": days_needed(excess),
    }


def next_year(
    net: np.ndarray, less: float = 0.0, draws: int = 5000, block: float = 20, seed: int = 0
) -> dict[str, float]:
    """What a year like the days in ``net`` may bring, as fractions of the capital.

    Two things are uncertain: which days come, and whether the mean of the sample was luck. So
    each draw first resamples the past, and then takes a year from that. ``less`` lowers every
    year's gain by a fixed amount.
    """
    rng = np.random.default_rng(seed)
    past = drawn(len(net), len(net), draws, block, rng)
    days = np.take_along_axis(past, drawn(len(net), DAYS_PER_YEAR, draws, block, rng), axis=1)
    path = np.cumsum(net[days] - less / DAYS_PER_YEAR, axis=1)
    fall = (np.maximum.accumulate(np.maximum(path, 0), axis=1) - path).max(axis=1)
    low, middle, high = np.quantile(path[:, -1], [0.05, 0.5, 0.95])
    return {
        "low": float(low),
        "middle": float(middle),
        "high": float(high),
        "loses": float(np.mean(path[:, -1] < 0)),
        "fall": float(np.median(fall)),
        "bad_fall": float(np.quantile(fall, 0.95)),
    }
