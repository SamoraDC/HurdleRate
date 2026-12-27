"""Walk-forward allocation across strategy families, decided each month from past results alone.

Its choices are the families of :mod:`orpflow.factors.trials`. Of a family it holds every
configuration in equal parts, so that no setting is picked, and nobody tells it which family is
good. The families themselves were designed by someone who knew development data, so only what it
earns in the holdout is close to blind.

Three rules were written down before any of them was run:

* :func:`winners`: equal parts of every family that has earned more than Treasury bills so far.
* :func:`largest_gain`: the shares that would have earned the most, within a limit on risk.
* :func:`best_so_far`: all the money in the best single configuration. This is what a naive search
  does, and shows what that costs.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize

from orpflow.config import load_toml
from orpflow.stats import DAYS_PER_YEAR

Rule = Callable[[np.ndarray], np.ndarray]
RULES = load_toml("factors.toml")["allocation"]
# Not choices: mixtures of the others, and single ranks in both directions.
LEFT_ASIDE = ("blend", "single")


def by_family(
    families: dict[str, dict[str, np.ndarray]],
) -> tuple[list[str], np.ndarray]:
    """[day, family] mean of all configurations that exist on the day, NaN before the first."""
    names = [f for f in families if f not in LEFT_ASIDE]
    out = []
    for f in names:
        x = np.column_stack(list(families[f].values()))
        n = np.isfinite(x).sum(axis=1)
        total = np.nansum(x, axis=1)
        out.append(np.divide(total, n, out=np.full(len(x), np.nan), where=n > 0))
    return names, np.column_stack(out)


def winners(past: np.ndarray) -> np.ndarray:
    """Equal parts of everything that has earned something."""
    good = np.nanmean(past, axis=0) > 0
    return good / max(good.sum(), 1)


def best_so_far(past: np.ndarray) -> np.ndarray:
    """Everything in the column with the highest Sharpe ratio."""
    ratio = np.nanmean(past, axis=0) / np.nanstd(past, axis=0, ddof=1)
    out = np.zeros(past.shape[1])
    out[np.argmax(ratio)] = 1.0
    return out


def largest_gain(past: np.ndarray) -> np.ndarray:
    """Shares with the largest past gain among those within the limits.

    None is negative, their sum is at most ``max_share``, and the expected volatility is at most
    ``target_volatility``. Correlations are halved, because they are estimated from few days.
    """
    mean = np.nanmean(past, axis=0) * DAYS_PER_YEAR
    risk = np.nanstd(past, axis=0, ddof=1) * np.sqrt(DAYS_PER_YEAR)
    together = past[np.isfinite(past).all(axis=1)]
    rho = 0.5 * np.corrcoef(together, rowvar=False) + 0.5 * np.eye(len(mean))
    cov = np.atleast_2d(rho) * np.outer(risk, risk)
    most, limit = RULES["max_share"], RULES["target_volatility"] ** 2
    if (mean <= 0).all():
        return np.zeros(len(mean))
    found = minimize(
        lambda w: -w @ mean,
        np.full(len(mean), 1e-3),
        jac=lambda w: -mean,
        bounds=[(0, most)] * len(mean),
        constraints=[
            {"type": "ineq", "fun": lambda w: most - w.sum(), "jac": lambda w: -np.ones(len(w))},
            {"type": "ineq", "fun": lambda w: limit - w @ cov @ w, "jac": lambda w: -2 * cov @ w},
        ],
        method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not found.success:
        raise ValueError(found.message)
    return np.clip(found.x, 0, None)


def follow(
    net: np.ndarray, bills: np.ndarray, days: np.ndarray, rule: Rule, borrow: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Daily net returns of the allocation and [day, column] shares, NaN before its first choice.

    ``net`` has one column for each thing it can hold, NaN before that exists. Money that is not
    placed earns the bills. Shares above the capital cost nothing, because contracts need only
    margin, unless ``borrow`` charges the bills for them. Shares change on the first day of a month.
    They are chosen when the result of that day has not begun and the one of the day before is not
    known yet.
    """
    shares, out = np.zeros_like(net), np.full(len(net), np.nan)
    month = days.astype("datetime64[M]")
    starts = np.flatnonzero(np.concatenate([[True], month[1:] != month[:-1]]))
    held = np.zeros(net.shape[1])
    for a, b in zip(starts, [*starts[1:], len(net)], strict=True):
        past = (net - bills[:, None])[: max(a - 1, 0)]
        ready = np.isfinite(past).sum(axis=0) >= RULES["history_days"]
        if not ready.any():
            continue
        w = np.zeros(net.shape[1])
        w[ready] = rule(past[:, ready])
        shares[a:b] = w
        idle = 1 - w.sum() if borrow else max(1 - w.sum(), 0)
        out[a:b] = np.nan_to_num(net[a:b]) @ w + idle * bills[a:b]
        out[a] -= RULES["switching_cost"] * np.abs(w - held).sum()
        held = w
    return out, shares
