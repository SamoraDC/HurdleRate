"""The registered signals. Higher always means "expected to earn more".

Definitions and signs were taken from published work whose data end before the holdout, and fixed
before any of them was run here. The references are in ``docs/factors.md``.
"""

from __future__ import annotations

import numpy as np

from orpflow.factors.market import Market, rolling
from orpflow.factors.portfolio import scores

WEEK = 7
MONTH = 30


def lagged(x: np.ndarray, days: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    out[days:] = x[:-days]
    return out


def momentum(m: Market) -> np.ndarray:
    """Return of the last three weeks, without a skip (Liu, Tsyvinski and Wu, 2022)."""
    return m.close / lagged(m.close, 21) - 1


def near_high(m: Market, days: int = 28) -> np.ndarray:
    """Distance to the highest price of the last four weeks (Ficura, 2023)."""
    return np.log(m.close / rolling(m.high, days, "max"))


def stochastic(m: Market, days: int = 14) -> np.ndarray:
    low, high = rolling(m.low, days, "min"), rolling(m.high, days, "max")
    return (m.close - low) / (high - low)


def relative_strength(m: Market, days: int = 14) -> np.ndarray:
    r = m.returns
    up = rolling(np.where(np.isfinite(r), np.maximum(r, 0), np.nan), days, "mean")
    down = rolling(np.where(np.isfinite(r), np.maximum(-r, 0), np.nan), days, "mean")
    return up / (up + down)


def channel_index(m: Market, days: int = 20) -> np.ndarray:
    typical = (m.high + m.low + m.close) / 3
    mean = rolling(typical, days, "mean")
    past = [typical] + [lagged(typical, k) for k in range(1, days)]
    spread = np.mean([np.abs(p - mean) for p in past], axis=0)
    return (typical - mean) / (0.015 * spread)


def technical(m: Market, member: np.ndarray) -> np.ndarray:
    """Mean rank of the four best single inputs of the CTREND factor (Fieberg et al., 2025).

    Stochastic oscillator, commodity channel index, relative strength, and price to its 20-day
    mean. The factor itself mixes 28 inputs with an elastic net and does about as well as these.
    """
    inputs = (
        stochastic(m),
        channel_index(m),
        relative_strength(m),
        m.close / rolling(m.close, 20, "mean"),
    )
    return np.mean([scores(x, member) for x in inputs], axis=0)


def carry(m: Market) -> np.ndarray:
    """Low funding over the last week: the holder of the contract is paid, or pays least."""
    return -rolling(m.funding, WEEK, "sum")


def low_volatility(m: Market) -> np.ndarray:
    """Low realized variance over four weeks, from hourly returns (Lee and Wang, 2024)."""
    return -rolling(m.rv, 28, "mean")


def low_max(m: Market) -> np.ndarray:
    """No lottery-like day in the last week (Grobys and Junttila, 2021)."""
    return -rolling(m.returns, WEEK, "max")


def taker_flow(m: Market) -> np.ndarray:
    """Week's buying over selling by takers, in units of its usual daily variation."""
    sell = m.volume - m.taker_buy
    with np.errstate(divide="ignore", invalid="ignore"):
        week = np.log(rolling(m.taker_buy, WEEK, "sum") / rolling(sell, WEEK, "sum"))
        daily = np.log(m.taker_buy / sell)
        return week / rolling(np.where(np.isfinite(daily), daily, np.nan), MONTH, "std")


def quiet_reversal(m: Market, member: np.ndarray) -> np.ndarray:
    """Yesterday's losers among the third of the coins with the least unusual volume."""
    shock = np.log(m.volume) - np.log(lagged(rolling(m.volume, MONTH, "mean"), 1))
    quiet = scores(shock, member) < -1 / 3
    return np.where(quiet, -m.returns, np.nan)
