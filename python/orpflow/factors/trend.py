"""Trend followed through time, one contract or basket against its own past."""

from __future__ import annotations

import numpy as np

from orpflow.factors.market import YEAR, Market, rolling
from orpflow.factors.signals import lagged


def basket(m: Market, member: np.ndarray, days: int = 30) -> np.ndarray:
    """The market: the universe weighted by typical dollar volume, mostly BTC and ETH."""
    size = np.where(member, rolling(m.volume, days, "median"), 0.0)
    total = size.sum(axis=1, keepdims=True)
    return np.divide(size, total, out=np.zeros_like(size), where=total > 0)


def market_trend(m: Market, market: np.ndarray, days: int = 28, least: int = 180) -> np.ndarray:
    """Hold the market after a month that ranks in the top third of its own past, else nothing.

    The rule of Han, Kang and Ryu (2026), long or flat. The history starts with the perpetuals,
    so the first position waits for ``least`` past months.
    """
    held = np.nan_to_num(lagged(market, 1))
    r = np.sum(held * np.nan_to_num(m.returns), axis=1)
    month = rolling(np.log1p(np.where(held.any(axis=1), r, np.nan)), days, "sum")
    out = np.zeros_like(market)
    for d in range(len(month)):
        past = month[: d + 1][np.isfinite(month[: d + 1])]
        if len(past) >= least and np.mean(past <= month[d]) > 2 / 3:
            out[d] = market[d]
    return out


def own_trend(
    m: Market, member: np.ndarray, vol: np.ndarray, size: int, days: int = 28, soft: bool = False
) -> np.ndarray:
    """Long what rose and short what fell over a month, each contract at the same risk.

    Time-series momentum of Moskowitz, Ooi and Pedersen (2012) on the ``size`` most traded.
    ``soft`` takes smaller positions after moves that are small for the contract.
    """
    typical = np.where(member, rolling(m.volume, 30, "median"), np.nan)
    rank = np.argsort(np.argsort(-np.nan_to_num(typical), axis=1, kind="stable"), axis=1)
    use = member & (rank < size) & np.isfinite(vol) & np.isfinite(lagged(m.close, days))
    side = np.sign(m.close / lagged(m.close, days) - 1)
    if soft:
        side = np.tanh(np.log(m.close / lagged(m.close, days)) / (vol * np.sqrt(days / YEAR)))
    each = np.divide(1.0, vol, out=np.zeros_like(vol), where=use & (vol > 0))
    return np.where(use, side, 0.0) * each / np.maximum(use.sum(axis=1, keepdims=True), 1)
