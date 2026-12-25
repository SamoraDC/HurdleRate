"""Cash and carry: own the coin, sell its perpetual, and collect the funding.

The price of the coin cancels out, so what remains is the funding that buyers of the perpetual
pay, minus the cost of four trades, minus what the money would have earned in Treasury bills.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np

from orpflow.factors.market import YEAR, Market, rolling
from orpflow.factors.panel import spot_pair
from orpflow.factors.simulate import Book, Costs, simulate


@dataclass(frozen=True)
class CarryRule:
    enter: float  # yearly funding, over the last ``days``, above which the trade is opened
    leave: float  # and below which it is closed
    slots: int  # coins held at the same time, each with the same share of the capital
    margin: float  # cash kept behind the short, as a share of its size
    days: int = 7
    band: float = 0.25  # the two legs are resized when they have moved this far


def aligned_spot(perp: Market, spot: Market) -> Market:
    """The spot market with one column for each perpetual, empty where there is no pair."""
    first = {name: j for j, name in enumerate(spot.names)}
    symbols = [n.split(".")[0] for n in spot.names]
    rows = {
        f.name: getattr(spot, f.name) for f in fields(Market) if f.name not in ("days", "names")
    }
    out = {k: np.zeros(perp.px.shape, v.dtype) for k, v in rows.items()}
    for k, v in out.items():
        if k not in ("alive", "px_volume", "carry_cost"):
            v.fill(np.nan)
    for j, name in enumerate(perp.names):
        symbol = name.split(".")[0]
        pair = symbol if symbol in first else spot_pair(symbol)
        for i in (i for i, s in enumerate(symbols) if s == pair):
            there = np.isfinite(spot.px[:, i])  # contracts of one symbol never overlap
            for k, v in rows.items():
                out[k][there, j] = v[there, i]
    return replace(spot, names=perp.names, **out)


def held(
    rule: CarryRule, perp: Market, spot: Market, member: np.ndarray, floor: float
) -> np.ndarray:
    """Which coins are held after each day: the best payers first, until they stop paying."""
    paid = rolling(np.where(perp.alive, perp.funding, np.nan), rule.days, "mean") * YEAR
    liquid = rolling(spot.volume, 30, "median") >= floor
    allowed = member & liquid & spot.alive & np.isfinite(paid)
    out = np.zeros(member.shape, bool)
    for d in range(1, len(out)):
        keep = out[d - 1] & allowed[d] & (paid[d] >= rule.leave)
        new = np.where(allowed[d] & ~keep & (paid[d] >= rule.enter), paid[d], -np.inf)
        free = max(rule.slots - int(keep.sum()), 0)
        best = np.argsort(-new)[:free]
        keep[best[np.isfinite(new[best])]] = True
        out[d] = keep
    return out


def cash_and_carry(
    rule: CarryRule,
    perp: Market,
    spot: Market,
    member: np.ndarray,
    floor: float,
    perp_costs: Costs,
    spot_costs: Costs,
    capital: float,
    least: np.ndarray | None = None,
) -> tuple[Book, Book]:
    """Results of the short perpetuals and of the coins, on the same capital.

    Both legs trade in the same hour and for the same amount, which is limited by the thinner of
    the two markets. When the coin stops trading, the short is closed in that hour as well.
    """
    size = 1.0 / rule.slots / (1.0 + rule.margin)
    w = size * held(rule, perp, spot, member, floor)
    w[:-1][~spot.alive[1:]] = 0.0
    thinner = np.minimum(perp.px_volume, spot.px_volume)
    together = replace(perp, px_volume=np.where(spot.alive, thinner, perp.px_volume))
    short = simulate(together, -w, perp_costs, capital, rule.band, least)
    follow = np.zeros_like(w)
    follow[:-1] = -short.holdings[1:]
    return short, simulate(spot, follow, spot_costs, capital)
