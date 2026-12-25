"""Trade target weights through the execution hours, paying every cost.

The capital is constant: gains are withdrawn and losses refilled, so a return is dollars over
the same capital every day and the impact of an order does not depend on past luck.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields

import numpy as np

from orpflow.factors.market import Market


@dataclass(frozen=True)
class Costs:
    """What it takes to trade, in basis points of the dollars traded."""

    half_spread: np.ndarray  # [day of the trade, contract]
    impact: Callable[[int, np.ndarray], np.ndarray]  # (day of the trade, dollars) -> bps
    fee: float
    participation: float  # largest share of the execution hour's volume


@dataclass(frozen=True)
class Book:
    """Daily results as fractions of the capital, from one execution to the next."""

    days: np.ndarray
    price: np.ndarray
    funding: np.ndarray
    fees: np.ndarray
    spread: np.ndarray
    impact: np.ndarray
    turnover: np.ndarray
    gross: np.ndarray
    net_exposure: np.ndarray
    holdings: np.ndarray  # [day, contract], weights after trading
    by_contract: np.ndarray  # [day, contract], net result

    @property
    def net(self) -> np.ndarray:
        return self.price + self.funding - self.fees - self.spread - self.impact

    def scaled(self, share: float, start: int = 0) -> Book:
        """The same book as part of a larger capital, idle before the row ``start``."""
        parts = {f.name: getattr(self, f.name) * share for f in fields(self) if f.name != "days"}
        for x in parts.values():
            x[:start] = 0.0
        return Book(days=self.days, **parts)


def simulate(
    m: Market,
    weights: np.ndarray,
    costs: Costs,
    capital: float = 1e6,
    band: float = 0.0,
    least: np.ndarray | None = None,
) -> Book:
    """``weights[d]`` uses what is known at the end of day d and is traded on day d + 1.

    A contract that has ended is closed at its settlement price for the fee alone. One that nobody
    trades during the hour keeps its position. A position within ``band`` of its target, as a
    fraction of the target, is left alone. ``least`` is the smallest order of each contract in
    dollars: orders are whole multiples of it, but a position can always be closed.
    """
    n_days, n = weights.shape
    parts = ("price", "funding", "fees", "spread", "impact", "turnover", "gross", "net_exposure")
    out = {k: np.zeros(n_days) for k in parts}
    holdings, by_contract = np.zeros_like(weights), np.zeros_like(weights)
    coins = np.zeros(n)
    px = np.nan_to_num(m.px)
    target = np.nan_to_num(weights) * capital
    for d in range(1, n_days):
        price, funding = coins * (px[d] - px[d - 1]), -coins * m.carry_cost[d - 1]
        out["price"][d], out["funding"][d] = price.sum(), funding.sum()
        held = coins * px[d]
        limit = np.where(m.alive[d], costs.participation * m.px_volume[d], np.inf)
        want = np.where(m.alive[d], target[d - 1], 0.0)
        close_enough = (want * held > 0) & (np.abs(want - held) <= band * np.abs(want))
        trade = np.where(close_enough, 0.0, np.clip(want - held, -limit, limit))
        if least is not None:
            trade = np.where(want == 0, trade, np.round(trade / least) * least)
        size = np.abs(trade)
        open_market = np.where(m.alive[d], size, 0.0)
        fees = 1e-4 * costs.fee * size
        spread = 1e-4 * np.where(open_market > 0, costs.half_spread[d], 0.0) * open_market
        impact = 1e-4 * costs.impact(d, open_market) * open_market
        out["fees"][d], out["spread"][d] = fees.sum(), spread.sum()
        out["impact"][d], out["turnover"][d] = impact.sum(), size.sum()
        by_contract[d] = (price + funding - fees - spread - impact) / capital
        after = held + trade
        coins = np.divide(after, px[d], out=np.zeros(n), where=px[d] > 0)
        out["gross"][d], out["net_exposure"][d] = np.abs(after).sum(), after.sum()
        holdings[d] = after / capital
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("a contract was traded without a known cost")
    totals = {k: v / capital for k, v in out.items()}
    return Book(days=m.days, holdings=holdings, by_contract=by_contract, **totals)
