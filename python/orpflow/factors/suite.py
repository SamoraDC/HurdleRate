"""Every registered strategy of the factor study, run on one split.

The development split never loads a price from the holdout. The holdout run loads everything,
because signals need history, and reports only the days of the holdout.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from functools import cached_property

import numpy as np

from orpflow.config import load_toml
from orpflow.factors import signals, trend
from orpflow.factors.basis import CarryRule, aligned_spot, cash_and_carry
from orpflow.factors.costs import trading_costs
from orpflow.factors.market import YEAR, Market, load, universe, volatility
from orpflow.factors.portfolio import betas, neutral, scores, smooth, to_risk
from orpflow.factors.premia import combine, factor_returns, walk_forward
from orpflow.factors.simulate import Book, simulate

CONFIG = load_toml("factors.toml")
PRICE_FAMILIES = {
    "trend": ("momentum", "near_high", "technical"),
    "carry": ("carry",),
    "risk": ("low_volatility", "low_max"),
    "flow": ("taker_flow",),
}


@dataclass(frozen=True)
class Setup:
    """What the robustness checks vary. The defaults are the registered study."""

    size: int = CONFIG["universe"]["size"]
    exec_hour: int = CONFIG["book"]["exec_hour"]
    holding_days: int = CONFIG["book"]["holding_days"]
    capital: float = CONFIG["book"]["capital"]
    cost_scale: float = 1.0
    beta_neutral: bool = True
    equal_risk: bool = True  # smaller positions in more volatile coins


@dataclass(frozen=True)
class Study:
    """Everything that several strategies share. Computed once per setup."""

    last: date
    setup: Setup = field(default_factory=Setup)

    @cached_property
    def m(self) -> Market:
        exclude = frozenset(CONFIG["universe"]["exclude"])
        first = date.fromisoformat(CONFIG["sample"]["first"])
        return load(self.last, exclude, self.setup.exec_hour, first)

    @cached_property
    def member(self) -> np.ndarray:
        return universe(self.m, self.setup.size, CONFIG["universe"]["min_daily_volume"])

    @cached_property
    def vol(self) -> np.ndarray:
        return volatility(self.m)

    @cached_property
    def beta(self) -> np.ndarray:
        return betas(self.m, self.member)

    @cached_property
    def costs(self):
        return trading_costs(self.m, CONFIG["costs"]["perp_fee_bps"], self.setup.cost_scale)

    @cached_property
    def factors(self) -> dict[str, np.ndarray]:
        """Scores in [-1, 1] of every factor, higher meaning a higher expected return."""
        m, u = self.m, self.member
        plain = ("momentum", "near_high", "carry", "low_volatility", "low_max", "taker_flow")
        out = {name: scores(getattr(signals, name)(m), u) for name in plain}
        out["technical"] = scores(signals.technical(m, u), u)
        return out

    def book(self, view: np.ndarray, holding_days: int | None = None) -> Book:
        """Trade a view as a market-neutral book at the target volatility."""
        s = self.setup
        raw = view / self.vol if s.equal_risk else view
        beta = self.beta if s.beta_neutral else np.where(np.isfinite(self.beta), 1.0, np.nan)
        w = smooth(neutral(raw, beta), holding_days or s.holding_days)
        target = to_risk(self.m, w, **_risk())
        return simulate(self.m, target, self.costs, s.capital)

    def composite(self, families: dict[str, tuple[str, ...]]) -> np.ndarray:
        """Equal weight to every family, and within a family to every factor."""
        f = self.factors
        x = [np.nanmean(np.stack([f[n] for n in names]), axis=0) for names in families.values()]
        x = np.stack(x, axis=-1)
        return combine(x, np.full((len(x), x.shape[-1]), 1 / x.shape[-1]))


def _risk() -> dict[str, float]:
    book = CONFIG["book"]
    return {"target": book["target_volatility"], "max_gross": book["max_gross"]}


@dataclass(frozen=True)
class Result:
    """Daily results of one strategy, possibly made of several books on the same capital."""

    books: tuple[Book, ...]

    def part(self, name: str) -> np.ndarray:
        return np.sum([getattr(b, name) for b in self.books], axis=0)

    @property
    def net(self) -> np.ndarray:
        return self.part("net")


def _single(name: str, holding_days: int | None = None) -> Callable[[Study], Result]:
    return lambda s: Result((s.book(s.factors[name], holding_days),))


def _composite(s: Study) -> Result:
    return Result((s.book(s.composite(PRICE_FAMILIES)),))


def _walk_forward(s: Study) -> Result:
    names = list(s.factors)
    x = np.stack([s.factors[n] for n in names], axis=-1)
    slopes = factor_returns(smooth_views(x, s.setup.holding_days), s.m, s.member, s.vol, s.beta)
    return Result((s.book(combine(x, walk_forward(slopes))),))


def smooth_views(x: np.ndarray, days: int) -> np.ndarray:
    """Exposures as a book renewed in ``days`` tranches holds them."""
    return np.stack([smooth(np.nan_to_num(x[..., k]), days) for k in range(x.shape[-1])], axis=-1)


def _quiet_reversal(s: Study) -> Result:
    return Result((s.book(scores(signals.quiet_reversal(s.m, s.member), s.member), 1),))


def _market_trend(s: Study) -> Result:
    market = trend.basket(s.m, s.member)
    w = smooth(trend.market_trend(s.m, market), 5)
    return Result((simulate(s.m, w, s.costs, s.setup.capital),))


def _own_trend(s: Study) -> Result:
    w = smooth(trend.own_trend(s.m, s.member, s.vol, size=30), s.setup.holding_days)
    return Result((simulate(s.m, to_risk(s.m, w, **_risk()), s.costs, s.setup.capital),))


def _market(s: Study) -> Result:
    return Result((simulate(s.m, trend.basket(s.m, s.member), s.costs, s.setup.capital),))


def _carry_trade(rule: CarryRule, only: tuple[str, ...] = ()) -> Callable[[Study], Result]:
    def run(s: Study) -> Result:
        coins = load(s.last, frozenset(), s.setup.exec_hour, s.m.days[0].item(), source="spot")
        spot = aligned_spot(s.m, coins)
        spot_costs = trading_costs(spot, CONFIG["costs"]["spot_fee_bps"], s.setup.cost_scale)
        member = s.member & np.isin(s.m.names, only) if only else s.member
        floor = CONFIG["universe"]["min_spot_volume"]
        capital = s.setup.capital
        return Result(cash_and_carry(rule, s.m, spot, member, floor, s.costs, spot_costs, capital))

    return run


TEN_COINS = _carry_trade(CarryRule(enter=0.20, leave=0.10, slots=10, margin=0.5))


def _blend(s: Study) -> Result:
    """A third of the capital each in the factor model, trends and the carry trade."""
    parts = (_composite, _own_trend, TEN_COINS)
    share = replace(s, setup=replace(s.setup, capital=s.setup.capital / len(parts)))
    books = [b for run in parts for b in run(share).books]
    return Result(tuple(b.scaled(1 / len(parts)) for b in books))


STRATEGIES: dict[str, Callable[[Study], Result]] = {
    "model/composite": _composite,
    "model/walk_forward": _walk_forward,
    "model/blend": _blend,
    **{f"factor/{n}": _single(n) for names in PRICE_FAMILIES.values() for n in names},
    "factor/quiet_reversal": _quiet_reversal,
    "trend/market": _market_trend,
    "trend/own": _own_trend,
    "carry/btc_eth": _carry_trade(
        CarryRule(enter=0.10, leave=0.05, slots=2, margin=0.25), ("BTCUSDT", "ETHUSDT")
    ),
    "carry/ten_coins": TEN_COINS,
    "benchmark/market": _market,
}

# How the main model depends on choices that could have been made differently. None of these is
# a candidate: they show whether the result hangs on a detail.
VARIANTS: dict[str, Setup] = {
    "registered": Setup(),
    "costs doubled": Setup(cost_scale=2.0),
    "no costs": Setup(cost_scale=0.0),
    "traded at 00:00": Setup(exec_hour=0),
    "traded at 04:00": Setup(exec_hour=4),
    "traded at 12:00": Setup(exec_hour=12),
    "50 contracts": Setup(size=50),
    "200 contracts": Setup(size=200),
    "held 1 day": Setup(holding_days=1),
    "held 3 days": Setup(holding_days=3),
    "held 14 days": Setup(holding_days=14),
    "held 28 days": Setup(holding_days=28),
    "dollar neutral only": Setup(beta_neutral=False),
    "same size for every coin": Setup(equal_risk=False),
    "100 thousand dollars": Setup(capital=1e5),
    "10 million dollars": Setup(capital=1e7),
    "50 million dollars": Setup(capital=5e7),
}


def period(split: str) -> tuple[date, date]:
    """First and last day that a split reports."""
    s = CONFIG["sample"]
    if split == "dev":
        return date.fromisoformat(s["dev"]), date.fromisoformat(s["dev_last"])
    first = date.fromisoformat(s["dev_last"]) + timedelta(days=1)
    return first, date.fromisoformat(s["holdout_last"])


def summary(r: Result, days: np.ndarray, first: date) -> dict:
    """Daily net returns from the first position on, and yearly averages of what made them."""
    keep = days >= np.datetime64(first, "D")
    active = np.flatnonzero(keep & (r.part("gross") > 0))
    if not len(active):
        return {"first": None, "net_bps": []}
    keep &= np.arange(len(days)) >= active[0]
    parts = ("price", "funding", "fees", "spread", "impact", "turnover")
    out = {
        "first": str(days[keep][0]),
        "net_bps": [round(float(x) * 1e4, 2) for x in r.net[keep]],
        "yearly": {p: round(float(r.part(p)[keep].mean()) * YEAR, 4) for p in parts},
        "gross_exposure": round(float(r.part("gross")[keep].mean()), 3),
        "net_exposure": round(float(r.part("net_exposure")[keep].mean()), 3),
    }
    return out


def evaluate(split: str) -> dict:
    first, last = period(split)
    study = Study(last)
    days = study.m.days
    out = {"split": split, "first": str(first), "last": str(last)}
    out["strategies"] = {n: summary(run(study), days, first) for n, run in STRATEGIES.items()}
    out["slopes"] = _slopes(study, first)
    out["variants"] = {
        name: summary(_composite(Study(last, setup)), days, first)
        for name, setup in VARIANTS.items()
    }
    return out


def _slopes(s: Study, first: date) -> dict[str, list[float]]:
    """Daily return of each pure factor portfolio, before costs, in daily volatilities."""
    names = list(s.factors)
    x = smooth_views(np.stack([s.factors[n] for n in names], axis=-1), s.setup.holding_days)
    slopes = factor_returns(x, s.m, s.member, s.vol, s.beta)
    # A slope belongs to the day on which its position is open.
    slopes = slopes[(s.m.days + 1 >= np.datetime64(first, "D")) & np.isfinite(slopes).all(axis=1)]
    return {n: [round(float(v), 5) for v in slopes[:, k]] for k, n in enumerate(names)}
