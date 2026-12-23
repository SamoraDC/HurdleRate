"""Every registered strategy of the factor study, run on one split.

The development split never loads a price from the holdout. The holdout run loads everything,
because signals need history, and reports only the days of the holdout.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from functools import cached_property

import numpy as np

from orpflow import stats
from orpflow.config import load_toml
from orpflow.factors import explain, fundamentals, learned, signals, trend
from orpflow.factors.basis import CarryRule, aligned_spot, cash_and_carry
from orpflow.factors.costs import trading_costs
from orpflow.factors.market import (
    YEAR,
    Market,
    bill_yield,
    last_day,
    load,
    universe,
    volatility,
    volume_rank,
)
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

    def varied(self, **changes) -> Study:
        """The same study with another setup. What the change does not touch is kept."""
        other = Study(self.last, replace(self.setup, **changes))
        if not {"size", "exec_hour"} & set(changes):
            redo = ("last", "setup", "costs")
            other.__dict__.update({k: v for k, v in self.__dict__.items() if k not in redo})
        return other

    @cached_property
    def m(self) -> Market:
        exclude = frozenset(CONFIG["universe"]["exclude"])
        first = date.fromisoformat(CONFIG["sample"]["first"])
        return load(self.last, exclude, self.setup.exec_hour, first)

    @cached_property
    def spot(self) -> Market:
        """The coins behind the contracts, one column per contract."""
        first = self.m.days[0].item()
        coins = load(self.last, frozenset(), self.setup.exec_hour, first, source="spot")
        return aligned_spot(self.m, coins)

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

    @cached_property
    def fundamentals(self) -> dict[str, np.ndarray]:
        """Scores of the fundamental factors, NaN where nothing is known."""
        return fundamentals.quantamental(self.m, self.member)

    @cached_property
    def exposures(self) -> tuple[list[str], np.ndarray]:
        """Names and [day, contract, feature] ranks of everything the boosted trees see."""
        x = learned.features(self.m, self.spot, self.member, self.beta)
        return list(x), np.stack([v.astype(np.float32) for v in x.values()], axis=-1)

    @cached_property
    def next_week(self) -> np.ndarray:
        """What the boosted trees learn to forecast."""
        horizon = CONFIG["learned"]["horizon_days"]
        return learned.target(self.m, self.member, self.vol, self.beta, horizon)

    @cached_property
    def forecast(self) -> np.ndarray:
        """What the boosted trees expect of each contract over the next week."""
        return learned.predict(self.exposures[1], self.next_week, self.member, self.m.days)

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
        x = np.stack([mean_known([f[n] for n in g]) for g in families.values()], axis=-1)
        return combine(x, np.full((len(x), x.shape[-1]), 1 / x.shape[-1]))


def mean_known(views: list[np.ndarray]) -> np.ndarray:
    """Mean of the views that exist for each contract, NaN where there is none."""
    x = np.stack(views)
    n = np.isfinite(x).sum(axis=0)
    return np.divide(np.nansum(x, axis=0), n, out=np.full(n.shape, np.nan), where=n > 0)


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

    @property
    def first(self) -> int:
        """Row of the first day with a position."""
        return int(np.argmax(self.part("gross") > 0))


def _single(name: str) -> Callable[[Study], Result]:
    return lambda s: Result((s.book(s.factors[name]),))


def _fundamental(*names: str) -> Callable[[Study], Result]:
    """Mean score of the fundamental factors that are known for a coin."""

    return lambda s: Result((s.book(mean_known([s.fundamentals[n] for n in names])),))


def _week_reversal(s: Study) -> Result:
    """The week's losers against its winners: mean reversion without any condition."""
    return Result((s.book(-scores(s.m.close / signals.lagged(s.m.close, 7), s.member)),))


def _composite(s: Study) -> Result:
    return Result((s.book(s.composite(PRICE_FAMILIES)),))


def _walk_forward(s: Study) -> Result:
    names = list(s.factors)
    x = np.stack([s.factors[n] for n in names], axis=-1)
    slopes = factor_returns(smooth_views(x, s.setup.holding_days), s.m, s.member, s.vol, s.beta)
    return Result((s.book(combine(x, walk_forward(slopes))),))


def _boosted(s: Study) -> Result:
    return Result((s.book(s.forecast),))


def smooth_views(x: np.ndarray, days: int) -> np.ndarray:
    """Exposures as a book renewed in ``days`` tranches holds them."""
    return np.stack([smooth(np.nan_to_num(x[..., k]), days) for k in range(x.shape[-1])], axis=-1)


def _quiet_reversal(s: Study) -> Result:
    """Yesterday's losers, only where volume was quiet, held for one day."""
    return Result((s.book(scores(signals.quiet_reversal(s.m, s.member), s.member), 1),))


def _market_trend(s: Study) -> Result:
    market = trend.basket(s.m, s.member)
    w = smooth(trend.market_trend(s.m, market), 5)
    return Result((simulate(s.m, w, s.costs, s.setup.capital),))


def _own_trend(*months: int) -> Callable[[Study], Result]:
    """Average of the trend books that look back over each of these numbers of days."""

    def run(s: Study) -> Result:
        w = [trend.own_trend(s.m, s.member, s.vol, size=30, days=d) for d in months]
        w = smooth(np.mean(w, axis=0), s.setup.holding_days)
        return Result((simulate(s.m, to_risk(s.m, w, **_risk()), s.costs, s.setup.capital),))

    return run


def _market(s: Study) -> Result:
    return Result((simulate(s.m, trend.basket(s.m, s.member), s.costs, s.setup.capital),))


def _carry_trade(rule: CarryRule, only: tuple[str, ...] = ()) -> Callable[[Study], Result]:
    def run(s: Study) -> Result:
        spot_costs = trading_costs(s.spot, CONFIG["costs"]["spot_fee_bps"], s.setup.cost_scale)
        member = s.member & np.isin(s.m.names, only) if only else s.member
        floor = CONFIG["universe"]["min_spot_volume"]
        capital = s.setup.capital
        return Result(
            cash_and_carry(rule, s.m, s.spot, member, floor, s.costs, spot_costs, capital)
        )

    return run


TEN_COINS = _carry_trade(CarryRule(enter=0.20, leave=0.10, slots=10, margin=0.5))


def _blend(*parts: Callable[[Study], Result]) -> Callable[[Study], Result]:
    """The same share of the capital in each strategy, from the day the last of them starts."""

    def run(s: Study) -> Result:
        share = s.varied(capital=s.setup.capital / len(parts))
        results = [part(share) for part in parts]
        start = max(r.first for r in results)
        books = [b.scaled(1 / len(parts), start) for r in results for b in r.books]
        return Result(tuple(books))

    return run


HORIZONS = _own_trend(7, 14, 28, 56)
FUNDAMENTAL = ("fees_to_cap", "fee_growth", "low_dilution")

STRATEGIES: dict[str, Callable[[Study], Result]] = {
    "blend/boosted": _blend(_boosted, HORIZONS, TEN_COINS),
    "blend/with fundamentals": _blend(_boosted, HORIZONS, TEN_COINS, _fundamental(*FUNDAMENTAL)),
    "blend/composite": _blend(_composite, _own_trend(28), TEN_COINS),
    "model/boosted": _boosted,
    "model/walk_forward": _walk_forward,
    "model/composite": _composite,
    **{f"factor/{n}": _single(n) for names in PRICE_FAMILIES.values() for n in names},
    "fundamental/composite": _fundamental(*FUNDAMENTAL),
    **{f"fundamental/{n}": _fundamental(n) for n in FUNDAMENTAL},
    "reversal/week": _week_reversal,
    "reversal/quiet_day": _quiet_reversal,
    "trend/market": _market_trend,
    "trend/own": _own_trend(28),
    "trend/horizons": HORIZONS,
    "carry/btc_eth": _carry_trade(
        CarryRule(enter=0.10, leave=0.05, slots=2, margin=0.25), ("BTCUSDT", "ETHUSDT")
    ),
    "carry/ten_coins": TEN_COINS,
    "benchmark/market": _market,
}

# How the result depends on choices that could have been made differently. None of these is a
# candidate: they show whether it hangs on a detail.
VARIANTS: dict[str, dict] = {
    "registered": {},
    "costs doubled": {"cost_scale": 2.0},
    "costs tripled": {"cost_scale": 3.0},
    "no costs": {"cost_scale": 0.0},
    "100 thousand dollars": {"capital": 1e5},
    "10 million dollars": {"capital": 1e7},
    "50 million dollars": {"capital": 5e7},
    "held 1 day": {"holding_days": 1},
    "held 3 days": {"holding_days": 3},
    "held 14 days": {"holding_days": 14},
    "held 28 days": {"holding_days": 28},
    "dollar neutral only": {"beta_neutral": False},
    "same size for every coin": {"equal_risk": False},
    "traded at 00:00": {"exec_hour": 0},
    "traded at 04:00": {"exec_hour": 4},
    "traded at 12:00": {"exec_hour": 12},
    "50 contracts": {"size": 50},
    "200 contracts": {"size": 200},
}
VARIED = ("blend/boosted", "model/boosted")
WORKERS = 3  # next to the process that runs everything else
# Features whose typical rank among the model's favourites and rejects is reported.
LEANINGS = ("funding_7", "flow_28", "spot_flow_28", "return_7", "return_28", "volatility_28")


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


def _in_short(r: Result, days: np.ndarray, first: date) -> dict:
    """Yearly return above Treasury bills with its interval, and the Sharpe ratio."""
    start = max(r.first, int(np.searchsorted(days, np.datetime64(first, "D"))))
    x = (r.net - bill_yield(days) / YEAR)[start:]
    t = stats.mean_test(x)
    yearly = {k: round(v * YEAR, 4) for k, v in (("mean", t.mean), ("lo", t.lo), ("hi", t.hi))}
    return yearly | {"sharpe": round(stats.sharpe(x), 3)}


def _vary(study: Study, first: date) -> dict[str, dict]:
    return {n: _in_short(STRATEGIES[n](study), study.m.days, first) for n in VARIED}


def _bills_by_month(days: np.ndarray) -> dict[str, float]:
    month, value = days.astype("datetime64[M]"), bill_yield(days)
    return {str(k): round(float(value[month == k].mean()), 5) for k in np.unique(month)}


def evaluate(split: str) -> dict:
    first, last = period(split)
    study = Study(last)
    days = study.m.days
    out = {"split": split, "first": str(first), "last": str(last)}
    out["bills"] = _bills_by_month(days[days >= np.datetime64(first, "D")])
    # Another universe or hour means another model: those are fitted in their own processes.
    apart = {k: v for k, v in VARIANTS.items() if {"size", "exec_hour"} & set(v)}
    with ProcessPoolExecutor(WORKERS) as pool:
        running = {k: pool.submit(_vary, study.varied(**v), first) for k, v in apart.items()}
        out["strategies"] = {n: summary(run(study), days, first) for n, run in STRATEGIES.items()}
        out["slopes"] = _slopes(study, first)
        out["explain"] = _explain(study, first)
        found = {k: _vary(study.varied(**v), first) for k, v in VARIANTS.items() if k not in apart}
        found |= {k: f.result() for k, f in running.items()}
    out["variants"] = {n: {k: found[k][n] for k in VARIANTS} for n in VARIED}
    return out


def follow(first: date | None = None) -> dict:
    """The strategies named for the months after the holdout, as far as the data go."""
    named = CONFIG["forward"]
    first = first or date.fromisoformat(named["first"])
    last = last_day()
    if last <= first:
        return {"first": str(first), "last": str(last), "strategies": {}}
    out = {"first": str(first), "last": str(last)}
    out["strategies"] = {}
    for label, changes in named["strategies"].items():
        study = Study(last).varied(**changes)
        days = study.m.days
        result = STRATEGIES[CONFIG["evaluation"]["candidates"][0]](study)
        short = _in_short(result, days, first)
        out["strategies"][label] = summary(result, days, first) | {"above_bills": short}
    return out


def _explain(s: Study, first: date) -> dict:
    """What the learned model buys, why it can, and where its result comes from."""
    names, x = s.exposures
    days = s.m.days >= np.datetime64(first, "D")
    x, ranks = x[days], scores(s.forecast, s.member)[days]
    after = s.next_week * s.vol * np.sqrt(CONFIG["learned"]["horizon_days"] / YEAR)
    rise, bought = (x[..., names.index(n)] for n in ("return_7", "flow_28"))
    net = _boosted(s).books[0].by_contract
    rank = signals.lagged(volume_rank(s.m).astype(float), 1)
    return {
        "leanings": {n: explain.leaning(x[..., names.index(n)], ranks) for n in LEANINGS},
        "rise_and_buying": explain.by_thirds(after[days], rise, bought),
        "by_size": explain.by_size(net[days], rank[days]),
        "worst_loss_on_one_contract": round(float(net[days].min()), 4),
    }


def _slopes(s: Study, first: date) -> dict[str, list[float]]:
    """Daily return of each pure factor portfolio, before costs, in daily volatilities."""
    names = list(s.factors)
    x = smooth_views(np.stack([s.factors[n] for n in names], axis=-1), s.setup.holding_days)
    slopes = factor_returns(x, s.m, s.member, s.vol, s.beta)
    # A slope belongs to the day on which its position is open.
    slopes = slopes[(s.m.days + 1 >= np.datetime64(first, "D")) & np.isfinite(slopes).all(axis=1)]
    return {n: [round(float(v), 5) for v in slopes[:, k]] for k, n in enumerate(names)}
