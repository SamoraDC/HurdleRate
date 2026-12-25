"""What the strategies of the factor study share: data, scores, forecasts and the way to trade."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from functools import cached_property

import numpy as np

from orpflow.config import load_toml
from orpflow.factors import fundamentals, learned, signals
from orpflow.factors.basis import aligned_spot
from orpflow.factors.costs import trading_costs
from orpflow.factors.market import Market, load, universe, volatility
from orpflow.factors.portfolio import betas, neutral, scores, smooth, to_risk
from orpflow.factors.simulate import Book, simulate

CONFIG = load_toml("factors.toml")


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
    delay_days: int = 0  # how much later than planned the positions of a book are taken
    whole_orders: bool = False  # no order below the exchange's minimum
    # Mistakes made on purpose, to see what they are worth.
    survivors: bool = False  # only contracts that still trade on the last day
    todays_list: bool = False  # only the contracts that are the most traded on the last day
    everything: bool = False  # shares, commodities and currencies as well
    history_days: int = 0  # that a contract needs, beyond the usual thirty


ANOTHER_UNIVERSE = {"size", "exec_hour", "survivors", "todays_list", "everything", "history_days"}


@dataclass(frozen=True)
class Study:
    """Everything that several strategies share. Computed once per setup."""

    last: date
    setup: Setup = field(default_factory=Setup)

    def varied(self, **changes) -> Study:
        """The same study with another setup. What the change does not touch is kept."""
        other = Study(self.last, replace(self.setup, **changes))
        if not ANOTHER_UNIVERSE & set(changes):
            redo = ("last", "setup", "costs")
            other.__dict__.update({k: v for k, v in self.__dict__.items() if k not in redo})
        return other

    @cached_property
    def m(self) -> Market:
        exclude = frozenset(() if self.setup.everything else CONFIG["universe"]["exclude"])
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
        s, floor = self.setup, CONFIG["universe"]["min_daily_volume"]
        allowed = np.nan_to_num(self.m.listed) >= s.history_days
        if s.survivors:
            allowed = allowed & self.m.alive[-1]
        if s.todays_list:
            allowed = allowed & universe(self.m, s.size, floor)[-1]
        return universe(self.m, s.size, floor, allowed=allowed)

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
        return self.trade(to_risk(self.m, w, **risk()))

    def trade(self, target: np.ndarray) -> Book:
        """Bring the account to the target weights, day after day."""
        s = self.setup
        late = signals.lagged(target, s.delay_days) if s.delay_days else target
        return simulate(self.m, late, self.costs, s.capital, least=self.smallest_orders)

    @property
    def smallest_orders(self) -> np.ndarray | None:
        if not self.setup.whole_orders:
            return None
        least = CONFIG["accounts"]["smallest_order"]
        return np.array([least.get(n.split(".")[0], least["other"]) for n in self.m.names])


def mean_known(views: list[np.ndarray]) -> np.ndarray:
    """Mean of the views that exist for each contract, NaN where there is none."""
    x = np.stack(views)
    n = np.isfinite(x).sum(axis=0)
    return np.divide(np.nansum(x, axis=0), n, out=np.full(n.shape, np.nan), where=n > 0)


def risk() -> dict[str, float]:
    """How large a long and short book may be."""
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
