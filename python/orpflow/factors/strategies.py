"""How each registered strategy is put together. A strategy turns a study into daily results."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from orpflow.factors import signals, trend
from orpflow.factors.basis import CarryRule, cash_and_carry
from orpflow.factors.costs import trading_costs
from orpflow.factors.portfolio import scores, smooth, to_risk
from orpflow.factors.premia import combine, factor_returns, walk_forward
from orpflow.factors.study import CONFIG, Result, Study, mean_known, risk

Strategy = Callable[[Study], Result]
PRICE_FAMILIES = {
    "trend": ("momentum", "near_high", "technical"),
    "carry": ("carry",),
    "risk": ("low_volatility", "low_max"),
    "flow": ("taker_flow",),
}


def traded(view: Callable[[Study], np.ndarray], holding_days: int | None = None) -> Strategy:
    """A market-neutral book that follows a view: high values are bought, low ones sold."""
    return lambda s: Result((s.book(view(s), holding_days),))


def average(*names: str) -> Callable[[Study], np.ndarray]:
    """Mean score of the fundamental factors that are known for a coin."""
    return lambda s: mean_known([s.fundamentals[n] for n in names])


def composite(s: Study) -> np.ndarray:
    """Equal weight to every family of price factors, and within a family to every factor."""
    f = s.factors
    x = np.stack([mean_known([f[n] for n in g]) for g in PRICE_FAMILIES.values()], axis=-1)
    return combine(x, np.full((len(x), x.shape[-1]), 1 / x.shape[-1]))


def linear(s: Study) -> np.ndarray:
    """The price factors, weighted by what each of them has earned so far."""
    x = np.stack(list(s.factors.values()), axis=-1)
    slopes = factor_returns(smooth_views(x, s.setup.holding_days), s.m, s.member, s.vol, s.beta)
    return combine(x, walk_forward(slopes))


def smooth_views(x: np.ndarray, days: int) -> np.ndarray:
    """Exposures as a book renewed in ``days`` tranches holds them."""
    return np.stack([smooth(np.nan_to_num(x[..., k]), days) for k in range(x.shape[-1])], axis=-1)


def week_reversal(s: Study) -> np.ndarray:
    """The week's losers against its winners: mean reversion without any condition."""
    return -scores(s.m.close / signals.lagged(s.m.close, 7), s.member)


def quiet_reversal(s: Study) -> np.ndarray:
    """Yesterday's losers, only where volume was quiet."""
    return scores(signals.quiet_reversal(s.m, s.member), s.member)


def market_trend(s: Study) -> Result:
    market = trend.basket(s.m, s.member)
    return Result((s.trade(smooth(trend.market_trend(s.m, market), 5)),))


def own_trend(*days: int, size: int = 30, soft: bool = False) -> Strategy:
    """Average of the trend books that look back over each of these numbers of days."""

    def run(s: Study) -> Result:
        w = [trend.own_trend(s.m, s.member, s.vol, size, d, soft) for d in days]
        w = smooth(np.mean(w, axis=0), s.setup.holding_days)
        return Result((s.trade(to_risk(s.m, w, **risk())),))

    return run


def market(s: Study) -> Result:
    return Result((s.trade(trend.basket(s.m, s.member)),))


def carry_trade(rule: CarryRule, only: tuple[str, ...] = ()) -> Strategy:
    def run(s: Study) -> Result:
        spot_costs = trading_costs(s.spot, CONFIG["costs"]["spot_fee_bps"], s.setup.cost_scale)
        member = s.member & np.isin(s.m.names, only) if only else s.member
        floor = CONFIG["universe"]["min_spot_volume"]
        account = {"capital": s.setup.capital, "least": s.smallest_orders}
        return Result(
            cash_and_carry(rule, s.m, s.spot, member, floor, s.costs, spot_costs, **account)
        )

    return run


def blend(*parts: Strategy) -> Strategy:
    """The same share of the capital in each strategy, from the day the last of them starts."""

    def run(s: Study) -> Result:
        share = s.varied(capital=s.setup.capital / len(parts))
        results = [part(share) for part in parts]
        start = max(r.first for r in results)
        books = [b.scaled(1 / len(parts), start) for r in results for b in r.books]
        return Result(tuple(books))

    return run


FUNDAMENTAL = ("fees_to_cap", "fee_growth", "low_dilution")
BOOSTED = traded(lambda s: s.forecast)
COMPOSITE = traded(composite)
FUNDAMENTALS = traded(average(*FUNDAMENTAL))
HORIZONS = own_trend(7, 14, 28, 56)
TEN_COINS = carry_trade(CarryRule(enter=0.20, leave=0.10, slots=10, margin=0.5))
BTC_ETH = carry_trade(
    CarryRule(enter=0.10, leave=0.05, slots=2, margin=0.25), ("BTCUSDT", "ETHUSDT")
)

STRATEGIES: dict[str, Strategy] = {
    "blend/boosted": blend(BOOSTED, HORIZONS, TEN_COINS),
    "blend/with fundamentals": blend(BOOSTED, HORIZONS, TEN_COINS, FUNDAMENTALS),
    "blend/composite": blend(COMPOSITE, own_trend(28), TEN_COINS),
    "model/boosted": BOOSTED,
    "model/walk_forward": traded(linear),
    "model/composite": COMPOSITE,
    **{
        f"factor/{n}": traded(lambda s, n=n: s.factors[n])
        for names in PRICE_FAMILIES.values()
        for n in names
    },
    "fundamental/composite": FUNDAMENTALS,
    **{f"fundamental/{n}": traded(average(n)) for n in FUNDAMENTAL},
    "reversal/week": traded(week_reversal),
    "reversal/quiet_day": traded(quiet_reversal, 1),
    "trend/market": market_trend,
    "trend/own": own_trend(28),
    "trend/horizons": HORIZONS,
    "carry/btc_eth": BTC_ETH,
    "carry/ten_coins": TEN_COINS,
    "benchmark/market": market,
}
