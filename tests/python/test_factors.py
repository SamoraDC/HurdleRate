"""The factor study against cases that can be worked out by hand."""

from dataclasses import replace

import numpy as np
import pytest

from orpflow.factors import explain, panel, signals, trend
from orpflow.factors.costs import trading_costs
from orpflow.factors.market import Market, rolling, universe
from orpflow.factors.portfolio import betas, neutral, scores, smooth, to_risk
from orpflow.factors.premia import combine, factor_returns, walk_forward
from orpflow.factors.simulate import Costs, simulate


def make_market(px, alive=None, px_volume=1e9, carry_cost=0.0, **fields) -> Market:
    """A market whose closes equal its execution prices, unless told otherwise."""
    px = np.asarray(px, float)
    alive = np.isfinite(px) if alive is None else np.asarray(alive, bool)
    full = lambda v: np.broadcast_to(np.asarray(v, float), px.shape).copy()  # noqa: E731
    close = np.where(alive, px, np.nan)
    base = dict(high=close, low=close, rv=full(0.001), volume=full(1e8), taker_buy=full(5e7))
    base |= dict(trades=full(1e5), tick=full(0.01), funding=full(0.0), payments=full(3))
    return Market(
        days=np.arange(len(px)).astype("datetime64[D]"),
        names=np.array([f"C{i}" for i in range(px.shape[1])]),
        alive=alive,
        listed=np.where(alive, np.cumsum(alive, axis=0), np.nan),
        close=close,
        px=px,
        px_volume=full(px_volume),
        carry_cost=full(carry_cost),
        **(base | fields),
    )


def flat_costs(m: Market, half_spread=0.0, impact=0.0, fee=0.0, participation=0.1) -> Costs:
    spread = np.full(m.px.shape, half_spread)
    return Costs(spread, lambda d, usd: np.full(usd.shape, impact), fee, participation)


def test_a_signal_is_traded_one_day_later_and_pays_every_cost():
    m = make_market([[100.0], [100.0], [110.0], [99.0]], carry_cost=0.1)
    w = np.array([[0.5], [0.5], [0.0], [0.0]])
    b = simulate(m, w, flat_costs(m, half_spread=2.0, impact=3.0, fee=5.0), capital=1000.0)
    # Day 1: buys 500 dollars, 5 coins at 100. Known on day 0, so nothing is earned before.
    assert b.price == pytest.approx([0, 0, 0.05, -0.05])
    # Day 2: 5 coins paid 0.1 each since day 1. 550 are held and 500 wanted: 50 are sold.
    # Day 3: the 500 of day 2 are 4.5454 coins, worth 450 at 99, and all of it is sold.
    assert b.funding == pytest.approx([0, 0, -0.0005, -0.1 * 500 / 110 / 1000])
    assert b.turnover == pytest.approx([0, 0.5, 0.05, 0.45])
    assert b.fees == pytest.approx(b.turnover * 5e-4)
    assert b.spread == pytest.approx(b.turnover * 2e-4)
    assert b.impact == pytest.approx(b.turnover * 3e-4)
    assert b.net == pytest.approx(b.price + b.funding - b.turnover * 1e-3)
    assert b.gross == pytest.approx([0, 0.5, 0.5, 0])
    assert b.by_contract.sum(axis=1) == pytest.approx(b.net)


def test_a_short_earns_the_fall_to_the_settlement_price_and_funding_changes_sign():
    # The contract trades on days 0 to 2 and settles at 2: the row of day 3 is not alive.
    px = [[100.0], [100.0], [40.0], [2.0], [np.nan]]
    alive = [[1], [1], [1], [0], [0]]
    m = make_market(px, alive, carry_cost=0.2)
    b = simulate(m, np.full((5, 1), -0.1), flat_costs(m, half_spread=50.0, fee=5.0), capital=1000.0)
    # Short 1 coin at 100, then topped up to 2.5 coins at 40, then settled at 2.
    assert b.price == pytest.approx([0, 0, 0.06, 0.095, 0])
    assert b.funding == pytest.approx([0, 0, 0.0002, 0.0005, 0])
    assert b.holdings[3, 0] == 0 and b.gross[4] == 0
    # Settlement pays the fee on 5 dollars, but no spread.
    assert b.fees[3] == pytest.approx(5e-4 * 0.005)
    assert b.spread[3] == 0


def test_orders_are_limited_to_a_share_of_the_volume_and_wait_when_nobody_trades():
    volume = np.array([[1e9], [1000.0], [0.0], [1e9]])
    m = make_market([[10.0]] * 4, px_volume=volume)
    b = simulate(m, np.ones((4, 1)), flat_costs(m, participation=0.1), capital=1000.0)
    assert b.gross == pytest.approx([0, 0.1, 0.1, 1.0])


def test_a_trade_without_a_known_cost_is_refused():
    m = make_market([[10.0]] * 3)
    costs = replace(flat_costs(m), half_spread=np.full((3, 1), np.nan))
    with pytest.raises(ValueError, match="known cost"):
        simulate(m, np.ones((3, 1)), costs)


def test_scores_are_even_ranks_and_ties_share_a_rank():
    member = np.array([[True, True, True, True, False]])
    assert scores(np.array([[3.0, 1.0, 2.0, 9.0, 99.0]]), member)[0, :4] == pytest.approx(
        [1 / 3, -1, -1 / 3, 1]
    )
    assert np.isnan(scores(np.array([[3.0, 1.0, 2.0, 9.0, 99.0]]), member)[0, 4])
    assert scores(np.array([[5.0, 5.0, 5.0, 5.0, 1.0]]), member)[0, :4] == pytest.approx(
        [0, 0, 0, 0]
    )
    assert scores(np.array([[0.0, 0.0, 1.0, np.nan, 1.0]]), member)[0, :3] == pytest.approx(
        [-0.5, -0.5, 1]
    )
    for infinite in (np.inf, -np.inf):
        ranks = scores(np.array([[1.0, 2.0, infinite, 3.0, 1.0]]), member)[0]
        assert ranks[[0, 1, 3]] == pytest.approx([-1, 0, 1]) and np.isnan(ranks[2])


def test_neutral_books_have_no_dollar_or_market_exposure():
    rng = np.random.default_rng(3)
    raw, beta = rng.normal(size=(5, 40)), rng.uniform(0.3, 2.0, size=(5, 40))
    raw[0, 5], beta[1, 6] = np.nan, np.nan
    w = neutral(raw, beta)
    assert np.abs(w).sum(axis=1) == pytest.approx(np.ones(5))
    assert w.sum(axis=1) == pytest.approx(np.zeros(5), abs=1e-12)
    assert (w * np.nan_to_num(beta)).sum(axis=1) == pytest.approx(np.zeros(5), abs=1e-12)
    assert w[0, 5] == 0 and w[1, 6] == 0


def test_beta_recovers_the_slope_and_pulls_it_halfway_to_one():
    rng = np.random.default_rng(0)
    f, true = rng.normal(0, 0.03, 400), np.linspace(0.4, 1.6, 30)
    m = make_market(100 * np.exp(np.cumsum(np.log1p(f[:, None] * true), axis=0)))
    b = betas(m, np.ones_like(m.close, bool))
    assert b[-1] == pytest.approx(0.5 + 0.5 * true, abs=0.01)


def test_smoothing_holds_the_average_of_the_last_books_and_risk_is_scaled_to_target():
    assert smooth(np.array([[7.0], [0.0], [0.0], [0.0]]), 3)[:, 0] == pytest.approx(
        [7 / 3, 7 / 3, 7 / 3, 0]
    )
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.02, (900, 1))
    m = make_market(100 * np.exp(np.cumsum(r, axis=0)))
    w = to_risk(m, np.ones((900, 1)), target=0.2, max_gross=5)
    realized = np.std(w[100:-1, 0] * m.returns[101:, 0]) * np.sqrt(365)
    assert realized == pytest.approx(0.2, rel=0.1)
    assert to_risk(m, np.ones((900, 1)), target=10.0, max_gross=2)[500, 0] == pytest.approx(2)


def test_rolling_statistics_match_numpy_with_gaps():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(50, 3))
    x[10:14, 1] = np.nan
    for how, f in {
        "sum": np.nansum,
        "mean": np.nanmean,
        "max": np.nanmax,
        "median": np.nanmedian,
    }.items():
        out = rolling(x, 7, how, least=4)
        assert np.isnan(out[13, 1])  # three values left
        assert out[13 + 4, 1] == pytest.approx(f(x[11:18, 1]))
        assert out[30, 0] == pytest.approx(f(x[24:31, 0]))
    assert rolling(x, 7, "std")[30, 2] == pytest.approx(np.std(x[24:31, 2], ddof=1))
    assert np.isnan(rolling(x, 7, "std")[5]).all()


def test_equal_windows_give_exactly_equal_statistics_whatever_came_before():
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1e-3, (60, 40))
    x[-7:] = 3e-4  # the same funding for every contract in the last week
    for days, how in ((1, "mean"), (7, "sum"), (7, "mean"), (5, "std")):
        assert len(np.unique(rolling(x, days, how)[-1])) == 1
    member = np.ones((60, 40), bool)
    assert (scores(rolling(x, 7, "sum"), member)[-1] == 0).all()


def test_the_universe_ranks_by_past_volume_and_needs_history_and_known_funding():
    px = np.full((40, 4), 10.0)
    px[:20, 3] = np.nan  # listed later
    volume = np.where(np.isfinite(px), [3e7, 1e6, 2e7, 9e9], np.nan)
    paid = np.full((40, 4), 3.0)
    m = make_market(px, volume=volume, payments=paid)
    assert universe(m, size=2, floor=5e6)[-1].tolist() == [True, False, True, False]
    assert universe(m, size=1, floor=5e6)[-1].tolist() == [True, False, False, False]
    paid[-7:, 0] = 0
    assert universe(m, size=1, floor=5e6)[-1].tolist() == [False, False, True, False]
    assert not universe(m, size=2, floor=5e6)[28].any()


def bars(hours, close, volume=10.0):
    c = np.asarray(close, float)
    q = c * volume
    one = dict(open=c, high=c, low=c, close=c, volume=np.full(len(c), volume), quote_volume=q)
    return {
        "hour": np.asarray(hours),
        **one,
        "count": np.ones(len(c)),
        "taker_buy_quote_volume": q / 2,
    }


def test_daily_rows_put_prices_and_funding_on_the_right_side_of_the_execution():
    start = 100 * 24
    b = bars(np.arange(start, start + 60), np.arange(100.0, 160.0))
    paid = {
        "hour": np.array([start + 1, start + 8, start + 24, start + 25, start + 26]),
        "rate": np.array([1.0, 2, 4, 8, 16]) / 1e4,
    }
    d = panel.daily(b, paid)
    assert d["day"].tolist() == [100, 101, 102, 103] and d["alive"].tolist() == [
        True,
        True,
        True,
        False,
    ]
    assert d["px_01"].tolist() == [101, 125, 149, 159]  # settlement at the last close
    assert d["px_12"].tolist() == [112, 136, 159, 159]  # no trade at 12:00 of the last day
    assert d["vol_12"].tolist() == [1120, 1360, 0, 0]
    # A position taken at 01:00 of day 100 does not pay the funding of 01:00, but pays the one of
    # 01:00 a day later. The price is the last one before the payment.
    assert d["fund_01"][0] == pytest.approx((2 * 107 + 4 * 123 + 8 * 124) / 1e4)
    assert d["fund_01"][1] == pytest.approx(16 * 125 / 1e4)
    # Calendar day: later than 00:00 and up to 00:00 of the next day.
    assert d["funding"][:2] * 1e4 == pytest.approx([1 + 2 + 4, 8 + 16])
    assert d["close"].tolist() == [123, 147, 159, 159]


def test_whoever_holds_a_contract_at_the_end_gets_the_average_of_the_index():
    minutes = np.arange(5000)
    index = np.where(minutes < 540, 100.0, 90.0)
    index[510:540] = np.linspace(99, 101, 30)
    # Trading stops at 09:00, minute 540, and a last fill is reported two minutes later.
    assert panel.settlement(np.array([3, 200, 541]), minutes, index) == pytest.approx(100.0)
    # A stop at 12:16 is no half hour: the thirty minutes before it count.
    assert panel.settlement(np.array([735]), minutes, index) == pytest.approx(90.0)
    assert np.isnan(panel.settlement(np.array([541]), minutes[530:], index[530:]))

    b = bars(np.arange(2400, 2410), np.full(10, 50.0))
    d = panel.daily(b, {"hour": np.zeros(0, np.int64), "rate": np.zeros(0)}, settled=48.0)
    assert d["px_01"].tolist() == [50, 48] and d["px_12"].tolist() == [48, 48]
    assert d["close"].tolist() == [50, 50]  # signals see prices that were traded


def test_days_after_the_last_monthly_file_are_asked_for(tmp_path, monkeypatch):
    first = int(np.datetime64("2026-06-28").astype(int))
    hours = np.arange(first * 24, (first + 3) * 24)
    monkeypatch.setattr(panel, "read_bars", lambda *folders: bars(hours, np.full(len(hours), 1.0)))
    assert panel._missing_days("AERGOUSDT", first + 2) == set()
    assert panel._missing_days("AERGOUSDT", first + 4) == {"2026-07-01", "2026-07-02"}
    assert panel._last_days("AERGOUSDT", first + 2) == []
    assert panel._last_days("AERGOUSDT", first + 4) == ["2026-06-30"]


def test_a_long_silence_starts_a_new_contract_and_empty_hours_are_dropped():
    b = bars([0, 1, 2, 60, 61], [1.0, 2, 3, 50, 51])
    b["quote_volume"][1] = 0
    parts = panel.contracts(b)
    assert [p["hour"].tolist() for p in parts] == [[0, 2], [60, 61]]


def test_tick_size_is_the_largest_common_step():
    assert panel.tick_size(np.array([0.05, 0.1, 1.25])) == pytest.approx(0.05)
    assert panel.tick_size(np.array([43210.5, 43000.0, 12.5])) == pytest.approx(0.5)
    assert panel.tick_size(np.array([0.00001234, 0.00001238])) == pytest.approx(2e-8)


def panel_with_premium(premium, days=500, n=60, seed=5):
    """Contracts whose next return is their exposure times a premium, plus noise."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (days, n, len(premium)))
    r = 0.03 * rng.normal(size=(days, n))
    r[2:] += 0.03 * np.einsum("dnk,k->dn", x[:-2], np.asarray(premium))
    m = make_market(100 * np.cumprod(1 + r, axis=0))
    return m, x


def test_factor_returns_find_the_premium_of_each_factor_with_the_right_timing():
    m, x = panel_with_premium([0.3, 0.0, -0.2])
    member, vol, beta = (
        np.ones(m.px.shape, bool),
        np.full(m.px.shape, 0.03 * 365**0.5),
        m.px * 0 + 1,
    )
    slopes = factor_returns(x, m, member, vol, beta)
    assert np.isnan(slopes[-2:]).all() and np.isfinite(slopes[:-2]).all()
    assert np.nanmean(slopes, axis=0) == pytest.approx([0.3, 0, -0.2], abs=0.05)
    # Exposures of the day after must not explain the return: that would be a look-ahead.
    late = factor_returns(np.roll(x, -1, axis=0), m, member, vol, beta)
    assert np.nanmean(late, axis=0) == pytest.approx([0, 0, 0], abs=0.05)


def test_walk_forward_weights_use_only_slopes_that_were_known():
    m, x = panel_with_premium([0.3, -0.2])
    member, vol, beta = (
        np.ones(m.px.shape, bool),
        np.full(m.px.shape, 0.03 * 365**0.5),
        m.px * 0 + 1,
    )
    slopes = factor_returns(x, m, member, vol, beta)
    w = walk_forward(slopes, least=100)
    assert not w[:101].any() and w[101].any()  # slopes 0 to 99 are complete after day 101
    assert w[-1, 0] > 0 > w[-1, 1]
    changed = slopes.copy()
    changed[300:] = 99.0
    assert walk_forward(changed, least=100)[:302] == pytest.approx(w[:302])
    z = combine(x, w)
    assert z[200] == pytest.approx(x[200] @ w[200])


def test_cash_and_carry_earns_the_funding_and_not_the_price():
    from orpflow.factors.basis import CarryRule, aligned_spot, cash_and_carry

    days = 60
    price = 100 * np.exp(np.cumsum(np.random.default_rng(4).normal(0, 0.05, (days, 1)), axis=0))
    paid = np.full((days, 1), 0.001)  # per day
    perp = make_market(price, carry_cost=0.001 * price, funding=paid)
    perp = replace(perp, names=np.array(["1000AUSDT"]))
    spot = replace(make_market(price / 1000), names=np.array(["AUSDT"]))
    spot = aligned_spot(perp, spot)
    assert spot.px[:, 0] == pytest.approx(price[:, 0] / 1000)
    rule = CarryRule(enter=0.2, leave=0.1, slots=1, margin=0.25)
    member = np.ones((days, 1), bool)
    free = flat_costs(perp, fee=0.0)
    short, coins = cash_and_carry(rule, perp, spot, member, 1e6, free, free, 1000.0)
    total = short.net + coins.net
    start = 31  # thirty days of spot volume, then one day to trade
    assert not total[: start - 1].any()
    assert total[start:] == pytest.approx(0.8 * 0.001, rel=0.35)
    assert (short.net_exposure + coins.net_exposure) == pytest.approx(np.zeros(days), abs=1e-9)
    # Below the lower threshold nothing is held.
    idle = CarryRule(enter=0.5, leave=0.4, slots=1, margin=0.25)
    assert not cash_and_carry(idle, perp, spot, member, 1e6, free, free, 1000.0)[0].gross.any()


def test_the_two_legs_of_a_carry_trade_are_always_the_same_size():
    from orpflow.factors.basis import CarryRule, cash_and_carry

    days = 80
    price = 100 * np.exp(np.cumsum(np.random.default_rng(4).normal(0, 0.08, (days, 1)), axis=0))
    paid = np.full((days, 1), 0.001)
    perp = make_market(price, carry_cost=0.001 * price, funding=paid)
    # Little of the coin trades in the execution hour, and it stops trading after day 70.
    alive = (np.arange(days) <= 70)[:, None]
    spot = make_market(np.where(np.arange(days)[:, None] <= 71, price, np.nan), alive)
    spot = replace(spot, px_volume=np.where(alive, 500.0, 0.0))
    rule = CarryRule(enter=0.2, leave=0.1, slots=1, margin=0.25)
    free = flat_costs(perp, fee=0.0)
    member = np.ones((days, 1), bool)
    short, coins = cash_and_carry(rule, perp, spot, member, 1e6, free, free, 1000.0)
    assert short.net_exposure + coins.net_exposure == pytest.approx(np.zeros(days), abs=1e-9)
    assert coins.gross[30] == pytest.approx(0.05)  # a tenth of the 500 dollars of the coin
    assert coins.gross[60] > 0.5
    assert short.gross[71] == 0 and coins.gross[71] == 0
    # Hedged on every day, so the result is the funding and nothing else.
    assert short.price + coins.price == pytest.approx(np.zeros(days), abs=1e-9)


def test_small_deviations_are_left_alone_inside_the_band():
    m = make_market([[100.0], [100.0], [110.0], [130.0]])
    b = simulate(m, np.full((4, 1), 1.0), flat_costs(m, fee=0.0), capital=1000.0, band=0.25)
    assert b.turnover == pytest.approx([0, 1.0, 0, 0.3])


def test_signals_match_their_definitions_on_one_contract():
    rng = np.random.default_rng(8)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.04, (60, 12)), axis=0))
    high, low = close * 1.02, close * 0.97
    buy = rng.uniform(4e7, 6e7, close.shape)
    m = make_market(
        close, high=high, low=low, taker_buy=buy, funding=rng.normal(0, 1e-4, close.shape)
    )
    r, d, j = close[1:] / close[:-1] - 1, 50, 3
    last = lambda x, n: x[d - n + 1 : d + 1, j]  # noqa: E731
    assert signals.momentum(m)[d, j] == pytest.approx(close[d, j] / close[d - 21, j] - 1)
    assert signals.near_high(m)[d, j] == pytest.approx(np.log(close[d, j] / last(high, 28).max()))
    assert signals.carry(m)[d, j] == pytest.approx(-last(m.funding, 7).sum())
    assert signals.low_volatility(m)[d, j] == pytest.approx(-last(m.rv, 28).mean())
    assert signals.low_max(m)[d, j] == pytest.approx(-r[d - 7 : d, j].max())
    lo, hi = last(low, 14).min(), last(high, 14).max()
    assert signals.stochastic(m)[d, j] == pytest.approx((close[d, j] - lo) / (hi - lo))
    typical = (high + low + close) / 3
    mean = last(typical, 20).mean()
    mad = np.abs(last(typical, 20) - mean).mean()
    assert signals.channel_index(m)[d, j] == pytest.approx((typical[d, j] - mean) / (0.015 * mad))
    week = r[d - 14 : d, j]
    strength = np.maximum(week, 0).sum() / np.abs(week).sum()
    assert signals.relative_strength(m)[d, j] == pytest.approx(strength)
    ratio = last(buy, 7).sum() / (1e8 - last(buy, 7)).sum()
    usual = np.std(np.log(last(buy, 30) / (1e8 - last(buy, 30))), ddof=1)
    assert signals.taker_flow(m)[d, j] == pytest.approx(np.log(ratio) / usual)


def test_signals_do_not_change_when_the_future_does():
    rng = np.random.default_rng(9)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.04, (90, 12)), axis=0))
    volume = rng.uniform(5e7, 2e8, close.shape)
    other = {k: np.array(v) for k, v in {"close": close, "volume": volume}.items()}
    other["close"][70:] *= rng.uniform(0.5, 2, (20, 12))
    other["volume"][70:] *= rng.uniform(0.5, 2, (20, 12))
    member = np.ones(close.shape, bool)

    def all_of(c, v):
        m = make_market(c, high=c * 1.01, low=c * 0.99, volume=v, taker_buy=v * 0.4)
        one = (signals.momentum, signals.near_high, signals.carry, signals.low_volatility)
        out = [f(m) for f in (*one, signals.low_max, signals.taker_flow)]
        return [*out, signals.technical(m, member), signals.quiet_reversal(m, member)]

    for a, b in zip(
        all_of(close, volume), all_of(**{"c": other["close"], "v": other["volume"]}), strict=True
    ):
        assert np.array_equal(a[:70], b[:70], equal_nan=True)


def test_the_market_is_held_only_after_months_in_the_top_third_of_the_past():
    days = 400
    r = np.where(np.arange(days) < 300, 0.0, 0.01)[:, None]
    r[:300, 0] += np.random.default_rng(6).normal(0, 0.01, 300)
    m = make_market(100 * np.cumprod(1 + r, axis=0))
    market = trend.basket(m, np.ones(m.px.shape, bool))
    assert market[28].sum() == 0 and market[29].sum() == 1
    w = trend.market_trend(m, market, least=180)
    first = 30 + 27 + 179  # thirty days of volume, then a month, then 180 months to compare with
    assert not w[:first].any()
    assert (w[330:] == market[330:]).all()  # rising 1% a day beats the noise before
    falling = make_market(100 * np.cumprod(1 - np.abs(r), axis=0))
    assert not trend.market_trend(falling, market, least=180)[335:360].any()


def test_own_trend_takes_the_sign_of_the_month_at_equal_risk():
    steps = np.array([0.01, -0.01, 0.02] + [0.0] * 3)
    m = make_market(100 * np.cumprod(np.ones((60, 6)) * (1 + steps), axis=0))
    vol = np.broadcast_to([0.5, 1.0, 2.0, 1.0, 1.0, 1.0], m.px.shape)
    w = trend.own_trend(m, np.ones(m.px.shape, bool), vol, size=6)
    assert w[-1] == pytest.approx(np.array([2.0, -1.0, 0.5, 0, 0, 0]) / 6)
    assert not w[27].any()


def test_costs_follow_the_calibrated_formula_and_scale():
    m = make_market(
        np.full((40, 2), 50.0), rv=np.full((40, 2), 0.05**2), volume=np.full((40, 2), 1e8)
    )
    m = replace(m, days=np.datetime64("2023-06-01") + np.arange(40).astype("timedelta64[D]"))
    c = trading_costs(m, fee=5.0)
    # Half a tick is 1 bp here, and the rest is exp(-1.7645) at 100M a day and 5% volatility.
    assert c.half_spread[35] == pytest.approx(1.15 * (1.0 + np.exp(-1.7645)))
    assert c.impact(35, np.array([1e4, 0.0])) == pytest.approx([0.5 * 0.05 * 1e-2 * 1e4, 0])
    twice = trading_costs(m, fee=5.0, scale=2.0)
    assert twice.fee == 10 and twice.half_spread[35] == pytest.approx(2 * c.half_spread[35])
    early = trading_costs(replace(m, days=m.days - np.timedelta64(730, "D")), fee=5.0)
    assert early.half_spread[35] == pytest.approx(2.5 * c.half_spread[35])
    # A day four times as volatile as usual: wider by its volatility and by sqrt(4 / 2).
    rv = m.rv.copy()
    rv[35] = 0.2**2
    wild = trading_costs(replace(m, rv=rv), fee=5.0)
    expected = 1.15 * (1.0 + np.exp(-1.7645) * 4**0.6916) * np.sqrt(2)
    assert wild.half_spread[35] == pytest.approx(expected)
    assert wild.half_spread[34] == pytest.approx(c.half_spread[34])


def test_a_scaled_book_keeps_its_days_and_scales_every_result():
    m = make_market([[100.0], [100.0], [110.0]])
    b = simulate(m, np.ones((3, 1)), flat_costs(m, fee=5.0), capital=1000.0)
    third = b.scaled(1 / 3)
    assert third.net == pytest.approx(b.net / 3) and (third.days == b.days).all()
    assert third.holdings == pytest.approx(b.holdings / 3)


def test_results_are_split_by_size_and_by_thirds():
    net = np.array([[0.0, 0.0, 0.0], [0.01, 0.02, -0.01], [0.03, 0.0, 0.01]])
    rank = np.array([[0, 30, 70], [0, 30, 70], [0, 30, 250]])
    found = explain.by_size(net, rank)
    # Days before the first position do not count, and the contract at place 250 is in no group.
    assert found == pytest.approx({"1 to 20": 7.3, "21 to 50": 3.65, "51 to 100": -1.825})
    outcome = np.array([[1.0, 2.0, 3.0, np.nan]])
    rows, columns = np.array([[-1.0, 0.0, 1.0, 1.0]]), np.array([[1.0, 0.0, -1.0, -1.0]])
    table = explain.by_thirds(outcome, rows, columns)
    assert (table[0][2], table[1][1], table[2][0]) == (1, 2, 3)
    assert np.isnan(table[0][0])
    assert explain.leaning(np.array([1.0, 0.5, -1.0]), np.array([0.9, 0.0, -0.9])) == [1, -1]
