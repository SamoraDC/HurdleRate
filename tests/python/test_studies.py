"""Model fitting and the fee arithmetic of backtest runs, on synthetic data."""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pytest

from orpflow import _core
from orpflow.studies.backtest import EQUITY_USD, SAMPLE_MS, Fees, Setup, run
from orpflow.studies.dataset import FEATURES, LATENCY_MS, Panel
from orpflow.studies.model import (
    CLIP,
    MIN_TRAIN_DAYS,
    RIDGE,
    TARGET_CLIP_SD,
    expanding_fits,
    walk_forward,
)

N = len(FEATURES)
BETA = np.linspace(-0.3, 0.3, N)


def panel(n_days=9, rows=3000, noise=0.0, tails=False, seed=1) -> Panel:
    g = np.random.default_rng(seed)
    total = n_days * rows
    width = np.linspace(0.5, 4.0, N)
    # Uniform features stay inside the clip; Student-t ones do not.
    raw = g.standard_t(3, (total, N)) if tails else g.uniform(-1, 1, (total, N))
    x = (raw * width).astype(np.float32)
    r = x.astype(float) @ BETA + noise * g.standard_normal(total)
    if tails:
        r[g.choice(total, 200, replace=False)] *= 100
        r[g.choice(total, 200, replace=False)] = np.nan
    days = tuple(date(2025, 1, 1) + timedelta(days=k) for k in range(n_days))
    zero = np.zeros(total)
    return Panel(
        "BTCUSDT",
        days,
        np.repeat(np.arange(n_days), rows),
        np.arange(total),
        x,
        zero,
        zero,
        zero,
        {(LATENCY_MS, 5): r.astype(np.float32)},
    )


@pytest.mark.parametrize("noise", [0.0, 1.0])
def test_fits_recover_known_coefficients(noise):
    p = panel(noise=noise)
    fits = expanding_fits(p, 5)
    assert sorted(fits) == list(range(MIN_TRAIN_DAYS, len(p.days) + 1))
    feature_sd = np.linspace(0.5, 4.0, N) / np.sqrt(3)
    for k, fit in fits.items():
        standard_error = noise / (np.sqrt(3000 * k) * feature_sd)
        # The second term is the shrinkage of the (deliberately tiny) ridge.
        assert (np.abs(fit.coef / fit.scale - BETA) <= 5 * standard_error + 3e-3).all(), k


def test_a_day_is_never_fitted_on_itself_or_later_days():
    p = panel(noise=1.0, tails=True)
    base = expanding_fits(p, 5)
    for k in range(MIN_TRAIN_DAYS, len(p.days)):
        x, r = p.x.copy(), p.returns[LATENCY_MS, 5].copy()
        later = p.day >= k
        x[later] *= -37.0
        r[later] = 1e6
        other = Panel(
            p.symbol,
            p.days,
            p.day,
            p.ts,
            x,
            p.sigma,
            p.spread_bps,
            p.mid,
            {(LATENCY_MS, 5): r},
        )
        fits = expanding_fits(other, 5)
        for j in range(MIN_TRAIN_DAYS, k + 1):
            np.testing.assert_array_equal(fits[j].coef, base[j].coef)
            np.testing.assert_array_equal(fits[j].scale, base[j].scale)
        assert not np.allclose(fits[k + 1].coef, base[k + 1].coef)


def test_last_fit_is_the_ridge_solution_computed_another_way():
    p = panel(noise=2.0, tails=True)
    r = p.returns[LATENCY_MS, 5].astype(float)
    first = p.day < MIN_TRAIN_DAYS
    scale = np.std(p.x[first].astype(float), axis=0)
    limit = TARGET_CLIP_SD * np.std(r[first & np.isfinite(r)])
    ok = np.isfinite(r)
    z = np.clip(p.x[ok].astype(float) / scale, -CLIP, CLIP)
    y = np.clip(r[ok], -limit, limit)
    assert (np.abs(z) == CLIP).any() and (np.abs(y) == limit).any()
    # Ridge as ordinary least squares with pseudo-observations.
    lam = RIDGE * np.square(z).sum() / N
    a = np.vstack([z, np.sqrt(lam) * np.eye(N)])
    coef = np.linalg.lstsq(a, np.concatenate([y, np.zeros(N)]), rcond=None)[0]
    fit = expanding_fits(p, 5)[len(p.days)]
    np.testing.assert_allclose(fit.scale, scale, rtol=1e-6)
    np.testing.assert_allclose(fit.coef, coef, rtol=1e-6, atol=1e-9)


def test_walk_forward_uses_each_days_own_model():
    p = panel(noise=1.0)
    fits = expanding_fits(p, 5)
    out = walk_forward(p, fits)
    assert np.isnan(out[p.day < MIN_TRAIN_DAYS]).all()
    for k in range(MIN_TRAIN_DAYS, len(p.days)):
        np.testing.assert_array_equal(out[p.day == k], fits[k].predict(p.x[p.day == k]))


def synthetic_day(seed=3, seconds=1300):
    """A BTC-like day (ticks of 0.1, lots of 0.001) long enough to warm the features up."""
    from orpflow.data.store import Day

    g = np.random.default_rng(seed)
    n = seconds * 10
    ts = 1_700_000_000_000 + np.arange(n) * 100
    bid = (600_000 + np.cumsum(g.integers(-4, 5, n))).astype(np.int32)
    ask = bid + 1
    bq, aq = (g.integers(1, 5000, n).astype(np.int32) for _ in range(2))
    at = np.sort(g.choice(n, n // 2, replace=False))
    side = np.where(g.random(len(at)) < 0.5, 1, -1).astype(np.int8)
    px = np.where(side > 0, ask[at], bid[at]) + side * g.integers(0, 4, len(at))
    qty = g.integers(1, 3000, len(at)).astype(np.int32)
    trades = (ts[at], px.astype(np.int32), qty, side)
    return Day("BTCUSDT", date(2023, 11, 14), (ts, bid, bq, ask, aq), trades)


MODEL = {
    "symbol": "BTCUSDT",
    "horizon_ms": 5000,
    "features": list(FEATURES),
    "scale": [1.0] * N,
    "coef": [1.0 if f == "queue_imb" else 0.0 for f in FEATURES],
    "clip": 4.0,
}

STRATEGIES = {
    "taker": {"kind": "taker", "size": 10_000, "enter_bps": 0.6, "exit_bps": 0.0, "slip_bps": 2.0},
    "maker": {
        "kind": "maker",
        "size": 10_000,
        "max_position": 50_000,
        "half_spread_bps": 0.1,
        "alpha_gain": 0.2,
        "skew_bps": 0.5,
    },
    "executor": {
        "kind": "executor",
        "size": 10_000,
        "window_ms": 30_000,
        "passive": True,
        "cross_bps": 0.5,
        "pull_bps": None,
    },
}


@pytest.fixture(scope="module")
def day():
    return synthetic_day()


@pytest.mark.parametrize("kind", STRATEGIES)
@pytest.mark.parametrize("fees", [Fees("base", 2.0, 5.0), Fees("rebate", -0.5, 1.7)])
def test_fees_applied_afterwards_equal_fees_applied_by_the_engine(day, kind, fees):
    setup = Setup("BTCUSDT", MODEL, STRATEGIES[kind], ref_price=60_000.0)
    free = run(setup, day)
    assert len(free.fills["ts"]) > 10
    config = json.loads(setup.to_json())
    config["fees"] = {"maker_bps": fees.maker, "taker_bps": fees.taker}
    paid = _core.run_backtest(json.dumps(config), day.quotes, day.trades, SAMPLE_MS)
    for column in ("ts", "side", "px", "qty", "maker"):
        np.testing.assert_array_equal(paid["fills"][column], free.fills[column])
    engine_pnl = paid["equity"]["equity"][-1] - EQUITY_USD
    assert free.pnl(fees) == pytest.approx(engine_pnl, abs=1e-6)
    assert paid["fills"]["fee"].sum() == pytest.approx(free.pnl(Fees("0", 0, 0)) - engine_pnl)
    if kind == "executor":
        assert len(free.parents["start"]) > 5
        np.testing.assert_array_equal(paid["parents"]["cost_bps"], free.parents["cost_bps"])


def test_run_refuses_fees(day):
    setup = Setup("BTCUSDT", MODEL, STRATEGIES["taker"], 60_000.0, fees=Fees("x", 0.0, 1.0))
    with pytest.raises(ValueError, match="without fees"):
        run(setup, day)


def test_binding_reports_bad_input_as_value_errors(day):
    setup = Setup("BTCUSDT", MODEL, STRATEGIES["taker"], 60_000.0)
    config = json.loads(setup.to_json())
    short = (day.quotes[0], day.quotes[1][:-1], *day.quotes[2:])
    backwards = (day.quotes[0][::-1].copy(), *day.quotes[1:])
    for quotes in (short, backwards):
        with pytest.raises(ValueError):
            _core.run_backtest(json.dumps(config), quotes, day.trades, SAMPLE_MS)
    for bad in ({"symbol": "ETHUSDT"}, {"tick": 0.0}, {"unknown": 1}):
        with pytest.raises((ValueError, TypeError)):
            _core.run_backtest(json.dumps(config | bad), day.quotes, day.trades, SAMPLE_MS)


def test_a_constant_feature_is_an_error_not_a_model_full_of_nan():
    p = panel()
    p.x[:, 0] = 0.0
    with pytest.raises(ValueError, match=FEATURES[0]):
        expanding_fits(p, 5)
