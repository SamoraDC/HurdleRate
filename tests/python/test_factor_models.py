"""The learned model and the fundamentals: what they know, and when."""

from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_factors import make_market

from orpflow.factors import fundamentals, learned, market
from orpflow.factors.premia import holding_return
from orpflow.factors.strategies import STRATEGIES
from orpflow.factors.study import Study, mean_known
from orpflow.factors.suite import VARIED

DAY = np.timedelta64(1, "D")


def random_market(days, n, seed=0, first="2020-07-01", **fields):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, (days, n)), axis=0))
    volume = rng.uniform(5e7, 2e8, close.shape)
    base = dict(high=close * 1.01, low=close * 0.99, volume=volume)
    base["taker_buy"] = volume * rng.uniform(0.4, 0.6, close.shape)
    base["funding"] = rng.normal(0, 1e-4, close.shape)
    m = make_market(close, **(base | fields))
    return replace(m, days=np.datetime64(first) + np.arange(days) * DAY)


def test_the_target_is_the_week_after_the_execution_without_the_market():
    m = random_market(60, 30)
    member = np.ones(m.px.shape, bool)
    vol, beta = np.full(m.px.shape, 0.6), np.random.default_rng(1).uniform(0.5, 1.5, m.px.shape)
    y = learned.target(m, member, vol, beta, days=7)
    d = 20
    week = holding_return(m)[d : d + 7].sum(axis=0)
    assert week == pytest.approx((m.px[d + 2 : d + 9] / m.px[d + 1 : d + 8] - 1).sum(axis=0))
    s = 0.6 * np.sqrt(7 / 365)
    x = np.stack([np.ones(30), beta[d]], axis=1)
    rest = week - x @ np.linalg.lstsq(x, week, rcond=None)[0]
    assert y[d] == pytest.approx(np.clip(rest / s, -3, 3))
    assert np.isnan(y[-8:]).all() and np.isfinite(y[-9]).all()  # the last weeks are not over


def test_a_forecast_never_depends_on_a_week_that_was_not_over():
    days, n = 480, 40
    rng = np.random.default_rng(2)
    x = rng.uniform(-1, 1, (days, n, 3)).astype(np.float32)
    y = np.where(x[..., 0] * x[..., 1] > 0, 0.5, -0.5) + rng.normal(0, 1, (days, n))
    member = np.ones((days, n), bool)
    calendar = np.datetime64("2020-07-01") + np.arange(days) * DAY
    first = int(np.flatnonzero(calendar == np.datetime64("2021-07-01"))[0])
    f = learned.predict(x, y, member, calendar)
    assert np.isnan(f[:first]).all() and np.isfinite(f[first:]).all()
    # The effect is in the product of two features: no linear model would find it.
    right = np.sign(x[first:, :, 0] * x[first:, :, 1])
    assert np.corrcoef(f[first:].ravel(), right.ravel())[0, 1] > 0.6
    late = y.copy()
    late[first - 7 :] = 50.0  # known only a week later
    assert np.array_equal(
        learned.predict(x, late, member, calendar)[first : first + 91], f[first : first + 91]
    )


def test_features_do_not_change_when_the_future_does():
    m, spot = random_market(150, 12), random_market(150, 12, seed=1)
    cut = 120

    def disturbed(x):
        fields = {}
        for k in ("close", "high", "low", "volume", "taker_buy", "funding", "rv", "trades"):
            v = getattr(x, k).copy()
            v[cut:] *= 1.7
            fields[k] = v
        return replace(x, **fields)

    member, beta = np.ones(m.px.shape, bool), np.ones(m.px.shape)
    a = learned.features(m, spot, member, beta)
    b = learned.features(disturbed(m), disturbed(spot), member, beta)
    assert tuple(a) == learned.NAMES and len(a) == 38
    for name in a:
        assert np.array_equal(a[name][:cut], b[name][:cut], equal_nan=True), name


def test_fundamentals_wait_for_their_lag_and_for_the_day_they_were_published(tmp_path, monkeypatch):
    table = tmp_path / "table.csv"
    table.write_text(
        "symbol,first_day,last_day,coinmetrics,fees\n"
        "C0,2020-07-01,2021-12-31,aaa,old@2020-07-01 new@2020-10-01\n"
        "C1,2019-01-01,2019-12-31,bbb,\n"  # another coin with the same ticker, long gone
    )
    monkeypatch.setattr(fundamentals, "TABLE", table)
    monkeypatch.setenv("ORPFLOW_DATA", str(tmp_path))
    (tmp_path / "factors").mkdir()
    first, n = int(np.datetime64("2020-07-01").astype(int)), 150
    supply = np.arange(n) + 1000.0
    rows = [
        ("supply:aaa", supply),
        ("supply:bbb", supply),
        ("fees:old", np.full(n, 10.0)),
        ("fees:new", np.full(n, 90.0)),
    ]
    t = {
        "series": [name for name, _ in rows for _ in range(n)],
        "day": np.tile(np.arange(first, first + n), len(rows)),
        "value": np.concatenate([v for _, v in rows]),
    }
    pq.write_table(pa.table(t), tmp_path / "factors" / "fundamentals.parquet")
    k = fundamentals.known(random_market(n, 2))
    # The value of day D is read at 00:00 of D + 2, which is the end of day D + 1.
    assert k["supply"][50, 0] == supply[49]
    assert np.isnan(k["supply"][:, 1]).all()
    october = 92
    assert k["fees"][october - 1, 0] == pytest.approx(10)
    assert k["fees"][october, 0] == pytest.approx(100)
    # The new product does not count as growth.
    assert k["fees_before"][october, 0] == pytest.approx(100)


def test_partly_known_scores_are_averaged_over_what_is_known():
    a, b = np.array([[1.0, np.nan, np.nan]]), np.array([[0.0, 0.5, np.nan]])
    assert mean_known([a, b])[0, :2] == pytest.approx([0.5, 0.5])
    assert np.isnan(mean_known([a, b])[0, 2])


def test_following_waits_for_days_after_the_holdout(tmp_path, monkeypatch, capsys):
    from orpflow import cli

    monkeypatch.setenv("ORPFLOW_DATA", str(tmp_path))
    (tmp_path / "factors").mkdir()
    days = np.array(["2026-11-29", "2026-11-30", "2026-12-01"], "datetime64[D]").astype(np.int64)
    rows = pa.table({"day": days, "alive": [True, True, False]})  # the last is a settlement
    pq.write_table(rows, tmp_path / "factors" / "perp_daily.parquet")
    assert cli.main(["follow"]) == 1
    assert "ends on 2026-11-30" in capsys.readouterr().out


def test_a_varied_study_keeps_only_what_the_change_does_not_touch():
    from datetime import date

    s = Study(date(2024, 6, 30))
    s.__dict__.update(m="market", forecast="forecast", costs="costs")
    cheap = s.varied(cost_scale=0.0)
    assert cheap.setup.cost_scale == 0 and cheap.m == "market" and cheap.forecast == "forecast"
    assert "costs" not in cheap.__dict__
    assert "m" not in s.varied(size=50).__dict__ and "m" not in s.varied(exec_hour=4).__dict__
    assert set(VARIED) <= set(STRATEGIES)


def test_a_reused_ticker_is_left_out_without_losing_the_coin_that_had_it(tmp_path, monkeypatch):
    from datetime import date

    monkeypatch.setenv("ORPFLOW_DATA", str(tmp_path))
    (tmp_path / "factors").mkdir()
    first = int(np.datetime64("2026-11-01").astype(int))
    names = ["ANTUSDT", "ANTUSDT.2", "XAUUSDT"]
    n = len(names)
    rows = {"contract": np.repeat(names, 3), "day": np.tile(np.arange(first, first + 3), n)}
    rows["alive"] = np.ones(3 * n, bool)
    for c in (*market.FIELDS, "px_01", "vol_01", "fund_01"):
        rows[c] = np.ones(3 * n)
    pq.write_table(pa.table(rows), tmp_path / "factors" / "perp_daily.parquet")
    m = market.load(date(2026, 11, 3), frozenset({"XAU", "ANTUSDT.2"}), first=date(2026, 11, 1))
    assert list(m.names) == ["ANTUSDT"]


def test_new_contracts_that_rest_on_weekends_are_pointed_out():
    m = random_market(60, 4)
    weekend = np.isin((m.days.astype("datetime64[D]").astype(int) + 3) % 7, (5, 6))
    rv, alive = np.full(m.px.shape, 0.002), np.ones(m.px.shape, bool)
    rv[weekend, 1:] = 0.0002
    alive[:30, 2:] = False
    m = replace(m, rv=rv, alive=alive)
    traded = np.ones(m.px.shape, bool)
    traded[:, 3] = False
    # C1 is old, C3 is not traded, and C0 moves every day.
    assert market.resting(m, traded, m.days[20]) == {"C2": 0.32}
