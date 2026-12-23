"""A synthetic day through ingest, the tick store and the feature panel."""

from __future__ import annotations

import zipfile
from datetime import date

import numpy as np
import pytest

from orpflow.data import ingest as ingest_module
from orpflow.data.ingest import ingest, store_path
from orpflow.data.store import load_day
from orpflow.studies import dataset

DAY = date(2025, 3, 4)
T0 = 1_741_046_400_000
BOOK_HEADER = (
    "update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,"
    "transaction_time,event_time\n"
)
TRADE_HEADER = (
    "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
)


def write_day(tmp_path, monkeypatch, quotes, trades):
    """``quotes`` rows are (ts, bid tick, ask tick); ``trades`` rows (ts, tick, is_buyer_maker)."""
    monkeypatch.setenv("ORPFLOW_DATA", str(tmp_path))
    book = "".join(
        f"{i},{b / 10:.1f},1.0,{a / 10:.1f},2.0,{t},{t + 3}\n" for i, (t, b, a) in enumerate(quotes)
    )
    tape = "".join(f"{i},{p / 10:.1f},0.5,1,1,{t},{m}\n" for i, (t, p, m) in enumerate(trades))
    texts = {"bookTicker": BOOK_HEADER + book, "aggTrades": TRADE_HEADER + tape}

    def fake_fetch(kind, symbol, day, raw_dir):
        raw_dir.mkdir(parents=True, exist_ok=True)
        path = raw_dir / f"{symbol}-{kind}-{day}.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("x.csv", texts[kind])
        return path

    monkeypatch.setattr(ingest_module, "fetch", fake_fetch)
    for kind in texts:
        ingest(kind, "BTCUSDT", DAY)


def test_round_trip_and_quote_lookup(tmp_path, monkeypatch):
    # Two quotes share a timestamp: the later update must win.
    quotes = [(T0 + 10, 1000, 1001), (T0 + 20, 1002, 1003), (T0 + 20, 1004, 1006)]
    quotes.append((T0 + 50, 1010, 1011))
    write_day(tmp_path, monkeypatch, quotes, [(T0 + 15, 1001, "false"), (T0 + 45, 1000, "true")])
    d = load_day("BTCUSDT", DAY)
    assert [a.dtype for a in d.quotes] == [np.int64] + [np.int32] * 4
    assert [a.dtype for a in d.trades] == [np.int64, np.int32, np.int32, np.int8]
    assert d.quotes[0].tolist() == [T0 + 10, T0 + 20, T0 + 20, T0 + 50]
    assert d.quotes[2].tolist() == [1000] * 4 and d.quotes[4].tolist() == [2000] * 4
    assert d.trades[1].tolist() == [1001, 1000] and d.trades[3].tolist() == [1, -1]
    assert not list((tmp_path / "raw").glob("*.zip"))

    times = T0 + np.array([-(10**9), 9, 10, 11, 19, 20, 21, 49, 50, 51, 10**9])
    bid, ask = d.quote_at(times)
    nan = np.nan
    np.testing.assert_array_equal(
        bid, [nan, nan, 1000, 1000, 1000, 1004, 1004, 1004, 1010, nan, nan]
    )
    np.testing.assert_array_equal(
        ask, [nan, nan, 1001, 1001, 1001, 1006, 1006, 1006, 1011, nan, nan]
    )
    np.testing.assert_array_equal(d.mid_at(times), (bid + ask) / 2)
    assert float(d.mid_at(np.int64(T0 + 20))) == 1005.0


def test_finished_days_are_not_fetched_again(tmp_path, monkeypatch):
    write_day(tmp_path, monkeypatch, [(T0, 1000, 1001), (T0 + 1, 1000, 1001)], [(T0, 1000, "true")])
    monkeypatch.setattr(ingest_module, "fetch", lambda *a: pytest.fail("fetched again"))
    assert ingest("bookTicker", "BTCUSDT", DAY)["rows"] == 2
    assert store_path("bookTicker", "BTCUSDT", DAY).is_relative_to(tmp_path)


def test_a_missing_day_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setenv("ORPFLOW_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="ingest"):
        load_day("BTCUSDT", DAY)


def test_panel_returns_start_after_the_latency_and_end_at_the_day(tmp_path, monkeypatch):
    g = np.random.default_rng(5)
    n = 1000 * 4
    ts = T0 + np.arange(n) * 250 + 7
    bid = 100_000 + np.cumsum(g.integers(-3, 4, n))
    write_day(
        tmp_path,
        monkeypatch,
        list(zip(ts.tolist(), bid.tolist(), (bid + 1).tolist(), strict=True)),
        [(int(t), int(b), "true") for t, b in zip(ts[::3], bid[::3], strict=True)],
    )
    p = dataset.load("BTCUSDT", (DAY,))
    assert len(p.ts) > 300 and p.ts[0] >= ts[0] + 600_000
    assert (p.ts % dataset.GRID_MS == 0).all()

    def mid(t):
        i = np.searchsorted(ts, t, side="right") - 1
        return np.where(t <= ts[-1], bid[i] + 0.5, np.nan)

    for (latency, horizon), got in p.returns.items():
        start = mid(p.ts + latency)
        want = (mid(p.ts + latency + horizon * 1000) / start - 1) * 1e4
        np.testing.assert_allclose(got, want.astype(np.float32), rtol=1e-6, equal_nan=True)
    assert np.isnan(p.returns[100, 300][-100:]).all()
