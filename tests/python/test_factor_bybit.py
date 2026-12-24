"""Buying pressure from another exchange: what is read, what is matched, and what is compared."""

import gzip
import http.client
import io
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest
from test_factors import make_market

from orpflow.factors import bybit

HEADER = "timestamp,symbol,side,size,price,tickDirection,trdMatchID,grossValue,homeNotional"
HEADER += ",foreignNotional"
DAY = np.datetime64("2025-06-10")
MIDNIGHT = 1749513600


def a_file(*trades, header=HEADER):
    rows = [f"{t},AUSDT,{side},1,{price},PlusTick,x,1,1,{usd}" for t, side, price, usd in trades]
    return gzip.compress("\n".join([header, *rows]).encode())


def test_a_day_is_added_up_by_the_side_of_the_taker():
    raw = a_file(
        (MIDNIGHT + 5, "Buy", 2.0, 100.0),
        (MIDNIGHT + 86399.9, "Sell", 2.5, 40.0),
        (MIDNIGHT + 7.25, "Buy", 2.1, 1.5),
    )
    got = bybit.day_totals(raw, DAY)
    assert got == {"buy": 101.5, "total": 141.5, "trades": 3, "price": 2.5}
    # Newer files have one more column.
    extra = a_file((MIDNIGHT, "Sell", 1.0, "3.0,0"), header=HEADER + ",RPI")
    assert bybit.day_totals(extra, DAY)["total"] == 3.0


@pytest.mark.parametrize("t", [MIDNIGHT - 1, MIDNIGHT + 86400])
def test_trades_of_another_day_are_an_error(t):
    with pytest.raises(ValueError, match="another day"):
        bybit.day_totals(a_file((t, "Buy", 1.0, 1.0)), DAY)


def test_a_reply_that_is_cut_short_is_asked_for_again(monkeypatch):
    class Reply(io.BytesIO):
        def __init__(self, body=b""):
            super().__init__(body)
            self.headers = {"Content-Length": "4"}

    class Broken(Reply):
        def read(self, *_):
            raise http.client.IncompleteRead(b"ab", 2)

    replies = [Broken(), Reply(b"ab"), ConnectionResetError(), Reply(b"abcd")]

    def urlopen(*_, **__):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(bybit.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(bybit.time, "sleep", lambda _: None)
    assert bybit._get("https://example.com/a") == b"abcd" and not replies


def test_names_mean_the_coin_and_not_the_unit():
    same = ("1000SHIBUSDT", "SHIB1000USDT", "SHIBUSDT", "1000000SHIBUSDT", "SHIBUSDT.2")
    assert {bybit.coin(n) for n in same} == {"SHIB"}
    assert bybit.coin("1MBABYDOGEUSDT") == bybit.coin("1000000BABYDOGEUSDT") == "BABYDOGE"
    assert bybit.coin("1INCHUSDT") == "1INCH" and bybit.coin("C98USDT") == "C98"


def test_only_the_days_behind_a_signal_are_needed():
    member = np.zeros((80, 2), bool)
    member[50, 0] = True
    got = bybit.needed(member)
    assert np.flatnonzero(got[:, 0]).tolist() == list(range(21, 51)) and not got[:, 1].any()


def test_another_coin_under_the_same_name_is_left_out():
    m = make_market(np.full((20, 3), 10.0))
    s = SimpleNamespace(m=m)

    def lines(name, price):
        return [
            {"contract": name, "day": str(d), "buy": 1.0, "total": 3.0, "price": p}
            for d, p in zip(m.days, np.broadcast_to(price, 20), strict=True)
        ]

    odd = np.full(20, 0.0101)
    odd[4] = 0.02
    buy, total = bybit.flows(s, [*lines("C0", odd), *lines("C1", 7.0), *lines("C2", 10.0)[:5]])
    # Quoted per thousand coins, and one day on which something was wrong.
    assert np.flatnonzero(~np.isfinite(buy[:, 0])).tolist() == [4]
    assert (
        np.isnan(total[:, 1]).all()
        and np.isfinite(total[:, 2]).tolist() == [True] * 5 + [False] * 15
    )


def test_the_same_trades_give_the_same_result(monkeypatch):
    """Fed with the trades of the first exchange, the test has to find no difference at all."""
    from orpflow.factors import study

    rng = np.random.default_rng(0)
    px = 10 * np.exp(np.cumsum(rng.normal(0, 0.03, (160, 30)), axis=0))
    volume = rng.uniform(5e7, 5e8, px.shape)
    m = make_market(px, volume=volume, taker_buy=volume * rng.uniform(0.4, 0.6, px.shape))
    m = bybit.replace(m, days=np.datetime64("2022-01-01") + np.arange(160))
    s = study.Study(date(2022, 6, 9))
    s.__dict__["m"] = m
    monkeypatch.setattr(bybit, "bill_yield", lambda days: np.zeros(len(days)))
    same = bybit.compare(s, m.taker_buy, m.volume)
    assert same["binance"] == same["bybit"] and same["results_alike"] == 1.0
    assert same["signals_alike"] == 1.0 and same["first"] == "2022-03-01"
    assert same["contracts"] == same["universe"] == 30
    # The unit of the dollars does not matter, and other trades give another result.
    assert bybit.compare(s, 7 * m.taker_buy, 7 * m.volume)["bybit"] == same["bybit"]
    other = bybit.compare(s, volume * rng.uniform(0.4, 0.6, px.shape), m.volume)
    assert other["binance"] == same["binance"] and abs(other["signals_alike"]) < 0.1
