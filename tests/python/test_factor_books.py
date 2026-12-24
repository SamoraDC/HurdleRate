"""Costs from live books: what an order pays, when a book counts, and how it meets the model."""

import json
from datetime import UTC, date, datetime

import numpy as np
import pytest

from orpflow.factors import books


def test_an_order_takes_the_best_prices_first():
    # 100 dollars at 100, then 202 dollars at 101. The middle is 99.
    asks = np.array([[100.0, 1.0], [101.0, 2.0]])
    cost, short = books.walk(asks, 99.0, np.array([50.0, 100.0, 201.0, 302.0, 1000.0]))
    assert cost[:2] == pytest.approx([(100 / 99 - 1) * 1e4] * 2)
    assert cost[2] == pytest.approx((201 / 2 / 99 - 1) * 1e4)
    assert cost[3] == pytest.approx((302 / 3 / 99 - 1) * 1e4)
    # What the levels cannot fill pays the last price, and that is marked.
    assert cost[4] == pytest.approx((1000 / (3 + 698 / 101) / 99 - 1) * 1e4)
    assert short.tolist() == [False, False, False, False, True]


def test_selling_is_priced_like_buying():
    bids = np.array([[99.0, 1.0], [98.0, 5.0]])
    cost, _ = books.walk(bids, 100.0, np.array([10.0, 99.0 + 98.0]))
    assert cost == pytest.approx([100.0, 150.0])


def test_a_quiet_book_counts_as_long_as_it_stands():
    b = books.Books()
    b.latest["A"] = ([["99", "1000"]], [["101", "1000"]])
    b.look()
    b.look()
    b.latest["A"] = ([["99.5", "1000"]], [["100.5", "1000"]])
    b.look()
    b.latest["B"] = ([], [["1", "1"]])
    b.latest["C"] = ([["2", "9"]], [["1", "9"]])
    b.look()
    got = b.result()
    assert list(got) == ["A"] and got["A"]["looks"] == 4
    assert got["A"]["half_spread"] == pytest.approx(75.0)
    assert got["A"]["cost"][0] == pytest.approx(75.0) and got["A"]["short"][-1] == pytest.approx(1)


def test_the_recording_is_the_one_running_or_the_next():
    def at(h, m):
        return books.tonight(1, 60, datetime(2026, 12, 25, h, m, tzinfo=UTC))[0]

    assert at(0, 35) == at(1, 59) == datetime(2026, 12, 25, 1, tzinfo=UTC)
    assert at(2, 0) == datetime(2026, 12, 26, 1, tzinfo=UTC)


def test_the_same_orders_are_priced_by_the_books_and_by_the_model(tmp_path, monkeypatch):
    placed = {"100 contracts": {"AUSDT": [1200.0, 1200.0], "BUSDT": [600.0]}}
    placed["200 contracts"] = {"AUSDT": [1200.0]}
    flat = {"looks": 700, "half_spread": 2.0, "cost": [4.0] * len(books.SIZES)}
    kept = {"nights": {"2026-12-25": {"contracts": {"AUSDT": flat}}}}
    for name, x in (("ORDERS", placed), ("BOOKS", kept)):
        (tmp_path / name).write_text(json.dumps(x))
        monkeypatch.setattr(books, name, tmp_path / name)
    asked = []

    def model(contracts, nights):
        asked.append((contracts, nights))
        return {c: (np.array([1.0]), np.array([0.05])) for c in contracts}

    monkeypatch.setattr(books, "_modelled", model)
    got = books.compare((1e6,))
    assert asked == [(["AUSDT", "BUSDT"], [date(2026, 12, 25)])]
    x = got["versions"]["100 contracts"]["all"]["1000000"]
    assert (x["books"], x["at_once"], x["half_spread"]) == (4.0, 4.0, 2.0)
    assert x["model"] == pytest.approx(1 + 0.05 * np.sqrt(1200), abs=1e-3)
    assert x["ratio"] == pytest.approx(9 / (6 + 0.05 * np.sqrt(1200)), abs=1e-4)
    assert x["without_a_book"] == pytest.approx(600 / 3000)
    # Rounded up to the next twentieth: 9 / 7.73 is 1.164.
    assert got["cost_scale"] == pytest.approx(1.2)
    cheap = {"AUSDT": flat | {"cost": [0.1] * len(books.SIZES)}}
    books.BOOKS.write_text(json.dumps({"nights": {"2026-12-25": {"contracts": cheap}}}))
    assert books.compare((1e6,))["cost_scale"] == 1.0
