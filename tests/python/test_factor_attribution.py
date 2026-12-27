"""Where the results come from, on forecasts and books that are made up here."""

import numpy as np
import pytest
from test_factors import make_market

from orpflow.factors import attribution
from orpflow.factors.premia import holding_return
from orpflow.factors.simulate import Costs, simulate
from orpflow.factors.study import Result


def test_the_rank_ic_knows_a_perfect_forecast_from_noise():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(200, 60))
    assert attribution.rank_ic(np.exp(y), y) == pytest.approx(np.ones(200))
    assert attribution.rank_ic(-y, y) == pytest.approx(-np.ones(200))
    assert abs(attribution.rank_ic(rng.normal(size=y.shape), y).mean()) < 0.03
    y[0, 25:] = np.nan
    assert np.isnan(attribution.rank_ic(y, y)[0]), "too few contracts for a correlation"


def test_fifths_run_from_the_lowest_forecast_to_the_highest():
    rank = np.tile(np.linspace(-1, 1, 50), (3, 1))
    outcome = np.tile(np.repeat([-0.02, -0.01, 0.0, 0.01, 0.02], 10), (3, 1))
    assert attribution.by_fifth(rank, outcome) == pytest.approx([-0.02, -0.01, 0.0, 0.01, 0.02])


def test_the_two_sides_add_up_to_the_book_without_the_market():
    rng = np.random.default_rng(1)
    px = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (40, 6)), axis=0))
    m = make_market(px)
    w = np.tile([0.2, 0.1, 0.1, -0.2, -0.1, -0.1], (40, 1))
    free = Costs(np.zeros((40, 6)), lambda day, dollars: np.zeros(6), 0.0, 1.0)
    book = simulate(m, w, free, capital=1000)
    member, beta = np.ones((40, 6), bool), np.ones((40, 6))
    sides = attribution.by_side(book, holding_return(m), member, beta)
    # The dollars are neutral right after each trade, so the market cancels out in the sum.
    assert sides.sum(axis=1)[:-2] == pytest.approx(book.net[2:], abs=1e-12)
    # A market that moves as one leaves nothing for either side.
    flat = make_market(np.tile(50 * np.exp(np.cumsum(rng.normal(0, 0.02, 40)))[:, None], (1, 6)))
    book = simulate(flat, w, free, capital=1000)
    assert attribution.by_side(book, holding_return(flat), member, beta) == pytest.approx(
        np.zeros((40, 2)), abs=1e-12
    )


def test_concentration_of_a_profit_worked_out_by_hand():
    by_contract = np.zeros((4, 5))
    by_contract[0] = [5, 1, 1, -2, 0]
    by_contract[2] = [5, 0, 0, 0, 0]
    out = attribution.concentration(by_contract, np.array([[0.1, -0.3]]), count=1)
    assert (out["contracts"], out["with_profit"]) == (4, 0.75)
    assert (out["best_contracts"], out["worst_contracts"], out["best_days"]) == (1.0, -0.2, 0.5)
    assert out["largest_position"] == 0.3


def test_a_price_change_counts_from_the_close_before_the_first_day():
    close = np.array([100.0, 80.0, 90.0, 120.0])
    assert attribution.change(close, 1, 3) == 0.2
    assert attribution.change(close, 2, 2) == 0.125


def test_what_longs_paid_is_a_yearly_rate_of_the_universe():
    days = np.arange(np.datetime64("2020-12-31"), np.datetime64("2022-01-01"))
    funding = np.tile([0.001, -0.002, 0.0005, 9.0], (len(days), 1))
    member = np.tile([True, True, True, False], (len(days), 1))
    out = attribution.paid_by_longs(funding, member, days, coin=0)
    assert list(out) == ["2021"], "2020 is not a whole year of the study"
    assert out["2021"]["coin"] == pytest.approx(0.365)
    assert out["2021"]["median"] == pytest.approx(0.1825), "the contract outside does not count"
    assert out["2021"]["longs_pay"] == pytest.approx(2 / 3, abs=1e-4)


def test_a_signal_that_goes_on_is_told_from_one_that_does_not():
    rng = np.random.default_rng(2)
    lasting = np.tile(rng.normal(size=60), (40, 1))
    member = np.ones((40, 60), bool)
    assert np.nanmean(attribution.goes_on(lasting, member)) == pytest.approx(1)
    assert (
        abs(np.nanmean(attribution.goes_on(rng.normal(size=(400, 60)), np.ones((400, 60), bool))))
        < 0.03
    )
    assert np.isnan(attribution.goes_on(lasting, member)[-7:]).all(), (
        "nothing is known after the end"
    )


def test_the_sources_of_a_return_add_up_to_it():
    rng = np.random.default_rng(3)
    px = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (30, 4)), axis=0))
    w = np.tile([0.3, 0.2, -0.3, -0.2], (30, 1))
    costs = Costs(np.full((30, 4), 5.0), lambda day, dollars: np.full(4, 3.0), 4.0, 1.0)
    books = tuple(simulate(make_market(px), share * w, costs, capital=1000) for share in (0.5, 1))
    use = np.arange(30) > 4
    out = attribution.sources(Result(books), use)
    net = sum(b.net[use].mean() for b in books) * 365
    assert out["net"] == pytest.approx(net, abs=1e-4) and out["costs"] < 0
    assert out["net"] == pytest.approx(out["price"] + out["funding"] + out["costs"], abs=2e-4)
