"""The numbers that are typed into the text, against the published results.

`orpflow report` writes the tables. The headline numbers also stand in sentences, where a new result
would leave them behind unnoticed.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from orpflow import stats
from orpflow.config import ROOT
from orpflow.factors import attribution, performance_report
from orpflow.factors import report as factors
from orpflow.factors.confidence import bills
from orpflow.performance import figures
from orpflow.studies import report

BLEND, TREES, EQUAL = "blend/boosted", "model/boosted", "model/composite"


@pytest.fixture(scope="module")
def results() -> report.Results:
    return report.load()


def text(name: str) -> str:
    """The document on one line, with plain minus signs and without the emphasis marks."""
    plain = (ROOT / name).read_text().replace("\u2212", "-").replace("**", "")
    return re.sub(r"\s+", " ", plain)


def yearly(x: np.ndarray) -> float:
    return 100 * x.mean() * stats.DAYS_PER_YEAR


def usual_sharpe(r: factors.FactorResults) -> float:
    """Sharpe ratio of the blend in the holdout without subtracting Treasury bills."""
    days, net = r.net("holdout", BLEND)
    return figures(net, np.zeros(len(net)), days)["sharpe"]


def lost_by_the_basket(results: report.Results) -> float:
    """Percent that the market basket lost over the holdout when its gains and losses compound."""
    return 100 * (1 - np.prod(1 + results.factors.net("holdout", "benchmark/market")[1]))


def test_the_front_page_quotes_the_factor_study(results):
    r, e, page = results.factors, results.evidence, text("README.md")
    net, excess = r.net("holdout", BLEND)[1], r.excess("holdout", BLEND)
    t, gate, verdict = stats.mean_test(excess), factors.gate(r, BLEND), e.verdicts[BLEND]
    below = [p < 0.05 for (family, _), p in e.adjusted.items() if family == "blend"]
    today = e.bias["only the most traded of today"]["strategies"]
    hindsight = [today[n]["holdout"]["net"] for n in (TREES, BLEND)]
    trees, equal = (yearly(r.net("holdout", n)[1]) for n in (TREES, EQUAL))
    smart, plain = (stats.sharpe(r.excess("holdout", n)) for n in (TREES, EQUAL))
    early = [yearly(factors._common(r, n)) for n in (TREES, EQUAL)]
    facts, coins = e.bias["published"]["facts"], e.attribution["holdout"]["coins"]
    for claim in (
        f"returned {yearly(net):.1f}% a year after costs",
        f"with a Sharpe ratio of {stats.sharpe(excess):.2f}",
        f"a maximum drawdown of {100 * factors.drawdown(net):.1f}%",
        f"Bitcoin fell {-100 * coins['BTCUSDT']:.0f}%",
        f"In excess of them it made {yearly(excess):.1f}% a year, with a 95% interval from "
        f"{100 * t.lo * 365:.0f}% to {100 * t.hi * 365:+.0f}%",
        f"from {facts['contracts']} perpetuals, {facts['gone']} of them since delisted",
        f"Without it the blend has a Sharpe ratio of {usual_sharpe(r):.2f}",
        f"The blend has {gate['deflated']:.2f}, and the stricter formula",
        f"The blend has {gate['overfitting']:.2f}. And the 95% interval",
        f"the search with {len(e.search.keys)} configurations",
        f"a p-value of {verdict.p_whole:.3f}. Only {sum(below)} of its {len(below)} variants",
        f"Boosted trees made {trees:.1f}% a year with a Sharpe ratio of {smart:.2f}",
        f"four groups of factors made {equal:.1f}% with {plain:.2f}",
        f"with {early[0]:.0f}% a year against {early[1]:.0f}%",
        f"would have shown {100 * hindsight[0]:.0f}% a year in the holdout instead of {trees:.0f}%",
        f"The blend would have shown {100 * hindsight[1]:.1f}% instead of {yearly(net):.1f}%",
    ):
        assert claim in page, claim
    assert "basket of the traded contracts lost about half its value" in page
    assert lost_by_the_basket(results) == pytest.approx(50, abs=5)


def test_the_front_page_quotes_the_order_flow_study(results):
    page = text("README.md")
    h = [results.split("holdout")[s] for s in results.symbols]
    ic = [np.mean(s["signal"]["horizon"]["5"]["ic"]) for s in h]
    saved = [np.mean(s["strategies"][report.timed()]["saving_bps_base"]) for s in h]
    assert f"coefficient of {min(ic):.2f} to {max(ic):.2f}" in page
    assert f"saves {min(saved):.1f} to {max(saved):.1f} basis points" in page
    gross = [
        np.mean(s["strategies"][n]["gross_bps"])
        for s in h
        for n in report.standalone_names(results)
        if n.startswith("taker/")
    ]
    fees = sorted(tier.taker for tier in report.fees())
    assert f"earns at most {max(gross):.1f} basis points before fees" in page
    assert f"the taker fee is {fees[0]:.1f} to {fees[-1]:.0f}" in page
    cases = [
        np.mean(s["strategies"][n][f"net_usd_{tier.name}"])
        for s in h
        for n in report.standalone_names(results)
        for tier in report.fees()
    ]
    lost = sum(x < 0 for x in cases)
    assert f"Of {len(cases)} combinations of strategy, coin and fee tier, {lost} lost money" in page


def test_the_factor_note_quotes_its_results(results):
    r, e, note = results.factors, results.evidence, text("docs/factors.md")
    net = r.net("holdout", BLEND)[1]
    grown = 100 * (np.prod(1 + net) ** (365 / len(net)) - 1)
    turnover = r.holdout["strategies"][BLEND]["yearly"]["turnover"]
    coins = e.attribution["holdout"]["coins"]
    for claim in (
        f"returned {yearly(net):.1f}% a year after costs",
        f"the two are {usual_sharpe(r):.2f} and {stats.sharpe(r.excess('holdout', BLEND)):.2f}",
        f"compounded it lost {lost_by_the_basket(results):.0f}% over the holdout",
        f"Bitcoin alone fell {-100 * coins['BTCUSDT']:.0f}% over those months, "
        f"and Ether {-100 * coins['ETHUSDT']:.0f}%",
        f"{grown:.1f}% a year instead of {yearly(net):.1f}%",
        f"about {turnover:.0f} times its capital a year",
    ):
        assert claim in note, claim
    ic = [np.mean(e.attribution[s]["rank_ic"]) for s in factors.SPLITS]
    assert "It is as high in the holdout as in development" in note and ic[1] >= ic[0]


def test_the_factor_note_explains_mean_reversion_correctly(results):
    note = text("docs/factors.md")
    week, day = (
        [results.factors.split(s)["strategies"][name]["yearly"] for s in factors.SPLITS]
        for name in ("reversal/week", "reversal/quiet_day")
    )
    assert "the weekly version lost money even before costs" in note
    assert all(y["price"] + y["funding"] < 0 for y in week)
    dev, holdout = (100 * (y["price"] + y["funding"]) for y in day)
    assert f"earned {dev:.0f}% a year before costs in development and {holdout:.0f}% in" in note
    costs = sorted(100 * (y["fees"] + y["spread"] + y["impact"]) for y in day)
    assert f"costs take {costs[0]:.0f}% to {costs[1]:.0f}% of the capital a year" in note


def test_what_is_said_about_the_other_side(results):
    e, page, note = results.evidence, text("README.md"), text("docs/factors.md")
    parts = e.attribution["holdout"]["parts"]
    trees, trend, carry = (100 * parts[n]["net"] for n in attribution.PARTS)
    whole = 100 * parts[BLEND]["net"]
    assert trees + trend + carry == pytest.approx(whole, abs=0.02)
    assert f"Boosted trees, {trees:.1f} of the {whole:.1f} points" in page
    assert f"Time-series trend, {trend:.1f} points" in page
    assert f"Cash and carry, {carry:.1f} points" in page
    small = stats.sharpe(results.factors.excess("holdout", TREES))
    large = results.factors.holdout["variants"][TREES]["50 million dollars"]["sharpe"]
    assert f"falls from {small:.2f} to {large:.2f}" in page
    assert f"falls from {small:.2f} with one million dollars to {large:.2f} with fifty" in note


def test_what_leverage_is_said_to_cost(results):
    e, page, note = results.evidence, text("README.md"), text("docs/factors.md")
    paid = e.attribution["funding"]
    first, last = (100 * paid[y]["coin"] for y in ("2021", "2026"))
    cost = f"{first:.0f}% a year in 2021"
    assert f"staying long Bitcoin cost {cost} and {last:.0f}% in 2026, less than" in page
    assert f"In 2021 it was {first:.0f}% a year on Bitcoin while Treasury bills paid" in note
    assert f"Funding on Bitcoin fell from {cost} to about the yield of Treasury bills" in note
    days = np.arange(np.datetime64("2026-01-01"), np.datetime64(e.attribution["last"]) + 1)
    assert last < 100 * bills(results.factors, days).mean() * stats.DAYS_PER_YEAR


def test_what_the_explanation_predicts(results):
    e, page, note = results.evidence, text("README.md"), text("docs/factors.md")
    again = [e.attribution[s]["buying_goes_on"] for s in factors.SPLITS]
    assert f"is {again[0]:.2f} in development and {again[1]:.2f} in the holdout" in note
    waits = [performance_report.risk_figures(e, s, "trend/horizons") for s in factors.SPLITS]
    longest = f"went {max(w['longest_wait'] for w in waits):.0f} days without a new high"
    assert longest in page and longest in note
    _, series, weeks = factors.worst_weeks(results.factors, 8)
    trend = 100 * series["trend/horizons"]
    each = [trend[k : k + 7].sum() for k in weeks]
    share = f"brought {sum(each[:5]):.0f} of"
    assert f"{share} its {trend.sum():.0f} points since July 2021" in page
    assert f"{share} the {trend.sum():.0f} points that it has made since July 2021" in note
    assert f"In the next three it lost {-sum(each[5:]):.0f}." in note
    avoided = yearly(results.factors.net("holdout", "factor/low_max")[1])
    assert f"It lost {-avoided:.0f}% a year in the holdout" in note
