"""The tables of the factor study, on results that are made up here."""

import numpy as np
import pytest

from orpflow.factors import report
from orpflow.factors.strategies import STRATEGIES
from orpflow.factors.suite import LEANINGS, VARIANTS, VARIED

PARTS = ("price", "funding", "fees", "spread", "impact", "turnover")


def results(mean_dev=5.0, mean_holdout=5.0, seed=0) -> report.FactorResults:
    """Daily returns in basis points: 50 of noise, and a mean for the two main strategies."""
    rng = np.random.default_rng(seed)

    def split(first, days, mean):
        strategies = {}
        for name in STRATEGIES:
            x = rng.normal(0, 50, days) + (mean if name in VARIED else 0)
            yearly = dict.fromkeys(
                ("price", "funding", "fees", "spread", "impact", "turnover"), 0.01
            )
            strategies[name] = {"first": first, "net_bps": x.tolist(), "yearly": yearly}
        variants = {n: {v: {"sharpe": 1.0} for v in VARIANTS} for n in VARIED}
        months = np.arange(np.datetime64(first[:7]), np.datetime64("2027-01"))
        bills = {str(m): 0.04 for m in months}
        explain = {"leanings": {n: [0.2, -0.2] for n in LEANINGS}}
        explain["rise_and_buying"] = [[0.01, 0.0, -0.01]] * 3
        explain["by_size"] = {"1 to 20": 0.1, "21 to 50": 0.0}
        factors = [n.removeprefix("factor/") for n in STRATEGIES if n.startswith("factor/")]
        slopes = {n: rng.normal(0, 1, days).tolist() for n in factors}
        out = {"first": first, "bills": bills, "strategies": strategies, "variants": variants}
        return out | {"explain": explain, "slopes": slopes}

    dev = split("2021-07-01", 1096, mean_dev)
    return report.FactorResults(dev, split("2024-07-01", 883, mean_holdout))


def test_every_strategy_has_a_name_and_a_group():
    assert set(report.NAMES) == set(STRATEGIES)
    grouped = [n for n in report.NAMES for g in report.GROUPS.values() if n.startswith(g)]
    assert sorted(grouped) == sorted(report.NAMES)


def decided(mean_dev, mean_holdout) -> list[dict]:
    made_up = (results(mean_dev, mean_holdout, seed) for seed in range(12))
    return [report.gate(r, "blend/boosted") for r in made_up]


def test_only_a_strategy_that_repeats_itself_in_the_holdout_is_promoted():
    # A mean of 13 against 50 of noise is a Sharpe ratio of 4.5 above the bills.
    assert np.mean([g["promoted"] for g in decided(13, 13)]) > 0.8
    failed = decided(13, 0)
    assert np.mean([g["deflated"] > 0.95 for g in failed]) > 0.8
    assert np.mean([g["promoted"] for g in failed]) < 0.2
    assert not any(g["promoted"] for g in decided(0, 0))


def test_the_yield_of_treasury_bills_is_subtracted():
    r = results()
    net, excess = r.net("holdout", "blend/boosted")[1], r.excess("holdout", "blend/boosted")
    assert net - excess == pytest.approx(np.full(len(net), 0.04 / 365))


def test_drawdown_is_the_largest_fall_from_a_peak():
    assert report.drawdown(np.array([0.1, -0.05, -0.1, 0.2, -0.01])) == pytest.approx(0.15)
    assert report.drawdown(np.array([-0.1, -0.1])) == pytest.approx(0.2)


def test_the_worst_weeks_are_found_and_do_not_overlap():
    r = results()
    market = r.holdout["strategies"]["benchmark/market"]["net_bps"]
    market[100:107] = [-1000.0] * 7
    # A week that runs across the border of the two periods.
    r.dev["strategies"]["benchmark/market"]["net_bps"][-3:] = [-900.0] * 3
    market[:4] = [-900.0] * 4
    rows = report.crash_rows(r)[1]
    assert rows[0][:2] == ["9 Oct to 15 Oct 2024", "-70.0%"]
    assert rows[1][:2] == ["28 Jun to 4 Jul 2024", "-63.0%"]
    assert len({row[0] for row in rows}) == 8


def test_all_rows_of_the_front_page_cover_the_same_days():
    r = results()
    early = r.dev["strategies"]["factor/momentum"]
    early["first"], early["net_bps"] = "2021-06-01", [1e4] * 30 + early["net_bps"]
    assert report._common(r, "factor/momentum") == pytest.approx(
        np.array(early["net_bps"][30:]) / 1e4
    )


@pytest.mark.parametrize("rows", report.ROWS.values(), ids=report.ROWS)
def test_tables_are_rectangular(rows):
    header, body = rows(results())
    assert body and all(len(row) == len(header) for row in body)


def test_the_figure_can_be_drawn(tmp_path):
    import matplotlib

    matplotlib.use("svg")
    report.growth_figure(results(), tmp_path / "f.svg")
    assert (tmp_path / "f.svg").read_text().rstrip().endswith("</svg>")
