"""The search repeated, the walk-forward allocation, and the robustness tests."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from test_factors import make_market

from orpflow import stats
from orpflow.factors import (
    allocate,
    bias,
    confidence,
    evidence,
    evidence_report,
    performance_report,
    report,
    trials,
)
from orpflow.factors.market import universe
from orpflow.factors.simulate import Costs, simulate
from orpflow.factors.strategies import STRATEGIES
from orpflow.factors.study import Result
from orpflow.snooping import selection

FREE = Costs(np.zeros((9, 2)), lambda day, dollars: np.zeros(2), 0.0, 1.0)


def test_small_orders_are_whole_multiples_and_any_position_can_be_closed():
    m = make_market(np.full((9, 2), 50.0))
    w = np.zeros((9, 2))
    w[1:] = [0.0034, 0.0126]
    w[5:] = 0.0
    book = simulate(m, w, FREE, capital=1000, least=np.array([5.0, 5.0]))
    # 3.40 dollars round to one order of 5, and 12.60 to three of them.
    assert book.holdings[2] * 1000 == pytest.approx([5, 15])
    assert book.holdings[6] == pytest.approx([0, 0])
    assert simulate(m, w / 2, FREE, 1000, least=np.array([5.0, 5.0])).holdings[2, 0] == 0


def test_every_headline_strategy_is_one_of_the_trials():
    for name, (family, trial) in trials.REGISTERED.items():
        run, setup = evidence.headline(name)
        assert run in STRATEGIES.values() and trial in trials.FAMILIES[family]
        assert setup == trials.FAMILIES[family][trial].setup
    assert sum(map(len, trials.FAMILIES.values())) > 250


def test_the_table_of_trials_survives_a_round_trip(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    days = np.datetime64("2024-01-01") + np.arange(3)
    x = np.array([np.nan, 1.25, -2.5], np.float32)
    pq.write_table(pa.table({"day": days, "a: b, held 7": x}), tmp_path / "t.parquet")
    got, families = trials.read(tmp_path / "t.parquet")
    assert (got.astype("datetime64[D]") == days).all()
    assert families["a"]["b, held 7"] == pytest.approx(x.astype(float) / 1e4, nan_ok=True)


def test_the_allocation_has_no_look_ahead():
    rng = np.random.default_rng(0)
    days = np.datetime64("2020-01-01") + np.arange(1200)
    net, bills = rng.normal(3e-4, 0.01, (1200, 4)), np.full(1200, 1e-4)
    for rule in (allocate.winners, allocate.largest_gain, allocate.best_so_far):
        out, shares = allocate.follow(net, bills, days, rule)
        changed = net.copy()
        cut = int(np.flatnonzero(days == np.datetime64("2022-06-01"))[0])
        # The result of the last day of May is not known when the shares of June are chosen.
        changed[cut - 1 :] = 0.5
        assert np.array_equal(
            allocate.follow(changed, bills, days, rule)[1][: cut + 1], shares[: cut + 1]
        )
        assert np.isnan(out[:365]).all() and np.isfinite(out[400:]).all()


def test_idle_money_earns_the_bills_and_moving_it_costs():
    days = np.datetime64("2020-01-01") + np.arange(800)
    net = np.column_stack([np.full(800, -1e-3), np.full(800, 1e-3)])
    net += np.random.default_rng(0).normal(0, 1e-5, net.shape)
    bills = np.full(800, 1e-4)
    out, shares = allocate.follow(net, bills, days, allocate.winners)
    first = int(np.flatnonzero(np.isfinite(out))[0])
    assert (shares[first:] == [0, 1]).all()
    assert out[first] == pytest.approx(net[first, 1] - 0.003)
    assert out[first + 1 :] == pytest.approx(net[first + 1 :, 1])
    out, shares = allocate.follow(net[:, :1], bills, days, allocate.winners)
    assert (shares == 0).all() and out[first:] == pytest.approx(bills[first:])


def test_leverage_can_be_charged_the_bill_rate():
    days = np.datetime64("2020-01-01") + np.arange(800)
    net, bills = np.full((800, 1), 1e-3), np.full(800, 1e-4)
    free, _ = allocate.follow(net, bills, days, lambda past: np.array([2.0]))
    paid, _ = allocate.follow(net, bills, days, lambda past: np.array([2.0]), borrow=True)
    assert free[500] == pytest.approx(2e-3) and paid[500] == pytest.approx(2e-3 - 1e-4)


def test_the_largest_gain_stays_within_its_limits_and_no_random_shares_beat_it():
    rng = np.random.default_rng(1)
    daily = np.array([0.02, 0.10, 0.15, 0.15]) / np.sqrt(365)
    past = rng.normal(0, 1, (900, 4)) * daily + np.array([0.03, 0.10, 0.25, -0.1]) / 365
    w = allocate.largest_gain(past)
    mean, cov = past.mean(axis=0) * 365, np.cov(past, rowvar=False) * 365
    cov = 0.5 * cov + 0.5 * np.diag(np.diag(cov))
    assert w @ cov @ w <= 0.15**2 * 1.0001 and w.sum() <= 2.0001 and w[3] < 1e-6
    tries = rng.dirichlet(np.ones(5), 200_000)[:, :4] * 2
    allowed = np.einsum("ij,jk,ik->i", tries, cov, tries) <= 0.15**2
    assert w @ mean >= (tries[allowed] @ mean).max() - 1e-6
    assert not allocate.largest_gain(-np.abs(past)).any()


def test_a_placebo_keeps_every_day_and_loses_every_name():
    y = np.random.default_rng(0).normal(size=(50, 40))
    y[:, 5] = np.nan
    z = evidence.shuffled(y, 1)
    assert np.isnan(z[:, 5]).all()
    assert np.sort(z, axis=1) == pytest.approx(np.sort(y, axis=1), nan_ok=True)
    assert abs(np.corrcoef(y[:, 6:].ravel(), z[:, 6:].ravel())[0, 1]) < 0.1


def test_a_fit_does_not_see_the_weeks_around_what_it_forecasts():
    groups = evidence.parts(100, 1100)
    assert (groups[0].start, groups[-1].stop, len(groups)) == (100, 1100, 10)
    use = evidence.seen(groups, (3, 7), 50, 1200)
    # Days before the first part are only there to learn from.
    assert not use[:50].any() and use[50:392].all() and not use[1100:].any()
    # Part 3 is [400, 500). The target of day 392 ends on day 400.
    assert use[391] and not use[392:536].any() and use[536]
    assert use.sum() == 1050 - 2 * (100 + 8 + 8 + 28)


def test_every_path_covers_the_history_once_with_forecasts_from_other_fits():
    groups = evidence.parts(0, 100)
    found = {}
    for i, pick in enumerate(combinations(range(10), 2)):
        found[pick] = np.full((100, 1), np.nan)
        for k in pick:
            found[pick][groups[k]] = i
    paths = evidence.paths(found, groups)
    assert len(paths) == 9 and all(np.isfinite(p).all() for p in paths)
    # No forecast is used twice.
    used = [(g, p[rows][0, 0]) for p in paths for g, rows in enumerate(groups)]
    assert len(set(used)) == 90


@pytest.fixture
def made_up(monkeypatch):
    """Two years of development and one of holdout. Only taker imbalance earns anything."""
    rng = np.random.default_rng(0)
    days = np.datetime64("2022-07-01") + np.arange(1096)
    monkeypatch.setattr(confidence, "LATEST_START", days[30])
    families = {}
    for family, name in trials.REGISTERED.values():
        table = {name: rng.normal(0, 0.008, 1096), "other": rng.normal(0, 0.008, 1096)}
        families[family] = {**families.get(family, {}), **table}
    for x in families["flow"].values():
        x += 0.0016
    changes = (*evidence_report.HOURS, *evidence_report.WEIGHTS, *evidence_report.OTHERS)
    blend = trials.REGISTERED["blend/boosted"][1]
    for family, names in (
        ("blend", [f"{blend}, {c}" for c in changes]),
        ("learned", [*changes, *evidence_report.WITHOUT]),
    ):
        families[family] |= {
            n: rng.normal(0, 0.008, 1096) for n in names if n not in families[family]
        }
    monkeypatch.setattr(trials, "read", lambda: (days, families))
    monkeypatch.setitem(allocate.RULES, "history_days", 200)

    def split(rows):
        first = str(days[rows][0])
        found = {
            name: {"first": first, "net_bps": (1e4 * families[f][n][rows]).tolist()}
            for name, (f, n) in trials.REGISTERED.items()
        }
        found["benchmark/market"] = {"first": first, "net_bps": rng.normal(0, 200, rows.sum())}
        months = np.unique(days[rows].astype("datetime64[M]"))
        return {"first": first, "bills": {str(m): 0.0 for m in months}, "strategies": found}

    border = days < np.datetime64("2024-07-01")
    ratio = {"before": 1.0, "after": 0.5}
    accounts = [
        {
            "strategy": n,
            "capital": c,
            "times": t,
            "first": "2022-07-01",
            "net_bps": rng.normal(5, 50, 1096).tolist(),
        }
        for n, t in [(n, 1) for n in evidence.FUNDED] + [("blend/boosted", 2)]
        for c in (1e4, 1e5)
    ]
    checks = {
        "model": ratio,
        "placebos": [ratio] * 3,
        "cross_validation": {"paths": [ratio] * 2, "splits": [ratio] * 4},
        "delays": {"blend/boosted": {"0": ratio, "1": ratio, "7": ratio}},
        "costs": {"blend/boosted": {k: {"net": 0.1, "sharpe": 1.0} for k in ("1", "2")}},
        "accounts": accounts,
    }
    results = report.FactorResults(split(border), split(~border))
    cell = {"net": 0.1, "sharpe": 1.0, "worse_end": 0.09}
    found = {
        "facts": {"by_year": {"2023": [100, 20], "2024": [100, 10]}},
        "strategies": {n: {"dev": cell, "holdout": cell} for n in bias.TESTED},
    }
    part = {
        "rank_ic": rng.normal(0.03, 0.1, 300).tolist(),
        "fifths": [-0.01, 0.0, 0.0, 0.0, 0.01],
        "sides": {"model/boosted": [0.1, 0.1]},
        "parts": {
            n: {"price": 0.1, "funding": 0.01, "costs": -0.02, "net": 0.09}
            for n in ("model/boosted", "blend/boosted")
        },
        "blend": {
            "contracts": 200,
            "with_profit": 0.5,
            "best_contracts": 0.5,
            "worst_contracts": -0.3,
            "best_days": 0.3,
            "largest_position": 0.1,
        },
    }
    mistakes = dict.fromkeys(bias.MISTAKES, found)
    paid = {"coin": 0.1, "median": 0.1, "longs_pay": 0.7}
    origin = {"dev": part, "holdout": part, "last": "2024-11-30"}
    origin["funding"] = {"2023": paid, "2024": paid}
    return evidence_report.Evidence(results, checks, mistakes, origin)


def test_only_a_strategy_with_an_edge_passes(made_up):
    v = made_up.verdicts
    good = v.pop("factor/taker_flow")
    assert good.p_dev < 0.01 and good.p_whole < 0.01 and good.deflated > 0.95
    assert good.dev.loss < 0.05
    assert all(x.p_dev > 0.05 and x.p_whole > 0.05 and x.deflated < 0.9 for x in v.values())
    # The bills are zero in this example, so both questions are the same.
    assert good.p_any == good.p_whole
    # Two samples that agree say more than each of them.
    x = replace(good, p_dev=0.1, p_holdout=0.05)
    assert confidence.named_in_advance(x) == pytest.approx(0.005 * (1 - np.log(0.005)))
    # The allocation finds it without being told.
    names = allocate.by_family(trials.read()[1])[0]
    shares = made_up.machines[evidence_report.LARGEST][1]
    assert shares[-1].argmax() == names.index("flow")


TABLES = evidence_report.ROWS | performance_report.ROWS


@pytest.mark.parametrize("rows", TABLES.values(), ids=TABLES)
def test_tables_are_rectangular(rows, made_up):
    header, body = rows(made_up)
    assert body and all(len(row) == len(header) for row in body)


def test_a_year_that_is_not_over_says_so(made_up):
    header, body = performance_report.funding_rows(made_up)
    assert header[1:] == ["2023", "2024, to November"]
    assert body[0][1:] == ["+10.0%", "+10.0%"] and body[-1][1:] == ["70%", "70%"]


def test_a_contract_that_ended_is_known_as_gone_and_its_end_can_be_made_worse():
    px = np.full((9, 2), 50.0)
    alive = np.ones((9, 2), bool)
    alive[6:, 0] = False
    m = make_market(px, alive=alive)
    assert list(bias.ends(m.alive)) == [True, False] and bias.last_row(m.alive)[0] == 5
    book = simulate(m, np.full((9, 2), 0.25), FREE, capital=1000)
    extra = bias.worse_end(Result((book,)), m.alive, 0.1)
    # A quarter of the capital was still in the contract on its last day.
    assert np.flatnonzero(extra).tolist() == [6] and extra[6] == pytest.approx(-0.025)


def test_hindsight_changes_who_can_be_chosen():
    volume = np.broadcast_to([4e8, 3e8, 2e8, 1e8], (60, 4)).copy()
    alive = np.ones((60, 4), bool)
    alive[50:, 0] = False
    m = make_market(np.full((60, 4), 10.0), alive=alive, volume=volume)
    assert universe(m, 2, 5e6)[40].tolist() == [True, True, False, False]
    chosen = universe(m, 2, 5e6, allowed=np.broadcast_to(m.alive[-1], alive.shape))
    assert chosen[40].tolist() == [False, True, True, False]


def test_a_trial_that_begins_late_does_not_shorten_the_comparison(monkeypatch):
    days = np.datetime64("2021-07-01") + np.arange(1300)
    x = np.random.default_rng(0).normal(0, 0.01, (1300, 5))
    x[:20, 1] = np.nan
    x[:700, 4] = np.nan
    keys = [("a", "1"), ("a", "2"), ("b", "1"), ("b", "2"), ("b", "late")]
    s = confidence.Search(days, keys, x, np.datetime64("2024-07-01"))
    when, table = s.table("all")
    assert when[0] == days[20] and table.shape == (1280, 4)
    assert s.table("dev")[1].shape == (1096 - 20, 4) and s.table("holdout", ["b"])[1].shape[1] == 2
    assert s.table("all", start=days[800])[1].shape == (600, 5)
    low, high = confidence._other_windows(s, "dev")
    assert low <= selection(s.table("dev")[1]).overfitting <= high


def test_the_years_are_measured_above_bills():
    days = np.datetime64("2023-01-01") + np.arange(365)
    bills = {str(m): 0.05 for m in np.unique(days.astype("datetime64[M]"))}
    # A strategy that earns exactly the bills, with some noise around them.
    x = 0.05 / 365 + 1e-4 * np.where(np.arange(365) % 2, 1, -1)
    names = ("blend/boosted", "model/boosted", "trend/horizons", "carry/ten_coins")
    found = {"first": "2023-01-01", "net_bps": (1e4 * x).tolist()}
    empty = {"first": "2024-07-01", "net_bps": []}
    split = [
        {"bills": bills, "strategies": dict.fromkeys((*names, "model/composite"), s)}
        for s in (found, empty)
    ]
    header, rows = report.year_rows(report.FactorResults(*split))
    assert [r[0] for r in rows] == ["2023"] and len(header) == 6
    net, ratio = rows[0][1].split()
    assert net == "+5.0%" and abs(float(ratio.strip("()"))) <= 0.1 and stats.sharpe(x) > 20
