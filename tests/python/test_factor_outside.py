"""The tables about live books and the other exchange, on made-up results."""

import numpy as np

from orpflow.factors import outside_report as outside


def test_the_two_versions_stand_next_to_each_other():
    rng = np.random.default_rng(0)
    days = 1736  # 1 March 2022 to 30 November 2026
    net = {k: rng.normal(m, 80, days).round(2).tolist() for k, m in (("binance", 5), ("bybit", 3))}
    b = {k: {"sharpe": 0.5, "net_bps": x} for k, x in net.items()}
    b |= {"first": "2022-03-01", "last": "2026-11-30", "contracts": 91.2, "universe": 100.0}
    b |= {"earns": 0.971, "worth_less": 0.42, "signals_alike": 0.61, "results_alike": 0.7}
    header, rows = outside.bybit_rows(outside.Outside(None, b, None))
    found = {r[0]: r[1:] for r in rows}
    assert header == ["2022 to 2026", "signal from Binance", "signal from Bybit"]
    assert all(len(r) == 3 for r in rows)
    assert found["Confidence that it earns anything"] == ["", "97.1%"]
    assert outside._sure(0.9997) == "above 99.9%"  # and not a hundred
    a_year = 365 * np.mean(net["bybit"]) / 1e4
    assert found["Net a year [95% CI]"][1].startswith(f"{100 * a_year:+.1f}%")
    early = 365 * np.mean(net["binance"][:853]) / 1e4  # to 30 June 2024
    assert found["Net a year, until June 2024"][0] == f"{100 * early:+.1f}%"


def test_costs_are_shown_by_night_and_by_account():
    x = {"books": 2.0, "at_once": 2.2, "model": 3.0, "half_spread": 1.9, "ratio": 0.875}
    small = x | {"ratio": 0.9}
    v = {k: {"10000": small, "1000000": x} for k in ("all", "2026-12-25", "2026-12-28")}
    costs = {"nights": ["2026-12-25", "2026-12-28"], "versions": {"100 contracts": v}}
    header, rows = outside.cost_rows(outside.Outside(None, None, costs))
    assert [r[0] for r in rows] == [
        "*100 contracts*",
        "2026-12-25",
        "2026-12-28",
        "all nights",
        "with $10,000",
    ]
    assert rows[3] == ["all nights", "1.90", "2.00", "2.20", "3.00", "0.875"]
    assert all(len(r) == len(header) for r in rows)
