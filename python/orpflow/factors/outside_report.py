"""Tables about what was measured outside the study: live books, and the trades of another exchange.

Their form was written down before either result was known.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from orpflow.factors.report import RESULTS, YEAR, FactorResults, _interval, _percent

BYBIT = RESULTS / "factors_bybit.json"
COSTS = RESULTS / "factors_costs.json"
HOLDOUT = np.datetime64("2024-07-01")


@dataclass(frozen=True)
class Outside:
    factors: FactorResults
    bybit: dict | None
    costs: dict | None


def load(factors: FactorResults | None) -> Outside | None:
    if factors is None:
        return None
    return Outside(
        factors, *(json.loads(p.read_text()) if p.exists() else None for p in (BYBIT, COSTS))
    )


def _sure(x: float) -> str:
    return "above 99.9%" if x >= 0.9995 else f"{x:.1%}"


def bybit_rows(o: Outside) -> tuple[list[str], list[list[str]]]:
    """The two versions next to each other, and the two questions of the plan."""
    b = o.bybit
    net = {k: np.array(b[k]["net_bps"]) / 1e4 for k in ("binance", "bybit")}
    days = np.datetime64(b["first"]) + np.arange(len(net["bybit"]))
    late = days >= HOLDOUT
    year = days.astype("datetime64[Y]").astype(int) + 1970

    def both(f) -> list[str]:
        return [f(net[k]) for k in ("binance", "bybit")]

    header = [f"{b['first'][:4]} to {b['last'][:4]}", "signal from Binance", "signal from Bybit"]
    rows = [
        ["Net, a year [95%]", *both(_interval)],
        ["Sharpe ratio above bills", *(f"{b[k]['sharpe']:.2f}" for k in ("binance", "bybit"))],
        ["Net, a year, until June 2024", *both(lambda x: _percent(x[~late].mean() * YEAR))],
        ["Net, a year, since July 2024", *both(lambda x: _percent(x[late].mean() * YEAR))],
    ]
    good = [str(sum(x[year == y].sum() > 0 for y in np.unique(year))) for x in net.values()]
    rows.append([f"Years with a gain, of {len(np.unique(year))}", *good])
    less = net["binance"] - net["bybit"]
    rows += [
        ["Confidence that it earns anything", "", _sure(b["earns"])],
        ["Worth less than the other, a year [95%]", "", _interval(less)],
        ["Confidence that it is worth less", "", _sure(b["worth_less"])],
        ["Correlation of the two signals, by day", "", f"{b['signals_alike']:.2f}"],
        ["Correlation of the daily results", "", f"{b['results_alike']:.2f}"],
        ["Contracts a day, of 100", *[f"{b['contracts']:.0f}"] * 2],
    ]
    return header, rows


def cost_rows(o: Outside) -> tuple[list[str], list[list[str]]]:
    """Spread and impact, in basis points of the dollars traded, by night and by account."""
    c = o.costs
    usual = str(max(int(k) for k in next(iter(c["versions"].values()))["all"]))
    header = ["basis points of the dollars traded", "half a spread", "in twelve slices"]
    header += ["all at once", "model", "paid over modelled, with fees"]

    def row(label: str, x: dict) -> list[str]:
        cells = [f"{x[k]:.2f}" for k in ("half_spread", "books", "at_once", "model")]
        return [label, *cells, f"{x['ratio']:.3f}"]

    rows = []
    for label, v in c["versions"].items():
        rows.append([f"*{label}*", *[""] * 5])
        rows += [row(night, v[night][usual]) for night in c["nights"]]
        rows.append(row("all nights", v["all"][usual]))
        rows += [row(f"with ${int(k):,}", x) for k, x in v["all"].items() if k != usual]
    return header, rows


ROWS = {"factor_bybit": bybit_rows, "factor_live_costs": cost_rows}
