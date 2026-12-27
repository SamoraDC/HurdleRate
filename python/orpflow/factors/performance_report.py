"""Tables about what the strategies earned, at what risk, and where it came from.

Made from the same published files as :mod:`orpflow.factors.evidence_report`.
"""

from __future__ import annotations

import numpy as np

from orpflow import stats
from orpflow.factors.confidence import bills
from orpflow.factors.evidence_report import JUDGED, Evidence
from orpflow.factors.report import SHORT, SPLITS, YEAR, _percent
from orpflow.performance import figures, next_year

OVERLAP = 28  # lags for daily values that look a week ahead and so overlap


def risk_figures(e: Evidence, split: str, name: str) -> dict[str, float]:
    """The usual figures, and what is left of the return once the market is taken out."""
    days, net = e.net(split, name)
    when, market = e.results.net(split, "benchmark/market")
    paid = bills(e.results, days)
    x, m = net - paid, market[np.isin(when, days)] - paid
    slope = float(np.cov(x, m)[0, 1] / m.var(ddof=1))
    apart = {"beta": slope, "alpha": float((x - slope * m).mean() * YEAR)}
    return figures(net, paid, days) | apart | {"market": float(np.corrcoef(x, m)[0, 1])}


FIGURES = {
    "Net return a year": ("return", "%"),
    "Volatility a year": ("volatility", "1%"),
    "Sharpe ratio, in excess of T-bills": ("sharpe", ""),
    "Sharpe ratio, T-bills not subtracted": ("sharpe_net", ""),
    "Sortino ratio": ("sortino", ""),
    "Calmar ratio": ("calmar", ""),
    "Max drawdown": ("max_drawdown", "-%"),
    "Longest drawdown, days": ("longest_wait", "d"),
    "Worst month": ("worst_month", "%"),
    "Best month": ("best_month", "%"),
    "Positive months": ("months_up", "0%"),
    "Daily value at risk, 95%": ("var_95", "2%"),
    "Daily expected shortfall, 95%": ("cvar_95", "2%"),
    "Profit factor": ("profit_factor", ""),
    "Beta to the market": ("beta", ""),
    "Correlation with the market": ("market", ""),
    "Alpha to the market, a year": ("alpha", "%"),
    "Skewness": ("skew", ""),
    "Kurtosis (normal: 3)": ("kurtosis", "1"),
}


def _cell(x: float, how: str) -> str:
    match how:
        case "%":
            return _percent(x)
        case "-%":
            return _percent(-x)
        case "0%":
            return f"{100 * x:.0f}%"
        case "1%":
            return f"{100 * x:.1f}%"
        case "2%":
            return f"{100 * x:.2f}%"
        case "d":
            return f"{x:.0f}"
        case "1":
            return f"{x:.1f}"
        case _:
            return f"{x:.2f}"


def figure_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    found = {(n, s): risk_figures(e, s, n) for n in JUDGED for s in SPLITS}
    header = ["dev / holdout", *(SHORT[n] for n in JUDGED)]
    rows = [
        [label, *(" / ".join(_cell(found[n, s][key], how) for s in SPLITS) for n in JUDGED)]
        for label, (key, how) in FIGURES.items()
    ]
    return header, rows


def _dollars(x: float) -> str:
    sign = "\u2212" if x < 0 else "+"
    return f"{sign}${abs(x):,.0f}"


def _gain(e: Evidence, name: str, capital: float, times: int = 1) -> str:
    """Average profit a year in the holdout and the maximum drawdown, in dollars."""
    days, x = e.account(name, capital, times)
    use = days >= e.search.border
    f = figures(x[use], np.zeros(use.sum()), days[use])
    return f"{_dollars(capital * f['return'])} ({_dollars(-capital * f['max_drawdown'])})"


def account_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """Average profit a year in the holdout, and the maximum drawdown."""
    capitals = sorted({a["capital"] for a in e.checks["accounts"]})
    header = ["holdout: profit a year (max drawdown)", *(f"${c:,.0f}" for c in capitals)]
    held = dict.fromkeys((a["strategy"], a["times"]) for a in e.checks["accounts"])
    rows = []
    for name, times in sorted(held, key=lambda k: (list(SHORT).index(k[0]), k[1])):
        cells = [_gain(e, name, c, times) for c in capitals]
        rows.append([SHORT[name] + (", 2x positions" if times > 1 else ""), *cells])
    return header, rows


def calendar_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """Profit of the blend in each calendar year, by the size of the account."""
    capitals = sorted({a["capital"] for a in e.checks["accounts"]})
    header = ["blend, profit in dollars", *(f"${c:,.0f}" for c in capitals)]
    found = {c: e.account("blend/boosted", c) for c in capitals}
    days = found[capitals[0]][0]
    years = days.astype("datetime64[Y]").astype(int) + 1970
    rows = []
    for y in np.unique(years):
        part = days[years == y]
        full = (part[0].astype(object).month, part[-1].astype(object).month) == (1, 12)
        label = (
            str(y) if full else f"{y}, {part[0].astype(object):%B} to {part[-1].astype(object):%B}"
        )
        rows.append([label, *(_dollars(c * found[c][1][years == y].sum()) for c in capitals)])
    rows.append(["Total", *(_dollars(c * found[c][1].sum()) for c in capitals)])
    return header, rows


def outlook_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """A year drawn from the holdout, for 100,000 dollars."""
    capital = 1e5
    header = [
        "next twelve months, $100,000",
        "5th percentile",
        "median",
        "95th percentile",
        "chance of a loss",
        "max drawdown, median (95th percentile)",
    ]
    rows = []
    for times, label in ((1, "Blend"), (2, "Blend, 2x positions")):
        days, x = e.account("blend/boosted", capital, times)
        use = days >= e.search.border
        gain = (x[use] - bills(e.results, days[use])).mean() * YEAR
        for less, what in ((0.0, "as in the holdout"), (gain / 2, "half the excess return")):
            y = next_year(x[use], less)
            cells = [_dollars(capital * y[k]) for k in ("low", "middle", "high")]
            falls = f"{_dollars(-capital * y['fall'])} ({_dollars(-capital * y['bad_fall'])})"
            rows.append([f"{label}, {what}", *cells, f"{100 * y['loses']:.0f}%", falls])
    return header, rows


def forecast_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """How well the boosted trees rank the following week, and what each side of the book made."""
    header = ["boosted trees", "rank IC [95% CI]", "lowest fifth", "second", "third", "fourth"]
    header += ["highest fifth", "long side, a year", "short side, a year"]
    rows = []
    for split in SPLITS:
        a = e.attribution[split]
        ic = stats.mean_test(np.array(a["rank_ic"]), lags=OVERLAP)
        cells = [f"{ic.mean:.3f} [{ic.lo:.3f}, {ic.hi:.3f}]"]
        cells += [_percent(x, 2) for x in a["fifths"]]
        rows.append([split, *cells, *(_percent(x, 0) for x in a["sides"]["model/boosted"])])
    return header, rows


def concentration_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """How much of the profit of the blend hangs on a few contracts and days."""
    labels = {
        "contracts": ("contracts traded", "d"),
        "with_profit": ("of them with a profit", "0%"),
        "best_contracts": ("ten best contracts, share of the net profit", "0%"),
        "worst_contracts": ("ten worst contracts, share of the net profit", "0%"),
        "best_days": ("ten best days, share of the net profit", "0%"),
        "largest_position": ("largest net position in one coin, share of the capital", "0%"),
    }
    rows = [
        [label, *(_cell(e.attribution[s]["blend"][key], how) for s in SPLITS)]
        for key, (label, how) in labels.items()
    ]
    return ["blend", *SPLITS], rows


def part_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """What each third of the blend adds to its return, by source."""
    header = ["points of the blend, a year"]
    header += ["price, holdout", "funding, holdout", "costs, holdout", "net, holdout", "net, dev"]
    dev, holdout = (e.attribution[s]["parts"] for s in SPLITS)
    rows = []
    for name, found in holdout.items():
        cells = [_percent(found[k]) for k in ("price", "funding", "costs", "net")]
        rows.append([SHORT[name], *cells, _percent(dev[name]["net"])])
    return header, rows


def funding_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """What leverage cost: funding paid by long positions, next to Treasury bills."""
    found, last = e.attribution["funding"], np.datetime64(e.attribution["last"])
    header = ["a year"]
    rows = [
        ["Bitcoin"],
        ["Median contract"],
        ["Treasury bills"],
        ["Contract-days on which longs paid"],
    ]
    for year, paid in found.items():
        end = min(np.datetime64(f"{year}-12-31"), last)
        whole = str(end).endswith("12-31")
        header.append(year if whole else f"{year}, to {end.astype(object):%B}")
        yield_ = (
            bills(
                e.results, np.arange(f"{year}-01-01", end + np.timedelta64(1, "D"), dtype="M8[D]")
            ).mean()
            * YEAR
        )
        for row, x in zip(rows, (paid["coin"], paid["median"], yield_), strict=False):
            row.append(_percent(float(x)))
        rows[-1].append(f"{100 * paid['longs_pay']:.0f}%")
    return header, rows


ROWS = {
    "factor_figures": figure_rows,
    "factor_accounts": account_rows,
    "factor_calendar": calendar_rows,
    "factor_outlook": outlook_rows,
    "factor_forecast": forecast_rows,
    "factor_concentration": concentration_rows,
    "factor_funding": funding_rows,
    "factor_parts": part_rows,
}
