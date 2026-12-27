"""Tables and figures of the factor study, made from its two result files.

``Net`` means after fees, spread, impact and funding. Sharpe ratios, intervals and the promotion
rule use the return above Treasury bills on the whole capital, because that is what the money
would earn without any strategy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from orpflow import stats
from orpflow.config import ROOT, load_toml

RESULTS = ROOT / "reports" / "research"
SPLITS = ("dev", "holdout")
YEAR = stats.DAYS_PER_YEAR
NAMES = {
    "blend/boosted": "**Blend: boosted trees, trend, cash and carry**",
    "blend/with fundamentals": "Blend plus fundamentals",
    "blend/composite": "First blend: equal weights, 28-day trend, cash and carry",
    "model/boosted": "Factor model, boosted trees",
    "model/walk_forward": "Factor model, linear",
    "model/composite": "Factor model, equal weights",
    "factor/momentum": "Cross-sectional momentum, three weeks",
    "factor/near_high": "Distance to the four-week high",
    "factor/technical": "Technical trend indicators",
    "factor/carry": "Funding carry",
    "factor/low_volatility": "Low volatility",
    "factor/low_max": "Low maximum daily return",
    "factor/taker_flow": "Taker buy imbalance, one week",
    "fundamental/composite": "Fundamentals, three factors",
    "fundamental/fees_to_cap": "Value: fees to market cap",
    "fundamental/fee_growth": "Fee growth",
    "fundamental/low_dilution": "Low token issuance",
    "reversal/week": "Mean reversion, one week",
    "reversal/quiet_day": "Mean reversion, one day, quiet volume",
    "trend/market": "Market or cash, by trend",
    "trend/own": "Time-series trend, 28 days",
    "trend/horizons": "Time-series trend, 7 to 56 days",
    "carry/btc_eth": "Cash and carry, BTC and ETH",
    "carry/ten_coins": "Cash and carry, ten coins",
    "benchmark/market": "Market basket, long only",
}
SHORT = {
    "blend/boosted": "Blend",
    "blend/200 contracts": "Blend, 200 contracts \u2020",
    "model/boosted": "Boosted trees",
    "model/walk_forward": "Linear model",
    "model/composite": "Equal weights",
    "factor/taker_flow": "Taker imbalance",
    "trend/horizons": "Time-series trend",
    "fundamental/composite": "Fundamentals",
    "factor/momentum": "Momentum",
    "factor/carry": "Funding carry",
    "carry/ten_coins": "Cash and carry",
    "reversal/week": "Mean reversion",
}
GROUPS = {
    "Combinations": ("blend/", "model/"),
    "Momentum and trend": ("factor/momentum", "factor/near_high", "factor/technical", "trend/"),
    "Other factors": ("factor/carry", "factor/low", "factor/taker"),
    "Fundamentals": ("fundamental/",),
    "Mean reversion": ("reversal/",),
    "Cash and carry": ("carry/",),
    "For comparison": ("benchmark/",),
}


@dataclass(frozen=True)
class FactorResults:
    dev: dict
    holdout: dict

    def split(self, name: str) -> dict:
        return getattr(self, name)

    def net(self, split: str, strategy: str) -> tuple[np.ndarray, np.ndarray]:
        """Days and daily net returns of a strategy, from its first position on."""
        s = self.split(split)["strategies"][strategy]
        x = np.array(s["net_bps"]) / 1e4
        return np.datetime64(s["first"]) + np.arange(len(x)).astype("timedelta64[D]"), x

    def excess(self, split: str, strategy: str) -> np.ndarray:
        """Daily net returns above Treasury bills."""
        days, x = self.net(split, strategy)
        bills = self.split(split)["bills"]
        return x - np.array([bills[str(m)] for m in days.astype("datetime64[M]")]) / YEAR


def load() -> FactorResults | None:
    """Both splits, or nothing while the holdout has not been opened."""
    paths = [RESULTS / f"factors_{s}.json" for s in SPLITS]
    if not all(p.exists() for p in paths):
        return None
    return FactorResults(*(json.loads(p.read_text()) for p in paths))


def _percent(x: float, digits: int = 1) -> str:
    return f"{100 * x:+.{digits}f}%"


def _interval(x: np.ndarray) -> str:
    t = stats.mean_test(x)
    return f"{_percent(t.mean * YEAR)} [{100 * t.lo * YEAR:+.0f}, {100 * t.hi * YEAR:+.0f}]"


def drawdown(x: np.ndarray) -> float:
    """Maximum drawdown of the sum of returns, on constant capital."""
    total = np.concatenate([[0.0], np.cumsum(x)])
    return float((np.maximum.accumulate(total) - total).max())


def _common(r: FactorResults, name: str) -> np.ndarray:
    """Net development returns since the blend began, so that all rows cover the same days."""
    days, net = r.net("dev", name)
    return net[days >= r.net("dev", "blend/boosted")[0][0]]


def strategy_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    header = [
        "net a year",
        "dev",
        "dev from Jul 2021",
        "Sharpe, dev",
        "holdout",
        "excess, holdout [95% CI]",
        "Sharpe, holdout",
        "max drawdown, holdout",
    ]
    rows = []
    for title, prefixes in GROUPS.items():
        rows.append([f"*{title}*", *[""] * (len(header) - 1)])
        for name, label in NAMES.items():
            if not name.startswith(prefixes) or name not in r.dev["strategies"]:
                continue
            dev, holdout = (r.net(s, name)[1] for s in SPLITS)
            ratios = [f"{stats.sharpe(r.excess(s, name)):.2f}" for s in SPLITS]
            cells = [_percent(x.mean() * YEAR) for x in (dev, _common(r, name))] + ratios[:1]
            cells += [_percent(holdout.mean() * YEAR), _interval(r.excess("holdout", name))]
            rows.append([label, *cells, ratios[1], _percent(-drawdown(holdout))])
    return header, rows


def summary_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    """The short version for the front page."""
    shown = (
        "blend/boosted",
        "model/boosted",
        "trend/horizons",
        "carry/ten_coins",
        "factor/taker_flow",
        "factor/momentum",
        "fundamental/composite",
        "reversal/week",
    )
    header = ["net return a year", "development", "holdout", "excess [95% CI]", "Sharpe"]
    header.append("max drawdown")
    rows = []
    for name in shown:
        holdout, excess = r.net("holdout", name)[1], r.excess("holdout", name)
        cells = [_percent(x.mean() * YEAR) for x in (_common(r, name), holdout)]
        cells += [_interval(excess), f"{stats.sharpe(excess):.2f}", _percent(-drawdown(holdout))]
        rows.append([SHORT[name] if rows else f"**{SHORT[name]}**", *cells])
    return header, rows


def gate(r: FactorResults, name: str) -> dict:
    """The promotion rule of the first study, for a strategy that was named in advance."""
    cfg = load_toml("factors.toml")["evaluation"]
    dev, holdout = (r.excess(s, name) for s in SPLITS)
    others = [n for n in r.dev["strategies"] if not n.startswith("benchmark/")]
    first = max(r.net("dev", n)[0][0] for n in others)
    table = np.column_stack([r.excess("dev", n)[r.net("dev", n)[0] >= first] for n in others])
    t = stats.mean_test(holdout)
    out = {
        "sharpe": stats.sharpe(dev),
        "deflated": stats.deflated_sharpe(dev, cfg["configurations_tried"]),
        "overfitting": stats.backtest_overfitting(table),
        "holdout": t,
    }
    limits = (
        out["deflated"] >= cfg["min_deflated_sharpe"],
        out["overfitting"] <= cfg["max_overfitting"],
    )
    return out | {"promoted": bool(all(limits) and t.lo > 0)}


def gate_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    header = ["", "Sharpe, dev", "DSR", "PBO", "excess, holdout [95% CI]", "verdict"]
    rows = []
    for name in load_toml("factors.toml")["evaluation"]["candidates"]:
        g = gate(r, name)
        numbers = [f"{g['sharpe']:.2f}", f"{g['deflated']:.2f}", f"{g['overfitting']:.2f}"]
        verdict = "promoted" if g["promoted"] else "rejected"
        rows.append([NAMES[name], *numbers, _interval(r.excess("holdout", name)), verdict])
    return header, rows


def year_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    """Net return and Sharpe ratio by year. 2024 is split where the holdout begins."""
    shown = ("blend/boosted", "model/boosted", "trend/horizons", "carry/ten_coins")
    shown += ("model/composite",)
    periods = {}
    for split in SPLITS:
        for y in range(2020, 2027):
            label = str(y) if y != 2024 else f"2024, {'first' if split == 'dev' else 'second'} half"
            periods[label, split] = y
    header = ["net a year (Sharpe)", *(SHORT[n] for n in shown)]
    rows = []
    for (label, split), y in periods.items():
        cells = []
        for name in shown:
            days, x = r.net(split, name)
            use = days.astype("datetime64[Y]").astype(int) + 1970 == y
            ratio = f" ({stats.sharpe(r.excess(split, name)[use]):.1f})" if use.sum() > 60 else ""
            cells.append(_percent(x[use].mean() * YEAR) + ratio if ratio else "")
        if any(cells):
            rows.append([label, *cells])
    return header, rows


def cost_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    header = [
        "holdout, a year",
        "price",
        "funding",
        "fees",
        "spread",
        "impact",
        "net",
        "turnover a day",
    ]
    rows = []
    for name in ("blend/boosted", "model/boosted", "trend/horizons", "carry/ten_coins"):
        y = r.holdout["strategies"][name]["yearly"]
        cells = [_percent(y["price"]), _percent(y["funding"])]
        cells += [_percent(-y[k]) for k in ("fees", "spread", "impact")]
        net = r.net("holdout", name)[1].mean() * YEAR
        rows.append([SHORT[name], *cells, _percent(net), f"{100 * y['turnover'] / YEAR:.0f}%"])
    return header, rows


def variant_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    names = {"blend/boosted": "blend", "model/boosted": "boosted trees"}
    header = ["Sharpe ratio", *(f"{label}, {s}" for label in names.values() for s in SPLITS)]
    labels = r.dev["variants"]["blend/boosted"]
    rows = [
        [v, *(f"{r.split(s)['variants'][n][v]['sharpe']:.2f}" for n in names for s in SPLITS)]
        for v in labels
    ]
    return header, rows


def leaning_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    names = {
        "funding_7": "Funding, last week",
        "flow_28": "Taker imbalance of the perpetual, four weeks",
        "spot_flow_28": "Taker imbalance of the spot pair, four weeks",
        "return_28": "Return, four weeks",
        "return_7": "Return, one week",
        "volatility_28": "Volatility, four weeks",
    }
    header = [
        "mean rank, \u22121 to +1",
        *(f"{side}, {s}" for s in SPLITS for side in ("long", "short")),
    ]
    leanings = [r.split(s)["explain"]["leanings"] for s in SPLITS]
    rows = [[label, *(f"{v:+.2f}" for x in leanings for v in x[n])] for n, label in names.items()]
    return header, rows


def rise_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    levels = ("low", "middle", "high")
    header = ["return last week", *(f"{b} imbalance, {s}" for s in SPLITS for b in levels)]
    tables = [r.split(s)["explain"]["rise_and_buying"] for s in SPLITS]
    rows = [[levels[i], *(_percent(v, 2) for t in tables for v in t[i])] for i in range(3)]
    return header, rows


def size_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    parts = [r.split(s)["explain"]["by_size"] for s in SPLITS]
    header = ["net a year, by volume rank", *SPLITS]
    return header, [[place, *(_percent(p[place]) for p in parts)] for place in parts[0]]


def premium_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    """What each factor earned with the other six and the market held constant, before costs.

    Mean slope of the daily cross-sectional regressions (Fama and MacBeth, 1973) over its error.
    """
    names = {
        "taker_flow": "Taker buy imbalance",
        "carry": "Low funding",
        "near_high": "Distance to the four-week high",
        "technical": "Technical trend indicators",
        "low_volatility": "Low volatility",
        "low_max": "Low maximum daily return",
        "momentum": "Three-week momentum",
    }
    rows = []
    for name, label in names.items():
        slopes = [np.array(r.split(s)["slopes"][name]) for s in SPLITS]
        found = (*slopes, np.concatenate(slopes))
        rows.append([label, *(f"{stats.mean_test(x).t:+.1f}" for x in found)])
    return ["t-statistic of the premium", *SPLITS, "both"], rows


CRASHES = ("benchmark/market", "blend/boosted", "model/boosted", "trend/horizons")


def worst_weeks(
    r: FactorResults, count: int, days: int = 7
) -> tuple[np.ndarray, dict[str, np.ndarray], list[int]]:
    """Days and results since the blend began, and the first days of the worst weeks."""
    first = r.net("dev", "blend/boosted")[0][0]
    series = {}
    for name in CRASHES:
        (d0, x0), (d1, x1) = (r.net(s, name) for s in SPLITS)
        dates = np.concatenate([d0, d1])
        series[name] = np.concatenate([x0, x1])[dates >= first]
    dates = dates[dates >= first]
    fall = np.convolve(series["benchmark/market"], np.ones(days), "valid")
    free, weeks = np.ones(len(fall), bool), []
    while len(weeks) < count:
        k = int(np.argmin(np.where(free, fall, np.inf)))
        weeks.append(k)
        free[max(k - days + 1, 0) : k + days] = False
    return dates, series, weeks


def crash_rows(
    r: FactorResults, count: int = 8, days: int = 7
) -> tuple[list[str], list[list[str]]]:
    """What the strategies did in the worst weeks of the market."""
    dates, series, weeks = worst_weeks(r, count, days)
    header = [f"worst {days} days of the market", "market"]
    header += [SHORT[n].lower() for n in CRASHES[1:]]
    rows = []
    for k in weeks:
        a, b = (dates[i].astype(object) for i in (k, k + days - 1))
        label = (
            f"{a:%-d %b} to {b:%-d %b %Y}"
            if a.year == b.year
            else f"{a:%-d %b %Y} to {b:%-d %b %Y}"
        )
        rows.append([label, *(_percent(series[n][k : k + days].sum()) for n in CRASHES)])
    return header, rows


def growth_figure(r: FactorResults, path: Path) -> None:
    """Cumulative net return of the blend, its three parts and Treasury bills, the hurdle."""
    import matplotlib.pyplot as plt

    from orpflow.studies.report import AQUA, BLUE, GRAY, INK, MUTED, ORANGE, _axes, _save

    start = r.net("dev", "blend/boosted")[0][0]
    border = np.datetime64(r.holdout["first"])
    lines = {}
    for name, color in (
        ("model/boosted", ORANGE),
        ("trend/horizons", AQUA),
        ("carry/ten_coins", GRAY),
        ("blend/boosted", BLUE),
    ):
        (d0, x0), (d1, x1) = (r.net(s, name) for s in SPLITS)
        days = np.concatenate([d0[d0 >= start], d1])
        lines[SHORT[name]] = (np.concatenate([x0[d0 >= start], x1]), color)
    paid = r.dev["bills"] | r.holdout["bills"]
    bills = np.array([paid[str(m)] for m in days.astype("datetime64[M]")]) / YEAR
    lines["Treasury bills"] = (bills, MUTED)

    fig, ax = plt.subplots(figsize=(10, 4.6))
    ends = {}
    for label, (daily, color) in lines.items():
        total = 100 * np.cumsum(daily)
        ends[label] = total[-1]
        style = {"color": color, "linewidth": 2.8 if label == "Blend" else 1.5}
        if label == "Treasury bills":
            style["dashes"] = (4, 2)
        ax.plot(days, total, solid_capstyle="round", **style)
    low, high = ax.get_ylim()
    # Names stand at the end of each line, moved apart where two lines end close together.
    place, gap = -np.inf, 0.062 * (high - low)
    for label, end in sorted(ends.items(), key=lambda e: e[1]):
        place = max(end, place + gap)
        ax.annotate(
            f"{label}, {end:.0f}%",
            (days[-1], end),
            xytext=(days[-1] + np.timedelta64(22, "D"), place),
            va="center",
            fontsize=10,
            color=INK,
            fontweight="bold" if label == "Blend" else "normal",
            annotation_clip=False,
        )
    ax.axvline(border, color=MUTED, linewidth=1.2, dashes=(4, 3))
    note = {"fontsize": 9.5, "color": MUTED, "va": "top", "xycoords": ("data", "axes fraction")}
    note |= {"textcoords": "offset points"}
    ax.annotate("development (used to choose)", (border, 0.98), xytext=(-8, 0), ha="right", **note)
    ax.annotate("holdout", (border, 0.98), xytext=(8, 0), **note)
    _axes(ax, "Cumulative net return on constant capital, after all costs", "", "%")
    ax.axhline(0, color=MUTED, linewidth=1.0, zorder=1)
    ax.set_xlim(days[0], days[-1])
    fig.tight_layout()
    _save(fig, path)


ROWS = {
    "factor_summary": summary_rows,
    "factors": strategy_rows,
    "factor_gate": gate_rows,
    "factor_years": year_rows,
    "factor_costs": cost_rows,
    "factor_variants": variant_rows,
    "factor_leanings": leaning_rows,
    "factor_rises": rise_rows,
    "factor_sizes": size_rows,
    "factor_premia": premium_rows,
    "factor_crashes": crash_rows,
}
