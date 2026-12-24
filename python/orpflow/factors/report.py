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
    "blend/boosted": "**Blend: learned model, trends, carry trade**",
    "blend/with fundamentals": "Blend with fundamentals as a fourth part",
    "blend/composite": "Blend with the plain factor average instead",
    "model/boosted": "Factor model, learned (boosted trees)",
    "model/walk_forward": "Factor model, linear premia",
    "model/composite": "Factor model, plain average",
    "factor/momentum": "Momentum, three weeks",
    "factor/near_high": "Distance to the four-week high",
    "factor/technical": "Technical trend indicators",
    "factor/carry": "Low funding",
    "factor/low_volatility": "Low volatility",
    "factor/low_max": "No extreme day",
    "factor/taker_flow": "Buying pressure by takers",
    "fundamental/composite": "Fundamentals, average of three factors",
    "fundamental/fees_to_cap": "Value: fees to market cap",
    "fundamental/fee_growth": "Growth of fees",
    "fundamental/low_dilution": "Few new coins issued",
    "reversal/week": "Mean reversion, one week",
    "reversal/quiet_day": "Mean reversion, one day, quiet volume",
    "trend/market": "Market or cash, by its trend",
    "trend/own": "Trend of each coin, 28 days",
    "trend/horizons": "Trend of each coin, 7 to 56 days",
    "carry/btc_eth": "Carry trade, BTC and ETH",
    "carry/ten_coins": "Carry trade, ten coins",
    "benchmark/market": "Holding the market",
}
GROUPS = {
    "Combinations": ("blend/", "model/"),
    "Momentum and trend": ("factor/momentum", "factor/near_high", "factor/technical", "trend/"),
    "Other factors": ("factor/carry", "factor/low", "factor/taker"),
    "Fundamentals": ("fundamental/",),
    "Mean reversion": ("reversal/",),
    "Carry trade": ("carry/",),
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
    """Largest fall of the sum of returns from its highest point."""
    total = np.concatenate([[0.0], np.cumsum(x)])
    return float((np.maximum.accumulate(total) - total).max())


def strategy_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    header = ["", "dev, net", "Sharpe", "holdout, net", "above bills [95%]", "Sharpe", "worst fall"]
    rows = []
    for title, prefixes in GROUPS.items():
        rows.append([f"*{title}*", *[""] * (len(header) - 1)])
        for name, label in NAMES.items():
            if not name.startswith(prefixes) or name not in r.dev["strategies"]:
                continue
            cells = []
            for split in SPLITS:
                net, excess = r.net(split, name)[1], r.excess(split, name)
                cells.append(_percent(net.mean() * YEAR))
                cells += [_interval(excess)] if split == "holdout" else []
                cells.append(f"{stats.sharpe(excess):.2f}")
            rows.append([label, *cells, _percent(-drawdown(net))])
    return header, rows


def summary_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    """The short version for the front page."""
    shown = (
        "blend/boosted",
        "model/boosted",
        "model/composite",
        "factor/taker_flow",
        "trend/horizons",
        "factor/momentum",
        "fundamental/composite",
        "carry/ten_coins",
        "reversal/week",
        "benchmark/market",
    )
    header = [
        "net a year, after all costs",
        "dev",
        "holdout",
        "holdout above bills [95%]",
        "worst fall",
    ]
    rows = []
    for name in shown:
        dev, holdout = (r.net(s, name)[1] for s in SPLITS)
        cells = [_percent(dev.mean() * YEAR), _percent(holdout.mean() * YEAR)]
        cells += [_interval(r.excess("holdout", name)), _percent(-drawdown(holdout))]
        rows.append([NAMES[name], *cells])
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
    header = ["", "Sharpe, dev", "DSR", "PBO", "holdout above bills [95%]", "verdict"]
    rows = []
    for name in load_toml("factors.toml")["evaluation"]["candidates"]:
        g = gate(r, name)
        numbers = [f"{g['sharpe']:.2f}", f"{g['deflated']:.2f}", f"{g['overfitting']:.2f}"]
        verdict = "promoted" if g["promoted"] else "rejected"
        rows.append([NAMES[name], *numbers, _interval(r.excess("holdout", name)), verdict])
    return header, rows


def year_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    """Net return, and Sharpe ratio above bills, by year. 2024 is split where the holdout begins."""
    shown = ("blend/boosted", "model/boosted", "trend/horizons", "carry/ten_coins")
    shown += ("model/composite",)
    periods = {}
    for split in SPLITS:
        for y in range(2020, 2027):
            label = str(y) if y != 2024 else f"2024, {'first' if split == 'dev' else 'second'} half"
            periods[label, split] = y
    header = ["", *(NAMES[n].strip("*") for n in shown)]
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
        "traded a day",
    ]
    rows = []
    for name in ("blend/boosted", "model/boosted", "trend/horizons", "carry/ten_coins"):
        y = r.holdout["strategies"][name]["yearly"]
        cells = [_percent(y["price"]), _percent(y["funding"])]
        cells += [_percent(-y[k]) for k in ("fees", "spread", "impact")]
        net = r.net("holdout", name)[1].mean() * YEAR
        rows.append(
            [NAMES[name].strip("*"), *cells, _percent(net), f"{100 * y['turnover'] / YEAR:.0f}%"]
        )
    return header, rows


def variant_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    names = {"blend/boosted": "blend", "model/boosted": "learned model"}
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
        "flow_28": "Buying pressure on the perpetual, four weeks",
        "spot_flow_28": "Buying pressure on the coin, four weeks",
        "return_28": "Return, four weeks",
        "return_7": "Return, one week",
        "volatility_28": "Volatility, four weeks",
    }
    header = [
        "mean rank, \u22121 to +1",
        *(f"{side}, {s}" for s in SPLITS for side in ("bought", "sold")),
    ]
    leanings = [r.split(s)["explain"]["leanings"] for s in SPLITS]
    rows = [[label, *(f"{v:+.2f}" for x in leanings for v in x[n])] for n, label in names.items()]
    return header, rows


def rise_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    levels = ("low", "middle", "high")
    header = ["return last week", *(f"{b} buying, {s}" for s in SPLITS for b in levels)]
    tables = [r.split(s)["explain"]["rise_and_buying"] for s in SPLITS]
    rows = [[levels[i], *(_percent(v, 2) for t in tables for v in t[i])] for i in range(3)]
    return header, rows


def size_rows(r: FactorResults) -> tuple[list[str], list[list[str]]]:
    parts = [r.split(s)["explain"]["by_size"] for s in SPLITS]
    header = ["net, a year, by place in the volume ranking", *SPLITS]
    return header, [[place, *(_percent(p[place]) for p in parts)] for place in parts[0]]


def growth_figure(r: FactorResults, path: Path) -> None:
    """Sum of net returns of the blend and its three parts, development and holdout."""
    import matplotlib.pyplot as plt

    from orpflow.studies.report import AQUA, BLUE, GRAY, INK, MUTED, ORANGE, _axes, _save

    parts = {
        "blend/boosted": ("Blend", BLUE),
        "model/boosted": ("Learned model", ORANGE),
        "trend/horizons": ("Trends", AQUA),
        "carry/ten_coins": ("Carry trade", GRAY),
    }
    fig, ax = plt.subplots(figsize=(10, 4.4))
    start = r.net("dev", "blend/boosted")[0][0]
    border = np.datetime64(r.holdout["first"])
    for name, (label, color) in parts.items():
        (d0, x0), (d1, x1) = (r.net(s, name) for s in SPLITS)
        days = np.concatenate([d0[d0 >= start], d1])
        total = 100 * np.cumsum(np.concatenate([x0[d0 >= start], x1]))
        width = 2.4 if name == "blend/boosted" else 1.6
        ax.plot(days, total, color=color, linewidth=width, label=label, solid_capstyle="round")
    ax.axvline(border, color=MUTED, linewidth=1.2, dashes=(4, 3))
    note = {"fontsize": 9, "color": MUTED, "va": "top", "xycoords": ("data", "axes fraction")}
    ax.annotate(
        "holdout, opened once", (border, 0.98), xytext=(6, 0), textcoords="offset points", **note
    )
    _axes(ax, "Net return after fees, spread, impact and funding", "", "sum of daily returns, %")
    ax.axhline(0, color=MUTED, linewidth=1.0, zorder=1)
    fig.legend(loc="upper left", ncols=4, frameon=False, labelcolor=INK, bbox_to_anchor=(0.05, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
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
}
