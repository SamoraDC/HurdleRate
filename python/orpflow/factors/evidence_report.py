"""Tables about how far the results of the factor study can be trusted, and what they are worth.

Made from four published files: the results of the two splits, the daily returns of all trials,
and the attempts to break the result.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from orpflow import stats
from orpflow.factors import allocate, trials
from orpflow.factors.confidence import (
    LATER_STARTS,
    Search,
    Verdict,
    Whole,
    bills,
    judge,
    search,
    whole,
)
from orpflow.factors.report import RESULTS, SPLITS, YEAR, FactorResults, _interval, _percent
from orpflow.performance import figures, next_year

FILE = RESULTS / "factors_evidence.json"
BIAS = RESULTS / "factors_bias.json"
JUDGED = (
    "blend/boosted",
    "blend/200 contracts",
    "model/boosted",
    "model/walk_forward",
    "factor/taker_flow",
    "trend/horizons",
    "fundamental/composite",
    "factor/momentum",
)
SHORT = {
    "blend/boosted": "Blend",
    "blend/200 contracts": "Blend, 200 contracts \u2020",
    "model/boosted": "Learned model",
    "model/walk_forward": "Linear model",
    "model/composite": "Plain average",
    "factor/taker_flow": "Buying pressure",
    "trend/horizons": "Trends",
    "fundamental/composite": "Fundamentals",
    "factor/momentum": "Momentum",
    "factor/carry": "Low funding",
    "carry/ten_coins": "Carry trade",
    "reversal/week": "Mean reversion",
}
LARGEST = "The largest gain within the limits on risk"
RULES = {  # with the money beyond the capital borrowed or not
    "Equal parts of every family that has earned something": (allocate.winners, False),
    LARGEST: (allocate.largest_gain, False),
    "The same, if what goes beyond the capital is borrowed": (allocate.largest_gain, True),
    "The best single configuration so far": (allocate.best_so_far, False),
}


@dataclass(frozen=True)
class Evidence:
    """The published files, and what several tables compute from them."""

    results: FactorResults
    checks: dict
    bias: dict

    @cached_property
    def search(self) -> Search:
        return search(self.results)

    @cached_property
    def verdicts(self) -> dict[str, Verdict]:
        return judge(self.search)

    @cached_property
    def whole(self) -> Whole:
        return whole(self.search)

    @cached_property
    def machines(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Daily net returns and shares of each rule that knows only the past."""
        days, families = trials.read()
        paid = bills(self.results, days)
        net = allocate.by_family(families)[1]
        every = np.column_stack([x for found in families.values() for x in found.values()])
        return {
            label: allocate.follow(
                every if rule is allocate.best_so_far else net, paid, days, rule, borrow
            )
            for label, (rule, borrow) in RULES.items()
        }

    def net(self, split: str, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Days and daily net returns of a headline strategy, from its first position on."""
        s = self.search
        x = s.excess[:, s.column(name)] + bills(self.results, s.days)
        use = s.rows(split) & np.isfinite(x)
        return s.days[use], x[use]

    def account(self, name: str, capital: float, times: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Days and daily net returns of an account of this size."""
        for a in self.checks["accounts"]:
            if (a["strategy"], a["capital"], a["times"]) == (name, capital, times):
                x = np.array(a["net_bps"]) / 1e4
                return np.datetime64(a["first"]) + np.arange(len(x)), x
        raise KeyError((name, capital, times))


def load(results: FactorResults | None) -> Evidence | None:
    if results is None or not all(p.exists() for p in (FILE, BIAS, trials.TABLE)):
        return None
    return Evidence(results, *(json.loads(p.read_text()) for p in (FILE, BIAS)))


def confidence_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    header = [
        "",
        "settings tried",
        "PBO",
        "picked one loses",
        "Sharpe, dev",
        "DSR",
        "DSR, effective",
        "Sharpe, holdout",
        "p, dev",
        "p, holdout",
        "p, all days",
        "p, against zero",
    ]
    rows = []
    for name in SHORT:
        v = e.verdicts[name]
        cells = [str(v.trials), f"{v.dev.overfitting:.2f}", f"{v.dev.loss:.2f}"]
        cells += [f"{x:.2f}" for x in (v.sharpe["dev"], v.deflated, v.deflated_effective)]
        cells += [f"{v.sharpe['holdout']:.2f}"]
        # The holdout is why this one is looked at, so it cannot speak for it.
        later = name == trials.NOTICED_LATER
        cells += [
            _chance(v.p_dev),
            *("" if later else _chance(p) for p in (v.p_holdout, v.p_whole, v.p_any)),
        ]
        rows.append([SHORT[name], *cells])
    return header, rows


def _chance(p: float) -> str:
    return f"{p:.3f}" if p >= 0.001 else "< 0.001"


def trust_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """The short version for the front page."""
    header = [
        "",
        "PBO",
        "DSR",
        "chance that the best of all worthless trials looks this good",
        "holdout, a year on $100,000 (largest fall)",
    ]
    rows = []
    for name in (n for n in JUDGED if n != "model/walk_forward"):
        v, gain = e.verdicts[name], _gain(e, name, 1e5)
        later = name == trials.NOTICED_LATER
        chance = f"{_chance(v.p_dev)} (development)" if later else _chance(v.p_whole)
        rows.append([SHORT[name], f"{v.dev.overfitting:.2f}", f"{v.deflated:.2f}", chance, gain])
    return header, rows


def search_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    w = e.whole
    (first, dev), (_, every) = w.days["dev"], w.days["all"]
    since = f"{first.astype(object):%B %Y}"

    def between(split: str) -> str:
        return " to ".join(f"{x:.2f}" for x in w.windows[split])

    others = [w.others[split] for split in ("dev", "all")]
    return ["the whole search", ""], [
        ["Configurations", str(w.trials)],
        ["By chance as good as this many independent ones", f"{w.independent:.0f}"],
        [f"PBO, {since} to June 2024, {dev} days", f"{w.dev.overfitting:.2f}"],
        [f"PBO, {since} to November 2026, {every} days", f"{w.whole.overfitting:.2f}"],
        [
            f"The two if they begin up to {LATER_STARTS} months later",
            f"{between('dev')}; {between('all')}",
        ],
        [
            "The two without the blends and learned models",
            "; ".join(f"{o.overfitting:.2f}" for o in others),
        ],
        ["The best of one half of all days loses on the other half", f"{w.whole.loss:.2f}"],
        ["The same without the blends and learned models", f"{others[1].loss:.2f}"],
        [
            "Its Sharpe ratio where it was picked, and on the other half",
            f"{w.whole.inside:.2f}, {w.whole.outside:.2f}",
        ],
        ["Rank correlation of Sharpe ratios, development with holdout", f"{w.persistence:.2f}"],
        ["The same among blends and learned models only", f"{w.among_the_best:.2f}"],
        [
            f"Holdout Sharpe ratio of the {w.about_two[0]} with about 2 in development",
            f"{w.about_two[1]:.2f}",
        ],
    ]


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
    "Net return, a year": ("return", "%"),
    "Volatility, a year": ("volatility", "1%"),
    "Sharpe ratio, above bills": ("sharpe", ""),
    "Sortino ratio, above bills": ("sortino", ""),
    "Calmar ratio": ("calmar", ""),
    "Largest fall": ("max_drawdown", "-%"),
    "Longest time below a high, days": ("longest_wait", "d"),
    "Worst month": ("worst_month", "%"),
    "Best month": ("best_month", "%"),
    "Months with a gain": ("months_up", "0%"),
    "One day in twenty loses more than": ("var_95", "2%"),
    "and then on average": ("cvar_95", "2%"),
    "Gains for each dollar lost": ("profit_factor", ""),
    "Correlation with the market": ("market", ""),
    "Above bills and not explained by the market, a year": ("alpha", "%"),
    "Skewness": ("skew", ""),
    "Kurtosis (3 is normal)": ("kurtosis", "1"),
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
    """Average gain a year in the holdout and the largest fall, in dollars."""
    days, x = e.account(name, capital, times)
    use = days >= e.search.border
    f = figures(x[use], np.zeros(use.sum()), days[use])
    return f"{_dollars(capital * f['return'])} ({_dollars(-capital * f['max_drawdown'])})"


def account_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """Average gain a year in the holdout, and the largest fall."""
    capitals = sorted({a["capital"] for a in e.checks["accounts"]})
    header = ["holdout: gain a year (largest fall)", *(f"${c:,.0f}" for c in capitals)]
    held = dict.fromkeys((a["strategy"], a["times"]) for a in e.checks["accounts"])
    rows = []
    for name, times in sorted(held, key=lambda k: (list(SHORT).index(k[0]), k[1])):
        cells = [_gain(e, name, c, times) for c in capitals]
        rows.append([SHORT[name] + (", positions twice as large" if times > 1 else ""), *cells])
    return header, rows


def calendar_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """Gain of the blend in each calendar year, by the size of the account."""
    capitals = sorted({a["capital"] for a in e.checks["accounts"]})
    header = ["blend, gain in dollars", *(f"${c:,.0f}" for c in capitals)]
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
    rows.append(["Sum", *(_dollars(c * found[c][1].sum()) for c in capitals)])
    return header, rows


def outlook_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """A year drawn from the holdout, for 100,000 dollars."""
    capital = 1e5
    header = [
        "twelve months, $100,000",
        "one case in twenty is worse",
        "middle",
        "one in twenty is better",
        "loses money",
        "largest fall, typical (bad)",
    ]
    rows = []
    for times, label in ((1, "Blend"), (2, "Blend, positions twice as large")):
        days, x = e.account("blend/boosted", capital, times)
        use = days >= e.search.border
        gain = (x[use] - bills(e.results, days[use])).mean() * YEAR
        for less, what in ((0.0, "as in the holdout"), (gain / 2, "half of the gain above bills")):
            y = next_year(x[use], less)
            cells = [_dollars(capital * y[k]) for k in ("low", "middle", "high")]
            falls = f"{_dollars(-capital * y['fall'])} ({_dollars(-capital * y['bad_fall'])})"
            rows.append([f"{label}, {what}", *cells, f"{100 * y['loses']:.0f}%", falls])
    return header, rows


def machine_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """What a machine without hindsight would have made of the same search."""
    days, paid = e.search.days, bills(e.results, e.search.days)
    header = ["", "net, a year", "above bills [95%]", "Sharpe", "largest fall", "Sharpe, holdout"]
    rows = []
    for label, (net, _) in e.machines.items():
        use = np.isfinite(net)
        f = figures(net[use], paid[use], days[use])
        late = use & (days >= e.search.border)
        cells = [_percent(f["return"]), _interval((net - paid)[use]), f"{f['sharpe']:.2f}"]
        cells += [_percent(-f["max_drawdown"]), f"{stats.sharpe((net - paid)[late]):.2f}"]
        rows.append([label, *cells])
    return header, rows


def attempt_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """The learned model when there is nothing to learn, and on data it did not see."""
    c = e.checks
    header = ["learned model, 2021 to 2026", "Sharpe before trading costs", "after all costs"]

    def spread(found: list[dict]) -> list[str]:
        out = []
        for k in ("before", "after"):
            x = np.array([f[k] for f in found])
            out.append(f"{np.median(x):.2f} [{x.min():.2f}, {x.max():.2f}]")
        return out

    parts = c["cross_validation"]
    return header, [
        ["As traded: fitted on the past", *(f"{c['model'][k]:.2f}" for k in ("before", "after"))],
        [f"{len(parts['paths'])} histories put together from other fits", *spread(parts["paths"])],
        [f"{len(parts['splits'])} pairs of periods that were left out", *spread(parts["splits"])],
        [f"{len(c['placebos'])} models fitted on a shuffled target", *spread(c["placebos"])],
    ]


def cost_scale_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """Holdout results with dearer trading."""
    found = e.checks["costs"]
    scales = list(next(iter(found.values())))
    header = ["holdout, net a year (Sharpe ratio)"]
    header += ["costs as modelled" if k == "1" else f"{k} times as high" for k in scales]
    rows = [
        [SHORT[n], *(f"{_percent(r[k]['net'])} ({r[k]['sharpe']:.2f})" for k in scales)]
        for n, r in found.items()
    ]
    return header, rows


def fact_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """How many of the contracts that were traded each year are gone today."""
    f = e.bias["published"]["facts"]
    years = f["by_year"]
    header = ["on the first day of", *years]
    return header, [
        ["contracts in the universe", *(str(n) for n, _ in years.values())],
        ["of them gone by November 2026", *(str(g) for _, g in years.values())],
    ]


def bias_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """Net return a year in both periods, as published and with one mistake at a time."""
    labels = {
        "published": "as published",
        "only contracts that still trade": "only survivors",
        "only the most traded of today": "today's most traded",
        "shares and commodities as well": "shares and commodities as well",
        "only contracts older than 180 days": "a rule: older than 180 days",
    }

    def cell(found: dict, key: str) -> str:
        return " / ".join(_percent(found[s][key]) for s in SPLITS)

    header = ["net a year, dev / holdout", *labels.values(), "10% lost on every contract that ends"]
    rows = []
    for name in e.bias["published"]["strategies"]:
        found = [e.bias[k]["strategies"].get(name) for k in labels]
        cells = [cell(v, "net") if v else "" for v in found]
        rows.append([SHORT[name], *cells, cell(found[0], "worse_end")])
    return header, rows


def delay_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    found = e.checks["delays"]
    delays = list(next(iter(found.values())))
    header = [
        "Sharpe ratio, traded later by",
        *("on time" if d == "0" else f"{d} days" for d in delays),
    ]
    header = [h.replace("1 days", "1 day") if h == "1 days" else h for h in header]
    rows = [[SHORT[n], *(f"{found[n][d]['after']:.2f}" for d in delays)] for n in found]
    return header, rows


ROWS = {
    "factor_trust": trust_rows,
    "factor_confidence": confidence_rows,
    "factor_search": search_rows,
    "factor_figures": figure_rows,
    "factor_machines": machine_rows,
    "factor_attempts": attempt_rows,
    "factor_delays": delay_rows,
    "factor_cost_scales": cost_scale_rows,
    "factor_facts": fact_rows,
    "factor_bias": bias_rows,
    "factor_accounts": account_rows,
    "factor_calendar": calendar_rows,
    "factor_outlook": outlook_rows,
}
assert set(SHORT) == set(trials.REGISTERED)
