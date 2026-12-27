"""Tables about how far the results of the factor study can be trusted.

Made from published files: the results of the two splits, the daily returns of all trials, the
robustness tests, the bias test and the attribution.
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
from orpflow.factors.report import (
    RESULTS,
    SHORT,
    SPLITS,
    FactorResults,
    _interval,
    _percent,
)
from orpflow.performance import figures
from orpflow.snooping import stepdown

FILE = RESULTS / "factors_evidence.json"
BIAS = RESULTS / "factors_bias.json"
ATTRIBUTION = RESULTS / "factors_attribution.json"
HOURS = ("traded at 00:00", "traded at 04:00", "traded at 12:00")
WEIGHTS = ("dollar neutral only", "same size for every coin")
OTHERS = ("held 3", "held 14", "50 contracts")
WITHOUT = {  # groups of inputs of the boosted trees
    "registered": "as registered",
    "without flow": "without taker imbalance",
    "without funding": "without funding",
    "without price": "without prices",
    "price only": "prices only",
    "with fundamentals": "with fundamentals added",
}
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
LARGEST = "Highest past return within the risk limits"
RULES = {  # the second value: whether leverage is borrowed at the bill rate
    "Equal weights in every family with a positive past excess return": (allocate.winners, False),
    LARGEST: (allocate.largest_gain, False),
    "The same, paying the bill rate on leverage": (allocate.largest_gain, True),
    "Best single configuration so far": (allocate.best_so_far, False),
}


@dataclass(frozen=True)
class Evidence:
    """The published files, and what several tables compute from them."""

    results: FactorResults
    checks: dict
    bias: dict
    attribution: dict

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
    def adjusted(self) -> dict[tuple[str, str], float]:
        """p-value of every trial on all days, corrected for all trials."""
        p = stepdown(self.search.excess)[1]
        return dict(zip(self.search.keys, p.tolist(), strict=True))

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
    files = (FILE, BIAS, ATTRIBUTION)
    if results is None or not all(p.exists() for p in (*files, trials.TABLE)):
        return None
    return Evidence(results, *(json.loads(p.read_text()) for p in files))


def confidence_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    header = [
        "",
        "settings",
        "PBO",
        "pick trails T-bills",
        "Sharpe, dev",
        "DSR",
        "DSR, effective trials",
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


def neighbor_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """The corrected p-value on all days if one setting had been another."""
    header = ["p, all days", "as registered", "other hours, other weights", "held 3 days"]
    header += ["held 14 days", "50 contracts", "median of all variants", "variants below 0.05"]
    rows = []
    for name in ("blend/boosted", "model/boosted"):
        family, trial = trials.REGISTERED[name]
        prefix = f"{trial}, " if family == "blend" else ""
        p = {n: v for (f, n), v in e.adjusted.items() if f == family}
        near = [p[prefix + change] for change in (*HOURS, *WEIGHTS)]
        cells = [_chance(p[trial]), f"{min(near):.2f} to {max(near):.2f}"]
        cells += [f"{p[prefix + change]:.2f}" for change in OTHERS]
        cells += [f"{np.median(list(p.values())):.2f}"]
        cells += [f"{sum(v < 0.05 for v in p.values())} of {len(p)}"]
        rows.append([SHORT[name], *cells])
    return header, rows


def input_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """The boosted trees without one group of inputs at a time, from the table of all trials."""
    rows = []
    for name, label in WITHOUT.items():
        x = e.search.excess[:, e.search.keys.index(("learned", name))]
        parts = (x[e.search.rows(s)] for s in SPLITS)
        rows.append([label, *(f"{stats.sharpe(p[np.isfinite(p)]):.2f}" for p in parts)])
    return ["Sharpe ratio of the boosted trees", *SPLITS], rows


def search_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    w = e.whole
    (first, dev), (_, every) = w.days["dev"], w.days["all"]
    since = f"{first.astype(object):%B %Y}"

    def between(split: str) -> str:
        return " to ".join(f"{x:.2f}" for x in w.windows[split])

    others = [w.others[split] for split in ("dev", "all")]
    return ["the whole search", ""], [
        ["Configurations", str(w.trials)],
        ["Effective number of independent trials", f"{w.independent:.0f}"],
        [f"PBO, {since} to June 2024, {dev} days", f"{w.dev.overfitting:.2f}"],
        [f"PBO, {since} to November 2026, {every} days", f"{w.whole.overfitting:.2f}"],
        [
            f"Range of the two if the sample begins up to {LATER_STARTS} months later",
            f"{between('dev')}; {between('all')}",
        ],
        [
            "The two without blends and boosted trees",
            "; ".join(f"{o.overfitting:.2f}" for o in others),
        ],
        [
            "Share of cases in which the best of one half trails T-bills on the other",
            f"{w.whole.loss:.2f}",
        ],
        ["The same without blends and boosted trees", f"{others[1].loss:.2f}"],
        [
            "Median Sharpe ratio of the pick, in and out of sample",
            f"{w.whole.inside:.2f}, {w.whole.outside:.2f}",
        ],
        ["Rank correlation of Sharpe ratios, development against holdout", f"{w.persistence:.2f}"],
        ["The same among blends and boosted trees only", f"{w.among_the_best:.2f}"],
        [
            f"Mean holdout Sharpe ratio of the {w.about_two[0]} with about 2 in development",
            f"{w.about_two[1]:.2f}",
        ],
    ]


def machine_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """What a machine without hindsight would have made of the same search."""
    days, paid = e.search.days, bills(e.results, e.search.days)
    header = ["", "net a year", "excess [95% CI]", "Sharpe", "max drawdown", "Sharpe, holdout"]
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
    header = ["boosted trees, 2021 to 2026", "Sharpe before trading costs", "after all costs"]

    def spread(found: list[dict]) -> list[str]:
        out = []
        for k in ("before", "after"):
            x = np.array([f[k] for f in found])
            out.append(f"{np.median(x):.2f} [{x.min():.2f}, {x.max():.2f}]")
        return out

    parts = c["cross_validation"]
    return header, [
        ["Walk-forward, as traded", *(f"{c['model'][k]:.2f}" for k in ("before", "after"))],
        [f"Cross-validation: {len(parts['paths'])} full paths", *spread(parts["paths"])],
        [
            f"Cross-validation: {len(parts['splits'])} pairs of left-out periods",
            *spread(parts["splits"]),
        ],
        [f"Placebo: {len(c['placebos'])} models on a shuffled target", *spread(c["placebos"])],
    ]


def cost_scale_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """Holdout results with higher costs."""
    found = e.checks["costs"]
    scales = list(next(iter(found.values())))
    header = ["holdout, net a year (Sharpe ratio)"]
    header += ["costs as modeled" if k == "1" else f"{k}x" for k in scales]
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
        ["delisted by November 2026", *(str(g) for _, g in years.values())],
    ]


def bias_rows(e: Evidence) -> tuple[list[str], list[list[str]]]:
    """Net return a year in both periods, as published and with one mistake at a time."""
    labels = {
        "published": "as published",
        "only contracts that still trade": "survivors only",
        "only the most traded of today": "most traded in Nov 2026",
        "shares and commodities as well": "with shares and commodities",
        "only contracts older than 180 days": "listed for 180 days",
    }

    def cell(found: dict, key: str) -> str:
        return " / ".join(_percent(found[s][key]) for s in SPLITS)

    header = ["net a year, dev / holdout", *labels.values(), "10% lost at each delisting"]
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
        "Sharpe ratio, by delay",
        *("on time" if d == "0" else f"{d} days" for d in delays),
    ]
    header = [h.replace("1 days", "1 day") if h == "1 days" else h for h in header]
    rows = [[SHORT[n], *(f"{found[n][d]['after']:.2f}" for d in delays)] for n in found]
    return header, rows


ROWS = {
    "factor_confidence": confidence_rows,
    "factor_inputs": input_rows,
    "factor_neighbors": neighbor_rows,
    "factor_search": search_rows,
    "factor_machines": machine_rows,
    "factor_attempts": attempt_rows,
    "factor_delays": delay_rows,
    "factor_cost_scales": cost_scale_rows,
    "factor_facts": fact_rows,
    "factor_bias": bias_rows,
}
assert set(SHORT) == set(trials.REGISTERED)
