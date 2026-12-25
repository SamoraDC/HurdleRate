"""Every registered strategy of the factor study, run on one split.

The development split never loads a price from the holdout. The holdout run loads everything,
because signals need history, and reports only the days of the holdout.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import numpy as np

from orpflow import stats
from orpflow.factors import explain, signals, trials
from orpflow.factors.decide import decide
from orpflow.factors.market import YEAR, bill_yield, last_day, resting, universe, volume_rank
from orpflow.factors.portfolio import scores
from orpflow.factors.premia import factor_returns
from orpflow.factors.strategies import BOOSTED, STRATEGIES, smooth_views
from orpflow.factors.study import ANOTHER_UNIVERSE, CONFIG, Result, Study

# How the result depends on choices that could have been made differently. None of these is a
# candidate: they show whether it hangs on a detail.
VARIANTS: dict[str, dict] = {
    "registered": {},
    "costs doubled": {"cost_scale": 2.0},
    "costs tripled": {"cost_scale": 3.0},
    "no costs": {"cost_scale": 0.0},
    "100 thousand dollars": {"capital": 1e5},
    "10 million dollars": {"capital": 1e7},
    "50 million dollars": {"capital": 5e7},
    "held 1 day": {"holding_days": 1},
    "held 3 days": {"holding_days": 3},
    "held 14 days": {"holding_days": 14},
    "held 28 days": {"holding_days": 28},
    "dollar neutral only": {"beta_neutral": False},
    "same size for every coin": {"equal_risk": False},
    "traded at 00:00": {"exec_hour": 0},
    "traded at 04:00": {"exec_hour": 4},
    "traded at 12:00": {"exec_hour": 12},
    "50 contracts": {"size": 50},
    "200 contracts": {"size": 200},
}
VARIED = ("blend/boosted", "model/boosted")
WORKERS = 3  # next to the process that runs everything else
# Features whose typical rank among the model's favourites and rejects is reported.
LEANINGS = ("funding_7", "flow_28", "spot_flow_28", "return_7", "return_28", "volatility_28")


def period(split: str) -> tuple[date, date]:
    """First and last day that a split reports."""
    s = CONFIG["sample"]
    if split == "dev":
        return date.fromisoformat(s["dev"]), date.fromisoformat(s["dev_last"])
    first = date.fromisoformat(s["dev_last"]) + timedelta(days=1)
    return first, date.fromisoformat(s["holdout_last"])


def summary(r: Result, days: np.ndarray, first: date) -> dict:
    """Daily net returns from the first position on, and yearly averages of what made them."""
    keep = days >= np.datetime64(first, "D")
    active = np.flatnonzero(keep & (r.part("gross") > 0))
    if not len(active):
        return {"first": None, "net_bps": []}
    keep &= np.arange(len(days)) >= active[0]
    parts = ("price", "funding", "fees", "spread", "impact", "turnover")
    out = {
        "first": str(days[keep][0]),
        "net_bps": [round(float(x) * 1e4, 2) for x in r.net[keep]],
        "yearly": {p: round(float(r.part(p)[keep].mean()) * YEAR, 4) for p in parts},
        "gross_exposure": round(float(r.part("gross")[keep].mean()), 3),
        "net_exposure": round(float(r.part("net_exposure")[keep].mean()), 3),
    }
    return out


def _in_short(r: Result, days: np.ndarray, first: date) -> dict:
    """Yearly return above Treasury bills with its interval, and the Sharpe ratio."""
    start = max(r.first, int(np.searchsorted(days, np.datetime64(first, "D"))))
    x = (r.net - bill_yield(days) / YEAR)[start:]
    t = stats.mean_test(x)
    yearly = {k: round(v * YEAR, 4) for k, v in (("mean", t.mean), ("lo", t.lo), ("hi", t.hi))}
    return yearly | {"sharpe": round(stats.sharpe(x), 3)}


def _vary(study: Study, first: date) -> dict[str, dict]:
    return {n: _in_short(STRATEGIES[n](study), study.m.days, first) for n in VARIED}


def _bills_by_month(days: np.ndarray) -> dict[str, float]:
    month, value = days.astype("datetime64[M]"), bill_yield(days)
    return {str(k): round(float(value[month == k].mean()), 5) for k in np.unique(month)}


def evaluate(split: str) -> dict:
    first, last = period(split)
    study = Study(last)
    days = study.m.days
    out = {"split": split, "first": str(first), "last": str(last)}
    out["bills"] = _bills_by_month(days[days >= np.datetime64(first, "D")])
    # Another universe or hour means another model: those are fitted in their own processes.
    apart = {k: v for k, v in VARIANTS.items() if ANOTHER_UNIVERSE & set(v)}
    with ProcessPoolExecutor(WORKERS) as pool:
        running = {k: pool.submit(_vary, study.varied(**v), first) for k, v in apart.items()}
        out["strategies"] = {n: summary(run(study), days, first) for n, run in STRATEGIES.items()}
        out["slopes"] = _slopes(study, first)
        out["explain"] = _explain(study, first)
        found = {k: _vary(study.varied(**v), first) for k, v in VARIANTS.items() if k not in apart}
        found |= {k: f.result() for k, f in running.items()}
    out["variants"] = {n: {k: found[k][n] for k in VARIANTS} for n in VARIED}
    return out


def follow(first: date | None = None) -> dict:
    """The strategies named for the months after the holdout, as far as the data go."""
    named, scale = CONFIG["forward"], CONFIG["decision"]["cost_scale"]
    first = first or date.fromisoformat(named["first"])
    last = last_day()
    out = {"first": str(first), "last": str(last), "cost_scale": scale}
    out |= {"strategies": {}, "watched": {}, "changed_bps": {}}
    if last <= first:
        return out

    def judged(result: Result, days: np.ndarray) -> dict:
        return summary(result, days, first) | {"above_bills": _in_short(result, days, first)}

    plain, primary = Study(last), CONFIG["evaluation"]["candidates"][0]
    days = plain.m.days
    for label, changes in named["strategies"].items():
        study = plain.varied(**changes) if changes else plain
        out["changed_bps"][label] = _changed(
            STRATEGIES[primary](study), days, trials.PUBLISHED[label]
        )
        result = STRATEGIES[primary](study.varied(cost_scale=scale))
        new = days >= np.datetime64(first)
        verdict = decide(result.net[new], (result.net - bill_yield(days) / YEAR)[new], first)
        out["strategies"][label] = judged(result, days) | {
            "decision": {"state": verdict.state, "day": str(verdict.day), "why": verdict.why}
        }
    dearer = plain.varied(cost_scale=scale)
    out["watched"] = {n: judged(STRATEGIES[n](dearer), days) for n in named["watched"]}
    # Contracts that nobody has looked up yet and that behave like shares.
    recent = np.datetime64(first) - 31
    wide = universe(plain.m, 200, CONFIG["universe"]["min_daily_volume"])
    out["to_check"] = resting(plain.m, wide, recent)
    return out


def _changed(r: Result, days: np.ndarray, published: tuple[str, str]) -> float:
    """Largest change of a daily result that has already been published, in basis points.

    Anything above the rounding of 0.01 means that the code, the settings or old data are no longer
    those of the study.
    """
    then, families = trials.read()
    known = 1e4 * families[published[0]][published[1]]
    now = 1e4 * r.net[np.searchsorted(days, then.astype("datetime64[D]"))]
    return round(float(np.nanmax(np.abs(now - known))), 3)


def _explain(s: Study, first: date) -> dict:
    """What the learned model buys, why it can, and where its result comes from."""
    names, x = s.exposures
    days = s.m.days >= np.datetime64(first, "D")
    x, ranks = x[days], scores(s.forecast, s.member)[days]
    after = s.next_week * s.vol * np.sqrt(CONFIG["learned"]["horizon_days"] / YEAR)
    rise, bought = (x[..., names.index(n)] for n in ("return_7", "flow_28"))
    net = BOOSTED(s).books[0].by_contract
    rank = signals.lagged(volume_rank(s.m).astype(float), 1)
    return {
        "leanings": {n: explain.leaning(x[..., names.index(n)], ranks) for n in LEANINGS},
        "rise_and_buying": explain.by_thirds(after[days], rise, bought),
        "by_size": explain.by_size(net[days], rank[days]),
        "worst_loss_on_one_contract": round(float(net[days].min()), 4),
    }


def _slopes(s: Study, first: date) -> dict[str, list[float]]:
    """Daily return of each pure factor portfolio, before costs, in daily volatilities."""
    names = list(s.factors)
    x = smooth_views(np.stack([s.factors[n] for n in names], axis=-1), s.setup.holding_days)
    slopes = factor_returns(x, s.m, s.member, s.vol, s.beta)
    # A slope belongs to the day on which its position is open.
    slopes = slopes[(s.m.days + 1 >= np.datetime64(first, "D")) & np.isfinite(slopes).all(axis=1)]
    return {n: [round(float(v), 5) for v in slopes[:, k]] for k, n in enumerate(names)}
