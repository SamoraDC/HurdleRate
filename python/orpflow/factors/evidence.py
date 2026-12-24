"""Attempts to break the result: what the learned model finds when there is nothing to find.

* **Placebos.** The model is fitted on a shuffled target. Whatever it earns then is a mistake in the
  machinery of fitting and trading. It says nothing about the choice of contracts: see ``bias``.
* **Cross-validation.** The days on which the model trades are cut into parts. It is fitted without
  some of them and judged on those, for every choice of parts (combinatorial purged
  cross-validation, Lopez de Prado, 2018).
* **Later days.** Development was first computed without any later day in memory. If anything looked
  ahead, the same days would come out differently with six years loaded.
* **Delays.** The same positions, taken days later. What is really known about the next week fades
  slowly. What leaked from the next day is gone at once.
* **Costs.** Twice and three times what the model says, because small coins are hard to price.
* **Accounts.** The same strategies with less money, where the exchange's smallest order matters.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from itertools import combinations, pairwise, product
from multiprocessing import get_context

import numpy as np

from orpflow import stats
from orpflow.config import ROOT
from orpflow.factors import learned
from orpflow.factors.market import YEAR, bill_yield
from orpflow.factors.strategies import BOOSTED, STRATEGIES, Strategy
from orpflow.factors.study import CONFIG, Result, Study

CHECKS, ACCOUNTS = CONFIG["evidence"], CONFIG["accounts"]
WORKERS = 4
DELAYED = (
    "blend/boosted",
    "blend/200 contracts",
    "model/boosted",
    "factor/taker_flow",
    "trend/horizons",
)
FUNDED = (*DELAYED, "fundamental/composite", "factor/momentum")
DOUBLED = ("blend/boosted", "blend/200 contracts")  # also with positions twice as large


def headline(name: str) -> tuple[Strategy, dict]:
    """A strategy and the setup it runs in."""
    if name == "blend/200 contracts":
        return STRATEGIES["blend/boosted"], {"size": 200}
    return STRATEGIES[name], {}


def ratios(r: Result, days: np.ndarray, use: np.ndarray | None = None) -> dict[str, float]:
    """Sharpe ratios before trading costs, and after all costs above Treasury bills."""
    use = np.arange(len(days)) >= r.first if use is None else use
    before = (r.part("price") + r.part("funding"))[use]
    after = (r.net - bill_yield(days) / YEAR)[use]
    return {"before": round(stats.sharpe(before), 3), "after": round(stats.sharpe(after), 3)}


def shuffled(y: np.ndarray, seed: int) -> np.ndarray:
    """The same values on every day, handed to other contracts."""
    rng, out = np.random.default_rng(seed), y.copy()
    for row in out:
        known = np.flatnonzero(np.isfinite(row))
        row[known] = row[rng.permutation(known)]
    return out


def parts(first: int, last: int) -> list[slice]:
    """The days from row ``first`` to ``last``, cut into the parts of the cross-validation."""
    edges = np.linspace(first, last, CHECKS["groups"] + 1).round().astype(int)
    return [slice(a, b) for a, b in pairwise(edges)]


def seen(groups: list[slice], left_out: tuple[int, ...], first: int, rows: int) -> np.ndarray:
    """Days from row ``first`` on that a fit may use: none whose week touches a part left out.

    The target of a day runs over the following ``horizon + 1`` days. After a part that was left
    out, ``gap_days`` more are dropped, because features look back.
    """
    week = CONFIG["learned"]["horizon_days"] + 1
    use = np.zeros(rows, bool)
    use[first : groups[-1].stop] = True
    for k in left_out:
        use[max(groups[k].start - week, 0) : groups[k].stop + week + CHECKS["gap_days"]] = False
    return use


def paths(forecasts: dict[tuple[int, ...], np.ndarray], groups: list[slice]) -> list[np.ndarray]:
    """Forecasts for all days, put together from fits that did not see each part.

    Each part was left out several times. The first path takes the first forecast of every part,
    the second path the second, and so on.
    """
    count = sum(0 in pick for pick in forecasts)
    out = [np.full(next(iter(forecasts.values())).shape, np.nan) for _ in range(count)]
    for g, rows in enumerate(groups):
        for path, pick in zip(out, (p for p in forecasts if g in p), strict=True):
            path[rows] = forecasts[pick][rows]
    return out


def _begin(last: date) -> None:
    global _study
    _study = Study(last)
    # Once for all jobs: what is there when a study is varied is handed on.
    _ = _study.spot, _study.fundamentals, _study.forecast


def _placebo(seed: int) -> dict[str, float]:
    s = _study
    y = shuffled(s.next_week, seed)
    view = learned.predict(s.exposures[1], y, s.member, s.m.days, seeds=(seed,))
    return ratios(Result((s.book(view),)), s.m.days)


def _row(s: Study, name: str) -> int:
    """Row of one of the dates in the configuration of the learned model."""
    return int(np.searchsorted(s.m.days, np.datetime64(CONFIG["learned"][name])))


def _groups(s: Study) -> list[slice]:
    """The same days on which the traded model forecasts, or the two could not be compared."""
    return parts(_row(s, "first_forecast"), len(s.m.days))


def _left_out(pick: tuple[int, ...]) -> np.ndarray:
    """Forecasts for the parts in ``pick`` from a fit on the others."""
    s, cfg = _study, CONFIG["learned"]
    x, y, groups = np.nan_to_num(s.exposures[1]), s.next_week, _groups(s)
    allowed = seen(groups, pick, _row(s, "first_fit_day"), len(y))
    use = allowed[:, None] & np.isfinite(y) & s.member
    out = np.full(y.shape, np.nan, np.float32)
    ahead = np.zeros(y.shape, bool)
    for k in pick:
        ahead[groups[k]] = s.member[groups[k]]
    out[ahead] = learned.fitted(
        x[use], y[use], x[ahead], cfg["trees"], cfg["rounds"], tuple(range(cfg["seeds"]))
    )
    return out


def _path(view: np.ndarray) -> dict[str, float]:
    return ratios(Result((_study.book(view),)), _study.m.days)


def _split(job: tuple[tuple[int, ...], np.ndarray]) -> dict[str, float]:
    """Result on the parts that one fit did not see, once the book is fully invested."""
    pick, view = job
    use, wait = np.zeros(len(view), bool), _study.setup.holding_days
    for k in pick:
        rows = _groups(_study)[k]
        use[rows.start + wait : rows.stop] = True
    return ratios(Result((_study.book(view),)), _study.m.days, use)


def _walk_forward(_: None) -> dict[str, float]:
    return ratios(BOOSTED(_study), _study.m.days)


def _changed_by_later_days(name: str) -> float:
    """Largest change of a daily development result, in basis points of the capital."""
    published = json.loads((ROOT / "reports/research/factors_dev.json").read_text())
    known = published["strategies"][name]
    first = int(np.searchsorted(_study.m.days, np.datetime64(known["first"])))
    net = STRATEGIES[name](_study).net[first : first + len(known["net_bps"])]
    return round(float(np.abs(1e4 * net - known["net_bps"]).max()), 4)


def _delayed(job: tuple[str, int]) -> dict[str, float]:
    name, days = job
    run, setup = headline(name)
    return ratios(run(_study.varied(delay_days=days, **setup)), _study.m.days)


def _dearer(job: tuple[str, float]) -> dict[str, float]:
    """Holdout result if every fee, spread and price impact were this many times larger."""
    name, scale = job
    run, setup = headline(name)
    r, days = run(_study.varied(cost_scale=scale, **setup)), _study.m.days
    use = days > np.datetime64(CONFIG["sample"]["dev_last"])
    after = ratios(r, days, use)["after"]
    return {"net": round(float(r.net[use].mean()) * YEAR, 4), "sharpe": after}


def _account(job: tuple[str, float, int]) -> dict:
    """Daily net returns of an account, with ``times`` the usual positions."""
    name, capital, times = job
    run, setup = headline(name)
    r = run(_study.varied(capital=capital * times, whole_orders=True, **setup))
    keep = np.arange(len(_study.m.days)) >= r.first
    keep &= _study.m.days >= np.datetime64(CONFIG["sample"]["dev"])
    return {
        "first": str(_study.m.days[keep][0]),
        "net_bps": [round(float(v) * 1e4 * times, 2) for v in r.net[keep]],
        "gross_exposure": round(float(r.part("gross")[keep].mean()) * times, 3),
        "largest_exposure": round(float(r.part("gross")[keep].max()) * times, 3),
    }


def evaluate(last: date | None = None) -> dict:
    last = last or date.fromisoformat(CONFIG["sample"]["holdout_last"])
    delays, scales = (list(product(DELAYED, CHECKS[k])) for k in ("delays", "cost_scales"))
    funded = [(n, c, 1) for n, c in product(FUNDED, ACCOUNTS["capitals"])]
    funded += [(n, c, 2) for n, c in product(DOUBLED, ACCOUNTS["capitals"])]
    picks = list(combinations(range(CHECKS["groups"]), CHECKS["left_out"]))
    with ProcessPoolExecutor(WORKERS, get_context("spawn"), _begin, (last,)) as pool:
        later_days = dict(
            zip(STRATEGIES, pool.map(_changed_by_later_days, STRATEGIES), strict=True)
        )
        late = list(pool.map(_delayed, delays))
        dearer = list(pool.map(_dearer, scales))
        accounts = list(pool.map(_account, funded))
        forecasts = dict(zip(picks, pool.map(_left_out, picks), strict=True))
        whole = paths(forecasts, _groups(Study(last)))
        out = {"last": str(last), "model": pool.submit(_walk_forward, None).result()}
        apart, each = pool.map(_path, whole), pool.map(_split, forecasts.items())
        out["cross_validation"] = {"paths": list(apart), "splits": list(each)}
        out["placebos"] = list(pool.map(_placebo, range(CHECKS["placebos"])))
    out["later_days"] = later_days
    for key, jobs, found in (("delays", delays, late), ("costs", scales, dearer)):
        out[key] = {n: {} for n in DELAYED}
        for (name, setting), result in zip(jobs, found, strict=True):
            out[key][name][str(setting)] = result
    out["accounts"] = [
        {"strategy": n, "capital": c, "times": t} | found
        for (n, c, t), found in zip(funded, accounts, strict=True)
    ]
    return out
