"""What the usual mistakes in choosing assets would have made of the same strategies.

A backtest is flattered if it knows which contracts would survive, or if it takes the list of
what is popular today. The study trades on each day what could be traded on that day, and keeps a
contract that ended until its last trade. Here the same strategies run with one mistake at a
time, the learned model fitted again each time. The distance to the published result is the bias.
The last line is no mistake but another rule: it shows what new contracts are worth.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import date
from multiprocessing import get_context

import numpy as np

from orpflow import stats
from orpflow.factors.evidence import headline
from orpflow.factors.market import YEAR, bill_yield
from orpflow.factors.study import CONFIG, Result, Study
from orpflow.factors.suite import period

WORKERS = 3
MISTAKES = {
    "published": {},
    "only contracts that still trade": {"survivors": True},
    "only the most traded of today": {"todays_list": True},
    "shares and commodities as well": {"everything": True},
    "only contracts older than 180 days": {"history_days": 180},
}
TESTED = (
    "blend/boosted",
    "model/boosted",
    "model/walk_forward",
    "factor/taker_flow",
    "trend/horizons",
    "fundamental/composite",
    "factor/momentum",
)
WIDE = ("published", "only contracts that still trade")  # also with 200 contracts
WORSE_END = 0.10  # a further loss on every position that is open when a contract ends


def last_row(alive: np.ndarray) -> np.ndarray:
    """Row of the last trading day of each contract."""
    return len(alive) - 1 - np.argmax(alive[::-1], axis=0)


def ends(alive: np.ndarray) -> np.ndarray:
    """Contracts that stopped trading before the data end."""
    return alive.any(axis=0) & ~alive[-1]


def facts(s: Study) -> dict:
    """How many contracts there were, how many are gone, and what the universe held of them."""
    m, member, gone = s.m, s.member, ends(s.m.alive)
    first = np.datetime64(CONFIG["sample"]["dev"])
    use = m.days >= first
    ever = member[use].any(axis=0)
    out = {"contracts": len(m.names), "gone": int(gone.sum())}
    out |= {"traded": int(ever.sum()), "traded_gone": int((ever & gone).sum())}
    out["by_year"] = {}
    for y in range(2021, int(str(m.days[-1])[:4]) + 1):
        d = int(np.searchsorted(m.days, np.datetime64(f"{y}-01-01")))
        out["by_year"][str(y)] = [int(member[d].sum()), int((member[d] & gone).sum())]
    out["youngest"] = int(np.nanmin(m.listed[member]))
    return out


def worse_end(r: Result, alive: np.ndarray, loss: float = WORSE_END) -> np.ndarray:
    """Daily extra loss if every position still open at the end of a contract is closed badly."""
    out, gone, last = np.zeros(len(alive)), ends(alive), last_row(alive)
    for b in r.books:
        for j in np.flatnonzero(gone):
            out[last[j] + 1] -= loss * abs(b.holdings[last[j], j])
    return out


def _measure(s: Study, name: str) -> dict:
    """Net return a year and Sharpe ratio above bills by split, and what ended contracts gave."""
    run, setup = headline(name)
    if setup:
        s = s.varied(**setup)
    r, days = run(s), s.m.days
    end, gone = worse_end(r, s.m.alive), ends(s.m.alive)
    each = np.sum([b.by_contract for b in r.books], axis=0)
    out = {}
    for split in ("dev", "holdout"):
        first, last = (np.datetime64(d) for d in period(split))
        use = (days >= first) & (days <= last) & (np.arange(len(days)) >= r.first)
        excess = r.net - bill_yield(days) / YEAR
        out[split] = {
            "net": round(float(r.net[use].mean()) * YEAR, 6),
            "sharpe": round(stats.sharpe(excess[use]), 3),
            "worse_end": round(float((r.net + end)[use].mean()) * YEAR, 6),
            "sharpe_worse_end": round(stats.sharpe((excess + end)[use]), 3),
            "from_gone": round(float(each[use][:, gone].sum(axis=1).mean()) * YEAR, 6),
        }
    return out


def _run(job: tuple[date, str]) -> dict:
    last, mistake = job
    changes = MISTAKES[mistake]
    s = Study(last).varied(**changes) if changes else Study(last)
    names = (*TESTED, "blend/200 contracts") if mistake in WIDE else TESTED
    return {"strategies": {n: _measure(s, n) for n in names}, "facts": facts(s)}


def evaluate(last: date | None = None) -> dict:
    last = last or date.fromisoformat(CONFIG["sample"]["holdout_last"])
    with ProcessPoolExecutor(WORKERS, get_context("spawn")) as pool:
        found = list(pool.map(_run, ((last, mistake) for mistake in MISTAKES)))
    return {"last": str(last)} | dict(zip(MISTAKES, found, strict=True))
