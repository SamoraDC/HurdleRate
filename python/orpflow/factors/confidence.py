"""Selection bias by strategy: PBO, deflated Sharpe ratio and p-values adjusted for the search.

Computed from published files alone: the daily returns of all trials, and the results of the two
splits. Three answers, from the most to the least forgiving:

* the holdout by itself. Nothing was searched there, but many strategies were looked at, so this
  is a fair test only of the one that was named in advance;
* development data, corrected for the size of the search;
* all days, corrected for the search as if the holdout had been searched as well. This is the same
  strict rule for every strategy, whatever was known about it and when.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.stats import combine_pvalues, spearmanr

from orpflow import stats
from orpflow.factors import trials
from orpflow.factors.report import SPLITS, YEAR, FactorResults
from orpflow.snooping import Selection, independent_trials, selection, stepdown

# PBO needs a table without gaps. The nine trials that use fees begin in September 2022, and to wait
# for them would throw away half of development, so whatever begins after this day is left out.
LATEST_START = np.datetime64("2021-07-31")
LATER_STARTS = 17  # months by which the first day is moved, to see how much depends on it
BEST_FAMILIES = ("blend", "learned")


@dataclass(frozen=True)
class Search:
    """All trials on all days, as returns above Treasury bills."""

    days: np.ndarray
    keys: list[tuple[str, str]]
    excess: np.ndarray  # [day, trial], NaN before a trial has its first position
    border: np.datetime64  # first day of the holdout
    paid: np.ndarray | float = 0.0  # what the bills paid each day

    def rows(self, split: str) -> np.ndarray:
        if split == "all":
            return np.ones(len(self.days), bool)
        return (self.days < self.border) == (split == "dev")

    def table(
        self, split: str, families: Iterable[str] | None = None, start: np.datetime64 | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Days on which all trials of the families have positions, and one column for each trial.

        Trials that begin after ``start`` are left out.
        """
        begin = self.days[np.argmax(np.isfinite(self.excess), axis=0)]
        use = begin <= (LATEST_START if start is None else start)
        if families is not None:
            use &= np.isin([f for f, _ in self.keys], list(families))
        x = self.excess[self.rows(split)][:, use]
        whole = np.isfinite(x).all(axis=1)
        return self.days[self.rows(split)][whole], x[whole]

    def column(self, name: str) -> int:
        return self.keys.index(trials.REGISTERED[name])


def bills(r: FactorResults, days: np.ndarray) -> np.ndarray:
    """What Treasury bills paid each day."""
    yearly = r.dev["bills"] | r.holdout["bills"]
    return np.array([yearly[str(m)] for m in days.astype("datetime64[M]")]) / YEAR


def search(r: FactorResults) -> Search:
    days, families = trials.read()
    days = days.astype("datetime64[D]")
    keys = [(f, n) for f, found in families.items() for n in found]
    net = np.column_stack([families[f][n] for f, n in keys])
    border, paid = np.datetime64(r.holdout["first"]), bills(r, days)
    return Search(days, keys, net - paid[:, None], border, paid)


def named_in_advance(v: Verdict) -> float:
    """One p-value from the two independent samples (Fisher), for the primary strategy only."""
    return float(combine_pvalues([v.p_dev, v.p_holdout], method="fisher").pvalue)


@dataclass(frozen=True)
class Verdict:
    """Everything that is known about one strategy."""

    trials: int  # configurations of its family
    dev: Selection  # picking the best of the family, on development data
    whole: Selection  # and on all data
    sharpe: dict[str, float]  # by split
    deflated: float  # DSR on development data, against all trials
    deflated_effective: float  # against as many independent trials as they amount to
    deflated_whole: float  # as if the holdout had been searched as well
    p_dev: float  # corrected for all trials
    p_holdout: float  # not corrected
    p_whole: float  # all days, corrected for all trials
    p_any: float  # the same, but whether it earns anything at all, bills or not


def judge(s: Search) -> dict[str, Verdict]:
    corrected, strict = (stepdown(s.excess[s.rows(split)])[1] for split in ("dev", "all"))
    against_zero = stepdown(s.excess + np.reshape(s.paid, (-1, 1)))[1]
    effective = independent_trials(s.excess[s.rows("dev")])
    headlines = [s.column(name) for name in trials.REGISTERED]
    alone = stepdown(s.excess[s.rows("holdout")][:, headlines])[0]
    out = {}
    for i, (name, (family, _)) in enumerate(trials.REGISTERED.items()):
        k = headlines[i]
        x = {split: s.excess[s.rows(split), k] for split in (*SPLITS, "all")}
        x = {split: v[np.isfinite(v)] for split, v in x.items()}
        out[name] = Verdict(
            trials=sum(f == family for f, _ in s.keys),
            dev=selection(s.table("dev", [family])[1]),
            whole=selection(s.table("all", [family])[1]),
            sharpe={split: stats.sharpe(v) for split, v in x.items()},
            deflated=stats.deflated_sharpe(x["dev"], len(s.keys)),
            deflated_effective=stats.deflated_sharpe(x["dev"], effective),
            deflated_whole=stats.deflated_sharpe(x["all"], len(s.keys)),
            p_dev=float(corrected[k]),
            p_holdout=float(alone[i]),
            p_whole=float(strict[k]),
            p_any=float(against_zero[k]),
        )
    return out


@dataclass(frozen=True)
class Whole:
    """The search as a whole."""

    trials: int
    independent: float  # as many independent trials would look as good by chance
    days: dict[str, tuple[np.datetime64, int]]  # first day and number of days behind each PBO
    dev: Selection
    whole: Selection
    windows: dict[str, tuple[float, float]]  # lowest and highest PBO if the days begin later
    others: dict[str, Selection]  # the same days without the families that did best
    persistence: float  # rank correlation of Sharpe ratios in development and holdout
    among_the_best: float  # the same within the families that did best
    about_two: tuple[int, float]  # how many had about 2 in development, their mean in the holdout
    paper_bar: float  # Sharpe ratio that the paper's own form of the DSR asks for


def _other_windows(s: Search, split: str) -> tuple[float, float]:
    """PBO if the days begin in one of the next months, with every trial that has begun by then."""
    found = [selection(s.table(split)[1]).overfitting]
    month = LATEST_START.astype("datetime64[M]")
    for start in (month + np.arange(1, LATER_STARTS + 1)).astype("datetime64[D]"):
        days, x = s.table(split, start=start)
        found.append(selection(x[days >= start]).overfitting)
    return min(found), max(found)


def _without_the_best(s: Search, split: str) -> Selection:
    """The search on the same days, but without the families that did best."""
    days, x = s.table(split, {f for f, _ in s.keys} - set(BEST_FAMILIES))
    return selection(x[days >= s.table(split)[0][0]])


def whole(s: Search) -> Whole:
    dev, holdout = (s.excess[s.rows(split)] for split in SPLITS)
    x, y = (np.array([stats.sharpe(c[np.isfinite(c)]) for c in t.T]) for t in (dev, holdout))
    best = np.array([f in BEST_FAMILIES for f, _ in s.keys])
    tables = {split: s.table(split) for split in ("dev", "all")}
    in_errors = stats.expected_max_sharpe(len(s.keys), stats.DAYS_PER_YEAR + 1)
    near = np.abs(x - 2) <= 0.2
    return Whole(
        trials=len(s.keys),
        independent=independent_trials(dev),
        days={split: (days[0], len(days)) for split, (days, _) in tables.items()},
        dev=selection(tables["dev"][1]),
        whole=selection(tables["all"][1]),
        windows={split: _other_windows(s, split) for split in tables},
        others={split: _without_the_best(s, split) for split in tables},
        persistence=float(spearmanr(x, y).statistic),
        among_the_best=float(spearmanr(x[best], y[best]).statistic),
        about_two=(int(near.sum()), float(y[near].mean()) if near.any() else float("nan")),
        paper_bar=float(in_errors * x.std(ddof=1)),
    )
