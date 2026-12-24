"""How likely is it that a strategy looks good only because many were tried?

Computed from published files alone: the daily returns of all trials, and the results of the two
splits. Three answers, from the most to the least forgiving:

* the holdout by itself. Nothing was searched there, but many strategies were looked at, so this
  is a fair test only of the one that was named in advance;
* development data, corrected for the size of the search;
* all days, corrected for the search as if the holdout had been searched as well. This is the same
  strict rule for every strategy, whatever was known about it and when.
"""

from __future__ import annotations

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
BEST_FAMILIES = ("blend", "learned")


@dataclass(frozen=True)
class Search:
    """All trials on all days, as returns above Treasury bills."""

    days: np.ndarray
    keys: list[tuple[str, str]]
    excess: np.ndarray  # [day, trial], NaN before a trial has its first position
    border: np.datetime64  # first day of the holdout

    def rows(self, split: str) -> np.ndarray:
        if split == "all":
            return np.ones(len(self.days), bool)
        return (self.days < self.border) == (split == "dev")

    def table(self, split: str, family: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Days on which all trials of the family have positions, and one column for each trial."""
        begin = self.days[np.argmax(np.isfinite(self.excess), axis=0)]
        use = [
            k
            for k, (f, _) in enumerate(self.keys)
            if family in (None, f) and begin[k] <= LATEST_START
        ]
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
    border = np.datetime64(r.holdout["first"])
    return Search(days, keys, net - bills(r, days)[:, None], border)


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


def judge(s: Search) -> dict[str, Verdict]:
    corrected, strict = (stepdown(s.excess[s.rows(split)])[1] for split in ("dev", "all"))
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
            dev=selection(s.table("dev", family)[1]),
            whole=selection(s.table("all", family)[1]),
            sharpe={split: stats.sharpe(v) for split, v in x.items()},
            deflated=stats.deflated_sharpe(x["dev"], len(s.keys)),
            deflated_effective=stats.deflated_sharpe(x["dev"], effective),
            deflated_whole=stats.deflated_sharpe(x["all"], len(s.keys)),
            p_dev=float(corrected[k]),
            p_holdout=float(alone[i]),
            p_whole=float(strict[k]),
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
    windows: dict[str, tuple[float, float]]  # lowest and highest PBO if the days are cut otherwise
    persistence: float  # rank correlation of Sharpe ratios in development and holdout
    among_the_best: float  # the same within the families that did best
    after_two: float  # holdout Sharpe ratio that goes with 2 in development, by a fitted line
    paper_bar: float  # Sharpe ratio that the paper's own form of the DSR asks for


def _other_windows(s: Search, split: str) -> tuple[float, float]:
    """PBO on the days that all trials share, and on all days if a trial starts in cash."""
    x = s.excess[s.rows(split)]
    found = [
        selection(s.table(split)[1]).overfitting,
        selection(x[np.isfinite(x).all(axis=1)]).overfitting,
        selection(np.nan_to_num(x)).overfitting,
    ]
    return min(found), max(found)


def whole(s: Search) -> Whole:
    dev, holdout = (s.excess[s.rows(split)] for split in SPLITS)
    x, y = (np.array([stats.sharpe(c[np.isfinite(c)]) for c in t.T]) for t in (dev, holdout))
    best = np.array([f in BEST_FAMILIES for f, _ in s.keys])
    tables = {split: s.table(split) for split in ("dev", "all")}
    in_errors = stats.expected_max_sharpe(len(s.keys), stats.DAYS_PER_YEAR + 1)
    return Whole(
        trials=len(s.keys),
        independent=independent_trials(dev),
        days={split: (days[0], len(days)) for split, (days, _) in tables.items()},
        dev=selection(tables["dev"][1]),
        whole=selection(tables["all"][1]),
        windows={split: _other_windows(s, split) for split in tables},
        persistence=float(spearmanr(x, y).statistic),
        among_the_best=float(spearmanr(x[best], y[best]).statistic),
        after_two=float(np.polyval(np.polyfit(x, y, 1), 2)),
        paper_bar=float(in_errors * x.std(ddof=1)),
    )
