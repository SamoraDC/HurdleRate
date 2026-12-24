"""How likely is it that a strategy looks good only because many were tried?

Computed from published files alone: the daily returns of all trials, and the results of the two
splits. Three answers, from the most to the least forgiving:

* the holdout by itself. Nothing was searched there, but 24 strategies were looked at, so this is
  a fair test only of the one that was named in advance;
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

    def table(self, split: str, family: str | None = None) -> np.ndarray:
        """Days on which every trial of the family has positions, one column for each trial."""
        use = [k for k, (f, _) in enumerate(self.keys) if family in (None, f)]
        x = self.excess[self.rows(split)][:, use]
        return x[np.isfinite(x).all(axis=1)]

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


def registered(r: FactorResults, split: str) -> tuple[list[str], np.ndarray]:
    """Returns above Treasury bills of the strategies that were looked at in the holdout.

    A gap stands for the days before a strategy had its first position.
    """
    names = [n for n in r.split(split)["strategies"] if not n.startswith("benchmark/")]
    columns = [r.excess(split, n) for n in names]
    out = np.full((max(map(len, columns)), len(names)), np.nan)
    for k, x in enumerate(columns):
        out[len(out) - len(x) :, k] = x
    return names, out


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


def judge(r: FactorResults, s: Search) -> dict[str, Verdict]:
    corrected, strict = (stepdown(s.excess[s.rows(split)])[1] for split in ("dev", "all"))
    effective = independent_trials(s.excess[s.rows("dev")])
    names, table = registered(r, "holdout")
    alone = stepdown(table)[0]
    out = {}
    for name, (family, _) in trials.REGISTERED.items():
        k = s.column(name)
        x = {split: s.excess[s.rows(split), k] for split in (*SPLITS, "all")}
        x = {split: v[np.isfinite(v)] for split, v in x.items()}
        out[name] = Verdict(
            trials=len(s.table("dev", family).T),
            dev=selection(s.table("dev", family)),
            whole=selection(s.table("all", family)),
            sharpe={split: stats.sharpe(v) for split, v in x.items()},
            deflated=stats.deflated_sharpe(x["dev"], len(s.keys)),
            deflated_effective=stats.deflated_sharpe(x["dev"], effective),
            deflated_whole=stats.deflated_sharpe(x["all"], len(s.keys)),
            p_dev=float(corrected[k]),
            p_holdout=float(alone[names.index(name)]),
            p_whole=float(strict[k]),
        )
    return out


@dataclass(frozen=True)
class Whole:
    """The search as a whole."""

    trials: int
    independent: float  # as many independent trials would look as good by chance
    dev: Selection
    whole: Selection
    persistence: float  # rank correlation of Sharpe ratios in development and holdout
    slope: float  # what a Sharpe ratio one higher in development was worth in the holdout


def whole(s: Search) -> Whole:
    dev, holdout = (s.excess[s.rows(split)] for split in SPLITS)
    x, y = (np.array([stats.sharpe(c[np.isfinite(c)]) for c in t.T]) for t in (dev, holdout))
    return Whole(
        trials=len(s.keys),
        independent=independent_trials(dev),
        dev=selection(s.table("dev")),
        whole=selection(s.table("all")),
        persistence=float(spearmanr(x, y).statistic),
        slope=float(np.polyfit(x, y, 1)[0]),
    )
