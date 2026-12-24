"""How much of a good result could be the search for it.

Three questions about a table of daily returns with one column per configuration:

* :func:`selection`: if the best configuration of one half of the days is picked, how does it do on
  the other half? (Bailey, Borwein, Lopez de Prado and Zhu, 2017)
* :func:`stepdown`: how likely is a mean this high for the best of all columns, for the second best,
  and so on, if none of them earns anything? (Romano and Wolf, 2005 and 2016)
* :func:`independent_trials`: how many really different things were tried?
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from orpflow.stats import DAYS_PER_YEAR


@dataclass(frozen=True)
class Selection:
    """What happens to the best configuration of one half of the days on the other half."""

    overfitting: float  # PBO: how often it ends up in the worse half of the configurations
    loss: float  # how often it loses money
    inside: float  # its median Sharpe ratio where it was picked
    outside: float  # and on the days that did not take part
    average: float  # median Sharpe ratio of all configurations, for comparison


def selection(daily: np.ndarray, blocks: int = 16) -> Selection:
    """Combinatorially symmetric cross-validation with Sharpe ratios.

    The days are cut into ``blocks``. Every way of taking half of them is tried once.
    """
    m = np.asarray(daily, float)
    if m.ndim != 2 or m.shape[1] < 2 or m.shape[0] < 2 * blocks or blocks % 2:
        raise ValueError("need two configurations, an even number of blocks and enough days")
    parts = np.array_split(np.arange(len(m)), blocks)
    size = np.array([len(p) for p in parts], float)
    first = np.stack([m[p].sum(axis=0) for p in parts])
    second = np.stack([(m[p] ** 2).sum(axis=0) for p in parts])
    picks = np.array(list(combinations(range(blocks), blocks // 2)))
    chosen = np.zeros((len(picks), blocks))
    np.put_along_axis(chosen, picks, 1.0, axis=1)

    def sharpe(rows: np.ndarray) -> np.ndarray:
        n = (rows @ size)[:, None]
        mean = rows @ first / n
        spread = np.sqrt(np.maximum(rows @ second / n - mean**2, 0) * n / (n - 1))
        return np.divide(mean, spread, out=np.zeros_like(mean), where=spread > 0)

    inside, outside = sharpe(chosen), sharpe(1 - chosen)
    best = inside.argmax(axis=1)
    rows = np.arange(len(best))
    got = outside[rows, best][:, None]
    # Rank among the others, ties counted half.
    below = (outside < got).sum(axis=1) + 0.5 * ((outside == got).sum(axis=1) - 1)
    rank = below / (m.shape[1] - 1)
    year = np.sqrt(DAYS_PER_YEAR)
    return Selection(
        overfitting=float(np.mean((rank < 0.5) + 0.5 * (rank == 0.5))),
        loss=float(np.mean(got < 0)),
        inside=float(np.median(inside[rows, best]) * year),
        outside=float(np.median(got) * year),
        average=float(np.median(outside) * year),
    )


def drawn(days: int, length: int, draws: int, block: float, rng: np.random.Generator) -> np.ndarray:
    """[draw, position] days picked by the stationary bootstrap.

    Politis and Romano (1994): runs of consecutive days with random lengths, ``block`` on average,
    so that neighbouring days that resemble each other stay together.
    """
    position = np.arange(length)
    fresh = rng.random((draws, length)) < 1 / block
    fresh[:, 0] = True
    began = np.maximum.accumulate(np.where(fresh, position, 0), axis=1)
    start = np.take_along_axis(rng.integers(0, days, (draws, length)), began, axis=1)
    return (start + position - began) % days


def resampled(days: int, draws: int, block: float, rng: np.random.Generator) -> np.ndarray:
    """[draw, day] how often each day is drawn into a sample of the same length."""
    flat = drawn(days, days, draws, block, rng) + np.arange(draws)[:, None] * days
    return np.bincount(flat.ravel(), minlength=draws * days).reshape(draws, days)


def stepdown(
    daily: np.ndarray, draws: int = 10_000, block: float = 20, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided p-values of every column's mean: alone, and corrected for all the columns.

    The corrected value of a column is the chance that the best of all columns would look at
    least this good if none of them earned anything. Columns are compared by their t-statistics,
    on days that are drawn together, so columns that say the same are not counted twice. A gap
    in a column means that it did not exist yet.

    Days that offset each other would make a mean look more certain than the same number of
    independent days. In samples of a few years that is mostly noise, so it is not believed:
    neighbouring days can only widen the error, as in :func:`orpflow.stats.mean_test`.
    """
    x = np.asarray(daily, float)
    there = np.isfinite(x)
    filled, mean = np.where(there, x, 0.0), np.nanmean(x, axis=0)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(0, draws, 500):
        w = resampled(len(x), 500, block, rng).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            means.append(w @ filled / (w @ there))
    noise = np.concatenate(means) - mean
    apart = np.nanstd(x, axis=0, ddof=1) / np.sqrt(there.sum(axis=0))
    noise *= np.maximum(1, apart / np.nanstd(noise, axis=0))
    error = np.nanstd(noise, axis=0)
    t, luck = mean / error, np.nan_to_num(noise / error, nan=-np.inf)
    count = len(luck) + 1
    alone = ((luck >= t).sum(axis=0) + 1) / count
    order = np.argsort(-t)
    # From the worst column up, so that each step has the maximum over itself and all worse ones.
    rest = np.maximum.accumulate(luck[:, order][:, ::-1], axis=1)[:, ::-1]
    stepwise = ((rest >= t[order]).sum(axis=0) + 1) / count
    corrected = np.empty(len(t))
    corrected[order] = np.maximum.accumulate(stepwise)
    return alone, corrected


def independent_trials(daily: np.ndarray, most: int | None = None) -> int:
    """Number of groups that the columns fall into by how they move together.

    Average-linkage clusters of the correlation distance. The number of groups is the one whose
    members are most clearly closer to their own group than to the next one (the quality score
    of Lopez de Prado and Lewis, 2019).
    """
    x = np.asarray(daily, float)
    rho = np.ma.corrcoef(np.ma.masked_invalid(x), rowvar=False).filled(0.0)
    distance = np.sqrt(np.clip((1 - rho) / 2, 0, 1))
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance, checks=False), "average")
    k_best, best = 1, -np.inf
    for k in range(2, min(most or len(rho) - 1, len(rho) - 1) + 1):
        group = fcluster(tree, k, "maxclust")
        member = (group[:, None] == np.unique(group)).astype(float)
        size = member.sum(axis=0)
        total = distance @ member
        own = member.astype(bool)
        inside = total[own] / np.maximum(size[own.argmax(axis=1)] - 1, 1)
        other = np.where(own, np.inf, total / size).min(axis=1)
        width = np.where(size[own.argmax(axis=1)] > 1, 1 - inside / np.maximum(other, 1e-12), 0.0)
        width = np.where(inside > other, other / np.maximum(inside, 1e-12) - 1, width)
        score = width.mean() / width.std() if width.std() > 0 else -np.inf
        if score > best:
            k_best, best = len(size), score
    return k_best
