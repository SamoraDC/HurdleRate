"""Statistical inference for strategy research.

The unit of observation is the trading day. Ticks and overlapping forward returns are
heavily autocorrelated, so counting them as independent observations inflates every
t-statistic. Each day contributes one number, and intervals allow for neighbouring days
that resemble each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb, e, sqrt

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

EULER_GAMMA = 0.5772156649015329
DAYS_PER_YEAR = 365  # crypto trades every day


@dataclass(frozen=True)
class MeanTest:
    """Mean of daily values with a Student-t interval."""

    mean: float
    lo: float
    hi: float
    t: float
    n: int

    def __str__(self) -> str:
        return f"{self.mean:.4g} [{self.lo:.4g}, {self.hi:.4g}] t={self.t:.1f} n={self.n}"


def _standard_error(x: np.ndarray, lags: int | None = None) -> float:
    """Standard error of the mean of days that may resemble their neighbours.

    Newey and West (1987), with the usual number of lags unless another is given. Market regimes
    outlast a day, and what depends on them is autocorrelated even between days that are six days
    apart. In short samples the correction is noisy, so it is only allowed to widen the interval.
    """
    n, d = len(x), x - x.mean()
    lags = min(n - 1, int(4 * (n / 100) ** (2 / 9)) if lags is None else lags)
    own = float(d @ d)
    shared = sum((1 - k / (lags + 1)) * float(d[k:] @ d[:-k]) for k in range(1, lags + 1))
    return sqrt(max(own, own + 2 * shared) / (n - 1) / n)


def mean_test(daily: np.ndarray, confidence: float = 0.95, lags: int | None = None) -> MeanTest:
    x = np.asarray(daily, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        raise ValueError("need at least two days")
    mean, se = float(x.mean()), _standard_error(x, lags)
    half = float(student_t.ppf(0.5 + confidence / 2, n - 1)) * se
    return MeanTest(mean, mean - half, mean + half, mean / se if se > 0 else np.nan, n)


def sharpe(daily: np.ndarray) -> float:
    """Annualized Sharpe ratio of daily returns."""
    x = np.asarray(daily, float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * sqrt(DAYS_PER_YEAR)) if sd > 0 else 0.0


def probabilistic_sharpe(daily: np.ndarray, benchmark: float = 0.0) -> float:
    """P(true Sharpe > benchmark), allowing for skew and fat tails.

    Bailey and Lopez de Prado (2012). ``benchmark`` is annualized.
    """
    x = np.asarray(daily, float)
    n, sd = len(x), x.std(ddof=1)
    if sd == 0:
        return 0.5
    sr, sr0 = x.mean() / sd, benchmark / sqrt(DAYS_PER_YEAR)
    z = (x - x.mean()) / x.std()
    skew, kurt = float(np.mean(z**3)), float(np.mean(z**4))
    var = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    return float(norm.cdf((sr - sr0) * sqrt(n - 1) / sqrt(max(var, 1e-12))))


def expected_max_sharpe(trials: float, days: int) -> float:
    """Best annualized Sharpe ratio among this many trials when all of them are worthless."""
    if trials < 2:
        return 0.0
    luck = sqrt(DAYS_PER_YEAR / (days - 1))  # sampling error of a Sharpe ratio of zero
    a, b = norm.ppf(1 - 1 / trials), norm.ppf(1 - 1 / (trials * e))
    return float(luck * ((1 - EULER_GAMMA) * a + EULER_GAMMA * b))


def deflated_sharpe(daily: np.ndarray, trials: float) -> float:
    """P(true Sharpe > what the best of all trials would show by luck alone).

    Bailey and Lopez de Prado (2014). ``trials`` counts every configuration that was tried,
    including the discarded ones. The paper measures luck by how much the Sharpe ratios of
    the trials differ, which presumes that nothing else makes them differ. Here some
    configurations trade a thousand times more than others and differ through the fees they
    pay. That spread would set a bar no strategy could clear, so luck is the sampling error.
    """
    return probabilistic_sharpe(daily, expected_max_sharpe(trials, len(daily)))


def backtest_overfitting(daily: np.ndarray, blocks: int = 10) -> float:
    """Probability of backtest overfitting (Bailey et al., 2017, CSCV).

    ``daily`` has one row per day and one column per configuration. The days are cut into
    blocks; for every way of using half of them to pick the best configuration, check
    whether that pick lands in the bottom half on the other days.
    """
    m = np.asarray(daily, float)
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("need at least two configurations")
    blocks = min(blocks, m.shape[0])
    blocks -= blocks % 2
    if blocks < 2:
        raise ValueError("need at least two days")
    parts = np.array_split(np.arange(m.shape[0]), blocks)

    def score(rows: np.ndarray) -> np.ndarray:
        x = m[rows]
        sd = x.std(axis=0, ddof=1) if len(rows) > 1 else np.ones(m.shape[1])
        return np.divide(x.mean(axis=0), sd, out=np.zeros(m.shape[1]), where=sd > 0)

    below = 0.0
    for chosen in combinations(range(blocks), blocks // 2):
        inside = np.concatenate([parts[i] for i in chosen])
        outside = np.concatenate([parts[i] for i in range(blocks) if i not in chosen])
        best = int(np.argmax(score(inside)))
        out = score(outside)
        # Rank of the pick among all configurations, ties counted half.
        rank = (np.sum(out < out[best]) + 0.5 * (np.sum(out == out[best]) - 1)) / (len(out) - 1)
        below += 1.0 if rank < 0.5 else 0.5 if rank == 0.5 else 0.0
    return below / comb(blocks, blocks // 2)
