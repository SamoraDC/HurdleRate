import numpy as np
import pytest
from scipy import stats as sps

from orpflow import stats


def rng():
    return np.random.default_rng(7)


def test_mean_test_matches_scipy_when_neighbouring_days_do_not_resemble_each_other():
    x = rng().normal(0.3, 1, 21)
    x[1::2] -= 2 * (x[1::2] - 0.3) * (np.sign(x[1::2] - 0.3) == np.sign(x[:-1:2] - 0.3))
    r = stats.mean_test(x)
    ref = sps.ttest_1samp(x, 0)
    ci = ref.confidence_interval()
    assert r.t == pytest.approx(ref.statistic)
    assert (r.lo, r.hi) == pytest.approx((ci.low, ci.high))


def test_interval_covers_the_truth_at_the_nominal_rate():
    g = rng()
    hits = [(r := stats.mean_test(g.normal(1, 2, 10))).lo < 1 < r.hi for _ in range(400)]
    assert 0.92 < np.mean(hits) < 0.98


def test_persistent_regimes_widen_the_interval():
    """Days that resemble the day before carry less information than their number suggests."""
    g = rng()

    def covered(interval) -> float:
        hits = 0
        for _ in range(600):
            x = np.zeros(80)
            for k in range(1, 80):
                x[k] = 0.45 * x[k - 1] + g.normal()
            lo, hi = interval(x[-16:])
            hits += lo < 0 < hi
        return hits / 600

    def student(x):
        ci = sps.ttest_1samp(x, 0).confidence_interval()
        return ci.low, ci.high

    def ours(x):
        r = stats.mean_test(x)
        return r.lo, r.hi

    naive, corrected = covered(student), covered(ours)
    assert naive < 0.85
    assert corrected > naive + 0.03


def test_newey_west_by_hand():
    x = np.array([1.0, 2.0, 4.0, 3.0, 0.0, -1.0])
    d = x - 1.5
    # Six days: two lags, with weights 2/3 and 1/3.
    first, second = np.sum(d[1:] * d[:-1]), np.sum(d[2:] * d[:-2])
    variance = (np.sum(d**2) + 2 * (2 / 3 * first + 1 / 3 * second)) / 5 / 6
    assert stats.mean_test(x).t == pytest.approx(1.5 / np.sqrt(variance))


def test_values_that_overlap_need_more_lags():
    """Each value is the mean of the next seven days, so neighbours share six of them."""
    x = np.random.default_rng(4).normal(size=2006)
    overlapping = np.convolve(x, np.ones(7) / 7, "valid")
    plain, wide = (stats.mean_test(overlapping, lags=k) for k in (0, 28))
    assert 2 < (wide.hi - wide.lo) / (plain.hi - plain.lo) < 3.2


def test_ticks_counted_as_independent_would_overstate_significance():
    """Why inference is done on days: an autocorrelated series with zero mean looks
    significant far too often when its points are treated as independent."""
    g = rng()
    naive, by_day = [], []
    for _ in range(200):
        days = [np.convolve(g.normal(size=300), np.ones(60) / 60, "valid") for _ in range(12)]
        x = np.concatenate(days)
        naive.append(abs(x.mean() / x.std() * np.sqrt(len(x))) > 1.96)
        r = stats.mean_test(np.array([d.mean() for d in days]))
        by_day.append(r.lo > 0 or r.hi < 0)
    assert np.mean(naive) > 0.5
    assert np.mean(by_day) < 0.1


def test_psr_is_a_coin_flip_for_no_edge_and_known_for_normal_returns():
    x = rng().normal(size=5000)
    assert stats.probabilistic_sharpe(x - x.mean()) == pytest.approx(0.5)
    # Normal returns: PSR reduces to Phi(sr * sqrt(n-1) / sqrt(1 + sr^2 / 2)).
    y = x + 0.02
    sr = y.mean() / y.std(ddof=1)
    expected = sps.norm.cdf(sr * np.sqrt(4999) / np.sqrt(1 + sr**2 / 2))
    assert stats.probabilistic_sharpe(y) == pytest.approx(expected, abs=5e-3)


def test_expected_max_sharpe_matches_simulation():
    g = rng()
    days, trials = 40, 20
    best = [max(stats.sharpe(x) for x in g.normal(size=(trials, days))) for _ in range(500)]
    assert stats.expected_max_sharpe(trials, days) == pytest.approx(np.mean(best), rel=0.05)


def test_deflated_sharpe_punishes_searching():
    g = rng()
    trials = g.normal(0, 0.01, (60, 200))
    sharpes = np.array([stats.sharpe(c) for c in trials.T])
    best = trials[:, sharpes.argmax()]
    assert stats.probabilistic_sharpe(best) > 0.95, "looks great in isolation"
    assert stats.deflated_sharpe(best, 200) < 0.9, "but not after 200 tries"


def test_pbo_separates_noise_from_skill():
    g = rng()
    noise = [stats.backtest_overfitting(g.normal(size=(20, 30))) for _ in range(12)]
    assert 0.35 < np.mean(noise) < 0.65
    skilled = g.normal(size=(20, 30))
    skilled[:, 3] += 3
    assert stats.backtest_overfitting(skilled) < 0.05


def test_constant_strategies_do_not_blow_up():
    assert stats.sharpe(np.zeros(10)) == 0.0
    assert stats.probabilistic_sharpe(np.zeros(10)) == 0.5
    assert stats.backtest_overfitting(np.zeros((10, 4))) == 0.5
