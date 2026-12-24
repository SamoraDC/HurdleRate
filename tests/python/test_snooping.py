"""The measures of overfitting and data snooping, on tables where the truth is known."""

import numpy as np
import pytest

from orpflow import stats
from orpflow.performance import days_needed, figures, longest_wait, next_year, under_water
from orpflow.snooping import independent_trials, resampled, selection, stepdown


def noise(days, columns, seed=0):
    return np.random.default_rng(seed).normal(0, 0.01, (days, columns))


def test_selection_agrees_with_the_first_study_and_knows_noise_from_skill():
    m = noise(400, 12) + np.linspace(-0.0005, 0.0005, 12)
    ours, theirs = selection(m, blocks=10).overfitting, stats.backtest_overfitting(m, blocks=10)
    assert ours == pytest.approx(theirs, abs=1e-12)
    luck = [selection(noise(800, 30, seed)) for seed in range(12)]
    assert 0.35 < np.mean([s.overfitting for s in luck]) < 0.75
    assert 0.3 < np.mean([s.loss for s in luck]) < 0.75
    # What looked best by luck alone looks good inside and like the others outside.
    assert np.mean([s.inside for s in luck]) > 1.2 and abs(np.mean([s.outside for s in luck])) < 0.5
    skill = noise(800, 30)
    skill[:, 7] += 0.002
    assert selection(skill).overfitting < 0.02 and selection(skill).loss < 0.02


def test_the_median_itself_counts_as_overfitted():
    """As in the paper: a pick that does no better than the median was not worth picking."""
    # Of three configurations the best always ends in the middle of the other half.
    t = np.arange(320)
    swing = np.where(t % 2 == 0, 0.01, -0.01)
    m = np.column_stack([swing + 0.001, swing + 0.002, swing + 0.003])
    m[:, 1] += np.where(t < 160, 0.004, -0.0005)
    first_half = selection(m[:, [0, 1, 2]], blocks=2)
    assert first_half.overfitting == 1.0


def test_twins_of_a_good_strategy_overfit_without_losing():
    """Many versions of one real thing: which is best is luck, but none of them loses."""
    real = noise(1000, 1) + 0.002
    s = selection(real + 0.1 * noise(1000, 20, seed=1))
    assert s.overfitting > 0.2 and s.loss < 0.02


def test_the_bootstrap_draws_every_day_once_on_average_and_in_runs():
    w = resampled(300, 4000, 20, np.random.default_rng(0))
    assert (w.sum(axis=1) == 300).all()
    assert w.mean(axis=0) == pytest.approx(np.ones(300), abs=0.15)
    # Neighbours are drawn together. Distant days are not: the fixed total of about fifteen runs
    # even sets them slightly against each other.
    assert np.corrcoef(w[:, 100], w[:, 101])[0, 1] > 0.8
    assert -0.15 < np.corrcoef(w[:, 100], w[:, 200])[0, 1] < 0.05


def test_corrected_p_values_hold_back_luck_and_let_skill_pass():
    found = 0
    for seed in range(40):
        found += stepdown(noise(300, 40, seed), draws=1000, block=5)[1].min() < 0.05
    assert found <= 6  # five in a hundred, plus the error of forty tries
    x = noise(1500, 40)
    x[:, 3] += 0.0025
    alone, corrected = stepdown(x, draws=2000)
    assert corrected[3] < 0.01 and np.sort(corrected)[1] > 0.05
    assert (corrected >= alone).all()


def test_copies_are_not_counted_as_new_tries():
    x = noise(800, 1, seed=4) + 0.0007
    alone, corrected = stepdown(np.repeat(x, 50, axis=1), draws=2000)
    assert corrected == pytest.approx(alone, abs=1e-12)
    copies = np.repeat(x, 50, axis=1) + 0.05 * noise(800, 50, seed=5)
    different = np.hstack([x, noise(800, 49, seed=6)])
    first = stepdown(copies, draws=2000)[1][0]
    assert stepdown(different, draws=2000)[1][0] > 2 * first


def test_days_that_offset_each_other_do_not_make_a_result_more_certain():
    x = noise(600, 1, seed=8)
    x += 0.0008 - x.mean()
    swings = np.column_stack([x[:, 0], x[:, 0] + 0.02 * (-1.0) ** np.arange(600)])
    alone = stepdown(swings, draws=4000)[0]
    # The swings cancel within two days, but they are paid for like any other risk.
    assert alone[1] > alone[0] and alone[0] == pytest.approx(0.027, abs=0.012)


def test_a_column_may_start_later():
    x = noise(1000, 5)
    x[:, 2] += 0.003
    x[:600, 2] = np.nan
    corrected = stepdown(x, draws=2000)[1]
    assert corrected[2] < 0.01 and np.isfinite(corrected).all()


def test_trials_that_say_the_same_count_as_one():
    x = noise(900, 30, seed=3)
    apart = independent_trials(x)
    assert 22 < apart < 40
    # Ten nearly equal versions of each trial add little, exact copies nothing.
    versions = np.repeat(x, 10, axis=1) + 0.1 * noise(900, 300, seed=4)
    assert independent_trials(versions) < 1.5 * apart
    assert independent_trials(np.repeat(x[:, :1], 50, axis=1)) == 1
    assert independent_trials(noise(900, 300, seed=5)) > 6 * apart


def test_figures_of_a_series_worked_out_by_hand():
    net = np.array([0.01, 0.02, -0.03, -0.01, 0.02, 0.01])
    days = np.array(
        ["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02", "2024-02-03", "2024-02-04"]
    )
    f = figures(net, np.full(6, 0.001), days.astype("datetime64[D]"))
    assert under_water(net) == pytest.approx([0, 0, -0.03, -0.04, -0.02, -0.01])
    assert (f["max_drawdown"], longest_wait(net)) == (pytest.approx(0.04), 4)
    assert f["return"] == pytest.approx(0.02 / 6 * 365)
    assert f["excess"] == pytest.approx((0.02 / 6 - 0.001) * 365)
    assert f["calmar"] == pytest.approx(f["return"] / 0.04)
    assert f["profit_factor"] == pytest.approx(0.06 / 0.04)
    assert (f["worst_month"], f["best_month"]) == (pytest.approx(-0.01), pytest.approx(0.03))
    assert (f["months_up"], f["days_up"]) == (0.5, pytest.approx(4 / 6))
    assert f["var_95"] == f["cvar_95"] == pytest.approx(0.03)
    e = net - 0.001
    assert f["sortino"] == pytest.approx(
        e.mean() / np.sqrt(((e[2] ** 2) + e[3] ** 2) / 6) * 365**0.5
    )


def test_the_days_needed_shrink_with_the_square_of_the_sharpe_ratio():
    x = noise(200_000, 1)[:, 0]
    x -= x.mean()
    one, two = (days_needed(x + k * 0.01 / np.sqrt(365)) / 365 for k in (1, 2))
    # The one-sided 95% point is 1.645 errors: 2.7 years at a Sharpe ratio of one.
    assert one == pytest.approx(1.645**2, rel=0.02)
    assert two == pytest.approx(one / 4, rel=0.03)
    assert days_needed(-np.abs(x)) == float("inf")


def test_the_next_year_is_as_uncertain_as_its_days_and_its_mean():
    n = 730
    x = noise(n, 1, seed=2)[:, 0]
    x = (x - x.mean()) / x.std() * 0.01 + 0.1 / 365
    y = next_year(x, draws=4000, block=1)
    # A year of days, and a mean that is known from two years of them.
    spread = 0.01 * np.sqrt(365) * np.sqrt(1 + 365 / n)
    assert y["middle"] == pytest.approx(0.1, abs=0.015)
    assert (y["high"] - y["low"]) / 2 == pytest.approx(1.645 * spread, rel=0.05)
    assert y["loses"] == pytest.approx(0.334, abs=0.03)
    worse = next_year(x, less=0.1, draws=4000, block=1)
    assert worse["middle"] == pytest.approx(y["middle"] - 0.1, abs=1e-9)
    assert worse["loses"] == pytest.approx(0.5, abs=0.03) and worse["fall"] > y["fall"]
