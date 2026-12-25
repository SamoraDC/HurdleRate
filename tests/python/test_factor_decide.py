"""The rule that decides about the strategies named for new months."""

from datetime import date, timedelta

import numpy as np
import pytest

from orpflow.factors.decide import RULE, confidence, dates, decide

FIRST = date(2026, 12, 1)
HALVES = [182, 365, 548, 731]


def result(*parts, days=731, noise=0.004):
    """Daily results with a given mean a year up to each decision date, and none of it by luck."""
    x = np.concatenate(
        [np.full(b - a, m / 365) for a, b, m in zip([0, *HALVES], HALVES, parts, strict=False)]
    )
    wave = noise * np.where(np.arange(len(x)) % 2, 1.0, -1.0)
    return (x + wave)[:days]


def test_the_dates_are_half_years_apart():
    found = dates(FIRST)
    assert found[:2] == [date(2027, 5, 31), date(2027, 11, 30)]
    assert found[2:] == [date(2028, 5, 31), date(2028, 11, 30)]
    assert [(d - FIRST).days + 1 for d in found] == HALVES


def test_nothing_is_decided_between_the_dates():
    x = result(0.3, 0.3)
    assert confidence(x[:150]) > RULE["confidence"]
    d = decide(x[:150], x[:150], FIRST)
    assert (d.state, d.day) == ("open", date(2027, 5, 31))
    assert decide(x[:182], x[:182], FIRST).state == "approved"


def test_later_days_do_not_change_an_approval_unless_it_falls_deeply():
    x = result(0.3, -0.05, -0.05, -0.05)
    d = decide(x, x, FIRST)
    assert (d.state, d.day) == ("approved", date(2027, 5, 31))
    x[600:604] = -0.032
    d = decide(x, x, FIRST)
    assert d.state == "rejected" and FIRST + timedelta(days=599) < d.day < date(2028, 7, 30)
    assert decide(x[:500], x[:500], FIRST).state == "approved"


def test_below_the_bills_is_rejected_only_after_a_year():
    x = result(-0.02, -0.02, 0.9)
    assert decide(x[:300], x[:300], FIRST).state == "open"
    d = decide(x[:548], x[:548], FIRST)
    assert (d.state, d.day) == ("rejected", date(2027, 11, 30))
    # What counts is the result above Treasury bills and not the gain itself.
    assert decide(result(0.02, 0.02), x[:365], FIRST).state == "rejected"


def test_a_deep_fall_is_rejected_at_once_and_a_recovery_does_not_undo_it():
    x = result(0.02, 0.02, 0.9)
    x[200:204] = -0.032
    d = decide(x[:204], x[:204], FIRST)
    assert (d.state, d.day) == ("rejected", FIRST + timedelta(days=203))
    assert decide(x, x, FIRST) == d
    x[203] = 0.0
    assert decide(x[:204], x[:204], FIRST).state == "open"


def test_two_years_without_an_answer_end_the_test():
    x = result(0.01, 0.01, 0.01, 0.01)
    d = decide(x, x, FIRST)
    assert (d.state, d.day) == ("not confirmed", date(2028, 11, 30))


def test_a_worthless_strategy_is_rarely_approved():
    rng = np.random.default_rng(0)
    draws = rng.normal(0, 0.004, (3000, 731))
    approved = np.mean([decide(x, x, FIRST).state == "approved" for x in draws])
    assert approved == pytest.approx(0.034, abs=0.012)
