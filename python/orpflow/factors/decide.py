"""When the strategies named for new months are approved or rejected.

Written down on 24 December 2026, before any day of December had been loaded. Whoever looks at a
result every month will see a good one sooner or later, so everything is shown every month but
decided on four dates only. The numbers are in ``[decision]`` of ``config/factors.toml``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
from scipy.stats import t as student_t

from orpflow import stats
from orpflow.factors.study import CONFIG
from orpflow.performance import under_water

RULE = CONFIG["decision"]


@dataclass(frozen=True)
class Decision:
    state: str  # "approved", "rejected", "not confirmed", or "open" while there is none
    day: date  # last day of the data that decided it, or of those that will decide next
    why: str


def dates(first: date) -> list[date]:
    """Last day of the data behind each decision."""
    out = []
    for months in RULE["months"]:
        years, month = divmod(first.month - 1 + months, 12)
        out.append(date(first.year + years, month + 1, 1) - timedelta(days=1))
    return out


def confidence(excess: np.ndarray) -> float:
    """That the mean is above zero, one-sided, with the error of :func:`stats.mean_test`."""
    t = stats.mean_test(excess)
    return float(student_t.cdf(t.t, t.n - 1))


def decide(net: np.ndarray, excess: np.ndarray, first: date) -> Decision:
    """Apply the rule to daily results from ``first`` on, in the order in which they came.

    ``net`` is after all costs, ``excess`` the same above Treasury bills. Later days cannot change
    what was decided, with one exception: a deep fall takes an approval back.
    """
    deep = np.flatnonzero(-under_water(net) > RULE["largest_fall"])
    fell = int(deep[0]) if len(deep) else len(net)
    fall = Decision(
        "rejected",
        first + timedelta(days=fell),
        f"fell more than {RULE['largest_fall']:.0%} from its highest point",
    )
    for months, last in zip(RULE["months"], dates(first), strict=True):
        n = (last - first).days + 1
        if fell < min(n, len(net)):
            return fall
        if len(net) < n:
            return Decision("open", last, "the next decision")
        sure, mean = confidence(excess[:n]), excess[:n].mean() * stats.DAYS_PER_YEAR
        why = f"{mean:+.1%} a year above Treasury bills, {sure:.1%} sure, {RULE['confidence']:.1%}"
        why += " needed"
        if sure >= RULE["confidence"]:
            return fall if fell < len(net) else Decision("approved", last, why)
        if months >= RULE["drop_from_month"] and mean < 0:
            return Decision("rejected", last, why)
    return Decision("not confirmed", last, why)
