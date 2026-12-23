"""The promotion gate, and the link between the results and the documentation."""

from __future__ import annotations

import re

import numpy as np
import pytest

from orpflow.studies import report


def losers(g, days: int) -> np.ndarray:
    """Twelve strategies that lose through their fees, very differently: the usual family."""
    return -np.geomspace(10, 50_000, 12) * (1 + 0.02 * g.normal(size=(days, 12)))


def steady(g, days: int, mean: float) -> np.ndarray:
    return 100 * (mean + g.normal(size=(days, 1)))


def decide(seed: int, dev_mean: float, holdout_mean: float) -> dict:
    g = np.random.default_rng(seed)
    dev = np.hstack([losers(g, 16), steady(g, 16, dev_mean)])
    return report.gate(dev, np.hstack([losers(g, 10), steady(g, 10, holdout_mean)]))


def test_a_good_strategy_is_promoted():
    assert np.mean([decide(k, 1.5, 1.5)["promoted"] for k in range(20)]) > 0.8


def test_luck_is_not_promoted():
    """Thirteen worthless strategies: the best of them looks good on the development days."""
    promoted = 0
    for k in range(200):
        g = np.random.default_rng(k)
        promoted += report.gate(g.normal(size=(16, 13)), g.normal(size=(10, 13)))["promoted"]
    assert promoted <= 2


def test_a_strategy_that_fails_the_holdout_is_rejected():
    results = [decide(k, 1.5, 0.0) for k in range(20)]
    assert np.mean([r["deflated"] > report.MIN_DEFLATED_SHARPE for r in results]) > 0.8
    assert np.mean([r["promoted"] for r in results]) < 0.2


@pytest.mark.parametrize("path", report.DOCUMENTS, ids=lambda p: p.name)
def test_documents_show_the_committed_results(path):
    text = path.read_text()
    names = re.findall(r"<!-- RESULT (\w+) -->", text)
    assert names and set(names) <= set(report.TABLES)
    assert text.count("<!-- /RESULT -->") == len(names)
    assert report.fill(text, report.load()) == text, "run `orpflow report`"


def test_figures_can_be_drawn(tmp_path):
    import matplotlib

    matplotlib.use("svg")
    r = report.load()
    for draw in (report.signal_figure, report.execution_figure):
        path = tmp_path / f"{draw.__name__}.svg"
        draw(r, path)
        assert path.read_text().rstrip().endswith("</svg>")
