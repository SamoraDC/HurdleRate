"""Which inputs the forecast leans on, and where its result comes from by size of contract."""

from __future__ import annotations

import numpy as np

from orpflow.factors.market import YEAR

THIRDS = ((-1.1, -1 / 3), (-1 / 3, 1 / 3), (1 / 3, 1.1))
SIZES = ((0, 20), (20, 50), (50, 100))


def leaning(feature: np.ndarray, forecast_rank: np.ndarray) -> list[float]:
    """Mean rank of a feature in the fifth that is liked best and in the one liked least."""
    x = np.nan_to_num(feature)
    return [round(float(x[side].mean()), 3) for side in (forecast_rank > 0.6, forecast_rank < -0.6)]


def by_thirds(outcome: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> list[list[float]]:
    """Mean outcome in the nine combinations of low, middle and high of two ranked features."""

    def inside(x: np.ndarray, third: tuple[float, float]) -> np.ndarray:
        return (third[0] < x) & (x <= third[1])

    def mean(cell: np.ndarray) -> float:
        found = cell[np.isfinite(cell)]
        return round(float(found.mean()), 5) if len(found) else float("nan")

    return [[mean(outcome[inside(rows, a) & inside(columns, b)]) for b in THIRDS] for a in THIRDS]


def by_size(net: np.ndarray, rank: np.ndarray) -> dict[str, float]:
    """Yearly result by the contract's place in the volume ranking of the day before.

    What is missing from the total comes from contracts that had just left the universe.
    """
    active = np.argmax(np.abs(net).sum(axis=1) > 0)
    net, rank = net[active:], rank[active:]
    parts = {(a, b): np.where((rank >= a) & (rank < b), net, 0.0) for a, b in SIZES}
    return {
        f"{a + 1} to {b}": round(float(x.sum(axis=1).mean()) * YEAR, 4)
        for (a, b), x in parts.items()
    }
