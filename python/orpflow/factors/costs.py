"""What it costs to trade any contract on any day, from numbers that exist for every day.

Calibrated on order books: 322 days of quotes of 173 contracts in 2023 and 2024 for the spread,
and live books of 62 contracts in December 2026 for the impact. The spread was then checked on
contracts and days that were not used, and on live quotes of 354 contracts. There are no books
from before 2023, so the earlier years carry a surcharge based on trades alone.
"""

from __future__ import annotations

import numpy as np

from orpflow.config import load_toml
from orpflow.factors.market import Market, rolling
from orpflow.factors.signals import lagged
from orpflow.factors.simulate import Costs


def _by_year(days: np.ndarray, table: dict[str, float]) -> np.ndarray:
    """Factor of each day's year, 1 for the years that are not listed."""
    years = days.astype("datetime64[Y]").astype(int) + 1970
    return np.array([table.get(str(y), 1.0) for y in years])[:, None]


def daily_volatility(m: Market) -> tuple[np.ndarray, np.ndarray]:
    """Volatility of the day before a trade or of the day itself, whichever is higher, and the
    usual one of the month before."""
    today = np.sqrt(m.rv)
    before = lagged(today, 1)
    usual = lagged(rolling(today, 30, "median", least=10), 1)
    return np.fmax(before, today), usual


def trading_costs(m: Market, fee: float, scale: float = 1.0) -> Costs:
    """Costs on the day of the trade. ``scale`` multiplies everything, the fee included."""
    c = load_toml("factors.toml")["costs"]
    volume = lagged(rolling(m.volume, 30, "median", least=10), 1)
    vol, usual = daily_volatility(m)
    vol = np.clip(vol, *c["volatility_clip"])
    size = c["spread"]["level"] + c["spread"]["volume"] * np.log(volume / 1e8)
    excess = np.exp(size + c["spread"]["volatility"] * np.log(vol / 0.05))
    half_tick = 0.5e4 * m.tick / lagged(m.close, 1)
    # Books widen when a day is more than twice as volatile as usual.
    stress = np.clip(np.sqrt(vol / np.maximum(usual, 0.005) / 2), 1, 3)
    half_spread = c["spread"]["safety"] * (half_tick + excess) * stress
    half_spread = half_spread * _by_year(m.days, c["spread_by_year"]) * scale
    root = c["impact"] * vol / np.sqrt(volume) * 1e4 * _by_year(m.days, c["impact_by_year"]) * scale

    def impact(day: int, dollars: np.ndarray) -> np.ndarray:
        return np.where(dollars > 0, root[day] * np.sqrt(dollars), 0.0)

    return Costs(half_spread, impact, fee * scale, c["participation"])
