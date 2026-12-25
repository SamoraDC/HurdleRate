"""Read ingested ticks back as the NumPy arrays the Rust core expects."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pyarrow.parquet as pq

from orpflow.data.ingest import store_path

QUOTE_COLUMNS = ("ts", "bid_px", "bid_qty", "ask_px", "ask_qty")
TRADE_COLUMNS = ("ts", "px", "qty", "side")


@dataclass(frozen=True)
class Day:
    """One symbol-day of ticks. Prices are in ticks, sizes in lots, time in ms."""

    symbol: str
    day: date
    quotes: tuple[np.ndarray, ...]
    trades: tuple[np.ndarray, ...]

    def _quote_index(self, times: np.ndarray) -> np.ndarray:
        """Last quote stamped at or before each time (-1 if there is none)."""
        return np.searchsorted(self.quotes[0], times, side="right") - 1

    def quote_at(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Best bid and ask prevailing at each time; NaN outside the recorded day."""
        i = self._quote_index(times)
        ok = (i >= 0) & (times <= self.quotes[0][-1])
        bid = np.where(ok, self.quotes[1][i], np.nan)
        ask = np.where(ok, self.quotes[3][i], np.nan)
        return bid, ask

    def mid_at(self, times: np.ndarray) -> np.ndarray:
        bid, ask = self.quote_at(times)
        return 0.5 * (bid + ask)


def _columns(kind: str, symbol: str, day: date, names: tuple[str, ...]) -> tuple[np.ndarray, ...]:
    path = store_path(kind, symbol, day)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `orpflow ingest` first")
    table = pq.read_table(path, columns=list(names))
    return tuple(np.ascontiguousarray(table.column(c).combine_chunks().to_numpy()) for c in names)


def load_day(symbol: str, day: date) -> Day:
    return Day(
        symbol,
        day,
        _columns("bookTicker", symbol, day, QUOTE_COLUMNS),
        _columns("aggTrades", symbol, day, TRADE_COLUMNS),
    )
