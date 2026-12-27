"""The market as dense [day, contract] arrays, and what is computed directly from them.

Everything indexed by day D is known at the end of D (00:00 UTC of the next day), except the
execution fields ``px``, ``px_volume`` and ``carry_cost``, which belong to the execution hour of D.
Only :func:`orpflow.factors.simulate.simulate` joins the two, and it trades what was known at
the end of D during the execution hour of D+1.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

from orpflow.config import data_dir

FIELDS = (
    "close",
    "high",
    "low",
    "rv",
    "volume",
    "taker_buy",
    "trades",
    "tick",
    "funding",
    "payments",
)
YEAR = 365
WEEKEND = 0.65


@dataclass(frozen=True)
class Market:
    days: np.ndarray  # datetime64[D]
    names: np.ndarray  # contract
    alive: np.ndarray  # traded during the day
    listed: np.ndarray  # days since the first trade, counting it
    close: np.ndarray
    high: np.ndarray
    low: np.ndarray
    rv: np.ndarray  # sum of squared hourly log returns
    volume: np.ndarray  # dollars
    taker_buy: np.ndarray  # dollars bought by takers
    trades: np.ndarray
    tick: np.ndarray
    funding: np.ndarray  # sum of the rates paid
    payments: np.ndarray  # number of funding payments
    px: np.ndarray  # average price of the execution hour, the settlement price once it ended
    px_volume: np.ndarray  # dollars traded in the execution hour
    carry_cost: np.ndarray  # funding paid by one coin held until the next execution, in dollars

    @property
    def returns(self) -> np.ndarray:
        """Simple daily returns, close to close."""
        out = np.full_like(self.close, np.nan)
        with np.errstate(invalid="ignore"):
            out[1:] = self.close[1:] / self.close[:-1] - 1
        out[~self.alive] = np.nan
        return out


def load(
    last: date,
    exclude: frozenset[str] = frozenset(),
    exec_hour: int = 1,
    first: date = date(2020, 1, 1),
    source: str = "perp",
    path: Path | None = None,
) -> Market:
    """Read the daily panel up to and including ``last``. Later days never enter memory.

    ``exclude`` holds coins, or single contracts where a ticker has been used twice. ``path`` is
    another panel than the one of the study.
    """
    path = path or data_dir() / "factors" / f"{source}_daily.parquet"
    d0, d1 = (int(np.datetime64(d, "D").astype(int)) for d in (first, last))
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `orpflow panel` first")
    h = f"{exec_hour:02d}"
    columns = ["contract", "day", "alive", *FIELDS, f"px_{h}", f"vol_{h}", f"fund_{h}"]
    rows = pq.read_table(path, columns=columns, filters=pc.field("day") <= d1)
    contract = np.array(rows.column("contract").to_pylist())
    base = np.array([c.split(".")[0].removesuffix("USDT") for c in contract])
    keep = ~(np.isin(base, sorted(exclude)) | np.isin(contract, sorted(exclude)))
    names, col = np.unique(contract[keep], return_inverse=True)
    day = rows.column("day").to_numpy()[keep]
    start = np.full(len(names), np.iinfo(np.int64).max)
    np.minimum.at(start, col, day)
    inside = day >= d0
    row, col = day[inside] - d0, col[inside]
    shape = (d1 - d0 + 1, len(names))

    def dense(c: str, fill: float = np.nan) -> np.ndarray:
        out = np.full(shape, fill)
        out[row, col] = rows.column(c).to_numpy()[keep][inside]
        return out

    alive = dense("alive", 0.0) > 0
    fields = {c: dense(c) for c in FIELDS}
    for x in fields.values():
        x[~alive] = np.nan
    listed = (np.arange(d0, d1 + 1)[:, None] - start[None, :] + 1).astype(float)
    listed[~alive] = np.nan
    return Market(
        days=np.arange(d0, d1 + 1).astype("datetime64[D]"),
        names=names,
        alive=alive,
        listed=listed,
        px=dense(f"px_{h}"),
        px_volume=dense(f"vol_{h}", 0.0),
        carry_cost=dense(f"fund_{h}", 0.0),
        **fields,
    )


def last_day(source: str = "perp") -> date:
    """Last day on which the panel has trades."""
    path = data_dir() / "factors" / f"{source}_daily.parquet"
    rows = pq.read_table(path, columns=["day"], filters=pc.field("alive"))
    return np.datetime64(pc.max(rows.column("day")).as_py(), "D").item()


def rolling(x: np.ndarray, days: int, how: str, least: int | None = None) -> np.ndarray:
    """Statistic over the last ``days`` rows, ignoring gaps, if at least ``least`` are present."""
    least = days if least is None else least
    ok = np.isfinite(x)

    def total(v: np.ndarray) -> np.ndarray:
        # Added up window by window. The difference of two cumulative sums would be faster, but
        # its rounding depends on the past, and equal windows must give equal results: a third
        # of all contracts have exactly the same funding on a typical day.
        out = np.zeros(x.shape)
        for k in range(min(days, len(x))):
            out[k:] += v[: len(x) - k]
        return out

    n = total(ok)
    if how in ("sum", "mean", "std"):
        z = np.where(ok, x, 0.0)
        out = total(z)
        with np.errstate(invalid="ignore", divide="ignore"):
            if how != "sum":
                mean = out / n
                out = (
                    mean
                    if how == "mean"
                    else np.sqrt(np.maximum(total(z * z) / n - mean**2, 0) * n / (n - 1))
                )
    else:
        f = {"max": np.nanmax, "min": np.nanmin, "median": np.nanmedian}[how]
        padded = np.concatenate([np.full((days - 1, *x.shape[1:]), np.nan), x])
        out = np.full(x.shape, np.nan)
        for j in range(x.shape[1]):  # one contract at a time keeps the windows small
            rows = np.flatnonzero(n[:, j] >= least)
            if len(rows):
                out[rows, j] = f(sliding_window_view(padded[:, j], days)[rows], axis=-1)
    return np.where(n >= least, out, np.nan)


def volatility(m: Market, days: int = 30) -> np.ndarray:
    """Annualized volatility from hourly returns."""
    return np.sqrt(rolling(m.rv, days, "mean", least=min(days, 20)) * YEAR)


def volume_rank(m: Market, days: int = 30) -> np.ndarray:
    """Place of each contract by median dollar volume, 0 for the most traded."""
    typical = np.nan_to_num(rolling(m.volume, days, "median"))
    return np.argsort(np.argsort(-typical, axis=1, kind="stable"), axis=1)


def universe(
    m: Market, size: int, floor: float, days: int = 30, allowed: np.ndarray | None = None
) -> np.ndarray:
    """The most traded contracts at the end of each day, by median dollar volume.

    A contract needs ``days`` of history, ``floor`` dollars of median volume, and funding that
    the archive knows (it lacks the first months of three contracts). ``allowed`` limits the
    choice to some contracts.
    """
    typical = rolling(m.volume, days, "median")
    paid = rolling(np.nan_to_num(m.payments), 7, "sum") > 0
    ready = m.alive & paid & (typical >= floor)
    if allowed is not None:
        ready &= allowed
    typical = np.where(ready, typical, np.nan)
    rank = np.argsort(np.argsort(-np.nan_to_num(typical), axis=1, kind="stable"), axis=1)
    return np.isfinite(typical) & (rank < size)


def resting(m: Market, member: np.ndarray, since: np.datetime64) -> dict[str, float]:
    """Traded contracts that came after ``since`` and hardly move on weekends.

    Shares and commodities give themselves away like that. The number is the movement of a
    weekend day in units of a weekday. Of the contracts that were left out by hand 95 in a hundred
    are below ``WEEKEND``, of the coins 4 in a hundred, so what is found here has to be looked up.
    """
    weekend = (m.days.astype("datetime64[D]").astype(int) + 3) % 7 >= 5
    out = {}
    for j in np.flatnonzero(member.any(axis=0)):
        here = m.alive[:, j]
        if m.days[np.argmax(here)] < since:
            continue
        rest, work = (np.nanmean(m.rv[here & part, j]) for part in (weekend, ~weekend))
        if np.sqrt(rest / work) < WEEKEND:
            out[str(m.names[j])] = round(float(np.sqrt(rest / work)), 2)
    return out


def bill_yield(days: np.ndarray) -> np.ndarray:
    """Yearly yield of three-month Treasury bills on each day, the last one known on holidays."""
    raw = (data_dir() / "factors" / "bills.csv").read_text().split()[1:]
    quoted = [line.split(",") for line in raw]
    when = np.array([d for d, y in quoted if y], "datetime64[D]")
    value = np.array([float(y) for _, y in quoted if y]) / 100
    return value[np.maximum(np.searchsorted(when, days, side="right") - 1, 0)]
