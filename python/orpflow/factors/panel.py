"""Turn the hourly archive into one row per contract and day.

Conventions, all in UTC, for the row of day D:

* ``close``, ``high``, ``low``, ``volume``, ``taker_buy``, ``trades``, ``rv`` and ``funding`` cover
  the calendar day D and are known at 00:00 of D+1.
* ``px_HH`` is the average price traded during the hour that starts at HH:00 of day D and
  ``vol_HH`` the dollars traded in it. That is where a rebalance on day D is executed.
* ``fund_HH`` is what one coin held from that execution to the one a day later pays in funding,
  in dollars: the sum of rate times price over the payments in between.

A contract that stops trading and comes back days later is a new contract, even under the same
name: the exchange uses the break to settle positions and often to change the unit.
"""

from __future__ import annotations

import io
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from orpflow.config import data_dir
from orpflow.factors import archive
from orpflow.factors.archive import (
    FUNDING,
    INDEX_BY_DAY,
    PERP_BARS,
    PERP_BARS_BY_DAY,
    SPOT_BARS,
)

# Yield of three-month Treasury bills: what the money would earn without any strategy.
BILLS = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3&cosd=2019-12-01"
HOUR_MS = 3_600_000
EXEC_HOURS = (0, 1, 4, 12)
BREAK_HOURS = 48  # without a single trade for this long, the contract has ended
TAKER_BUY = "taker_buy_quote_volume"
BAR_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time"]
BAR_COLUMNS += ["quote_volume", "count", "taker_buy_volume", TAKER_BUY, "ignore"]
BAR_FIELDS = ("open", "high", "low", "close", "volume", "quote_volume", "count", TAKER_BUY)


def archive_dir() -> Path:
    return data_dir() / "archive"


def _csv(path: Path, names: list[str], keep: dict[str, pa.DataType]) -> pa.Table:
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    header = raw[:1].isalpha()  # older files have none
    return pacsv.read_csv(
        io.BytesIO(raw),
        read_options=pacsv.ReadOptions(
            column_names=names, skip_rows=int(header), use_threads=False
        ),
        convert_options=pacsv.ConvertOptions(column_types=keep, include_columns=list(keep)),
    )


def _by_hour(rows: pa.Table, hour: np.ndarray, fields: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Columns as arrays in time order, with the last of any repeated hour."""
    order = np.argsort(hour, kind="stable")
    hour = hour[order]
    last = np.append(hour[1:] != hour[:-1], True) if len(hour) else np.zeros(0, bool)
    out = {"hour": hour[last]}
    for c in fields:
        out[c] = rows.column(c).to_numpy()[order][last]
    return out


BAR_TYPES = {"open_time": pa.int64()} | dict.fromkeys(BAR_FIELDS, pa.float64())


def read_bars(*folders: Path) -> dict[str, np.ndarray]:
    """All hourly bars of one symbol, one entry per hour, in time order."""
    paths = [p for f in folders for p in sorted(f.glob("*.zip"))]
    rows = pa.concat_tables([_csv(p, BAR_COLUMNS, BAR_TYPES) for p in paths])
    t = rows.column("open_time").to_numpy()
    t = np.where(t > 10**14, t // 1000, t)  # spot files count microseconds since 2025
    if np.any(t % HOUR_MS):
        raise ValueError(f"{folders[0]}: bars that do not start on the hour")
    return _by_hour(rows, t // HOUR_MS, BAR_FIELDS)


def read_funding(folder: Path) -> dict[str, np.ndarray]:
    """Funding payments of one symbol: ``hour`` and ``rate``."""
    paths = sorted(folder.glob("*.zip"))
    if not paths:
        return {"hour": np.zeros(0, np.int64), "rate": np.zeros(0)}
    keep = {"calc_time": pa.int64(), "rate": pa.float64()}
    rows = pa.concat_tables([_csv(p, ["calc_time", "interval", "rate"], keep) for p in paths])
    t = rows.column("calc_time").to_numpy()
    return _by_hour(rows, (t + HOUR_MS // 2) // HOUR_MS, ("rate",))


def tick_size(prices: np.ndarray) -> float:
    """Largest step that all of these decimal prices are multiples of."""
    for decimals in range(9):
        scaled = prices * 10.0**decimals
        units = np.rint(scaled)
        if np.all(np.abs(scaled - units) < 1e-6 * np.maximum(1.0, units)):
            return float(np.gcd.reduce(units.astype(np.int64))) / 10.0**decimals
    return float("nan")


def contracts(bars: dict[str, np.ndarray]) -> list[dict[str, np.ndarray]]:
    """Split the bars of a symbol into contracts and drop the hours without a trade."""
    traded = bars["quote_volume"] > 0
    bars = {c: v[traded] for c, v in bars.items()}
    ends = np.flatnonzero(np.diff(bars["hour"]) > BREAK_HOURS) + 1
    parts = zip(*(np.split(v, ends) for v in bars.values()), strict=True)
    return [dict(zip(bars, part, strict=True)) for part in parts]


def settlement(traded_minutes: np.ndarray, minutes: np.ndarray, index: np.ndarray) -> float:
    """Average of the price index over the half hour before a contract stopped trading.

    That is how the exchange closes whoever still holds it. Trading stops on a half hour, and a few
    late fills are reported in the minutes after that. A stop at any other time is taken as it is.
    """
    end = int(traded_minutes[-1]) + 1
    stop = end - end % 30 if end % 30 <= 10 else end
    use = (minutes >= stop - 30) & (minutes < stop)
    return float(index[use].mean()) if use.sum() >= 25 else float("nan")


def _settled(symbol: str, day: int) -> float:
    """Settlement price of a contract that ended on ``day``, NaN if the minutes are missing."""
    name = f"{symbol}-1m-{np.datetime64(day, 'D')}.zip"
    bars, index = (
        archive_dir() / b / symbol / "1m" / name for b in (PERP_BARS_BY_DAY, INDEX_BY_DAY)
    )
    if not (bars.exists() and index.exists()):
        return float("nan")
    bars, index = (_csv(p, BAR_COLUMNS, BAR_TYPES) for p in (bars, index))
    minute = [t.column("open_time").to_numpy() // 60_000 for t in (bars, index)]
    traded = minute[0][bars.column("quote_volume").to_numpy() > 0]
    if not len(traded):
        return float("nan")
    return settlement(traded, minute[1], index.column("close").to_numpy())


def daily(
    bars: dict[str, np.ndarray], funding: dict[str, np.ndarray], settled: float = float("nan")
) -> dict[str, np.ndarray]:
    """One row per day of a single contract, plus a last row with its settlement price.

    ``alive`` is false in that last row: the contract no longer trades and whoever still held
    it was closed at ``px_HH``, which is ``settled`` or, if that is not known, the last price. On
    other days ``vol_HH`` is zero when nothing traded during the hour, and ``px_HH`` is then the
    last price before it.
    """
    hour, close = bars["hour"], bars["close"]
    first, last = int(hour[0] // 24), int(hour[-1] // 24)
    n = last - first + 2
    day = hour // 24 - first
    out = {"day": np.arange(first, first + n), "alive": np.arange(n) < n - 1}

    def total(x: np.ndarray) -> np.ndarray:
        return np.bincount(day, x, minlength=n)

    def latest(end_hour: np.ndarray) -> np.ndarray:
        """Last close of a bar that starts before ``end_hour``."""
        return close[np.maximum(np.searchsorted(hour, end_hour) - 1, 0)]

    midnight = (out["day"] + 1) * 24
    out["close"] = latest(midnight)
    for name, of, pick in (("high", bars["high"], np.maximum), ("low", bars["low"], np.minimum)):
        out[name] = out["close"].copy()
        pick.at(out[name], day, of)
    step = np.diff(np.log(close), prepend=np.log(bars["open"][0]))
    out["rv"] = total(step**2)
    out["hours"] = total(np.ones(len(hour)))
    out["volume"] = total(bars["quote_volume"])
    out["taker_buy"] = total(bars[TAKER_BUY])
    out["trades"] = total(bars["count"])
    month = (out["day"].astype("datetime64[D]")).astype("datetime64[M]")
    quotes = np.stack([bars[c] for c in ("open", "high", "low", "close")])
    ticks = {m: tick_size(quotes[:, month[day] == m].ravel()) for m in np.unique(month[day])}
    out["tick"] = np.array([ticks.get(m, np.nan) for m in month])
    out["tick"][-1] = out["tick"][-2]

    # Funding is charged on the price at the time of the payment.
    paid = (funding["hour"] > hour[0]) & (funding["hour"] <= hour[-1] + 1)
    when, rate = funding["hour"][paid], funding["rate"][paid]
    dollars = rate * latest(when)

    def per_day(x: np.ndarray, from_hour: int) -> np.ndarray:
        """Sum over payments after ``from_hour`` of a day and up to that hour of the next."""
        at = (when - from_hour - 1) // 24 - first
        inside = (at >= 0) & (at < n)
        return np.bincount(at[inside], x[inside], minlength=n).astype(float)  # int if empty

    out["funding"] = per_day(rate, 0)
    out["payments"] = per_day(np.ones(len(when)), 0)
    average = bars["quote_volume"] / bars["volume"]
    for h in EXEC_HOURS:
        start = out["day"] * 24 + h
        at = np.minimum(np.searchsorted(hour, start), len(hour) - 1)
        traded = hour[at] == start
        idle = latest(start)
        if np.isfinite(settled):
            idle = np.where(start > hour[-1], settled, idle)
        out[f"px_{h:02d}"] = np.where(traded, average[at], idle)
        out[f"vol_{h:02d}"] = np.where(traded, bars["quote_volume"][at], 0.0)
        out[f"fund_{h:02d}"] = per_day(dollars, h)
    return out


def _bars_of(symbol: str) -> list[dict[str, np.ndarray]]:
    """The contracts of a perpetual, from its monthly files and the daily ones that fill gaps."""
    folders = [archive_dir() / base / symbol / "1h" for base in (PERP_BARS, PERP_BARS_BY_DAY)]
    return contracts(read_bars(*folders))


def build(symbol: str, base: str = PERP_BARS) -> pa.Table:
    """Daily rows of every contract that traded under ``symbol``."""
    root = archive_dir()
    if base == PERP_BARS:
        found, paid = _bars_of(symbol), read_funding(root / FUNDING / symbol)
        ends = [_settled(symbol, int(bars["hour"][-1] // 24)) for bars in found]
    else:
        found = contracts(read_bars(root / base / symbol / "1h"))
        paid, ends = (
            {"hour": np.zeros(0, np.int64), "rate": np.zeros(0)},
            [float("nan")] * len(found),
        )
    tables = []
    for k, (bars, settled) in enumerate(zip(found, ends, strict=True), 1):
        rows = daily(bars, paid, settled)
        name = symbol if k == 1 else f"{symbol}.{k}"
        columns = {"contract": pa.array([name] * len(rows["day"])).dictionary_encode()}
        columns |= {c: pa.array(v) for c, v in rows.items()}
        tables.append(pa.table(columns))
    return pa.concat_tables(tables).unify_dictionaries() if tables else pa.table({})


MULTIPLIERS = {"1000000": 1e6, "1000": 1e3, "1M": 1e6}
MULTIPLIER = re.compile(r"^(1000000|1000|1M)(?=[A-Z])")


def spot_pair(perpetual: str) -> str:
    """Spot symbol of the coin behind a perpetual: 1000SHIBUSDT is quoted per thousand SHIB."""
    return MULTIPLIER.sub("", perpetual)


def coins_per_unit(perpetual: str) -> float:
    found = MULTIPLIER.match(perpetual)
    return MULTIPLIERS[found[1]] if found else 1.0


def _missing_days(symbol: str, last: int) -> set[str]:
    """Days without a bar in the monthly files, from the first one up to the day ``last``."""
    have = np.unique(read_bars(archive_dir() / PERP_BARS / symbol / "1h")["hour"] // 24)
    gone = np.setdiff1d(np.arange(have[0], last + 1), have)
    return {str(d) for d in gone.astype("datetime64[D]")}


def _last_days(symbol: str, last: int) -> list[str]:
    """The last trading day of every contract of the symbol that ended before the day ``last``."""
    ends = (int(bars["hour"][-1] // 24) for bars in _bars_of(symbol))
    return [str(np.datetime64(d, "D")) for d in ends if d < last]


def refresh(last_month: str, workers: int = 3) -> dict[str, int]:
    """Download what is missing up to ``last_month`` (YYYY-MM) and rebuild both daily tables.

    Symbols ending in SETTLED are skipped: they are empty or repeat hours that the archive also
    has under the symbol's own name.
    """
    root, out = archive_dir(), data_dir() / "factors"
    out.mkdir(parents=True, exist_ok=True)
    print("listing the contracts", flush=True)
    perps = [s for s in archive.folders(PERP_BARS) if s.endswith("USDT")]
    listed = set(archive.folders(SPOT_BARS))
    spots = sorted({s for p in perps for s in (p, spot_pair(p)) if s in listed})
    wanted = {"funding payments": [f"{FUNDING}/{s}" for s in perps]}
    wanted["bars of the perpetuals"] = [f"{PERP_BARS}/{s}/1h" for s in perps]
    wanted["bars of the spot pairs"] = [f"{SPOT_BARS}/{s}/1h" for s in spots]
    for what, prefixes in wanted.items():
        print(f"{what} of {len(prefixes)} symbols", flush=True)
        found = archive.mirror(prefixes, root, "2019-12", last_month)
        print(f"  {found['files']:,} files, {found['fetched']:,} of them new", flush=True)
    # A contract listed after ``last_month`` has a folder in the archive but no file yet.
    perps = [s for s in perps if (root / PERP_BARS / s / "1h").exists()]
    spots = [s for s in spots if (root / SPOT_BARS / s / "1h").exists()]
    (out / "bills.csv").write_bytes(archive._get(BILLS))
    last = int((np.datetime64(last_month, "M") + 1).astype("datetime64[D]").astype(int)) - 1
    rows = {}
    print("last days of delisted contracts, then the daily tables", flush=True)
    with ProcessPoolExecutor(workers) as pool, ThreadPoolExecutor(8) as threads:
        gaps = pool.map(partial(_missing_days, last=last), perps, chunksize=8)
        filled = [(s, days) for s, days in zip(perps, gaps, strict=True) if days]
        list(threads.map(lambda g: archive.mirror_days(*g, root), filled))
        ends = pool.map(partial(_last_days, last=last), perps, chunksize=8)
        final = [(s, day) for s, days in zip(perps, ends, strict=True) for day in days]
        list(threads.map(lambda g: archive.mirror_last_minutes(*g, root), final))
        for base, symbols, name in ((PERP_BARS, perps, "perp"), (SPOT_BARS, spots, "spot")):
            tables = [t for t in pool.map(partial(build, base=base), symbols, chunksize=8) if t]
            pq.write_table(pa.concat_tables(tables), out / f"{name}_daily.parquet")
            rows[name] = sum(len(t) for t in tables)
    return rows
