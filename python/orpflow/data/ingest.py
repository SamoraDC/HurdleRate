"""Download, verify and convert Binance USD-M tick archives into a compact column store.

What matters about the raw files, and is handled here rather than assumed away:

* ``bookTicker`` rows are NOT in time order (about half are out of sequence). They are
  sorted by ``update_id``, after which exchange time must be monotonic or the day fails.
* Prices and sizes are decimals. They are stored as integer ticks and lots, and the
  conversion fails if the configured tick or lot size does not divide them exactly.
* A handful of trade prints per day sit off the tick grid, up to tens of bps from the
  touch, and very rarely a one-lot quote does too. They are liquidations priced outside
  the normal book, so they are dropped and counted: leaving them in would fill simulated
  quotes that could never have traded.
* Every archive is checked against the SHA-256 published next to it.

One thing is not handled. An ``aggTrades`` row sums the fills of up to 100 ms at one price and
carries the time of the first, so trade flow is known up to 100 ms early.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from orpflow.config import Instrument, data_dir, instrument

BASE_URL = "https://data.binance.vision/data/futures/um/daily"
KINDS = ("bookTicker", "aggTrades")
MAX_OFF_GRID_FRAC = 1e-3
EXACT = 1e-3  # tolerated distance to the tick grid, in ticks (float decimals)
BOOK_COLUMNS = {
    "update_id": pa.int64(),
    "best_bid_price": pa.float64(),
    "best_bid_qty": pa.float64(),
    "best_ask_price": pa.float64(),
    "best_ask_qty": pa.float64(),
    "transaction_time": pa.int64(),
    "event_time": pa.int64(),
}
TRADE_COLUMNS = {
    "agg_trade_id": pa.int64(),
    "price": pa.float64(),
    "quantity": pa.float64(),
    "transact_time": pa.int64(),
    "is_buyer_maker": pa.bool_(),
}


def _download(url: str, dest: Path, attempts: int = 4) -> None:
    for k in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            return
        except OSError:
            if k == attempts - 1:
                raise
            time.sleep(2**k)


def fetch(kind: str, symbol: str, day: date, raw_dir: Path) -> Path:
    """Download one archive and verify its published checksum."""
    name = f"{symbol}-{kind}-{day}.zip"
    dest = raw_dir / name
    url = f"{BASE_URL}/{kind}/{symbol}/{name}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    checksum = raw_dir / f"{name}.CHECKSUM"
    _download(f"{url}.CHECKSUM", checksum)
    expected = checksum.read_text().split()[0]
    checksum.unlink()
    for _ in range(2):
        if not dest.exists():
            _download(url, dest)
        with open(dest, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == expected:
                return dest
        dest.unlink()
    raise OSError(f"checksum mismatch for {name}")


def _batches(zip_path: Path, columns: dict[str, pa.DataType]):
    opts = pacsv.ConvertOptions(column_types=columns, include_columns=list(columns))
    read = pacsv.ReadOptions(block_size=32 << 20)
    with zipfile.ZipFile(zip_path) as z, z.open(z.namelist()[0]) as f:
        for batch in pacsv.open_csv(f, read_options=read, convert_options=opts):
            yield {c: batch.column(c).to_numpy(zero_copy_only=False) for c in columns}


def _concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {c: np.concatenate([p.pop(c) for p in parts]) for c in list(parts[0])}


def to_units(x: np.ndarray, unit: float, what: str) -> np.ndarray:
    """Convert decimals to integer multiples of ``unit``, refusing inexact conversions."""
    scaled = x / unit
    out = np.rint(scaled)
    if len(x):
        err = float(np.max(np.abs(scaled - out)))
        if err > EXACT:
            raise ValueError(f"{what} is not a multiple of {unit} (error {err:.3g} units)")
        if out.max() > np.iinfo(np.int32).max:
            raise OverflowError(f"{what} does not fit in 32 bits")
    return out.astype(np.int32)


def _on_grid(price: np.ndarray, tick: float) -> np.ndarray:
    scaled = price / tick
    return np.abs(scaled - np.rint(scaled)) < EXACT


def _check_dropped(dropped: int, total: int, name: str) -> None:
    if dropped > MAX_OFF_GRID_FRAC * total:
        raise ValueError(f"{name}: {dropped} off-tick rows, is the tick size right?")


def convert_book(zip_path: Path, inst: Instrument) -> tuple[pa.Table, dict]:
    n_off = 0

    def on_grid(b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        nonlocal n_off
        ok = _on_grid(b["best_bid_price"], inst.tick) & _on_grid(b["best_ask_price"], inst.tick)
        n_off += int(np.sum(~ok))
        return b if ok.all() else {c: v[ok] for c, v in b.items()}

    raw = _concat(
        [
            {
                "uid": b["update_id"],
                "ts": b["transaction_time"],
                "delay": (b["event_time"] - b["transaction_time"]).astype(np.int32),
                "bid_px": to_units(b["best_bid_price"], inst.tick, "bid price"),
                "bid_qty": to_units(b["best_bid_qty"], inst.lot, "bid size"),
                "ask_px": to_units(b["best_ask_price"], inst.tick, "ask price"),
                "ask_qty": to_units(b["best_ask_qty"], inst.lot, "ask size"),
            }
            for b in map(on_grid, _batches(zip_path, BOOK_COLUMNS))
        ]
    )
    uid = raw.pop("uid")
    _check_dropped(n_off, len(uid) + n_off, zip_path.name)
    n, out_of_order = len(uid), float(np.mean(np.diff(uid) < 0))
    order = np.argsort(uid, kind="stable")
    dup = np.concatenate([[False], np.diff(uid[order]) == 0])
    order = order[~dup]
    del uid
    raw = {c: raw.pop(c)[order] for c in list(raw)}
    ts, delay = raw["ts"], raw.pop("delay")
    empty = int(np.sum((raw["bid_qty"] <= 0) | (raw["ask_qty"] <= 0)))
    if np.any(np.diff(ts) < 0):
        raise ValueError(f"{zip_path.name}: exchange time not monotonic after sorting")
    spread = raw["ask_px"] - raw["bid_px"]
    quality = {
        "rows": n,
        "off_grid_dropped": n_off,
        "out_of_order_frac": out_of_order,
        "duplicates": int(dup.sum()),
        "crossed": int(np.sum(spread <= 0)),
        "one_sided": empty,
        "max_gap_ms": int(np.max(np.diff(ts))),
        "publish_delay_ms_p50_p99": [float(v) for v in np.percentile(delay, [50, 99])],
        "spread_ticks_mean": float(np.mean(spread)),
    }
    return pa.table(raw), quality


def convert_trades(zip_path: Path, inst: Instrument) -> tuple[pa.Table, dict]:
    raw = _concat(list(_batches(zip_path, TRADE_COLUMNS)))
    order = np.argsort(raw["agg_trade_id"], kind="stable")
    ts = raw["transact_time"][order]
    if np.any(np.diff(ts) < 0):
        raise ValueError(f"{zip_path.name}: trade time not monotonic after sorting")
    on_book = _on_grid(raw["price"][order], inst.tick)
    n_off = int(np.sum(~on_book))
    _check_dropped(n_off, len(ts), zip_path.name)
    ts, order = ts[on_book], order[on_book]
    qty = to_units(raw["quantity"][order], inst.lot, "trade size")
    px = to_units(raw["price"][order], inst.tick, "trade price")
    # aggressor side: +1 buyer lifted the ask, -1 seller hit the bid
    side = np.where(raw["is_buyer_maker"][order], -1, 1).astype(np.int8)
    notional = float(np.dot(px.astype(float) * inst.tick, qty * inst.lot))
    table = pa.table({"ts": ts, "px": px, "qty": qty, "side": side})
    return table, {"rows": len(ts), "off_grid_dropped": n_off, "notional_usd": notional}


def store_path(kind: str, symbol: str, day: date) -> Path:
    return data_dir() / "ticks" / symbol / f"{day}.{kind}.parquet"


def ingest(kind: str, symbol: str, day: date, keep_raw: bool = False) -> dict:
    """Fetch and convert one symbol-day. Idempotent: finished days are skipped."""
    out = store_path(kind, symbol, day)
    meta = out.with_suffix(".json")
    if out.exists() and meta.exists():
        return json.loads(meta.read_text())
    zip_path = fetch(kind, symbol, day, data_dir() / "raw")
    convert = convert_book if kind == "bookTicker" else convert_trades
    table, quality = convert(zip_path, instrument(symbol))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    pq.write_table(table, tmp, compression="zstd", compression_level=3)
    tmp.rename(out)
    meta.write_text(json.dumps(quality))
    if not keep_raw:
        zip_path.unlink()
    return quality
