"""Feature and forward-return panels, one per symbol, cached per day.

Features come from the Rust core on a one-second grid. A forward return starts
``latency_ms`` after the features are observed, because that is the earliest moment an
order based on them could trade.
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from functools import cache, cached_property
from pathlib import Path

import numpy as np

from orpflow import _core
from orpflow.config import data_dir, sample
from orpflow.data.store import load_day

GRID_MS = 1000
LATENCY_MS = 100
LATENCIES_MS = (0, 10, 50, 100, 250, 500, 1000)
HORIZONS_S = (1, 2, 5, 10, 30, 60, 300)
FEATURES: tuple[str, ...] = tuple(_core.FEATURE_NAMES)
WORKERS = max(1, (os.cpu_count() or 2) - 1)


@dataclass(frozen=True)
class Panel:
    """Stacked rows of several days; ``day`` indexes into ``days``."""

    symbol: str
    days: tuple[date, ...]
    day: np.ndarray
    ts: np.ndarray
    x: np.ndarray
    sigma: np.ndarray
    spread_bps: np.ndarray
    mid: np.ndarray
    returns: dict[tuple[int, int], np.ndarray]

    @cached_property
    def rows(self) -> list[np.ndarray]:
        return [np.flatnonzero(self.day == k) for k in range(len(self.days))]


def _build(symbol: str, day: date, path: Path) -> None:
    d = load_day(symbol, day)
    f = _core.sample_features(d.quotes, d.trades, GRID_MS)
    ts, mid = f["ts"], f["mid"]
    out = {
        "ts": ts,
        "x": f["x"].astype(np.float32),
        "sigma": f["sigma_bps"].astype(np.float32),
        "spread_bps": (f["spread"] / mid * 1e4).astype(np.float32),
        "mid": mid,
    }
    pairs = {(LATENCY_MS, h) for h in HORIZONS_S} | {(lat, 5) for lat in LATENCIES_MS}
    for lat, h in sorted(pairs):
        start = d.mid_at(ts + lat)
        out[f"r_{lat}_{h}"] = ((d.mid_at(ts + lat + h * 1000) / start - 1) * 1e4).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}.npz")
    np.savez(tmp, **out)
    tmp.rename(path)


@cache
def _code_version() -> str:
    """Digest of the code that computes a panel, so that a change to it never reads old files."""
    digest = hashlib.sha256()
    for path in (_core.__file__, __file__):
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()[:12]


def _cache_path(symbol: str, day: date) -> Path:
    return data_dir() / "features" / _code_version() / symbol / f"{day}.npz"


def build(symbols: tuple[str, ...], days: tuple[date, ...]) -> None:
    jobs = [(s, d, p) for s in symbols for d in days if not (p := _cache_path(s, d)).exists()]
    if jobs:
        with ProcessPoolExecutor(WORKERS) as pool:
            list(pool.map(_build, *zip(*jobs, strict=True)))


def load(symbol: str, days: tuple[date, ...]) -> Panel:
    build((symbol,), days)
    parts = [np.load(_cache_path(symbol, d)) for d in days]
    names = [n for n in parts[0].files if n.startswith("r_")]

    def stack(name: str) -> np.ndarray:
        return np.concatenate([p[name] for p in parts])

    def key(name: str) -> tuple[int, int]:
        _, lat, h = name.split("_")
        return int(lat), int(h)

    return Panel(
        symbol=symbol,
        days=tuple(days),
        day=np.concatenate([np.full(len(p["ts"]), k) for k, p in enumerate(parts)]),
        ts=stack("ts"),
        x=stack("x"),
        sigma=stack("sigma"),
        spread_bps=stack("spread_bps"),
        mid=stack("mid"),
        returns={key(n): stack(n) for n in names},
    )


def dev(symbol: str) -> Panel:
    return load(symbol, sample().dev)
