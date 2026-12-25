"""Project configuration: instruments, research sample, data location."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """Tick store location. Override with ORPFLOW_DATA. The full sample takes 6 GB."""
    return Path(os.environ.get("ORPFLOW_DATA", ROOT / "data"))


@dataclass(frozen=True)
class Instrument:
    symbol: str
    tick: float
    lot: float


def load_toml(name: str) -> dict:
    with open(ROOT / "config" / name, "rb") as f:
        return tomllib.load(f)


def instrument(symbol: str) -> Instrument:
    raw = load_toml("instruments.toml")[symbol]
    return Instrument(symbol, float(raw["tick"]), float(raw["lot"]))


@dataclass(frozen=True)
class Sample:
    symbols: tuple[str, ...]
    dev: tuple[date, ...]
    holdout: tuple[date, ...]

    @property
    def days(self) -> tuple[date, ...]:
        return self.dev + self.holdout


def sample() -> Sample:
    raw = load_toml("sample.toml")
    start = date.fromisoformat(raw["start"])
    days = tuple(start + timedelta(days=raw["step_days"] * k) for k in range(raw["n_days"]))
    return Sample(tuple(raw["symbols"]), days[: raw["n_dev"]], days[raw["n_dev"] :])
