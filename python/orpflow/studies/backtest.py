"""Run the Rust engine on recorded days with a given strategy."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from orpflow import _core
from orpflow.config import instrument
from orpflow.data.store import Day
from orpflow.studies.dataset import LATENCY_MS

EQUITY_USD = 1_000_000.0
SAMPLE_MS = 60_000


@dataclass(frozen=True)
class Fees:
    """Basis points of notional."""

    name: str
    maker: float
    taker: float


@dataclass(frozen=True)
class Setup:
    """Everything about a run except the market data."""

    symbol: str
    model: dict
    strategy: dict
    ref_price: float  # quote currency, converts dollar sizes to lots
    latency_ms: int = LATENCY_MS
    decision_ms: int = 100
    fees: Fees = field(default=Fees("none", 0.0, 0.0))
    queue: str = "back"  # what is assumed about the queue ahead of a resting order

    def lots(self, usd: float) -> int:
        return max(1, round(usd / self.ref_price / instrument(self.symbol).lot))

    def to_json(self) -> str:
        inst = instrument(self.symbol)
        sized = ("size", "max_position")
        strategy = {k: self.lots(v) if k in sized else v for k, v in self.strategy.items()}
        config = {
            "symbol": self.symbol,
            "tick": inst.tick,
            "lot": inst.lot,
            "initial_equity": EQUITY_USD,
            "fees": {"maker_bps": self.fees.maker, "taker_bps": self.fees.taker},
            "latency_ms": self.latency_ms,
            "decision_ms": self.decision_ms,
            "queue": self.queue,
            "risk": {
                "max_position": self.lots(EQUITY_USD),
                "max_order": self.lots(EQUITY_USD),
                "price_band_bps": 100.0,
                "max_orders_per_sec": 50.0,
                "max_drawdown": 0.5,
                "max_quote_age_ms": 5000,
            },
            "strategy": strategy,
            "model": self.model,
        }
        return json.dumps(config)


@dataclass(frozen=True)
class Run:
    fills: dict[str, np.ndarray]
    parents: dict[str, np.ndarray]  # parent orders, costs before fees
    equity: dict[str, np.ndarray]
    counters: dict[str, int]
    notional: np.ndarray  # quote currency, per fill

    @property
    def turnover(self) -> float:
        return float(self.notional.sum())

    def pnl(self, fees: Fees) -> float:
        """Net P&L under a fee schedule. Valid because no strategy here looks at fees."""
        maker = float(self.notional[self.fills["maker"]].sum())
        gross = float(self.equity["equity"][-1]) - EQUITY_USD
        return gross - (maker * fees.maker + (self.turnover - maker) * fees.taker) / 1e4

    def execution_cost(self, fees: Fees) -> np.ndarray:
        """Cost of each parent order including fees, basis points of the arrival mid."""
        maker = self.parents["maker_share"]
        return self.parents["cost_bps"] + maker * fees.maker + (1 - maker) * fees.taker

    def execution_saving(self, fees: Fees) -> np.ndarray:
        """Cost avoided relative to crossing the spread on arrival."""
        return self.parents["benchmark_bps"] + fees.taker - self.execution_cost(fees)


def run(setup: Setup, day: Day) -> Run:
    if setup.fees.maker or setup.fees.taker:
        raise ValueError("run without fees and apply them afterwards with Run.pnl")
    out = _core.run_backtest(setup.to_json(), day.quotes, day.trades, SAMPLE_MS)
    inst, f = instrument(setup.symbol), out["fills"]
    notional = f["px"] * inst.tick * f["qty"] * inst.lot
    return Run(f, out["parents"], out["equity"], out["counters"], notional)
