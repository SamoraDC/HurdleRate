"""The published studies: signal quality, standalone strategies and execution.

Every number is one value per symbol and day. On the development split a day is predicted by
a model fitted on earlier days only; on the holdout by the frozen model.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date

import numpy as np

from orpflow.config import ROOT, instrument, load_toml, sample
from orpflow.data.store import load_day
from orpflow.studies import dataset
from orpflow.studies.backtest import Fees, Setup, run
from orpflow.studies.dataset import FEATURES, HORIZONS_S, LATENCIES_MS, LATENCY_MS, WORKERS
from orpflow.studies.model import MIN_TRAIN_DAYS, Fit, daily_ic, expanding_fits, walk_forward

ALPHA_DIR = ROOT / "config" / "alpha"
GROUPS = {"queue": "queue_imb", "ofi": "ofi_", "flow": "flow_", "momentum": "mom_"}
CALIBRATION_BINS = 10
OTHER_LATENCIES_MS = (250, 500, 1000)
OTHER_QUEUES = ("even", "through")
NO_FEES = Fees("none", 0.0, 0.0)


def fees() -> list[Fees]:
    return [Fees(k, v["maker"], v["taker"]) for k, v in load_toml("study.toml")["fees"].items()]


def strategies() -> dict[str, dict]:
    """Every configuration that is evaluated. The count matters for the overfitting tests."""
    cfg = load_toml("study.toml")
    usd, window = float(cfg["order_usd"]), cfg["window_s"] * 1000
    out: dict[str, dict] = {}

    def execute(name: str, passive: bool, cross: float | None, pull: float | None = None) -> None:
        out[f"exec/{name}"] = {
            "kind": "executor",
            "size": usd,
            "window_ms": window,
            "passive": passive,
            "cross_bps": cross,
            "pull_bps": pull,
        }

    execute("immediate", False, -1e9)
    execute("passive", True, None)
    execute("passive_cross", True, 0.5)
    execute("passive_pull", True, None, 0.3)
    for bps in cfg["timing_grid_bps"]:
        execute(f"timed_{bps:.1f}", False, bps)
    for bps in cfg["taker"]["enter_bps"]:
        out[f"taker/{bps:.1f}"] = {
            "kind": "taker",
            "size": usd,
            "enter_bps": bps,
            "exit_bps": cfg["taker"]["exit_bps"],
            "slip_bps": 2.0,
        }
    for half, skew in cfg["maker"]["quotes"]:
        for gain in cfg["maker"]["alpha_gain"]:
            out[f"maker/{half:.0f}/{'signal' if gain else 'plain'}"] = {
                "kind": "maker",
                "size": usd,
                "max_position": usd * cfg["maker"]["max_orders_held"],
                "half_spread_bps": half,
                "alpha_gain": gain,
                "skew_bps": skew,
            }
    return out


@dataclass(frozen=True)
class Job:
    symbol: str
    day: date
    model: dict
    ref_price: float


def _reversed(model: dict) -> dict:
    return {**model, "coef": [-c for c in model["coef"]]}


def timed() -> str:
    """The configuration that crosses when the forecast says so, at the chosen threshold."""
    return f"exec/timed_{load_toml('study.toml')['timing_bps']:.1f}"


def _runs(model: dict) -> dict[str, tuple[dict, dict, dict]]:
    """Name -> model, strategy and settings of the simulation."""
    plans = strategies()
    runs = {name: (model, s, {}) for name, s in plans.items()}
    # Falsification: trading on the opposite of the signal must cost money.
    runs["exec/reversed_0.0"] = (_reversed(model), plans["exec/timed_0.0"], {})
    # How much the execution results owe to the assumptions of the simulation.
    for ms in OTHER_LATENCIES_MS:
        runs[f"{timed()}/{ms}ms"] = (model, plans[timed()], {"latency_ms": ms})
    for queue in OTHER_QUEUES:
        runs[f"exec/passive/{queue}"] = (model, plans["exec/passive"], {"queue": queue})
    return runs


def backtest_day(job: Job) -> dict[str, dict[str, float]]:
    """All strategies on one symbol-day."""
    day = load_day(job.symbol, job.day)
    out = {}
    for name, (model, strategy, settings) in _runs(job.model).items():
        r = run(Setup(job.symbol, model, strategy, job.ref_price, **settings), day)
        gross = r.pnl(NO_FEES)
        row = {
            "gross_usd": gross,
            "turnover_usd": r.turnover,
            "maker_usd": float(r.notional[r.fills["maker"]].sum()),
            "gross_bps": gross / r.turnover * 1e4 if r.turnover else 0.0,
        }
        row |= {f"net_usd_{f.name}": r.pnl(f) for f in fees()}
        if name.startswith("exec/"):
            row["orders"] = float(len(r.parents["start"]))
            row["maker_share"] = float(r.parents["maker_share"].mean())
            row["better"] = float((r.execution_saving(NO_FEES) > 0).mean())
            row["unfilled"] = 1.0 - float(r.parents["filled"].sum() / r.parents["qty"].sum())
            for f in [NO_FEES, *fees()]:
                row[f"cost_bps_{f.name}"] = float(r.execution_cost(f).mean())
                row[f"saving_bps_{f.name}"] = float(r.execution_saving(f).mean())
        out[name] = row
    return out


def _ref_price(panel: dataset.Panel, k: int) -> float:
    """Last price of the previous sampled day, known before the day starts."""
    return float(panel.mid[panel.rows[k][-1]]) * instrument(panel.symbol).tick


def _signal(panel: dataset.Panel, forecast: Callable[[int], np.ndarray]) -> dict:
    """Forecast quality. ``forecast(h)`` gives the out-of-sample forecast for horizon h."""
    out: dict = {"horizon": {}, "latency": {}}
    for h in HORIZONS_S:
        f, r = forecast(h), panel.returns[LATENCY_MS, h]
        ok = np.isfinite(f) & np.isfinite(r)
        slopes = [float(f[j] @ r[j] / (f[j] @ f[j])) for i in panel.rows if len(j := i[ok[i]])]
        out["horizon"][str(h)] = {
            "ic": daily_ic(panel, f, r).tolist(),
            "slope": slopes,
            "forecast_sd_bps": float(f[ok].std()),
        }
    h = load_toml("study.toml")["horizon_s"]
    f = forecast(h)
    for lat in LATENCIES_MS:
        r = panel.returns[lat, h]
        ok = np.isfinite(f) & np.isfinite(r)
        top = ok & (np.abs(f) >= np.quantile(np.abs(f[ok]), 0.9))
        edge = [float(np.mean(np.sign(f[j]) * r[j])) for i in panel.rows if len(j := i[top[i]])]
        out["latency"][str(lat)] = {"ic": daily_ic(panel, f, r).tolist(), "edge_bps": edge}
    r = panel.returns[LATENCY_MS, h]
    ok = np.isfinite(f) & np.isfinite(r)
    # The simplest rival: bid size against ask size, with nothing fitted.
    queue = np.where(ok, panel.x[:, FEATURES.index("queue_imb")], np.nan)
    out["queue_ic"] = daily_ic(panel, queue, r).tolist()
    out["sigma_bps"] = [float(np.median(panel.sigma[i])) for i in panel.rows if ok[i].any()]
    edges = np.quantile(f[ok], np.linspace(0, 1, CALIBRATION_BINS + 1)[1:-1])
    bins = np.digitize(f[ok], edges)
    out["calibration"] = {
        name: [float(v[bins == b].mean()) for b in range(CALIBRATION_BINS)]
        for name, v in (("forecast_bps", f[ok]), ("realized_bps", r[ok]))
    }
    return out


def _ablation(panel: dataset.Panel) -> dict[str, list[float]]:
    """Daily out-of-sample IC with only one feature group, and with one group removed."""
    h = load_toml("study.toml")["horizon_s"]
    r = panel.returns[LATENCY_MS, h]

    def ic(keep: list[int]) -> list[float]:
        sub = replace(panel, x=panel.x[:, keep])
        return daily_ic(sub, walk_forward(sub, expanding_fits(sub, h)), r).tolist()

    everything = list(range(len(FEATURES)))
    out = {"all": ic(everything)}
    for group, prefix in GROUPS.items():
        members = [i for i in everything if FEATURES[i].startswith(prefix)]
        out[f"only {group}"] = ic(members)
        out[f"without {group}"] = ic([i for i in everything if i not in members])
    return out


def load_frozen(symbol: str) -> tuple[dict, Fit]:
    model = json.loads((ALPHA_DIR / f"{symbol}.json").read_text())
    return model, Fit(np.array(model["scale"]), np.array(model["coef"]))


def freeze() -> None:
    """Fit on all development days and write the model files the engine will trade."""
    h = load_toml("study.toml")["horizon_s"]
    ALPHA_DIR.mkdir(parents=True, exist_ok=True)
    for symbol in sample().symbols:
        p = dataset.dev(symbol)
        model = expanding_fits(p, h)[len(p.days)].to_json(symbol, h)
        (ALPHA_DIR / f"{symbol}.json").write_text(json.dumps(model, indent=2) + "\n")


def evaluate(split: str) -> dict:
    s, h = sample(), load_toml("study.toml")["horizon_s"]
    results: dict = {"split": split, "symbols": {}}
    jobs: list[Job] = []
    for symbol in s.symbols:
        dev = dataset.dev(symbol)
        fits = {k: expanding_fits(dev, k) for k in HORIZONS_S}
        if split == "dev":
            panel, scored = dev, dev.days[MIN_TRAIN_DAYS:]
            forecasts = {k: walk_forward(dev, f) for k, f in fits.items()}
            for k in range(MIN_TRAIN_DAYS, len(dev.days)):
                model = fits[h][k].to_json(symbol, h)
                jobs.append(Job(symbol, dev.days[k], model, _ref_price(dev, k - 1)))
        else:
            panel, scored = dataset.load(symbol, s.holdout), s.holdout
            frozen_model, frozen = load_frozen(symbol)
            final = {k: f[len(dev.days)] for k, f in fits.items()} | {h: frozen}
            forecasts = {k: f.predict(panel.x) for k, f in final.items()}
            previous = [_ref_price(dev, len(dev.days) - 1)]
            previous += [_ref_price(panel, k) for k in range(len(panel.days) - 1)]
            pairs = zip(s.holdout, previous, strict=True)
            jobs += [Job(symbol, d, frozen_model, ref) for d, ref in pairs]
        entry = {"days": [str(d) for d in scored], "spread_bps": float(panel.spread_bps.mean())}
        entry["signal"] = _signal(panel, forecasts.__getitem__)
        if split == "dev":
            entry["ablation"] = _ablation(panel)
        results["symbols"][symbol] = entry
        print(f"{symbol}: signal scored on {len(scored)} days", flush=True)

    with ProcessPoolExecutor(WORKERS) as pool:
        for i, (job, rows) in enumerate(zip(jobs, pool.map(backtest_day, jobs), strict=True), 1):
            table = results["symbols"][job.symbol].setdefault("strategies", {})
            for name, row in rows.items():
                for metric, value in row.items():
                    table.setdefault(name, {}).setdefault(metric, []).append(value)
            print(f"[{i}/{len(jobs)}] {job.symbol} {job.day}", flush=True)
    return results
