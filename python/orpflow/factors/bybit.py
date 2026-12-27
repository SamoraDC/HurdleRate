"""Taker imbalance measured on another exchange: one test, planned before it was run.

The plan and the prediction are in ``docs/plan-2026-12-24.md``, committed as ``cb1b123``. The
registered strategy stays as it is. Only the dollars that takers bought and sold come from Bybit,
added up from every trade in its public archive. Of the trades one line per contract and day is
kept.
"""

from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import date
from itertools import groupby

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

from orpflow import stats
from orpflow.config import data_dir
from orpflow.factors import signals
from orpflow.factors.decide import confidence
from orpflow.factors.market import YEAR, bill_yield
from orpflow.factors.portfolio import scores
from orpflow.factors.study import CONFIG, Study

ARCHIVE = "https://public.bybit.com/trading"
PLAN = CONFIG["bybit"]
# Cheap coins are quoted per thousand or more, which is written before the name or after it.
UNIT = re.compile(r"^(10{3,7}|1M)(?=[A-Z])|(?<=[A-Z])1000$")
COLUMNS = {"timestamp": pa.float64(), "side": pa.string(), "price": pa.float64()}
COLUMNS |= {"foreignNotional": pa.float64()}
NEAR = 0.05  # prices of the same coin at the end of the same day differ by less than this


def coin(contract: str) -> str:
    return UNIT.sub("", contract.split(".")[0].removesuffix("USDT"))


def _get(url: str, attempts: int = 5) -> bytes:
    for k in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                body = r.read()
                if len(body) == int(r.headers.get("Content-Length", len(body))):
                    return body
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
        except (OSError, http.client.HTTPException):  # the latter when a reply is cut short
            pass
        time.sleep(2**k)
    raise OSError(f"cannot read {url}")


def _listed(path: str) -> list[str]:
    return re.findall(r'href="([^"]+)"', _get(f"{ARCHIVE}/{path}").decode())


def needed(member: np.ndarray) -> np.ndarray:
    """[day, contract] days that a signal looks at: the thirty up to each day in the universe."""
    out = member.copy()
    for k in range(1, signals.MONTH):
        out[:-k] |= member[k:]
    return out


def day_totals(raw: bytes, day: np.datetime64) -> dict[str, float]:
    """Dollars bought by takers, dollars in all, trades and last price of one day's file."""
    buy = total = 0.0
    trades, last = 0, (-1.0, float("nan"))
    start = float(day.astype("datetime64[s]").astype(np.int64))
    with pa.input_stream(pa.BufferReader(raw), compression="gzip") as stream:
        reader = pacsv.open_csv(
            stream,
            read_options=pacsv.ReadOptions(use_threads=False, block_size=1 << 22),
            convert_options=pacsv.ConvertOptions(
                include_columns=list(COLUMNS), column_types=COLUMNS
            ),
        )
        for part in reader:
            at, dollars = (part.column(c).to_numpy() for c in ("timestamp", "foreignNotional"))
            if len(at) == 0:
                continue
            if at.min() < start or at.max() >= start + 86_400:
                raise ValueError(f"{day}: trades of another day")
            taker_buys = pc.equal(part.column("side"), "Buy").to_numpy(zero_copy_only=False)
            buy += float(dollars[taker_buys].sum())
            total += float(dollars.sum())
            trades += len(at)
            k = len(at) - 1 - int(np.argmax(at[::-1]))
            last = max(last, (float(at[k]), float(part.column("price")[k].as_py())))
    return {"buy": buy, "total": total, "trades": trades, "price": last[1]}


def _month(job: tuple[str, str, list[str]]) -> list[dict]:
    """The lines of one contract for some days."""
    contract, symbol, days = job

    def one(day: str) -> dict:
        raw = _get(f"{ARCHIVE}/{symbol}/{symbol}{day}.csv.gz")
        try:
            return {"contract": contract, "day": day} | day_totals(raw, np.datetime64(day))
        except (ValueError, OSError) as e:
            raise ValueError(f"{symbol} {day}: {e}") from e

    with ThreadPoolExecutor(6) as threads:
        return list(threads.map(one, days))


def refresh(s: Study, workers: int = 4) -> int:
    """Add up the trades of all days the test needs. What is there already is not read again."""
    kept = data_dir() / "factors" / "bybit_days.jsonl"
    done = set()
    if kept.exists():
        lines = (json.loads(line) for line in kept.read_text().splitlines())
        done = {(x["contract"], x["day"]) for x in lines}
    want = needed(s.member) & (s.m.days >= np.datetime64(PLAN["first"]))[:, None]
    want &= ~np.isin(s.m.names, PLAN["left_out"])
    theirs: dict[str, str] = {}
    for name in _listed(""):
        if name.endswith("USDT/"):
            theirs[coin(name[:-1])] = name[:-1]
    symbols = {str(n): PLAN["names"].get(str(n)) or theirs.get(coin(str(n))) for n in s.m.names}
    chosen = [(j, symbols[str(n)]) for j, n in enumerate(s.m.names) if want[:, j].any()]
    with ThreadPoolExecutor(32) as threads:
        there = threads.map(lambda c: set(_listed(f"{c[1]}/")) if c[1] else set(), chosen)
        jobs = []
        for (j, symbol), files in zip(chosen, there, strict=True):
            name = str(s.m.names[j])
            days = [str(d) for d in s.m.days[want[:, j]]]
            days = [d for d in days if f"{symbol}{d}.csv.gz" in files and (name, d) not in done]
            jobs += [(name, symbol, list(g)) for _, g in groupby(days, key=lambda d: d[:7])]
    with ProcessPoolExecutor(workers) as pool, kept.open("a") as out:
        running = [pool.submit(_month, job) for job in jobs]
        for k, found in enumerate(as_completed(running), 1):
            out.writelines(json.dumps(line) + "\n" for line in found.result())
            out.flush()
            if k % 100 == 0:
                print(f"[{k}/{len(jobs)}] contract-months", flush=True)
    return len(done) + sum(len(job[2]) for job in jobs)


def flows(s: Study, lines: Iterable[dict]) -> tuple[np.ndarray, np.ndarray]:
    """[day, contract] dollars bought by takers and dollars in all, NaN where nothing is known.

    A name can mean another coin on the other exchange. So the prices have to agree, up to the unit
    in which the coin is quoted, on nine days in ten, and days on which they do not are left out.
    """
    shape = s.m.close.shape
    buy, total, price = (np.full(shape, np.nan) for _ in range(3))
    row = {str(d): i for i, d in enumerate(s.m.days)}
    col = {str(n): j for j, n in enumerate(s.m.names)}
    for x in lines:
        at = row[x["day"]], col[x["contract"]]
        buy[at], total[at], price[at] = x["buy"], x["total"], x["price"]
    for j in np.flatnonzero(np.isfinite(price).any(axis=0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            apart = np.log10(s.m.close[:, j] / price[:, j])
        known = np.isfinite(apart)
        unit = np.round(np.median(apart[known])) if known.any() else np.nan
        same = np.abs(10.0 ** (apart - unit) - 1) < NEAR
        if not known.any() or same[known].mean() < 0.9:
            same[:] = False
        buy[~same, j] = total[~same, j] = np.nan
    return buy, total


def compare(s: Study, buy: np.ndarray, total: np.ndarray) -> dict:
    """The registered strategy with either source of its signal, on the same contracts and days."""
    ours = signals.taker_flow(s.m)
    theirs = signals.taker_flow(replace(s.m, taker_buy=buy, volume=total))
    there = s.member & np.isfinite(ours) & np.isfinite(theirs)
    there &= ~np.isin(s.m.names, PLAN["left_out"])
    views = {"binance": scores(ours, there), "bybit": scores(theirs, there)}
    net = {k: s.book(v).net for k, v in views.items()}
    days = s.m.days
    use = days >= np.datetime64(date.fromisoformat(PLAN["counted_from"]))
    paid = bill_yield(days) / YEAR
    alike = [
        np.corrcoef(*(v[d][there[d]] for v in views.values()))[0, 1]
        for d in np.flatnonzero(use)
        if there[d].sum() > 1
    ]
    less = (net["binance"] - net["bybit"])[use]
    out = {"first": str(days[use][0]), "last": str(days[use][-1])}
    out |= {"contracts": round(float(there[use].sum(axis=1).mean()), 1)}
    out |= {"universe": round(float(s.member[use].sum(axis=1).mean()), 1)}
    out |= {"signals_alike": round(float(np.mean(alike)), 3)}
    out |= {"results_alike": round(float(np.corrcoef(*(x[use] for x in net.values()))[0, 1]), 3)}
    out |= {"earns": round(confidence(net["bybit"][use]), 4)}
    out |= {"worth_less": round(confidence(less), 4)}
    for name, x in net.items():
        out[name] = {"sharpe": round(stats.sharpe((x - paid)[use]), 3)}
        out[name] |= {"net_bps": [round(float(v) * 1e4, 2) for v in x[use]]}
    return out


def run(last: date) -> dict:
    s = Study(last)
    kept = data_dir() / "factors" / "bybit_days.jsonl"
    lines = [json.loads(line) for line in kept.read_text().splitlines()]
    buy, total = flows(s, lines)
    used = {str(n) for n in s.m.names[np.isfinite(total).any(axis=0)]}
    out = {"days_of_trades": len(lines), "trades": sum(x["trades"] for x in lines)}
    out |= {"another_coin": sorted({x["contract"] for x in lines} - used)}
    return out | compare(s, buy, total)
