"""Trading costs measured on live order books, in the hour in which the study trades.

The monthly check uses the cost model, so it cannot tell whether the model is right. Here the books
of all contracts that the two named strategies traded in November 2026 are recorded, and the same
orders are priced twice: with what the books showed, and with what the model says about the same
nights. The plan is in ``docs/plan-2026-12-24.md``, committed as ``cb1b123`` before the first night.
"""

from __future__ import annotations

import asyncio
import json
import time
import urllib.parse
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from orpflow.config import ROOT, data_dir
from orpflow.factors import archive, panel, trials
from orpflow.factors.costs import trading_costs
from orpflow.factors.market import load
from orpflow.factors.strategies import STRATEGIES
from orpflow.factors.study import CONFIG, Study

RESULTS = ROOT / "reports" / "research"
ORDERS = RESULTS / "factors_orders.json"
BOOKS = RESULTS / "factors_books.json"
STREAM = "wss://fstream.binance.com/public/stream"
EVERY = 5.0  # seconds between two looks at all books
KEPT = 300.0  # seconds after which the work so far is saved
SLICES = 12  # an order is cut into this many equal parts over the hour
SIZES = np.array([10, 30, 100, 300, 1e3, 3e3, 1e4, 3e4, 1e5])  # dollars, of which costs are kept
PARTS = 2  # connections, so that one that breaks does not cost everything


def orders(first: date, last: date) -> dict[str, dict[str, list[float]]]:
    """Dollars of every order of the named strategies in these days, by version and contract."""
    out = {}
    plain, primary = Study(last), CONFIG["evaluation"]["candidates"][0]
    for label, changes in CONFIG["forward"]["strategies"].items():
        s = plain.varied(**changes) if changes else plain
        m, found = s.m, {}
        days = np.flatnonzero(m.days >= np.datetime64(first))
        px = np.nan_to_num(m.px)
        moved = np.divide(
            px[days], px[days - 1], out=np.zeros_like(px[days]), where=px[days - 1] > 0
        )
        for book in STRATEGIES[primary](s).books:
            traded = np.abs(book.holdings[days] - book.holdings[days - 1] * moved) * s.setup.capital
            for d, j in np.argwhere(traded > 1):
                found.setdefault(str(m.names[j]), []).append(round(float(traded[d, j]), 1))
        out[label] = found
    return out


def walk(levels: np.ndarray, middle: float, dollars: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Basis points lost against the middle by orders that take the best prices first.

    ``levels`` has a row of price and amount for each level, the best one first. What the visible
    levels cannot fill is charged at the last of them, and marked in the second result.
    """
    price, amount = levels[:, 0], levels[:, 1]
    value = np.cumsum(price * amount)
    k = np.minimum(np.searchsorted(value, dollars), len(price) - 1)
    before = np.concatenate([[0.0], value])[k]
    units = np.concatenate([[0.0], np.cumsum(amount)])[k] + (dollars - before) / price[k]
    return np.abs(dollars / units / middle - 1) * 1e4, dollars > value[-1]


class Books:
    """The latest state of every book, and running means of what it would have cost to trade."""

    def __init__(self) -> None:
        self.latest: dict[str, tuple[list, list]] = {}
        self.sums: dict[str, np.ndarray] = {}

    def look(self) -> None:
        """Price the orders in every book as it stands. A book is quiet until it changes."""
        for symbol, (bids, asks) in self.latest.items():
            if not bids or not asks:
                continue
            b, a = np.array(bids, float), np.array(asks, float)
            middle, apart = (a[0, 0] + b[0, 0]) / 2, a[0, 0] - b[0, 0]
            if apart <= 0:
                continue
            (buy, short_a), (sell, short_b) = walk(a, middle, SIZES), walk(b, middle, SIZES)
            row = [
                [1, apart / 2 / middle * 1e4],
                (buy + sell) / 2,
                (short_a | short_b).astype(float),
            ]
            self.sums[symbol] = self.sums.get(symbol, 0.0) + np.concatenate(row)

    def result(self) -> dict[str, dict]:
        n = len(SIZES)
        return {
            symbol: {
                "looks": int(x[0]),
                "half_spread": round(float(x[1] / x[0]), 3),
                "cost": [round(float(v), 3) for v in x[2 : 2 + n] / x[0]],
                "short": [round(float(v), 3) for v in x[2 + n :] / x[0]],
            }
            for symbol, x in sorted(self.sums.items())
        }


async def _listen(symbols: list[str], end: float, books: Books) -> None:
    import websockets

    names = "/".join(f"{urllib.parse.quote(s.lower())}@depth20@500ms" for s in symbols)
    while time.time() < end:
        try:
            async with websockets.connect(f"{STREAM}?streams={names}", open_timeout=20) as ws:
                while time.time() < end:
                    x = json.loads(await asyncio.wait_for(ws.recv(), 20))["data"]
                    books.latest[x["s"]] = (x["b"], x["a"])
        except (OSError, TimeoutError, websockets.WebSocketException) as e:
            print(f"{datetime.now(UTC):%H:%M:%S} connection lost: {type(e).__name__}", flush=True)
            for s in symbols:  # what is not heard of is not known
                books.latest.pop(s, None)
            await asyncio.sleep(2)


def record(symbols: list[str], end: float, save: Callable[[dict], None]) -> dict[str, dict]:
    """Listen to the books of these contracts until ``end``, in seconds since 1970."""
    books = Books()

    async def looks() -> None:
        saved = time.time()
        while time.time() < end:
            await asyncio.sleep(min(EVERY, max(end - time.time(), 0)))
            books.look()
            if time.time() - saved > KEPT:
                saved = time.time()
                save(books.result())

    async def everything() -> None:
        heard = [_listen(symbols[k::PARTS], end, books) for k in range(PARTS)]
        await asyncio.gather(looks(), *heard)

    asyncio.run(everything())
    save(books.result())
    return books.result()


def tonight(hour: int, minutes: int, now: datetime | None = None) -> tuple[datetime, datetime]:
    """The recording that is running or comes next, in UTC."""
    now = now or datetime.now(UTC)
    start = now.replace(hour=hour, minute=0, second=0, microsecond=0)
    if now >= start + timedelta(minutes=minutes):
        start += timedelta(days=1)
    return start, start + timedelta(minutes=minutes)


def read_orders() -> dict[str, dict[str, list[float]]]:
    return json.loads(ORDERS.read_text())


def _ticker(contract: str) -> str:
    return contract.split(".")[0]


def night(minutes: int = 60) -> str:
    """Wait for the hour in which the study trades, record it, and add it to the published file."""
    start, end = tonight(CONFIG["book"]["exec_hour"], minutes)
    symbols = sorted({_ticker(c) for found in read_orders().values() for c in found})
    print(f"{len(symbols)} contracts, {start:%Y-%m-%d %H:%M} to {end:%H:%M} UTC", flush=True)
    time.sleep(max((start - datetime.now(UTC)).total_seconds(), 0))
    began = datetime.now(UTC)

    def save(found: dict) -> None:
        kept = json.loads(BOOKS.read_text()) if BOOKS.exists() else {"nights": {}}
        kept["sizes"] = SIZES.tolist()
        kept["nights"][f"{start:%Y-%m-%d}"] = {"from": f"{began:%H:%M:%S}", "contracts": found}
        BOOKS.write_text(json.dumps(kept) + "\n")

    found = record(symbols, end.timestamp(), save)
    looks = [x["looks"] for x in found.values()]
    return f"{len(found)} of {len(symbols)} books, {np.median(looks):.0f} looks at each"


def _modelled(contracts: list[str], nights: list[date]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """What the model says for these nights, from volume and volatility alone.

    Half a spread, and the impact of one dollar, which grows with the root of the size. December is
    kept in a folder of its own, so that no strategy can see it before January.
    """
    root, first = data_dir() / "books", nights[0] - timedelta(days=40)
    span = {str(first + timedelta(days=k)) for k in range((nights[-1] - first).days + 1)}
    with ThreadPoolExecutor(16) as threads:
        list(threads.map(lambda c: archive.mirror_days(_ticker(c), span, root), contracts))
    tables = []
    for c in contracts:
        folder = root / archive.PERP_BARS_BY_DAY / _ticker(c) / "1h"
        if not list(folder.glob("*.zip")):
            continue
        bars = panel.contracts(panel.read_bars(folder))[-1]
        rows = panel.daily(bars, {"hour": np.zeros(0, np.int64), "rate": np.zeros(0)})
        columns = {"contract": pa.array([c] * len(rows["day"])).dictionary_encode()}
        tables.append(pa.table(columns | {k: pa.array(v) for k, v in rows.items()}))
    path = root / "perp_daily.parquet"
    pq.write_table(pa.concat_tables(tables).unify_dictionaries(), path)
    m = load(nights[-1], first=first, path=path)
    costs = trading_costs(m, CONFIG["costs"]["perp_fee_bps"])
    rows = [int(np.searchsorted(m.days, np.datetime64(d))) for d in nights]
    one = np.ones(len(m.names))
    half, unit = costs.half_spread[rows], np.stack([costs.impact(d, one) for d in rows])
    return {str(c): (half[:, j], unit[:, j]) for j, c in enumerate(m.names)}


def measured(book: dict, dollars: np.ndarray) -> np.ndarray:
    """Cost of slices of these sizes, between the sizes that were kept."""
    return np.interp(np.log(dollars), np.log(SIZES), book["cost"])


FIELDS = ("dollars", "books", "at_once", "model", "half_spread", "without_a_book")


def compare(capitals: Iterable[float] = (1e4, 1e5, 5e5, 1e6)) -> dict:
    """Books against model for the same orders, by version, night and size of the account."""
    kept, placed = json.loads(BOOKS.read_text())["nights"], read_orders()
    nights = [date.fromisoformat(d) for d in sorted(kept)]
    model = _modelled(sorted({c for found in placed.values() for c in found}), nights)
    fee, usual = CONFIG["costs"]["perp_fee_bps"], CONFIG["book"]["capital"]
    out: dict = {"nights": [str(d) for d in nights], "versions": {}}
    for label, found in placed.items():
        sums = {}
        for n, night_ in enumerate(nights):
            books = kept[str(night_)]["contracts"]
            for capital in capitals:
                add = np.zeros(len(FIELDS))
                for c, sizes in found.items():
                    q = np.array(sizes) * capital / usual
                    half, unit = (x[n] for x in model.get(c, (np.full(len(nights), np.nan),) * 2))
                    book = books.get(_ticker(c))
                    if book is None or not np.isfinite(half + unit):
                        add[-1] += q.sum()
                        continue
                    add[:-1] += [
                        q.sum(),
                        q @ measured(book, q / SLICES),
                        q @ measured(book, q),
                        q @ (half + unit * np.sqrt(q)),
                        q.sum() * book["half_spread"],
                    ]
                sums[str(night_), int(capital)] = dict(zip(FIELDS, add, strict=True))
        out["versions"][label] = _paid(sums, fee)
    ratio = max(v["all"][str(int(usual))]["ratio"] for v in out["versions"].values())
    return out | {"cost_scale": max(1.0, float(np.ceil(round(ratio, 4) * 20) / 20))}


def _paid(sums: dict[tuple[str, int], dict[str, float]], fee: float) -> dict:
    """Basis points, and all that is paid over all that was modelled, by night and in all."""
    out: dict = {}
    for key in ("all", *dict.fromkeys(night_ for night_, _ in sums)):
        out[key] = {}
        for capital in dict.fromkeys(c for _, c in sums):
            of = [x for (n, c), x in sums.items() if c == capital and key in ("all", n)]
            t = {f: sum(x[f] for x in of) for f in FIELDS}
            usd = t["dollars"]
            row = {f: round(t[f] / usd, 3) for f in ("books", "at_once", "model", "half_spread")}
            row["ratio"] = round((fee * usd + t["books"]) / (fee * usd + t["model"]), 4)
            row["without_a_book"] = round(t["without_a_book"] / (usd + t["without_a_book"]), 4)
            out[key][str(capital)] = row
    return out


def write_orders(path: Path = ORDERS) -> dict[str, int]:
    """The orders of the last month of the study, once."""
    last = date.fromisoformat(CONFIG["sample"]["holdout_last"])
    found = orders(last.replace(day=1), last)
    assert set(found) == set(trials.PUBLISHED)
    path.write_text(json.dumps(found) + "\n")
    return {label: sum(map(len, x.values())) for label, x in found.items()}
