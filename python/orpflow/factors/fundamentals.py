"""Supply and fees of the coins behind the contracts, from two free sources.

* CoinMetrics (community data, for non-commercial use) estimates the market capitalization of
  about 500 of them. Divided by the price it gives the coins in circulation.
* DefiLlama adds up what users paid to about 250 blockchains and applications.

Both serve today's values, not what they showed at the time. ``config/fundamentals.csv`` says
which series belong to each contract and since when DefiLlama has published each of them, from
archived pages and the history of its code. A series is not used before that day. Circulating
supply was on every price site at the time, so it is used from the start.
"""

from __future__ import annotations

import csv
import json
import time
import urllib.parse
from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from orpflow.config import ROOT, data_dir
from orpflow.factors.archive import _get
from orpflow.factors.market import Market, rolling
from orpflow.factors.panel import coins_per_unit
from orpflow.factors.portfolio import scores
from orpflow.factors.signals import lagged

COINMETRICS = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
DEFILLAMA = "https://api.llama.fi/summary/fees"
TABLE = ROOT / "config" / "fundamentals.csv"
# A value for day D is read at 00:00 UTC of D plus this many days.
SUPPLY_LAG, FEES_LAG = 2, 3


def _path():
    return data_dir() / "factors" / "fundamentals.parquet"


def _table() -> list[dict[str, str]]:
    with open(TABLE, newline="") as f:
        return list(csv.DictReader(f))


def _components(row: dict[str, str]) -> list[tuple[str, date]]:
    """Fee series of a contract and the day each of them was first published."""
    pairs = (c.rsplit("@", 1) for c in row["fees"].split())
    return [(name, date.fromisoformat(day)) for name, day in pairs]


def refresh(pause: float = 0.7) -> int:
    """Download every series again. Takes about eight minutes at a polite pace."""
    rows = _table()
    series, days, values = [], [], []

    def add(name: str, day: np.ndarray, value: np.ndarray) -> None:
        series.extend([name] * len(day))
        days.append(day)
        values.append(value)

    assets = sorted({r["coinmetrics"] for r in rows if r["coinmetrics"]})
    for k in range(0, len(assets), 20):
        query = {
            "assets": ",".join(assets[k : k + 20]),
            "metrics": "CapMrktEstUSD,PriceUSD",
            "frequency": "1d",
            "start_time": "2019-06-01",
            "page_size": 10000,
            "ignore_unsupported_errors": "true",
            "ignore_forbidden_errors": "true",
        }
        url, found = f"{COINMETRICS}?{urllib.parse.urlencode(query)}", {}
        while url:
            page = json.loads(_get(url))
            for r in page["data"]:
                if r.get("CapMrktEstUSD") and r.get("PriceUSD"):
                    supply = float(r["CapMrktEstUSD"]) / float(r["PriceUSD"])
                    found.setdefault(r["asset"], []).append((r["time"][:10], supply))
            url = page.get("next_page_url")
            time.sleep(pause)
        for asset, points in found.items():
            day = np.array([p[0] for p in points], "datetime64[D]").astype(np.int64)
            add(f"supply:{asset}", day, np.array([p[1] for p in points]))
    for name in sorted({c for r in rows for c, _ in _components(r)}):
        chart = json.loads(_get(f"{DEFILLAMA}/{urllib.parse.quote(name)}?dataType=dailyFees"))
        points = np.array(chart.get("totalDataChart") or np.zeros((0, 2)), float).reshape(-1, 2)
        points = points[np.isfinite(points[:, 1]) & (points[:, 0] % 86400 == 0)]
        add(f"fees:{name}", (points[:, 0] // 86400).astype(np.int64), points[:, 1])
        time.sleep(pause / 2)
    table = {"series": series, "day": np.concatenate(days), "value": np.concatenate(values)}
    pq.write_table(pa.table(table), _path())
    return len(series)


def _series(m: Market) -> dict[str, np.ndarray]:
    """Every series on the days of the market. Later days are not read."""
    first, n = int(m.days[0].astype(int)), len(m.days)
    t = pq.read_table(_path(), filters=[("day", ">=", first), ("day", "<", first + n)])
    name = np.array(t.column("series").to_pylist())
    out = {}
    names, code = np.unique(name, return_inverse=True)
    grid = np.full((len(names), n), np.nan)
    grid[code, t.column("day").to_numpy() - first] = t.column("value").to_numpy()
    for k, s in enumerate(names):
        out[s] = grid[k]
    return out


def known(m: Market) -> dict[str, np.ndarray]:
    """[day, contract] supply, average daily fees of four weeks, and of the four before.

    The products of one protocol are added up. Both fee averages of a day cover the products
    that were public on that day, so a new product does not look like growth.
    """
    series, shape = _series(m), m.px.shape
    out = {k: np.full(shape, np.nan) for k in ("supply", "fees", "fees_before")}
    rows: dict[str, list[dict[str, str]]] = {}
    for r in _table():
        rows.setdefault(r["symbol"], []).append(r)
    for j, contract in enumerate(m.names):
        traded = m.days[m.alive[:, j]]
        for r in rows.get(contract.split(".")[0], []) if len(traded) else []:
            middle = traded[len(traded) // 2]
            if not np.datetime64(r["first_day"]) <= middle <= np.datetime64(r["last_day"]):
                continue  # another coin that used the same ticker
            if f"supply:{r['coinmetrics']}" in series:
                supply = series[f"supply:{r['coinmetrics']}"][:, None]
                out["supply"][:, j] = lagged(supply, SUPPLY_LAG - 1)[:, 0]
            for name, public in _components(r):
                if f"fees:{name}" not in series:
                    continue
                daily = lagged(series[f"fees:{name}"][:, None], FEES_LAG - 1)
                now = rolling(daily, 28, "mean", least=20)
                use = (m.days >= np.datetime64(public)) & np.isfinite(now[:, 0])
                for key, x in (("fees", now), ("fees_before", lagged(now, 28))):
                    out[key][use, j] = np.nan_to_num(out[key][use, j]) + np.nan_to_num(x[use, 0])
    return out


@np.errstate(divide="ignore", invalid="ignore")
def quantamental(m: Market, member: np.ndarray) -> dict[str, np.ndarray]:
    """Scores of the three fundamental factors, higher meaning a higher expected return."""
    k = {name: np.where(x > 0, x, np.nan) for name, x in known(m).items()}
    cap = k["supply"] * m.close / np.array([coins_per_unit(n) for n in m.names])
    return {
        # Users pay a lot for what the market values little.
        "fees_to_cap": scores(np.log(k["fees"] / cap), member),
        # They pay more than a month ago.
        "fee_growth": scores(np.log(k["fees"] / k["fees_before"]), member),
        # Few new coins came to the market in the last quarter.
        "low_dilution": scores(-np.log(k["supply"] / lagged(k["supply"], 90)), member),
    }
