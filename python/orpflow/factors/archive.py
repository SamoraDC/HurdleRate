"""Mirror the hourly bars and funding payments of every contract Binance ever listed.

The archive keeps contracts after they are delisted, some of them renamed ``...SETTLED`` when
the symbol was used again. Taking all of them is what keeps survivorship bias out of the
factor study: a universe built from today's listings would silently skip LUNA and FTT.

Files are verified against the MD5 that the storage listing publishes for each object, and a
file that is already on disk with the right MD5 is not downloaded again.
"""

from __future__ import annotations

import hashlib
import http.client
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

LISTING = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILES = "https://data.binance.vision"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
PERP_BARS = "data/futures/um/monthly/klines"
PERP_BARS_BY_DAY = "data/futures/um/daily/klines"
INDEX_BY_DAY = "data/futures/um/daily/indexPriceKlines"
FUNDING = "data/futures/um/monthly/fundingRate"
SPOT_BARS = "data/spot/monthly/klines"
WORKERS = 48


@dataclass(frozen=True)
class Entry:
    key: str
    size: int
    md5: str


def _get(url: str, attempts: int = 5) -> bytes:
    for k in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except (OSError, http.client.HTTPException):  # the latter when a reply is cut short
            if k == attempts - 1:
                raise
            time.sleep(2**k)
    raise AssertionError("unreachable")


def _pages(prefix: str):
    marker = ""
    while True:
        query = urllib.parse.urlencode({"delimiter": "/", "prefix": prefix, "marker": marker})
        root = ET.fromstring(_get(f"{LISTING}?{query}"))
        yield root
        if root.findtext(f"{NS}IsTruncated") != "true":
            return
        marker = root.findtext(f"{NS}NextMarker") or root.findall(f"{NS}Contents/{NS}Key")[-1].text


def folders(prefix: str) -> list[str]:
    """Names of the folders directly below ``prefix``, for example every symbol."""
    base = prefix.rstrip("/") + "/"
    found = [
        e.text for page in _pages(base) for e in page.iterfind(f"{NS}CommonPrefixes/{NS}Prefix")
    ]
    return sorted(p[len(base) :].rstrip("/") for p in found)


def files(prefix: str, start: str = "") -> list[Entry]:
    """Archives directly below ``prefix`` whose names begin with ``start``, without the checksum
    files next to them."""
    out = []
    for page in _pages(prefix.rstrip("/") + "/" + start):
        for e in page.iterfind(f"{NS}Contents"):
            key = e.findtext(f"{NS}Key")
            if key.endswith(".zip"):
                md5 = e.findtext(f"{NS}ETag").strip('"')
                out.append(Entry(key, int(e.findtext(f"{NS}Size")), md5))
    return out


def _intact(path: Path, entry: Entry) -> bool:
    if not path.exists() or path.stat().st_size != entry.size:
        return False
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() == entry.md5


def fetch(entry: Entry, root: Path) -> bool:
    """Download one object unless an intact copy is on disk. Returns whether it was downloaded."""
    dest = root / entry.key
    if _intact(dest, entry):
        return False
    for _ in range(3):
        body = _get(f"{FILES}/{urllib.parse.quote(entry.key)}")
        if hashlib.md5(body, usedforsecurity=False).hexdigest() == entry.md5:
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_suffix(".part")
            part.write_bytes(body)
            part.replace(dest)
            return True
    raise OSError(f"checksum mismatch for {entry.key}")


def mirror(prefixes: list[str], root: Path, first: str, last: str) -> dict:
    """Mirror the monthly archives below ``prefixes`` for months ``first``..``last`` (YYYY-MM)."""
    with ThreadPoolExecutor(WORKERS) as pool:
        entries = [
            e
            for found in pool.map(files, prefixes)
            for e in found
            if first <= e.key.removesuffix(".zip")[-7:] <= last
        ]
        fetched = sum(pool.map(lambda e: fetch(e, root), entries))
    return {"files": len(entries), "fetched": fetched, "bytes": sum(e.size for e in entries)}


def mirror_days(symbol: str, days: set[str], root: Path) -> int:
    """Fetch the daily bar files of the given days (YYYY-MM-DD), where they exist.

    The monthly files of some fifty contracts lack a few days of February and April 2022, and a
    contract that ends in the middle of a month may have no file for that month at all.
    """
    found = files(f"{PERP_BARS_BY_DAY}/{symbol}/1h")
    wanted = [e for e in found if e.key.removesuffix(".zip")[-10:] in days]
    return sum(fetch(e, root) for e in wanted)


def mirror_last_minutes(symbol: str, day: str, root: Path) -> int:
    """Fetch the minutes of a day of the contract and of its price index, where they exist."""
    name = f"{symbol}-1m-{day}"
    found = [
        e for base in (PERP_BARS_BY_DAY, INDEX_BY_DAY) for e in files(f"{base}/{symbol}/1m", name)
    ]
    return sum(fetch(e, root) for e in found)
