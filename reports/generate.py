"""Refresh the live-performance table in README.md from the running service.

Reads /metrics and /daily from RENDER_SERVICE_URL, standard library only. The service runs
paper trading: no real money is involved.

Statistics:
- Days are the unit of inference. The saving interval is a 95 % Student-t interval over the
  daily mean savings of one book (n - 1 degrees of freedom), widened when neighbouring days
  resemble each other. Orders within a day are not independent observations, so they only
  enter the point estimates of cost and maker share.
- Saving is measured against crossing the spread on arrival, fees included (see the service
  documentation). The reported saving is the mean of the daily means, so that the centre of
  the interval is the reported value.

Exit status: 0 when README.md is up to date (or was updated), 1 when the service is
unreachable or returns data that does not validate. On failure README.md is not touched:
missing data is never written as zero.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
START = "<!-- METRICS_START -->"
END = "<!-- METRICS_END -->"
TIMEOUT_S = 30
MIN_DAYS_FOR_INTERVAL = 5

# Two-sided 95 % Student-t critical values t(0.975, df) for df = 4..60, rounded to 3 decimals
# (scipy.stats.t.ppf(0.975, df)). Beyond 60 the last one is used, at most 2 % too wide.
T_975 = {
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
    31: 2.040,
    32: 2.037,
    33: 2.035,
    34: 2.032,
    35: 2.030,
    36: 2.028,
    37: 2.026,
    38: 2.024,
    39: 2.023,
    40: 2.021,
    41: 2.020,
    42: 2.018,
    43: 2.017,
    44: 2.015,
    45: 2.014,
    46: 2.013,
    47: 2.012,
    48: 2.011,
    49: 2.010,
    50: 2.009,
    51: 2.008,
    52: 2.007,
    53: 2.006,
    54: 2.005,
    55: 2.004,
    56: 2.003,
    57: 2.002,
    58: 2.002,
    59: 2.001,
    60: 2.000,
}
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ReportError(Exception):
    """The service or its data cannot be used; README.md must stay as it is."""


def t_critical(df: int) -> float:
    if df < 4:
        raise ValueError("the interval needs at least 5 days, so df >= 4")
    return T_975[min(df, 60)]


def fetch_json(url: str) -> object:
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as resp:
            body = resp.read()
    except (urllib.error.URLError, OSError) as exc:
        raise ReportError(f"{url} is unreachable ({exc})") from exc
    try:
        return json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReportError(f"{url} returned malformed JSON ({exc})") from exc


def _require(ok: bool, what: str) -> None:
    if not ok:
        raise ReportError(f"malformed data: {what}")


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_count(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def parse_metrics(doc: object) -> tuple[str, dict[str, dict]]:
    """Return the generated_at stamp, and forecast quality and state of each book."""
    _require(isinstance(doc, dict), "/metrics is not an object")
    generated = doc.get("generated_at")
    _require(isinstance(generated, str) and generated != "", "generated_at missing")
    books = doc.get("books")
    _require(isinstance(books, list), "books is not a list")
    out: dict[str, dict] = {}
    for b in books:
        _require(isinstance(b, dict), "book entry is not an object")
        name = b.get("book")
        _require(isinstance(name, str) and name != "", "book name missing")
        _require(name not in out, f"book {name} listed twice")
        fc = b.get("forecast")
        _require(isinstance(fc, dict), f"{name}: forecast missing")
        _require(_is_count(fc.get("n")), f"{name}: forecast.n is not a count")
        ic = fc.get("ic")
        _require(ic is None or _is_number(ic), f"{name}: forecast.ic is not a number")
        killed, paused = b.get("killed"), b.get("paused")
        _require(killed is None or isinstance(killed, str), f"{name}: killed is not a reason")
        _require(isinstance(paused, bool), f"{name}: paused is missing")
        out[name] = {"n": fc["n"], "ic": ic, "stopped": killed or ("paused" if paused else None)}
    return generated, out


def parse_daily(doc: object, books: dict[str, dict]) -> dict[str, list[dict]]:
    """Group the per-day rows by book. Days with no orders are kept out of the statistics."""
    _require(isinstance(doc, list), "/daily is not a list")
    per_book: dict[str, list[dict]] = {name: [] for name in books}
    seen: set[tuple[str, str]] = set()
    for row in doc:
        _require(isinstance(row, dict), "daily row is not an object")
        day, book, n = row.get("day"), row.get("book"), row.get("n")
        _require(isinstance(day, str) and DAY_RE.match(day) is not None, f"bad day {day!r}")
        _require(isinstance(book, str), f"bad book {book!r}")
        if book not in books:
            continue  # history of a book that is no longer configured
        _require((book, day) not in seen, f"{book} {day} listed twice")
        seen.add((book, day))
        _require(_is_count(n), f"{book} {day}: n is not a count")
        if n == 0:
            continue
        for key in ("mean_saving_bps", "mean_cost_bps", "maker_share"):
            _require(_is_number(row.get(key)), f"{book} {day}: {key} is missing")
        per_book[book].append(row)
    return per_book


def standard_error(x: list[float]) -> float:
    """Newey-West error of the mean of consecutive days, never below the one for independent
    days. The same rule as in the research (python/orpflow/stats.py)."""
    n, mean = len(x), sum(x) / len(x)
    d = [v - mean for v in x]
    lags = min(n - 1, int(4 * (n / 100) ** (2 / 9)))
    own = sum(v * v for v in d)
    shared = sum(
        (1 - k / (lags + 1)) * sum(a * b for a, b in zip(d[k:], d, strict=False))
        for k in range(1, lags + 1)
    )
    return math.sqrt(max(own, own + 2 * shared) / (n - 1) / n)


def summarise(rows: list[dict]) -> dict:
    """Statistics for one book. Empty input gives None fields, never zeros."""
    if not rows:
        return {"days": 0, "orders": 0, "cost": None, "maker": None, "saving": None, "ci": None}
    orders = sum(r["n"] for r in rows)
    cost = sum(r["n"] * r["mean_cost_bps"] for r in rows) / orders
    maker = sum(r["n"] * r["maker_share"] for r in rows) / orders
    daily = [float(r["mean_saving_bps"]) for r in rows]
    days = len(daily)
    mean = sum(daily) / days
    ci = None
    if days >= MIN_DAYS_FOR_INTERVAL:
        half = t_critical(days - 1) * standard_error(daily)
        ci = (mean - half, mean + half)
    return {"days": days, "orders": orders, "cost": cost, "maker": maker, "saving": mean, "ci": ci}


def _title(name: str, book: dict) -> str:
    """A stopped book collects nothing, however fresh the date above the table looks."""
    return f"{name} (stopped: {book['stopped']})" if book["stopped"] else name


def _bps(v: float | None) -> str:
    return "–" if v is None else f"{v:.2f}"


def _saving_cell(s: dict) -> str:
    if s["saving"] is None:
        return "–"
    if s["ci"] is None:
        return f"{s['saving']:.2f} (collecting data)"
    lo, hi = s["ci"]
    return f"{s['saving']:.2f} ({lo:.2f} to {hi:.2f})"


def _ic_cell(f: dict) -> str:
    ic = "–" if f["ic"] is None else f"{f['ic']:.3f}"
    return f"{ic} (n={f['n']})"


def build_block(generated: str, books: dict[str, dict], per_book: dict[str, list[dict]]) -> str:
    lines = [
        "## Live Performance",
        "",
        f"Paper trading, no real money. Data as of {generated} (service time).",
        "",
    ]
    if not books:
        lines.append("No books are reported yet.")
    else:
        lines += [
            "| Book | Days | Orders | Mean cost (bps) | Saving vs crossing (bps, 95 % CI) "
            "| Maker share | Forecast IC |",
            "|---|---:|---:|---:|---|---:|---:|",
        ]
        for name in books:
            s = summarise(per_book[name])
            maker = "–" if s["maker"] is None else f"{s['maker']:.2f}"
            cells = [
                _title(name, books[name]).replace("|", "\\|"),
                str(s["days"]),
                str(s["orders"]),
                _bps(s["cost"]),
                _saving_cell(s),
                maker,
                _ic_cell(books[name]),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines += [
            "",
            "Complete UTC days only. Saving is the mean of daily means, fees included. "
            "The interval is a 95 % "
            "interval over days, widened when neighbouring days resemble each other; with "
            "fewer than 5 days it is not computed. "
            "Cost and maker share are weighted by orders. IC is the live forecast "
            "information coefficient, cumulative since the service started.",
        ]
    return "\n".join(lines)


def build_summary(books: dict[str, dict], per_book: dict[str, list[dict]]) -> str:
    """Plain text for a chat notification."""
    lines = ["ORPFlow daily report (paper trading)", "Saving vs crossing on arrival, bps:"]
    for name in books:
        s = summarise(per_book[name])
        title = _title(name, books[name])
        lines.append(f"{title}: {_saving_cell(s)}, {s['orders']} orders in {s['days']} days")
    return "\n".join(lines) + "\n"


def splice(readme: str, block: str) -> str:
    starts = [m.start() for m in re.finditer(re.escape(START), readme)]
    ends = [m.start() for m in re.finditer(re.escape(END), readme)]
    if len(starts) != 1 or len(ends) != 1 or ends[0] < starts[0]:
        raise ReportError(f"README.md needs exactly one {START} and one {END}, in that order")
    head = readme[: starts[0] + len(START)]
    tail = readme[ends[0] :]
    return f"{head}\n{block}\n{tail}"


def build(base: str, readme_text: str) -> tuple[str, str]:
    """The updated README and the summary."""
    generated, books = parse_metrics(fetch_json(base + "/metrics"))
    per_book = parse_daily(fetch_json(base + "/daily"), books)
    # The day in progress holds few orders and must not weigh as much as a whole day.
    today = generated[:10]
    per_book = {b: [r for r in rows if r["day"] != today] for b, rows in per_book.items()}
    readme = splice(readme_text, build_block(generated, books, per_book))
    return readme, build_summary(books, per_book)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--readme", type=Path, default=README)
    parser.add_argument("--summary", type=Path, help="also write a plain-text summary here")
    args = parser.parse_args(argv)

    base = os.environ.get("RENDER_SERVICE_URL", "").strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        print("generate.py: RENDER_SERVICE_URL must be an http(s) URL", file=sys.stderr)
        return 1
    try:
        current = args.readme.read_text(encoding="utf-8")
        updated, summary = build(base, current)
    except ReportError as exc:
        print(f"generate.py: {exc}; README.md left unchanged", file=sys.stderr)
        return 1
    except (OSError, UnicodeDecodeError) as exc:
        print(f"generate.py: cannot read {args.readme} ({exc})", file=sys.stderr)
        return 1

    if args.summary:
        args.summary.write_text(summary, encoding="utf-8")
    if updated == current:
        print("README.md already up to date")
        return 0
    tmp = args.readme.with_name(args.readme.name + ".tmp")
    tmp.write_text(updated, encoding="utf-8")
    os.replace(tmp, args.readme)
    print(f"updated {args.readme}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
