"""Tests for reports/generate.py against a local HTTP server standing in for the service."""

from __future__ import annotations

import importlib.util
import itertools
import json
import os
import socket
import statistics
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

GENERATE = Path(__file__).resolve().parents[2] / "reports" / "generate.py"

_spec = importlib.util.spec_from_file_location("generate", GENERATE)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

HEAD = "# HurdleRate\n\nIntro text that must survive.\n\n"
TAIL = "\n## Deploy\n\nDeployment notes that must survive.\n"
README_TEXT = HEAD + "<!-- METRICS_START -->\nold table\n<!-- METRICS_END -->" + TAIL

BOOK = "BTCUSDT/timed"
SAVINGS = [1.0, 0.5, 1.5, 0.8, 1.2, 0.9]
ORDERS = [20, 25, 30, 10, 15, 40]


def metrics_doc(books=(BOOK,)) -> dict:
    return {
        "generated_at": "2026-12-23T12:00:00Z",
        "uptime_s": 3600,
        "fees": {"maker_bps": 0.2, "taker_bps": 5.0},
        "books": [
            {
                "book": b,
                "symbol": b.split("/")[0],
                "strategy": b.split("/")[1],
                "killed": None,
                "paused": False,
                "equity": 10000.0,
                "fees_paid": 1.0,
                "turnover": 1.0,
                "fills": 1,
                "forecast": {"n": 300, "ic": 0.021, "slope": 0.1},
                "execution": {
                    "n": 1,
                    "mean_saving_bps": 1.0,
                    "sd_saving_bps": 1.0,
                    "mean_cost_bps": 2.0,
                    "maker_share": 0.5,
                },
            }
            for b in books
        ],
    }


def daily_rows(count: int = 6, book: str = BOOK) -> list[dict]:
    return [
        {
            "day": f"2026-12-{10 + i:02d}",
            "book": book,
            "n": ORDERS[i],
            "mean_saving_bps": SAVINGS[i],
            "mean_cost_bps": 2.0 + 0.1 * i,
            "maker_share": 0.5,
        }
        for i in range(count)
    ]


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        status, body = self.server.routes.get(self.path, (404, b"not found"))
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep test output quiet
        pass


@pytest.fixture()
def service():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.routes = {}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def serve_json(server, metrics, daily) -> str:
    server.routes["/metrics"] = (200, json.dumps(metrics).encode())
    server.routes["/daily"] = (200, json.dumps(daily).encode())
    return f"http://127.0.0.1:{server.server_address[1]}"


def unused_base_url() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}"  # nothing listens here any more


def run(base_url: str | None, readme: Path, *args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "RENDER_SERVICE_URL"}
    if base_url is not None:
        env["RENDER_SERVICE_URL"] = base_url
    return subprocess.run(
        [sys.executable, str(GENERATE), "--page", str(readme), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.fixture()
def readme(tmp_path) -> Path:
    path = tmp_path / "README.md"
    path.write_text(README_TEXT, encoding="utf-8")
    return path


def test_normal_case_writes_table_with_interval(service, readme):
    base = serve_json(service, metrics_doc(), daily_rows())

    result = run(base, readme)

    assert result.returncode == 0, result.stderr
    text = readme.read_text(encoding="utf-8")
    mean = statistics.fmean(SAVINGS)
    half = 2.571 * statistics.stdev(SAVINGS) / len(SAVINGS) ** 0.5  # t(0.975, 5 df)
    assert f"| {BOOK} | 6 | {sum(ORDERS)} |" in text
    assert f"{mean:.2f} ({mean - half:.2f} to {mean + half:.2f})" in text
    assert "Paper trading" in text
    assert "2026-12-23T12:00:00Z" in text
    assert "| 0.021 (n=300) |" in text


def test_the_day_in_progress_is_not_counted(service, readme):
    base = serve_json(service, metrics_doc(), daily_rows())
    run(base, readme)
    complete = readme.read_text(encoding="utf-8")

    today = {**daily_rows(1)[0], "day": "2026-12-23", "n": 2, "mean_saving_bps": -50.0}
    run(serve_json(service, metrics_doc(), [*daily_rows(), today]), readme)

    assert readme.read_text(encoding="utf-8") == complete


def test_stopped_and_forgotten_books(service, readme, tmp_path):
    doc = metrics_doc((BOOK, "ETHUSDT/timed"))
    doc["books"][0]["killed"], doc["books"][1]["paused"] = "drawdown", True
    base = serve_json(service, doc, daily_rows() + daily_rows(book="BTCUSDT/old name"))
    out = tmp_path / "summary.txt"

    assert run(base, readme, "--summary", str(out)).returncode == 0

    text = readme.read_text(encoding="utf-8")
    assert f"| {BOOK} (stopped: drawdown) | 6 |" in text
    assert "| ETHUSDT/timed (stopped: paused) | 0 |" in text
    assert "old name" not in text
    assert "stopped: drawdown" in out.read_text(encoding="utf-8")


def test_summary_repeats_the_saving_of_every_book(service, readme, tmp_path):
    base = serve_json(service, metrics_doc((BOOK, "ETHUSDT/timed")), daily_rows())
    out = tmp_path / "summary.txt"

    assert run(base, readme, "--summary", str(out)).returncode == 0

    title, _, first, second = out.read_text(encoding="utf-8").splitlines()
    assert "paper trading" in title
    mean = statistics.fmean(SAVINGS)
    assert first.startswith(f"{BOOK}: {mean:.2f} (") and first.endswith("140 orders in 6 days")
    assert second == "ETHUSDT/timed: –, 0 orders in 0 days"


def test_only_the_block_between_markers_changes(service, readme):
    base = serve_json(service, metrics_doc(), daily_rows())

    run(base, readme)

    text = readme.read_text(encoding="utf-8")
    assert text.startswith(HEAD + "<!-- METRICS_START -->\n")
    assert text.endswith("<!-- METRICS_END -->" + TAIL)
    assert "old table" not in text


def test_fewer_than_five_days_says_collecting_data(service, readme):
    base = serve_json(service, metrics_doc(), daily_rows(count=3))

    result = run(base, readme)

    assert result.returncode == 0, result.stderr
    text = readme.read_text(encoding="utf-8")
    assert "(collecting data)" in text
    assert " to " not in text.split("<!-- METRICS_START -->")[1].split("<!-- METRICS_END -->")[0]


def test_unreachable_service_fails_and_keeps_readme(readme):
    before = readme.read_bytes()

    result = run(unused_base_url(), readme)

    assert result.returncode == 1
    assert "unreachable" in result.stderr
    assert readme.read_bytes() == before


def test_malformed_json_fails_and_keeps_readme(service, readme):
    service.routes["/metrics"] = (200, b"{not json")
    service.routes["/daily"] = (200, b"[]")
    base = f"http://127.0.0.1:{service.server_address[1]}"
    before = readme.read_bytes()

    result = run(base, readme)

    assert result.returncode == 1
    assert "malformed JSON" in result.stderr
    assert readme.read_bytes() == before


def test_server_error_fails_and_keeps_readme(service, readme):
    service.routes["/metrics"] = (500, b"boom")
    service.routes["/daily"] = (200, b"[]")
    base = f"http://127.0.0.1:{service.server_address[1]}"
    before = readme.read_bytes()

    result = run(base, readme)

    assert result.returncode == 1
    assert readme.read_bytes() == before


def test_missing_value_is_never_written_as_zero(service, readme):
    rows = daily_rows()
    rows[2]["mean_saving_bps"] = None
    base = serve_json(service, metrics_doc(), rows)
    before = readme.read_bytes()

    result = run(base, readme)

    assert result.returncode == 1
    assert readme.read_bytes() == before


def test_missing_markers_fail_without_touching_file(service, tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# No markers here\n", encoding="utf-8")
    base = serve_json(service, metrics_doc(), daily_rows())

    result = run(base, readme)

    assert result.returncode == 1
    assert "METRICS_START" in result.stderr
    assert readme.read_text(encoding="utf-8") == "# No markers here\n"


def test_second_run_is_idempotent(service, readme):
    base = serve_json(service, metrics_doc(), daily_rows())
    assert run(base, readme).returncode == 0
    first = readme.read_bytes()

    result = run(base, readme)

    assert result.returncode == 0
    assert "already up to date" in result.stdout
    assert readme.read_bytes() == first


def test_missing_service_url_fails(readme):
    before = readme.read_bytes()

    result = run(None, readme)

    assert result.returncode == 1
    assert readme.read_bytes() == before


def test_interval_uses_the_same_rule_as_the_research():
    from orpflow import stats

    for x in ([1.0, 2.0, 4.0, 3.0, 0.0, -1.0], SAVINGS, [float(k % 7) for k in range(40)]):
        t = stats.mean_test(x)
        assert t.mean / t.t == pytest.approx(gen.standard_error(x))


def test_t_critical_table_values_and_monotone():
    assert gen.t_critical(4) == pytest.approx(2.776)
    assert gen.t_critical(5) == pytest.approx(2.571)
    assert gen.t_critical(60) == pytest.approx(2.000)
    assert gen.t_critical(500) == gen.t_critical(60), "never narrower than the truth"
    values = [gen.t_critical(df) for df in range(4, 61)]
    # Non-increasing: the 3-decimal table repeats at df 57 and 58.
    assert all(a >= b for a, b in itertools.pairwise(values))
    assert values[0] > values[-1]
    with pytest.raises(ValueError):
        gen.t_critical(3)
