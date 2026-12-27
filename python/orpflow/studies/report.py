"""Turns the study results into the tables and figures shown in the documentation.

The tables between marker comments come from ``reports/research/*.json`` through this module and
are never edited by hand. Numbers quoted in the prose are typed, so read them again whenever a
result changes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from orpflow import stats
from orpflow.config import ROOT, load_toml
from orpflow.factors import evidence_report, outside_report, performance_report
from orpflow.factors import report as factor_report
from orpflow.studies.suite import LATENCY_MS, OTHER_LATENCIES_MS, fees, timed

RESULTS = ROOT / "reports" / "research"
FIGURES = ROOT / "docs" / "figures"
NOTES = ("order-flow", "factors", "overfitting", "forward-test")
DOCUMENTS = (ROOT / "README.md", *(ROOT / "docs" / f"{n}.md" for n in NOTES))

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#b4b4b4"

# A standalone strategy is promoted only if it clears all three.
MIN_DEFLATED_SHARPE = 0.95
MAX_OVERFITTING = 0.2
TIER_NAMES = {"base": "base", "top": "top VIP"}


@dataclass(frozen=True)
class Results:
    dev: dict
    holdout: dict
    factors: factor_report.FactorResults | None
    evidence: evidence_report.Evidence | None
    outside: outside_report.Outside | None = None

    @property
    def symbols(self) -> list[str]:
        return list(self.dev["symbols"])

    def split(self, name: str) -> dict:
        return getattr(self, name)["symbols"]

    def strategy(self, split: str, symbol: str, name: str, metric: str) -> np.ndarray:
        return np.array(self.split(split)[symbol]["strategies"][name][metric])


def load() -> Results:
    first_study = (json.loads((RESULTS / f"{s}.json").read_text()) for s in ("dev", "holdout"))
    factors = factor_report.load()
    more = (part.load(factors) for part in (evidence_report, outside_report))
    return Results(*first_study, factors, *more)


def _minus(text: str) -> str:
    """Typographic minus signs in front of numbers."""
    return re.sub(r"(?<!\w)-(?=\d)", "\u2212", text)


def _table(header: list[str], rows: list[list[str]]) -> str:
    align = ["---"] + ["---:"] * (len(header) - 1)
    lines = [header, align, *([_minus(cell) for cell in row] for row in rows)]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _interval(x: np.ndarray, digits: int = 2) -> str:
    t = stats.mean_test(x)
    return f"{t.mean:+.{digits}f} [{t.lo:+.{digits}f}, {t.hi:+.{digits}f}]"


def signal_table(r: Results) -> str:
    h = str(load_toml("study.toml")["horizon_s"])
    rows = []
    for symbol in r.symbols:
        dev, holdout = (r.split(s)[symbol]["signal"] for s in ("dev", "holdout"))
        ic = holdout["horizon"][h]["ic"]
        t = stats.mean_test(np.array(ic))
        rows.append(
            [
                symbol,
                f"{np.mean(dev['horizon'][h]['ic']):.3f}",
                f"{t.mean:.3f} [{t.lo:.2f}, {t.hi:.2f}]",
                f"{min(ic):.2f} to {max(ic):.2f}",
                f"{np.mean(holdout['queue_ic']):.3f}",
                f"{np.mean(holdout['horizon'][h]['slope']):.2f}",
            ]
        )
    header = [
        "IC",
        "dev",
        "holdout",
        "holdout, by day",
        "holdout, queue imbalance alone",
        "slope, holdout",
    ]
    return _table(header, rows)


def ablation_table(r: Results) -> str:
    names = {
        "all 13": "all",
        "queue only": "only queue",
        "order flow only": "only ofi",
        "momentum only": "only momentum",
        "trade flow only": "only flow",
        "without queue": "without queue",
    }
    rows = []
    for symbol in r.symbols:
        a = r.split("dev")[symbol]["ablation"]
        rows.append([symbol, *(f"{np.mean(a[n]):.3f}" for n in names.values())])
    return _table(["IC, dev", *names], rows)


def execution_policies() -> dict[str, tuple[str, str]]:
    """Label -> (configuration, saving metric). The first five are drawn."""
    return {
        "Timed by the forecast": (timed(), "saving_bps_base"),
        "Timed by the inverted forecast": ("exec/reversed_0.0", "saving_bps_base"),
        "Passive, base fees": ("exec/passive", "saving_bps_base"),
        "Passive, top VIP fees": ("exec/passive", "saving_bps_top"),
        "Passive, before fees": ("exec/passive", "saving_bps_none"),
        "Passive, crossing early on the forecast, base fees": (
            "exec/passive_cross",
            "saving_bps_base",
        ),
        "Passive, stepping back on the forecast, base fees": (
            "exec/passive_pull",
            "saving_bps_base",
        ),
    }


def _savings(r: Results, name: str, metric: str) -> list[str]:
    return [_interval(r.strategy("holdout", s, name, metric)) for s in r.symbols]


def execution_table(r: Results) -> str:
    rows = [[label, *_savings(r, *what)] for label, what in execution_policies().items()]
    return _table(["Saving per order, bps, holdout", *r.symbols], rows)


def latency_table(r: Results) -> str:
    names = {LATENCY_MS: timed()} | {ms: f"{timed()}/{ms}ms" for ms in OTHER_LATENCIES_MS}
    rows = [[f"{ms} ms", *_savings(r, name, "saving_bps_none")] for ms, name in names.items()]
    return _table(["Timed by the forecast, holdout", *r.symbols], rows)


def queue_table(r: Results) -> str:
    models = {
        "Never clears: filled only when the price goes through ours": "exec/passive/through",
        "Cancellations behind us (used everywhere else)": "exec/passive",
        "Cancellations spread evenly": "exec/passive/even",
    }
    rows = []
    for label, name in models.items():
        cells = [
            f"{r.strategy('holdout', s, name, f'saving_bps_{t.name}').mean():+.2f}"
            for t in fees()
            for s in r.symbols
        ]
        rows.append([label, *cells])
    header = [f"{s[:3]}, {TIER_NAMES[t.name]}" for t in fees() for s in r.symbols]
    return _table(["Queue ahead of a passive order", *header], rows)


def _describe(name: str) -> str:
    """Readable form of a standalone configuration such as ``maker/8/signal``."""
    kind, width, *signal = name.split("/")
    if kind == "taker":
        return f"cross at {width} bps"
    return f"quote {width} bps away" + (", with forecast" if signal == ["signal"] else "")


def standalone_names(r: Results) -> list[str]:
    names = r.split("dev")[r.symbols[0]]["strategies"]
    return [n for n in names if n.startswith(("taker/", "maker/"))]


def gate(dev: np.ndarray, holdout: np.ndarray) -> dict:
    """Promotion decision for a family of configurations.

    Both inputs hold net P&L with one row per day and one column per configuration. The
    best one on the development days has to beat what luck alone would give the best of
    that many tries, the selection must not be overfitted, and the holdout has to agree.
    """
    sharpes = np.array([stats.sharpe(c) for c in dev.T])
    best = int(np.argmax(sharpes))
    confirm = stats.mean_test(holdout[:, best])
    out = {
        "best": best,
        "sharpe": float(sharpes[best]),
        "deflated": stats.deflated_sharpe(dev[:, best], dev.shape[1]),
        "overfitting": stats.backtest_overfitting(dev),
        "holdout": confirm,
    }
    out["promoted"] = bool(
        out["deflated"] >= MIN_DEFLATED_SHARPE
        and out["overfitting"] <= MAX_OVERFITTING
        and confirm.lo > 0
    )
    return out


def gate_table(r: Results) -> str:
    names, rows = standalone_names(r), []
    for tier in fees():
        for symbol in r.symbols:
            dev, holdout = (
                np.column_stack([r.strategy(s, symbol, n, f"net_usd_{tier.name}") for n in names])
                for s in ("dev", "holdout")
            )
            g = gate(dev, holdout)
            rows.append(
                [
                    f"{symbol}, {TIER_NAMES[tier.name]} fees",
                    _describe(names[g["best"]]),
                    f"{g['sharpe']:.1f}",
                    f"{g['deflated']:.2f}",
                    f"{g['overfitting']:.2f}",
                    f"{g['holdout'].mean:+,.0f} [{g['holdout'].lo:+,.0f}, {g['holdout'].hi:+,.0f}]",
                    "promoted" if g["promoted"] else "rejected",
                ]
            )
    header = ["", "best on dev", "Sharpe, dev", "DSR", "PBO", "holdout, USD per day", "verdict"]
    return _table(header, rows)


def edge_table(r: Results) -> str:
    """Gross edge of the aggressive strategy next to the fee it would have to pay."""
    tiers = {f.name: f.taker for f in fees()}
    rows = []
    for symbol in r.symbols:
        gross = {
            n: stats.mean_test(r.strategy("holdout", symbol, n, "gross_bps"))
            for n in standalone_names(r)
            if n.startswith("taker/")
        }
        best = max(gross, key=lambda n: gross[n].mean)
        cells = [symbol, _describe(best), f"{gross[best].mean:+.2f}"]
        rows.append([*cells, f"{tiers['top']:.1f}", f"{tiers['base']:.1f}"])
    header = ["", "best threshold", "gross edge", "taker fee, top VIP", "taker fee, base"]
    return _table(header, rows)


def _axes(ax, title: str, xlabel: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)


def _save(fig, path: Path) -> None:
    import matplotlib.pyplot as plt

    # The creation date would change the file every time.
    fig.savefig(path, metadata={"Date": None} if path.suffix == ".svg" else None)
    plt.close(fig)


def signal_figure(r: Results, path: Path) -> None:
    import matplotlib.pyplot as plt

    colors = dict(zip(r.symbols, (BLUE, ORANGE, AQUA), strict=True))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    line = {"linewidth": 2, "solid_capstyle": "round", "marker": "o", "markersize": 6}
    line |= {"markeredgecolor": "white", "markeredgewidth": 1.2}
    for symbol, color in colors.items():
        s = r.split("holdout")[symbol]["signal"]
        for ax, key in ((axes[0], "horizon"), (axes[1], "latency")):
            x = [float(k) for k in s[key]]
            ax.plot(x, [np.mean(v["ic"]) for v in s[key].values()], color=color, **line)
        c = s["calibration"]
        axes[2].plot(c["forecast_bps"], c["realized_bps"], color=color, label=symbol, **line)
    _axes(axes[0], "Forecast power by horizon", "forecast horizon, seconds", "IC")
    axes[0].set_xscale("log")
    axes[0].set_xticks([1, 10, 60, 300], ["1", "10", "60", "300"])
    axes[0].minorticks_off()
    _axes(axes[1], "Forecast power by latency", "latency, ms (5 s horizon)", "IC")
    for ax in axes[:2]:
        ax.set_ylim(-0.008, 0.23)
        ax.set_yticks([0, 0.05, 0.1, 0.15, 0.2])
    lim = 1.15 * max(abs(v) for line_ in axes[2].lines for v in line_.get_xdata())
    axes[2].plot([-lim, lim], [-lim, lim], color=MUTED, linewidth=1.5, dashes=(4, 3), zorder=1)
    note = {"color": MUTED, "fontsize": 8.5, "ha": "right", "va": "center"}
    axes[2].text(lim, -lim * 0.7, "dashed: perfect calibration", **note)
    _axes(axes[2], "Calibration", "forecast, bps (deciles)", "realized, bps")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncols=3, frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2.5)
    _save(fig, path)


def execution_figure(r: Results, path: Path) -> None:
    import matplotlib.pyplot as plt

    policies = dict(list(execution_policies().items())[:5])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, sharex=True)
    for ax, symbol in zip(axes, r.symbols, strict=True):
        for i, (name, metric) in enumerate(policies.values()):
            for split, color, dy in (("dev", GRAY, 0.16), ("holdout", BLUE, -0.16)):
                t = stats.mean_test(r.strategy(split, symbol, name, metric))
                y = -i + dy
                ax.plot([t.lo, t.hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
                marks = {"markersize": 8, "markeredgecolor": "white", "markeredgewidth": 1.5}
                label = {"dev": "development, 16 days", "holdout": "holdout, 10 days"}[split]
                ax.plot(t.mean, y, "o", color=color, label=label if i == 0 else None, **marks)
                if split == "holdout":
                    # Away from zero, so that the label never sits on the reference line.
                    end, gap, align = (t.hi, 7, "left") if t.mean > 0 else (t.lo, -7, "right")
                    ax.annotate(
                        _minus(f"{t.mean:+.2f}"),
                        (end, y),
                        xytext=(gap, 0),
                        textcoords="offset points",
                        va="center",
                        ha=align,
                        fontsize=9,
                        color=INK,
                    )
        ax.axvline(0, color=MUTED, linewidth=1.2, zorder=1)
        ax.set_yticks([-i for i in range(len(policies))], list(policies), color=INK)
        ax.set_xlim(-2.0, 3.0)
        _axes(ax, symbol, "saving per order against crossing on arrival, bps")
        ax.tick_params(axis="y", labelsize=9.5, labelcolor=INK)
        ax.grid(axis="y", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncols=2, frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.5)
    _save(fig, path)


TABLES: dict[str, Callable[[Results], str]] = {
    "signal": signal_table,
    "ablation": ablation_table,
    "edge": edge_table,
    "gate": gate_table,
    "execution": execution_table,
    "latency": latency_table,
    "queue": queue_table,
}


def _second_study(source: str, rows: Callable) -> Callable[[Results], str]:
    return lambda r: _table(*rows(getattr(r, source)))


TABLES |= {n: _second_study("factors", rows) for n, rows in factor_report.ROWS.items()}
for part in (evidence_report, performance_report):
    TABLES |= {n: _second_study("evidence", rows) for n, rows in part.ROWS.items()}
TABLES |= {n: _second_study("outside", rows) for n, rows in outside_report.ROWS.items()}


def fill(text: str, r: Results) -> str:
    """Replace the content between ``<!-- RESULT name -->`` and ``<!-- /RESULT -->``."""

    def block(m: re.Match[str]) -> str:
        return f"<!-- RESULT {m[1]} -->\n{TABLES[m[1]](r)}\n<!-- /RESULT -->"

    return re.sub(r"<!-- RESULT (\w+) -->.*?<!-- /RESULT -->", block, text, flags=re.S)


def write() -> list[Path]:
    """Rebuild every table and figure from the committed results. Returns the files written."""
    import matplotlib

    matplotlib.use("svg")
    # Reproducible files: text as outlines and fixed identifiers.
    matplotlib.rcParams.update({"svg.hashsalt": "orpflow", "font.family": "DejaVu Sans"})
    r = load()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figures = {"signal": signal_figure, "execution": execution_figure}
    if r.factors:
        figures["factors"] = lambda r, path: factor_report.growth_figure(r.factors, path)
    for name, draw in figures.items():
        draw(r, FIGURES / f"{name}.svg")
    for path in DOCUMENTS:
        path.write_text(fill(path.read_text(), r))
    return [*(FIGURES / f"{name}.svg" for name in figures), *DOCUMENTS]
