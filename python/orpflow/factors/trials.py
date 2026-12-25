"""Every configuration that was tried, and the ones next to it.

A good result means little until it is known among how many it was found. Here the search is put
together again over the full period, family by family: the settings that were looked at, and around
them those that could just as well have been chosen. Costs and amounts of money are not among them,
because nobody chooses those.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from itertools import chain, combinations, product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from orpflow.config import ROOT
from orpflow.factors import learned
from orpflow.factors.basis import CarryRule
from orpflow.factors.market import rolling
from orpflow.factors.portfolio import scores
from orpflow.factors.strategies import (
    BOOSTED,
    BTC_ETH,
    COMPOSITE,
    FUNDAMENTAL,
    FUNDAMENTALS,
    HORIZONS,
    TEN_COINS,
    Strategy,
    average,
    blend,
    carry_trade,
    composite,
    linear,
    market_trend,
    own_trend,
    quiet_reversal,
    traded,
)
from orpflow.factors.study import CONFIG, Study

TABLE = ROOT / "reports" / "research" / "factors_trials.parquet"
WORKERS = 4
HOLDS = (3, 7, 14)


@dataclass(frozen=True)
class Trial:
    run: Strategy
    setup: dict = field(default_factory=dict)  # changes of the study it runs in


def feature(name: str, sign: int = 1) -> Callable[[Study], np.ndarray]:
    """One of the 38 ranks that the learned model sees, as a view."""

    def view(s: Study) -> np.ndarray:
        names, x = s.exposures
        return sign * x[..., names.index(name)].astype(float)

    return view


def buying(days: int) -> Callable[[Study], np.ndarray]:
    """Buying over selling by takers over any number of days."""

    def view(s: Study) -> np.ndarray:
        buy, sell = s.m.taker_buy, s.m.volume - s.m.taker_buy
        with np.errstate(divide="ignore", invalid="ignore"):
            daily = np.log(buy / sell)
            usual = rolling(np.where(np.isfinite(daily), daily, np.nan), 30, "std")
            total = np.log(rolling(buy, days, "sum") / rolling(sell, days, "sum"))
        return scores(total / usual, s.member)

    return view


def forecast(
    keep: Callable[[str], bool] | None = None, fundamentals: bool = False, **changes
) -> Callable[[Study], np.ndarray]:
    """The learned model with other settings, other data, or another horizon."""

    def view(s: Study) -> np.ndarray:
        names, x = s.exposures
        if keep:
            x = x[..., [k for k, n in enumerate(names) if keep(n)]]
        if fundamentals:
            more = [s.fundamentals[n].astype(np.float32) for n in FUNDAMENTAL]
            x = np.concatenate([x, np.stack(more, axis=-1)], axis=-1)
        y, days = s.next_week, changes.get("horizon_days")
        if days:
            y = learned.target(s.m, s.member, s.vol, s.beta, days)
        return learned.predict(x, y, s.member, s.m.days, **changes)

    return view


def _starts(*words: str) -> Callable[[str], bool]:
    return lambda name: name.startswith(words)


PRICE = _starts("return", "high", "low", "technical", "volatility", "max", "skew", "beta")


def _trend() -> dict[str, Strategy]:
    days = (7, 14, 28, 56, 84)
    out = {
        f"top {size}, {d} days": own_trend(d, size=size) for size, d in product((10, 30, 100), days)
    }
    out |= {f"top {size}, 7 to 56 days": own_trend(*days[:4], size=size) for size in (10, 30, 100)}
    out["top 30, 7 to 56 days, soft"] = own_trend(*days[:4], soft=True)
    return out | {"market or cash": market_trend}


def _held(views: dict[str, Callable[[Study], np.ndarray]], holds=HOLDS) -> dict[str, Strategy]:
    """Each view, held for each of these numbers of days."""
    return {f"{n}, held {h}": traded(v, h) for (n, v), h in product(views.items(), holds)}


def _momentum() -> dict[str, Strategy]:
    past = {f"return {d}": feature(f"return_{d}") for d in (7, 14, 21, 28, 56, 84)}
    high = {f"high {d}": feature(f"high_{d}") for d in (7, 28, 84)}
    return _held(past | {"technical": feature("technical")}) | _held(high, (7,))


def _flow() -> dict[str, Strategy]:
    perp = {f"perpetual {d}": buying(d) for d in (1, 3, 7, 14, 28, 56)}
    spot = {f"coin {d}": feature(f"spot_flow_{d}") for d in (7, 28)}
    return _held(perp | spot) | _held({"change": feature("flow_change")}, (7,))


def _fundamentals() -> dict[str, Strategy]:
    sets = chain.from_iterable(combinations(FUNDAMENTAL, k) for k in (1, 2, 3))
    return _held({" + ".join(names): average(*names) for names in sets}, (7, 14, 28))


def _learned() -> dict[str, Trial]:
    models = {
        "other seeds": forecast(seeds=(3, 4, 5)),
        "7 leaves": forecast(num_leaves=7),
        "31 leaves": forecast(num_leaves=31),
        "100 rounds": forecast(rounds=100),
        "600 rounds": forecast(rounds=600),
        "target 3 days": forecast(horizon_days=3),
        "target 14 days": forecast(horizon_days=14),
        "last 2 years": forecast(window_days=730),
        "refit every 28 days, one seed": forecast(refit_days=28, seeds=1),
        "without flow": forecast(lambda n: "flow" not in n),
        "without funding": forecast(lambda n: not n.startswith("funding")),
        "without price": forecast(lambda n: not PRICE(n)),
        "price only": forecast(PRICE),
        "with fundamentals": forecast(fundamentals=True),
    }
    out = {"registered": Trial(BOOSTED)} | {n: Trial(traded(v)) for n, v in models.items()}
    out |= {f"held {h}": Trial(traded(lambda s: s.forecast, h)) for h in (1, 3, 14, 28)}
    return out | _setups(BOOSTED)


def _setups(run: Strategy) -> dict[str, Trial]:
    """The same strategy with other rules for the book."""
    return {
        "dollar neutral only": Trial(run, {"beta_neutral": False}),
        "same size for every coin": Trial(run, {"equal_risk": False}),
        "50 contracts": Trial(run, {"size": 50}),
        "200 contracts": Trial(run, {"size": 200}),
        "traded at 00:00": Trial(run, {"exec_hour": 0}),
        "traded at 04:00": Trial(run, {"exec_hour": 4}),
        "traded at 12:00": Trial(run, {"exec_hour": 12}),
    }


def _linear() -> dict[str, Strategy]:
    ridges = {f"38 ranks, penalty {p}": forecast(penalty=p) for p in (0.01, 0.1, 1.0)}
    return _held({"average": composite, "premia": linear}) | _held(ridges, (7,))


def _reversal() -> dict[str, Strategy]:
    lost = {f"return {d}": feature(f"return_{d}", -1) for d in (1, 3, 7, 14)}
    return _held(lost, (1, 3, 7)) | {"quiet day, held 1": traded(quiet_reversal, 1)}


def _low_risk() -> dict[str, Strategy]:
    names = ("volatility_7", "volatility_28", "volatility_84", "max_7", "max_28", "beta")
    return _held({n: feature(n, -1) for n in names}, (7,))


def _carry_trade() -> dict[str, Strategy]:
    out = {
        f"above {enter:.0%}, {slots} coins": carry_trade(CarryRule(enter, enter / 2, slots, 0.5))
        for enter, slots in product((0.10, 0.20, 0.30), (5, 10, 20))
    }
    return out | {"BTC and ETH": BTC_ETH}


def _blends() -> dict[str, Trial]:
    models = {"learned": BOOSTED, "average": COMPOSITE, "premia": traded(linear)}
    trends = {"28 days": own_trend(28), "7 to 56 days": HORIZONS}
    more = {"": (), ", carry": (TEN_COINS,), ", fundamentals": (FUNDAMENTALS,)}
    more[", carry, fundamentals"] = (TEN_COINS, FUNDAMENTALS)
    out = {
        f"{m}, {t}{x}": Trial(blend(models[m], trends[t], *more[x]))
        for m, t, x in product(models, trends, more)
    }
    main = "learned, 7 to 56 days, carry"
    out |= {f"{main}, held {h}": Trial(out[main].run, {"holding_days": h}) for h in (3, 14)}
    return out | {f"{main}, {n}": t for n, t in _setups(out[main].run).items()}


def _single() -> dict[str, Strategy]:
    """Every rank on its own, in both directions: the first thing that was looked at."""
    return {
        f"{'high' if sign > 0 else 'low'} {name}": traded(feature(name, sign))
        for name in learned.NAMES
        for sign in (1, -1)
    }


def _trials(found: dict[str, Strategy | Trial]) -> dict[str, Trial]:
    return {n: t if isinstance(t, Trial) else Trial(t) for n, t in found.items()}


FAMILIES: dict[str, dict[str, Trial]] = {
    "blend": _trials(_blends()),
    "learned": _trials(_learned()),
    "linear": _trials(_linear()),
    "flow": _trials(_flow()),
    "trend": _trials(_trend()),
    "momentum": _trials(_momentum()),
    "fundamentals": _trials(_fundamentals()),
    "funding": _trials(_held({f"funding {d}": feature(f"funding_{d}", -1) for d in (1, 7, 28)})),
    "low risk": _trials(_low_risk()),
    "reversal": _trials(_reversal()),
    "carry trade": _trials(_carry_trade()),
    "single": _trials(_single()),
}

# Which configuration of its family each headline strategy is. The wider universe was a check of the
# primary and drew attention by its holdout, so for it the holdout proves nothing.
REGISTERED = {
    "blend/boosted": ("blend", "learned, 7 to 56 days, carry"),
    "blend/200 contracts": ("blend", "learned, 7 to 56 days, carry, 200 contracts"),
    "model/boosted": ("learned", "registered"),
    "model/walk_forward": ("linear", "premia, held 7"),
    "model/composite": ("linear", "average, held 7"),
    "factor/taker_flow": ("flow", "perpetual 7, held 7"),
    "trend/horizons": ("trend", "top 30, 7 to 56 days"),
    "factor/momentum": ("momentum", "return 21, held 7"),
    "fundamental/composite": ("fundamentals", f"{' + '.join(FUNDAMENTAL)}, held 7"),
    "factor/carry": ("funding", "funding 7, held 7"),
    "carry/ten_coins": ("carry trade", "above 20%, 10 coins"),
    "reversal/week": ("reversal", "return 7, held 7"),
}


NOTICED_LATER = "blend/200 contracts"
# The two versions that new months will decide about, by their names in the configuration.
PUBLISHED = {
    "100 contracts": REGISTERED["blend/boosted"],
    "200 contracts": REGISTERED[NOTICED_LATER],
}


def _begin(last: date) -> None:
    global _study
    _study = Study(last)


def _returns(key: tuple[str, str]) -> np.ndarray:
    """Daily net returns, NaN before the first position."""
    trial = FAMILIES[key[0]][key[1]]
    study = _study.varied(**trial.setup) if trial.setup else _study
    result = trial.run(study)
    net = result.net.copy()
    net[: result.first] = np.nan
    return net


def run(last: date | None = None, families: tuple[str, ...] = tuple(FAMILIES)) -> pa.Table:
    """Daily net returns in basis points, one column per configuration, "family: name"."""
    last = last or date.fromisoformat(CONFIG["sample"]["holdout_last"])
    keys = [(family, name) for family in families for name in FAMILIES[family]]
    # The learned models first: the blends reuse what they fitted.
    queue = sorted(keys, key=lambda k: k[0] != "learned")
    found = {}
    with ProcessPoolExecutor(WORKERS, get_context("spawn"), _begin, (last,)) as pool:
        for i, (key, net) in enumerate(zip(queue, pool.map(_returns, queue), strict=True), 1):
            found[key] = net
            print(f"[{i}/{len(keys)}] {key[0]}: {key[1]}", flush=True)
    days = np.datetime64(last) - np.arange(len(net))[::-1].astype("timedelta64[D]")
    keep = days >= np.datetime64(CONFIG["sample"]["dev"])
    columns = {"day": days[keep]}
    for key in keys:
        columns[": ".join(key)] = np.round(1e4 * found[key][keep], 2).astype(np.float32)
    return pa.table(columns)


def write(path: Path = TABLE) -> None:
    pq.write_table(run(), path, compression="zstd")


def read(path: Path = TABLE) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Days, and for every family the daily net returns of its configurations."""
    t = pq.read_table(path)
    out: dict[str, dict[str, np.ndarray]] = {}
    for c in t.column_names[1:]:
        family, name = c.split(": ", 1)
        out.setdefault(family, {})[name] = t.column(c).to_numpy().astype(float) / 1e4
    return t.column("day").to_numpy(), out
