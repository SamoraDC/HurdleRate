"""Where the results of the registered strategies come from.

A description and not a search: nothing is chosen here, and no trial is added. First computed on
26 and 27 December 2026, after the holdout had been opened.

* **Forecast.** Rank IC of the boosted trees against the return of the following week, and that
  return by fifth of the forecast, both net of the market.
* **Sides.** What long and short positions earned net of the market, before trading costs.
* **Contracts.** How much of the profit of the blend comes from its best contracts and days.
* **Parts.** What each third of the blend adds, split into price, funding and trading costs.
* **Coins.** What Bitcoin and Ether did over the same days, because the market basket of the study
  is a rebalanced average that nobody held.
* **The other side.** What long positions paid in funding, year by year, and whether the coins that
  takers buy in one week are the ones that they buy in the next.
"""

from __future__ import annotations

from datetime import date

import numpy as np
from scipy.stats import rankdata

from orpflow.factors import signals
from orpflow.factors.market import YEAR
from orpflow.factors.portfolio import scores
from orpflow.factors.premia import holding_return
from orpflow.factors.simulate import Book
from orpflow.factors.strategies import STRATEGIES
from orpflow.factors.study import CONFIG, Result, Study
from orpflow.factors.suite import period

LEAST = 30  # contracts that a day needs for a correlation
SPLIT = ("model/boosted", "trend/horizons")
PRIMARY = "blend/boosted"
PARTS = {"model/boosted": (0,), "trend/horizons": (1,), "carry/ten_coins": (2, 3)}  # its books
COINS = ("BTCUSDT", "ETHUSDT")
FIRST_WHOLE_YEAR = 2021  # development starts in October 2020


def rank_ic(forecast: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    """Spearman correlation across contracts, one value a day, NaN where too few are known."""
    out = np.full(len(forecast), np.nan)
    for d in range(len(forecast)):
        both = np.isfinite(forecast[d]) & np.isfinite(outcome[d])
        if both.sum() >= LEAST:
            pair = rankdata(forecast[d, both]), rankdata(outcome[d, both])
            out[d] = np.corrcoef(*pair)[0, 1]
    return out


def by_fifth(rank: np.ndarray, outcome: np.ndarray) -> list[float]:
    """Mean outcome in each fifth of the forecast, lowest first. ``rank`` runs from -1 to 1."""
    fifth = np.clip(np.floor((np.nan_to_num(rank) + 1) / 2 * 5), 0, 4)
    known = np.isfinite(rank) & np.isfinite(outcome)
    known &= known.sum(axis=1, keepdims=True) >= LEAST
    out = []
    for k in range(5):
        cell = known & (fifth == k)
        n = cell.sum(axis=1)
        total = np.where(cell, outcome, 0.0).sum(axis=1)
        out.append(round(float((total[n > 0] / n[n > 0]).mean()), 5))
    return out


def by_side(book: Book, earned: np.ndarray, member: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """[day, side] result of long and short positions net of the market, before trading costs.

    ``earned[d]`` is what a position chosen at the end of day d makes in its first day. The market
    is the mean over the universe, and each position is charged its beta times that.
    """
    one = np.nan_to_num(earned)
    n = member.sum(axis=1)
    market = np.divide(np.where(member, one, 0.0).sum(axis=1), n, out=np.zeros(len(n)), where=n > 0)
    held = np.vstack([book.holdings[1:], np.zeros((1, one.shape[1]))])
    apart = held * (one - np.nan_to_num(beta, nan=1.0) * market[:, None])
    return np.column_stack(
        [np.where(side, apart, 0.0).sum(axis=1) for side in (held > 0, held < 0)]
    )


def concentration(by_contract: np.ndarray, holdings: np.ndarray, count: int = 10) -> dict:
    """How much of a profit hangs on a few contracts and a few days."""
    each, daily = by_contract.sum(axis=0), by_contract.sum(axis=1)
    each, total = np.sort(each[each != 0])[::-1], each.sum()
    return {
        "contracts": len(each),
        "with_profit": round(float((each > 0).mean()), 4),
        "best_contracts": round(float(each[:count].sum() / total), 4),
        "worst_contracts": round(float(each[-count:].sum() / total), 4),
        "best_days": round(float(np.sort(daily)[::-1][:count].sum() / total), 4),
        "largest_position": round(float(np.abs(holdings).max()), 4),
    }


def sources(result: Result, use: np.ndarray) -> dict[str, float]:
    """Yearly return on the days ``use``, split into price, funding and trading costs."""
    mean = {
        k: float(result.part(k)[use].mean()) * YEAR
        for k in ("price", "funding", "fees", "spread", "impact")
    }
    costs = mean["fees"] + mean["spread"] + mean["impact"]
    out = {"price": mean["price"], "funding": mean["funding"], "costs": -costs}
    return {k: round(v, 4) for k, v in (out | {"net": sum(out.values())}).items()}


def change(close: np.ndarray, first: int, last: int) -> float:
    """Price change from the close before day ``first`` to the close of day ``last``."""
    return round(float(close[last] / close[first - 1] - 1), 4)


def paid_by_longs(funding: np.ndarray, member: np.ndarray, days: np.ndarray, coin: int) -> dict:
    """What a long position paid in funding in each calendar year, as a yearly rate.

    For one coin and for the median contract of the universe, and the share of contracts and days
    on which longs were the ones who paid.
    """
    years = days.astype("datetime64[Y]").astype(int) + 1970
    inside = np.where(member, funding, np.nan)
    out = {}
    for y in range(FIRST_WHOLE_YEAR, int(years[-1]) + 1):
        use = years == y
        known = inside[use][np.isfinite(inside[use])]
        out[str(y)] = {
            "coin": round(float(np.nanmean(funding[use, coin])) * YEAR, 4),
            "median": round(float(np.nanmedian(inside[use], axis=1).mean()) * YEAR, 4),
            "longs_pay": round(float((known > 0).mean()), 4),
        }
    return out


def goes_on(signal: np.ndarray, member: np.ndarray, days: int = 7) -> np.ndarray:
    """Rank correlation of a signal with itself ``days`` later, one value for each day."""
    later = np.full_like(signal, np.nan)
    later[:-days] = signal[days:]
    return rank_ic(np.where(member, signal, np.nan), later)


def evaluate(last: date | None = None) -> dict:
    s = Study(last or date.fromisoformat(CONFIG["sample"]["holdout_last"]))
    days, m = s.m.days, s.m
    rank = scores(s.forecast, s.member)
    after = s.next_week * s.vol * np.sqrt(CONFIG["learned"]["horizon_days"] / YEAR)
    ic, earned = rank_ic(rank, s.next_week), holding_return(m)
    whole = STRATEGIES[PRIMARY](s)
    assert len(whole.books) == sum(map(len, PARTS.values()))
    by_contract = np.sum([b.by_contract for b in whole.books], axis=0)
    holdings = np.sum([b.holdings for b in whole.books], axis=0)
    sides = {n: by_side(STRATEGIES[n](s).books[0], earned, s.member, s.beta) for n in SPLIT}
    bought = goes_on(signals.taker_flow(m), s.member)
    bitcoin = list(m.names).index(COINS[0])
    out: dict = {
        "last": str(days[-1]),
        "funding": paid_by_longs(m.funding, s.member, days, bitcoin),
    }
    for split in ("dev", "holdout"):
        first, end = (np.datetime64(d) for d in period(split))
        # The model begins later than development does, and so does everything that uses it.
        use = (days >= max(first, days[whole.first])) & (days <= end)
        # A position chosen on day d has its first result on day d + 2.
        chosen = np.roll(use, -2)
        start, stop = np.flatnonzero((days >= first) & (days <= end))[[0, -1]]
        out[split] = {
            "rank_ic": [round(float(x), 4) for x in ic[use & np.isfinite(ic)]],
            "fifths": by_fifth(rank[use], after[use]),
            "sides": {
                n: [round(float(v) * YEAR, 4) for v in x[chosen].mean(axis=0)]
                for n, x in sides.items()
            },
            "blend": concentration(by_contract[use], holdings[use]),
            "parts": {
                n: sources(Result(tuple(whole.books[k] for k in books)), use)
                for n, books in PARTS.items()
            }
            | {PRIMARY: sources(whole, use)},
            "coins": {n: change(m.close[:, list(m.names).index(n)], start, stop) for n in COINS},
            "buying_goes_on": round(float(np.nanmean(bought[start : stop + 1])), 3),
        }
    return out
