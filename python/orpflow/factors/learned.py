"""A factor model that learns how the exposures work together.

Boosted trees predict each contract's return over the next week from the ranks of 38 exposures.
A linear model gives every exposure one premium. Trees can also learn that a rise means one
thing when buyers pushed it and another when they did not.

The model is fitted again every quarter on all earlier days. A day enters the fit only after its
week is over, so no fit has seen any part of what it predicts.
"""

from __future__ import annotations

from datetime import date

import lightgbm as lgb
import numpy as np

from orpflow.config import load_toml
from orpflow.factors.market import YEAR, Market, rolling
from orpflow.factors.portfolio import scores
from orpflow.factors.premia import holding_return
from orpflow.factors.signals import lagged, near_high, technical


def _imbalance(m: Market, days: int, usual: np.ndarray) -> np.ndarray:
    """Buying over selling by takers over ``days``, in units of the usual daily variation."""
    buy, sell = rolling(m.taker_buy, days, "sum"), rolling(m.volume - m.taker_buy, days, "sum")
    return np.log(buy / sell) / usual


def _usual_imbalance(m: Market) -> np.ndarray:
    daily = np.log(m.taker_buy / (m.volume - m.taker_buy))
    return rolling(np.where(np.isfinite(daily), daily, np.nan), 30, "std")


@np.errstate(divide="ignore", invalid="ignore")
def features(
    m: Market, spot: Market, member: np.ndarray, beta: np.ndarray
) -> dict[str, np.ndarray]:
    """Ranks in [-1, 1] within the universe. All of them are known at the end of the day."""
    r, x = m.returns, {}
    for d in (1, 3, 7, 14, 21, 28, 56, 84):
        x[f"return_{d}"] = m.close / lagged(m.close, d) - 1
    for d in (7, 28, 84):
        x[f"high_{d}"] = near_high(m, d)
        x[f"volatility_{d}"] = rolling(m.rv, d, "mean", least=min(d, 25))
    x["low_28"] = np.log(m.close / rolling(m.low, 28, "min"))
    x["technical"] = technical(m, member)
    x["max_7"], x["max_28"] = rolling(r, 7, "max"), rolling(r, 28, "max")
    z = (r - rolling(r, 28, "mean")) / rolling(r, 28, "std")
    x["skew_28"] = rolling(z**3, 28, "mean", least=20)

    for d in (1, 7, 28):
        x[f"funding_{d}"] = rolling(m.funding, d, "mean")
    x["funding_change"] = x["funding_7"] - x["funding_28"]

    usual = _usual_imbalance(m)
    for d in (1, 3, 7, 28):
        x[f"flow_{d}"] = _imbalance(m, d, usual)
    x["flow_change"] = x["flow_7"] - x["flow_28"]
    usual = _usual_imbalance(spot)
    for d in (7, 28):
        x[f"spot_flow_{d}"] = _imbalance(spot, d, usual)
    x["spot_share"] = np.log(rolling(spot.volume, 28, "sum") / rolling(m.volume, 28, "sum"))

    volume, size = np.log(m.volume), np.log(m.volume / m.trades)
    x["volume"] = rolling(volume, 28, "mean")
    x["volume_1"] = volume - lagged(x["volume"], 1)
    x["volume_7"] = rolling(volume, 7, "mean") - x["volume"]
    x["illiquidity"] = np.log(rolling(np.abs(r) / m.volume, 28, "mean"))
    x["trade_size"] = rolling(size, 7, "mean") - rolling(size, 28, "mean")
    x["beta"], x["age"] = beta, np.log(m.listed)
    return {name: scores(v, member) for name, v in x.items()}


def target(
    m: Market, member: np.ndarray, vol: np.ndarray, beta: np.ndarray, days: int
) -> np.ndarray:
    """Return over ``days`` from the next execution on, per unit of risk and net of the market.

    Known ``days + 1`` days later. A contract that ends on the way counts as cash afterwards.
    Extreme values are cut at three standard deviations.
    """
    one = holding_return(m)
    later = [np.concatenate([one[k:], np.full((k, one.shape[1]), np.nan)]) for k in range(days)]
    total = np.sum([np.nan_to_num(x) for x in later], axis=0)
    total[~(np.isfinite(one) & member)] = np.nan
    total[len(total) - days - 1 :] = np.nan
    risk = vol * np.sqrt(days / YEAR)
    out = np.full_like(total, np.nan)
    for d in range(len(total)):
        use = np.isfinite(total[d]) & np.isfinite(beta[d]) & np.isfinite(risk[d])
        if use.sum() < 20:
            continue
        s = risk[d, use]
        x, y = np.stack([1 / s, beta[d, use] / s], axis=1), total[d, use] / s
        out[d, use] = np.clip(y - x @ np.linalg.lstsq(x, y, rcond=None)[0], -3, 3)
    return out


def predict(x: np.ndarray, y: np.ndarray, member: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Forecasts of ``y`` from [day, contract, feature] ``x``, each from a fit on the past."""
    cfg = load_toml("factors.toml")["learned"]
    # One thread each, because the study fits several models at once. The forecasts are the
    # same with any number of threads.
    fixed = {"objective": "regression", "deterministic": True, "force_row_wise": True}
    params = cfg["trees"] | fixed | {"verbose": -1, "num_threads": 1}
    x = np.nan_to_num(x)
    out = np.full(y.shape, np.nan)
    begin, start = (
        int(np.searchsorted(days, np.datetime64(date.fromisoformat(cfg[k]))))
        for k in ("first_fit_day", "first_forecast")
    )
    for t in range(start, len(days), cfg["refit_days"]):
        past = slice(begin, t - cfg["horizon_days"])  # the target of the day before is complete
        use = np.isfinite(y[past]) & member[past]
        data, ahead = lgb.Dataset(x[past][use], y[past][use]), slice(t, t + cfg["refit_days"])
        now = member[ahead]
        votes = [
            lgb.train(params | {"seed": seed}, data, cfg["rounds"]).predict(x[ahead][now])
            for seed in range(cfg["seeds"])
        ]
        out[ahead][now] = np.mean(votes, axis=0)
    return out
