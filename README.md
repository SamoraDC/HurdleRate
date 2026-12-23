# ORPFlow

**Order-flow research platform for Binance perpetual futures: tick data, honest backtests and
live paper trading on one Rust engine.**

[![CI](https://github.com/SamoraDC/ORPFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/SamoraDC/ORPFlow/actions/workflows/ci.yml)
[![Health check](https://github.com/SamoraDC/ORPFlow/actions/workflows/health-check.yml/badge.svg)](https://github.com/SamoraDC/ORPFlow/actions/workflows/health-check.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

The best bid and ask of a liquid future change hundreds of times per second. ORPFlow measures
how much those changes say about the next price move, and what that is worth after latency,
queues and fees.

**What it found**, on 1.21 billion quotes of BTC, ETH and XRP:

1. **The queue forecasts the next seconds.** When more is waiting to buy than to sell at the
   best prices, the price tends to rise. This holds on days that were never used to build the
   model. Twelve further measures of order flow add almost nothing.
2. **Trading on that alone did not pay.** Of 78 combinations of strategy, symbol and fee tier, 77
   lost money, and the last cannot be told from zero.
3. **It has a use: timing.** An order that must cross the spread saves 0.3 to 0.5 bps by crossing
   when the forecast says so instead of at once. That takes a reaction within 100 ms; at one
   second little is left.
4. **Resting in the queue saves more**, about 2 bps at the lowest fee tier. That is the lower
   maker fee at work and not the forecast, which did not improve on it.

## Results

Cost of executing 10,000 USD within a minute, compared with crossing the spread on arrival.
Positive is money saved, in basis points, with 95 % intervals over the ten holdout days.

<!-- RESULT execution -->
| Saving per order, bps, holdout | BTCUSDT | ETHUSDT | XRPUSDT |
| --- | ---: | ---: | ---: |
| Timed by the forecast | +0.46 [+0.37, +0.56] | +0.33 [+0.24, +0.41] | +0.50 [+0.39, +0.61] |
| Timed by its opposite | −0.30 [−0.35, −0.25] | −0.29 [−0.34, −0.23] | −0.39 [−0.48, −0.30] |
| Passive, base fees | +1.91 [+1.85, +1.97] | +1.83 [+1.76, +1.91] | +2.15 [+1.81, +2.48] |
| Passive, top VIP fees | +0.64 [+0.58, +0.71] | +0.56 [+0.50, +0.62] | +0.97 [+0.79, +1.16] |
| Passive, before fees | −1.01 [−1.11, −0.91] | −1.10 [−1.18, −1.02] | −0.56 [−0.71, −0.41] |
| Passive, crossing early on the forecast, base fees | +1.71 [+1.60, +1.81] | +1.59 [+1.50, +1.68] | +1.61 [+1.50, +1.71] |
| Passive, stepping back on the forecast, base fees | +1.84 [+1.76, +1.92] | +1.77 [+1.64, +1.90] | +1.79 [+1.18, +2.39] |
<!-- /RESULT -->

![Saving per order against crossing on arrival](docs/figures/execution.svg)

Timing changes only the price paid, so it saves the same at every fee tier. Resting changes the
fee. Before fees it costs more than crossing, because a resting order is filled most easily when
the price is about to move against it.

The forecast of the next five seconds: its correlation with what then happened (IC), next to
the same for the plain queue imbalance, and how much of the forecast move came true (slope, 1
is perfect).

<!-- RESULT signal -->
| IC | dev | holdout | holdout, by day | holdout, queue alone | slope, holdout |
| --- | ---: | ---: | ---: | ---: | ---: |
| BTCUSDT | 0.179 | 0.160 [0.08, 0.24] | 0.04 to 0.26 | 0.158 | 1.02 |
| ETHUSDT | 0.161 | 0.130 [0.06, 0.20] | 0.04 to 0.25 | 0.131 | 0.95 |
| XRPUSDT | 0.160 | 0.154 [0.08, 0.23] | 0.02 to 0.27 | 0.148 | 1.07 |
<!-- /RESULT -->

Why it is not a strategy by itself: what crossing on the forecast earns per unit traded, before
fees, next to the fee (bps, holdout).

<!-- RESULT edge -->
|  | best threshold | gross edge | taker fee, top VIP | taker fee, base |
| --- | ---: | ---: | ---: | ---: |
| BTCUSDT | cross at 0.6 bps | +0.38 | 1.7 | 5.0 |
| ETHUSDT | cross at 0.6 bps | +0.29 | 1.7 | 5.0 |
| XRPUSDT | cross at 0.6 bps | −0.44 | 1.7 | 5.0 |
<!-- /RESULT -->

A first look at 2.7 hours of live data in December 2026, almost three years after the last day
the model was fitted on, agrees with these numbers. That is one afternoon and no proof; the live
service below collects the real test.

The [research note](docs/strategies.md) has the method, the tests against luck and overfitting,
how the results depend on latency and queue assumptions, and the limits.

<!-- METRICS_START -->
## Live Performance

Paper trading, no real money. The table is filled in once the service has run for a day.
<!-- METRICS_END -->

## Quick start

Needs Rust 1.97 and Python 3.11 or later.

```bash
make setup   # virtual environment, with the engine built into it
make test    # Rust and Python tests
make run     # live paper trading, http://localhost:8000/status
```

The service uses public market data. It needs no API key and cannot place a real order.

To repeat the research (the ticks take 6 GB on disk):

```bash
make data                                              # download and verify the ticks
make study                                             # development days
.venv/bin/orpflow study --split holdout --again        # holdout, with the frozen model
.venv/bin/orpflow report                               # tables and figures in the documents
```

## How it is built

```
 Binance archive ──► python/orpflow ──► studies, statistics, this page
                          │
                      crates/py
                          │
                      crates/core    features · forecast · strategy · orders · risk
                          │          simulated exchange · ledger · cost analysis
                      crates/live
                          │
 Binance WebSockets ──► orpflow-live ──► HTTP API, SQLite
```

- **One engine.** The backtester and the live service run the same code. A test sends the same
  market through both and requires identical orders.
- **Pessimistic fills.** Latency, a place at the back of the queue, and displayed size that can
  be used only once.
- **Exact accounting.** Integer arithmetic. Equity closes to the last digit after any sequence
  of fills.
- **Risk in process.** Position, size, price, rate and drawdown limits, a kill switch that
  survives restarts, and a weekly pause for Shabbat.

| Document | Content |
|---|---|
| [Research note](docs/strategies.md) | Data, signal, evaluation, results, limits |
| [Architecture](docs/architecture.md) | The engine step by step, the simulated exchange, what the tests guarantee |
| [Deployment](docs/deployment.md) | Running it locally and on Render, settings, HTTP API |
| [ADR 001](docs/adr/001-multi-language-architecture.md), [ADR 002](docs/adr/002-paper-trading-only.md) | Why Rust and Python only, why paper trading only |

`legacy/` holds the previous version of the project. Nothing uses it.

## Disclaimer

For research and education. Results come from simulation and say nothing certain about real
trading or the future. Not financial advice. Not affiliated with Binance.

## License

[Apache License 2.0](LICENSE)
