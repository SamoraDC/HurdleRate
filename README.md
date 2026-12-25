# HurdleRate

**Research platform for Binance perpetual futures: what can be known about the next price move,
and what is left of it after every cost.**

A hurdle rate is the least that an investment has to earn before it counts. Here the hurdle is every
cost, luck, and the yield of Treasury bills.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Two studies ask the same question at different speeds. Both keep a holdout that was opened once,
after the decisions had been committed.

| | Order flow | Factors |
|---|---|---|
| Position held for | seconds | days |
| Data | 1.21 billion quotes of BTC, ETH and XRP | 695 contracts from 2020 to 2026, among them 177 that are gone |
| Answer | Forecasts the next move, but fees take more than that is worth | A blend made money after costs in the holdout. Promising, not proven |

## Factors, held for days

Long and short books in up to 100 perpetuals, traded once a day, after fees, spread, price impact
and funding. The development ends in June 2024. The holdout is July 2024 to November 2026.

<!-- RESULT factor_summary -->
| net a year, after all costs | dev | holdout | holdout above bills [95%] | worst fall |
| --- | ---: | ---: | ---: | ---: |
| **Blend: learned model, trends, carry trade** | +17.2% | +11.7% | +7.6% [−2, +17] | −5.7% |
| Factor model, learned (boosted trees) | +34.2% | +17.2% | +13.1% [−9, +35] | −19.7% |
| Factor model, plain average | +14.0% | +16.9% | +12.9% [−5, +31] | −12.4% |
| Buying pressure by takers | +21.0% | +19.8% | +15.7% [−2, +34] | −11.3% |
| Trend of each coin, 7 to 56 days | +19.1% | +15.8% | +11.7% [−7, +31] | −12.0% |
| Momentum, three weeks | +3.3% | +3.1% | −1.0% [−17, +15] | −14.2% |
| Fundamentals, average of three factors | +10.0% | +6.3% | +2.2% [−16, +20] | −16.5% |
| Carry trade, ten coins | +9.2% | +0.6% | −3.4% [−5, −2] | −1.3% |
| Mean reversion, one week | −16.8% | −21.0% | −25.1% [−42, −8] | −79.2% |
| Holding the market | +46.5% | −8.5% | −12.6% [−91, +66] | −86.2% |
<!-- /RESULT -->

![Sum of net returns of the blend and its three parts](docs/figures/factors.svg)

1. **The blend is the best candidate so far, and no more than that.** It made money in each of
   the five half-years of the holdout, over which the market fell. Above Treasury bills its 95%
   interval still includes zero, and it was chosen after many tries, so the promotion rule rejects it.
2. **Buying pressure is the steadiest signal.** Coins that takers keep buying go on rising for
   days, with the same result in both periods. The trades of another exchange
   [show it as well](docs/strategies.md#one-look-at-another-exchange).
3. **Momentum and mean reversion fail for the same reason.** A rise with buyers behind it tends to
   go on, a rise without them tends to be given back. Each of the two bets on one case only.
4. **The carry trade has stopped paying.** Funding fell below the yield of Treasury bills.
5. **Fundamentals add little.** Cheap coins do no better. Coins that issue little new supply may.

The profit sits in the smaller coins, where costs are hardest to know.

### How much of it is luck?

The blend was chosen after many tries. So the whole search was put together again, 272
configurations over all six years, and every strategy was judged against all of them.

<!-- RESULT factor_trust -->
|  | PBO | DSR | chance that the best of all worthless trials looks this good | holdout, a year on $100,000 (largest fall) |
| --- | ---: | ---: | ---: | ---: |
| Blend | 0.08 | 0.64 | 0.035 | +$12,109 (−$5,570) |
| Blend, 200 contracts † | 0.08 | 0.74 | 0.028 (development) | +$19,777 (−$4,234) |
| Learned model | 0.32 | 0.73 | 0.036 | +$18,357 (−$19,403) |
| Buying pressure | 0.42 | 0.29 | 0.157 | +$20,969 (−$10,884) |
| Trends | 0.50 | 0.20 | 0.465 | +$16,084 (−$11,888) |
| Fundamentals | 0.56 | 0.03 | 1.000 | +$6,953 (−$16,032) |
| Momentum | 0.65 | 0.00 | 1.000 | +$3,703 (−$14,006) |
<!-- /RESULT -->

- **PBO** is the probability that the settings are overfitted, **DSR** the deflated Sharpe ratio, for
  which 0.95 would be enough. The third number needs no assumption about how alike the trials are.
- The question of the third number is whether a strategy beats Treasury bills. The blend and the learned
  model pass the usual line of 5%, but only just: with settings that are as sensible, such as another hour
  of the day, the blend gets 2% to 14%. No other strategy comes near.
- That they earn anything at all is more certain. By that easier question buying pressure passes too, with
  0.034.
- † The same blend on 200 contracts has the best numbers, but it was noticed through the holdout, which
  therefore proves nothing for it. It is named for the months to come.
- Contracts are chosen each day from what was listed and traded by then, and 177 of the 695 are gone
  today. On the list of today the learned model would have seemed to make 30% a year in the holdout
  instead of 17%. The [research note](docs/strategies.md#which-contracts-and-when) has the other mistakes
  of this kind and what they would have been worth.

`orpflow follow` judges the named strategies on every new month, with nothing running in between. When
they count as approved or rejected was [written down](docs/strategies.md#when-it-is-decided) before the
first of these months was looked at.

## Order flow, held for seconds

The best bid and ask of a liquid future change hundreds of times per second.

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

Cost of executing 10,000 USD within a minute, compared with crossing the spread on arrival.
Positive is money saved, in basis points, with 95% intervals over the ten holdout days.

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

A first look at 2.7 hours of live data in December 2026, almost three years after the last day the
model was fitted on, agrees with these numbers. That is one afternoon and no proof.

The [research note](docs/strategies.md) has the method of both studies, the tests against luck and
overfitting, what the results depend on, and the limits.

<!-- METRICS_START -->
## Live Performance

Paper trading, no real money. The service is not deployed at the moment, so there is nothing to
show yet.
<!-- METRICS_END -->

## Quick start

Needs Rust 1.97 and Python 3.11 or later.

```bash
make setup   # virtual environment, with the engine built into it
make test    # Rust and Python tests
make run     # live paper trading, http://localhost:8000/status
```

The service uses public market data. It needs no API key and cannot place a real order. The package and
its command still carry the project's first name, `orpflow`.

To repeat the order-flow study (6 GB on disk):

```bash
make data                                              # download and verify the ticks
make study                                             # development days
.venv/bin/orpflow study --split holdout --again        # holdout, with the frozen model
```

To repeat the factor study (2 GB, about two hours, half of them for the last three lines):

```bash
.venv/bin/orpflow panel                                # bars and funding of every contract
.venv/bin/orpflow fundamentals                         # supply and fees of the coins
.venv/bin/orpflow factors --split dev
.venv/bin/orpflow factors --split holdout --again
.venv/bin/orpflow trials                               # all 272 configurations of the search
.venv/bin/orpflow evidence                             # attempts to break the result
.venv/bin/orpflow bias                                 # the usual mistakes, made on purpose
```

`orpflow report` then writes the tables and figures of these pages.

## How it is built

```
 Binance archive ──► python/orpflow ──► studies, statistics, this page
                          │
                      crates/py      (order flow only: factors are daily and stay in Python)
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
| [Research note](docs/strategies.md) | Both studies: data, method, results, limits |
| [Architecture](docs/architecture.md) | The engine step by step, the simulated exchange, what the tests guarantee |
| [Deployment](docs/deployment.md) | Running it locally and on Render, settings, HTTP API |
| [ADR 001](docs/adr/001-multi-language-architecture.md), [ADR 002](docs/adr/002-paper-trading-only.md) | Why Rust and Python only, why paper trading only |

`legacy/` holds the previous version of the project. Nothing uses it.

## Disclaimer

For research and education. Results come from simulation and say nothing certain about real
trading or the future. Not financial advice. Not affiliated with Binance.

## License

[Apache License 2.0](LICENSE)
