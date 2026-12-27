# HurdleRate

**Two out-of-sample studies of trading strategies for Binance perpetual futures, after all trading costs. One trades
over seconds, the other over days.**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

A hurdle rate is the minimum return that makes an investment worthwhile. Here a strategy has to beat its trading costs,
the yield of Treasury bills, and the best result that chance alone would produce among all the configurations I tried.
The market is Binance's perpetual futures, which are futures contracts that never expire.

It also has to answer a question that no statistic settles. If a strategy makes money, who is losing it, and why do they
accept that? My answer is [below the results](#who-is-on-the-other-side).

## Results

**Order flow, over seconds.** The imbalance between the sizes at the best bid and ask predicts where the mid-price goes
in the next five seconds. On ten days that played no part in the fitting, the forecast has an information coefficient of
0.13 to 0.16, which is its correlation with the realized return. That is not enough to trade on alone. Crossing the
spread on a strong forecast earns at most 0.4 basis points before fees, and the taker fee is 1.7 to 5. Of 78
combinations of strategy, coin and fee tier, 77 lost money. The forecast does help an order that has to cross the spread
anyway, since choosing the moment saves 0.3 to 0.5 basis points. Posting at the best price without any forecast saves
more, about 2 basis points at base fees. ([Order-flow study](docs/order-flow.md), on 1.21 billion quotes of BTC, ETH and
XRP from October 2023 to March 2024.)

**Factors, over days.** Before I opened the holdout, the data set aside for the final test, I committed to one blend of
three strategies. From July 2024 to November 2026 it returned 11.7% a year after costs, with a Sharpe ratio of 0.99 and
a maximum drawdown of 5.7%. Over the same months Bitcoin fell 5%, and a volume-weighted basket of the traded contracts
lost about half its value. The blend has little exposure to the market (a beta of −0.05), so the benchmark that matters
is Treasury bills. In excess of them it made 7.6% a year, with a 95% interval from −2% to +17%. The interval includes
zero, so the holdout alone does not prove that the blend beats Treasury bills. ([Factor study](docs/factors.md), on a
list drawn up every day from 695 perpetuals, 177 of them since delisted.)

![Cumulative net return of the blend, its three parts and Treasury bills](docs/figures/factors.svg)

<!-- RESULT factor_summary -->
| net return a year | development | holdout | excess [95% CI] | Sharpe | max drawdown |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Blend** | +17.2% | +11.7% | +7.6% [−2, +17] | 0.99 | −5.7% |
| Boosted trees | +34.2% | +17.2% | +13.1% [−9, +35] | 0.85 | −19.7% |
| Time-series trend | +11.8% | +15.8% | +11.7% [−7, +31] | 0.78 | −12.0% |
| Cash and carry | +3.6% | +0.6% | −3.4% [−5, −2] | −3.12 | −1.3% |
| Taker imbalance | +13.5% | +19.8% | +15.7% [−2, +34] | 1.09 | −11.3% |
| Momentum | −8.0% | +3.1% | −1.0% [−17, +15] | −0.08 | −14.2% |
| Fundamentals | +13.0% | +6.3% | +2.2% [−16, +20] | 0.15 | −16.5% |
| Mean reversion | −11.3% | −21.0% | −25.1% [−42, −8] | −1.95 | −79.2% |
<!-- /RESULT -->

The blend puts a third of the capital in each of the three strategies below it. The boosted trees forecast each coin's
return over the next week from 38 inputs, and the portfolio buys the coins with high forecasts and shorts those with low
ones. Time-series trend buys each of the 30 most traded coins after a rise and shorts it after a fall. Cash and carry
buys a coin and shorts its perpetual while funding is high. Funding is the regular payment between long and short
positions that keeps a perpetual close to the price of the coin. Taker imbalance ranks the coins by how much more
takers, the traders who cross the spread, bought than sold over the last week.

Returns are net of fees, spread, price impact and funding. The capital is held constant, so drawdowns are measured on
the sum of daily returns. The development column covers July 2021 to June 2024, the months in which the boosted trees
have a forecast. The last three columns are for the holdout. Excess returns and Sharpe ratios subtract the yield of
Treasury bills on the whole capital. Futures strategies are usually reported without that deduction, because the margin
earns the yield. Without it the blend has a Sharpe ratio of 1.52.

## Who is on the other side

Perpetual futures are a zero-sum game before fees. What one trader makes, another loses, and the exchange charges both.
So if these profits are real, somebody pays for them and has a reason to go on paying, and the strategy does something
for the money that others would rather not do. This is my reading of the 11.7% a year.

| Where the money comes from | Who loses it, and why they accept that | What the strategy is paid for |
|---|---|---|
| **Boosted trees**, 6.0 of the 11.7 points. They follow buying that is spread over weeks. | Market makers who sell into it. They earn the spread, want to be flat again soon and have no view on next week, when the buying usually goes on. On the short side, buyers who still pay high funding after the buying has dried up. | Holding small, volatile coins for a week. Large funds cannot: with 50 million dollars instead of one, the Sharpe ratio of the trees falls from 0.85 to 0.36. |
| **Time-series trend**, 5.3 points. It follows moves that take weeks to run their course. | Small investors who buy while prices are falling, leveraged longs who are sold out by force, and holders who take a profit early. A fallen price looks cheap, a gain feels safer once it is taken, and a liquidation is not a choice. | Patience. It once went 217 days without a new high. It earns when others have to get out: the five worst weeks of the market brought 33 of its 74 points since July 2021. |
| **Cash and carry**, 0.4 points. It collects the price of leverage. | Traders with leveraged long positions, who pay funding every few hours instead of taking a loan. | Taking the other side, with the risk of margin calls. Little of it is left: staying long Bitcoin cost 31% a year in 2021 and 3% in 2026, less than Treasury bills paid. |
| **Queue imbalance**, in the order-flow study. It sees a price change a few seconds early. | Resting orders on the thin side of the book, filled just before the price moves against them. Market makers expect this, and on average the spread and a lower fee pay for it. | Nothing on its own. The move is smaller than the taker fee, which is also why nobody trades it away. |

Binance does not publish accounts, so this is an inference and not a measurement. I checked five things that should
follow from it. Four hold in the data, and one does not ([details](docs/factors.md#who-is-on-the-other-side)). The
closest measurement by others comes from Hyperliquid, an exchange on a public blockchain. From March 2025 to June 2026
the people who traded there by hand lost 1.1 billion dollars on the ten most traded contracts, two thirds of it in fees
and a fifth in forced liquidations, while market makers gained 0.2 billion ([Jia et al.
2026](https://doi.org/10.4230/LIPIcs.AFT.2026.36)).

I expect the first two to stay for a while. Small traders come to these contracts for the leverage, and most of the
contracts are too small for a large fund. The carry trade shows how it can end: the payment fell to what Treasury bills
pay, most likely because more capital now takes the other side.

## How much to trust the blend

- It fails the rule I had set for accepting a strategy. The rule asks for a deflated Sharpe ratio of at least 0.95. This
  is the probability that the strategy is better than the best of about 130 worthless ones would look by luck. The blend
  has 0.73, and the stricter formula of the original paper would give it 0.00 ([why I use a milder
  one](docs/overfitting.md#strategy-by-strategy)). The rule also asks for a probability of backtest overfitting of at
  most 0.20, which is how often the best configuration on half of the days ends up in the lower half on the rest. The
  blend has 0.35. And the 95% interval has to lie above zero.
- I reconstructed the search with 272 configurations and [published their daily
  returns](reports/research/factors_trials.parquet). Corrected for all of them, and with both periods counted, the blend
  beats Treasury bills with a p-value of 0.035. Only 10 of its 33 variants stay below 0.05, so this result depends on
  details of the setup.
- In the holdout, machine learning added nothing over a simple average. Boosted trees made 17.2% a year with a Sharpe
  ratio of 0.85, and equal weights on four groups of factors made 16.9% with 0.96. In development the trees had been far
  ahead, with 34% a year against 1%.
- The contracts are selected without hindsight. Each day has its own list, which includes contracts that have been
  delisted since. On the contracts most traded in November 2026, the boosted trees, fitted again on that list, would
  have shown 30% a year in the holdout instead of 17%. The blend would have shown 13.0% instead of 11.7%, because the
  trend rule does worse on that list.
- Trading costs come from a model, and most of the profit of the trees comes from smaller contracts, where costs are
  hardest to estimate.

The next test uses data from December 2026 on. The rule for approving or rejecting the blend was [committed in
advance](docs/forward-test.md), together with a check of the cost model against live order books. The first decision
will use the data up to the end of May 2027.

In both studies the model and the rules were committed before the holdout was opened. Errors found later were corrected
and the holdout was computed again with the same settings, which moved the blend from 11.3% to 11.7% a year. The notes
list every correction and say what the commit history can and cannot prove.

## What is in the repository

- **A trading engine in Rust** for the order-flow study: features, forecast, orders, risk checks, integer accounting,
  and a simulated exchange with latency and queue position. It takes about 50 ns per market event on one 2.1 GHz core.
- **A live paper-trading service** on the same engine. A test feeds one market to the service and to the backtester and
  requires every fill to be identical.
- **A research pipeline in Python** for the factor study: a point-in-time panel that keeps delisted contracts, a daily
  simulator with its own cost model, and statistical tests for overfitting.
- **More than 300 tests** in Rust and Python, among them property tests for look-ahead, position limits and exact
  accounting.

If you want to read code, start with [`exchange.rs`](crates/core/src/exchange.rs) (how simulated orders are filled),
[`parity.rs`](crates/live/tests/parity.rs) (the live service and the backtester must produce the same fills),
[`simulate.py`](python/orpflow/factors/simulate.py) (how daily target weights are traded and charged for costs) and
[`snooping.py`](python/orpflow/snooping.py) (overfitting statistics that count every configuration tried).

The first version of this project, from December 2025, had a risk engine in OCaml that no order ever reached and three
paper brokers that the backtest did not use. Its code is kept in `legacy/` for reference and is not built. [ADR
001](docs/adr/001-multi-language-architecture.md) explains what went wrong and why there is one engine now.

## Running it

Linux or macOS, Rust 1.89 or later, Python 3.11 or later. The package and its command still use the project's original
name, `orpflow`.

```bash
make setup                   # virtual environment, with the engine built into it
source .venv/bin/activate
make test                    # Rust and Python tests
orpflow report               # rebuilds every table and figure here from the committed results
make run                     # live paper trading, http://localhost:8000
```

`orpflow report` takes less than a minute, needs no download, and leaves `git diff` empty (another version of Matplotlib
may redraw the figures slightly). The service uses public market data, needs no API key and cannot send a real order.
Its features need ten minutes of data before the first order.

<details>
<summary>Repeating the studies from the raw data</summary>

```bash
# Order flow: downloads 14 GB, keeps 6
orpflow ingest
orpflow study --split dev
orpflow study --split holdout --again

# Factors: keeps 2 GB, about two hours
orpflow panel
orpflow fundamentals
orpflow factors --split dev
orpflow factors --split holdout --again
orpflow trials               # the 272 configurations
orpflow evidence             # placebos, cross-validation, delays, costs, account sizes
orpflow bias                 # survivorship and selection bias
orpflow attribution          # forecast quality, sides, concentration, cost of leverage
```

The holdout commands refuse to run twice. `--again` repeats the published computation with the frozen settings.
Fundamentals will differ a little, because their free sources revise old values.

</details>

## Documentation

| | |
|---|---|
| [Order-flow study](docs/order-flow.md) | Signal, stand-alone strategies, execution, sensitivity to latency and queue position |
| [Factor study](docs/factors.md) | Data, strategies, results, attribution, costs, risk, limitations |
| [Overfitting and selection bias](docs/overfitting.md) | Multiple testing, placebos, cross-validation, survivorship bias |
| [Forward test](docs/forward-test.md) | The rule for new data, the cost measurement, a test on another exchange |
| [Architecture](docs/architecture.md) | The engine step by step, the simulated exchange, what the tests check |
| [Running the live service](docs/deployment.md) | Settings, HTTP API, deployment |

## Disclaimer

For research and education. The results come from simulation and may not carry over to live trading or to future
returns. This is not financial advice, and the project is not affiliated with Binance.

## License

[Apache License 2.0](LICENSE)
