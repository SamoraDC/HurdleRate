# Research note: what order flow is worth

**Question.** Quotes and trades arrive hundreds of times per second. How much do they say
about the next price move, and is that worth anything after latency, queues and fees?

**Answer.** They say something real and small, and nearly all of it is in the size waiting at
the best bid and ask. The expected move is a fraction of a basis point, while crossing the
spread costs 1.7 to 5 bps in fees, so no strategy built on the forecast alone made money. The
forecast does help an order that has to cross the spread anyway: it says when.

The tables of results are written by `orpflow report` from `reports/research/*.json`.

## Data

Every change of the best bid and ask, and every trade, of the BTCUSDT, ETHUSDT and XRPUSDT
perpetuals, from Binance's [public archive](https://data.binance.vision). The sample is 31
days, every sixth day from 1 October 2023 to 29 March 2024, which visits all weekdays and
leaves no room for picking days by hand. Binance stopped publishing the quote files at the
end of March 2024. In total 1.21 billion quotes.

Archives are checked against their published hashes. Quotes are put back into update order,
because on some days half of the file is not. Prints that do not lie on the price grid
(liquidations) are dropped and counted.

The first 21 days are for development. The last 10 are the holdout.

## Signal

Four kinds of information, each odd under swapping bid and ask, so that buying and selling
are treated alike:

| Feature | Meaning | Memory |
|---|---|---|
| Queue imbalance | Bid size against ask size at the touch | none |
| Order flow imbalance | Size added to and removed from both sides of the touch [1] | 0.5, 2, 10, 60 s |
| Trade flow | Aggressive buying minus selling, relative to usual volume | 0.5, 2, 10, 60 s |
| Momentum | Mid price against its own average, relative to volatility | 0.5, 2, 10, 60 s |

The forecast is a ridge regression on these 13 numbers, without intercept, of the mid-price
return over the 5 seconds that begin 100 ms after the features are observed. A development
day is predicted by a model fitted on earlier days only; the holdout by one frozen model per
symbol (`config/alpha/`).

The information coefficient (IC) is the correlation between forecast and outcome, one value
per day. The slope says how much of the forecast comes true: 1 means that a forecast of
0.3 bps is followed by 0.3 bps on average. Next to the model stands its simplest rival, the
queue imbalance as it is, with nothing fitted.

<!-- RESULT signal -->
| IC | dev | holdout | holdout, by day | holdout, queue alone | slope, holdout |
| --- | ---: | ---: | ---: | ---: | ---: |
| BTCUSDT | 0.179 | 0.160 [0.08, 0.24] | 0.04 to 0.26 | 0.158 | 1.02 |
| ETHUSDT | 0.161 | 0.130 [0.06, 0.20] | 0.04 to 0.25 | 0.131 | 0.95 |
| XRPUSDT | 0.160 | 0.154 [0.08, 0.23] | 0.02 to 0.27 | 0.148 | 1.07 |
<!-- /RESULT -->

![Forecast quality by horizon and latency, and calibration](figures/signal.svg)

**The forecast is the queue.** On the holdout the other twelve features change nothing that can
be told from zero. On the development days they add 0.003 to 0.008. On their own, all twelve
together reach less than two thirds of its IC, and the best of them, order flow, is the same
queue seen through its changes:

<!-- RESULT ablation -->
| IC, dev | all 13 | queue only | order flow only | momentum only | trade flow only | without queue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BTCUSDT | 0.179 | 0.176 | 0.110 | 0.069 | 0.042 | 0.112 |
| ETHUSDT | 0.161 | 0.158 | 0.099 | 0.057 | 0.027 | 0.102 |
| XRPUSDT | 0.160 | 0.152 | 0.073 | 0.031 | 0.023 | 0.092 |
<!-- /RESULT -->

**It is better in quiet markets.** From the calmest to the wildest holdout day the size of the
forecast changes by a factor of 1.3 to 1.5, and the size of the moves by a factor of 5 to 8. The
rank correlation between IC and volatility across days is between −0.92 and −0.96. The three
symbols have good and bad days together, so they are not three independent confirmations.

## Why it is not a strategy

The aggressive strategy crosses the spread when the forecast is strong and holds while it
lasts. Its profit per unit traded, before fees, against the fee it would have to pay (bps,
holdout, best threshold for each symbol). For XRP the spread alone costs more than the forecast
is worth:

<!-- RESULT edge -->
|  | best threshold | gross edge | taker fee, top VIP | taker fee, base |
| --- | ---: | ---: | ---: | ---: |
| BTCUSDT | cross at 0.6 bps | +0.38 | 1.7 | 5.0 |
| ETHUSDT | cross at 0.6 bps | +0.29 | 1.7 | 5.0 |
| XRPUSDT | cross at 0.6 bps | −0.44 | 1.7 | 5.0 |
<!-- /RESULT -->

Market making earns the spread instead of paying it, and is hit when the price is about to
move against it. Five quoting widths were tried, each with and without the forecast.

That makes 13 configurations, or 78 cases with three symbols and two fee tiers. On the holdout
77 of them lost money, and one made 17 USD a day with an interval from −459 to +493.

To be promoted, a configuration has to clear three hurdles. Trying 13 and keeping the best
produces a good-looking result by luck, so its Sharpe ratio on the development days is compared
with the best that luck alone would give (deflated Sharpe ratio, DSR ≥ 0.95 [2]). The choice has
to hold up on days it was not made on (probability of backtest overfitting, PBO ≤ 0.2 [3]). And
the holdout has to make money, with a 95 % interval above zero.

<!-- RESULT gate -->
|  | best on dev | Sharpe, dev | DSR | PBO | holdout, USD per day | verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BTCUSDT, base fees | quote 8 bps away, with forecast | −3.9 | 0.00 | 0.00 | −301 [−989, +386] | rejected |
| ETHUSDT, base fees | quote 8 bps away, with forecast | −1.7 | 0.02 | 0.00 | −594 [−1,505, +316] | rejected |
| XRPUSDT, base fees | quote 8 bps away | −8.7 | 0.00 | 0.00 | −1,446 [−3,746, +854] | rejected |
| BTCUSDT, top VIP fees | quote 8 bps away, with forecast | −0.5 | 0.03 | 0.00 | +17 [−459, +493] | rejected |
| ETHUSDT, top VIP fees | quote 4 bps away, with forecast | 5.9 | 0.30 | 0.00 | −490 [−1,326, +345] | rejected |
| XRPUSDT, top VIP fees | quote 8 bps away, with forecast | −3.6 | 0.00 | 0.00 | −567 [−1,616, +482] | rejected |
<!-- /RESULT -->

The PBO is zero because the ranking is the same everywhere: what trades least loses least.

## What it is good for

Somebody has to buy or sell 10,000 USD within a minute. The reference is to cross the spread
at once. The alternatives:

- **Timed:** wait, and cross when the forecast says that the price is about to move away by
  at least 0.4 bps. Always pays the taker fee.
- **Passive:** rest at the best price and wait to be hit. Ignores the forecast.

Both cross in the last six seconds if they are not done. Orders to buy and to sell alternate
every minute, about 1,430 a day per symbol. Costs are measured from the mid price at arrival.
What is not done in time is charged at the price of crossing then. The reference has the same
latency and is given the best price for its whole size, even when less was displayed. Positive
numbers are money saved.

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

![Saving per order against crossing on arrival](figures/execution.svg)

- **The forecast helps an order that must cross.** It changes only the moment, so the saving is
  the same at every fee tier. Doing the opposite of what it says costs money. It is an average:
  only 33 to 40 % of the orders end up better than by crossing at once, but together they
  gain more than the others lose.
- **Resting saves more, through the fee.** Before fees it loses: a resting order is filled most
  easily when the price is about to move through it. The lower maker fee pays for that and more.
- **The forecast does not improve on resting.** Giving up the queue early because of the
  forecast, or stepping back from it, did worse than simply waiting at base fees, and no better
  at the top tier.

### What the results depend on

The saving from timing fades with latency, and at one second little is left. 100 ms is an
assumption, not a measurement of any particular connection:

<!-- RESULT latency -->
| Timed by the forecast, holdout | BTCUSDT | ETHUSDT | XRPUSDT |
| --- | ---: | ---: | ---: |
| 100 ms | +0.46 [+0.37, +0.56] | +0.33 [+0.24, +0.41] | +0.50 [+0.39, +0.61] |
| 250 ms | +0.37 [+0.27, +0.46] | +0.22 [+0.09, +0.34] | +0.39 [+0.25, +0.52] |
| 500 ms | +0.28 [+0.17, +0.40] | +0.13 [−0.00, +0.27] | +0.29 [+0.12, +0.45] |
| 1000 ms | +0.18 [+0.07, +0.30] | +0.08 [−0.03, +0.19] | +0.17 [−0.01, +0.34] |
<!-- /RESULT -->

The saving from resting depends on what happens in the queue, which the data does not show.
Mean saving in bps under three assumptions:

<!-- RESULT queue -->
| Queue ahead of a passive order | BTC, base | ETH, base | XRP, base | BTC, top VIP | ETH, top VIP | XRP, top VIP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Never clears: filled only when the price goes through ours | +1.68 | +1.68 | +2.01 | +0.44 | +0.42 | +0.85 |
| Cancellations behind us (used everywhere else) | +1.91 | +1.83 | +2.15 | +0.64 | +0.56 | +0.97 |
| Cancellations spread evenly | +2.20 | +2.04 | +2.47 | +0.90 | +0.74 | +1.25 |
<!-- /RESULT -->

## A first look at the present

On 23 December 2026, almost three years after the last day it was fitted on, the frozen model
went through 2.7 hours of quotes and trades recorded from Binance's live streams, in the same
engine:

| | IC | slope | timed by the forecast | passive, base fees |
|---|---:|---:|---:|---:|
| BTCUSDT | 0.150 | 0.98 | +0.48 | +2.09 |
| ETHUSDT | 0.151 | 1.03 | +0.51 | +2.24 |

That looks like the holdout. It is also only one afternoon, with 138 orders per symbol and
policy, and no interval over days can be given. The live service collects the real test.

## How the evaluation was kept honest

- **Order of decisions.** Model, parameters and four hypotheses (`config/study.toml`) were
  written down from the development days and committed before the holdout was evaluated. The
  forecast works, timing pays, and resting pays at base fees: these hold for every symbol. The
  fourth said that no standalone configuration makes money, which is true but for the 17 USD a
  day above. Everything else shown for the holdout is description.
- **One correction afterwards.** A later review of the code found defects in the simulated
  exchange, mainly that size displayed at the best price could be used again at every update. The holdout was computed again with the corrected engine and the same model, parameters
  and hypotheses. These savings moved by at most 0.02 bps: timing from 0.47, 0.34 and 0.52 to 0.46,
  0.33 and 0.50, resting at base fees from 1.92, 1.84 and 2.15 to 1.91, 1.83 and 2.15. The first
  results are in commit `75d0db2`.
- **One day, one number.** Forecasts one second apart overlap and are not independent
  observations. Intervals are over days, and are widened when neighbouring days resemble each
  other [4].
- **Pessimistic fills.** Where the data does not say, the simulation takes the unfavourable
  reading. See [the simulated exchange](architecture.md#the-simulated-exchange).

## Limits

- Best bid and ask only. What lies behind them, and hidden orders, cannot be seen.
- Our orders do not move the simulated market. That is acceptable for 10,000 USD here and
  would not be for a million.
- Ten holdout days in one two-month stretch that ends in March 2024. The live service exists to
  find out whether the results still hold.
- Trades are published as sums over up to 100 ms, stamped with the first of them, so trade flow
  is known slightly early. Trade flow carries almost none of the forecast.
- Funding payments are ignored. Positions last a minute, funding is exchanged every few hours.
- The top tier (0 / 1.7 bps) is the highest VIP level in
  [Binance's schedule](https://www.binance.com/en/fee/futureFee). Few accounts reach it.

## Tried and dropped, on development days

- Scaling the forecast by current volatility. The edge does not grow with volatility.
- Gradient-boosted trees. IC higher by 0.005 to 0.02, at the price of a model that nobody can
  read and a slower engine.
- Features of the other symbols. IC higher by 0.005 to 0.012.

## References

1. R. Cont, A. Kukanov, S. Stoikov (2014). *The Price Impact of Order Book Events.* Journal of
   Financial Econometrics 12(1).
2. D. H. Bailey, M. López de Prado (2014). *The Deflated Sharpe Ratio.* Journal of Portfolio
   Management 40(5).
3. D. H. Bailey, J. Borwein, M. López de Prado, Q. J. Zhu (2017). *The Probability of Backtest
   Overfitting.* Journal of Computational Finance 20(4).
4. W. K. Newey, K. D. West (1987). *A Simple, Positive Semi-definite, Heteroskedasticity and
   Autocorrelation Consistent Covariance Matrix.* Econometrica 55(3).

---

# Second study: factors, held for days

**Question.** The strategies above trade for seconds, and fees take more than the forecast is
worth. A position held for a week pays the same fees once a week. Does any of the usual slower
ideas make money after all costs: factor models, momentum and trend, mean reversion,
fundamentals, the carry trade?

## Data and rules

Every perpetual against USDT that Binance has listed since 2020, from the same archive: hourly
bars, every funding payment, and the matching spot pairs. Delisted contracts are included up to
their last trade, or LUNA and FTT would be missing. Shares, commodities, stablecoins and indices
are left out.

| | |
|---|---|
| Universe | Each day the 100 most traded contracts of the last 30 days, with 30 days of history and at least 5 million dollars a day |
| Timing | A signal uses prices up to 00:00 UTC. Orders fill at the average price of the hour from 01:00 to 02:00 |
| Long and short books | Equal dollars and no market exposure, smaller positions in more volatile coins, a seventh renewed each day, scaled to 15% volatility a year |
| Costs | Taker fee of 5 bps (10 on spot), half the spread, price impact, and funding as it was paid. A contract that ends is closed at its last price |
| Capital | One million dollars, constant. Sharpe ratios are above Treasury bills |

Spread and impact depend on the contract and the day. They were calibrated on 322 days of
quotes from 2023 and 2024 and on live order books, and carry a surcharge for the years before
2023, for which there are no books (`config/factors.toml`).

Development ends on 30 June 2024. The holdout is July 2024 to November 2026.

## What was tested

Definitions and signs come from published work whose data end before the holdout.

| Idea | Expected to earn more | Source |
|---|---|---|
| Momentum | Coins that rose over three weeks | [5] |
| | Coins close to their four-week high | [6] |
| | Coins with strong technical indicators | [7] |
| Carry | Coins whose funding is low | [8] |
| Low risk | Coins with calm hourly returns; without an extreme day | [9], [10] |
| Order flow | Coins that takers bought more than usual this week | [11] |
| Fundamentals | High fees for the market value; growing fees; few new coins | [12] |
| Mean reversion | The losers of the week; of the day, if volume was quiet | [13] |
| Trend | Each coin long after rising and short after falling; the market or cash | [14], [15] |
| Carry trade | Owning the coin and selling its perpetual while funding is high | [16] |

Three ways of combining the seven price factors: their plain average; a linear model that
estimates each day what every factor has earned so far; and boosted trees that forecast the next
week from the ranks of 38 quantities, among them all of the above. The trees are fitted again
every quarter on the past only.

## What was decided before the holdout

- The plain factors, both trend rules, the carry trades and a first blend were committed before
  any of them was run (`c900014`).
- The boosted trees, the trend over four horizons and the fundamentals came later, after about
  130 configurations on development data. The **primary** strategy was then named: a third of the
  capital each in the boosted trees, the trend over four horizons, and the carry trade in ten
  coins. It uses nothing but Binance data.
- That choice was made knowing the development results. The blend registered first has a Sharpe
  ratio below 1 over the same three years. So only the holdout says whether the primary is real.
- The promotion rule is the one of the first study, now applied to the return above Treasury
  bills. The primary misses two of its three conditions before the holdout is opened. Its
  development result does not beat 130 tries by a wide enough margin (DSR 0.70, 0.95 needed),
  and the best strategy of one half of the days is too often a poor one in the other half (PBO
  0.40, at most 0.20 allowed). So the rule cannot promote it, whatever the holdout shows. The
  holdout is still worth opening, because it measures what is left of the profit today.
- Two checks were made first. A second implementation, written from the description alone by
  someone who had not seen the code, gives the same results: the daily returns of trend, order
  flow, trees and carry trade correlate 1.00, 1.00, 0.98 and 0.92 with ours. It also found that
  rounding noise ranked coins with the same funding apart, which was corrected. An audit looked
  for information from the future and for errors in prices, costs and accounting, and found none.
  Both were done by AI agents, not by outside experts.
- Average funding of BTC, ETH and DOGE in the holdout years was seen while checking the data. The
  carry trade is therefore not a blind test.
