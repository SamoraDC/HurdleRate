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
- **Commit ids.** On 25 December 2026 the whole history was written again so that every commit
  names the same author. Files (apart from the ids they cite), order and dates are those of the
  original commits. The ids cited in this note and in the code are from that day, later than the
  results, so by themselves they do not prove when something was written.
- **One correction afterwards.** A later review of the code found defects in the simulated
  exchange, mainly that size displayed at the best price could be used again at every update. The
  holdout was computed again with the corrected engine and the same model, parameters and hypotheses.
  These savings moved by at most 0.02 bps: timing from 0.47, 0.34 and 0.52 to 0.46,
  0.33 and 0.50, resting at base fees from 1.92, 1.84 and 2.15 to 1.91, 1.83 and 2.15. The first
  results are in commit `75d0db2`.
- **One day, one number.** Forecasts one second apart overlap and are not independent
  observations. Intervals are over days, and are widened when neighbouring days resemble each
  other [4].
- **Pessimistic fills.** Where the data does not say, the simulation takes the unfavourable
  reading. See [the simulated exchange](architecture.md#the-simulated-exchange).

## Limits

- Three contracts, picked in 2026 among the most traded and before any result was seen. All three
  survived. Nothing here says that the forecast works as well for smaller coins, or that it would have
  for coins that are gone.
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

**Answer.** Some of them did, in both periods, and none beyond doubt. A blend of a learned factor
model, trends and a carry trade made 12% a year after costs in the 29 months of the holdout, with
a worst fall of 6%, while the market lost money. Above Treasury bills that is 8% a year, with a 95%
interval from −2% to +17%. That is a reason to keep watching it on new data, not a reason to
invest. Momentum by itself was worth little, mean reversion lost, and the carry trade has stopped
paying.

## Data and rules

Every perpetual against USDT that Binance has listed since 2020, from the same archive: hourly
bars, every funding payment, and the matching spot pairs. Delisted contracts are included up to
their last trade, or LUNA and FTT would be missing: 177 of the 695 are gone by now. Shares,
commodities, stablecoins and indices are left out.

| | |
|---|---|
| Universe | Each day the 100 most traded contracts of the last 30 days, with 30 days of history and at least 5 million dollars a day |
| Timing | A signal uses prices up to 00:00 UTC. Orders fill at the average price of the hour from 01:00 to 02:00 |
| Long and short books | Equal dollars and no market exposure, smaller positions in more volatile coins, a seventh renewed each day, scaled to 15% volatility a year |
| Costs | Taker fee of 5 bps (10 on spot), half the spread, price impact, and funding as it was paid. A contract that ends is closed at the average price of the index over its last half hour, as Binance does it |
| Capital | One million dollars, constant. Sharpe ratios are above Treasury bills |

Spread and impact depend on the contract and the day. The spread was calibrated on quotes of 173
contracts on 14 days of 2023 and 2024 and checked on live quotes of 354, the impact on live order
books. The years before 2023, for which there are no books, carry a surcharge
(`config/factors.toml`).

Development ends on 30 June 2024. The holdout is July 2024 to November 2026.

## What was tested

Definitions and signs come from published work whose data end before the holdout.

| Idea | Expected to earn more | Source |
|---|---|---|
| Momentum | Coins that rose over three weeks | [5] |
| | Coins close to their four-week high | [6] |
| | Coins with strong technical indicators | [7], questioned in [8] |
| Carry | Coins whose funding is low | [9] |
| Low risk | Coins with calm hourly returns; without an extreme day | [10], [11] |
| Buying pressure | Coins that takers bought more than they sold this week | [12] |
| Fundamentals | High fees for the market value; growing fees; few new coins | [13] |
| Mean reversion | The losers of the week; of the day, if volume was quiet | [14] |
| Trend | Each coin long after rising and short after falling; the market or cash | [15], [16] |
| Carry trade | Owning the coin and selling its perpetual while funding is high | [17] |

Three ways of combining the seven price factors: their plain average; a linear model that
estimates each day what every factor has earned so far; and boosted trees that forecast the next
week from the ranks of 38 quantities, among them all seven. The trees are fitted again every
quarter on the past only.

## What was decided before the holdout

- The plain factors, both trend rules, the carry trades and a first blend were committed before
  any of them was run (`c900014`).
- The boosted trees, the trend over four horizons and the fundamentals were added while looking at
  development results, about 130 configurations in all. The **primary** strategy was then named: a
  third of the capital each in the boosted trees, the trend over four horizons, and the carry
  trade in ten coins. It uses nothing but Binance data.
- That choice was made knowing the development results. The blend registered first has a Sharpe
  ratio below 1 over the same three years. So only the holdout says whether the primary is real.
- The promotion rule is the one of the first study, now applied to the return above Treasury
  bills. The primary misses two of its three conditions before the holdout is opened. Its
  development result does not beat 130 tries by a wide enough margin (DSR 0.70, 0.95 needed),
  and the best strategy of one half of the days is too often a poor one in the other half (PBO
  0.40, at most 0.20 allowed). So the rule cannot promote it, whatever the holdout shows. The
  holdout is still worth opening, because it measures what is left of the profit today. These were the
  values then. The two corrections below changed them a little, to those [in the
  table](#does-it-pass).
- Two checks were made first. A second implementation, written from the description alone by
  someone who had not seen the code, gives the same results: the daily returns of trend, order
  flow, trees and carry trade correlate 1.00, 1.00, 0.98 and 0.92 with ours. It also found that
  rounding noise ranked coins with the same funding apart, which was corrected. An audit looked
  for information from the future and for errors in prices, costs and accounting, and found none.
  Both were done by AI agents, not by outside experts.
- Average funding of BTC, ETH and DOGE in the holdout years was seen while checking the data. The
  carry trade is therefore not a blind test.
- One correction came afterwards. A sudden loss in the hedged carry trade showed that the
  simulation could sell a contract without being able to buy enough of the coin. Both legs now
  trade together, in the size that the thinner market allows, and everything was computed again
  with nothing else changed. In the holdout the primary moved from 11.3% to 11.7% a year, and
  above Treasury bills from 7.2% [−2.5, 17.0] to 7.6% [−2.1, 17.3]. In development it lost 0.1
  points. The first results are in commit `fe095f5`.
- A second correction followed from a check of the delisted contracts against sources outside the
  archive (see [which contracts, and when](#which-contracts-and-when)). One contract had ended
  three weeks early, and all of them are now settled at the average of the index, as the exchange
  does it, instead of at the last trade. In the holdout the primary lost 0.03 points a year and the
  learned model 0.4. In development they gained 0.5 and 1.5: the trees react to a small change in
  their data as they do to other random seeds. The results before it are in commit `cec6b2d`.

## Results

Net means after every cost. The Sharpe ratios and the interval are above Treasury bills.

<!-- RESULT factors -->
|  | dev, net | Sharpe | holdout, net | above bills [95%] | Sharpe | worst fall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Combinations* |  |  |  |  |  |  |
| **Blend: learned model, trends, carry trade** | +17.2% | 1.86 | +11.7% | +7.6% [−2, +17] | 0.99 | −5.7% |
| Blend with fundamentals as a fourth part | +16.4% | 1.99 | +10.5% | +6.4% [−2, +15] | 0.95 | −4.6% |
| Blend with the plain factor average instead | +15.1% | 1.64 | +9.8% | +5.8% [−4, +15] | 0.78 | −6.7% |
| Factor model, learned (boosted trees) | +34.2% | 2.01 | +17.2% | +13.1% [−9, +35] | 0.85 | −19.7% |
| Factor model, linear premia | +10.5% | 0.50 | +23.0% | +19.0% [+1, +37] | 1.37 | −11.3% |
| Factor model, plain average | +14.0% | 0.77 | +16.9% | +12.9% [−5, +31] | 0.96 | −12.4% |
| *Momentum and trend* |  |  |  |  |  |  |
| Momentum, three weeks | +3.3% | 0.05 | +3.1% | −1.0% [−17, +15] | −0.08 | −14.2% |
| Distance to the four-week high | +3.3% | 0.05 | +9.1% | +5.0% [−11, +21] | 0.40 | −15.7% |
| Technical trend indicators | +8.0% | 0.37 | +15.1% | +11.0% [−6, +28] | 0.84 | −16.2% |
| Market or cash, by its trend | +39.6% | 0.99 | +11.8% | +7.7% [−26, +42] | 0.31 | −21.2% |
| Trend of each coin, 28 days | +20.4% | 1.18 | +10.9% | +6.8% [−13, +26] | 0.45 | −15.1% |
| Trend of each coin, 7 to 56 days | +19.1% | 1.05 | +15.8% | +11.7% [−7, +31] | 0.78 | −12.0% |
| *Other factors* |  |  |  |  |  |  |
| Low funding | +10.1% | 0.48 | +20.3% | +16.3% [−1, +34] | 1.18 | −20.3% |
| Low volatility | −8.7% | −0.76 | +0.5% | −3.6% [−22, +14] | −0.26 | −28.2% |
| No extreme day | −14.1% | −1.15 | −25.3% | −29.4% [−47, −12] | −2.08 | −63.1% |
| Buying pressure by takers | +21.0% | 1.20 | +19.8% | +15.7% [−2, +34] | 1.09 | −11.3% |
| *Fundamentals* |  |  |  |  |  |  |
| Fundamentals, average of three factors | +10.0% | 0.51 | +6.3% | +2.2% [−16, +20] | 0.15 | −16.5% |
| Value: fees to market cap | −11.6% | −0.98 | +1.6% | −2.4% [−21, +17] | −0.16 | −25.1% |
| Growth of fees | +8.0% | 0.19 | −2.9% | −7.0% [−25, +11] | −0.49 | −31.4% |
| Few new coins issued | +9.8% | 0.49 | +9.9% | +5.9% [−12, +24] | 0.41 | −19.1% |
| *Mean reversion* |  |  |  |  |  |  |
| Mean reversion, one week | −16.8% | −1.30 | −21.0% | −25.1% [−42, −8] | −1.95 | −79.2% |
| Mean reversion, one day, quiet volume | −56.4% | −4.66 | −32.2% | −36.2% [−50, −22] | −3.43 | −78.6% |
| *Carry trade* |  |  |  |  |  |  |
| Carry trade, BTC and ETH | +10.5% | 5.30 | +1.3% | −2.7% [−3, −2] | −5.37 | −0.5% |
| Carry trade, ten coins | +9.2% | 4.02 | +0.6% | −3.4% [−5, −2] | −3.12 | −1.3% |
| *For comparison* |  |  |  |  |  |  |
| Holding the market | +46.5% | 0.58 | −8.5% | −12.6% [−91, +66] | −0.20 | −86.2% |
<!-- /RESULT -->

![Sum of net returns of the blend and its three parts](figures/factors.svg)

- **Factor models.** All three ways of combining the factors made money in both periods. The
  learned one was far ahead in development and no longer is: in the holdout the plain average and
  the linear model did as well or better. The linear model is the only one of 24 strategies whose
  interval lies above zero, and among 24 one such case is about what chance would give.
- **Buying pressure** is the steadiest single signal, with the same result in both periods.
  Coins that takers keep buying go on rising for days.
- **Momentum and trend.** Ranking coins by their past return is worth little. Following each
  coin's own trend, long and short, was worth more in both periods.
- **Mean reversion** loses in every form. On development days last week's winners did fall behind
  more often than not, but the few that went on rising cost more than the others brought in.
  The one-day version has a small edge before costs at best and trades far too much.
- **Carry trade.** It paid about 10% a year in development. In the holdout funding was so low that
  Treasury bills paid more.
- **Fundamentals.** Being cheap against the fees that users pay did not help, and growing fees
  did not repeat. Coins that issue little new supply did better in both periods, by too little to
  exclude luck.

### Does it pass?

<!-- RESULT factor_gate -->
|  | Sharpe, dev | DSR | PBO | holdout above bills [95%] | verdict |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Blend: learned model, trends, carry trade** | 1.86 | 0.73 | 0.35 | +7.6% [−2, +17] | rejected |
| Factor model, learned (boosted trees) | 2.01 | 0.81 | 0.35 | +13.1% [−9, +35] | rejected |
| Blend with fundamentals as a fourth part | 1.99 | 0.80 | 0.35 | +6.4% [−2, +15] | rejected |
| Fundamentals, average of three factors | 0.51 | 0.05 | 0.35 | +2.2% [−16, +20] | rejected |
<!-- /RESULT -->

No. The two conditions on development data were known to fail before the holdout was opened. The
third fails as well: above Treasury bills the interval of the primary includes zero. The PBO of this
table compares all 24 strategies with each other. [Further down](#how-much-of-this-is-the-search) it is
measured for the whole search and for the settings of each idea.

### Year by year

Net return a year, and in brackets the Sharpe ratio above Treasury bills.

<!-- RESULT factor_years -->
|  | Blend: learned model, trends, carry trade | Factor model, learned (boosted trees) | Trend of each coin, 7 to 56 days | Carry trade, ten coins | Factor model, plain average |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2020 |  |  | +47.4% (2.6) | +11.6% (9.1) | +99.4% (5.4) |
| 2021 | +18.5% (2.5) | +37.8% (2.3) | +28.2% (1.9) | +24.6% (9.3) | +28.3% (2.0) |
| 2022 | +20.0% (2.5) | +45.8% (2.9) | +12.6% (0.7) | −0.2% (−11.5) | −2.7% (−0.3) |
| 2023 | +17.5% (1.7) | +33.9% (1.8) | +14.8% (0.6) | +1.8% (−5.0) | +4.4% (−0.0) |
| 2024, first half | +9.6% (0.5) | +7.9% (0.2) | +8.3% (0.2) | +10.9% (4.2) | −4.7% (−0.8) |
| 2024, second half | +5.8% (0.1) | −3.2% (−0.5) | +15.0% (0.7) | +3.7% (−0.6) | +35.6% (2.0) |
| 2025 | +13.4% (1.3) | +32.2% (1.9) | +6.9% (0.2) | +0.2% (−3.3) | +28.6% (1.9) |
| 2026 | +12.9% (1.1) | +12.0% (0.5) | +26.1% (1.5) | −0.5% (−10.3) | −6.1% (−0.8) |
<!-- /RESULT -->

No part is steady. The blend made 17% to 20% a year until the end of 2023 and 6% to 13% since. The
plain average of the factors was worth nothing from 2022 to the middle of 2024, between two good
stretches, and nothing again in 2026. The first two years look best almost everywhere, so any
backtest that starts in 2020 flatters its idea.

### What the learned model does

Mean rank of the coins that the model likes best and least, a fifth of the universe each.

<!-- RESULT factor_leanings -->
| mean rank, −1 to +1 | bought, dev | sold, dev | bought, holdout | sold, holdout |
| --- | ---: | ---: | ---: | ---: |
| Funding, last week | −0.19 | +0.20 | −0.11 | +0.16 |
| Buying pressure on the perpetual, four weeks | +0.23 | −0.17 | +0.29 | −0.14 |
| Buying pressure on the coin, four weeks | +0.20 | −0.18 | +0.18 | −0.15 |
| Return, four weeks | +0.19 | −0.06 | +0.18 | −0.10 |
| Return, one week | +0.09 | +0.07 | +0.11 | −0.00 |
| Volatility, four weeks | +0.07 | +0.01 | +0.12 | +0.10 |
<!-- /RESULT -->

It buys coins that takers have been buying for weeks and whose funding is low, and sells coins
where buyers of the perpetual pay a lot although the buying has dried up. What it can do and a
single factor cannot is shown by the coins' return over the next week beyond the market:

<!-- RESULT factor_rises -->
| return last week | low buying, dev | middle buying, dev | high buying, dev | low buying, holdout | middle buying, holdout | high buying, holdout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| low | −0.19% | +0.21% | −0.01% | −0.60% | −0.57% | −0.83% |
| middle | −0.54% | +0.03% | +0.13% | −0.23% | −0.20% | +0.29% |
| high | −0.93% | −0.23% | +0.52% | −0.19% | +0.23% | +0.94% |
<!-- /RESULT -->

In both periods a rise with buyers behind it went on, and a rise without them was given back in
part. Momentum bets on the first and mean reversion on the second, so each of them averages the two
cases away.

### Where the money comes from and where it goes

<!-- RESULT factor_costs -->
| holdout, a year | price | funding | fees | spread | impact | net | traded a day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blend: learned model, trends, carry trade | +13.0% | +1.4% | −1.7% | −0.5% | −0.6% | +11.7% | 9% |
| Factor model, learned (boosted trees) | +21.0% | +2.3% | −3.4% | −1.1% | −1.7% | +17.2% | 18% |
| Trend of each coin, 7 to 56 days | +17.1% | +0.9% | −1.5% | −0.3% | −0.4% | +15.8% | 8% |
| Carry trade, ten coins | +1.0% | +1.0% | −0.2% | −0.1% | −1.0% | +0.6% | 1% |
<!-- /RESULT -->

The learned model by the size of the contract:

<!-- RESULT factor_sizes -->
| net, a year, by place in the volume ranking | dev | holdout |
| --- | ---: | ---: |
| 1 to 20 | +8.1% | +3.3% |
| 21 to 50 | +5.8% | +2.3% |
| 51 to 100 | +22.5% | +12.5% |
<!-- /RESULT -->

### What it depends on

Each line changes one choice. None of them was a candidate.

<!-- RESULT factor_variants -->
| Sharpe ratio | blend, dev | blend, holdout | learned model, dev | learned model, holdout |
| --- | ---: | ---: | ---: | ---: |
| registered | 1.86 | 0.99 | 2.01 | 0.85 |
| costs doubled | 1.32 | 0.62 | 1.40 | 0.45 |
| costs tripled | 0.78 | 0.26 | 0.78 | 0.05 |
| no costs | 2.40 | 1.35 | 2.62 | 1.25 |
| 100 thousand dollars | 1.95 | 1.04 | 2.14 | 0.93 |
| 10 million dollars | 1.61 | 0.82 | 1.51 | 0.61 |
| 50 million dollars | 1.08 | 0.58 | 0.83 | 0.36 |
| held 1 day | 1.15 | 0.07 | 0.66 | −0.41 |
| held 3 days | 1.76 | 0.50 | 1.71 | 0.55 |
| held 14 days | 1.32 | 1.13 | 1.62 | 0.78 |
| held 28 days | 0.98 | 0.69 | 1.32 | 0.60 |
| dollar neutral only | 1.82 | 0.97 | 2.00 | 0.85 |
| same size for every coin | 1.69 | 0.96 | 1.73 | 0.78 |
| traded at 00:00 | 1.95 | 1.02 | 2.09 | 0.91 |
| traded at 04:00 | 1.66 | 0.99 | 1.77 | 0.87 |
| traded at 12:00 | 1.40 | 1.09 | 1.48 | 0.89 |
| 50 contracts | 1.45 | 0.08 | 1.42 | −0.49 |
| 200 contracts | 2.02 | 1.95 | 2.19 | 2.07 |
<!-- /RESULT -->

The result survives doubled costs, another hour of the day, other weights and a slower book. It
does not survive a smaller universe: with the 50 most traded contracts almost nothing is left in
the holdout, while with 200 the blend is better in both periods. The profit sits in the smaller
coins, where costs are hardest to know. That the wider universe did well is a lead for the next
test and not a result of this one, because it was one of 17 checks.

## How much of this is the search?

**Question.** The primary strategy was chosen among about 130 configurations. Would the best of so
many worthless ones have looked as good? And did the choice of contracts flatter it?

**Answer.** The blend and the learned model pass the strictest test we could think of, but only just: if
none of 272 configurations beat Treasury bills, the best of them would still look this good about four
times in a hundred. Settings that are just as sensible would make that two to fourteen times for the
blend. That the two earn anything at all is much more certain. Buying pressure probably earns something
as well, but whether it beats Treasury bills cannot be told from luck, and with trends it is less certain
still. Momentum, mean reversion and fundamentals have nothing to show. The contracts were chosen without
hindsight, and that matters: on the list of today the learned model would have seemed to make 30% a year
in the holdout instead of 17%.

How to judge was committed before the first of these numbers was computed (`04dda33`, `d39c56c`), and
by then the holdout had been opened. Some things came later: the bias test, dearer trading, what the
market explains, and the row for 200 contracts. An audit by an AI agent that was asked to break this
section found no information from the future, but it found the cross-validation judged over an easier
period, a PBO over fewer days than it said, and several sentences that said too much. Another agent then
computed the statistics, the risk figures, the accounts and the machine below again with its own code. Its
numbers agree with these tables. It found a wrong label, on the Sharpe ratios of the single years, and more
sentences that said too much. All of that is corrected here.

### The search, repeated

`orpflow trials` puts the search together again, with the settings next to it that could as well have
been chosen, over all six years: 272 configurations in twelve families. Their daily returns are in
`reports/research/factors_trials.parquet`. Four fundamentals are missing, because their data were not
kept: revenue, value locked and its growth, and size. The best of them had a Sharpe ratio of 1.0 in
development, which is not near the top.

<!-- RESULT factor_search -->
| the whole search |  |
| --- | ---: |
| Configurations | 272 |
| By chance as good as this many independent ones | 62 |
| PBO, July 2021 to June 2024, 1095 days | 0.24 |
| PBO, July 2021 to November 2026, 1978 days | 0.07 |
| The two if they begin up to 17 months later | 0.11 to 0.58; 0.01 to 0.11 |
| The two without the blends and learned models | 0.42; 0.48 |
| The best of one half of all days loses on the other half | 0.07 |
| The same without the blends and learned models | 0.55 |
| Its Sharpe ratio where it was picked, and on the other half | 2.24, 1.80 |
| Rank correlation of Sharpe ratios, development with holdout | 0.61 |
| The same among blends and learned models only | −0.15 |
| Holdout Sharpe ratio of the 20 with about 2 in development | 1.00 |
<!-- /RESULT -->

PBO is the probability of backtest overfitting [3]. The days are cut into 16 blocks, the best
configuration of one half is picked, and it counts as overfitted if it does no better than the median
on the other days. The later the days begin, the less is left of development and the more its value
moves. That it is low for the whole search is owed to the blends and learned models, which beat the rest
in almost any half of the days. Among the other ideas the past is no guide: the best pick is overfitted in
almost half of the cases, and loses against Treasury bills in more than half.

Ideas that did badly before June 2024 went on doing badly, and that is most of the correlation between
the two periods. Among the blends and learned models there is none: which of the good ones was best was
luck. The 20 with a Sharpe ratio of about 2 in development, all of them blends or learned models, had 1.0
later. Half of it was gone.

### Strategy by strategy

<!-- RESULT factor_confidence -->
|  | settings tried | PBO | picked one loses | Sharpe, dev | DSR | DSR, effective | Sharpe, holdout | p, dev | p, holdout | p, all days | p, against zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blend | 33 | 0.08 | 0.00 | 1.86 | 0.64 | 0.81 | 0.99 | 0.057 | 0.065 | 0.035 | < 0.001 |
| Blend, 200 contracts † | 33 | 0.08 | 0.00 | 2.02 | 0.74 | 0.88 | 1.95 | 0.028 |  |  |  |
| Learned model | 26 | 0.32 | 0.00 | 2.01 | 0.73 | 0.87 | 0.85 | 0.028 | 0.118 | 0.036 | 0.005 |
| Linear model | 9 | 0.80 | 0.59 | 0.50 | 0.03 | 0.08 | 1.37 | 1.000 | 0.015 | 0.797 | 0.388 |
| Plain average | 9 | 0.80 | 0.59 | 0.77 | 0.08 | 0.19 | 0.96 | 0.993 | 0.094 | 0.877 | 0.527 |
| Buying pressure | 25 | 0.42 | 0.04 | 1.20 | 0.29 | 0.49 | 1.09 | 0.488 | 0.040 | 0.157 | 0.034 |
| Trends | 20 | 0.50 | 0.14 | 1.05 | 0.20 | 0.37 | 0.78 | 0.687 | 0.111 | 0.465 | 0.157 |
| Fundamentals | 21 | 0.56 | 0.22 | 0.51 | 0.03 | 0.09 | 0.15 | 1.000 | 0.401 | 1.000 | 0.969 |
| Momentum | 24 | 0.65 | 0.52 | 0.05 | 0.00 | 0.01 | −0.08 | 1.000 | 0.557 | 1.000 | 1.000 |
| Low funding | 9 | 0.88 | 0.27 | 0.48 | 0.03 | 0.08 | 1.18 | 1.000 | 0.035 | 0.919 | 0.586 |
| Carry trade | 10 | 0.00 | 0.02 | 4.02 | 1.00 | 1.00 | −3.12 | 0.596 | 1.000 | 0.994 | 0.101 |
| Mean reversion | 13 | 0.00 | 1.00 | −1.30 | 0.00 | 0.00 | −1.95 | 1.000 | 0.992 | 1.000 | 1.000 |
<!-- /RESULT -->

† Found by a check of the primary that included the holdout. What the holdout says for it was the
reason to look at it, so its values with holdout days are left out. Only new months can confirm it.

- **PBO** compares the settings of one family. Near one half it says that they are all the same and that
  fine-tuning is luck. It does not say that the strategy is worthless: that is what the next column
  shows, the share of cases in which the picked setting earned less than Treasury bills on the other
  days. Trials that begin after July 2021 are left out of both.
- **DSR** is the deflated Sharpe ratio [2] against all trials. Many of them are alike, and by chance they
  do as well as 62 independent ones, which gives the second value. The rule asks for 0.95. Luck
  is measured by the sampling error of a Sharpe ratio. The paper measures it by how much the trials
  differ. Here they range from a carry trade to a daily reversal that loses half of its money a year,
  the bar becomes a Sharpe ratio of 4.0, and every strategy that still beats Treasury bills gets 0.00.
- **p** is the chance that the best of all trials would look this good if none of them beat Treasury
  bills [18], which needs no guess about how alike they are. "All days" uses all six years, as if the
  holdout had been searched as well. The column before it is the holdout alone, without any correction:
  a fair test only for the blend, the one strategy that was named in advance. Its two samples together
  give 0.025.
- **Against zero** is the same test on all days with an easier question: does the strategy earn anything at
  all? It was added after the second check and is no part of the rule.

The two values below 0.05 on all days are narrow passes. How the bootstrap is set up hardly moves them,
but details of the strategy do. Traded at another hour of the day or with other weights, the blend gets
0.02 to 0.14 and the learned model 0.02 to 0.26. Before the second correction of the data both had 0.05.
Buying pressure owes much to its first months: counted from July 2021, where the learned model begins,
its value rises to 0.76.

The carry trade shows why one number is not enough. Its development returns had a DSR of 1.00, because
the DSR takes days as independent. Funding stays high or low for months, and with that in mind its
p-value is 0.60. It has lost against Treasury bills ever since.

### Attempts to break the learned model

<!-- RESULT factor_attempts -->
| learned model, 2021 to 2026 | Sharpe before trading costs | after all costs |
| --- | ---: | ---: |
| As traded: fitted on the past | 2.25 | 1.49 |
| 9 histories put together from other fits | 2.02 [1.71, 2.23] | 1.36 [1.08, 1.54] |
| 45 pairs of periods that were left out | 2.07 [−0.00, 3.82] | 1.31 [−0.57, 3.33] |
| 40 models fitted on a shuffled target | 0.06 [−0.89, 1.32] | −1.05 [−1.97, 0.32] |
<!-- /RESULT -->

Nothing in the machinery earns money by itself. With a shuffled target the middle model has a Sharpe
ratio of 0.06 before trading costs, and none of the 40 comes near the real one. Fitted without the days on
which it is judged, the model does a little worse than it did as traded, and beats Treasury bills in 44 of
45 cases.

- **Shuffled target.** The same model, fitted on returns that were handed to the wrong contracts. What
  it earns is a mistake in the machinery.
- **Other fits.** Combinatorial purged cross-validation [19]: the days on which the model trades are
  cut into ten parts, the model is fitted without two of them and forecasts those, for all 45 choices.
  Days whose week overlaps with a part that was left out are not used, nor are the four weeks after it.
- **Later data.** Development was first computed with no later day in memory. With all six years loaded,
  every daily result of every strategy comes out the same, to the last published digit.
- **Delays.** What leaked from the next day would be gone if the trade came a day late.

<!-- RESULT factor_delays -->
| Sharpe ratio, traded later by | on time | 1 day | 2 days | 3 days | 5 days | 7 days | 14 days |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blend | 1.47 | 1.25 | 1.17 | 1.07 | 0.71 | 0.20 | −0.25 |
| Blend, 200 contracts † | 1.99 | 1.76 | 1.68 | 1.58 | 1.23 | 0.79 | 0.35 |
| Learned model | 1.49 | 1.26 | 1.11 | 0.95 | 0.59 | 0.18 | −0.19 |
| Buying pressure | 1.22 | 0.95 | 0.69 | 0.53 | 0.41 | 0.52 | 0.63 |
| Trends | 1.00 | 0.92 | 0.96 | 0.99 | 0.87 | 0.49 | 0.07 |
<!-- /RESULT -->

- **Dearer trading.** Small coins are hard to price, so here is what would be left if every fee, spread
  and price impact were larger than the model says.

<!-- RESULT factor_cost_scales -->
| holdout, net a year (Sharpe ratio) | costs as modelled | 2 times as high | 3 times as high | 5 times as high |
| --- | ---: | ---: | ---: | ---: |
| Blend | +11.7% (0.99) | +8.8% (0.62) | +6.0% (0.26) | +0.4% (−0.47) |
| Blend, 200 contracts † | +19.2% (1.95) | +15.8% (1.51) | +12.4% (1.07) | +5.6% (0.19) |
| Learned model | +17.2% (0.85) | +11.0% (0.45) | +4.9% (0.05) | −7.4% (−0.75) |
| Buying pressure | +19.8% (1.09) | +13.3% (0.64) | +6.8% (0.19) | −6.2% (−0.71) |
| Trends | +15.8% (0.78) | +13.6% (0.64) | +11.4% (0.49) | +7.0% (0.20) |
<!-- /RESULT -->

### Which contracts, and when

A backtest also flatters its strategy if it knows which coins would survive, or if it is run on the
coins that are popular today. Here every day has its own universe, made from the contracts that were
trading and their volume until then. A contract that ended stays in until its last trade.

<!-- RESULT factor_facts -->
| on the first day of | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| contracts in the universe | 68 | 100 | 100 | 100 | 100 | 100 |
| of them gone by November 2026 | 17 | 27 | 20 | 14 | 8 | 2 |
<!-- /RESULT -->

To see what that is worth, the same strategies were run with one thing changed at a time, the learned
model fitted again each time:

<!-- RESULT factor_bias -->
| net a year, dev / holdout | as published | only survivors | today's most traded | shares and commodities as well | a rule: older than 180 days | 10% lost on every contract that ends |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blend | +17.2% / +11.7% | +16.5% / +12.0% | +12.3% / +13.0% | +16.3% / +10.5% | +11.8% / +10.6% | +17.1% / +11.1% |
| Learned model | +34.2% / +17.2% | +34.1% / +20.5% | +17.1% / +30.3% | +31.7% / +14.0% | +17.8% / +18.3% | +33.9% / +16.8% |
| Linear model | +10.5% / +23.0% | +8.9% / +25.4% | −5.4% / +43.3% | +10.6% / +19.6% | −19.5% / +28.3% | +10.1% / +22.8% |
| Buying pressure | +21.0% / +19.8% | +17.8% / +22.4% | +16.7% / +21.6% | +21.5% / +17.0% | +3.8% / +16.4% | +20.6% / +19.3% |
| Trends | +19.1% / +15.8% | +16.6% / +14.4% | +21.7% / +7.0% | +19.1% / +15.6% | +18.9% / +11.2% | +19.1% / +15.7% |
| Fundamentals | +10.0% / +6.3% | +10.4% / +7.9% | +7.8% / +6.9% | +9.9% / −1.1% | +10.5% / +7.7% | +9.7% / +5.7% |
| Momentum | +3.3% / +3.1% | −1.0% / +3.7% | +16.1% / +12.5% | +3.1% / +3.8% | −1.8% / +2.5% | +3.1% / +2.8% |
| Blend, 200 contracts † | +18.2% / +19.2% | +17.4% / +21.8% |  |  |  | +17.8% / +18.5% |
<!-- /RESULT -->

Two of the columns are the classic mistakes. With the hundred most traded contracts of today, the
learned model seems to make 30% a year in the holdout instead of 17%, the linear model 43% instead of
23%, and momentum, which is worth nothing, 13% to 16%. Dropping only the contracts that are gone does
less harm here, because the books sell as much as they buy, and a coin on its way out is a good one to
sell. It adds up to three points a year in the holdout and takes some away in development.

Two are choices. Shares and commodities were left out before the first strategy was run (`c900014`),
and that helped: with them the blend would have made 10.5% in the holdout. And a rule that only takes
contracts older than 180 days halves what the learned model made in development, mostly because it has
less to learn from: in 2020 two contracts in three were younger than that. Buying pressure loses most of
its development gain. In the holdout this rule matters less.

The last column charges 10% more on every position that is open when a contract ends. It costs the blend
half a point a year in the holdout. Contracts that are gone by now brought 1.9 of its 17.2 points in
development and none of its 11.7 in the holdout, so nothing hangs on them.

- **Is the list complete?** 122 delistings were looked up in announcements and news. None was missing,
  and one ended on the wrong day, which is corrected. For 8 of the 177 ended contracts no source was
  found.
- **Who decided what is a coin?** Shares, commodities and indices were left out by hand, for what they are
  and not for how they did. Three shares that use the tickers of former coins would have entered in
  December 2026. They were left out before any day of that month was looked at.
- **Fundamentals have a bias that cannot be removed.** The source of the fees knows them for 28% of the
  universe among coins that still trade and for 8% among those that are gone. What is known about a coin
  today depends on its survival.
- **Binance itself is a survivor.** Its data say nothing about the exchanges that failed.

### A machine that only knows the past

Three rules that decide on the first day of each month, from past results alone, what to hold of ten
families. Of a family they hold all configurations in equal parts, so that nobody has to pick one.

<!-- RESULT factor_machines -->
|  | net, a year | above bills [95%] | Sharpe | largest fall | Sharpe, holdout |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal parts of every family that has earned something | +7.2% | +3.3% [−2, +9] | 0.51 | −7.7% | 0.91 |
| The largest gain within the limits on risk | +18.5% | +14.6% [−0, +30] | 0.88 | −18.3% | 0.99 |
| The same, if what goes beyond the capital is borrowed | +14.6% | +10.8% [−4, +26] | 0.65 | −19.9% | 0.75 |
| The best single configuration so far | +2.7% | −1.2% [−2, −0] | −1.84 | −0.8% | −5.37 |
<!-- /RESULT -->

The machine that looks for the largest gain made 18.5% a year since November 2021, and in the holdout it
did as well for its risk as the blend. So the result does not hang on the hindsight of whoever mixed the
blend, although the families themselves were chosen by a person. Its shares always add up to twice the
capital, the most it is allowed. Contracts need only margin, and the coins of the carry trade fit into
the capital, so nothing has to be borrowed for that. The row below shows what would be left if it had to
be.

The naive rule put everything into the configuration with the best record. That was the carry trade in BTC
and ETH in every single month, long after it had stopped paying: overfitting, automated.

### Risk

<!-- RESULT factor_figures -->
| dev / holdout | Blend | Blend, 200 contracts † | Learned model | Linear model | Buying pressure | Trends | Fundamentals | Momentum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Net return, a year | +17.2% / +11.7% | +18.2% / +19.2% | +34.2% / +17.2% | +10.5% / +23.0% | +21.0% / +19.8% | +19.1% / +15.8% | +10.0% / +6.3% | +3.3% / +3.1% |
| Volatility, a year | 7.5% / 7.7% | 7.4% / 7.8% | 15.4% / 15.4% | 15.3% / 13.9% | 15.4% / 14.4% | 15.8% / 15.0% | 14.4% / 14.2% | 14.4% / 12.6% |
| Sharpe ratio, above bills | 1.86 / 0.99 | 2.02 / 1.95 | 2.01 / 0.85 | 0.50 / 1.37 | 1.20 / 1.09 | 1.05 / 0.78 | 0.51 / 0.15 | 0.05 / −0.08 |
| Sortino ratio, above bills | 2.98 / 1.48 | 3.21 / 3.12 | 3.19 / 1.23 | 0.74 / 2.07 | 1.82 / 1.62 | 1.57 / 1.19 | 0.72 / 0.21 | 0.07 / −0.11 |
| Calmar ratio | 4.11 / 2.05 | 3.97 / 4.53 | 2.28 / 0.87 | 0.43 / 2.03 | 1.39 / 1.76 | 1.48 / 1.32 | 0.39 / 0.38 | 0.08 / 0.22 |
| Largest fall | −4.2% / −5.7% | −4.6% / −4.2% | −15.0% / −19.7% | −24.6% / −11.3% | −15.1% / −11.3% | −12.9% / −12.0% | −25.4% / −16.5% | −43.4% / −14.2% |
| Longest time below a high, days | 86 / 167 | 93 / 87 | 156 / 256 | 660 / 179 | 209 / 149 | 217 / 197 | 600 / 403 | 1138 / 347 |
| Worst month | −2.3% / −4.1% | −3.7% / −3.3% | −5.0% / −11.6% | −13.2% / −7.5% | −10.4% / −5.8% | −5.8% / −4.3% | −11.8% / −7.2% | −14.3% / −9.0% |
| Best month | +4.2% / +5.2% | +5.2% / +6.1% | +10.1% / +9.9% | +10.4% / +11.0% | +12.3% / +6.6% | +10.4% / +9.3% | +9.3% / +7.1% | +12.6% / +5.2% |
| Months with a gain | 72% / 69% | 78% / 83% | 69% / 62% | 62% / 66% | 67% / 72% | 71% / 59% | 62% / 59% | 53% / 48% |
| One day in twenty loses more than | 0.52% / 0.60% | 0.58% / 0.54% | 1.17% / 1.15% | 1.15% / 1.07% | 1.18% / 1.01% | 1.21% / 1.20% | 1.21% / 1.20% | 1.14% / 1.04% |
| and then on average | 0.75% / 0.85% | 0.76% / 0.81% | 1.55% / 1.83% | 1.67% / 1.54% | 1.71% / 1.65% | 1.79% / 1.58% | 1.77% / 1.78% | 1.67% / 1.52% |
| Gains for each dollar lost | 1.38 / 1.24 | 1.41 / 1.43 | 1.36 / 1.17 | 1.10 / 1.28 | 1.22 / 1.22 | 1.19 / 1.16 | 1.10 / 1.07 | 1.03 / 1.04 |
| Correlation with the market | −0.13 / −0.40 | −0.15 / −0.40 | −0.06 / −0.29 | −0.18 / −0.29 | −0.12 / −0.30 | 0.03 / −0.32 | −0.02 / −0.02 | −0.05 / −0.23 |
| Above bills and not explained by the market, a year | +14.1% / +7.0% | +15.1% / +14.5% | +31.1% / +12.2% | +8.4% / +18.2% | +19.4% / +14.9% | +16.3% / +10.8% | +7.6% / +2.1% | +1.1% / −1.6% |
| Skewness | 0.49 / 0.12 | 0.34 / 0.35 | 0.23 / −0.13 | 0.22 / 0.09 | 0.20 / −0.13 | 0.20 / 0.40 | −0.25 / −0.10 | −0.13 / −0.27 |
| Kurtosis (3 is normal) | 5.7 / 5.0 | 5.0 / 6.0 | 4.1 / 5.4 | 5.5 / 7.6 | 5.2 / 6.6 | 5.6 / 5.1 | 5.2 / 6.2 | 6.9 / 5.5 |
<!-- /RESULT -->

Sharpe and Sortino ratios are above Treasury bills. The Calmar ratio is the net return a year over the
largest fall. Value at risk and what lies beyond it are for a single day. The factor books hold as many
dollars long as short on every day, the trends only on average. In the holdout all of them moved a little
against the market, which fell, but that explains less than one point a year of what they earned.

### What it would have earned

The same strategies with less money. Orders are at least 5 dollars, 20 for ETH and 100 for BTC, as
Binance announced in November 2023, and whole multiples of that. The capital stays the same: gains are
withdrawn and losses refilled.

<!-- RESULT factor_accounts -->
| holdout: gain a year (largest fall) | $10,000 | $100,000 | $500,000 | $1,000,000 |
| --- | ---: | ---: | ---: | ---: |
| Blend | +$1,202 (−$538) | +$12,109 (−$5,570) | +$59,149 (−$28,174) | +$116,490 (−$56,885) |
| Blend, positions twice as large | +$2,428 (−$1,077) | +$24,016 (−$11,163) | +$116,487 (−$56,882) | +$227,963 (−$115,413) |
| Blend, 200 contracts † | +$1,987 (−$418) | +$19,777 (−$4,234) | +$97,108 (−$21,199) | +$192,386 (−$42,480) |
| Blend, 200 contracts †, positions twice as large | +$3,923 (−$856) | +$39,298 (−$8,459) | +$192,384 (−$42,480) | +$378,064 (−$85,179) |
| Learned model | +$1,881 (−$1,942) | +$18,357 (−$19,403) | +$88,452 (−$97,733) | +$171,732 (−$196,509) |
| Buying pressure | +$2,141 (−$1,063) | +$20,969 (−$10,884) | +$101,561 (−$55,447) | +$198,061 (−$112,512) |
| Trends | +$1,633 (−$1,182) | +$16,084 (−$11,888) | +$79,696 (−$59,729) | +$158,200 (−$119,920) |
| Fundamentals | +$714 (−$1,571) | +$6,953 (−$16,032) | +$32,772 (−$81,438) | +$62,543 (−$164,747) |
| Momentum | +$396 (−$1,391) | +$3,703 (−$14,006) | +$16,707 (−$70,558) | +$30,615 (−$141,974) |
<!-- /RESULT -->

<!-- RESULT factor_calendar -->
| blend, gain in dollars | $10,000 | $100,000 | $500,000 | $1,000,000 |
| --- | ---: | ---: | ---: | ---: |
| 2021, July to December | +$981 | +$9,737 | +$47,230 | +$92,545 |
| 2022 | +$2,076 | +$20,550 | +$101,028 | +$199,672 |
| 2023 | +$1,841 | +$18,236 | +$89,079 | +$175,205 |
| 2024 | +$829 | +$8,359 | +$39,800 | +$77,139 |
| 2025 | +$1,341 | +$13,826 | +$67,898 | +$134,253 |
| 2026, January to November | +$1,249 | +$12,205 | +$60,007 | +$118,396 |
| Sum | +$8,317 | +$82,913 | +$405,042 | +$797,210 |
<!-- /RESULT -->

<!-- RESULT factor_outlook -->
| twelve months, $100,000 | one case in twenty is worse | middle | one in twenty is better | loses money | largest fall, typical (bad) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blend, as in the holdout | −$1,771 | +$12,043 | +$26,081 | 8% | −$4,938 (−$9,816) |
| Blend, half of the gain above bills | −$5,788 | +$8,026 | +$22,065 | 17% | −$5,667 (−$11,816) |
| Blend, positions twice as large, as in the holdout | −$3,739 | +$23,874 | +$52,008 | 8% | −$9,911 (−$19,720) |
| Blend, positions twice as large, half of the gain above bills | −$13,710 | +$13,904 | +$42,037 | 20% | −$11,810 (−$24,859) |
<!-- /RESULT -->

- **The amount hardly matters** up to a million dollars. A small account moves the price less, and the
  smallest orders cost it next to nothing.
- **More gain without more overfitting comes from size, not from tuning.** Positions twice as large double
  gain and loss and choose nothing. Against Treasury bills they even look better, because those are given
  up only once: the Sharpe ratio of the holdout goes from 0.99 to 1.22. The account then holds 1.3 times
  its capital on average and 2.4 times at most, so a crash or a failure of the exchange hits twice as hard.
- **The last table draws years from the holdout.** If the next one is like it, the blend loses money in 8%
  of the cases. If only half of the gain above bills comes back, in 17%. That half is a precaution and not
  an estimate, but what was chosen among many tends to do worse later, and not better.

## Limits of the second study

- **Little power.** Twenty-nine months can only confirm a strategy with a Sharpe ratio above 1.3.
- **Many tries.** About 130 configurations were run on development data, and the primary was chosen
  among them.
- **No blind researcher.** Whoever designs a study in December 2026 knows roughly what the crypto
  market did. Signs come from earlier papers, but the choice of ideas cannot be fully blind.
- **Costs are a model.** It rests on books from 2023 and 2024 and on 37 minutes of live books in
  December 2026, and not on orders of our own. For 2020 to 2022 the surcharge is a guess.
- **No crash mechanics.** In a crash an exchange may close profitable positions by force, because
  the losing side cannot pay. That, the margin of the short leg of the carry trade, and a failure
  of the exchange itself are not in the simulation.
- **Luck of the draw in the trees.** Other random seeds give Sharpe ratios that differ by 0.1 to 0.2.
- **Fundamentals are today's figures.** The free sources revise them. About a third of the daily
  fee totals has changed by more than a tenth since it was first shown. CoinMetrics data is for
  non-commercial use.

## The next test

Two strategies are named for the months after November 2026: the primary, and the same blend on
the 200 most traded contracts. The parts of the blend, the linear model, buying pressure, fundamentals
and momentum are shown next to them, to see which ideas hold. Nothing has to run in the meantime. When
Binance has published a month, this brings the data up to date and judges all of them on the new days
only:

```bash
orpflow panel --last-month 2026-12
orpflow fundamentals
orpflow follow
```

It takes about a quarter of an hour, most of it for fitting the models again.

A closer look at the wider universe, after the holdout had been opened and so only as a hint: its
learned model keeps a Sharpe ratio above 1 with costs tripled, loses little when every trade is a
day late, and earns on long and short positions alike. Two things speak against it. Ten coins out of 628
bring in more than half of the profit. And the contracts beyond the first hundred, which are the whole
difference, earned 22% a year in the holdout but only 4% in development.

### When it is decided

This section and the two after it were written on 24 December 2026 and committed before any day of
December, any trade on Bybit or any book of the trading hour had been looked at. `orpflow follow`
applies the rule, whose numbers are in `[decision]` of `config/factors.toml`.

A result that is looked at every month looks good sooner or later. A strategy worth nothing would seem
confirmed at 95% in some month of the first year in 18% of all cases. So everything is shown every month,
and decided on four dates: with the data up to the end of May 2027, November 2027, May 2028 and November
2028.

- **Approved** on one of these dates if the mean above Treasury bills is positive with a confidence of
  98.5%. If neither version were worth anything, one of them would pass on one of the dates in 5% of cases.
- **Rejected** if it is below Treasury bills on one of the dates from November 2027 on, or if its net result
  falls more than 12% from its highest point at any time, even after an approval. That is twice the largest
  fall so far.
- **Not confirmed** if neither has happened by November 2028. To go on would then take a new rule and new
  days.
- **Nothing is changed until then**: no setting, no signal, no list. A new contract is left out only for
  what it is, never for what it did. Every run compares the days that were already published with a new
  computation, and says so if one of them moved.
- **Costs can only make it harder.** If trading turns out dearer than the model says, results are computed
  with the dearer costs. If it turns out cheaper, nothing changes. This is settled once, in January 2027,
  before the first date.
- **The strategies shown next to the two cannot be approved.** They were picked after their results were
  known.
- **Approval trades nothing.** It is the condition for talking about real money at all, and then about a
  small account that measures fills.

It is slow, and a missing approval says little for a long time:

| true Sharpe ratio | approved within 6 months | 12 | 18 | 24 | rejected by mistake |
|---:|---:|---:|---:|---:|---:|
| 2.0 | 20% | 45% | 64% | 77% | 3% |
| 1.5 | 12% | 27% | 41% | 53% | 8% |
| 1.0 | 6% | 14% | 21% | 28% | 21% |
| 0 | 1% | 2% | 3% | 3% | |

### What trading really costs

**Question.** Every result here rests on a model of costs, and the monthly check uses the same model, so it
cannot tell whether the model is right. What do the books say in the hour in which the study trades?

**Plan.** The twenty best prices on both sides of every contract that one of the two versions traded in
November 2026 are recorded from 01:00 to 02:00 UTC on 25, 28, 29, 30 and 31 December 2026. The orders are
those of November with a capital of one million dollars, which is what the decisions are computed with. Each
is cut into twelve equal slices, and a slice pays the prices it takes from the book, against the middle of the
best bid and ask, on the average of the hour and of buying and selling. The model is asked what the same
orders cost on the same nights. For that the volume and the volatility of December are read, but no
strategy is computed on a day of December before January.

The code was tried out on 24 December with 90 seconds of books at 19:19 UTC. They do not count.

**What counts.** Fee, spread and impact as measured, over the same as modelled, all nights together, for
each of the two versions. If the larger of the two numbers is above one, `cost_scale` is raised to it,
rounded up to the next 0.05.

### One look at another exchange

**Question.** Buying pressure is measured on the perpetuals of Binance, and both the learned model and the
blend lean on it. Is it something about the coin, or something about that exchange?

**Why ask.** Measured on Binance's own spot market, the same signal had a Sharpe ratio of −0.05 in the
holdout, against 1.09. That looks worse than it is. On the contracts that have both, the difference since
2022 has a t-statistic of 1.2, which is what luck gives.

**Plan.** The registered strategy with nothing changed but the source of its signal: the dollars that
takers bought and sold on Bybit each day, added up from every single trade that Bybit has published. The
contracts, prices and costs stay those of Binance, where it would trade. BTC, ETH, SOL, XRP and DOGE are left
out, because their files are a quarter of the total. The results count from 1 March 2022, when Bybit had almost
all of the hundred contracts, to 30 November 2026. The signal of Binance on exactly the same contracts and days
stands next to it. By itself, without those five, it made 15% a year (t 2.3).

**What counts.** Two questions, each at 95%, one-sided. Does the version from Bybit earn anything after
costs? And is it worth less than the version from Binance?

| earns something | worth less | reading |
|---|---|---|
| yes | no | the signal is about the coin and not about the exchange |
| yes | yes | part of it belongs to Binance |
| no | yes | it is an effect of Binance's perpetuals |
| no | no | the data cannot tell |

**Prediction.** The first row, with two chances in three. The two signals rank the coins more alike than
perpetual and spot do (0.33): between 0.5 and 0.8. Their daily results correlate at about 0.7. The version from
Bybit makes 8% to 16% a year.

**What it cannot say.** The days and the price moves are the ones already used, so it is no evidence against
luck. The second question is blunt: if the version from Bybit were worth only half, that would show in about
four cases out of ten. Whatever comes out, no strategy is changed, and the test is not repeated with other
settings.
Before this was written, only the sizes of the files had been looked at, and the trades of four of them, to
learn what the columns mean.

**Result.** Run once, on 24 December 2026. It is the first row: the version from Bybit earns something, and
nothing says that it is worth less.

<!-- RESULT factor_bybit -->
| 2022 to 2026 | signal from Binance | signal from Bybit |
| --- | ---: | ---: |
| Net, a year [95%] | +14.4% [+1, +28] | +22.7% [+10, +36] |
| Sharpe ratio above bills | 0.71 | 1.29 |
| Net, a year, until June 2024 | +9.6% | +13.5% |
| Net, a year, since July 2024 | +19.1% | +31.7% |
| Years with a gain, of 5 | 5 | 5 |
| Confidence that it earns anything |  | above 99.9% |
| Worth less than the other, a year [95%] |  | −8.3% [−19, +2] |
| Confidence that it is worth less |  | 5.9% |
| Correlation of the two signals, by day |  | 0.565 |
| Correlation of the daily results |  | 0.686 |
| Contracts a day, of 100 | 91 | 91 |
<!-- /RESULT -->

So the signal does not hang on Binance. Added up from the trades of another exchange it ranks the coins only
roughly alike, and still makes money in each of the five years, although in 2023 no more than Treasury bills.

Of the prediction, the row held, and so did the likeness of the signals and of the daily results. The height
did not: 23% a year is above the 8% to 16% that were expected.

That Bybit did better is not a finding. The difference has a t-statistic of 1.6, on days that are used up. So
the strategies keep the signal of Binance, and the other one goes on the list below. Nor does the result speak
against luck: both columns live off the same price moves, so for the most part they are lucky or unlucky
together.

Behind it are 35 billion trades, on 202,869 days of 553 contracts. Of the hundred contracts a day, five were left
out by plan, and about three were not on Bybit or not for a whole month yet. Nearly half a contract a day is
missing because of a rule that was committed before the test: a day on which the two exchanges disagree on the
price is left out, and a contract on which that is more than one day in ten is dropped. That hit ON, which is
something else on Bybit, at 60 to 90 dollars instead of ten cents, and AIA, which agrees on 89% of its days.

Another agent checked all this with code of its own: the sums of 25 files, the signal, the daily results and the
statistics. They agree.

### Ideas that wait

The search already amounts to 62 independent trials. With about fifty more the blend would no longer pass its
own test, even if none of the new ones were any good. So nothing more is searched in the years 2020 to 2026. A
new idea is written down here with its date. It may be tested once, with the prediction committed before, on
months that came after it was written, or on data from outside the study. Then it counts as one more trial.

| written | idea | where it came up | what could test it |
|---|---|---|---|
| 2026-12-24 | The trend rule before 2020 | The archive has spot prices of 178 coins from 2017 to 2019 that were never loaded | Those years, once |
| 2026-12-24 | Coins that only Bybit lists | 95 contracts in June 2025, of which 13 traded five million dollars a day | Nothing yet: too few are liquid |
| 2026-12-24 | Buying pressure added up over exchanges | The test above | New months |
| 2026-12-24 | Buying pressure from Bybit in place of Binance | It did better in the test above, within the reach of luck | New months |
| 2026-12-24 | Orders that wait in the queue instead of crossing the spread | The first study: waiting saves about 2 bps | Live books. No signal is involved |
| 2026-12-24 | The machine that looks for the largest gain | It did as well as the blend without anybody mixing it | New months |

## Tried and dropped, on development days

- A linear model on the same 38 ranks. Sharpe ratios of 0.2 to 0.5 where the trees have 2.
- Fundamentals as further inputs of the trees. No gain.
- Single inputs as books of their own: last fortnight's losers, unusually quiet coins, coins that
  move more than the market. All lose. Buying pressure over four weeks instead of one does as well.
- Other tree sizes, numbers of trees, training windows, horizons and refit dates. Sharpe ratios of
  1.7 to 2.4 before subtracting Treasury bills.

## References of the second study

5. Y. Liu, A. Tsyvinski, X. Wu (2022). *Common Risk Factors in Cryptocurrency.* Journal of Finance
   77(2).
6. M. Fičura (2023). [*Impact of Size and Volume on Cryptocurrency Momentum and
   Reversal.*](https://wp.ffu.vse.cz/pdfs/wps/2023/01/03.pdf) FFA Working Paper 3/2023.
7. C. Fieberg, G. Liedtke, T. Poddig, T. Walker, A. Zaremba (2025). *A Trend Factor for the Cross
   Section of Cryptocurrency Returns.* Journal of Financial and Quantitative Analysis 60(7).
8. Z. Pang, Y. Wang (2026). [*The Cryptocurrency Trend Factor
   Revisited.*](https://arxiv.org/pdf/2611.01951) Preprint.
9. [*Funding Rates as a Cross-Sectional Factor in Perpetual
   Futures.*](https://github.com/OctopusTakopi/funding-rate-alpha) Unreviewed study on GitHub; only
   its results up to 2023 were used.
10. S. S. Lee, M. Wang (2024). *Variance Decomposition and Cryptocurrency Return Prediction.*
    Draft of January 2024.
11. K. Grobys, J. Junttila (2021). *Speculation and Lottery-like Demand in Cryptocurrency Markets.*
    Journal of International Financial Markets, Institutions and Money 71.
12. A. Anastasopoulos (2025). *Three Essays on Order Flow and Cryptocurrency Returns.* PhD thesis,
    University of Guelph.
13. A. To (2023). *Essays on Asset Management and Crypto Asset Pricing.* PhD thesis, EDHEC.
14. D. Bianchi, M. Babiak, A. Dickerson (2022). *Trading Volume and Liquidity Provision in
    Cryptocurrency Markets.* Sveriges Riksbank Working Paper 413.
15. T. J. Moskowitz, Y. H. Ooi, L. H. Pedersen (2012). *Time Series Momentum.* Journal of Financial
    Economics 104(2).
16. C. Han, B. Kang, J. Ryu (2026). *Momentum in the Cryptocurrency Market: A Comprehensive Analysis
    under Realistic Assumptions.* Review of Asset Pricing Studies.
17. S. He, A. Manela, O. Ross, V. von Wachter (2024). [*Fundamentals of Perpetual
    Futures.*](https://arxiv.org/abs/2212.06888) Preprint.
18. J. P. Romano, M. Wolf (2016). *Efficient Computation of Adjusted p-Values for Resampling-Based
    Stepdown Multiple Testing.* Statistics & Probability Letters 113.
19. M. López de Prado (2018). *Advances in Financial Machine Learning.* Wiley, chapter 12.
