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

**Answer.** Some of them did, in both periods, and none beyond doubt. A blend of a learned factor
model, trends and a carry trade made 12% a year after costs in the 29 months of the holdout, with
a worst fall of 6%, while the market lost money. Above Treasury bills that is 8% a year, with a 95%
interval from −2% to +17%. That is a reason to keep watching it on new data, not a reason to
invest. Momentum by itself was worth little, mean reversion lost, and the carry trade has stopped
paying.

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
  holdout is still worth opening, because it measures what is left of the profit today.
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

## Results

Net means after every cost. The Sharpe ratios and the interval are above Treasury bills.

<!-- RESULT factors -->
|  | dev, net | Sharpe | holdout, net | above bills [95%] | Sharpe | worst fall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Combinations* |  |  |  |  |  |  |
| **Blend: learned model, trends, carry trade** | +16.7% | 1.79 | +11.7% | +7.6% [−2, +17] | 0.99 | −6.0% |
| Blend with fundamentals as a fourth part | +16.0% | 1.93 | +10.5% | +6.4% [−2, +15] | 0.95 | −4.5% |
| Blend with the plain factor average instead | +15.1% | 1.64 | +9.7% | +5.6% [−4, +15] | 0.76 | −6.7% |
| Factor model, learned (boosted trees) | +32.7% | 1.91 | +17.6% | +13.5% [−9, +36] | 0.87 | −19.6% |
| Factor model, linear premia | +10.5% | 0.50 | +23.1% | +19.0% [+1, +37] | 1.37 | −11.3% |
| Factor model, plain average | +14.0% | 0.77 | +16.9% | +12.9% [−5, +31] | 0.96 | −12.4% |
| *Momentum and trend* |  |  |  |  |  |  |
| Momentum, three weeks | +3.3% | 0.05 | +3.1% | −1.0% [−17, +15] | −0.08 | −14.2% |
| Distance to the four-week high | +3.3% | 0.05 | +9.2% | +5.1% [−11, +21] | 0.40 | −15.8% |
| Technical trend indicators | +8.0% | 0.37 | +15.2% | +11.1% [−6, +28] | 0.84 | −16.2% |
| Market or cash, by its trend | +39.6% | 0.99 | +11.7% | +7.7% [−26, +42] | 0.31 | −21.2% |
| Trend of each coin, 28 days | +20.4% | 1.18 | +10.9% | +6.8% [−13, +26] | 0.45 | −15.1% |
| Trend of each coin, 7 to 56 days | +19.1% | 1.05 | +15.8% | +11.8% [−7, +31] | 0.78 | −12.0% |
| *Other factors* |  |  |  |  |  |  |
| Low funding | +10.1% | 0.48 | +20.3% | +16.2% [−1, +34] | 1.17 | −20.3% |
| Low volatility | −8.7% | −0.76 | +0.5% | −3.6% [−22, +14] | −0.26 | −28.2% |
| No extreme day | −14.1% | −1.15 | −25.3% | −29.4% [−47, −12] | −2.08 | −63.1% |
| Buying pressure by takers | +21.0% | 1.20 | +19.9% | +15.8% [−2, +34] | 1.10 | −11.3% |
| *Fundamentals* |  |  |  |  |  |  |
| Fundamentals, average of three factors | +10.1% | 0.52 | +6.2% | +2.2% [−16, +20] | 0.15 | −16.5% |
| Value: fees to market cap | −11.6% | −0.98 | +1.6% | −2.4% [−21, +17] | −0.16 | −25.1% |
| Growth of fees | +8.0% | 0.19 | −2.9% | −7.0% [−25, +11] | −0.49 | −31.4% |
| Few new coins issued | +9.8% | 0.50 | +9.9% | +5.8% [−12, +24] | 0.41 | −19.1% |
| *Mean reversion* |  |  |  |  |  |  |
| Mean reversion, one week | −16.8% | −1.30 | −21.0% | −25.1% [−42, −8] | −1.95 | −79.5% |
| Mean reversion, one day, quiet volume | −56.4% | −4.66 | −32.2% | −36.2% [−50, −22] | −3.43 | −78.6% |
| *Carry trade* |  |  |  |  |  |  |
| Carry trade, BTC and ETH | +10.5% | 5.30 | +1.3% | −2.7% [−3, −2] | −5.37 | −0.5% |
| Carry trade, ten coins | +9.2% | 4.02 | +0.3% | −3.8% [−5, −3] | −4.30 | −1.4% |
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
| **Blend: learned model, trends, carry trade** | 1.79 | 0.69 | 0.40 | +7.6% [−2, +17] | rejected |
| Factor model, learned (boosted trees) | 1.91 | 0.75 | 0.40 | +13.5% [−9, +36] | rejected |
| Blend with fundamentals as a fourth part | 1.93 | 0.77 | 0.40 | +6.4% [−2, +15] | rejected |
| Fundamentals, average of three factors | 0.52 | 0.05 | 0.40 | +2.2% [−16, +20] | rejected |
<!-- /RESULT -->

No. The two conditions on development data were known to fail before the holdout was opened. The
third fails as well: above Treasury bills the interval of the primary includes zero.

### Year by year

Net return a year, and in brackets the Sharpe ratio above Treasury bills.

<!-- RESULT factor_years -->
|  | Blend: learned model, trends, carry trade | Factor model, learned (boosted trees) | Trend of each coin, 7 to 56 days | Carry trade, ten coins | Factor model, plain average |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2020 |  |  | +47.4% (2.6) | +11.6% (9.2) | +99.4% (5.4) |
| 2021 | +18.6% (2.5) | +38.3% (2.3) | +28.2% (1.9) | +24.6% (9.4) | +28.3% (2.0) |
| 2022 | +19.5% (2.7) | +44.3% (2.9) | +12.6% (0.8) | −0.2% (−1.3) | −2.8% (−0.2) |
| 2023 | +17.0% (2.3) | +32.2% (2.1) | +14.8% (0.9) | +1.8% (2.6) | +4.4% (0.3) |
| 2024, first half | +8.6% (1.0) | +4.8% (0.3) | +8.3% (0.5) | +10.9% (8.2) | −4.7% (−0.4) |
| 2024, second half | +6.2% (0.8) | −1.8% (−0.1) | +15.0% (1.0) | +3.7% (2.2) | +35.5% (2.2) |
| 2025 | +13.4% (1.8) | +32.8% (2.2) | +6.9% (0.5) | −0.6% (−1.2) | +28.6% (2.2) |
| 2026 | +12.8% (1.6) | +11.6% (0.8) | +26.1% (1.7) | −0.5% (−1.3) | −6.1% (−0.5) |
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
| Buying pressure on the perpetual, four weeks | +0.23 | −0.17 | +0.28 | −0.14 |
| Buying pressure on the coin, four weeks | +0.19 | −0.18 | +0.18 | −0.15 |
| Return, four weeks | +0.19 | −0.06 | +0.18 | −0.10 |
| Return, one week | +0.09 | +0.08 | +0.11 | −0.01 |
| Volatility, four weeks | +0.07 | +0.01 | +0.12 | +0.10 |
<!-- /RESULT -->

It buys coins that takers have been buying for weeks and whose funding is low, and sells coins
where buyers of the perpetual pay a lot although the buying has dried up. What it can do and a
single factor cannot is shown by the coins' return over the next week beyond the market:

<!-- RESULT factor_rises -->
| return last week | low buying, dev | middle buying, dev | high buying, dev | low buying, holdout | middle buying, holdout | high buying, holdout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| low | −0.19% | +0.21% | −0.02% | −0.60% | −0.57% | −0.83% |
| middle | −0.54% | +0.03% | +0.13% | −0.23% | −0.20% | +0.29% |
| high | −0.92% | −0.23% | +0.52% | −0.19% | +0.23% | +0.95% |
<!-- /RESULT -->

In both periods a rise with buyers behind it went on, and a rise without them was given back in
part. Momentum bets on the first and mean reversion on the second, so each of them averages the two
cases away.

### Where the money comes from and where it goes

<!-- RESULT factor_costs -->
| holdout, a year | price | funding | fees | spread | impact | net | traded a day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blend: learned model, trends, carry trade | +13.1% | +1.4% | −1.7% | −0.5% | −0.6% | +11.7% | 9% |
| Factor model, learned (boosted trees) | +21.5% | +2.2% | −3.4% | −1.1% | −1.8% | +17.6% | 18% |
| Trend of each coin, 7 to 56 days | +17.1% | +0.9% | −1.5% | −0.3% | −0.4% | +15.8% | 8% |
| Carry trade, ten coins | +0.7% | +1.0% | −0.2% | −0.1% | −1.0% | +0.3% | 1% |
<!-- /RESULT -->

The learned model by the size of the contract:

<!-- RESULT factor_sizes -->
| net, a year, by place in the volume ranking | dev | holdout |
| --- | ---: | ---: |
| 1 to 20 | +8.2% | +3.9% |
| 21 to 50 | +5.5% | +1.8% |
| 51 to 100 | +21.4% | +12.9% |
<!-- /RESULT -->

### What it depends on

Each line changes one choice. None of them was a candidate.

<!-- RESULT factor_variants -->
| Sharpe ratio | blend, dev | blend, holdout | learned model, dev | learned model, holdout |
| --- | ---: | ---: | ---: | ---: |
| registered | 1.79 | 0.99 | 1.91 | 0.87 |
| costs doubled | 1.25 | 0.62 | 1.29 | 0.48 |
| costs tripled | 0.71 | 0.26 | 0.68 | 0.08 |
| no costs | 2.33 | 1.35 | 2.52 | 1.27 |
| 100 thousand dollars | 1.88 | 1.04 | 2.04 | 0.95 |
| 10 million dollars | 1.54 | 0.82 | 1.42 | 0.63 |
| 50 million dollars | 1.02 | 0.58 | 0.77 | 0.34 |
| held 1 day | 1.09 | 0.01 | 0.58 | −0.49 |
| held 3 days | 1.68 | 0.46 | 1.60 | 0.51 |
| held 14 days | 1.26 | 1.11 | 1.53 | 0.77 |
| held 28 days | 0.93 | 0.68 | 1.23 | 0.60 |
| dollar neutral only | 1.76 | 0.97 | 1.92 | 0.87 |
| same size for every coin | 1.63 | 0.96 | 1.65 | 0.81 |
| traded at 00:00 | 1.94 | 1.05 | 2.08 | 0.97 |
| traded at 04:00 | 1.64 | 0.98 | 1.75 | 0.88 |
| traded at 12:00 | 1.38 | 0.99 | 1.47 | 0.78 |
| 50 contracts | 1.37 | 0.13 | 1.29 | −0.39 |
| 200 contracts | 2.00 | 2.00 | 2.15 | 2.15 |
<!-- /RESULT -->

The result survives doubled costs, another hour of the day, other weights and a slower book. It
does not survive a smaller universe: with the 50 most traded contracts almost nothing is left in
the holdout, while with 200 the blend is better in both periods. The profit sits in the smaller
coins, where costs are hardest to know. That the wider universe did well is a lead for the next
test and not a result of this one, because it was one of 17 checks.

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
the 200 most traded contracts. Nothing has to run in the meantime. When Binance has published a
month, this brings the data up to date and judges both on the new days only:

```bash
orpflow panel --last-month 2026-12
orpflow follow
```

It takes about a quarter of an hour, most of it for fitting the models again.

A closer look at the wider universe, after the holdout had been opened and so only as a hint: its
learned model keeps a Sharpe ratio above 1 with costs tripled, loses little when every trade is a
day late, and earns on long and short positions alike. Against it speaks that ten coins out of 628
bring in more than half of the profit.

This takes patience. Against zero, a strategy with a Sharpe ratio of 2 needs about one year of new
days before a 95% interval confirms it, and one with a Sharpe ratio of 1 needs about four.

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
