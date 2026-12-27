# Order-flow study

Can the order book predict the next few seconds of price in crypto futures, and is the prediction worth anything after
latency, queue position and fees?

**Summary.** On ten days that played no part in the fitting, a linear model of order-book features predicts the
mid-price return over the next five seconds with an information coefficient (IC) of 0.13 to 0.16. Almost all of that
comes from a single number, the imbalance between the sizes quoted at the best bid and the best ask. The predicted moves
are a fraction of a basis point, while crossing the spread costs 1.7 to 5 bps in fees. None of the stand-alone
strategies I tested made money beyond what chance would give. The forecast does help an order that has to cross the
spread anyway: choosing the moment saves 0.3 to 0.5 bps. Posting at the best price without the forecast saves more,
about 2 bps at base fees.

Queue imbalance is a well-known predictor of the next price move (Gould and Bonart 2016; Cartea et al. 2018; Stoikov
2018). This study measures how much of that can still be earned after latency, queueing and fees.

The tables between the result markers are written by `orpflow report` from `reports/research/*.json`.

## Data

The sample contains every change of the best bid and ask, and every trade, in the BTCUSDT, ETHUSDT and XRPUSDT
perpetuals, taken from Binance's [public archive](https://data.binance.vision): 1.21 billion quotes over 31 days. I took
every sixth day from 1 October 2023 to 29 March 2024. A step of six visits every weekday and leaves no room for picking
convenient dates. The sample ends there because Binance stopped publishing the quote files at the end of March 2024.

Every file is checked against its published hash. On some days half of the quote file is out of order, so quotes are
sorted back into update order. Trades that do not lie on the price grid, which are liquidations, are dropped and
counted.

The first 21 days are the development set and the last 10 are the holdout. The model needs five days before its first
forecast, so development results cover 16 days.

## Signal

The model uses 13 features in four groups. Each of them changes sign when bid and ask are swapped, so buying and selling
are treated symmetrically.

| Feature | Definition | Time constant |
|---|---|---|
| Queue imbalance | Bid size against ask size at the best prices | none |
| Order flow imbalance | Size added to and removed from both sides of the best quotes (Cont et al. 2014) | 0.5, 2, 10, 60 s |
| Trade flow | Aggressive buying minus aggressive selling, relative to usual volume | 0.5, 2, 10, 60 s |
| Momentum | Mid price against its own average, relative to volatility | 0.5, 2, 10, 60 s |

The forecast is a ridge regression without intercept. Its target is the mid-price return over the five seconds that
begin 100 ms after the features are observed. Development days are predicted walk-forward, each by a model fitted on
earlier days only. The holdout is predicted by one frozen model per symbol, stored in `config/alpha/`.

The IC is the correlation between forecast and realized return, computed once per day. The slope comes from regressing
the realized return on the forecast: with a slope of 1, a forecast of 0.3 bps is followed by 0.3 bps on average. For
comparison the table also shows the IC of the raw queue imbalance, with nothing fitted at all.

<!-- RESULT signal -->
| IC | dev | holdout | holdout, by day | holdout, queue imbalance alone | slope, holdout |
| --- | ---: | ---: | ---: | ---: | ---: |
| BTCUSDT | 0.179 | 0.160 [0.08, 0.24] | 0.04 to 0.26 | 0.158 | 1.02 |
| ETHUSDT | 0.161 | 0.130 [0.06, 0.20] | 0.04 to 0.25 | 0.131 | 0.95 |
| XRPUSDT | 0.160 | 0.154 [0.08, 0.23] | 0.02 to 0.27 | 0.148 | 1.07 |
<!-- /RESULT -->

![Forecast quality by horizon and latency, and calibration](figures/signal.svg)

Queue imbalance accounts for almost all of the IC. The other twelve features add 0.003 to 0.008 on development days, and
on the holdout their contribution is not statistically different from zero. Without queue imbalance, all twelve together
reach less than two thirds of the full model's IC. The strongest group among them is order flow imbalance, which mostly
measures changes in the same two queues.

<!-- RESULT ablation -->
| IC, dev | all 13 | queue only | order flow only | momentum only | trade flow only | without queue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BTCUSDT | 0.179 | 0.176 | 0.110 | 0.069 | 0.042 | 0.112 |
| ETHUSDT | 0.161 | 0.158 | 0.099 | 0.057 | 0.027 | 0.102 |
| XRPUSDT | 0.160 | 0.152 | 0.073 | 0.031 | 0.023 | 0.092 |
<!-- /RESULT -->

The signal is better in quiet markets. Between the least and the most volatile day of the holdout, the size of the
forecast changes by a factor of 1.3 to 1.5 and the size of the price moves by a factor of 5 to 8. The daily IC therefore
falls as volatility rises, with a rank correlation between −0.92 and −0.96. The three symbols also have their good and
bad days together, so they should not be read as three independent confirmations.

## Stand-alone strategies

The first strategy crosses the spread when the forecast is strong enough and holds until the forecast changes sign. The
table compares its profit per unit traded, before fees, with the taker fee, using the threshold that did best on the
holdout for each symbol. In XRP the spread alone costs more than the forecast is worth.

<!-- RESULT edge -->
|  | best threshold | gross edge | taker fee, top VIP | taker fee, base |
| --- | ---: | ---: | ---: | ---: |
| BTCUSDT | cross at 0.6 bps | +0.38 | 1.7 | 5.0 |
| ETHUSDT | cross at 0.6 bps | +0.29 | 1.7 | 5.0 |
| XRPUSDT | cross at 0.6 bps | −0.44 | 1.7 | 5.0 |
<!-- /RESULT -->

The second strategy makes markets. It earns the spread instead of paying it, but suffers from adverse selection: its
orders tend to be filled when the price is about to move against them. I tested five quote widths, each with and without
the forecast.

Together these are 13 configurations, or 78 cases across three symbols and two fee tiers. On the holdout 77 of the 78
lost money. The remaining one made 17 USD a day, with a 95% interval from −459 to +493.

A configuration is promoted only if it passes three tests:

- The deflated Sharpe ratio (DSR) on development days is at least 0.95. It compares the Sharpe ratio with the best that
  13 configurations without any edge would reach by chance (Bailey and López de Prado 2014). I use a milder form than
  the paper, [explained in the note on overfitting](overfitting.md#strategy-by-strategy).
- The probability of backtest overfitting (PBO) is at most 0.2. It measures how often the best configuration of one half
  of the days ends up in the lower half on the other days (Bailey et al. 2017).
- The holdout result is positive, with a 95% interval that lies above zero.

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

The PBO is zero throughout because the ranking hardly changes from one set of days to another. In general the
configuration that trades least loses least; only in ETH at the top fee tier is the best one a more active quote. The
low PBO therefore only shows that the same configurations lose the least on most sets of days.

## Using the forecast for execution

Suppose 10,000 USD has to be bought or sold within one minute. The benchmark crosses the spread on arrival. I tested
these alternatives against it:

- **Timed:** wait, and cross when the forecast says the price is about to move away by at least 0.4 bps. This always
  pays the taker fee. As a control, another run crosses on the inverted forecast, as soon as that has the right sign.
- **Passive:** post at the best price and wait to be filled, ignoring the forecast.
- **Passive with the forecast,** in two versions. The first also crosses early, when the forecast says the price will
  move away by at least 0.5 bps. The second also steps back, which means that it cancels the resting order while the
  forecast says the price will come at least 0.3 bps closer.

Whatever is unfilled crosses during the last six seconds, and anything still open at the end is charged at the price of
crossing then. Buy and sell orders alternate every minute, about 1,420 a day per symbol. Costs are measured against the
mid price on arrival. The benchmark has the same latency, and gets the best price for its full size even when less was
displayed. Positive numbers are money saved.

<!-- RESULT execution -->
| Saving per order, bps, holdout | BTCUSDT | ETHUSDT | XRPUSDT |
| --- | ---: | ---: | ---: |
| Timed by the forecast | +0.46 [+0.37, +0.56] | +0.33 [+0.24, +0.41] | +0.50 [+0.39, +0.61] |
| Timed by the inverted forecast | −0.30 [−0.35, −0.25] | −0.29 [−0.34, −0.23] | −0.39 [−0.48, −0.30] |
| Passive, base fees | +1.91 [+1.85, +1.97] | +1.83 [+1.76, +1.91] | +2.15 [+1.81, +2.48] |
| Passive, top VIP fees | +0.64 [+0.58, +0.71] | +0.56 [+0.50, +0.62] | +0.97 [+0.79, +1.16] |
| Passive, before fees | −1.01 [−1.11, −0.91] | −1.10 [−1.18, −1.02] | −0.56 [−0.71, −0.41] |
| Passive, crossing early on the forecast, base fees | +1.71 [+1.60, +1.81] | +1.59 [+1.50, +1.68] | +1.61 [+1.50, +1.71] |
| Passive, stepping back on the forecast, base fees | +1.84 [+1.76, +1.92] | +1.77 [+1.64, +1.90] | +1.79 [+1.18, +2.39] |
<!-- /RESULT -->

![Saving per order against crossing on arrival](figures/execution.svg)

Timing works for an order that has to cross. Only the moment changes, so the saving is the same at every fee tier, and
doing the opposite of what the forecast says costs money. The saving is an average: only 33% to 40% of the orders do
better than crossing at once, but they gain more than the others lose.

Posting saves more, and the reason is the fee. Between 90% and 98% of each passive order is filled while it rests.
Before fees this loses money, because a resting order is filled most easily when the price is about to trade through it.
The lower maker fee more than makes up for that.

The table also shows who is on the other side. When a timed order crosses just before the price moves away, the resting
order that it hits loses, and that is usually a market maker's. Market makers expect to lose to orders that know more
than they do, and quote a spread that covers it on average (Glosten and Milgrom 1985). The signal persists because it is
worth less than the taker fee. Nobody can live on it alone, so nobody trades it away.

The forecast does not improve on posting. Leaving the queue early on a signal, or stepping back from it, did worse than
simply waiting at base fees and no better at the top tier.

### Sensitivity to latency and queue position

The latency of 100 ms used everywhere else is an assumption. I have not measured a real connection. At 250 ms two thirds
or more of the timing benefit is left, and at one second a quarter to two fifths.

<!-- RESULT latency -->
| Timed by the forecast, holdout | BTCUSDT | ETHUSDT | XRPUSDT |
| --- | ---: | ---: | ---: |
| 100 ms | +0.46 [+0.37, +0.56] | +0.33 [+0.24, +0.41] | +0.50 [+0.39, +0.61] |
| 250 ms | +0.37 [+0.27, +0.46] | +0.22 [+0.09, +0.34] | +0.39 [+0.25, +0.52] |
| 500 ms | +0.28 [+0.17, +0.40] | +0.13 [−0.00, +0.27] | +0.29 [+0.12, +0.45] |
| 1000 ms | +0.18 [+0.07, +0.30] | +0.08 [−0.03, +0.19] | +0.17 [−0.01, +0.34] |
<!-- /RESULT -->

The benefit of posting depends on what happens inside the queue, which public data does not show. The table gives the
mean saving in bps under three assumptions.

<!-- RESULT queue -->
| Queue ahead of a passive order | BTC, base | ETH, base | XRP, base | BTC, top VIP | ETH, top VIP | XRP, top VIP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Never clears: filled only when the price goes through ours | +1.68 | +1.68 | +2.01 | +0.44 | +0.42 | +0.85 |
| Cancellations behind us (used everywhere else) | +1.91 | +1.83 | +2.15 | +0.64 | +0.56 | +0.97 |
| Cancellations spread evenly | +2.20 | +2.04 | +2.47 | +0.90 | +0.74 | +1.25 |
<!-- /RESULT -->

## A check on live data

On 23 December 2026, almost three years after the last day used for fitting, I ran the frozen model on 2.7 hours of
quotes and trades recorded from Binance's live streams, through the same engine:

| | IC | slope | timed by the forecast | passive, base fees |
|---|---:|---:|---:|---:|
| BTCUSDT | 0.150 | 0.98 | +0.48 | +2.09 |
| ETHUSDT | 0.151 | 1.03 | +0.51 | +2.24 |

The IC and the slope are in line with the holdout, and the savings are as large or larger. This is a single afternoon in
two symbols, with 138 orders per symbol and policy, so there is no interval over days to report. The recording is not in
the repository. The live service was built to repeat this over months, but no instance is running.

## Research protocol

The model, its parameters and four hypotheses (`config/study.toml`) were chosen on the development days and committed
before the holdout was evaluated. The first three hypotheses say that the forecast works, that timing pays, and that
posting pays at base fees. All three hold for every symbol. The fourth says that no stand-alone configuration makes
money after fees at either tier. As written it failed: one of the 78 cases made 17 USD a day, although its interval runs
from −459 to +493. Everything else reported for the holdout is descriptive.

A later review of the code found defects in the simulated exchange. The main one allowed the size displayed at the best
price to be used again at every update. I recomputed the holdout with the corrected engine and the same model,
parameters and hypotheses. These savings moved by less than 0.03 bps: timing went from 0.47, 0.34 and 0.52 to 0.46, 0.33
and 0.50 (BTC, ETH and XRP), and posting at base fees from 1.92, 1.84 and 2.15 to 1.91, 1.83 and 2.15. The first results
are in commit `75d0db2`.

Forecasts one second apart overlap and are not independent observations, so each day counts as one. Intervals are
computed over days and widened when neighboring days resemble each other (Newey and West 1987). Where the data leaves a
doubt about a fill, the simulation takes the less favorable reading, as described under [the simulated
exchange](architecture.md#the-simulated-exchange).

I rewrote the history of this repository once, on 25 December 2026, so that every commit carries the same author. The
files (apart from the commit ids they cite), the order and the dates did not change. The commit ids cited in these notes
and in the code are therefore newer than the results they refer to, and do not prove on their own when something was
written.

## Limitations

- I picked the three contracts in 2026 among the most traded, before seeing any result. All three survived. Nothing here
  shows that the forecast works as well for smaller coins, or would have worked for coins that no longer trade.
- Only the best bid and ask are observed. Deeper levels and hidden orders are not.
- Orders do not move the simulated market. That is acceptable for 10,000 USD in these contracts and would not be for a
  million.
- The holdout is ten days in one two-month stretch that ends in March 2024.
- Trades are published as aggregates over up to 100 ms, stamped with the time of the first one, so trade flow is known
  slightly too early. It contributes almost nothing to the forecast.
- Funding is ignored. That does not matter for execution, where a position lasts a minute. The market-making strategies
  can hold a position for hours, so their results leave out funding payments that could be as large as the 17 USD a day
  above.
- I measured average costs only. How much they vary from order to order, and where the price went after a passive fill
  (the markout), is not reported.
- The top fee tier (0 / 1.7 bps) is the highest VIP level in [Binance's
  schedule](https://www.binance.com/en/fee/futureFee). Few accounts reach it.

## Tried on development days and dropped

- Scaling the forecast by current volatility. The edge does not grow with volatility.
- Gradient-boosted trees. The IC rises by 0.005 to 0.02, at the price of a slower engine and a model that is hard to
  interpret.
- Features of the other symbols. The IC rises by 0.005 to 0.012.

## References

- Bailey, D. H., Borwein, J., López de Prado, M., Zhu, Q. J. (2017). *The Probability of Backtest Overfitting.* Journal
  of Computational Finance 20(4).
- Bailey, D. H., López de Prado, M. (2014). *The Deflated Sharpe Ratio.* Journal of Portfolio Management 40(5).
- Cartea, Á., Donnelly, R., Jaimungal, S. (2018). *Enhancing Trading Strategies with Order Book Signals.* Applied
  Mathematical Finance 25(1).
- Cont, R., Kukanov, A., Stoikov, S. (2014). *The Price Impact of Order Book Events.* Journal of Financial Econometrics
  12(1).
- Glosten, L. R., Milgrom, P. R. (1985). *Bid, Ask and Transaction Prices in a Specialist Market with Heterogeneously
  Informed Traders.* Journal of Financial Economics 14(1).
- Gould, M. D., Bonart, J. (2016). *Queue Imbalance as a One-Tick-Ahead Price Predictor in a Limit Order Book.* Market
  Microstructure and Liquidity 2(2).
- Newey, W. K., West, K. D. (1987). *A Simple, Positive Semi-definite, Heteroskedasticity and Autocorrelation Consistent
  Covariance Matrix.* Econometrica 55(3).
- Stoikov, S. (2018). *The Micro-Price: A High-Frequency Estimator of Future Prices.* Quantitative Finance 18(12).
