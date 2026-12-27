# Factor study

A strategy that trades every few seconds pays more in fees than the [order-flow forecast](order-flow.md) is worth. A
position held for a week pays the same fees once a week. This study asks which of the usual slower ideas still make
money in crypto perpetuals after all costs: factor models, momentum and trend following, mean reversion, fundamentals
and the carry trade.

**Summary.** Several of them did, in both periods, but none beyond doubt. The primary strategy, an equal-weight blend of
a boosted-tree factor model, time-series trend and a cash-and-carry trade, returned 11.7% a year after costs over the 29
months of the holdout, with a Sharpe ratio of 0.99 and a maximum drawdown of 5.7%. Over the same months Bitcoin fell 5%,
and a volume-weighted basket of the traded contracts lost about half its value. In excess of Treasury bills the blend
made 7.6% a year, with a 95% interval from −2% to +17%. I keep testing it on new data and would not invest on this
evidence. Cross-sectional momentum was worth little, mean reversion lost money, and the carry trade stopped paying.

Two notes belong to this one: [overfitting and selection bias](overfitting.md), and the [forward test](forward-test.md).
The tables between the result markers are written by `orpflow report` from `reports/research/*.json`.

## Data and rules

The sample covers every perpetual against USDT that Binance has listed since 2020: hourly bars, every funding payment,
and the matching spot pairs, all from Binance's public archive. Delisted contracts stay in the sample up to their last
trade. That matters, because 177 of the 695 had stopped trading by November 2026, LUNA and FTT among them. Of the 695,
597 were liquid enough to enter the universe at some point, 124 of those since delisted. Contracts on shares,
commodities, stablecoins and indices are excluded.

| | |
|---|---|
| Universe | Re-selected every day: the 100 contracts with the highest typical volume over the last 30 days, with at least 30 days of history and 5 million dollars a day |
| Timing | Signals use prices up to 00:00 UTC. Orders fill at the average price of the hour from 01:00 to 02:00, and take at most a tenth of what trades in it |
| Portfolios | Long and short, equal dollars on both sides, beta neutral by a 60-day estimate. Smaller positions in more volatile coins. One seventh is renewed each day. Scaled to an expected volatility of 15% a year |
| Costs | Taker fee of 5 bps (10 on spot), half the spread, price impact, and funding as it was actually paid. Shorts are perpetuals, so nothing has to be borrowed. A delisted contract is closed at the average index price of its last half hour, which is how Binance settles it |
| Capital | One million dollars, held constant. A yearly return is the mean daily return times 365, and drawdowns are measured on the sum of daily returns |
| Hurdle | Excess returns, Sharpe ratios and intervals are measured over Treasury bills on the whole capital, as if the margin earned nothing |

Spread and impact vary by contract and day. I calibrated the spread model on quotes of 173 contracts on 14 days of 2023
and 2024 and checked it against live quotes of 354 contracts. The impact model was calibrated on live order books. There
are no order books for the years before 2023, so those years carry a surcharge. The parameters are in
`config/factors.toml`; the calibration scripts and their data are not in the repository.

Development starts on 1 October 2020 and ends on 30 June 2024. The holdout runs from July 2024 to November 2026. The
boosted trees need a year of data before their first forecast, so they and the blends that use them start in July 2021.

The published results were computed with Python 3.12, NumPy 2.5.5, SciPy 1.18.1 and LightGBM 4.7.0.

## Strategies tested

Definitions and signs come from published work, and only from results that cover the time before the holdout.

| Idea | Expected to outperform | Source |
|---|---|---|
| Momentum | Coins that rose over the last three weeks | Liu et al. (2022) |
| | Coins close to their four-week high | Fičura (2023) |
| | Coins with strong technical indicators | Fieberg et al. (2025), questioned by Pang and Wang (2026) |
| Funding carry | Coins with low funding | [Study on GitHub](https://github.com/OctopusTakopi/funding-rate-alpha) |
| Low risk | Coins with low realized volatility; coins without an extreme day | Lee and Wang (2024); Grobys and Junttila (2021) |
| Taker imbalance | Coins that takers bought more than they sold over the last week | Anastasopoulos (2025) |
| Fundamentals | High fees relative to market value; growing fees; low token issuance | To (2023) |
| Mean reversion | Last week's losers; yesterday's losers on quiet volume | Bianchi et al. (2022) |
| Trend following | Each of the 30 most traded coins, long after a rise and short after a fall; the whole market or cash | Moskowitz et al. (2012); Han et al. (2026) |
| Cash and carry | Holding a coin and shorting its perpetual while a week's funding is above 20% a year (10% for BTC and ETH), until it is below half of that | He et al. (2024) |

The seven price factors are also combined in three ways:

- **Equal weights**: a quarter each for momentum, funding carry, low risk and taker imbalance.
- **Linear model**: each factor weighted by what it has earned so far in daily cross-sectional regressions.
- **Boosted trees** (LightGBM): a forecast of next week's return from the cross-sectional ranks of 38 inputs, the seven
  factors among them. The trees are refitted every quarter, on past data only.

## What was decided before the holdout was opened

The single factors, both trend rules, the carry trades and a first blend were committed before any of them was run
(`c900014`). I added the boosted trees, the trend rule over four horizons, the weekly reversal and the fundamentals
while looking at development results, about 130 configurations in all.

Then I named one **primary** strategy: a third of the capital each in the boosted trees, the four-horizon trend rule and
the cash-and-carry trade in ten coins. It uses nothing but Binance data. Equal thirds leave no weights to tune. They are
not equal parts of the risk, because the carry trade hardly moves, so the trees and the trend rule each carry about half
of it. The daily results of those two correlate 0.05 in development and 0.15 in the holdout, which is the reason for
holding both.

That choice was made with the development results in view. The blend registered first has a Sharpe ratio of 0.4 over the
same three years. The holdout is a fairer test, although 29 months can only confirm a Sharpe ratio above 1.3.

The promotion rule is the one of the order-flow study, applied to excess returns. The primary strategy missed two of its
three conditions before the holdout was opened: its deflated Sharpe ratio (DSR) was 0.70, with 0.95 required, and its
probability of backtest overfitting (PBO) was 0.40, with at most 0.20 allowed. The rule could therefore not promote it,
whatever the holdout showed. The holdout was still worth opening, because it measures how much of the profit is left.
The two corrections below changed these values slightly, to those shown [in the table](#does-it-pass).

I saw the average funding of BTC, ETH and DOGE in the holdout years while checking the data, so the carry trade is not a
blind test.

### Independent checks

I had two checks made before opening the holdout, both by AI agents. Neither replaces a review by an outside expert,
which the study has not had.

The first rebuilt the strategies from the written description, without access to the code. Its daily returns correlate
1.00 (trend), 1.00 (taker imbalance), 0.98 (boosted trees) and 0.92 (cash and carry) with those of the study. It also
exposed a bug, since corrected: rounding noise gave different ranks to contracts with identical funding. The second
looked for look-ahead bias and for errors in prices, costs and accounting. It found none, but it missed the two errors
listed in the next section.

### Corrections after the holdout was opened

I recomputed the holdout twice, each time to correct an error and with nothing else changed.

| Date | Correction | Effect on the holdout | Earlier results |
|---|---|---|---|
| 23 Dec 2026 | The simulated carry trade could sell a contract without being able to buy enough of the coin. Both legs now trade together, in the size the thinner market allows | Primary strategy from 11.3% to 11.7% a year, excess return from 7.2% [−2.5, 17.0] to 7.6% [−2.1, 17.3] | `fe095f5` |
| 24 Dec 2026 | One delisted contract had ended three weeks early, and delisted contracts are now settled at the index average instead of the last trade ([details](overfitting.md#which-contracts-and-when)) | Primary strategy −0.03 points a year, boosted trees −0.4 | `cec6b2d` |

In development the first correction cost the primary strategy 0.1 points a year. The second added 0.5 to it and 1.5 to
the boosted trees, which react to a small change in their data much as they do to a new random seed.

## Results

Net returns are after every cost. The third column counts development from July 2021, when the boosted trees and the
blend begin, so that all rows cover the same days.

<!-- RESULT factors -->
| net a year | dev | dev from Jul 2021 | Sharpe, dev | holdout | excess, holdout [95% CI] | Sharpe, holdout | max drawdown, holdout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Combinations* |  |  |  |  |  |  |  |
| **Blend: boosted trees, trend, cash and carry** | +17.2% | +17.2% | 1.86 | +11.7% | +7.6% [−2, +17] | 0.99 | −5.7% |
| Blend plus fundamentals | +16.4% | +16.4% | 1.99 | +10.5% | +6.4% [−2, +15] | 0.95 | −4.6% |
| First blend: equal weights, 28-day trend, cash and carry | +15.1% | +6.5% | 1.64 | +9.8% | +5.8% [−4, +15] | 0.78 | −6.7% |
| Factor model, boosted trees | +34.2% | +34.2% | 2.01 | +17.2% | +13.1% [−9, +35] | 0.85 | −19.7% |
| Factor model, linear | +10.5% | +4.4% | 0.50 | +23.0% | +19.0% [+1, +37] | 1.37 | −11.3% |
| Factor model, equal weights | +14.0% | +0.7% | 0.77 | +16.9% | +12.9% [−5, +31] | 0.96 | −12.4% |
| *Momentum and trend* |  |  |  |  |  |  |  |
| Cross-sectional momentum, three weeks | +3.3% | −8.0% | 0.05 | +3.1% | −1.0% [−17, +15] | −0.08 | −14.2% |
| Distance to the four-week high | +3.3% | −10.0% | 0.05 | +9.1% | +5.0% [−11, +21] | 0.40 | −15.7% |
| Technical trend indicators | +8.0% | −2.9% | 0.37 | +15.1% | +11.0% [−6, +28] | 0.84 | −16.2% |
| Market or cash, by trend | +39.6% | +27.0% | 0.99 | +11.8% | +7.7% [−26, +42] | 0.31 | −21.2% |
| Time-series trend, 28 days | +20.4% | +13.8% | 1.18 | +10.9% | +6.8% [−13, +26] | 0.45 | −15.1% |
| Time-series trend, 7 to 56 days | +19.1% | +11.8% | 1.05 | +15.8% | +11.7% [−7, +31] | 0.78 | −12.0% |
| *Other factors* |  |  |  |  |  |  |  |
| Funding carry | +10.1% | +2.9% | 0.48 | +20.3% | +16.3% [−1, +34] | 1.18 | −20.3% |
| Low volatility | −8.7% | −8.1% | −0.76 | +0.5% | −3.6% [−22, +14] | −0.26 | −28.2% |
| Low maximum daily return | −14.1% | −13.8% | −1.15 | −25.3% | −29.4% [−47, −12] | −2.08 | −63.1% |
| Taker buy imbalance, one week | +21.0% | +13.5% | 1.20 | +19.8% | +15.7% [−2, +34] | 1.09 | −11.3% |
| *Fundamentals* |  |  |  |  |  |  |  |
| Fundamentals, three factors | +10.0% | +13.0% | 0.51 | +6.3% | +2.2% [−16, +20] | 0.15 | −16.5% |
| Value: fees to market cap | −11.6% | −11.6% | −0.98 | +1.6% | −2.4% [−21, +17] | −0.16 | −25.1% |
| Fee growth | +8.0% | +8.0% | 0.19 | −2.9% | −7.0% [−25, +11] | −0.49 | −31.4% |
| Low token issuance | +9.8% | +12.7% | 0.49 | +9.9% | +5.9% [−12, +24] | 0.41 | −19.1% |
| *Mean reversion* |  |  |  |  |  |  |  |
| Mean reversion, one week | −16.8% | −11.3% | −1.30 | −21.0% | −25.1% [−42, −8] | −1.95 | −79.2% |
| Mean reversion, one day, quiet volume | −56.4% | −56.5% | −4.66 | −32.2% | −36.2% [−50, −22] | −3.43 | −78.6% |
| *Cash and carry* |  |  |  |  |  |  |  |
| Cash and carry, BTC and ETH | +10.5% | +4.7% | 5.30 | +1.3% | −2.7% [−3, −2] | −5.37 | −0.5% |
| Cash and carry, ten coins | +9.2% | +3.6% | 4.02 | +0.6% | −3.4% [−5, −2] | −3.12 | −1.3% |
| *For comparison* |  |  |  |  |  |  |  |
| Market basket, long only | +46.5% | +13.7% | 0.58 | −8.5% | −12.6% [−91, +66] | −0.20 | −86.2% |
<!-- /RESULT -->

![Cumulative net return of the blend and its parts, and of Treasury bills](figures/factors.svg)

All three factor models made money in both periods, but the boosted trees did not keep their lead. They were far ahead
in development. In the holdout they made 17.2% a year against 16.9% for equal weights, and the linear model did better
than both. The linear model is the only one of the 24 strategies whose interval lies above zero, and one such case among
24 is about what chance would give.

Taker imbalance is the most consistent single factor. Coins that takers have been buying tend to beat the others over
the following days. It earned 21% a year in development and 20% in the holdout, although half of the development gain
came in the first nine months; from July 2021 on it made 13.5% a year. Taker imbalance and the four-horizon trend rule
are the only two of these ideas that beat Treasury bills in every calendar year.

Three-week momentum was worth little in either period. The technical indicators, another way of ranking coins against
each other, lost money from July 2021 to June 2024 and then did as well as the trend rules in the holdout. Following
each coin's own trend, long and short, made money in both periods.

Mean reversion lost in every form. Last week's losers did not bounce back. They went on to trail last week's winners,
slightly in development and clearly in the holdout, so the weekly version lost money even before costs. The one-day
version earned 5% a year before costs in development and 2% in the holdout, and it trades so often that costs take 34%
to 61% of the capital a year.

The cash-and-carry trade earned nearly all of its 9% a year in 2020, 2021 and the first half of 2024. In 2022 and 2023
it already made less than Treasury bills, and in the holdout it made 0.6% a year. Funding was rarely high enough to open
it. It collected 1% of the capital a year instead of 12%, costs took more than that, and Treasury bills paid 4%.

Being cheap relative to the fees that users pay did not help, and fee growth did not repeat. Coins that issue few new
tokens did better in both periods, but not significantly.

The market basket is the universe weighted by volume, mostly BTC and ETH, with the same number of dollars in it every
day. With gains and losses compounded it lost 49% over the holdout, which is much worse than the row suggests. Bitcoin
alone fell 5% over those months, and Ether 52%. For the blend compounding makes little difference, 12.0% a year instead
of 11.7%.

### Does it pass?

<!-- RESULT factor_gate -->
|  | Sharpe, dev | DSR | PBO | excess, holdout [95% CI] | verdict |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Blend: boosted trees, trend, cash and carry** | 1.86 | 0.73 | 0.35 | +7.6% [−2, +17] | rejected |
| Factor model, boosted trees | 2.01 | 0.81 | 0.35 | +13.1% [−9, +35] | rejected |
| Blend plus fundamentals | 1.99 | 0.80 | 0.35 | +6.4% [−2, +15] | rejected |
| Fundamentals, three factors | 0.51 | 0.05 | 0.35 | +2.2% [−16, +20] | rejected |
<!-- /RESULT -->

No. The two development conditions were known to fail, and the holdout condition fails as well, because the interval of
the excess return includes zero.

The DSR in this table counts the 130 configurations that were run. The PBO compares all 24 strategies with each other,
from September 2022, when the youngest of them begins. The [note on overfitting](overfitting.md) counts the whole
reconstructed search instead, and compares the settings of one idea at a time, so its values differ.

### Year by year

<!-- RESULT factor_years -->
| net a year (Sharpe) | Blend | Boosted trees | Time-series trend | Cash and carry | Equal weights |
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

No component is steady. The blend made 17% to 20% a year until the end of 2023 and 6% to 13% since. Equal weights earned
nothing from 2022 to the middle of 2024, between two good stretches, and lost money in 2026. The 2020 row covers only
October to December. Those months were exceptional for momentum, taker imbalance, equal weights and the trend rules, so
a backtest that starts in 2020 flatters these ideas.

## Where the results come from

This section describes the registered strategies. Parts of it were first computed on 26 December 2026, after the holdout
had been opened. Nothing was changed because of it.

### Single factors, with the others held constant

Every day the returns of all contracts are regressed on the seven factors and the market at once, in the manner of Fama
and MacBeth (1973). The table shows how many standard errors the average premium of each factor is away from zero,
before costs.

<!-- RESULT factor_premia -->
| t-statistic of the premium | dev | holdout | both |
| --- | ---: | ---: | ---: |
| Taker buy imbalance | +2.8 | +2.5 | +3.8 |
| Low funding | +0.7 | +3.0 | +2.4 |
| Distance to the four-week high | +1.6 | +0.4 | +1.5 |
| Technical trend indicators | +0.3 | +1.6 | +1.2 |
| Low volatility | −0.5 | −0.0 | −0.4 |
| Low maximum daily return | +0.8 | −1.1 | −0.1 |
| Three-week momentum | −0.3 | −1.5 | −1.2 |
<!-- /RESULT -->

Taker imbalance is the only factor with a clear premium in both periods. Whether enough of it is left after costs is
another question.

### The boosted trees

The rank IC is the correlation, across contracts, between the forecast and the return of the following week net of the
market. The table also shows that return for each fifth of the forecast, and what the long and the short positions
earned net of the market, before costs.

<!-- RESULT factor_forecast -->
| boosted trees | rank IC [95% CI] | lowest fifth | second | third | fourth | highest fifth | long side, a year | short side, a year |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | 0.035 [0.020, 0.050] | −0.41% | −0.38% | −0.15% | +0.26% | +0.30% | +25% | +18% |
| holdout | 0.039 [0.021, 0.057] | −0.82% | −0.27% | −0.12% | −0.04% | +0.61% | +14% | +10% |
<!-- /RESULT -->

The rank IC did not fade out of sample. It is as high in the holdout as in development, the interval stays clear of
zero, and the return rises from one fifth to the next in both periods. The profit did fade. Before costs and net of the
market, the two sides together earned about 24% a year against 43% in development, partly because the portfolio was
smaller (1.11 dollars of positions per dollar of capital instead of 1.47). Both sides contribute, although the split
between them moves by several points with the definition of the market.

The next table shows which coins the model likes best and least, by the average rank of some inputs in the top and the
bottom fifth of the forecast.

<!-- RESULT factor_leanings -->
| mean rank, −1 to +1 | long, dev | short, dev | long, holdout | short, holdout |
| --- | ---: | ---: | ---: | ---: |
| Funding, last week | −0.19 | +0.20 | −0.11 | +0.16 |
| Taker imbalance of the perpetual, four weeks | +0.23 | −0.17 | +0.29 | −0.14 |
| Taker imbalance of the spot pair, four weeks | +0.20 | −0.18 | +0.18 | −0.15 |
| Return, four weeks | +0.19 | −0.06 | +0.18 | −0.10 |
| Return, one week | +0.09 | +0.07 | +0.11 | −0.00 |
| Volatility, four weeks | +0.07 | +0.01 | +0.12 | +0.10 |
<!-- /RESULT -->

It buys coins that takers have been buying for weeks and whose funding is low. It sells coins where the buyers of the
perpetual pay a high funding rate although the buying has dried up. The combination matters, as the return of the
following week net of the market shows:

<!-- RESULT factor_rises -->
| return last week | low imbalance, dev | middle imbalance, dev | high imbalance, dev | low imbalance, holdout | middle imbalance, holdout | high imbalance, holdout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| low | −0.19% | +0.21% | −0.01% | −0.60% | −0.57% | −0.83% |
| middle | −0.54% | +0.03% | +0.13% | −0.23% | −0.20% | +0.29% |
| high | −0.93% | −0.23% | +0.52% | −0.19% | +0.23% | +0.94% |
<!-- /RESULT -->

Coins that rose with buyers behind them went on to beat the market in both periods. Coins that rose without them fell
behind, clearly in development and barely in the holdout. A ranking by past return alone mixes the two cases.

What each group of inputs contributes can be read from the variants of the model:

<!-- RESULT factor_inputs -->
| Sharpe ratio of the boosted trees | dev | holdout |
| --- | ---: | ---: |
| as registered | 2.01 | 0.85 |
| without taker imbalance | 1.52 | 0.43 |
| without funding | 1.58 | −0.08 |
| without prices | 1.09 | 1.88 |
| prices only | 0.91 | −1.22 |
| with fundamentals added | 1.83 | 0.60 |
<!-- /RESULT -->

In development every group helped. In the holdout funding and taker imbalance did the work and the price inputs cost
money.

### Costs, size and concentration

<!-- RESULT factor_costs -->
| holdout, a year | price | funding | fees | spread | impact | net | turnover a day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blend | +13.0% | +1.4% | −1.7% | −0.5% | −0.6% | +11.7% | 9% |
| Boosted trees | +21.0% | +2.3% | −3.4% | −1.1% | −1.7% | +17.2% | 18% |
| Time-series trend | +17.1% | +0.9% | −1.5% | −0.3% | −0.4% | +15.8% | 8% |
| Cash and carry | +1.0% | +1.0% | −0.2% | −0.1% | −1.0% | +0.6% | 1% |
<!-- /RESULT -->

The blend trades 9% of its capital a day, about 34 times its capital a year. The next table splits the net return of the
boosted trees by the size of the contract.

<!-- RESULT factor_sizes -->
| net a year, by volume rank | dev | holdout |
| --- | ---: | ---: |
| 1 to 20 | +8.1% | +3.3% |
| 21 to 50 | +5.8% | +2.3% |
| 51 to 100 | +22.5% | +12.5% |
<!-- /RESULT -->

About 70% of the profit of the boosted trees comes from the contracts ranked 51 to 100 by volume, where costs are
hardest to estimate. The three groups add up to more than the model earned. The difference was lost on contracts that
had just left the hundred.

<!-- RESULT factor_concentration -->
| blend | dev | holdout |
| --- | ---: | ---: |
| contracts traded | 267 | 514 |
| of them with a profit | 57% | 54% |
| ten best contracts, share of the net profit | 48% | 78% |
| ten worst contracts, share of the net profit | −31% | −45% |
| ten best days, share of the net profit | 31% | 49% |
| largest net position in one coin, share of the capital | 9% | 11% |
<!-- /RESULT -->

As in most long-short portfolios, a few positions decide the result. No limit is set for a single coin beyond the
volatility weights. The worst day of one contract cost the boosted trees 2.2% of their capital in development and 2.1%
in the holdout.

### Who is on the other side

Perpetual futures are a zero-sum game before fees: what one side makes, the other side loses, and the exchange charges
both. A strategy that keeps making money therefore needs somebody who keeps losing it and has a reason to. It also has
to do something for that money that others would rather not do. Binance does not publish accounts, so this is my reading
of the literature and of the data. I did not observe who trades.

<!-- RESULT factor_parts -->
| points of the blend, a year | price, holdout | funding, holdout | costs, holdout | net, holdout | net, dev |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boosted trees | +7.0% | +0.8% | −1.8% | +6.0% | +11.8% |
| Time-series trend | +5.7% | +0.3% | −0.7% | +5.3% | +4.0% |
| Cash and carry | +0.3% | +0.3% | −0.3% | +0.4% | +1.4% |
| Blend | +13.0% | +1.4% | −2.8% | +11.7% | +17.2% |
<!-- /RESULT -->

Half of the profit of the blend comes from the trees and almost half from the trend rule. Carry adds next to nothing.
Most of it is a gain in price and little is funding.

**Cash and carry** is paid by traders with leveraged long positions. A perpetual gives them several times their capital
in exposure without a loan or an expiry date, and funding is the price of that. Schmeling et al. (2023) trace the large
gap between crypto futures and spot prices to small investors who chase the trend and want leverage, and to a shortage
of capital that takes the other side. The strategy is paid for taking that side, together with the risk of margin calls
when prices jump.

<!-- RESULT factor_funding -->
| a year | 2021 | 2022 | 2023 | 2024 | 2025 | 2026, to November |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bitcoin | +30.6% | +4.2% | +7.9% | +11.9% | +5.1% | +3.4% |
| Median contract | +44.2% | +3.2% | +10.6% | +16.0% | +4.6% | +4.2% |
| Treasury bills | +0.0% | +2.0% | +5.1% | +5.0% | +4.1% | +3.7% |
| Contract-days on which longs paid | 88% | 63% | 84% | 88% | 67% | 66% |
<!-- /RESULT -->

The first two rows are what a long position paid in funding. In 2021 it was 31% a year on Bitcoin while Treasury bills
paid nothing. In 2025 and 2026 it was close to the yield of Treasury bills, which leaves nothing for whoever takes the
other side. He et al. (2024) also find that the gaps shrink over time. This is why the carry trade stopped paying.

**The trend rule** is paid by people who trade against a move that is not over. After the collapses of Terra and FTX in
2022 large investors sold and small ones bought (Cornelli et al. 2023), and by then about three quarters of the users of
crypto apps had probably lost money on their first purchase (Auer et al. 2022). Leverage adds sellers who have no
choice. On the way up, the other side is whoever takes a profit early. The rule is paid for patience: it buys what has
already risen, sells what has already fallen, and once went 217 days without a new high.

**The boosted trees** are paid by those who sell into steady buying. Buying is spread over weeks, in line with what is
known for shares, where large orders are split into many small ones (Tóth et al. 2015). A market maker who sells to
these buyers earns the spread and wants to be flat again soon, so the quote has no reason to reflect next week. On the
short side the trees sell coins whose buyers pay high funding although the buying has dried up. They are paid for
holding small, volatile coins for a week, which market makers do not want to do and large funds cannot do at their size.

An explanation is only worth something if it could be wrong. These are five things that should follow from it:

| If the explanation is right | In the data |
|---|---|
| Leverage is expensive when small investors rush in, and gets cheaper as more capital takes the other side. | Yes. Funding on Bitcoin fell from 31% a year in 2021 to about the yield of Treasury bills in 2025 and 2026. |
| The trend rule earns most when leveraged positions are closed by force. | Yes. The [five worst weeks](#risk) of the market brought 33 of the 74 points that it has made since July 2021. In the next three it lost 5. |
| Taker buying goes on after the signal, whichever exchange it is measured on. | Yes. From one week to the next its rank correlation across coins is 0.55 in development and 0.50 in the holdout. [Measured on Bybit](forward-test.md#one-test-on-another-exchange), the signal works as well. |
| The profit shrinks with size, so large funds stay away. | Yes. The Sharpe ratio of the trees falls from 0.85 with one million dollars to 0.36 with fifty. |
| Small traders overpay for coins with extreme days, as they do for lottery tickets, so avoiding those coins pays. | No. It lost 25% a year in the holdout. |

I made these comparisons after the results were known, so they support the explanation less than a forecast would.

The nearest thing to a measurement comes from Hyperliquid, where every account is public. Jia et al. (2026) follow
730,000 of them from March 2025 to June 2026. On the ten most traded contracts, people who trade by hand lost 1.11
billion dollars: 725 million in fees, 226 million in forced liquidations and 154 million in their other trades. Market
makers gained 208 million. Each trade is valued two hours later, so these figures say who loses in general and not who
pays for positions held for days.

I expect the trend and the buying to stay for a while. The people who pay have reasons that do not go away with one bad
year, and the profit is too small or too uncomfortable for most of those who could compete for it. That is an argument
and not evidence, and carry shows how such a profit ends. The [forward test](forward-test.md) will show whether I am
right.

## Sensitivity

Each row changes one choice. None of these variants was a candidate.

<!-- RESULT factor_variants -->
| Sharpe ratio | blend, dev | blend, holdout | boosted trees, dev | boosted trees, holdout |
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

The result survives doubled costs, another trading hour, other weights and slower rebalancing. It does not survive a
book that is renewed every day, or a smaller universe: with the 50 most traded contracts almost nothing is left in the
holdout. With 200 contracts the blend is better in both periods. That is a lead for the [forward test](forward-test.md)
and not a finding, because it was one of 17 checks.

At 10 million dollars the Sharpe ratio of the blend in the holdout is 0.82, and at 50 million 0.58. The second number is
optimistic. The price impact was calibrated for orders below 10,000 dollars, and orders of 250,000 dollars would need
about twice as much.

## Risk

<!-- RESULT factor_figures -->
| dev / holdout | Blend | Blend, 200 contracts † | Boosted trees | Linear model | Taker imbalance | Time-series trend | Fundamentals | Momentum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Net return a year | +17.2% / +11.7% | +18.2% / +19.2% | +34.2% / +17.2% | +10.5% / +23.0% | +21.0% / +19.8% | +19.1% / +15.8% | +10.0% / +6.3% | +3.3% / +3.1% |
| Volatility a year | 7.5% / 7.7% | 7.4% / 7.8% | 15.4% / 15.4% | 15.3% / 13.9% | 15.4% / 14.4% | 15.8% / 15.0% | 14.4% / 14.2% | 14.4% / 12.6% |
| Sharpe ratio, in excess of T-bills | 1.86 / 0.99 | 2.02 / 1.95 | 2.01 / 0.85 | 0.50 / 1.37 | 1.20 / 1.09 | 1.05 / 0.78 | 0.51 / 0.15 | 0.05 / −0.08 |
| Sharpe ratio, T-bills not subtracted | 2.30 / 1.52 | 2.46 / 2.48 | 2.22 / 1.12 | 0.69 / 1.66 | 1.37 / 1.38 | 1.21 / 1.06 | 0.69 / 0.44 | 0.23 / 0.24 |
| Sortino ratio | 2.98 / 1.48 | 3.21 / 3.12 | 3.19 / 1.23 | 0.74 / 2.07 | 1.82 / 1.62 | 1.57 / 1.19 | 0.72 / 0.21 | 0.07 / −0.11 |
| Calmar ratio | 4.11 / 2.05 | 3.97 / 4.53 | 2.28 / 0.87 | 0.43 / 2.03 | 1.39 / 1.76 | 1.48 / 1.32 | 0.39 / 0.38 | 0.08 / 0.22 |
| Max drawdown | −4.2% / −5.7% | −4.6% / −4.2% | −15.0% / −19.7% | −24.6% / −11.3% | −15.1% / −11.3% | −12.9% / −12.0% | −25.4% / −16.5% | −43.4% / −14.2% |
| Longest drawdown, days | 86 / 167 | 93 / 87 | 156 / 256 | 660 / 179 | 209 / 149 | 217 / 197 | 600 / 403 | 1138 / 347 |
| Worst month | −2.3% / −4.1% | −3.7% / −3.3% | −5.0% / −11.6% | −13.2% / −7.5% | −10.4% / −5.8% | −5.8% / −4.3% | −11.8% / −7.2% | −14.3% / −9.0% |
| Best month | +4.2% / +5.2% | +5.2% / +6.1% | +10.1% / +9.9% | +10.4% / +11.0% | +12.3% / +6.6% | +10.4% / +9.3% | +9.3% / +7.1% | +12.6% / +5.2% |
| Positive months | 72% / 69% | 78% / 83% | 69% / 62% | 62% / 66% | 67% / 72% | 71% / 59% | 62% / 59% | 53% / 48% |
| Daily value at risk, 95% | 0.52% / 0.60% | 0.58% / 0.54% | 1.17% / 1.15% | 1.15% / 1.07% | 1.18% / 1.01% | 1.21% / 1.20% | 1.21% / 1.20% | 1.14% / 1.04% |
| Daily expected shortfall, 95% | 0.75% / 0.85% | 0.76% / 0.81% | 1.55% / 1.83% | 1.67% / 1.54% | 1.71% / 1.65% | 1.79% / 1.58% | 1.77% / 1.78% | 1.67% / 1.52% |
| Profit factor | 1.38 / 1.24 | 1.41 / 1.43 | 1.36 / 1.17 | 1.10 / 1.28 | 1.22 / 1.22 | 1.19 / 1.16 | 1.10 / 1.07 | 1.03 / 1.04 |
| Beta to the market | −0.01 / −0.05 | −0.02 / −0.05 | −0.01 / −0.07 | −0.04 / −0.06 | −0.02 / −0.07 | 0.01 / −0.08 | −0.00 / −0.01 | −0.01 / −0.05 |
| Correlation with the market | −0.13 / −0.40 | −0.15 / −0.40 | −0.06 / −0.29 | −0.18 / −0.29 | −0.12 / −0.30 | 0.03 / −0.32 | −0.02 / −0.02 | −0.05 / −0.23 |
| Alpha to the market, a year | +14.1% / +7.0% | +15.1% / +14.5% | +31.1% / +12.2% | +8.4% / +18.2% | +19.4% / +14.9% | +16.3% / +10.8% | +7.6% / +2.1% | +1.1% / −1.6% |
| Skewness | 0.49 / 0.12 | 0.34 / 0.35 | 0.23 / −0.13 | 0.22 / 0.09 | 0.20 / −0.13 | 0.20 / 0.40 | −0.25 / −0.10 | −0.13 / −0.27 |
| Kurtosis (normal: 3) | 5.7 / 5.0 | 5.0 / 6.0 | 4.1 / 5.4 | 5.5 / 7.6 | 5.2 / 6.6 | 5.6 / 5.1 | 5.2 / 6.2 | 6.9 / 5.5 |
<!-- /RESULT -->

† Noticed through a check that included the holdout, so its holdout figures are not evidence. See [strategy by
strategy](overfitting.md#strategy-by-strategy).

The usual Sharpe ratio of a futures portfolio does not subtract Treasury bills, because the collateral earns them. These
notes use a stricter version that subtracts them from the whole capital. For the blend in the holdout the two are 1.52
and 0.99.

The factor portfolios hold as many dollars long as short on every day, the trend rule only on average. In the holdout
all of these strategies except fundamentals still leaned against the market, with a correlation of −0.2 to −0.4 and a
beta of −0.05 to −0.08. As the market fell, this explains 0.6 of the blend's 7.6 points of excess return. I have not
studied why the hedge was incomplete.

The table below shows the eight worst weeks of the market since the blend began.

<!-- RESULT factor_crashes -->
| worst 7 days of the market | market | blend | boosted trees | time-series trend |
| --- | ---: | ---: | ---: | ---: |
| 6 May to 12 May 2022 | −51.8% | +2.6% | −2.7% | +10.4% |
| 8 Jun to 14 Jun 2022 | −34.5% | +2.5% | +3.1% | +4.4% |
| 31 Jan to 6 Feb 2026 | −31.3% | +2.9% | +1.7% | +7.0% |
| 30 Jul to 5 Aug 2024 | −30.3% | +2.2% | +1.8% | +4.9% |
| 17 Jan to 23 Jan 2022 | −29.4% | +1.4% | −1.5% | +5.8% |
| 8 Nov to 14 Nov 2022 | −25.9% | +0.1% | +1.0% | −0.8% |
| 17 Dec to 23 Dec 2024 | −20.9% | +0.1% | +2.4% | −2.1% |
| 6 Oct to 12 Oct 2025 | −20.6% | +0.8% | +4.9% | −2.5% |
<!-- /RESULT -->

The blend made money in all eight. The simulation keeps every position, though. In a crash an exchange may close winning
positions by force, because the losing side cannot pay (auto-deleveraging), so the real result could have been worse.

## Profit by account size

The same strategies were run with less money. Orders respect the exchange's minimum of 5 dollars (20 for ETH and 100 for
BTC, as Binance announced in November 2023) and are whole multiples of it. Capital is held constant: gains are withdrawn
and losses refilled.

<!-- RESULT factor_accounts -->
| holdout: profit a year (max drawdown) | $10,000 | $100,000 | $500,000 | $1,000,000 |
| --- | ---: | ---: | ---: | ---: |
| Blend | +$1,202 (−$538) | +$12,109 (−$5,570) | +$59,149 (−$28,174) | +$116,490 (−$56,885) |
| Blend, 2x positions | +$2,428 (−$1,077) | +$24,016 (−$11,163) | +$116,487 (−$56,882) | +$227,963 (−$115,413) |
| Blend, 200 contracts † | +$1,987 (−$418) | +$19,777 (−$4,234) | +$97,108 (−$21,199) | +$192,386 (−$42,480) |
| Blend, 200 contracts †, 2x positions | +$3,923 (−$856) | +$39,298 (−$8,459) | +$192,384 (−$42,480) | +$378,064 (−$85,179) |
| Boosted trees | +$1,881 (−$1,942) | +$18,357 (−$19,403) | +$88,452 (−$97,733) | +$171,732 (−$196,509) |
| Taker imbalance | +$2,141 (−$1,063) | +$20,969 (−$10,884) | +$101,561 (−$55,447) | +$198,061 (−$112,512) |
| Time-series trend | +$1,633 (−$1,182) | +$16,084 (−$11,888) | +$79,696 (−$59,729) | +$158,200 (−$119,920) |
| Fundamentals | +$714 (−$1,571) | +$6,953 (−$16,032) | +$32,772 (−$81,438) | +$62,543 (−$164,747) |
| Momentum | +$396 (−$1,391) | +$3,703 (−$14,006) | +$16,707 (−$70,558) | +$30,615 (−$141,974) |
<!-- /RESULT -->

<!-- RESULT factor_calendar -->
| blend, profit in dollars | $10,000 | $100,000 | $500,000 | $1,000,000 |
| --- | ---: | ---: | ---: | ---: |
| 2021, July to December | +$981 | +$9,737 | +$47,230 | +$92,545 |
| 2022 | +$2,076 | +$20,550 | +$101,028 | +$199,672 |
| 2023 | +$1,841 | +$18,236 | +$89,079 | +$175,205 |
| 2024 | +$829 | +$8,359 | +$39,800 | +$77,139 |
| 2025 | +$1,341 | +$13,826 | +$67,898 | +$134,253 |
| 2026, January to November | +$1,249 | +$12,205 | +$60,007 | +$118,396 |
| Total | +$8,317 | +$82,913 | +$405,042 | +$797,210 |
<!-- /RESULT -->

The amount hardly matters up to a million dollars. A small account moves prices less, and the minimum order sizes cost
it next to nothing.

Doubling the positions doubles gain and loss without choosing anything new, so it adds no overfitting. The strict Sharpe
ratio even rises, from 0.99 to 1.22 in the holdout, because the Treasury bills are subtracted only once. The account
then holds 1.3 times its capital on average and 2.4 times at most, so a crash or the failure of the exchange would hit
twice as hard.

To estimate the next twelve months, I drew years from the holdout with a block bootstrap.

<!-- RESULT factor_outlook -->
| next twelve months, $100,000 | 5th percentile | median | 95th percentile | chance of a loss | max drawdown, median (95th percentile) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blend, as in the holdout | −$1,771 | +$12,043 | +$26,081 | 8% | −$4,938 (−$9,816) |
| Blend, half the excess return | −$5,788 | +$8,026 | +$22,065 | 17% | −$5,667 (−$11,816) |
| Blend, 2x positions, as in the holdout | −$3,739 | +$23,874 | +$52,008 | 8% | −$9,911 (−$19,720) |
| Blend, 2x positions, half the excess return | −$13,710 | +$13,904 | +$42,037 | 20% | −$11,810 (−$24,859) |
<!-- /RESULT -->

If the next year resembles the holdout, the blend loses money in 8% of the cases. If only half of the excess return
comes back, it does so in 17%. Half is a precaution, not an estimate, but strategies chosen among many usually do worse
afterwards.

## Limitations

- Twenty-nine months can only confirm a strategy with a Sharpe ratio above 1.3.
- I ran about 130 configurations on development data and chose the primary strategy among them.
- I designed the study in December 2026, knowing roughly what the crypto market had done. The signs come from earlier
  papers, but the choice of ideas cannot be fully blind.
- Costs are modeled. The model rests on order books from 2023 and 2024 and on 37 minutes of live books in December 2026,
  not on real orders. For 2020 to 2022 the surcharge is a guess.
- There is no forced closing in the simulation: no liquidation, no auto-deleveraging, no margin for the short leg of the
  carry trade, and no failure of the exchange itself.
- Another set of random seeds changes the Sharpe ratio of the trees by 0.03 in development and 0.15 in the holdout.
- The free sources of fundamentals revise their figures. About a third of the daily fee totals have changed by more than
  a tenth since they were first published. CoinMetrics data is licensed for non-commercial use.

## Tried on development days and dropped

- A linear model on the same 38 ranks. Its Sharpe ratio was −0.2 to 0.1 in development, where the trees reach 2. In the
  holdout, opened later, it was the other way round: 1.4 to 1.6 against 0.85.
- Fundamentals as additional inputs of the trees. No improvement.
- Single inputs as strategies of their own: the losers of the last two weeks, unusually quiet coins, coins that move
  more than the market. All of them lose. Taker imbalance over four weeks instead of one did as well as the original in
  development (a Sharpe ratio of 1.16 against 1.20) but not in the holdout, opened later (0.63 against 1.09).
- Other tree sizes, numbers of trees, training windows, horizons and refit dates. Their Sharpe ratios range from 1.5 to
  2.3.

## References

- Anastasopoulos, A. (2025). *Three Essays on Order Flow and Cryptocurrency Returns.* PhD thesis, University of Guelph.
- Auer, R., Cornelli, G., Doerr, S., Frost, J., Gambacorta, L. (2022). [*Crypto Trading and Bitcoin Prices: Evidence
  from a New Database of Retail Adoption.*](https://www.bis.org/publ/work1049.htm) BIS Working Paper 1049.
- Bianchi, D., Babiak, M., Dickerson, A. (2022). *Trading Volume and Liquidity Provision in Cryptocurrency Markets.*
  Sveriges Riksbank Working Paper 413.
- Cornelli, G., Doerr, S., Frost, J., Gambacorta, L. (2023). [*Crypto Shocks and Retail
  Losses.*](https://www.bis.org/publ/bisbull69.htm) BIS Bulletin 69.
- Fama, E. F., MacBeth, J. D. (1973). *Risk, Return, and Equilibrium: Empirical Tests.* Journal of Political Economy
  81(3).
- Fieberg, C., Liedtke, G., Poddig, T., Walker, T., Zaremba, A. (2025). *A Trend Factor for the Cross Section of
  Cryptocurrency Returns.* Journal of Financial and Quantitative Analysis 60(7).
- Fičura, M. (2023). [*Impact of Size and Volume on Cryptocurrency Momentum and
  Reversal.*](https://wp.ffu.vse.cz/pdfs/wps/2023/01/03.pdf) FFA Working Paper 3/2023.
- [*Funding Rates as a Cross-Sectional Factor in Perpetual
  Futures.*](https://github.com/OctopusTakopi/funding-rate-alpha) Unreviewed study on GitHub. Only its results up to
  2023 were used.
- Grobys, K., Junttila, J. (2021). *Speculation and Lottery-like Demand in Cryptocurrency Markets.* Journal of
  International Financial Markets, Institutions and Money 71.
- Han, C., Kang, B., Ryu, J. (2026). *Momentum in the Cryptocurrency Market: A Comprehensive Analysis under Realistic
  Assumptions.* Review of Asset Pricing Studies.
- He, S., Manela, A., Ross, O., von Wachter, V. (2024). [*Fundamentals of Perpetual
  Futures.*](https://arxiv.org/abs/2212.06888) Preprint.
- Jia, R., Moallemi, C. C., Wang, S., Zeng, X. (2026). [*Who Loses and Why? Market Microstructure of Perpetual
  Futures.*](https://doi.org/10.4230/LIPIcs.AFT.2026.36) Extended abstract, Advances in Financial Technologies 2026.
- Lee, S. S., Wang, M. (2024). *Variance Decomposition and Cryptocurrency Return Prediction.* Draft of January 2024.
- Liu, Y., Tsyvinski, A., Wu, X. (2022). *Common Risk Factors in Cryptocurrency.* Journal of Finance 77(2).
- Moskowitz, T. J., Ooi, Y. H., Pedersen, L. H. (2012). *Time Series Momentum.* Journal of Financial Economics 104(2).
- Pang, Z., Wang, Y. (2026). [*The Cryptocurrency Trend Factor Revisited.*](https://arxiv.org/pdf/2611.01951) Preprint.
- Schmeling, M., Schrimpf, A., Todorov, K. (2023). [*Crypto Carry.*](https://www.bis.org/publ/work1087.htm) BIS Working
  Paper 1087.
- To, A. (2023). *Essays on Asset Management and Crypto Asset Pricing.* PhD thesis, EDHEC.
- Tóth, B., Palit, I., Lillo, F., Farmer, J. D. (2015). *Why Is Equity Order Flow So Persistent?* Journal of Economic
  Dynamics and Control 51.
