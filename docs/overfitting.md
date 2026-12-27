# Overfitting and selection bias

I chose the primary strategy of the [factor study](factors.md) from about 130 configurations, so its backtest is biased
upwards. This note estimates how much of the result could be luck from trying that many strategies, and whether the
choice of contracts improved it.

**Summary.** After a correction for all 272 configurations of the reconstructed search, the blend and the boosted trees
beat Treasury bills with p-values of about 0.04. That is a narrow pass, and it depends on details: only 10 of the 33
variants of the blend stay below 0.05, and their median is 0.11. It is much more certain that the two earn something at
all. Taker imbalance probably earns more than zero (p = 0.034) but not demonstrably more than Treasury bills. For trend
following the evidence is weaker, and momentum, mean reversion and fundamentals show none. The contracts were selected
without hindsight, which matters a good deal: on the most traded contracts of November 2026 the boosted trees would have
shown 30% a year in the holdout instead of 17%.

I committed the method before computing the first of these numbers (`04dda33`, `d39c56c`), but after the holdout had
been opened. The selection-bias test, the scenarios with higher costs, the regression on the market and the row for 200
contracts were added later.

The analysis was checked twice, in the same way as [the study itself](factors.md#independent-checks). The first check
set out to break it. It found no look-ahead bias, but it did find that the cross-validation covered an easier period,
that one PBO used fewer days than stated, and that several claims were too strong. The second recomputed the statistics,
the risk figures, the accounts and the walk-forward allocation with separate code and got the same numbers, apart from a
wrong label on the Sharpe ratios of single years. All of this is corrected here.

## Reconstructing the search

`orpflow trials` runs the search again over all six years, as far as its data were kept, and adds the neighboring
settings that could as well have been chosen: 272 configurations in twelve families, 76 of them single inputs sorted in
both directions. Their daily returns are published in `reports/research/factors_trials.parquet`. Four fundamentals are
missing: revenue, value locked and its growth, and size. The best of them had a Sharpe ratio of 1.0 in development,
which is not near the top.

<!-- RESULT factor_search -->
| the whole search |  |
| --- | ---: |
| Configurations | 272 |
| Effective number of independent trials | 62 |
| PBO, July 2021 to June 2024, 1095 days | 0.24 |
| PBO, July 2021 to November 2026, 1978 days | 0.07 |
| Range of the two if the sample begins up to 17 months later | 0.11 to 0.58; 0.01 to 0.11 |
| The two without blends and boosted trees | 0.42; 0.48 |
| Share of cases in which the best of one half trails T-bills on the other | 0.07 |
| The same without blends and boosted trees | 0.55 |
| Median Sharpe ratio of the pick, in and out of sample | 2.24, 1.80 |
| Rank correlation of Sharpe ratios, development against holdout | 0.61 |
| The same among blends and boosted trees only | −0.15 |
| Mean holdout Sharpe ratio of the 20 with about 2 in development | 1.00 |
<!-- /RESULT -->

PBO is the probability of backtest overfitting (Bailey et al. 2017). The days are cut into 16 blocks and the best
configuration on one half of them is picked. It counts as overfitted if it does no better than the median on the other
half. The later the sample begins, the less development data is left and the more the estimate moves.

On all days the PBO of the whole search is low (0.07), because the blends and boosted trees beat the rest in almost any
half of the days. On development days alone it is 0.24, above my own limit of 0.20. Among the other ideas past
performance is no guide: the best pick is overfitted in almost half of the cases, and trails Treasury bills in more than
half.

The rank correlation of 0.61 between the Sharpe ratios of the two periods comes mostly from weak strategies that stayed
weak. Among the blends and boosted trees it is −0.15, so development results did not tell which of them was best. The 20
configurations with a Sharpe ratio of about 2 in development, all of them blends or boosted trees, averaged 1.0 in the
holdout.

## Strategy by strategy

<!-- RESULT factor_confidence -->
|  | settings | PBO | pick trails T-bills | Sharpe, dev | DSR | DSR, effective trials | Sharpe, holdout | p, dev | p, holdout | p, all days | p, against zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blend | 33 | 0.08 | 0.00 | 1.86 | 0.64 | 0.81 | 0.99 | 0.057 | 0.065 | 0.035 | < 0.001 |
| Blend, 200 contracts † | 33 | 0.08 | 0.00 | 2.02 | 0.74 | 0.88 | 1.95 | 0.028 |  |  |  |
| Boosted trees | 26 | 0.32 | 0.00 | 2.01 | 0.73 | 0.87 | 0.85 | 0.028 | 0.118 | 0.036 | 0.005 |
| Linear model | 9 | 0.80 | 0.59 | 0.50 | 0.03 | 0.08 | 1.37 | 1.000 | 0.015 | 0.797 | 0.388 |
| Equal weights | 9 | 0.80 | 0.59 | 0.77 | 0.08 | 0.19 | 0.96 | 0.993 | 0.094 | 0.877 | 0.527 |
| Taker imbalance | 25 | 0.42 | 0.04 | 1.20 | 0.29 | 0.49 | 1.09 | 0.488 | 0.040 | 0.157 | 0.034 |
| Time-series trend | 20 | 0.50 | 0.14 | 1.05 | 0.20 | 0.37 | 0.78 | 0.687 | 0.111 | 0.465 | 0.157 |
| Fundamentals | 21 | 0.56 | 0.22 | 0.51 | 0.03 | 0.09 | 0.15 | 1.000 | 0.401 | 1.000 | 0.969 |
| Momentum | 24 | 0.65 | 0.52 | 0.05 | 0.00 | 0.01 | −0.08 | 1.000 | 0.557 | 1.000 | 1.000 |
| Funding carry | 9 | 0.88 | 0.27 | 0.48 | 0.03 | 0.08 | 1.18 | 1.000 | 0.035 | 0.919 | 0.586 |
| Cash and carry | 10 | 0.00 | 0.02 | 4.02 | 1.00 | 1.00 | −3.12 | 0.596 | 1.000 | 0.994 | 0.101 |
| Mean reversion | 13 | 0.00 | 1.00 | −1.30 | 0.00 | 0.00 | −1.95 | 1.000 | 0.992 | 1.000 | 1.000 |
<!-- /RESULT -->

† Found through a check of the primary strategy that included the holdout. Its holdout result was the reason to look at
it, so its values with holdout days are left out. Only new months can confirm it.

- **PBO** compares the settings within one family, on development days. A value near one half means that the settings
  are interchangeable and that fine-tuning is luck. It does not mean that the strategy is worthless. The next column
  addresses that: it is the share of cases in which the selected setting trailed Treasury bills on the other days.
  Trials that begin after July 2021 are left out of both.
- **DSR** is the deflated Sharpe ratio on development days, against all 272 trials (Bailey and López de Prado 2014).
  Many trials are alike, and by chance they do as well as 62 independent ones, which gives the second value. The
  promotion rule asks for 0.95. I measure luck by the sampling error of a Sharpe ratio. The paper measures it by the
  spread of the Sharpe ratios across trials. In this search that spread runs from a carry trade to a daily reversal that
  loses half its money every year, which would raise the bar to a Sharpe ratio of 4.0, and every strategy that still
  beats Treasury bills would get 0.00.
- **p** is the chance that the best of all trials would look this good if none of them beat Treasury bills (Romano and
  Wolf 2016). It needs no assumption about how similar the trials are. "All days" uses all six years, as if the holdout
  had been searched too. "Holdout" uses the holdout alone, without a correction, so it is a fair test only for the
  blend, the one strategy that was named in advance. For the blend, Fisher's method combines the development and holdout
  p-values into 0.025.
- **p, against zero** is the same test on all days with an easier question: does the strategy earn anything at all? It
  was added after the second check and is not part of the promotion rule.

The two values below 0.05 on all days are narrow passes. The setup of the bootstrap hardly moves them, but details of
the strategy do:

<!-- RESULT factor_neighbors -->
| p, all days | as registered | other hours, other weights | held 3 days | held 14 days | 50 contracts | median of all variants | variants below 0.05 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blend | 0.035 | 0.02 to 0.14 | 0.20 | 0.16 | 0.79 | 0.11 | 10 of 33 |
| Boosted trees | 0.036 | 0.02 to 0.26 | 0.26 | 0.20 | 1.00 | 0.13 | 8 of 26 |
<!-- /RESULT -->

Before the second correction of the data both had 0.05. Taker imbalance owes much to its first months. Counted from July
2021, where the boosted trees begin, its value rises to 0.76.

The cash-and-carry trade passes the DSR and fails the p-value. Its development returns had a DSR of 1.00, because the
DSR treats days as independent. Funding stays high or low for months, and once that is taken into account its p-value is
0.60. It has trailed Treasury bills ever since.

## Placebo, cross-validation, delay and cost tests

<!-- RESULT factor_attempts -->
| boosted trees, 2021 to 2026 | Sharpe before trading costs | after all costs |
| --- | ---: | ---: |
| Walk-forward, as traded | 2.25 | 1.49 |
| Cross-validation: 9 full paths | 2.02 [1.71, 2.23] | 1.36 [1.08, 1.54] |
| Cross-validation: 45 pairs of left-out periods | 2.07 [−0.00, 3.82] | 1.31 [−0.57, 3.33] |
| Placebo: 40 models on a shuffled target | 0.06 [−0.89, 1.32] | −1.05 [−1.97, 0.32] |
<!-- /RESULT -->

In the placebo test the same model is fitted on returns that were assigned to the wrong contracts. On average it should
earn nothing before costs, and a clearly positive average would point to an error in the code. The median placebo has a
Sharpe ratio of 0.06 before trading costs, and the best of the 40 reaches 1.32, against 2.25 for the real model. The
brackets in the table are the lowest and the highest value.

The cross-validation is combinatorial and purged (López de Prado 2018). The trading days are cut into ten parts, and for
each of the 45 pairs the model is fitted without the pair and then forecasts it. Days whose target overlaps with a
left-out part are dropped, and so are the four weeks after it. Fitted this way the model does slightly worse than it did
as traded, and it beats Treasury bills in 44 of 45 cases.

Development was first computed with no later day in memory. With all six years loaded, every daily result of every
strategy comes out the same, to the last published digit.

An advantage that leaked from the next day would vanish if trades came a day late. The decay is gradual instead:

<!-- RESULT factor_delays -->
| Sharpe ratio, by delay | on time | 1 day | 2 days | 3 days | 5 days | 7 days | 14 days |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blend | 1.47 | 1.25 | 1.17 | 1.07 | 0.71 | 0.20 | −0.25 |
| Blend, 200 contracts † | 1.99 | 1.76 | 1.68 | 1.58 | 1.23 | 0.79 | 0.35 |
| Boosted trees | 1.49 | 1.26 | 1.11 | 0.95 | 0.59 | 0.18 | −0.19 |
| Taker imbalance | 1.22 | 0.95 | 0.69 | 0.53 | 0.41 | 0.52 | 0.63 |
| Time-series trend | 1.00 | 0.92 | 0.96 | 0.99 | 0.87 | 0.49 | 0.07 |
<!-- /RESULT -->

Small coins are hard to price. The next table shows what would be left if every fee, spread and price impact were larger
than the model says.

<!-- RESULT factor_cost_scales -->
| holdout, net a year (Sharpe ratio) | costs as modeled | 2x | 3x | 5x |
| --- | ---: | ---: | ---: | ---: |
| Blend | +11.7% (0.99) | +8.8% (0.62) | +6.0% (0.26) | +0.4% (−0.47) |
| Blend, 200 contracts † | +19.2% (1.95) | +15.8% (1.51) | +12.4% (1.07) | +5.6% (0.19) |
| Boosted trees | +17.2% (0.85) | +11.0% (0.45) | +4.9% (0.05) | −7.4% (−0.75) |
| Taker imbalance | +19.8% (1.09) | +13.3% (0.64) | +6.8% (0.19) | −6.2% (−0.71) |
| Time-series trend | +15.8% (0.78) | +13.6% (0.64) | +11.4% (0.49) | +7.0% (0.20) |
<!-- /RESULT -->

## Which contracts, and when

A backtest also flatters its strategy if it knows which coins would survive, or if it runs on the coins that are popular
today. In this study every day has its own universe, built from the contracts that traded then and their volume until
then. A contract that was delisted stays in until its last trade.

<!-- RESULT factor_facts -->
| on the first day of | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| contracts in the universe | 68 | 100 | 100 | 100 | 100 | 100 |
| delisted by November 2026 | 17 | 27 | 20 | 14 | 8 | 2 |
<!-- /RESULT -->

To measure what this is worth, I ran the same strategies with one thing changed at a time and refitted the boosted trees
each time.

<!-- RESULT factor_bias -->
| net a year, dev / holdout | as published | survivors only | most traded in Nov 2026 | with shares and commodities | listed for 180 days | 10% lost at each delisting |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blend | +17.2% / +11.7% | +16.5% / +12.0% | +12.3% / +13.0% | +16.3% / +10.5% | +11.8% / +10.6% | +17.1% / +11.1% |
| Boosted trees | +34.2% / +17.2% | +34.1% / +20.5% | +17.1% / +30.3% | +31.7% / +14.0% | +17.8% / +18.3% | +33.9% / +16.8% |
| Linear model | +10.5% / +23.0% | +8.9% / +25.4% | −5.4% / +43.3% | +10.6% / +19.6% | −19.5% / +28.3% | +10.1% / +22.8% |
| Taker imbalance | +21.0% / +19.8% | +17.8% / +22.4% | +16.7% / +21.6% | +21.5% / +17.0% | +3.8% / +16.4% | +20.6% / +19.3% |
| Time-series trend | +19.1% / +15.8% | +16.6% / +14.4% | +21.7% / +7.0% | +19.1% / +15.6% | +18.9% / +11.2% | +19.1% / +15.7% |
| Fundamentals | +10.0% / +6.3% | +10.4% / +7.9% | +7.8% / +6.9% | +9.9% / −1.1% | +10.5% / +7.7% | +9.7% / +5.7% |
| Momentum | +3.3% / +3.1% | −1.0% / +3.7% | +16.1% / +12.5% | +3.1% / +3.8% | −1.8% / +2.5% | +3.1% / +2.8% |
| Blend, 200 contracts † | +18.2% / +19.2% | +17.4% / +21.8% |  |  |  | +17.8% / +18.5% |
<!-- /RESULT -->

The first two changes are the classic mistakes. On the hundred most traded contracts of November 2026 the boosted trees
appear to make 30% a year in the holdout instead of 17%, the linear model 43% instead of 23%, and momentum, which is
worth nothing, 13%. The trend rule would have made 7% instead of 16%, so the blend would have gained only 1.3 points. In
development the same list would have halved the boosted trees, because most of those contracts did not exist yet.

Dropping only the delisted contracts does less harm here. The portfolios sell as much as they buy, and a coin on its way
out is a good one to sell. In the holdout it adds up to 3.4 points a year, except for the trend rule, which loses 1.4.
In development it takes up to 4.3 points away.

The next two are choices. Shares and commodities were excluded before the first strategy was run (`c900014`), and that
helped: with them the blend would have made 10.5% in the holdout. A rule that only accepts contracts older than 180 days
halves what the boosted trees made in development, mostly because they have less to learn from: in 2020 two contracts in
three were younger than that. Taker imbalance loses most of its development gain. In the holdout the rule matters less.

The last column charges an extra 10% on every position that is open when a contract ends. This costs the blend half a
point a year in the holdout. Contracts that no longer trade contributed 1.9 of its 17.2 points in development and none
of its 11.7 in the holdout, so the result does not depend on them.

Four questions about the list of contracts remain:

- **Is it complete?** 177 contracts had ended by November 2026. For 122 of them an announcement or a news report was
  found, mostly read in search results and not on the original page. For 47 more there is only a tracker page with the
  same date, and for 8 nothing. One contract had ended on the wrong day, which has been corrected.
- **Who decided what counts as a coin?** Shares, commodities and indices were excluded by hand, for what they are and
  not for how they performed. Three shares now use the tickers of former coins, and one of them, ANT, would have entered
  the universe in December 2026. All three were excluded before any day of that month was looked at.
- **What about the fundamentals?** They have a bias that cannot be removed. The source of the fees covers 28% of the
  universe among coins that still trade, and 8% among those that are gone. What is known about a coin today depends on
  its survival.
- **What about other exchanges?** Binance is itself a survivor. Its data say nothing about the exchanges that failed.

## Walk-forward allocation

I put the blend together after seeing the development results. To check how much the result owes to that, three rules
choose an allocation on the first day of each month, from past returns alone. The first two divide the money among ten
of the twelve families. The blends, which mix the others, and the single inputs are left out, and within a family all
configurations are held in equal parts, so that no setting has to be picked. The third is what a naive search would do:
it may choose any of the 272 configurations.

<!-- RESULT factor_machines -->
|  | net a year | excess [95% CI] | Sharpe | max drawdown | Sharpe, holdout |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal weights in every family with a positive past excess return | +7.2% | +3.3% [−2, +9] | 0.51 | −7.7% | 0.91 |
| Highest past return within the risk limits | +18.5% | +14.6% [−0, +30] | 0.88 | −18.3% | 0.99 |
| The same, paying the bill rate on leverage | +14.6% | +10.8% [−4, +26] | 0.65 | −19.9% | 0.75 |
| Best single configuration so far | +2.7% | −1.2% [−2, −0] | −1.84 | −0.8% | −5.37 |
<!-- /RESULT -->

The rule that maximizes past return within the risk limits earned 18.5% a year since November 2021. It always uses its
maximum of twice the capital. In the holdout it has a Sharpe ratio of 0.99, against 1.22 for the blend with doubled
positions. Choosing from past returns alone also made money, but it did worse than the blend, and the families
themselves were my choice. Futures need only margin, and the coins of the carry trade fit into the capital, so no
borrowing cost is charged. With the bill rate charged on the leverage, the Sharpe ratio falls to 0.75.

The naive rule puts everything into the configuration with the best record so far. That was the carry trade in BTC and
ETH in every single month, long after it had stopped paying.

## References

- Bailey, D. H., Borwein, J., López de Prado, M., Zhu, Q. J. (2017). *The Probability of Backtest Overfitting.* Journal
  of Computational Finance 20(4).
- Bailey, D. H., López de Prado, M. (2014). *The Deflated Sharpe Ratio.* Journal of Portfolio Management 40(5).
- López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley, chapter 12.
- Romano, J. P., Wolf, M. (2016). *Efficient Computation of Adjusted p-Values for Resampling-Based Stepdown Multiple
  Testing.* Statistics & Probability Letters 113.
