# Forward test

The [factor study](factors.md) ended with a candidate and no proof. The only evidence that can settle the question is
data that did not exist when I chose the strategies. This note says which strategies are being tested on the months
after November 2026, when they count as approved or rejected, and what has been done about the two weakest points of the
study, its cost model and its dependence on one exchange.

The rules were committed on 24 December 2026, before the tests they describe were run. The exact wording is kept in the
[committed plan](plan-2026-12-24.md), word for word. This note explains the same rules in plainer language. If the two
ever differ, the plan counts.

**Status on 30 December 2026.** No month has been evaluated yet. The first decision comes with the data up to the end of
May 2027. Of the five nights planned for the cost measurement, the first and the third have been recorded, and the
second and the fourth were missed. The result is due in January 2027. The Bybit test is done.

## The two strategies

The test covers the primary strategy, and the same blend on the 200 most traded contracts. The parts of the blend, the
linear model, taker imbalance, fundamentals and momentum are reported next to them for reference. No process has to run
in the meantime. When Binance has published a month, three commands update the data and evaluate the new days only, in
about a quarter of an hour:

```bash
orpflow panel --last-month YYYY-MM   # the newest month that Binance has published
orpflow fundamentals
orpflow follow
```

I looked more closely at the 200-contract version after opening the holdout, so what follows is only a hint. In its
favor, its boosted trees keep a Sharpe ratio above 1 with tripled costs, lose little when every trade is a day late, and
earn on long and short positions alike. Against it, 10 of its 628 contracts bring in more than half of the profit. The
contracts beyond the first hundred, which make the whole difference, earned 22% a year in the holdout but only 4% in
development.

## When it is decided

Anyone who looks at a result every month will see a good one sooner or later. A worthless strategy would look confirmed
at the 95% level in some month of the first year in 18% of all cases. So the results are shown every month but decided
on only four dates, with the data up to the end of May 2027, November 2027, May 2028 and November 2028.

- **Approved** if, on one of these dates, the mean excess return over Treasury bills is positive with 98.5% confidence.
  If neither strategy were worth anything, one of them would still pass on one of the dates in 5% of cases.
- **Rejected** if it trails Treasury bills on one of the dates from November 2027 on, or if its drawdown exceeds 12% at
  any time, even after an approval. That is twice the largest drawdown so far.
- **Not confirmed** if neither has happened by November 2028. Going on would take a new rule and new data.

Until then nothing changes: no setting, no signal, no list of contracts. Every run also recomputes the days already
published and reports any that moved. An approval does not trigger any trading. It is the condition for considering real
money at all, starting with a small account that measures actual fills. The numbers of the rule are in `[decision]` of
`config/factors.toml`, and `orpflow follow` applies it.

The test is slow, and for a long time a missing approval says little. These probabilities come from a simulation:

| True Sharpe ratio | Approved within 6 months | 12 | 18 | 24 | Rejected by mistake |
|---:|---:|---:|---:|---:|---:|
| 2.0 | 20% | 45% | 64% | 77% | 3% |
| 1.5 | 12% | 27% | 41% | 53% | 8% |
| 1.0 | 6% | 14% | 21% | 28% | 21% |
| 0 | 1% | 2% | 3% | 3% | |

## What trading really costs

Every result of the factor study rests on a cost model, and the forward test uses the same model, so it cannot reveal
whether the model is right. To check it, I record the twenty best prices on both sides of the order book for every
contract that one of the two strategies traded in November 2026, from 01:00 to 02:00 UTC, on five nights between 25 and
31 December 2026. The orders of November, for a capital of one million dollars, are then priced twice: with the recorded
books, cut into twelve slices, and with the cost model for the same nights. The nights of 28 and 30 December were missed
because the recording did not start. They are not made up at another hour, so there will be three nights at most.

If trading turns out to be more expensive than the model says, the forward test uses the higher costs. If it turns out
cheaper, nothing changes. This is settled once, in January 2027, before the first decision.

## One test on another exchange

Taker imbalance is measured on Binance's perpetuals, and both the boosted trees and the blend lean on it. Is it a
property of the coins, or of that exchange? There was a reason to ask. Measured on Binance's own spot market, the same
signal had a Sharpe ratio of −0.05 in the holdout, against 1.09 on the perpetuals. On the contracts that have both, the
difference since 2022 has a t-statistic of 1.2, which is within the range of chance.

The test runs the registered strategy with nothing changed but the source of its signal, the dollars that takers bought
and sold on Bybit each day, added up from every trade that Bybit has published. Contracts, prices and costs stay those
of Binance. BTC, ETH, SOL, XRP and DOGE are left out because their files are a quarter of the total. I committed the
criterion and a prediction first: the Bybit version would earn something after costs and would not be worth
significantly less than the Binance version, with two chances in three, and would make 8% to 16% a year.

The test was run once, on 24 December 2026:

<!-- RESULT factor_bybit -->
| 2022 to 2026 | signal from Binance | signal from Bybit |
| --- | ---: | ---: |
| Net a year [95% CI] | +14.4% [+1, +28] | +22.7% [+10, +36] |
| Sharpe ratio | 0.71 | 1.29 |
| Net a year, until June 2024 | +9.6% | +13.5% |
| Net a year, since July 2024 | +19.1% | +31.7% |
| Positive years, of 5 | 5 | 5 |
| Confidence that it earns anything |  | above 99.9% |
| Binance minus Bybit, a year [95% CI] |  | −8.3% [−19, +2] |
| Confidence that it is worth less |  | 5.9% |
| Correlation of the two signals, by day |  | 0.565 |
| Correlation of the daily results |  | 0.686 |
| Contracts a day, of 100 | 91 | 91 |
<!-- /RESULT -->

The signal is not specific to Binance. Built from the trades of another exchange it ranks the contracts only moderately
alike, and the strategy still made money in all five years, although in 2023 no more than Treasury bills. My prediction
was right about the outcome and about how similar the two versions are, and wrong about the level: 23% a year against an
expected 8% to 16%.

That the Bybit version did better is not a finding. The difference has a t-statistic of 1.6, on data I had already used,
so the strategies keep the Binance signal. Nor does the test say much about luck. Both versions share the same price
history, so for the most part they are lucky or unlucky together.

The data are 35 billion trades on 202,869 days of 553 contracts. Of the hundred contracts a day, five were left out by
plan, and about three were not listed on Bybit or not for a full month yet. Nearly half a contract a day is missing
because of a rule committed before the test: a day on which the two exchanges disagree on the price is dropped, and so
is a contract on which that happens on more than one day in ten. This hit ON, which is a different asset on Bybit,
trading at 60 to 90 dollars instead of ten cents, and AIA, which agrees on 89% of its days. The sums of 25 files, the
signal, the daily results and the statistics were recomputed with separate code and agree.

## Ideas on hold

The search already amounts to 62 independent trials. With about fifty more, the corrected p-value of the blend would
rise from 0.035 to about 0.05, even if none of the new ones were any good. So the years 2020 to 2026 are closed to
further searching. A new idea is written down here with its date. It may be tested once, with the prediction committed
beforehand, on months that came after it was written or on data from outside the study. It then counts as one more
trial.

| Written | Idea | Where it came up | What could test it |
|---|---|---|---|
| 2026-12-24 | The trend rule before 2020 | The archive has spot prices of 178 coins from 2017 to 2019 that were never loaded | Those years, once |
| 2026-12-24 | Coins that only Bybit lists | 95 contracts in June 2025, of which 13 traded five million dollars a day | Nothing yet: too few are liquid |
| 2026-12-24 | Taker imbalance summed over exchanges | The Bybit test | New months |
| 2026-12-24 | Taker imbalance from Bybit in place of Binance | It did better in the Bybit test, within the range of chance | New months |
| 2026-12-24 | Resting orders instead of crossing the spread | The order-flow study: resting saves about 2 bps | Live order books. No signal is involved |
| 2026-12-24 | The walk-forward allocation that maximizes past return | It made money in the holdout without anybody mixing it, though less than the blend at the same leverage | New months |
