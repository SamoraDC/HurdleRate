# Architecture

HurdleRate asks what can be known about the next move of Binance USD-M perpetuals, and what is
left of it after latency, queues and fees. The order-flow part has two halves that share one
engine. Research replays recorded ticks. A live service runs the same code on the current market,
on paper, and keeps checking what research concluded. The [factor study](#the-factor-study) works
on daily data and has its own, much simpler path.

```
 Binance archive                                  Binance WebSockets
 (daily tick files)                               (book ticker, trades)
        │                                                 │
 python/orpflow/data                              crates/live
 verify, convert, store                           parse, put back in order, persist, serve
        │                                                 │
        │  crates/py (PyO3)                               │
        └────────────────►  crates/core  ◄────────────────┘
                features · forecast · strategy · orders
                risk · simulated exchange · ledger · cost analysis
        ┌────────────────┘               └────────────────┐
 python/orpflow/studies                           HTTP API, SQLite
 reports/research/*.json                          reports/generate.py → README
```

| Path | Role |
|---|---|
| `crates/core` | Deterministic trading engine. No clock, no threads, no I/O. |
| `crates/py` | Python bindings: arrays in, arrays out. No behaviour of its own. |
| `crates/live` | Paper-trading service `orpflow-live`. |
| `python/orpflow` | Data ingestion, model fitting, studies, statistics. |
| `python/orpflow/factors` | The factor study: daily data of every contract, signals, portfolios, costs. |
| `config` | Instruments, research sample, study parameters, frozen models, live settings. |
| `reports` | Research results and the generator of the live table in the README. |
| `legacy` | The previous system (Rust, OCaml, Python), kept for reference. Not built. |

## Why one engine

A backtest is only evidence about the code that ran in it. If production computes features
or decides in other code, the backtest says nothing about it, and small differences stay
hidden until they cost money. Here `Engine::on_event(time, event)` is the only entrance for
both halves, so the same events produce the same orders to the last bit.

Rust does this job. Python is used where people explore: fitting and statistics. See
[ADR 001](adr/001-multi-language-architecture.md) for what was removed and why.

## One event, step by step

`crates/core/src/engine.rs`, in this order:

1. **Exchange.** Orders and cancels that arrived before this event take effect against the
   last quote known then. After that, the event itself may fill resting orders.
2. **Ledger and cost analysis.** Fills are booked with exact integer arithmetic and assigned
   to their parent order.
3. **Features.** The event updates order-flow memories that decay with time, not with the
   number of ticks.
4. **Decision**, every 100 ms at most. Mark to market, check the drawdown, forecast, ask the
   strategy what it wants working, compare that with what is working, and send the
   difference through the risk checks.

A new order only reaches the simulated book after the configured latency. It never sees the
quote that caused it unless that quote is still there when it arrives.

## The simulated exchange

The market does not react to our orders, so results only hold for sizes that are small next
to the displayed depth. Wherever the data leaves a choice, the less favourable one is taken
(`crates/core/src/exchange.rs`):

- A resting order joins the queue behind everything displayed at its price. The queue ahead
  shrinks with trades. Cancellations are assumed to happen behind us, unless the displayed
  size no longer allows it.
- Only the best bid and ask are known. An order resting behind them has no known priority
  and starts last when its price becomes the best.
- Size displayed at the touch can be used once. The recorded market never saw our trade and
  goes on showing the size, so an unchanged level has nothing left for us.
- Within a millisecond, trades come before quotes: a trade carries the time of the book
  change it caused.

## Risk controls

Every order passes `Risk::check` in the same process, before it can reach the exchange.

| Control | Effect |
|---|---|
| Position limit | Counts orders in flight as if they had filled. |
| Order size, price band, order rate | Refuse the order. |
| Quote age | No trading on stale quotes. Trades and quotes come over separate connections, and one can die alone. |
| Drawdown | Loss from the equity peak trips the kill switch. Peak and switch survive restarts. |
| Kill and pause | Close the position and stop. `resume` does not release a kill; `rearm` does. |
| Shabbat | Positions are closed before the pause begins. During it nothing is sent and nothing can fill. |

An order that only reduces the position is not refused for its size, for the position limit
or by the kill switch, and its price band is measured from the touch. A limit can therefore
never lock a position in.

## What the tests guarantee

| Property | Where |
|---|---|
| Changing the future changes nothing before it | `crates/core/tests/causality.rs` |
| Same events, same bits | `crates/core/tests/causality.rs` |
| Every fill was possible: latency, price, queue, displayed size | `crates/core/tests/fills.rs` |
| The position limit holds for random strategies, latencies and interruptions | `crates/core/tests/limits.rs` |
| Equity equals initial + realized + unrealized − fees, to the last digit | `crates/core/tests/limits.rs`, `ledger.rs` |
| Pause, kill, drawdown, dead feed and Shabbat do what they say | `crates/core/tests/controls.rs` |
| Bad data and bad configuration are refused or ignored, never a panic | `crates/core/tests/input.rs` |
| A planted signal is found, and noise is not | `crates/core/tests/signal.rs` |
| The service and the backtester produce the same orders from the same events | `crates/live/tests/parity.rs` |
| Reconnects, control commands, restarts, shutdown | `crates/live/tests/service.rs` |
| Missing streams, corrupt times, a locked database, changed settings: noticed, and no false number is published | `crates/live/tests/failures.rs` |

## The factor study

The second study trades once a day, so it needs no tick engine and stays in Python. The path of a
number, by module of `python/orpflow/factors`:

1. `archive`, `panel`, `fundamentals` download the data and reduce them to one row per contract and
   day. A row says apart what was known at midnight and what orders found in the hours after it.
2. `market` loads the rows up to a given day and never a later one. That is how the development
   runs are kept away from the holdout.
3. `signals`, `premia`, `learned`, `trend`, `basis` turn what was known into a view of each
   contract. `portfolio` turns a view into a book without market exposure.
4. `simulate` is the only place where a decision meets a price: a book decided at the end of one
   day is traded in the execution hour of the next. `costs` prices every trade.
5. `study` holds what the strategies share, `strategies` puts each of them together, and `suite` runs
   them on one split. `report` writes the tables. `config/factors.toml` holds all choices.
6. `trials` repeats the whole search, `evidence` tries to break the learned model, `bias` makes the
   usual mistakes on purpose, and `allocate` decides from past results alone. `confidence` judges
   each strategy against all of that, and `evidence_report` writes it down.
7. `decide` says when the strategies named for new months count as approved or rejected. `books`
   records what trading costs in the live books, `bybit` measures one signal with the trades of another
   exchange, and `outside_report` writes both down.

Fits of the learned model are kept in `data/factors/fits` under a hash of everything they depend on, the
data included. Deleting them costs time and changes nothing.

| Property | Where |
|---|---|
| Changing the future changes no signal, feature or forecast before it | `test_factors.py`, `test_factor_models.py` |
| Prices, funding, fees and settlement of a delisted contract add up to results worked out by hand | `test_factors.py` |
| A forecast is only fitted on weeks that were over | `test_factor_models.py` |
| A known premium is found, with the right timing | `test_factors.py` |
| Supply and fees are used only after their delay and after the day they were first published | `test_factor_models.py` |
| Luck is not promoted | `test_factor_report.py` |
| The measures of overfitting know noise from skill, on tables where the truth is known | `test_snooping.py` |
| Among made-up strategies only the one that earns something is believed | `test_factor_evidence.py` |
| The machine that allocates, and the cross-validation, see nothing they should not | `test_factor_evidence.py` |
| New months are decided on four dates only, and what is decided stays | `test_factor_decide.py` |
| Fed with the trades of Binance, the test on Bybit finds no difference | `test_factor_bybit.py` |
| An order pays the prices it takes from the book, and books and model price the same orders | `test_factor_books.py` |

## The live service

One process and one engine thread that owns every book. A *book* is one paper account: one
symbol traded by one execution policy.

- **Feeds.** Two WebSocket connections, no API key, no REST call. Prices and sizes are
  parsed straight into integer ticks and lots.
- **Order of events.** Trades arrive later than the book changes they caused. Taken as they
  arrive, one trade would shorten the simulated queue twice and passive orders would look
  better than they are. Events therefore wait 0.5 s and are processed by exchange time, in
  the order the backtester uses. Fills are computed in exchange time, so the wait does not
  change the simulated latency. What arrives even later is dropped and counted.
- **Gaps.** After a reconnect, or a minute without quotes or without trades of a symbol, the
  features restart from cold and need ten minutes. Meanwhile a book cancels its orders, keeps
  its position and trades nothing. Limits stay active. The engine itself applies the rule, so
  research treats holes in recorded data the same way.
- **State.** Fills, parent orders and the account are written to SQLite in one transaction. A
  write that fails is repeated until it succeeds. A saved account for another contract size is
  refused, not overwritten.
- **Reading.** HTTP handlers see snapshots published four times a second. They never touch an
  engine.

There is no code path that sends a real order. See
[ADR 002](adr/002-paper-trading-only.md).
