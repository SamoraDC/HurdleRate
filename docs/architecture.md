# Architecture

The repository holds two studies of Binance perpetual futures that need very different machinery.

The [order-flow study](order-flow.md) works at the speed of single quotes. It replays recorded ticks through a trading
engine written in Rust, and a live service can run the same engine on the current market, on paper. The [factor
study](factors.md) trades once a day. It needs no tick engine and stays in Python, with a much simpler simulator of its
own.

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
 reports/research/*.json


 Binance archive, FRED, CoinMetrics,
 DefiLlama, Bybit
        │
 python/orpflow/factors ──► reports/research/factors_*.json
```

| Path | Role |
|---|---|
| `crates/core` | Deterministic trading engine. No clock, no threads, no I/O |
| `crates/py` | Python bindings: arrays in, arrays out, no logic of their own |
| `crates/live` | Paper-trading service `orpflow-live` |
| `python/orpflow` | Data ingestion, model fitting, studies, statistics |
| `python/orpflow/factors` | The factor study: daily data of every contract, signals, portfolios, costs |
| `config` | Instruments, research samples, study parameters, frozen models, live settings |
| `reports/research` | Results of both studies. `orpflow report` turns them into the tables and figures of the documentation |
| `legacy` | The first version of the project (Rust, OCaml, Python), kept for reference. Not built |

## One engine for backtest and live trading

A backtest only says something about the code that ran in it. If the live system computes features or makes decisions in
different code, the two can differ without anyone noticing. Here `Engine::on_event(time, event)` is the only way in for
both, so the same events lead to the same orders. A test feeds one made-up market to the service and to the backtester
and requires every fill to be identical.

The engine is written in Rust. Model fitting, statistics and figures are in Python. [ADR
001](adr/001-multi-language-architecture.md) explains why, and what the first version got wrong.

## One event, step by step

`crates/core/src/engine.rs`, in this order:

1. **Exchange.** Orders and cancels that arrived before this event take effect against the last quote known then. After
   that, the event itself may fill resting orders.
2. **Ledger and cost analysis.** Fills are booked in integer arithmetic and assigned to their parent order.
3. **Features.** The event updates order-flow averages that decay with time, not with the number of ticks.
4. **Decision**, at most every 100 ms. Mark to market, check the drawdown, forecast, ask the strategy which orders it
   wants working, compare that with the orders that are working, and send the difference through the risk checks.

A new order reaches the simulated book only after the configured latency. It never sees the quote that caused it unless
that quote is still there when it arrives.

## The simulated exchange

The market does not react to simulated orders, so results only hold for sizes that are small next to the displayed
depth. Wherever the data leaves a choice, the less favorable one is taken (`crates/core/src/exchange.rs`):

- A resting order joins the queue behind everything displayed at its price. The queue ahead shrinks with trades.
  Cancellations are assumed to happen behind the order, unless the displayed size no longer allows it.
- Only the best bid and ask are known. An order resting behind them has no known priority and starts last when its price
  becomes the best.
- Size displayed at the best price can be used once. The recorded market never saw the simulated trade and goes on
  showing the size, so an unchanged level has nothing left.
- Within a millisecond, trades come before quotes, because a trade carries the time of the book change it caused.

## Risk controls

Every order passes `Risk::check` in the same process before it can reach the exchange.

| Control | Effect |
|---|---|
| Position limit | Counts orders in flight as if they had filled |
| Order size, price band, order rate | Refuse the order |
| Quote age | No trading on stale quotes. Trades and quotes come over separate connections, and one can die alone |
| Drawdown | Loss from the equity peak trips the kill switch. Peak and switch survive restarts |
| Kill and pause | Close the position and stop. `resume` does not release a kill; `rearm` does |
| Shabbat | Positions are closed before the weekly pause begins. During it nothing is sent and nothing can fill |

An order that only reduces the position is never refused for its size, for the position limit or by the kill switch, and
its price band is measured from the best price on its side. These limits can therefore not lock a position in. A stale
quote or the order rate can still delay the exit.

## What the tests check

| Property | Where |
|---|---|
| No look-ahead: changing later events does not change anything before them | `crates/core/tests/causality.rs` |
| Deterministic replay, bit for bit | `crates/core/tests/causality.rs` |
| Every fill was possible given latency, price and displayed size | `crates/core/tests/fills.rs` |
| A resting order waits for the queue ahead of it, under each assumption about cancellations | `crates/core/src/exchange.rs` |
| The position limit holds for random strategies, latencies and interruptions | `crates/core/tests/limits.rs` |
| Equity equals initial + realized + unrealized − fees, to the last digit | `crates/core/tests/limits.rs`, `crates/core/src/ledger.rs` |
| Pause, kill switch, drawdown, dead feed and the weekly pause behave as described | `crates/core/tests/controls.rs` |
| Bad data and bad configuration are refused or ignored, without a panic | `crates/core/tests/input.rs` |
| On a planted signal the forecast earns, its opposite loses, and latency never helps | `crates/core/tests/signal.rs` |
| Service and backtester produce the same fills and costs from the same events | `crates/live/tests/parity.rs` |
| Reconnects, control commands, restarts, shutdown | `crates/live/tests/service.rs` |
| Missing streams, corrupt times, a locked database and changed settings are noticed, and no false number is published | `crates/live/tests/failures.rs` |

## The factor study

The path of a number, by module of `python/orpflow/factors`:

1. `archive`, `panel` and `fundamentals` download the data and reduce them to one row per contract and day. A row keeps
   apart what was known at midnight and what orders found in the hours after it.
2. `market` loads the rows up to a given day and never a later one. That is how the development runs are kept away from
   the holdout.
3. `signals`, `premia`, `learned`, `trend` and `basis` turn what was known into a view of each contract. `portfolio`
   turns a view into weights that are dollar neutral and beta neutral by estimate.
4. `simulate` is the only place where a decision meets a price: weights decided at the end of one day are traded in the
   execution hour of the next. `costs` prices every trade.
5. `strategies` puts each strategy together from what `study` provides, and `suite` runs them on one split. `report`
   writes the tables. `config/factors.toml` holds the dates, the universe, risk, costs and the decision rule; the rules
   of each strategy are in `strategies.py`.
6. `trials` reruns the whole search, `evidence` runs the robustness tests, `bias` measures survivorship and selection
   bias, and `allocate` is the walk-forward allocator. `confidence` judges each strategy against the whole search,
   `attribution` describes where the results come from, and `evidence_report` writes it all down.
7. `decide` applies the rule of the [forward test](forward-test.md). `books` records what trading costs in the live
   order books, `bybit` measures one signal on the trades of another exchange, and `outside_report` writes both down.

Fits of the boosted trees are cached in `data/factors/fits` under a hash of everything they depend on, the data
included. Deleting them costs time and changes nothing.

| Property | Where |
|---|---|
| No look-ahead in signals, features and forecasts | `test_factors.py`, `test_factor_models.py` |
| Prices, funding, fees and the settlement of a delisted contract match results worked out by hand | `test_factors.py` |
| A forecast is only fitted on weeks that were over | `test_factor_models.py` |
| A known premium is found, with the right timing | `test_factors.py` |
| Supply and fees are used only after their delay and after the day they were first published | `test_factor_models.py` |
| The promotion rule rejects strategies without an edge | `test_factor_report.py` |
| PBO and adjusted p-values tell noise from skill on synthetic data | `test_snooping.py` |
| Among synthetic strategies only the one with a real edge passes | `test_factor_evidence.py` |
| No look-ahead in the walk-forward allocation and the cross-validation | `test_factor_evidence.py` |
| The forward test decides on four dates only. A drawdown above 12% rejects a strategy at any time, even after approval | `test_factor_decide.py` |
| Fed with the trades of Binance, the Bybit test finds no difference | `test_factor_bybit.py` |
| An order pays the prices it takes from the order book, and order books and cost model price the same orders | `test_factor_books.py` |

## The live service

The service is one process with one engine thread that owns every book. A *book* is one paper account: one symbol traded
by one execution policy. [Running the live service](deployment.md) has the settings and the HTTP API.

- **Feeds.** Two WebSocket connections, no API key, no REST call. Prices and sizes are parsed straight into integer
  ticks and lots.
- **Order of events.** Trades arrive later than the book changes they caused. Taken as they arrive, one trade would
  shorten the simulated queue twice and passive orders would look better than they are. Events therefore wait 0.5 s and
  are processed by exchange time, in the order the backtester uses. Fills are computed in exchange time, so the wait
  does not change the simulated latency. Anything that arrives even later is dropped and counted.
- **Gaps.** After a reconnect, or a minute without quotes or without trades of a symbol, the features restart from cold
  and need ten minutes. Meanwhile a book cancels its orders, keeps its position and trades nothing, while the limits
  stay active. The engine itself applies this rule, so research treats holes in recorded data the same way.
- **State.** Fills, parent orders and the account are written to SQLite in one transaction. A write that fails is
  repeated until it succeeds. A saved account for another contract size is refused, not overwritten.
- **Reading.** HTTP handlers see snapshots published four times a second. They never touch an engine.

No code path sends a real order. See [ADR 002](adr/002-paper-trading-only.md).
