# ADR 001: Languages

## Status
Superseded on 23 December 2026 by the decision below. The original decision of December 2025 chose Rust for market
data, OCaml for risk and Python for the strategy, to use "the best tool for each job" and to show breadth.

## What happened to the original decision
- The OCaml risk engine was built and shipped but never consulted. The Rust service published to a Unix socket that
  nothing opened, and never called the gateway. Orders were not checked by the component that existed to check them.
- The paper broker was written three times, once in Rust and twice in Python, next to a backtester that used none of
  them. A backtest said nothing about the service.
- Building OCaml took about 14 minutes of every image build and stopped several deployments.

The boundaries were the problem, not the languages. A risk check in another process is slower and can be skipped
without anybody noticing.

## Decision
- **Rust** for everything that sees a market event: features, forecast, strategy, orders, risk, simulated exchange,
  accounting and the live service. One engine, used by the backtester and by the service.
- **Python** for research: data ingestion, fitting, statistics, figures. The order-flow study calls the Rust engine
  through bindings and reimplements none of it. The factor study, added later, trades once a day and has a simple
  simulator of its own in Python.
- **No OCaml.** What it offered here, types that make invalid states hard to write, Rust also offers. Exact arithmetic
  and exhaustive matching were kept.
- **No C++.** It would do the same job as Rust, with a second toolchain and a new boundary. It would be worth it to link
  an exchange or vendor library that exists only in C++.

## Consequences
- One definition of a fill, a fee and a position for everything that sees ticks. Risk runs in process, on every order.
- Order-flow research runs at the speed of the engine, and its results refer to the code that trades.
- The old code stays in `legacy/`, out of every build.
- Contributors need Rust to change behavior, and Python alone to explore it.
