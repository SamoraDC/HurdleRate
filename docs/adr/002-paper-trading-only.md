# ADR 002: Paper trading only

## Status
Accepted in December 2025. Text revised in December 2026, decision unchanged.

## Context
The live service receives the market in real time and could be extended to send orders to Binance.

## Decision
It does not. Orders go to the simulated exchange in `crates/core/src/exchange.rs`. No code path leads to a real
one, and the service has no API key.

## Reasons
- A mistake in the code cannot lose money.
- Without an account there are no keys to protect.
- Trading crypto derivatives raises regulatory questions that this research does not need to answer.

## Consequences
- Simulated fills can differ from real ones, and nothing here proves what a real order would get. Where the data
  leaves a choice, the simulation takes the less favorable one.
- Orders stay small next to the displayed depth, because the recorded market does not react to them.
- The service reports what each execution policy costs compared with crossing the spread on arrival. It does not
  claim a profit.
- Real trading would need parts that do not exist here: order entry, reconciliation with the exchange, and key
  management.
