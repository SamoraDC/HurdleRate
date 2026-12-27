//! The trading engine of HurdleRate.
//!
//! Everything that decides, prices, fills or accounts for a trade lives here, and nothing
//! here reads a clock, a socket or a file. The backtester and the live service both drive
//! this crate with a stream of timestamped events, so a strategy cannot behave one way in
//! research and another way in production.
//!
//! Conventions: time is exchange time in milliseconds, prices are integer ticks, sizes are
//! integer lots, and money is an exact integer (see [`types::Money`]). Floating point is
//! used for signals only, never for accounting.

pub mod alpha;
pub mod backtest;
pub mod calendar;
pub mod engine;
pub mod exchange;
pub mod features;
pub mod ledger;
pub mod monitor;
pub mod orders;
pub mod risk;
pub mod strategy;
pub mod tca;
pub mod types;
