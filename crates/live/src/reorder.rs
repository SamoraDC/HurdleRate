//! Puts the events of the two connections back into the order in which they happened.
//!
//! Trades reach us later than the book changes they caused. Taken as they arrive, one trade
//! would shorten the simulated queue twice, when the book shows less size and again when
//! the trade is reported, and resting orders would fill too easily. So events wait here for
//! a moment and leave in the order the backtester replays them: by exchange time, trades
//! first. Fills are computed in exchange time, so the wait changes nothing else.

use crate::wire::MarketData;
use orpflow_core::types::{Event, Ms};
use std::collections::BTreeMap;

pub struct Reorder {
    hold_ms: Ms,
    newest: Ms,
    arrivals: u64,
    /// By time, then trades before quotes, then arrival.
    waiting: BTreeMap<(Ms, bool, u64), MarketData>,
}

impl Reorder {
    pub fn new(hold_ms: Ms) -> Self {
        Self { hold_ms, newest: Ms::MIN, arrivals: 0, waiting: BTreeMap::new() }
    }

    pub fn push(&mut self, data: MarketData) {
        self.newest = self.newest.max(data.ts);
        self.arrivals += 1;
        let is_quote = matches!(data.event, Event::Quote(_));
        self.waiting.insert((data.ts, is_quote, self.arrivals), data);
    }

    /// The oldest event, once it is so old that nothing before it should still arrive.
    pub fn pop(&mut self) -> Option<MarketData> {
        let oldest = self.waiting.first_entry()?;
        let ready = self.newest.saturating_sub(oldest.key().0) >= self.hold_ms;
        ready.then(|| oldest.remove())
    }

    /// Everything still waiting, in order.
    pub fn drain(&mut self) -> Vec<MarketData> {
        std::mem::take(&mut self.waiting).into_values().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use orpflow_core::types::{Quote, Side, Trade};

    fn quote(ts: Ms, bid_qty: i64) -> MarketData {
        let q = Quote { bid_px: 10, bid_qty, ask_px: 11, ask_qty: 1 };
        MarketData { symbol: 0, ts, event: Event::Quote(q) }
    }
    fn trade(ts: Ms) -> MarketData {
        let t = Trade { px: 10, qty: 5, aggressor: Side::Sell };
        MarketData { symbol: 0, ts, event: Event::Trade(t) }
    }

    #[test]
    fn events_leave_by_exchange_time_with_trades_first() {
        let mut r = Reorder::new(100);
        for e in [quote(1000, 1), quote(1000, 2), quote(1050, 3)] {
            r.push(e);
            assert_eq!(r.pop(), None);
        }
        r.push(trade(1000)); // arrives after the quotes it caused
        r.push(quote(1100, 4));
        let out: Vec<_> = std::iter::from_fn(|| r.pop()).collect();
        assert_eq!(out, [trade(1000), quote(1000, 1), quote(1000, 2)]);
        assert_eq!(r.drain(), [quote(1050, 3), quote(1100, 4)]);
        assert_eq!(r.pop(), None);
    }

    #[test]
    fn an_event_later_than_the_wait_still_gets_through() {
        let mut r = Reorder::new(100);
        r.push(quote(2000, 1));
        r.push(trade(1000));
        assert_eq!(r.pop(), Some(trade(1000)));
        assert_eq!(r.pop(), None);
    }
}
