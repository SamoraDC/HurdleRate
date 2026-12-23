//! Transaction cost analysis of parent orders.
//!
//! Each parent is compared with crossing the spread the moment it arrives. Both costs are
//! measured from the same arrival mid, so market drift cancels and what remains is the
//! effect of the execution policy.

use crate::ledger::Fill;
use crate::strategy::Executor;
use crate::types::{Lots, Ms, Quote, Side};
use serde::{Deserialize, Serialize};

/// Cost of one parent order in basis points of the arrival mid, before fees.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParentCost {
    pub start: Ms,
    pub side: Side,
    pub qty: Lots,
    pub cost_bps: f64,
    /// Cost of crossing on arrival, with the same latency.
    pub benchmark_bps: f64,
    /// Fraction of the size filled by resting orders.
    pub maker_share: f64,
}

#[derive(Clone, Copy, Debug)]
struct Open {
    start: Ms,
    side: Side,
    arrival_mid: f64,
    touch: Option<f64>,
    qty: Lots,
    maker_qty: Lots,
    /// Sum of price times size, in ticks and lots.
    value: i128,
    clean: bool,
}

#[derive(Debug)]
pub struct ParentTracker {
    plan: Executor,
    latency_ms: Ms,
    open: Option<Open>,
    next_start: Option<Ms>,
}

impl ParentTracker {
    pub fn new(plan: Executor, latency_ms: Ms) -> Self {
        Self { plan, latency_ms, open: None, next_start: None }
    }

    /// Call with every event time *before* applying the event: `quote` is then the last one
    /// known up to, but not including, `ts`. Returns the parent whose window just ended.
    pub fn on_time(&mut self, ts: Ms, quote: Option<&Quote>) -> Option<ParentCost> {
        let window = self.plan.window_ms;
        if let (Some(o), Some(q)) = (&mut self.open, quote)
            && o.touch.is_none()
            && ts > o.start + self.latency_ms
        {
            o.touch = Some(q.touch(o.side) as f64);
        }
        // The first window is only partly observed, so tracking starts with the second.
        let next = *self.next_start.get_or_insert((ts.div_euclid(window) + 1) * window);
        if ts <= next {
            return None;
        }
        let done = self.open.take().and_then(Open::finish);
        let (start, side) = self.plan.parent(ts - 1);
        self.next_start = Some(start + window);
        // After a silence longer than a window the arrival price is unknown.
        self.open = quote.filter(|_| start == next).map(|q| Open {
            start,
            side,
            arrival_mid: q.mid(),
            touch: (ts > start + self.latency_ms).then_some(q.touch(side) as f64),
            qty: 0,
            maker_qty: 0,
            value: 0,
            clean: true,
        });
        done
    }

    pub fn on_fill(&mut self, f: &Fill) {
        let Some(o) = &mut self.open else { return };
        // A fill can carry the stamp of an arrival just before this window opened.
        o.clean &= f.side == o.side && f.ts >= o.start;
        o.qty += f.qty;
        o.maker_qty += if f.maker { f.qty } else { 0 };
        o.value += f.px as i128 * f.qty as i128;
    }

    /// The current parent was interrupted (pause, kill switch, session end, data gap).
    pub fn discard(&mut self) {
        self.open = None;
    }
}

impl Open {
    fn finish(self) -> Option<ParentCost> {
        let touch = self.touch.filter(|_| self.clean && self.qty > 0)?;
        let bps =
            |px: f64| self.side.sign() as f64 * (px - self.arrival_mid) / self.arrival_mid * 1e4;
        Some(ParentCost {
            start: self.start,
            side: self.side,
            qty: self.qty,
            cost_bps: bps(self.value as f64 / self.qty as f64),
            benchmark_bps: bps(touch),
            maker_share: self.maker_qty as f64 / self.qty as f64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(bid_px: i64) -> Quote {
        Quote { bid_px, bid_qty: 1, ask_px: bid_px + 2, ask_qty: 1 }
    }
    fn fill(ts: Ms, side: Side, px: i64, qty: i64, maker: bool) -> Fill {
        Fill { ts, side, px, qty, maker }
    }
    fn tracker() -> ParentTracker {
        let plan =
            Executor { size: 4, window_ms: 1000, passive: true, cross_bps: None, pull_bps: None };
        ParentTracker::new(plan, 100)
    }

    #[test]
    fn cost_is_measured_from_the_arrival_mid() {
        let mut t = tracker();
        t.on_time(1500, None);
        assert_eq!(t.on_time(2010, Some(&q(9_999))), None); // window 2 (a buy) opens at mid 10000
        t.on_time(2150, Some(&q(10_004))); // touch at arrival + latency: ask 10006
        t.on_fill(&fill(2300, Side::Buy, 9_998, 1, true));
        t.on_fill(&fill(2400, Side::Buy, 10_002, 3, false));
        let p = t.on_time(3001, Some(&q(9_999))).unwrap();
        assert_eq!((p.start, p.side, p.qty, p.maker_share), (2000, Side::Buy, 4, 0.25));
        assert!((p.cost_bps - 1.0).abs() < 1e-9 && (p.benchmark_bps - 6.0).abs() < 1e-9, "{p:?}");
    }

    #[test]
    fn selling_below_the_arrival_mid_is_a_cost() {
        let mut t = tracker();
        t.on_time(1500, None);
        t.on_time(3001, None);
        t.on_time(4001, Some(&q(9_999)));
        t.on_time(5001, Some(&q(9_999))); // window 5 is a sell
        t.on_time(5200, Some(&q(9_999)));
        t.on_fill(&fill(5300, Side::Sell, 9_990, 4, false));
        let p = t.on_time(6001, Some(&q(9_999))).unwrap();
        assert!((p.cost_bps - 10.0).abs() < 1e-9 && (p.benchmark_bps - 1.0).abs() < 1e-9);
    }

    #[test]
    fn interrupted_or_contaminated_parents_are_not_reported() {
        let mut t = tracker();
        t.on_time(1500, None);
        t.on_time(2001, Some(&q(9_999)));
        t.on_time(2200, Some(&q(9_999)));
        t.on_fill(&fill(2300, Side::Sell, 9_999, 4, false)); // against the schedule
        assert_eq!(t.on_time(3001, Some(&q(9_999))), None);
        t.on_time(3200, Some(&q(9_999)));
        t.on_fill(&fill(3300, Side::Sell, 9_999, 4, false));
        t.discard();
        assert_eq!(t.on_time(4001, Some(&q(9_999))), None);
        assert_eq!(t.on_time(9_001, Some(&q(9_999))), None, "nothing traded");
        assert_eq!(t.on_time(10_001, Some(&q(9_999))), None, "no arrival price after a gap");
    }
}
