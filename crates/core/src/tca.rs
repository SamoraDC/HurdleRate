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
    /// Size traded in time. The rest is charged as if it had crossed the spread when the
    /// time was up: ignoring it would make a policy look cheap for not trading.
    pub filled: Lots,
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
    asked: Lots,
    filled: Lots,
    maker: Lots,
    /// Sum of price times size, in ticks and lots.
    value: i128,
    clean: bool,
}

#[derive(Debug)]
pub struct ParentTracker {
    plan: Executor,
    latency_ms: Ms,
    open: Option<Open>,
    /// The parent before, for as long as an order sent in its last moments may arrive.
    ending: Option<Open>,
    next_start: Option<Ms>,
}

impl ParentTracker {
    pub fn new(plan: Executor, latency_ms: Ms) -> Self {
        Self { plan, latency_ms, open: None, ending: None, next_start: None }
    }

    /// Call with every event time *before* applying the event: `quote` is then the last one
    /// known up to, but not including, `ts`, and `position` what was held. Parents that are
    /// over go to `out`.
    pub fn on_time(
        &mut self,
        ts: Ms,
        quote: Option<&Quote>,
        position: Lots,
        out: &mut Vec<ParentCost>,
    ) {
        let (window, latency) = (self.plan.window_ms, self.latency_ms);
        for o in [&mut self.open, &mut self.ending].into_iter().flatten() {
            if let Some(q) = quote
                && o.touch.is_none()
                && ts > o.start + latency
            {
                o.touch = Some(q.touch(o.side) as f64);
            }
        }
        if self.ending.is_some_and(|o| ts > o.start + window + latency) {
            out.extend(self.ending.take().and_then(|o| o.finish(quote)));
        }
        // The first window is only partly observed, so tracking starts with the second.
        let next = *self.next_start.get_or_insert((ts.div_euclid(window) + 1) * window);
        if ts <= next {
            return;
        }
        let over = self.open.take();
        if ts > next + latency {
            out.extend(over.and_then(|o| o.finish(quote)));
        } else {
            self.ending = over;
        }
        let (start, side) = self.plan.parent(ts - 1);
        self.next_start = Some(start + window);
        // After a silence longer than a window the arrival price is unknown.
        self.open = quote.filter(|_| start == next).map(|q| Open {
            start,
            side,
            arrival_mid: q.mid(),
            touch: (ts > start + latency).then_some(q.touch(side) as f64),
            asked: self.plan.left(side, position),
            filled: 0,
            maker: 0,
            value: 0,
            clean: true,
        });
    }

    pub fn on_fill(&mut self, f: &Fill) {
        // Sides alternate, so a fill on the other side was sent before the boundary. It also
        // changes how much there is to do in the current window.
        let late = self.ending.as_mut().filter(|o| o.side == f.side);
        let parent = match (late, &mut self.open) {
            (Some(ending), open) => {
                if let Some(o) = open {
                    o.asked += f.qty;
                }
                ending
            }
            (None, Some(open)) => open,
            (None, None) => return,
        };
        parent.clean &= f.side == parent.side;
        parent.filled += f.qty;
        parent.maker += if f.maker { f.qty } else { 0 };
        parent.value += f.px as i128 * f.qty as i128;
    }

    /// The current parent was interrupted (pause, kill switch, session end, data gap).
    pub fn discard(&mut self) {
        (self.open, self.ending) = (None, None);
    }
}

impl Open {
    fn finish(self, now: Option<&Quote>) -> Option<ParentCost> {
        let (touch, now) = (self.touch?, now?);
        let missing = (self.asked - self.filled).max(0);
        let qty = self.filled + missing;
        if !self.clean || qty == 0 {
            return None;
        }
        let value = self.value + now.touch(self.side) as i128 * missing as i128;
        let bps =
            |px: f64| self.side.sign() as f64 * (px - self.arrival_mid) / self.arrival_mid * 1e4;
        Some(ParentCost {
            start: self.start,
            side: self.side,
            qty,
            filled: self.filled,
            cost_bps: bps(value as f64 / qty as f64),
            benchmark_bps: bps(touch),
            maker_share: self.maker as f64 / qty as f64,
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

    /// Orders of 4 lots in windows of a second, 100 ms of latency. Even windows buy.
    struct Rig(ParentTracker, Vec<ParentCost>);
    impl Rig {
        fn new() -> Self {
            let plan = Executor {
                size: 4,
                window_ms: 1000,
                passive: true,
                cross_bps: None,
                pull_bps: None,
            };
            let mut r = Rig(ParentTracker::new(plan, 100), vec![]);
            r.at(1500, 0, 0);
            r
        }
        /// Time passes; the last quote had this bid (0: none yet). Returns what was reported.
        fn at(&mut self, ts: Ms, bid: i64, position: Lots) -> Vec<ParentCost> {
            let quote = (bid > 0).then(|| q(bid));
            self.0.on_time(ts, quote.as_ref(), position, &mut self.1);
            std::mem::take(&mut self.1)
        }
    }

    #[test]
    fn cost_is_measured_from_the_arrival_mid() {
        let mut r = Rig::new();
        assert_eq!(r.at(2010, 9_999, 0), []); // window 2 (a buy) opens at mid 10000
        r.at(2150, 10_004, 0); // touch at arrival + latency: ask 10006
        r.0.on_fill(&fill(2300, Side::Buy, 9_998, 1, true));
        r.0.on_fill(&fill(2400, Side::Buy, 10_002, 3, false));
        assert_eq!(r.at(3001, 9_999, 4), [], "an order could still arrive");
        let p = r.at(3101, 9_999, 4)[0];
        assert_eq!((p.start, p.side, p.qty, p.filled), (2000, Side::Buy, 4, 4));
        assert_eq!(p.maker_share, 0.25);
        assert!((p.cost_bps - 1.0).abs() < 1e-9 && (p.benchmark_bps - 6.0).abs() < 1e-9, "{p:?}");
    }

    #[test]
    fn selling_below_the_arrival_mid_is_a_cost() {
        let mut r = Rig::new();
        r.at(3001, 0, 0);
        r.at(4001, 9_999, 0);
        r.at(5001, 9_999, 4); // window 5 is a sell
        r.at(5200, 9_999, 4);
        r.0.on_fill(&fill(5300, Side::Sell, 9_990, 4, false));
        let p = r.at(6101, 9_999, 0)[0];
        assert!((p.cost_bps - 10.0).abs() < 1e-9 && (p.benchmark_bps - 1.0).abs() < 1e-9);
    }

    #[test]
    fn an_order_that_arrives_after_the_boundary_belongs_to_its_parent() {
        let mut r = Rig::new();
        r.at(2001, 9_999, 0);
        r.at(3050, 9_999, 0); // the sell window opens with nothing to sell
        r.0.on_fill(&fill(3050, Side::Buy, 10_001, 4, false));
        let buy = r.at(3101, 9_999, 4)[0];
        assert_eq!((buy.start, buy.filled), (2000, 4));
        r.0.on_fill(&fill(3300, Side::Sell, 9_999, 4, false));
        let sell = r.at(4101, 9_999, 0)[0];
        assert_eq!((sell.start, sell.qty, sell.filled), (3000, 4, 4));
    }

    #[test]
    fn what_was_not_done_in_time_is_charged_at_the_touch() {
        let mut r = Rig::new();
        r.at(2001, 9_999, 0);
        r.at(2200, 9_999, 0);
        r.0.on_fill(&fill(2300, Side::Buy, 9_999, 1, true));
        let p = r.at(3101, 10_029, 1)[0]; // the ask went to 10031
        assert_eq!((p.qty, p.filled, p.maker_share), (4, 1, 0.25));
        assert!((p.cost_bps - (-1.0 + 3.0 * 31.0) / 4.0).abs() < 1e-9, "{p:?}");
        // Nothing traded at all: the whole order is still paid for.
        let mut r = Rig::new();
        r.at(2001, 9_999, 0);
        r.at(2200, 9_999, 0);
        assert!((r.at(3101, 10_029, 0)[0].cost_bps - 31.0).abs() < 1e-9);
    }

    #[test]
    fn interrupted_contaminated_or_empty_parents_are_not_reported() {
        let mut r = Rig::new();
        r.at(2001, 9_999, 0);
        r.0.on_fill(&fill(2300, Side::Sell, 9_999, 4, false)); // against the schedule
        assert_eq!(r.at(3101, 9_999, 0), []);
        assert_eq!(r.at(4101, 9_999, 0), [], "there was nothing to sell");
        r.0.discard();
        assert_eq!(r.at(5101, 9_999, 0), [], "interrupted");
        assert_eq!(r.at(9_001, 9_999, 0), [], "nothing to sell");
        assert_eq!(r.at(10_101, 9_999, 0), [], "no arrival price after a silence");
    }
}
