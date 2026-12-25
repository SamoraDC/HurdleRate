//! Simulated matching for our own orders against recorded or live market data.
//!
//! The market does not react to us, so this is only valid for sizes that are small next to
//! displayed depth. Wherever the data leaves a choice, the less favourable reading is used:
//!
//! * An order reaches the book only after `latency_ms`, and after every market event
//!   stamped at or before its arrival.
//! * A resting order joins behind all size displayed at its price. The queue ahead shrinks
//!   with trades at that price. Where cancellations happen is not in the data; see
//!   [`QueueModel`].
//! * Levels behind the touch are not visible in top-of-book data, so an order resting there
//!   has unknown priority until its price becomes the best one, and then starts last.
//! * Only the size displayed at the touch can be traded against, and only once. The market
//!   data never saw our trades and goes on showing the size we took, so an unchanged level
//!   has nothing left for us.

use crate::ledger::Fill;
use crate::types::{Event, Lots, Ms, Quote, Side, Ticks, Trade};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub type OrderId = u64;

/// What is assumed about the queue ahead of a resting order. It decides how good every
/// passive strategy looks, so research can vary it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueueModel {
    /// Cancellations happen behind us, unless the displayed size rules that out.
    #[default]
    Back,
    /// Cancellations are spread evenly over the queue.
    Even,
    /// The queue ahead never clears: only a price beyond ours fills us.
    Through,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderKind {
    /// Rests in the book; rejected if it would trade on arrival.
    PostOnly,
    /// Trades on arrival up to its limit price; the rest is cancelled.
    Ioc,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NewOrder {
    pub id: OrderId,
    pub side: Side,
    pub px: Ticks,
    pub qty: Lots,
    pub kind: OrderKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Report {
    Filled {
        id: OrderId,
        fill: Fill,
    },
    /// The order is no longer in the book and will not fill further.
    Done {
        id: OrderId,
        reason: DoneReason,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoneReason {
    Filled,
    Cancelled,
    /// Post-only order that would have crossed the spread.
    WouldCross,
    /// Unfilled remainder of an immediate-or-cancel order.
    Expired,
}

#[derive(Clone, Copy, Debug)]
enum Message {
    New(NewOrder),
    Cancel(OrderId),
}

#[derive(Clone, Copy, Debug)]
struct Resting {
    id: OrderId,
    side: Side,
    px: Ticks,
    left: Lots,
    /// Size ahead of us in the queue, `None` while the level is not visible.
    ahead: Option<Lots>,
    /// Size displayed at our price, less what has traded there since.
    level: Lots,
}

/// Displayed size that our own orders have used up, by price level.
#[derive(Debug, Default)]
struct Used(Vec<(Ticks, Lots)>);

impl Used {
    /// Take up to `want` of the size shown at `px`, less what was taken there before.
    fn take(&mut self, px: Ticks, shown: Lots, want: Lots) -> Lots {
        let i = self.0.iter().position(|level| level.0 == px).unwrap_or_else(|| {
            self.0.push((px, 0));
            self.0.len() - 1
        });
        let qty = want.min(shown - self.0[i].1).max(0);
        self.0[i].1 += qty;
        qty
    }

    /// Forget the levels that the touch has moved past: their size is really gone.
    fn forget_before(&mut self, touch: Ticks, side: Side) {
        self.0.retain(|level| (level.0 - touch) * side.sign() >= 0);
    }
}

#[derive(Debug)]
pub struct SimExchange {
    latency_ms: Ms,
    queue: QueueModel,
    quote: Option<Quote>,
    in_flight: VecDeque<(Ms, Message)>,
    /// At most one per side reaches the book, because the order manager waits for a quote to
    /// be cancelled before it sends the next.
    resting: Vec<Resting>,
    /// What our buys took from the offers and our sells from the bids.
    used: [Used; 2],
}

impl SimExchange {
    pub fn new(latency_ms: Ms, queue: QueueModel) -> Self {
        Self {
            latency_ms: latency_ms.max(0),
            queue,
            quote: None,
            in_flight: VecDeque::with_capacity(16),
            resting: Vec::with_capacity(8),
            used: Default::default(),
        }
    }

    pub fn submit(&mut self, now: Ms, order: NewOrder) {
        self.in_flight.push_back((now + self.latency_ms, Message::New(order)));
    }

    pub fn cancel(&mut self, now: Ms, id: OrderId) {
        self.in_flight.push_back((now + self.latency_ms, Message::Cancel(id)));
    }

    /// Market data was interrupted. What happened to the queues meanwhile is unknown, so
    /// resting orders lose the priority they had built up.
    pub fn on_gap(&mut self) {
        for r in &mut self.resting {
            r.ahead = None;
        }
    }

    /// Everything that arrived before `ts` takes effect, then whatever still rests expires.
    pub fn expire_resting(&mut self, ts: Ms, out: &mut Vec<Report>) {
        self.deliver_before(ts, out);
        for r in self.resting.drain(..) {
            out.push(Report::Done { id: r.id, reason: DoneReason::Cancelled });
        }
    }

    /// Apply a market event, first delivering any message that arrived strictly before it.
    pub fn on_event(&mut self, ts: Ms, event: &Event, out: &mut Vec<Report>) {
        self.deliver_before(ts, out);
        match event {
            _ if !event.is_valid() => {}
            Event::Quote(q) => self.on_quote(ts, q, out),
            Event::Trade(t) => self.on_trade(ts, t, out),
        }
    }

    fn deliver_before(&mut self, ts: Ms, out: &mut Vec<Report>) {
        while let Some(&(at, msg)) = self.in_flight.front() {
            if at >= ts {
                break;
            }
            self.in_flight.pop_front();
            match msg {
                Message::New(o) => self.accept(at, o, out),
                Message::Cancel(id) => {
                    if let Some(i) = self.resting.iter().position(|r| r.id == id) {
                        self.resting.remove(i);
                        out.push(Report::Done { id, reason: DoneReason::Cancelled });
                    }
                }
            }
        }
    }

    fn accept(&mut self, at: Ms, o: NewOrder, out: &mut Vec<Report>) {
        let Some(q) = self.quote else {
            out.push(Report::Done { id: o.id, reason: DoneReason::Expired });
            return;
        };
        let touch = q.touch(o.side);
        let marketable = (o.px - touch) * o.side.sign() >= 0;
        match o.kind {
            OrderKind::PostOnly if marketable => {
                out.push(Report::Done { id: o.id, reason: DoneReason::WouldCross });
            }
            OrderKind::PostOnly => {
                let (best, shown) = same_side(&q, o.side);
                let (ahead, level) = match (o.px - best) * o.side.sign() {
                    0 => (Some(shown), shown),
                    d if d > 0 => (Some(0), 0), // improves the best price: alone at its level
                    _ => (None, 0),
                };
                let (id, side, px, left) = (o.id, o.side, o.px, o.qty);
                self.resting.push(Resting { id, side, px, left, ahead, level });
            }
            OrderKind::Ioc => {
                let qty = if marketable { take(&mut self.used, &q, o.side, o.qty) } else { 0 };
                if qty > 0 {
                    let fill = Fill { ts: at, side: o.side, px: touch, qty, maker: false };
                    out.push(Report::Filled { id: o.id, fill });
                }
                let reason = if qty == o.qty { DoneReason::Filled } else { DoneReason::Expired };
                out.push(Report::Done { id: o.id, reason });
            }
        }
    }

    fn on_trade(&mut self, ts: Ms, t: &Trade, out: &mut Vec<Report>) {
        let mut volume = t.qty;
        for r in &mut self.resting {
            if r.side == t.aggressor {
                continue;
            }
            // Positive when the trade printed through our price.
            let through = (r.px - t.px) * r.side.sign();
            let reached = match (through, &mut r.ahead) {
                (d, _) if d > 0 => volume,
                (0, Some(ahead)) => {
                    let reached = volume - *ahead;
                    *ahead = (*ahead - volume).max(0);
                    r.level = (r.level - volume).max(0);
                    if self.queue == QueueModel::Through { 0 } else { reached }
                }
                _ => 0,
            };
            volume -= fill_resting(r, ts, reached, out);
        }
        self.sweep_filled(out);
    }

    fn on_quote(&mut self, ts: Ms, q: &Quote, out: &mut Vec<Report>) {
        self.quote = Some(*q);
        for side in [Side::Buy, Side::Sell] {
            self.used[side as usize].forget_before(q.touch(side), side);
        }
        for r in &mut self.resting {
            if (r.px - q.touch(r.side)) * r.side.sign() >= 0 {
                // The other side is now displayed at or through our price: it would have
                // matched against us first.
                r.ahead = Some(0);
                let reached = take(&mut self.used, q, r.side, r.left);
                fill_resting(r, ts, reached, out);
                continue;
            }
            let (best, shown) = same_side(q, r.side);
            match (r.px - best) * r.side.sign() {
                0 => {
                    let ahead = match r.ahead {
                        None => shown,
                        // What was cancelled left in proportion, before and behind us.
                        Some(a) if self.queue == QueueModel::Even && shown < r.level => {
                            (a as i128 * shown as i128 / r.level as i128) as Lots
                        }
                        Some(a) => a.min(shown),
                    };
                    (r.ahead, r.level) = (Some(ahead), shown);
                }
                d if d > 0 => (r.ahead, r.level) = (Some(0), 0),
                _ => {}
            }
        }
        self.sweep_filled(out);
    }

    fn sweep_filled(&mut self, out: &mut Vec<Report>) {
        self.resting.retain(|r| {
            if r.left == 0 {
                out.push(Report::Done { id: r.id, reason: DoneReason::Filled });
            }
            r.left > 0
        });
    }
}

fn same_side(q: &Quote, side: Side) -> (Ticks, Lots) {
    match side {
        Side::Buy => (q.bid_px, q.bid_qty),
        Side::Sell => (q.ask_px, q.ask_qty),
    }
}

/// Trade against the touch on behalf of an order on `side`.
fn take(used: &mut [Used; 2], q: &Quote, side: Side, want: Lots) -> Lots {
    let (px, shown) = same_side(q, side.opposite());
    used[side as usize].take(px, shown, want)
}

/// Fill up to `available` and return how much was filled.
fn fill_resting(r: &mut Resting, ts: Ms, available: Lots, out: &mut Vec<Report>) -> Lots {
    let qty = available.min(r.left).max(0);
    if qty > 0 {
        r.left -= qty;
        let fill = Fill { ts, side: r.side, px: r.px, qty, maker: true };
        out.push(Report::Filled { id: r.id, fill });
    }
    qty
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quote(bid_px: i64, bid_qty: i64, ask_px: i64, ask_qty: i64) -> Event {
        Event::Quote(Quote { bid_px, bid_qty, ask_px, ask_qty })
    }
    fn sold(px: i64, qty: i64) -> Event {
        Event::Trade(Trade { px, qty, aggressor: Side::Sell })
    }
    fn order(id: u64, side: Side, px: i64, qty: i64, kind: OrderKind) -> NewOrder {
        NewOrder { id, side, px, qty, kind }
    }

    struct Rig(SimExchange);
    impl Rig {
        fn new(latency: Ms) -> Self {
            Self::with(latency, QueueModel::Back)
        }
        fn with(latency: Ms, queue: QueueModel) -> Self {
            let mut r = Rig(SimExchange::new(latency, queue));
            r.ev(0, quote(100, 10, 101, 10));
            r
        }
        fn ev(&mut self, ts: Ms, e: Event) -> Vec<Report> {
            let mut out = vec![];
            self.0.on_event(ts, &e, &mut out);
            out
        }
    }
    fn filled(reports: &[Report]) -> i64 {
        reports.iter().map(|r| if let Report::Filled { fill, .. } = r { fill.qty } else { 0 }).sum()
    }

    #[test]
    fn resting_order_waits_for_the_queue_ahead() {
        let mut r = Rig::new(5);
        r.0.submit(0, order(1, Side::Buy, 100, 3, OrderKind::PostOnly));
        assert!(r.ev(10, sold(100, 6)).is_empty()); // 4 still ahead
        assert_eq!(filled(&r.ev(11, sold(100, 5))), 1); // 4 ahead, then 1 for us
        let last = r.ev(12, sold(100, 50));
        assert_eq!(filled(&last), 2);
        assert!(last.contains(&Report::Done { id: 1, reason: DoneReason::Filled }));
    }

    #[test]
    fn cancellations_help_only_when_they_must_have_been_ahead() {
        let mut r = Rig::new(5);
        r.0.submit(0, order(1, Side::Buy, 100, 1, OrderKind::PostOnly));
        r.ev(10, quote(100, 30, 101, 10)); // others join behind us
        r.ev(11, quote(100, 12, 101, 10)); // some leave: could all be from behind
        assert_eq!(filled(&r.ev(12, sold(100, 10))), 0);
        let mut r = Rig::new(5);
        r.0.submit(0, order(1, Side::Buy, 100, 1, OrderKind::PostOnly));
        r.ev(10, quote(100, 2, 101, 10)); // only 2 displayed, so at most 2 ahead
        assert_eq!(filled(&r.ev(11, sold(100, 3))), 1);
    }

    #[test]
    fn the_queue_model_decides_who_cancelled() {
        // Ten ahead of us and thirty behind; twenty are cancelled, then twelve trade.
        let filled_with = |queue| {
            let mut r = Rig::with(5, queue);
            r.0.submit(0, order(1, Side::Buy, 100, 9, OrderKind::PostOnly));
            r.ev(10, quote(100, 40, 101, 10));
            r.ev(11, quote(100, 20, 101, 10));
            filled(&r.ev(12, sold(100, 12)))
        };
        assert_eq!(filled_with(QueueModel::Back), 2, "ten were still ahead");
        assert_eq!(filled_with(QueueModel::Even), 7, "five of them had left");
        assert_eq!(filled_with(QueueModel::Through), 0);
        // What traded was not cancelled: the smaller size shown next takes nothing away.
        let mut r = Rig::with(5, QueueModel::Even);
        r.0.submit(0, order(1, Side::Buy, 100, 9, OrderKind::PostOnly));
        r.ev(10, sold(100, 4));
        r.ev(11, quote(100, 6, 101, 10));
        assert_eq!(filled(&r.ev(12, sold(100, 7))), 1);
        let mut r = Rig::with(5, QueueModel::Through);
        r.0.submit(0, order(1, Side::Buy, 100, 9, OrderKind::PostOnly));
        r.ev(10, quote(100, 10, 101, 10));
        assert_eq!(filled(&r.ev(11, sold(99, 3))), 3);
    }

    #[test]
    fn hidden_levels_start_at_the_back_when_they_surface() {
        let mut r = Rig::new(5);
        r.0.submit(0, order(1, Side::Buy, 98, 1, OrderKind::PostOnly));
        r.ev(10, quote(99, 5, 100, 5));
        r.ev(11, quote(98, 7, 99, 5));
        assert_eq!(filled(&r.ev(12, sold(98, 7))), 0);
        assert_eq!(filled(&r.ev(13, sold(98, 1))), 1);
    }

    #[test]
    fn a_data_gap_sends_resting_orders_to_the_back() {
        let mut r = Rig::new(5);
        r.0.submit(0, order(1, Side::Buy, 100, 1, OrderKind::PostOnly));
        assert_eq!(filled(&r.ev(10, sold(100, 10))), 0); // now first in the queue
        r.0.on_gap();
        r.ev(20, quote(100, 8, 101, 10));
        assert_eq!(filled(&r.ev(21, sold(100, 8))), 0);
        assert_eq!(filled(&r.ev(22, sold(100, 1))), 1);
    }

    #[test]
    fn trading_through_our_price_fills_us() {
        let mut r = Rig::new(5);
        r.0.submit(0, order(1, Side::Buy, 100, 4, OrderKind::PostOnly));
        r.ev(10, quote(100, 10, 101, 10));
        assert_eq!(filled(&r.ev(11, sold(99, 3))), 3);
        assert_eq!(filled(&r.ev(12, quote(98, 5, 99, 9))), 1);
    }

    #[test]
    fn post_only_never_takes() {
        let mut r = Rig::new(5);
        r.0.submit(0, order(1, Side::Buy, 101, 1, OrderKind::PostOnly));
        let out = r.ev(10, quote(100, 10, 101, 10));
        assert_eq!(out, vec![Report::Done { id: 1, reason: DoneReason::WouldCross }]);
    }

    #[test]
    fn aggressive_order_sees_the_book_at_arrival_not_at_decision() {
        let mut r = Rig::new(5);
        r.0.submit(0, order(1, Side::Buy, 105, 2, OrderKind::Ioc));
        r.ev(5, quote(102, 10, 103, 10)); // same stamp as the arrival: applied first
        let out = r.ev(6, quote(110, 10, 111, 10));
        let Report::Filled { fill, .. } = out[0] else { panic!("{out:?}") };
        assert_eq!((fill.px, fill.ts, fill.maker), (103, 5, false));
    }

    #[test]
    fn displayed_size_is_used_only_once() {
        let mut r = Rig::new(1);
        for id in 1..=3 {
            r.0.submit(0, order(id, Side::Buy, 101, 6, OrderKind::Ioc));
        }
        assert_eq!(filled(&r.ev(10, quote(100, 10, 101, 10))), 10);
        let mut again = |id, ts, now| {
            r.0.submit(ts, order(id, Side::Buy, 105, 6, OrderKind::Ioc));
            filled(&r.ev(ts + 5, now))
        };
        assert_eq!(again(4, 10, quote(100, 7, 101, 14)), 0, "the same ten lots are still shown");
        assert_eq!(again(5, 20, quote(100, 7, 102, 3)), 4, "four were added");
        assert_eq!(again(6, 30, quote(100, 7, 101, 9)), 3);
        assert_eq!(again(7, 40, quote(100, 7, 101, 9)), 6, "the level went away and came back");
    }

    #[test]
    fn an_offer_through_our_bid_is_matched_only_once() {
        let mut r = Rig::new(5);
        r.0.submit(0, order(1, Side::Buy, 100, 10, OrderKind::PostOnly));
        r.ev(10, quote(100, 10, 101, 10));
        assert_eq!(filled(&r.ev(20, quote(98, 5, 99, 2))), 2);
        assert_eq!(filled(&r.ev(21, quote(98, 6, 99, 2))), 0, "only the bid changed");
        assert_eq!(filled(&r.ev(22, quote(97, 6, 98, 1))), 1);
        assert_eq!(filled(&r.ev(23, quote(97, 6, 99, 2))), 0, "the old offer is visible again");
        assert_eq!(filled(&r.ev(24, quote(97, 6, 99, 5))), 3);
    }

    #[test]
    fn one_trade_is_shared_by_our_orders() {
        let mut r = Rig::new(5);
        for id in 1..=2 {
            r.0.submit(0, order(id, Side::Buy, 100, 4, OrderKind::PostOnly));
        }
        r.ev(10, quote(100, 10, 101, 10));
        assert_eq!(filled(&r.ev(11, sold(99, 5))), 5);
    }

    #[test]
    fn an_order_can_fill_while_its_cancel_is_in_flight() {
        let mut r = Rig::new(5);
        r.0.submit(0, order(1, Side::Sell, 101, 1, OrderKind::PostOnly));
        r.ev(10, quote(100, 10, 101, 10));
        r.0.cancel(10, 1);
        let lift = Event::Trade(Trade { px: 102, qty: 1, aggressor: Side::Buy });
        assert_eq!(filled(&r.ev(12, lift)), 1);
        assert!(r.ev(20, quote(100, 10, 103, 10)).is_empty(), "late cancel is a no-op");
    }
}
