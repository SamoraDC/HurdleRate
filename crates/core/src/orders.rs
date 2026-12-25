//! Order management: turns the quotes a strategy wants into order messages.
//!
//! Strategies state what they would like working right now; this module compares that with
//! what is actually working, including messages still in flight, and emits the difference.

use crate::exchange::{NewOrder, OrderId, OrderKind, Report};
use crate::risk::Exposure;
use crate::types::{Lots, Side, Ticks};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    pub px: Ticks,
    pub qty: Lots,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Take {
    pub side: Side,
    pub qty: Lots,
    /// Worst acceptable price.
    pub limit: Ticks,
}

/// What a strategy wants working. The default is "nothing": cancel everything.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Targets {
    pub bid: Option<Level>,
    pub ask: Option<Level>,
    pub take: Option<Take>,
}

#[derive(Clone, Copy, Debug)]
struct Working {
    order: NewOrder,
    left: Lots,
    cancelling: bool,
}

#[derive(Debug, Default)]
pub struct OrderManager {
    last_id: OrderId,
    working: Vec<Working>,
}

impl OrderManager {
    /// Working quotes that no longer match the targets. Marks them as being cancelled.
    pub fn stale_quotes(&mut self, t: &Targets, out: &mut Vec<OrderId>) {
        for w in &mut self.working {
            if w.cancelling || w.order.kind != OrderKind::PostOnly {
                continue;
            }
            let wanted = match w.order.side {
                Side::Buy => t.bid,
                Side::Sell => t.ask,
            };
            if wanted.is_none_or(|l| l.px != w.order.px) {
                w.cancelling = true;
                out.push(w.order.id);
            }
        }
    }

    /// Orders needed to reach the targets. They count as working only once registered,
    /// which happens after risk has accepted them.
    pub fn missing(&mut self, t: &Targets, out: &mut Vec<NewOrder>) {
        for (side, level) in [(Side::Buy, t.bid), (Side::Sell, t.ask)] {
            let quoting = |w: &Working| {
                w.order.kind == OrderKind::PostOnly && w.order.side == side && !w.cancelling
            };
            if let Some(l) = level
                && !self.working.iter().any(quoting)
            {
                // A quote being cancelled can still fill, so it counts towards the target:
                // its replacement waits for the confirmation instead of doubling the size.
                let leaving = self.open(side);
                if l.qty > leaving {
                    out.push(self.order(side, l.px, l.qty - leaving, OrderKind::PostOnly));
                }
            }
        }
        if let Some(k) = t.take
            && !self.working.iter().any(|w| w.order.kind == OrderKind::Ioc)
        {
            out.push(self.order(k.side, k.limit, k.qty, OrderKind::Ioc));
        }
    }

    fn order(&mut self, side: Side, px: Ticks, qty: Lots, kind: OrderKind) -> NewOrder {
        self.last_id += 1;
        NewOrder { id: self.last_id, side, px, qty, kind }
    }

    pub fn register(&mut self, order: NewOrder) {
        self.working.push(Working { order, left: order.qty, cancelling: false });
    }

    pub fn on_report(&mut self, r: &Report) {
        match *r {
            Report::Filled { id, fill } => {
                if let Some(w) = self.working.iter_mut().find(|w| w.order.id == id) {
                    w.left -= fill.qty;
                }
            }
            Report::Done { id, .. } => self.working.retain(|w| w.order.id != id),
        }
    }

    fn open(&self, side: Side) -> Lots {
        self.working.iter().filter(|w| w.order.side == side).map(|w| w.left).sum()
    }

    /// Position plus everything that could still fill, including orders being cancelled.
    pub fn exposure(&self, position: Lots) -> Exposure {
        let (open_buy, open_sell) = (self.open(Side::Buy), self.open(Side::Sell));
        Exposure { position, open_buy, open_sell }
    }

    pub fn last_id(&self) -> OrderId {
        self.last_id
    }

    /// Go on numbering after `last_id`, so that an id is never used twice in one account.
    pub fn resume_after(&mut self, last_id: OrderId) {
        self.last_id = self.last_id.max(last_id);
    }

    pub fn open_orders(&self) -> usize {
        self.working.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exchange::DoneReason;
    use crate::ledger::Fill;

    fn quotes(bid: Ticks, ask: Ticks) -> Targets {
        Targets {
            bid: Some(Level { px: bid, qty: 2 }),
            ask: Some(Level { px: ask, qty: 2 }),
            take: None,
        }
    }

    fn step(m: &mut OrderManager, t: &Targets) -> (Vec<OrderId>, Vec<NewOrder>) {
        let (mut cancels, mut news) = (vec![], vec![]);
        m.stale_quotes(t, &mut cancels);
        m.missing(t, &mut news);
        news.iter().for_each(|o| m.register(*o));
        (cancels, news)
    }

    #[test]
    fn unchanged_targets_send_nothing() {
        let mut m = OrderManager::default();
        assert_eq!(step(&mut m, &quotes(99, 101)).1.len(), 2);
        assert_eq!(step(&mut m, &quotes(99, 101)), (vec![], vec![]));
    }

    #[test]
    fn a_moved_quote_is_replaced_only_once_the_old_one_is_gone() {
        let mut m = OrderManager::default();
        step(&mut m, &quotes(99, 101));
        let (cancels, news) = step(&mut m, &quotes(98, 101));
        assert_eq!((cancels.len(), news.len()), (1, 0));
        assert_eq!(m.exposure(0).open_buy, 2, "the old bid can still fill");
        assert_eq!(step(&mut m, &quotes(98, 101)), (vec![], vec![]));
        m.on_report(&Report::Done { id: cancels[0], reason: DoneReason::Cancelled });
        let (_, news) = step(&mut m, &quotes(98, 101));
        assert_eq!((news.len(), news[0].px, news[0].qty), (1, 98, 2));
    }

    #[test]
    fn partial_fills_reduce_exposure() {
        let mut m = OrderManager::default();
        let (_, news) = step(&mut m, &quotes(99, 101));
        let fill = Fill { ts: 0, side: Side::Buy, px: 99, qty: 1, maker: true };
        m.on_report(&Report::Filled { id: news[0].id, fill });
        assert_eq!(m.exposure(1).open_buy, 1);
    }

    #[test]
    fn only_one_aggressive_order_at_a_time() {
        let mut m = OrderManager::default();
        let take = Some(Take { side: Side::Buy, qty: 1, limit: 100 });
        let t = Targets { take, ..Default::default() };
        assert_eq!(step(&mut m, &t).1.len(), 1);
        assert_eq!(step(&mut m, &t).1.len(), 0);
    }
}
