//! Trading rules. A strategy maps the current state to the orders it wants working; it
//! never talks to the exchange, tracks orders or checks limits.

use crate::engine::MAX_LOTS;
use crate::orders::{Level, Take, Targets};
use crate::types::{Lots, Ms, Quote, Side, Ticks};
use serde::{Deserialize, Serialize};

/// Floating-point noise, in ticks. Without it a fair value that lands exactly on a tick
/// can be rounded one tick away from where it belongs.
const ROUNDING: f64 = 1e-6;

#[derive(Clone, Copy, Debug)]
pub struct Context {
    pub ts: Ms,
    pub quote: Quote,
    /// Expected mid move over the model horizon, basis points.
    pub forecast_bps: f64,
    pub position: Lots,
    /// Size of our orders that may still fill, on both sides.
    pub working: Lots,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Strategy {
    /// No trading. The engine still computes and scores forecasts.
    Observe,
    /// Cross the spread when the forecast exceeds a threshold, hold while it lasts.
    Taker(Taker),
    /// Quote both sides around a fair value shifted by the forecast and by inventory.
    Maker(Maker),
    /// Work a schedule of parent orders at the lowest cost.
    Executor(Executor),
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Taker {
    pub size: Lots,
    /// Forecast needed to open a position, basis points.
    pub enter_bps: f64,
    /// A long is closed once the forecast falls below this (mirrored for shorts). A
    /// negative value waits for the forecast to turn against the position.
    pub exit_bps: f64,
    /// How far through the touch the order may trade, basis points.
    pub slip_bps: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Maker {
    pub size: Lots,
    pub max_position: Lots,
    /// Distance of each quote from fair value, basis points.
    pub half_spread_bps: f64,
    /// Fraction of the forecast added to fair value.
    pub alpha_gain: f64,
    /// Shift of fair value against a full inventory, basis points.
    pub skew_bps: f64,
}

/// Execution algorithm. Every `window_ms` a parent order for `size` lots must be completed:
/// a buy in even windows, a sell in odd ones, so the position alternates between `size` and
/// zero. What is measured is the cost of completing it, not a profit.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Executor {
    pub size: Lots,
    pub window_ms: Ms,
    /// Rest at the touch while waiting. Otherwise only aggressive orders are used.
    pub passive: bool,
    /// Cross the spread as soon as the forecast says the price will move away by at least
    /// this much, basis points. `None` ignores the forecast; a large negative value
    /// crosses immediately.
    pub cross_bps: Option<f64>,
    /// Do not rest while the forecast says the price will come to us by at least this
    /// much, basis points: a fill at that moment would be bought just before it gets
    /// cheaper. `None` always rests.
    #[serde(default)]
    pub pull_bps: Option<f64>,
}

impl Strategy {
    /// Prices are computed from these numbers, so they must be finite and sane. Thresholds
    /// that are only compared with the forecast may take any value except NaN.
    pub fn check(&self) -> Result<(), String> {
        let size = |x: Lots| (1..=MAX_LOTS).contains(&x);
        let bps = |x: f64| x.abs() <= 1e4;
        let ok = match self {
            Strategy::Observe => true,
            Strategy::Taker(p) => {
                size(p.size) && bps(p.slip_bps) && !p.enter_bps.is_nan() && !p.exit_bps.is_nan()
            }
            Strategy::Maker(p) => {
                size(p.size)
                    && size(p.max_position)
                    && [p.half_spread_bps, p.alpha_gain, p.skew_bps].into_iter().all(bps)
            }
            Strategy::Executor(p) => {
                let thresholds = [p.cross_bps, p.pull_bps];
                size(p.size)
                    && (1..=86_400_000).contains(&p.window_ms)
                    && !thresholds.into_iter().flatten().any(f64::is_nan)
            }
        };
        if ok { Ok(()) } else { Err(format!("strategy parameters are out of range: {self:?}")) }
    }
    pub fn decide(&self, c: &Context) -> Targets {
        match self {
            Strategy::Observe => Targets::default(),
            Strategy::Taker(p) => p.decide(c),
            Strategy::Maker(p) => p.decide(c),
            Strategy::Executor(p) => p.decide(c),
        }
    }
}

impl Taker {
    fn decide(&self, c: &Context) -> Targets {
        let held = c.position.signum();
        let f = c.forecast_bps;
        let wanted = if f >= self.enter_bps {
            1
        } else if f <= -self.enter_bps {
            -1
        } else if held != 0 && f * held as f64 >= self.exit_bps {
            held
        } else {
            0
        };
        // A reversal is an exit followed by an entry. In a single order, a limit that stops
        // the entry would also stop the exit.
        let gap = match held {
            _ if wanted == held => return Targets::default(),
            0 => wanted * self.size,
            _ => -c.position,
        };
        let side = if gap > 0 { Side::Buy } else { Side::Sell };
        let take =
            Take { side, qty: gap.abs(), limit: through_touch(&c.quote, side, self.slip_bps) };
        Targets { take: Some(take), ..Default::default() }
    }
}

impl Maker {
    fn decide(&self, c: &Context) -> Targets {
        let inventory = c.position as f64 / self.max_position as f64;
        let shift = self.alpha_gain * c.forecast_bps - self.skew_bps * inventory;
        let fair = c.quote.mid() * (1.0 + shift / 1e4);
        let half = c.quote.mid() * self.half_spread_bps / 1e4;
        // Stay passive: never quote at or through the opposite side.
        let bid = ((fair - half + ROUNDING).floor() as Ticks).min(c.quote.ask_px - 1);
        let ask = ((fair + half - ROUNDING).ceil() as Ticks).max(c.quote.bid_px + 1);
        let quote = |px, room: Lots| {
            let qty = self.size.min(room);
            (qty > 0).then_some(Level { px, qty })
        };
        Targets {
            bid: quote(bid, self.max_position - c.position),
            ask: quote(ask, self.max_position + c.position),
            take: None,
        }
    }
}

/// How far through the touch the executor may trade, basis points.
const EXECUTOR_SLIP_BPS: f64 = 5.0;

impl Executor {
    /// Start time and side of the parent order active at `ts`.
    pub fn parent(&self, ts: Ms) -> (Ms, Side) {
        let k = ts.div_euclid(self.window_ms);
        let side = if k.rem_euclid(2) == 0 { Side::Buy } else { Side::Sell };
        (k * self.window_ms, side)
    }

    /// Size still to be traded by a parent order on `side`.
    pub fn left(&self, side: Side, position: Lots) -> Lots {
        let goal = if side == Side::Buy { self.size } else { 0 };
        (goal - position) * side.sign()
    }

    /// End of each window that is reserved for finishing aggressively.
    pub fn finishing_ms(&self) -> Ms {
        self.window_ms / 10
    }

    fn decide(&self, c: &Context) -> Targets {
        let (start, side) = self.parent(c.ts);
        let left = self.left(side, c.position);
        if left <= 0 {
            return Targets::default();
        }
        let closing = c.ts - start >= self.window_ms - self.finishing_ms();
        let adverse = c.forecast_bps * side.sign() as f64;
        let moving_away = self.cross_bps.is_some_and(|b| adverse >= b);
        if closing || moving_away {
            // Wait until our resting order is confirmed gone, or both could fill.
            let limit = through_touch(&c.quote, side, EXECUTOR_SLIP_BPS);
            let take = (c.working == 0).then_some(Take { side, qty: left, limit });
            return Targets { take, ..Default::default() };
        }
        let coming_closer = self.pull_bps.is_some_and(|b| -adverse >= b);
        let join = Level { px: c.quote.touch(side.opposite()), qty: left };
        match (self.passive && !coming_closer, side) {
            (true, Side::Buy) => Targets { bid: Some(join), ..Default::default() },
            (true, Side::Sell) => Targets { ask: Some(join), ..Default::default() },
            (false, _) => Targets::default(),
        }
    }
}

/// Price `slip_bps` beyond the touch for an aggressive order.
pub fn through_touch(q: &Quote, side: Side, slip_bps: f64) -> Ticks {
    let slip = (q.mid() * slip_bps / 1e4).floor() as Ticks;
    q.touch(side) + side.sign() * slip
}

#[cfg(test)]
mod tests {
    use super::*;

    const Q: Quote = Quote { bid_px: 99_999, bid_qty: 5, ask_px: 100_001, ask_qty: 5 };

    fn ctx(forecast_bps: f64, position: Lots) -> Context {
        Context { ts: 0, quote: Q, forecast_bps, position, working: 0 }
    }

    #[test]
    fn taker_enters_holds_exits_and_reverses() {
        let s = Taker { size: 10, enter_bps: 5.0, exit_bps: 0.0, slip_bps: 1.0 };
        let take = |f, p| s.decide(&ctx(f, p)).take.map(|t| (t.side, t.qty));
        assert_eq!(take(4.9, 0), None);
        assert_eq!(take(5.0, 0), Some((Side::Buy, 10)));
        assert_eq!(take(0.1, 10), None, "keeps the position while the signal agrees");
        assert_eq!(take(-0.1, 10), Some((Side::Sell, 10)));
        assert_eq!(take(-5.0, 10), Some((Side::Sell, 10)), "leaves before it reverses");
        assert_eq!(take(-5.0, -10), None);
        assert_eq!(take(1.0, -10), Some((Side::Buy, 10)));
        assert_eq!(s.decide(&ctx(9.0, 0)).take.unwrap().limit, 100_011);
    }

    fn maker() -> Maker {
        Maker { size: 5, max_position: 20, half_spread_bps: 1.0, alpha_gain: 1.0, skew_bps: 2.0 }
    }

    #[test]
    fn maker_is_symmetric_when_flat_with_no_signal() {
        let t = maker().decide(&ctx(0.0, 0));
        assert_eq!((t.bid.unwrap().px, t.ask.unwrap().px), (99_990, 100_010));
    }

    #[test]
    fn maker_leans_with_the_forecast_and_against_inventory() {
        let up = maker().decide(&ctx(0.5, 0));
        assert_eq!((up.bid.unwrap().px, up.ask.unwrap().px), (99_995, 100_015));
        let long = maker().decide(&ctx(0.0, 10));
        assert_eq!((long.bid.unwrap().px, long.ask.unwrap().px), (99_980, 100_000));
    }

    #[test]
    fn maker_respects_inventory_and_never_crosses() {
        let full = maker().decide(&ctx(0.0, 20));
        assert_eq!(full.bid, None);
        assert_eq!(full.ask.unwrap().qty, 5);
        assert_eq!(maker().decide(&ctx(0.0, 18)).bid.unwrap().qty, 2);
        let strong = maker().decide(&ctx(50.0, 0));
        assert_eq!(strong.bid.unwrap().px, Q.ask_px - 1);
    }

    fn executor(passive: bool, cross_bps: Option<f64>) -> Executor {
        Executor { size: 10, window_ms: 60_000, passive, cross_bps, pull_bps: None }
    }

    #[test]
    fn executor_alternates_sides_and_stops_when_done() {
        let e = executor(false, Some(-1e9));
        let at = |ts, position| e.decide(&Context { ts, ..ctx(0.0, position) }).take;
        assert_eq!(at(0, 0).map(|t| (t.side, t.qty)), Some((Side::Buy, 10)));
        assert_eq!(at(1_000, 4).map(|t| t.qty), Some(6));
        assert_eq!(at(2_000, 10), None);
        assert_eq!(at(60_000, 10).map(|t| (t.side, t.qty)), Some((Side::Sell, 10)));
        assert_eq!(at(61_000, 0), None);
    }

    #[test]
    fn executor_rests_until_the_price_is_about_to_leave() {
        let e = executor(true, Some(0.3));
        let calm = e.decide(&ctx(0.2, 0));
        assert_eq!((calm.bid, calm.take), (Some(Level { px: Q.bid_px, qty: 10 }), None));
        let leaving = e.decide(&ctx(0.3, 0));
        assert_eq!((leaving.bid, leaving.take.map(|t| t.qty)), (None, Some(10)));
        // For a sell, the price leaves when it falls.
        let sell = |f| e.decide(&Context { ts: 60_000, ..ctx(f, 10) });
        assert!(sell(0.3).take.is_none() && sell(-0.3).take.is_some());
    }

    #[test]
    fn executor_steps_back_when_the_price_is_coming() {
        let e = Executor { pull_bps: Some(0.2), ..executor(true, None) };
        assert!(e.decide(&ctx(-0.1, 0)).bid.is_some());
        assert_eq!(e.decide(&ctx(-0.2, 0)), Targets::default());
    }

    #[test]
    fn executor_never_has_two_orders_that_could_both_fill() {
        let c = Context { working: 10, ..ctx(5.0, 0) };
        assert_eq!(executor(true, Some(0.3)).decide(&c), Targets::default());
    }

    #[test]
    fn executor_finishes_inside_the_window() {
        let e = executor(true, None);
        let at = |ts| e.decide(&Context { ts, ..ctx(-9.0, 0) });
        assert!(at(53_999).take.is_none());
        assert!(at(54_000).take.is_some());
    }
}
