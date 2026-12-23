//! Pre-trade risk, evaluated in process on every order.
//!
//! A check that lives in another service adds a network hop and a way to be skipped. Here
//! the order cannot reach the exchange without passing through [`Risk::check`].

use crate::exchange::NewOrder;
use crate::types::{Lots, Money, Ms, Quote, Side};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RiskLimits {
    /// Largest absolute position, counting open orders as if they had filled.
    pub max_position: Lots,
    pub max_order: Lots,
    /// Farthest an order may be priced through the mid, in basis points.
    pub price_band_bps: f64,
    pub max_orders_per_sec: f64,
    /// Loss from the equity peak, as a fraction of the peak, that trips the kill switch.
    pub max_drawdown: f64,
    /// Quotes older than this block trading. Trades and quotes come from separate
    /// connections, so one can die while the other keeps the process looking alive.
    pub max_quote_age_ms: Ms,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Reject {
    Killed,
    StaleQuote,
    OrderSize,
    Position,
    PriceBand,
    RateLimit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KillReason {
    Drawdown,
    Manual,
}

/// Exposure the new order is added to.
#[derive(Clone, Copy, Debug, Default)]
pub struct Exposure {
    pub position: Lots,
    pub open_buy: Lots,
    pub open_sell: Lots,
}

#[derive(Debug)]
pub struct Risk {
    limits: RiskLimits,
    peak: Money,
    killed: Option<KillReason>,
    tokens: f64,
    refilled_at: Ms,
}

impl Risk {
    pub fn new(limits: RiskLimits, equity: Money) -> Self {
        let tokens = limits.max_orders_per_sec.max(1.0);
        Self { limits, peak: equity, killed: None, tokens, refilled_at: Ms::MIN }
    }

    /// Decide whether `order` may be sent, given the last quote and when it was stamped.
    pub fn check(
        &mut self,
        now: Ms,
        order: &NewOrder,
        exposure: Exposure,
        (quote_ts, quote): (Ms, &Quote),
    ) -> Result<(), Reject> {
        let NewOrder { side, px, qty, .. } = *order;
        // An order that only shrinks the position must stay possible in every state,
        // otherwise a tripped limit would lock the risk in.
        let reducing = exposure.position * side.sign() < 0 && qty <= exposure.position.abs();
        if self.killed.is_some() && !reducing {
            return Err(Reject::Killed);
        }
        if now - quote_ts > self.limits.max_quote_age_ms {
            return Err(Reject::StaleQuote);
        }
        if qty <= 0 || (!reducing && qty > self.limits.max_order) {
            return Err(Reject::OrderSize);
        }
        if !reducing {
            let worst = match side {
                Side::Buy => exposure.position + exposure.open_buy + qty,
                Side::Sell => -(exposure.position - exposure.open_sell - qty),
            };
            if worst > self.limits.max_position {
                return Err(Reject::Position);
            }
        }
        let through = (px as f64 / quote.mid() - 1.0) * 1e4 * side.sign() as f64;
        if through > self.limits.price_band_bps {
            return Err(Reject::PriceBand);
        }
        self.take_token(now)
    }

    fn take_token(&mut self, now: Ms) -> Result<(), Reject> {
        let rate = self.limits.max_orders_per_sec;
        let elapsed = now.saturating_sub(self.refilled_at).max(0) as f64 / 1e3;
        self.tokens = (self.tokens + elapsed * rate).min(rate.max(1.0));
        self.refilled_at = now;
        if self.tokens < 1.0 {
            return Err(Reject::RateLimit);
        }
        self.tokens -= 1.0;
        Ok(())
    }

    /// Update the drawdown control. Returns true when this call tripped the switch.
    pub fn on_equity(&mut self, equity: Money) -> bool {
        self.peak = self.peak.max(equity);
        let floor = self.peak.to_f64() * (1.0 - self.limits.max_drawdown);
        if self.killed.is_none() && equity.to_f64() < floor {
            self.killed = Some(KillReason::Drawdown);
            return true;
        }
        false
    }

    /// Latches until [`Risk::rearm`].
    pub fn kill(&mut self, reason: KillReason) {
        self.killed.get_or_insert(reason);
    }

    /// Clear the switch and measure drawdown from here on.
    pub fn rearm(&mut self, equity: Money) {
        self.killed = None;
        self.peak = equity;
    }

    pub fn killed(&self) -> Option<KillReason> {
        self.killed
    }

    pub fn limits(&self) -> &RiskLimits {
        &self.limits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exchange::OrderKind;
    use crate::types::Ticks;

    const Q: Quote = Quote { bid_px: 9_999, bid_qty: 5, ask_px: 10_001, ask_qty: 5 };

    fn risk() -> Risk {
        let limits = RiskLimits {
            max_position: 100,
            max_order: 50,
            price_band_bps: 20.0,
            max_orders_per_sec: 10.0,
            max_drawdown: 0.05,
            max_quote_age_ms: 1000,
        };
        Risk::new(limits, Money::from_f64(1000.0))
    }

    fn send(
        r: &mut Risk,
        now: Ms,
        side: Side,
        px: Ticks,
        qty: Lots,
        e: Exposure,
    ) -> Result<(), Reject> {
        let order = NewOrder { id: 0, side, px, qty, kind: OrderKind::Ioc };
        r.check(now, &order, e, (0, &Q))
    }

    fn pos(position: Lots) -> Exposure {
        Exposure { position, ..Default::default() }
    }

    #[test]
    fn position_limit_counts_open_orders() {
        let mut r = risk();
        let e = Exposure { position: 40, open_buy: 30, open_sell: 0 };
        assert_eq!(send(&mut r, 0, Side::Buy, 10_000, 31, e), Err(Reject::Position));
        assert_eq!(send(&mut r, 0, Side::Buy, 10_000, 30, e), Ok(()));
        let e = Exposure { position: -90, open_buy: 0, open_sell: 5 };
        assert_eq!(send(&mut r, 0, Side::Sell, 10_000, 6, e), Err(Reject::Position));
    }

    #[test]
    fn price_band_is_one_sided() {
        let mut r = risk();
        assert_eq!(send(&mut r, 0, Side::Buy, 10_021, 1, pos(0)), Err(Reject::PriceBand));
        assert_eq!(send(&mut r, 0, Side::Buy, 9_000, 1, pos(0)), Ok(()));
        assert_eq!(send(&mut r, 0, Side::Sell, 9_979, 1, pos(0)), Err(Reject::PriceBand));
    }

    #[test]
    fn stale_quotes_block_even_reducing_orders() {
        let mut r = risk();
        assert_eq!(send(&mut r, 1001, Side::Sell, 10_000, 1, pos(5)), Err(Reject::StaleQuote));
    }

    #[test]
    fn rate_limit_refills_with_time() {
        let mut r = risk();
        let mut at = |t| send(&mut r, t, Side::Buy, 10_000, 1, pos(0));
        assert!((0..10).all(|_| at(0).is_ok()));
        assert_eq!(at(0), Err(Reject::RateLimit));
        assert_eq!(at(100), Ok(()));
        assert_eq!(at(100), Err(Reject::RateLimit));
    }

    #[test]
    fn drawdown_trips_latches_and_still_allows_the_exit() {
        let mut r = risk();
        assert!(!r.on_equity(Money::from_f64(1100.0)));
        assert!(!r.on_equity(Money::from_f64(1045.1)));
        assert!(r.on_equity(Money::from_f64(1044.9)));
        assert!(!r.on_equity(Money::from_f64(2000.0)), "a rebound must not re-enable trading");
        assert_eq!(send(&mut r, 0, Side::Buy, 10_000, 1, pos(10)), Err(Reject::Killed));
        assert_eq!(send(&mut r, 0, Side::Sell, 10_000, 11, pos(10)), Err(Reject::Killed));
        assert_eq!(send(&mut r, 0, Side::Sell, 10_000, 10, pos(10)), Ok(()));
        r.rearm(Money::from_f64(900.0));
        assert_eq!(send(&mut r, 0, Side::Buy, 10_000, 1, pos(0)), Ok(()));
    }
}
