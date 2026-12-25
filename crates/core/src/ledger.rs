//! Exact position and P&L accounting.
//!
//! Average-cost method on integers. The identity
//! `equity = initial + realized + unrealized - fees` holds to the last digit after any
//! sequence of fills; it is checked by a property test rather than trusted.

use crate::types::{Instrument, Lots, Money, Ms, Quote, Side, Ticks};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fill {
    pub ts: Ms,
    pub side: Side,
    pub px: Ticks,
    pub qty: Lots,
    /// True when the order was resting and provided liquidity.
    pub maker: bool,
}

/// Fee schedule in basis points of notional. Negative rates are rebates.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fees {
    pub maker_bps: f64,
    pub taker_bps: f64,
}

/// Serializable so that the live service can resume after a restart without losing a cent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ledger {
    inst: Instrument,
    fees: Fees,
    initial: Money,
    cash: Money,
    position: Lots,
    /// Signed entry value of the open position.
    basis: Money,
    realized: Money,
    fees_paid: Money,
    turnover: Money,
    fills: u64,
}

/// What a single fill did to the account.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Booked {
    pub fee: Money,
    /// P&L locked in by the part of the fill that reduced the position, before fees.
    pub realized: Money,
    pub closed: Lots,
}

impl Ledger {
    pub fn new(inst: Instrument, fees: Fees, initial: Money) -> Self {
        Self {
            inst,
            fees,
            initial,
            cash: initial,
            position: 0,
            basis: Money::ZERO,
            realized: Money::ZERO,
            fees_paid: Money::ZERO,
            turnover: Money::ZERO,
            fills: 0,
        }
    }

    pub fn apply(&mut self, fill: &Fill) -> Booked {
        debug_assert!(fill.qty > 0 && fill.px > 0);
        let signed = fill.side.sign() * fill.qty;
        let value = self.inst.notional(fill.px, signed);
        let rate = if fill.maker { self.fees.maker_bps } else { self.fees.taker_bps };
        let fee = value.fee(rate);

        self.cash -= value + fee;
        self.fees_paid += fee;
        self.turnover += value.abs();
        self.fills += 1;

        let closed = if self.position.signum() * signed.signum() < 0 {
            fill.qty.min(self.position.abs())
        } else {
            0
        };
        let mut realized = Money::ZERO;
        if closed > 0 {
            // Release basis pro rata. Any indivisible remainder stays in the basis, so the
            // accounting identity is preserved exactly.
            let released = Money(self.basis.0 * closed as i128 / self.position.abs() as i128);
            let exit = self.inst.notional(fill.px, self.position.signum() * closed);
            realized = exit - released;
            self.basis -= released;
            self.realized += realized;
        }
        let opened = signed.signum() * (fill.qty - closed);
        self.basis += self.inst.notional(fill.px, opened);
        self.position += signed;
        Booked { fee, realized, closed }
    }

    pub fn equity(&self, quote: &Quote) -> Money {
        self.cash + self.inst.mark(quote, self.position)
    }

    pub fn unrealized(&self, quote: &Quote) -> Money {
        self.inst.mark(quote, self.position) - self.basis
    }

    /// Average entry price in ticks, for display only.
    pub fn entry_px(&self) -> Option<f64> {
        let unit = self.inst.notional(1, self.position);
        (self.position != 0).then(|| self.basis.0 as f64 / unit.0 as f64)
    }

    pub fn instrument(&self) -> &Instrument {
        &self.inst
    }
    pub fn initial(&self) -> Money {
        self.initial
    }
    pub fn cash(&self) -> Money {
        self.cash
    }
    pub fn position(&self) -> Lots {
        self.position
    }
    pub fn realized(&self) -> Money {
        self.realized
    }
    pub fn fees_paid(&self) -> Money {
        self.fees_paid
    }
    pub fn turnover(&self) -> Money {
        self.turnover
    }
    pub fn fills(&self) -> u64 {
        self.fills
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const NO_FEES: Fees = Fees { maker_bps: 0.0, taker_bps: 0.0 };

    fn ledger(fees: Fees) -> Ledger {
        let inst = Instrument::new("BTCUSDT", 0.1, 0.001).unwrap();
        Ledger::new(inst, fees, Money::from_f64(10_000.0))
    }

    fn fill(side: Side, px: Ticks, qty: Lots) -> Fill {
        Fill { ts: 0, side, px, qty, maker: false }
    }

    fn at(px: Ticks) -> Quote {
        Quote { bid_px: px, bid_qty: 1, ask_px: px, ask_qty: 1 }
    }

    /// The legacy broker averaged the exit price into the entry when a position was only
    /// partly closed, which corrupted every later P&L figure.
    #[test]
    fn partial_close_keeps_the_entry_price() {
        let mut l = ledger(NO_FEES);
        l.apply(&fill(Side::Buy, 1000, 10));
        let b = l.apply(&fill(Side::Sell, 1100, 5));
        assert_eq!(l.entry_px(), Some(1000.0));
        assert_eq!((l.position(), b.closed), (5, 5));
        // 5 lots * 100 ticks * 0.1 * 0.001 = 0.05
        assert_eq!(b.realized, Money::from_f64(0.05));
    }

    /// The legacy broker charged no fee on sells and left inventory out of equity.
    #[test]
    fn both_sides_pay_fees_and_inventory_counts_in_equity() {
        let mut l = ledger(Fees { maker_bps: 0.0, taker_bps: 10.0 });
        let b1 = l.apply(&fill(Side::Buy, 500_000, 100));
        assert_eq!(b1.fee, Money::from_f64(5.0));
        assert_eq!(l.equity(&at(500_000)), Money::from_f64(9_995.0));
        let b2 = l.apply(&fill(Side::Sell, 500_000, 100));
        assert_eq!(b2.fee, Money::from_f64(5.0));
        assert_eq!(l.equity(&at(500_000)), Money::from_f64(9_990.0));
        assert_eq!(l.cash(), l.equity(&at(1)));
    }

    #[test]
    fn flipping_through_zero_restarts_the_entry() {
        let mut l = ledger(NO_FEES);
        l.apply(&fill(Side::Buy, 1000, 10));
        let b = l.apply(&fill(Side::Sell, 900, 25));
        assert_eq!((l.position(), b.closed), (-15, 10));
        assert_eq!(l.entry_px(), Some(900.0));
        assert_eq!(b.realized, Money::from_f64(-0.1));
    }

    #[test]
    fn survives_a_json_round_trip_exactly() {
        let mut l = ledger(Fees { maker_bps: 2.0, taker_bps: 5.0 });
        l.apply(&fill(Side::Buy, 1_234_567, 89));
        l.apply(&fill(Side::Sell, 1_234_321, 13));
        let back: Ledger = serde_json::from_str(&serde_json::to_string(&l).unwrap()).unwrap();
        assert_eq!(back, l);
    }

    proptest! {
        #[test]
        fn accounting_identity_is_exact(
            fills in prop::collection::vec((any::<bool>(), 1i64..2_000_000, 1i64..5_000, any::<bool>()), 1..200),
            mark in 1i64..2_000_000,
            maker_bps in -1.0f64..5.0, taker_bps in 0.0f64..10.0,
        ) {
            let mut l = ledger(Fees { maker_bps, taker_bps });
            let mut position = 0;
            for (buy, px, qty, maker) in fills {
                let side = if buy { Side::Buy } else { Side::Sell };
                l.apply(&Fill { ts: 0, side, px, qty, maker });
                position += side.sign() * qty;
                let q = Quote { bid_px: mark, bid_qty: 1, ask_px: mark + 1, ask_qty: 1 };
                prop_assert_eq!(l.position(), position);
                prop_assert_eq!(
                    l.equity(&q),
                    l.initial() + l.realized() + l.unrealized(&q) - l.fees_paid()
                );
                if position == 0 {
                    prop_assert_eq!(l.unrealized(&q), Money::ZERO);
                }
            }
        }
    }
}
