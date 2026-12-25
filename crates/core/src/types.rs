//! Market events and exact money.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Neg, Sub, SubAssign};

/// Exchange time, milliseconds since the Unix epoch.
pub type Ms = i64;
/// Latest time accepted, in the year 2255. Anything later is corrupt data and would
/// overflow the arithmetic on times.
pub const MAX_TS: Ms = 9_000_000_000_000;
/// Price in units of the instrument's tick.
pub type Ticks = i64;
/// Size in units of the instrument's lot; signed when it denotes a position.
pub type Lots = i64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    Buy,
    Sell,
}

impl Side {
    /// +1 for a buy, -1 for a sell.
    pub const fn sign(self) -> i64 {
        match self {
            Side::Buy => 1,
            Side::Sell => -1,
        }
    }

    pub const fn opposite(self) -> Side {
        match self {
            Side::Buy => Side::Sell,
            Side::Sell => Side::Buy,
        }
    }
}

/// Best bid and ask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quote {
    pub bid_px: Ticks,
    pub bid_qty: Lots,
    pub ask_px: Ticks,
    pub ask_qty: Lots,
}

impl Quote {
    /// Mid price in ticks.
    pub fn mid(&self) -> f64 {
        0.5 * (self.bid_px + self.ask_px) as f64
    }

    pub fn spread(&self) -> Ticks {
        self.ask_px - self.bid_px
    }

    /// Price at which an aggressive order of the given side trades.
    pub fn touch(&self, aggressor: Side) -> Ticks {
        match aggressor {
            Side::Buy => self.ask_px,
            Side::Sell => self.bid_px,
        }
    }

    /// A quote the engine can act on: two-sided, not crossed, with size on both sides.
    pub fn is_valid(&self) -> bool {
        self.bid_px > 0 && self.ask_px > self.bid_px && self.bid_qty > 0 && self.ask_qty > 0
    }
}

/// A public trade. `aggressor` is the side that crossed the spread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trade {
    pub px: Ticks,
    pub qty: Lots,
    pub aggressor: Side,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Quote(Quote),
    Trade(Trade),
}

impl Event {
    /// Invalid events only tell that time has passed.
    pub fn is_valid(&self) -> bool {
        match self {
            Event::Quote(q) => q.is_valid(),
            Event::Trade(t) => t.px > 0 && t.qty > 0,
        }
    }
}

const NANO: f64 = 1e9;

/// Contract specification. Tick and lot are held in billionths so notionals are exact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Instrument {
    pub symbol: String,
    tick_nano: i64,
    lot_nano: i64,
}

impl Instrument {
    /// Build from decimal sizes. Returns `None` when a size is not a positive multiple of
    /// one billionth, because money computed from it would no longer be exact.
    pub fn new(symbol: &str, tick: f64, lot: f64) -> Option<Self> {
        let nano = |x: f64| {
            let n = (x * NANO).round();
            let exact = (x * NANO - n).abs() < 1e-3;
            (exact && (1.0..=1e18).contains(&n)).then_some(n as i64)
        };
        Some(Self { symbol: symbol.to_string(), tick_nano: nano(tick)?, lot_nano: nano(lot)? })
    }

    pub fn tick(&self) -> f64 {
        self.tick_nano as f64 / NANO
    }

    pub fn lot(&self) -> f64 {
        self.lot_nano as f64 / NANO
    }

    /// Exact value of `qty` lots at `px` ticks. Signed when `qty` is signed.
    pub fn notional(&self, px: Ticks, qty: Lots) -> Money {
        Money(px as i128 * qty as i128 * self.tick_nano as i128 * self.lot_nano as i128)
    }

    /// Exact value of a position marked at mid, which may fall between two ticks.
    pub fn mark(&self, quote: &Quote, qty: Lots) -> Money {
        Money(self.notional(quote.bid_px + quote.ask_px, qty).0 / 2)
    }
}

/// Quote-currency amount in units of 1e-18, so tick * lot products need no rounding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Money(pub i128);

// JSON numbers cannot carry 128 bits everywhere, so money is serialized as a string.
impl Serialize for Money {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(&self.0)
    }
}
impl<'de> Deserialize<'de> for Money {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(d)?;
        raw.parse().map(Money).map_err(serde::de::Error::custom)
    }
}

const ATTO: f64 = 1e18;
/// Fee rates are integers in units of 1e-8, i.e. one unit is 0.0001 bps.
const FEE_UNIT: i128 = 100_000_000;

impl Money {
    pub const ZERO: Money = Money(0);

    pub fn from_f64(x: f64) -> Self {
        // Split off the integer part first: f64 cannot hold large amounts at 1e-18.
        let whole = x.trunc();
        Money(whole as i128 * ATTO as i128 + ((x - whole) * ATTO) as i128)
    }

    pub fn to_f64(self) -> f64 {
        const UNIT: i128 = ATTO as i128;
        (self.0 / UNIT) as f64 + (self.0 % UNIT) as f64 / ATTO
    }

    pub fn abs(self) -> Self {
        Money(self.0.abs())
    }

    /// Fee on this notional at a rate in basis points. Rounded up, against the trader; a
    /// negative rate is a rebate and is rounded down in magnitude for the same reason.
    pub fn fee(self, rate_bps: f64) -> Self {
        let rate = (rate_bps * 1e4).round() as i128;
        let raw = self.0.abs() * rate;
        Money(raw.div_euclid(FEE_UNIT) + i128::from(raw.rem_euclid(FEE_UNIT) != 0))
    }
}

impl Add for Money {
    type Output = Money;
    fn add(self, o: Money) -> Money {
        Money(self.0 + o.0)
    }
}
impl Sub for Money {
    type Output = Money;
    fn sub(self, o: Money) -> Money {
        Money(self.0 - o.0)
    }
}
impl Neg for Money {
    type Output = Money;
    fn neg(self) -> Money {
        Money(-self.0)
    }
}
impl AddAssign for Money {
    fn add_assign(&mut self, o: Money) {
        self.0 += o.0;
    }
}
impl SubAssign for Money {
    fn sub_assign(&mut self, o: Money) {
        self.0 -= o.0;
    }
}
impl Sum for Money {
    fn sum<I: Iterator<Item = Money>>(it: I) -> Money {
        it.fold(Money::ZERO, Add::add)
    }
}
impl fmt::Display for Money {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.8}", self.to_f64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notional_is_exact() {
        let btc = Instrument::new("BTCUSDT", 0.1, 0.001).unwrap();
        // 63603.7 * 0.591 = 37589.7867
        let n = btc.notional(636_037, 591);
        assert_eq!(n, Money(37_589_786_700_000_000_000_000));
        assert_eq!(btc.notional(636_037, -591), -n);
    }

    #[test]
    fn mark_uses_the_half_tick() {
        let btc = Instrument::new("BTCUSDT", 0.1, 0.001).unwrap();
        let q = Quote { bid_px: 1000, bid_qty: 1, ask_px: 1001, ask_qty: 1 };
        assert_eq!(btc.mark(&q, 1000).to_f64(), 100.05);
    }

    #[test]
    fn fees_round_against_the_trader() {
        assert_eq!(Money::from_f64(100.0).fee(5.0), Money::from_f64(0.05));
        assert_eq!(Money(1).fee(5.0), Money(1));
        assert_eq!(Money(1).fee(-5.0), Money(0));
        assert_eq!(Money::from_f64(-100.0).fee(2.0), Money::from_f64(0.02));
    }

    #[test]
    fn instrument_rejects_inexact_sizes() {
        assert!(Instrument::new("X", 1e-10, 1.0).is_none());
        assert!(Instrument::new("X", 0.0, 1.0).is_none());
        assert!(Instrument::new("X", 0.1, -1.0).is_none());
    }
}
