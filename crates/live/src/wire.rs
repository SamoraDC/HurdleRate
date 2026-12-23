//! Binance stream messages, converted to integer ticks and lots without passing through `f64`.

use orpflow_core::types::{Event, Ms, Quote, Side, Trade};
use serde::Deserialize;
use serde_json::value::RawValue;

const FRACTION_DIGITS: usize = 9;
const NANO: u128 = 1_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecimalError {
    Malformed,
    Overflow,
    /// Not a multiple of the tick or lot size.
    OffGrid,
}

/// A non-negative decimal string in billionths, exactly.
pub fn parse_nano(s: &str) -> Result<u128, DecimalError> {
    let (whole, fraction) = match s.split_once('.') {
        Some((w, f)) if !f.is_empty() => (w, f),
        Some(_) => return Err(DecimalError::Malformed),
        None => (s, ""),
    };
    let digits = |x: &str| x.bytes().all(|b| b.is_ascii_digit());
    if whole.is_empty() || !digits(whole) || !digits(fraction) {
        return Err(DecimalError::Malformed);
    }
    let (kept, excess) = fraction.split_at(fraction.len().min(FRACTION_DIGITS));
    if excess.bytes().any(|b| b != b'0') {
        // Finer than a billionth, hence finer than any tick or lot we accept.
        return Err(DecimalError::OffGrid);
    }
    let mut value: u128 = 0;
    for b in whole.bytes().chain(kept.bytes()) {
        value = value
            .checked_mul(10)
            .and_then(|v| v.checked_add(u128::from(b - b'0')))
            .ok_or(DecimalError::Overflow)?;
    }
    let missing = 10_u128.pow((FRACTION_DIGITS - kept.len()) as u32);
    value.checked_mul(missing).ok_or(DecimalError::Overflow)
}

/// The number of `unit_nano` sized units in the decimal string `s`.
pub fn parse_units(s: &str, unit_nano: u128) -> Result<i64, DecimalError> {
    let value = parse_nano(s)?;
    if unit_nano == 0 || value % unit_nano != 0 {
        return Err(DecimalError::OffGrid);
    }
    i64::try_from(value / unit_nano).map_err(|_| DecimalError::Overflow)
}

/// Contract sizes of one symbol, in billionths.
#[derive(Clone, Debug)]
pub struct Grid {
    pub symbol: String,
    pub tick_nano: u128,
    pub lot_nano: u128,
}

impl Grid {
    pub fn tick(&self) -> f64 {
        self.tick_nano as f64 / NANO as f64
    }

    pub fn lot(&self) -> f64 {
        self.lot_nano as f64 / NANO as f64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarketData {
    /// Index into the configured symbols.
    pub symbol: usize,
    /// Exchange transaction time (`T`).
    pub ts: Ms,
    pub event: Event,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parsed {
    Data(MarketData),
    /// A trade made only of retail-price-improvement quantity, which the book never showed.
    Hidden,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireError {
    Malformed,
    OffGrid,
}

impl From<DecimalError> for WireError {
    fn from(e: DecimalError) -> Self {
        match e {
            DecimalError::OffGrid => WireError::OffGrid,
            DecimalError::Malformed | DecimalError::Overflow => WireError::Malformed,
        }
    }
}

#[derive(Deserialize)]
struct Envelope<'a> {
    stream: &'a str,
    #[serde(borrow)]
    data: &'a RawValue,
}

#[derive(Deserialize)]
struct BookTicker<'a> {
    s: &'a str,
    b: &'a str,
    #[serde(rename = "B")]
    bid_qty: &'a str,
    a: &'a str,
    #[serde(rename = "A")]
    ask_qty: &'a str,
    #[serde(rename = "T")]
    time: Ms,
}

#[derive(Deserialize)]
struct AggTrade<'a> {
    s: &'a str,
    p: &'a str,
    q: &'a str,
    nq: Option<&'a str>,
    #[serde(rename = "T")]
    time: Ms,
    /// Buyer is the maker, so the aggressor sold.
    m: bool,
}

pub fn parse(text: &str, grids: &[Grid]) -> Result<Parsed, WireError> {
    let bad = |_| WireError::Malformed;
    let envelope: Envelope = serde_json::from_str(text).map_err(bad)?;
    let find = |s: &str| {
        grids.iter().position(|g| g.symbol == s).map(|i| (i, &grids[i])).ok_or(WireError::Malformed)
    };
    let data = envelope.data.get();
    let (symbol, ts, event) = if envelope.stream.ends_with("@bookTicker") {
        let m: BookTicker = serde_json::from_str(data).map_err(bad)?;
        let (i, g) = find(m.s)?;
        let quote = Quote {
            bid_px: parse_units(m.b, g.tick_nano)?,
            bid_qty: parse_units(m.bid_qty, g.lot_nano)?,
            ask_px: parse_units(m.a, g.tick_nano)?,
            ask_qty: parse_units(m.ask_qty, g.lot_nano)?,
        };
        (i, m.time, Event::Quote(quote))
    } else if envelope.stream.ends_with("@aggTrade") {
        let m: AggTrade = serde_json::from_str(data).map_err(bad)?;
        let (i, g) = find(m.s)?;
        let qty = m.nq.unwrap_or(m.q);
        if parse_nano(qty)? == 0 {
            return Ok(Parsed::Hidden);
        }
        let px = parse_units(m.p, g.tick_nano)?;
        if px == 0 {
            return Err(WireError::Malformed);
        }
        let aggressor = if m.m { Side::Sell } else { Side::Buy };
        let trade = Trade { px, qty: parse_units(qty, g.lot_nano)?, aggressor };
        (i, m.time, Event::Trade(trade))
    } else {
        return Err(WireError::Malformed);
    };
    Ok(Parsed::Data(MarketData { symbol, ts, event }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grids() -> Vec<Grid> {
        let grid = |s: &str, tick: &str, lot: &str| Grid {
            symbol: s.into(),
            tick_nano: parse_nano(tick).unwrap(),
            lot_nano: parse_nano(lot).unwrap(),
        };
        vec![grid("BTCUSDT", "0.1", "0.001"), grid("ETHUSDT", "0.01", "0.001")]
    }

    #[test]
    fn decimals_are_exact() {
        assert_eq!(parse_nano("46726.10"), Ok(46_726_100_000_000));
        assert_eq!(parse_nano("0.000000001"), Ok(1));
        assert_eq!(parse_units("46726.10", 100_000_000), Ok(467_261));
        assert_eq!(parse_units("0.015", 1_000_000), Ok(15));
        assert_eq!(parse_units("12", 1_000_000), Ok(12_000));
        // 0.1 + 0.2 style traps: every value on the grid comes back exactly.
        for ticks in 0..100_000_i64 {
            let text = format!("{}.{:02}", ticks / 100, ticks % 100);
            assert_eq!(parse_units(&text, 10_000_000), Ok(ticks), "{text}");
        }
    }

    #[test]
    fn off_grid_values_are_refused() {
        assert_eq!(parse_units("46726.05", 100_000_000), Err(DecimalError::OffGrid));
        assert_eq!(parse_units("0.0015", 1_000_000), Err(DecimalError::OffGrid));
        assert_eq!(parse_nano("1.0000000001"), Err(DecimalError::OffGrid));
        assert_eq!(parse_nano("1.50000000000000000000"), Ok(1_500_000_000));
    }

    #[test]
    fn malformed_negative_and_huge_values_are_refused() {
        for s in ["", ".", "1.", ".5", "+1", "-1", "-0.1", "1e3", " 1", "1 ", "1.2.3", "abc"] {
            assert_eq!(parse_nano(s), Err(DecimalError::Malformed), "{s:?}");
        }
        assert_eq!(parse_nano(&"9".repeat(40)), Err(DecimalError::Overflow));
        assert_eq!(parse_nano(&"9".repeat(35)), Err(DecimalError::Overflow));
        assert_eq!(parse_units("10000000000000000000", 1_000_000), Err(DecimalError::Overflow));
    }

    #[test]
    fn contract_samples_parse() {
        let book = r#"{"stream":"btcusdt@bookTicker","data":{"e":"bookTicker","u":12528570625782,"s":"BTCUSDT","ps":"BTCUSDT","b":"46726.00","B":"2.926","a":"46726.10","A":"5.742","T":1798042083000,"E":1798042083000}}"#;
        let quote = Quote { bid_px: 467_260, bid_qty: 2926, ask_px: 467_261, ask_qty: 5742 };
        let expected = MarketData { symbol: 0, ts: 1_798_042_083_000, event: Event::Quote(quote) };
        assert_eq!(parse(book, &grids()), Ok(Parsed::Data(expected)));

        let trade = r#"{"stream":"ethusdt@aggTrade","data":{"e":"aggTrade","E":1798042088106,"a":3229016890,"s":"ETHUSDT","p":"1502.69","q":"0.015","nq":"0.015","f":9298211190,"l":9298211190,"T":1798042088000,"m":false}}"#;
        let t = Trade { px: 150_269, qty: 15, aggressor: Side::Buy };
        let expected = MarketData { symbol: 1, ts: 1_798_042_088_000, event: Event::Trade(t) };
        assert_eq!(parse(trade, &grids()), Ok(Parsed::Data(expected)));
    }

    #[test]
    fn the_displayed_quantity_wins_and_zero_is_skipped() {
        let trade = |extra: &str| {
            format!(
                r#"{{"stream":"ethusdt@aggTrade","data":{{"s":"ETHUSDT","p":"1500.00","q":"2.000",{extra}"T":5,"m":true}}}}"#
            )
        };
        let qty = |text: String| match parse(&text, &grids()) {
            Ok(Parsed::Data(MarketData { event: Event::Trade(t), .. })) => {
                assert_eq!(t.aggressor, Side::Sell);
                t.qty
            }
            other => panic!("{other:?}"),
        };
        assert_eq!(qty(trade(r#""nq":"0.500","#)), 500);
        assert_eq!(qty(trade("")), 2000);
        assert_eq!(parse(&trade(r#""nq":"0","#), &grids()), Ok(Parsed::Hidden));
        assert_eq!(parse(&trade(r#""nq":"0.0005","#), &grids()), Err(WireError::OffGrid));
    }

    #[test]
    fn junk_is_malformed() {
        let other = r#"{"stream":"xrpusdt@aggTrade","data":{"s":"XRPUSDT","p":"1","q":"1","T":1,"m":true}}"#;
        for text in ["", "{}", "[1]", r#"{"result":null,"id":1}"#, other] {
            assert_eq!(parse(text, &grids()), Err(WireError::Malformed), "{text}");
        }
    }
}
