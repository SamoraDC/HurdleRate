//! Replays recorded market data through the engine.

use crate::engine::{Counters, Engine, EngineConfig, Executed};
use crate::features::{FeatureEngine, N_FEATURES};
use crate::monitor::Score;
use crate::tca::ParentCost;
use crate::types::{Event, Lots, MAX_TS, Ms, Quote, Side, Trade};

/// Stop trading and close out this long before the data ends, so that every result
/// includes the cost of getting flat.
const CLOSE_OUT_MS: Ms = 60_000;

#[derive(Clone, Copy, Debug)]
pub struct Quotes<'a> {
    pub ts: &'a [i64],
    pub bid_px: &'a [i32],
    pub bid_qty: &'a [i32],
    pub ask_px: &'a [i32],
    pub ask_qty: &'a [i32],
}

#[derive(Clone, Copy, Debug)]
pub struct Trades<'a> {
    pub ts: &'a [i64],
    pub px: &'a [i32],
    pub qty: &'a [i32],
    /// +1 when the buyer was the aggressor, -1 when the seller was.
    pub side: &'a [i8],
}

fn check_times(ts: &[Ms], what: &str) -> Result<(), String> {
    if !ts.is_sorted() {
        return Err(format!("{what} are not in time order"));
    }
    match (ts.first(), ts.last()) {
        (Some(a), Some(b)) if *a < 0 || *b > MAX_TS => Err(format!("{what} are out of range")),
        _ => Ok(()),
    }
}

impl Quotes<'_> {
    fn check(&self) -> Result<(), String> {
        let n = self.ts.len();
        let lens = [self.bid_px.len(), self.bid_qty.len(), self.ask_px.len(), self.ask_qty.len()];
        if lens.iter().any(|l| *l != n) {
            return Err("quote columns differ in length".into());
        }
        check_times(self.ts, "quotes")
    }

    fn get(&self, i: usize) -> Quote {
        Quote {
            bid_px: self.bid_px[i].into(),
            bid_qty: self.bid_qty[i].into(),
            ask_px: self.ask_px[i].into(),
            ask_qty: self.ask_qty[i].into(),
        }
    }
}

impl Trades<'_> {
    fn check(&self) -> Result<(), String> {
        let n = self.ts.len();
        if [self.px.len(), self.qty.len(), self.side.len()].iter().any(|l| *l != n) {
            return Err("trade columns differ in length".into());
        }
        check_times(self.ts, "trades")
    }

    fn get(&self, i: usize) -> Trade {
        let aggressor = if self.side[i] > 0 { Side::Buy } else { Side::Sell };
        Trade { px: self.px[i].into(), qty: self.qty[i].into(), aggressor }
    }
}

/// Feed both streams in time order. Within a millisecond trades go first: a trade carries
/// the timestamp of the book change it caused.
pub fn replay(q: &Quotes, t: &Trades, mut sink: impl FnMut(Ms, &Event)) -> Result<(), String> {
    q.check()?;
    t.check()?;
    let (mut i, mut j) = (0, 0);
    loop {
        let trade_first = match (q.ts.get(i), t.ts.get(j)) {
            (Some(a), Some(b)) => b <= a,
            (None, Some(_)) => true,
            (Some(_), None) => false,
            (None, None) => return Ok(()),
        };
        if trade_first {
            sink(t.ts[j], &Event::Trade(t.get(j)));
            j += 1;
        } else {
            sink(q.ts[i], &Event::Quote(q.get(i)));
            i += 1;
        }
    }
}

/// Features on a regular time grid, computed by the same code that trades.
#[derive(Debug, Default)]
pub struct FeatureTable {
    pub ts: Vec<i64>,
    /// Row-major, `N_FEATURES` columns.
    pub x: Vec<f64>,
    /// Ticks.
    pub mid: Vec<f64>,
    pub spread: Vec<f64>,
    pub sigma_bps: Vec<f64>,
}

/// Row `k` uses every event stamped at or before `ts[k]` and nothing later.
pub fn sample_features(q: &Quotes, t: &Trades, grid_ms: Ms) -> Result<FeatureTable, String> {
    if grid_ms <= 0 {
        return Err("grid must be positive".into());
    }
    let mut engine = FeatureEngine::new();
    let mut out = FeatureTable::default();
    let mut next: Option<Ms> = None;
    replay(q, t, |ts, event| {
        let mut grid = next.unwrap_or_else(|| (ts.div_euclid(grid_ms) + 1) * grid_ms);
        while grid < ts {
            engine.advance(grid);
            if let Some(s) = engine.snapshot() {
                out.ts.push(grid);
                out.x.extend_from_slice(&s.x);
                out.mid.push(s.quote.mid());
                out.spread.push(s.quote.spread() as f64);
                out.sigma_bps.push(s.sigma_bps);
            }
            grid += grid_ms;
        }
        next = Some(grid);
        engine.on_event(ts, event);
    })?;
    debug_assert_eq!(out.x.len(), out.ts.len() * N_FEATURES);
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
pub struct EquityPoint {
    pub ts: Ms,
    pub equity: f64,
    pub position: Lots,
    pub mid: f64,
}

#[derive(Debug)]
pub struct Outcome {
    pub executed: Vec<Executed>,
    pub parents: Vec<ParentCost>,
    pub equity: Vec<EquityPoint>,
    pub counters: Counters,
    pub score: Score,
}

pub fn run(cfg: &EngineConfig, q: &Quotes, t: &Trades, sample_ms: Ms) -> Result<Outcome, String> {
    if sample_ms <= 0 {
        return Err("sampling interval must be positive".into());
    }
    let mut engine = Engine::new(cfg)?;
    let mut executed = Vec::new();
    let mut equity = Vec::new();
    let end = q.ts.last().copied().unwrap_or(0);
    let mut next = Ms::MIN;
    replay(q, t, |ts, event| {
        if ts >= end - CLOSE_OUT_MS {
            engine.set_paused(true);
        }
        executed.extend_from_slice(engine.on_event(ts, event));
        if ts >= next
            && let Some(mid) = engine.mid()
        {
            next = (ts.div_euclid(sample_ms) + 1) * sample_ms;
            let position = engine.ledger().position();
            equity.push(EquityPoint { ts, equity: engine.equity().to_f64(), position, mid });
        }
    })?;
    if let Some(mid) = engine.mid() {
        let position = engine.ledger().position();
        equity.push(EquityPoint { ts: end, equity: engine.equity().to_f64(), position, mid });
    }
    let parents = engine.take_parents().collect();
    Ok(Outcome { executed, parents, equity, counters: *engine.counters(), score: engine.score() })
}
