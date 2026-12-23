//! Seeded market generator and engine drivers shared by the integration tests.
#![allow(dead_code)]

use orpflow_core::alpha::AlphaModel;
use orpflow_core::backtest::{Quotes, Trades, replay};
use orpflow_core::engine::{Engine, EngineConfig, Executed};
use orpflow_core::exchange::QueueModel;
use orpflow_core::features::{FEATURE_NAMES, N_FEATURES};
use orpflow_core::ledger::Fees;
use orpflow_core::risk::RiskLimits;
use orpflow_core::strategy::{Executor, Maker, Strategy, Taker};
use orpflow_core::tca::ParentCost;
use orpflow_core::types::{Event, Ms, Quote, Side, Trade};
use std::collections::HashMap;

/// SplitMix64: deterministic and dependency free.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `lo..=hi`.
    pub fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
    pub fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

#[derive(Clone, Debug, Default)]
pub struct Market {
    pub qts: Vec<i64>,
    pub bid_px: Vec<i32>,
    pub bid_qty: Vec<i32>,
    pub ask_px: Vec<i32>,
    pub ask_qty: Vec<i32>,
    pub tts: Vec<i64>,
    pub px: Vec<i32>,
    pub qty: Vec<i32>,
    pub side: Vec<i8>,
}

impl Market {
    pub fn quote(&mut self, ts: Ms, bid: i64, bid_qty: i64, ask: i64, ask_qty: i64) {
        self.qts.push(ts);
        self.bid_px.push(bid as i32);
        self.bid_qty.push(bid_qty as i32);
        self.ask_px.push(ask as i32);
        self.ask_qty.push(ask_qty as i32);
    }
    pub fn trade(&mut self, ts: Ms, px: i64, qty: i64, side: i8) {
        self.tts.push(ts);
        self.px.push(px as i32);
        self.qty.push(qty as i32);
        self.side.push(side);
    }
    pub fn quotes(&self) -> Quotes<'_> {
        Quotes {
            ts: &self.qts,
            bid_px: &self.bid_px,
            bid_qty: &self.bid_qty,
            ask_px: &self.ask_px,
            ask_qty: &self.ask_qty,
        }
    }
    pub fn trades(&self) -> Trades<'_> {
        Trades { ts: &self.tts, px: &self.px, qty: &self.qty, side: &self.side }
    }
    pub fn events(&self) -> Vec<(Ms, Event)> {
        let mut out = Vec::new();
        replay(&self.quotes(), &self.trades(), |ts, e| out.push((ts, *e))).unwrap();
        out
    }
    pub fn end(&self) -> Ms {
        *self.qts.last().unwrap()
    }
    /// Everything stamped at or before `t`.
    pub fn until(&self, t: Ms) -> Market {
        let (q, r) = (self.qts.partition_point(|x| *x <= t), self.tts.partition_point(|x| *x <= t));
        Market {
            qts: self.qts[..q].to_vec(),
            bid_px: self.bid_px[..q].to_vec(),
            bid_qty: self.bid_qty[..q].to_vec(),
            ask_px: self.ask_px[..q].to_vec(),
            ask_qty: self.ask_qty[..q].to_vec(),
            tts: self.tts[..r].to_vec(),
            px: self.px[..r].to_vec(),
            qty: self.qty[..r].to_vec(),
            side: self.side[..r].to_vec(),
        }
    }
}

pub const START: Ms = 1_700_000_000_000;

/// Append `ms` of hostile market: jumps, bursts, equal stamps, one-lot sizes, wide
/// spreads, quiet periods (below the 60 s feature reset) and invalid quotes.
pub fn extend(m: &mut Market, rng: &mut Rng, from: Ms, ms: Ms) {
    let mut ts = from;
    let mut bid = m.bid_px.iter().rev().find(|p| **p > 0).map_or(100_000, |p| i64::from(*p));
    let mut burst = 0;
    while ts < from + ms {
        if burst > 0 {
            burst -= 1;
            ts += rng.int(0, 3);
        } else if rng.chance(1) {
            burst = rng.int(10, 80);
        } else if rng.next().is_multiple_of(700) {
            ts += rng.int(5_000, 40_000);
        } else {
            ts += rng.int(0, 600);
        }
        bid += if rng.next().is_multiple_of(150) { rng.int(-300, 300) } else { rng.int(-4, 4) };
        bid = bid.clamp(90_000, 110_000);
        let spread = if rng.chance(3) { rng.int(20, 150) } else { rng.int(1, 3) };
        let size = |rng: &mut Rng| if rng.chance(15) { 1 } else { rng.int(2, 400) };
        let (bq, aq) = (size(rng), size(rng));
        if rng.chance(1) {
            match rng.int(0, 3) {
                0 => m.quote(ts, bid + 5, bq, bid, aq),
                1 => m.quote(ts, bid, 0, bid + spread, aq),
                2 => m.quote(ts, 0, bq, bid + spread, aq),
                _ => m.quote(ts, bid, bq, bid, aq),
            }
        } else {
            m.quote(ts, bid, bq, bid + spread, aq);
        }
        if rng.chance(45) {
            let side = if rng.chance(50) { 1 } else { -1 };
            let through = if rng.chance(8) { rng.int(1, 40) } else { 0 };
            let px = if side > 0 { bid + spread + through } else { bid - through };
            let at = ts + if rng.chance(50) { 0 } else { rng.int(1, 30) };
            if m.tts.last().is_none_or(|last| *last <= at) {
                m.trade(at, px, size(rng), side);
                ts = at;
            }
        }
    }
}

/// Twenty minutes by default: ten to warm up, ten to trade.
pub fn market(seed: u64) -> Market {
    market_for(seed, 1_300_000)
}

pub fn market_for(seed: u64, ms: Ms) -> Market {
    let mut m = Market::default();
    extend(&mut m, &mut Rng(seed), START, ms);
    m
}

/// Coefficients per feature, everything else zero.
pub fn model(weights: &[(&str, f64)]) -> AlphaModel {
    let mut coef = vec![0.0; N_FEATURES];
    for (name, w) in weights {
        coef[FEATURE_NAMES.iter().position(|f| f == name).unwrap()] = *w;
    }
    AlphaModel {
        symbol: "X".into(),
        horizon_ms: 1000,
        features: FEATURE_NAMES.map(String::from).to_vec(),
        scale: vec![1.0; N_FEATURES],
        coef,
        clip: 4.0,
    }
}

pub fn config(strategy: Strategy) -> EngineConfig {
    EngineConfig {
        symbol: "X".into(),
        tick: 0.1,
        lot: 0.001,
        initial_equity: 100_000.0,
        fees: Fees { maker_bps: 2.0, taker_bps: 5.0 },
        latency_ms: 100,
        decision_ms: 100,
        queue: QueueModel::Back,
        risk: RiskLimits {
            max_position: 40,
            max_order: 40,
            price_band_bps: 100.0,
            max_orders_per_sec: 50.0,
            max_drawdown: 0.5,
            max_quote_age_ms: 5000,
        },
        strategy,
        model: model(&[("queue_imb", 2.0), ("flow_2s", 0.3), ("mom_500ms", -0.4)]),
        shabbat: None,
    }
}

pub fn taker() -> Strategy {
    Strategy::Taker(Taker { size: 20, enter_bps: 0.8, exit_bps: 0.0, slip_bps: 2.0 })
}
pub fn maker() -> Strategy {
    Strategy::Maker(Maker {
        size: 10,
        max_position: 40,
        half_spread_bps: 0.2,
        alpha_gain: 0.3,
        skew_bps: 0.5,
    })
}
pub fn executor(passive: bool, cross_bps: Option<f64>, pull_bps: Option<f64>) -> Strategy {
    Strategy::Executor(Executor { size: 20, window_ms: 10_000, passive, cross_bps, pull_bps })
}

/// Every strategy kind and every executor mode.
pub fn strategies() -> Vec<(&'static str, Strategy)> {
    vec![
        ("observe", Strategy::Observe),
        ("taker", taker()),
        ("maker", maker()),
        ("immediate", executor(false, Some(-1e9), None)),
        ("timed", executor(false, Some(0.4), None)),
        ("passive", executor(true, None, None)),
        ("passive_cross", executor(true, Some(0.5), None)),
        ("passive_pull", executor(true, None, Some(0.3))),
    ]
}

#[derive(Default)]
pub struct Trace {
    pub executed: Vec<Executed>,
    pub parents: Vec<ParentCost>,
    /// Order id to the stamp of the event that sent it.
    pub sent: HashMap<u64, Ms>,
    pub max_abs_position: i64,
    next_id: u64,
}

impl Trace {
    pub fn step(&mut self, engine: &mut Engine, ts: Ms, event: &Event) {
        let count = |e: &Engine| {
            let c = e.counters();
            c.orders + c.rejects.iter().sum::<u64>()
        };
        let before = count(engine);
        let fills = engine.on_event(ts, event).to_vec();
        for f in &fills {
            self.max_abs_position = self.max_abs_position.max(f.position.abs());
        }
        self.executed.extend(fills);
        self.parents.extend(engine.take_parents());
        // Ids are consecutive over everything proposed, accepted or refused.
        for _ in before..count(engine) {
            self.next_id += 1;
            self.sent.insert(self.next_id, ts);
        }
    }
}

pub fn drive(cfg: &EngineConfig, events: &[(Ms, Event)]) -> (Engine, Trace) {
    let mut engine = Engine::new(cfg).unwrap();
    let mut trace = Trace::default();
    for (ts, e) in events {
        trace.step(&mut engine, *ts, e);
    }
    (engine, trace)
}

/// A trade that touches none of our orders. Without trades the engine does not trust the data.
pub fn alive(bid: i64) -> Event {
    Event::Trade(Trade { px: bid, qty: 1, aggressor: Side::Buy })
}

pub fn q(bid: i64, bid_qty: i64, ask: i64, ask_qty: i64) -> Event {
    Event::Quote(Quote { bid_px: bid, bid_qty, ask_px: ask, ask_qty })
}
