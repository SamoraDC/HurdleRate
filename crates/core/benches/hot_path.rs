//! Cost of one market event through the full engine: features, forecast, strategy, order
//! management, risk and simulated matching.

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use orpflow_core::alpha::AlphaModel;
use orpflow_core::engine::{Engine, EngineConfig};
use orpflow_core::exchange::QueueModel;
use orpflow_core::features::{FEATURE_NAMES, FeatureEngine, N_FEATURES};
use orpflow_core::ledger::Fees;
use orpflow_core::risk::RiskLimits;
use orpflow_core::strategy::{Maker, Strategy};
use orpflow_core::types::{Event, Ms, Quote, Side, Trade};
use std::hint::black_box;

/// Random walk with about ten quotes per trade and 200 events per second.
fn market(n: usize) -> Vec<(Ms, Event)> {
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut rnd = move |m: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % m) as i64
    };
    let (mut ts, mut bid) = (0, 500_000);
    (0..n)
        .map(|_| {
            ts += rnd(11);
            bid += [0, 0, 0, 0, 0, 0, 0, 0, 1, -1][rnd(10) as usize];
            let event = if rnd(11) == 0 {
                let aggressor = if rnd(2) == 0 { Side::Buy } else { Side::Sell };
                Event::Trade(Trade { px: bid, qty: 1 + rnd(500), aggressor })
            } else {
                let (bid_qty, ask_qty) = (1 + rnd(9000), 1 + rnd(9000));
                Event::Quote(Quote { bid_px: bid, bid_qty, ask_px: bid + 1, ask_qty })
            };
            (ts, event)
        })
        .collect()
}

fn config() -> EngineConfig {
    EngineConfig {
        symbol: "BTCUSDT".into(),
        tick: 0.1,
        lot: 0.001,
        initial_equity: 1e6,
        fees: Fees { maker_bps: 2.0, taker_bps: 5.0 },
        latency_ms: 50,
        decision_ms: 100,
        queue: QueueModel::Back,
        risk: RiskLimits {
            max_position: 1000,
            max_order: 100,
            price_band_bps: 50.0,
            max_orders_per_sec: 100.0,
            max_drawdown: 0.9,
            max_quote_age_ms: 5000,
        },
        strategy: Strategy::Maker(Maker {
            size: 10,
            max_position: 100,
            half_spread_bps: 0.5,
            alpha_gain: 1.0,
            skew_bps: 0.5,
        }),
        model: AlphaModel {
            symbol: "BTCUSDT".into(),
            horizon_ms: 5000,
            features: FEATURE_NAMES.map(String::from).to_vec(),
            scale: vec![1.0; N_FEATURES],
            coef: vec![0.01; N_FEATURES],
            clip: 4.0,
        },
        shabbat: None,
    }
}

fn bench(c: &mut Criterion) {
    let events = market(400_000);
    let mut g = c.benchmark_group("per_event");
    g.throughput(Throughput::Elements(events.len() as u64));
    g.sample_size(10);
    g.bench_function("features", |b| {
        b.iter(|| {
            let mut f = FeatureEngine::new();
            for (ts, e) in &events {
                f.on_event(*ts, e);
            }
            black_box(f.snapshot())
        });
    });
    g.bench_function("engine", |b| {
        b.iter(|| {
            let mut engine = Engine::new(&config()).unwrap();
            for (ts, e) in &events {
                black_box(engine.on_event(*ts, e));
            }
            engine.equity()
        });
    });
    g.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
