//! No look-ahead and determinism.

mod common;

use common::*;
use orpflow_core::backtest::{self, FeatureTable, sample_features};
use orpflow_core::engine::Engine;
use orpflow_core::features::{FeatureEngine, N_FEATURES};
use orpflow_core::strategy::Strategy;
use orpflow_core::types::Ms;
use proptest::prelude::*;
use proptest::test_runner::RngSeed;

/// The same history up to `t`, and a completely different one afterwards.
fn forked(base: &Market, t: Ms, seed: u64) -> Market {
    let mut other = base.until(t);
    extend(&mut other, &mut Rng(seed), t + 1, 200_000);
    other
}

fn rows(f: &FeatureTable, t: Ms) -> Vec<(i64, Vec<u64>)> {
    (0..f.ts.len())
        .take_while(|i| f.ts[*i] <= t)
        .map(|i| {
            let x = &f.x[i * N_FEATURES..(i + 1) * N_FEATURES];
            let tail = [f.mid[i], f.spread[i], f.sigma_bps[i]];
            (f.ts[i], x.iter().chain(&tail).map(|v| v.to_bits()).collect())
        })
        .collect()
}

/// Everything a backtest stamps at or before `t`, in a bit-exact printable form.
fn stamped(strategy: Strategy, m: &Market, t: Ms) -> (Vec<String>, Vec<String>, Vec<String>) {
    let cfg = config(strategy);
    let out = backtest::run(&cfg, &m.quotes(), &m.trades(), 1000).unwrap();
    // A parent is complete once the last order of its window has arrived.
    let window = match strategy {
        Strategy::Executor(e) => e.window_ms + cfg.latency_ms,
        _ => 0,
    };
    (
        out.executed.iter().filter(|e| e.fill.ts <= t).map(|e| format!("{e:?}")).collect(),
        out.parents.iter().filter(|p| p.start + window <= t).map(|p| format!("{p:?}")).collect(),
        out.equity.iter().filter(|p| p.ts <= t).map(|p| format!("{p:?}")).collect(),
    )
}

#[test]
fn the_future_cannot_change_the_past() {
    let base = market(1);
    // Before the close-out of either run, which legitimately depends on where data ends.
    let t = START + 1_100_000;
    let changed = forked(&base, t, 99);
    assert!(changed.end() - 60_000 > t && base.end() - 60_000 > t);
    for (name, s) in strategies() {
        let (a, b) = (stamped(s, &base, t), stamped(s, &changed, t));
        if !matches!(s, Strategy::Observe) {
            assert!(!a.0.is_empty(), "{name}: the test is vacuous without fills");
        }
        if matches!(s, Strategy::Executor(_)) {
            assert!(!a.1.is_empty(), "{name}: no parents");
        }
        assert_eq!(a, b, "{name}");
    }
}

#[test]
fn truncating_the_stream_leaves_every_earlier_fill_alone() {
    let events = market(2).events();
    for (name, s) in strategies() {
        let (_, full) = drive(&config(s), &events);
        for cut in [events.len() * 2 / 3, events.len() * 9 / 10] {
            let (_, part) = drive(&config(s), &events[..cut]);
            assert_eq!(part.executed, full.executed[..part.executed.len()], "{name}");
            assert_eq!(part.parents, full.parents[..part.parents.len()], "{name}");
        }
    }
}

#[test]
fn feature_rows_use_nothing_from_the_future() {
    let base = market(3);
    for t in [START + 700_000, START + 900_000, START + 1_000_000] {
        let changed = forked(&base, t, 5);
        let cut = base.until(t);
        let table = |m: &Market| sample_features(&m.quotes(), &m.trades(), 1000).unwrap();
        let full = rows(&table(&base), t);
        assert!(full.len() > 50);
        assert_eq!(full, rows(&table(&changed), t));
        let truncated = rows(&table(&cut), t);
        assert!(full.len() - truncated.len() <= 60, "only the last rows may be missing");
        assert_eq!(truncated, full[..truncated.len()]);
    }
}

/// Fixed seed: the same cases on every run.
fn fixed(cases: u32) -> ProptestConfig {
    let rng_seed = RngSeed::Fixed(1);
    ProptestConfig { cases, rng_seed, failure_persistence: None, ..Default::default() }
}

proptest! {
    #![proptest_config(fixed(6))]

    #[test]
    fn no_look_ahead_at_random_cuts(
        seed in 0u64..1000, offset in 620_000i64..900_000, which in 0usize..8,
    ) {
        let base = market_for(seed, 1_100_000);
        let t = START + offset;
        let changed = forked(&base, t, seed ^ 0xABCD);
        let t_safe = t.min(base.end() - 60_001).min(changed.end() - 60_001);
        let s = strategies()[which].1;
        prop_assert_eq!(stamped(s, &base, t_safe), stamped(s, &changed, t_safe));
    }
}

#[test]
fn same_events_same_bits_and_observers_do_not_interfere() {
    let events = market(4).events();
    for (name, s) in strategies() {
        let cfg = config(s);
        let (a, ta) = drive(&cfg, &events);
        let mut b = Engine::new(&cfg).unwrap();
        let mut tb = Trace::default();
        for (i, (ts, e)) in events.iter().enumerate() {
            tb.step(&mut b, *ts, e);
            if i % 7 == 0 {
                std::hint::black_box((b.status(), b.score(), b.equity()));
            }
        }
        assert_eq!(format!("{:?}", ta.executed), format!("{:?}", tb.executed), "{name}");
        assert_eq!(ta.parents, tb.parents, "{name}");
        let json = |e: &Engine| serde_json::to_string(&e.status()).unwrap();
        assert_eq!(json(&a), json(&b), "{name}");
    }
}

/// Sampling advances the feature engine to every grid point. That must not count as data, or
/// a silence would go unnoticed in research while the trading engine restarts from cold.
/// Neither do trades: the book is frozen as long as no quote arrives.
#[test]
fn research_features_go_cold_after_a_gap_like_the_engine_does() {
    let mut m = Market::default();
    for s in 0..700 {
        m.trade(s * 1000, 1000, 1, 1);
        m.quote(s * 1000, 1000, 10, 1001, 10);
    }
    let back = 700_000 + 300_000;
    for s in 700..1000 {
        m.trade(s * 1000, 1000, 1, -1);
    }
    for s in 0..100 {
        m.trade(back + s * 1000, 1000, 1, 1);
        m.quote(back + s * 1000, 1000, 10, 1001, 10);
    }
    let mut live = FeatureEngine::new();
    for (ts, e) in m.events() {
        live.on_event(ts, &e);
    }
    assert!(live.snapshot().is_none(), "the engine is cold after a five minute hole");
    let table = sample_features(&m.quotes(), &m.trades(), 1000).unwrap();
    let after = table.ts.iter().filter(|t| **t > 700_000 + 60_000).count();
    assert_eq!(after, 0, "rows emitted during and after the hole");
    let before = table.ts.iter().filter(|t| **t < 700_000).count();
    assert!(before > 90, "the features were warm before it");
}
