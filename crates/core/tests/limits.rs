//! Position limits under fire and exact accounting.

mod common;

use common::*;
use orpflow_core::engine::{Checkpoint, Engine};
use orpflow_core::ledger::{Fill, Ledger};
use orpflow_core::risk::KillReason;
use orpflow_core::strategy::{Executor, Maker, Strategy, Taker};
use orpflow_core::types::{Event, Instrument, Money, Side, Trade};
use proptest::prelude::*;
use proptest::strategy::Strategy as _;
use proptest::test_runner::RngSeed;

fn lots() -> impl proptest::strategy::Strategy<Value = i64> {
    prop_oneof![Just(0i64), Just(1), 2i64..60, Just(1_000_000_000), -20i64..0]
}
fn bps() -> impl proptest::strategy::Strategy<Value = f64> {
    prop_oneof![Just(0.0), -5.0f64..5.0, Just(1e4), Just(-1e4)]
}
fn aggressive() -> impl proptest::strategy::Strategy<Value = Strategy> {
    prop_oneof![
        (lots(), bps(), bps(), 0.0f64..50.0).prop_map(|(size, enter_bps, exit_bps, slip_bps)| {
            Strategy::Taker(Taker { size, enter_bps, exit_bps, slip_bps })
        }),
        (lots(), 1i64..30_000, prop::option::of(bps())).prop_map(|(size, window_ms, cross_bps)| {
            let e = Executor { size, window_ms, passive: false, cross_bps, pull_bps: None };
            Strategy::Executor(e)
        }),
    ]
}
fn passive() -> impl proptest::strategy::Strategy<Value = Strategy> {
    prop_oneof![
        (lots(), lots(), -5.0f64..50.0, bps(), bps()).prop_map(
            |(size, max_position, half_spread_bps, alpha_gain, skew_bps)| {
                Strategy::Maker(Maker { size, max_position, half_spread_bps, alpha_gain, skew_bps })
            }
        ),
        (lots(), 1i64..30_000, prop::option::of(bps()), prop::option::of(bps())).prop_map(
            |(size, window_ms, cross_bps, pull_bps)| {
                let e = Executor { size, window_ms, passive: true, cross_bps, pull_bps };
                Strategy::Executor(e)
            }
        ),
    ]
}

/// Short markets for the property tests: warm up once with one quote a second.
fn hostile(seed: u64) -> Vec<(i64, Event)> {
    let mut m = Market::default();
    for s in 0..601 {
        m.trade(START + s * 1000, 100_000, 1, 1);
        m.quote(START + s * 1000, 100_000, 50, 100_001 + s % 2, 50);
    }
    extend(&mut m, &mut Rng(seed), START + 601_000, 90_000);
    m.events()
}

/// Largest absolute position seen, with the kill switch and pause toggled at random.
fn worst_position(s: Strategy, seed: u64, latency_ms: i64, decision_ms: i64, limit: i64) -> i64 {
    let mut cfg = config(s);
    (cfg.latency_ms, cfg.decision_ms) = (latency_ms, decision_ms);
    (cfg.risk.max_position, cfg.risk.max_order) = (limit, limit);
    let Ok(mut engine) = Engine::new(&cfg) else { return 0 }; // refused: nothing can trade
    let mut trace = Trace::default();
    let mut rng = Rng(seed);
    for (ts, e) in hostile(seed) {
        trace.step(&mut engine, ts, &e);
        match rng.next() % 500 {
            0 => engine.set_paused(true),
            1 => engine.set_paused(false),
            2 => engine.kill(),
            3 => engine.rearm(),
            4 => engine.on_gap(),
            _ => {}
        }
    }
    trace.max_abs_position
}

/// Fixed seed: the same cases on every run.
fn fixed(cases: u32) -> ProptestConfig {
    let rng_seed = RngSeed::Fixed(1);
    ProptestConfig { cases, rng_seed, failure_persistence: None, ..Default::default() }
}

proptest! {
    #![proptest_config(fixed(24))]

    #[test]
    fn aggressive_strategies_stay_within_the_limit(
        s in aggressive(), seed in any::<u64>(),
        latency in 0i64..3000, decision in 1i64..2000, limit in 1i64..50,
    ) {
        prop_assert!(worst_position(s, seed, latency, decision, limit) <= limit);
    }

    #[test]
    fn resting_strategies_stay_within_the_limit(
        s in passive(), seed in any::<u64>(),
        latency in 0i64..3000, decision in 1i64..2000, limit in 1i64..50,
    ) {
        prop_assert!(worst_position(s, seed, latency, decision, limit) <= limit);
    }
}

/// A passive executor is long its whole size and wants to sell. The ask moves down once per
/// decision, so with a long latency several replacements could be in flight at once, each
/// of which only reduces the position. A buyer who lifted them in turn would leave us short.
#[test]
fn repricing_a_reducing_quote_cannot_flip_the_position() {
    let e =
        Executor { size: 10, window_ms: 30_000, passive: true, cross_bps: None, pull_bps: None };
    let mut cfg = config(Strategy::Executor(e));
    (cfg.latency_ms, cfg.model) = (1000, model(&[]));
    (cfg.risk.max_position, cfg.risk.max_order) = (10, 10);
    let mut engine = Engine::new(&cfg).unwrap();
    let mut trace = Trace::default();
    // Warm up; window 20 starts at 600 s and is a buy, completed by a print through it.
    for s in 0..=602 {
        trace.step(&mut engine, s * 1000, &alive(100_000));
        trace.step(&mut engine, s * 1000, &q(100_000, 50, 100_010, 50));
    }
    let sold = Event::Trade(Trade { px: 99_999, qty: 10, aggressor: Side::Sell });
    trace.step(&mut engine, 603_000, &sold);
    assert_eq!(engine.ledger().position(), 10);
    // Window 21 sells: the ask is repriced every 100 ms for most of one latency.
    for i in 0..9 {
        trace.step(&mut engine, 630_000 + i * 100, &q(100_000 - i, 50, 100_010 - i, 50));
    }
    let lift = Event::Trade(Trade { px: 100_020, qty: 10, aggressor: Side::Buy });
    for i in 0..9 {
        trace.step(&mut engine, 631_050 + i * 100, &lift);
    }
    let position = engine.ledger().position();
    assert!(position >= -10, "limit 10, position {position}");
}

#[test]
fn accounting_closes_to_the_last_digit() {
    for seed in [5, 6] {
        let events = market(seed).events();
        for (name, s) in strategies() {
            let cfg = config(s);
            let (engine, trace) = drive(&cfg, &events);
            let inst = Instrument::new("X", cfg.tick, cfg.lot).unwrap();
            let initial = Money::from_f64(cfg.initial_equity);
            let mut replayed = Ledger::new(inst, cfg.fees, initial);
            for e in &trace.executed {
                assert_eq!(replayed.apply(&e.fill), e.booked, "{name}");
                assert_eq!(replayed.position(), e.position, "{name}");
            }
            assert_eq!(&replayed, engine.ledger(), "{name}");
            let quote = events.iter().rev().find_map(|(_, e)| match e {
                Event::Quote(q) if q.is_valid() => Some(*q),
                _ => None,
            });
            let realized: Money = trace.executed.iter().map(|e| e.booked.realized).sum();
            let fees: Money = trace.executed.iter().map(|e| e.booked.fee).sum();
            let equity = initial + realized + replayed.unrealized(&quote.unwrap()) - fees;
            assert_eq!(engine.equity(), equity, "{name}");
        }
    }
}

/// An engine restored with 10,000 USD short (10% of equity), a 5% drawdown limit.
fn restored_short() -> Engine {
    let mut cfg = config(Strategy::Observe);
    cfg.risk.max_drawdown = 0.05;
    (cfg.risk.max_position, cfg.risk.max_order) = (1000, 1000);
    let inst = Instrument::new("X", cfg.tick, cfg.lot).unwrap();
    let mut saved = Ledger::new(inst, cfg.fees, Money::from_f64(cfg.initial_equity));
    saved.apply(&Fill { ts: 0, side: Side::Sell, px: 100_000, qty: 1000, maker: true });
    let mut engine = Engine::new(&cfg).unwrap();
    engine.restore(Checkpoint { ledger: saved, peak: None, killed: None, last_order: 0 }).unwrap();
    engine
}

/// For a short position cash is far above equity, so it must not be taken for the peak.
#[test]
fn restoring_a_short_position_does_not_trip_the_drawdown_kill() {
    let mut engine = restored_short();
    engine.on_event(1000, &q(99_999, 5, 100_001, 5));
    assert_eq!(engine.status().killed, None);
}

/// Otherwise every restart would grant a fresh allowance.
#[test]
fn a_restart_does_not_reset_the_drawdown_limit() {
    let quote = |px| q(px, 50_000, px + 1, 50_000);
    let mut first = restored_short();
    first.on_event(1000, &quote(100_000));
    first.on_event(2000, &quote(130_000)); // 3% lost on a short of 10%
    assert_eq!(first.status().killed, None);
    let restart = |from: &Engine| {
        let mut e = restored_short();
        e.restore(from.checkpoint()).unwrap();
        e
    };
    let mut second = restart(&first);
    second.on_event(3000, &quote(130_000));
    assert_eq!(second.status().killed, None);
    second.on_event(4000, &quote(151_000)); // 5.1% below the peak
    assert_eq!(second.status().killed, Some(KillReason::Drawdown));
    // Nor does it release the switch.
    let mut third = restart(&second);
    third.on_event(5000, &quote(100_000));
    assert_eq!(third.status().killed, Some(KillReason::Drawdown));
}

/// The exit must not be refused because of the entry that would follow it.
#[test]
fn a_reversal_larger_than_the_order_limit_still_leaves_the_position() {
    let t = Taker { size: 20, enter_bps: 1.0, exit_bps: 0.0, slip_bps: 2.0 };
    let mut cfg = config(Strategy::Taker(t));
    cfg.model = model(&[("queue_imb", 3.0)]);
    cfg.risk.max_order = 30;
    let mut engine = Engine::new(&cfg).unwrap();
    for s in 0..=610 {
        engine.on_event(s * 1000, &alive(100_000));
        engine.on_event(s * 1000, &q(100_000, 950, 100_001, 50));
    }
    assert_eq!(engine.ledger().position(), 20);
    for s in 611..=620 {
        engine.on_event(s * 1000, &q(100_000, 50, 100_001, 950));
    }
    assert_eq!(engine.ledger().position(), -20, "{:?}", engine.counters());
}

/// Extreme parameters would overflow integer arithmetic: a panic in debug builds, silent
/// wrap-around in release. They have to be refused up front.
#[test]
fn absurd_parameters_are_refused() {
    let taker = Taker { size: 1, enter_bps: -1.0, exit_bps: 0.0, slip_bps: 1e300 };
    let maker =
        Maker { size: 1, max_position: 10, half_spread_bps: 1e300, alpha_gain: 0.0, skew_bps: 0.0 };
    let huge = Maker { max_position: i64::MAX, half_spread_bps: 0.0, ..maker };
    for s in [Strategy::Taker(taker), Strategy::Maker(maker), Strategy::Maker(huge)] {
        assert!(Engine::new(&config(s)).is_err(), "{s:?}");
    }
}
