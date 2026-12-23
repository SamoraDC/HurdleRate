//! Bad input gives an error or is ignored; it never panics.

mod common;

use common::*;
use orpflow_core::backtest::{self, sample_features};
use orpflow_core::calendar::Shabbat;
use orpflow_core::engine::{Engine, EngineConfig};
use orpflow_core::strategy::Strategy;
use orpflow_core::types::{Event, Side, Trade};
use proptest::prelude::*;
use proptest::test_runner::RngSeed;

fn small() -> Market {
    let mut m = Market::default();
    for i in 0..10 {
        m.quote(i * 1000, 100, 5, 101, 5);
        m.trade(i * 1000, 101, 1, 1);
    }
    m
}

fn both_fail(m: &Market, what: &str) {
    let run = backtest::run(&config(taker()), &m.quotes(), &m.trades(), 1000);
    let features = sample_features(&m.quotes(), &m.trades(), 1000);
    assert!(run.is_err_and(|e| e.contains(what)), "run: {what}");
    assert!(features.is_err_and(|e| e.contains(what)), "features: {what}");
}

#[test]
fn unsorted_and_ragged_columns_are_errors() {
    let mut m = small();
    m.qts.swap(2, 3);
    both_fail(&m, "quotes are not in time order");
    let mut m = small();
    m.tts.swap(2, 3);
    both_fail(&m, "trades are not in time order");
    let cuts: [fn(&mut Market); 9] = [
        |m| {
            m.qts.pop();
        },
        |m| {
            m.bid_px.pop();
        },
        |m| {
            m.bid_qty.pop();
        },
        |m| {
            m.ask_px.pop();
        },
        |m| {
            m.ask_qty.pop();
        },
        |m| {
            m.tts.pop();
        },
        |m| {
            m.px.pop();
        },
        |m| {
            m.qty.pop();
        },
        |m| {
            m.side.pop();
        },
    ];
    for cut in cuts {
        let mut m = small();
        cut(&mut m);
        both_fail(&m, "differ in length");
    }
}

#[test]
fn empty_and_one_sided_data_are_harmless() {
    let empty = Market::default();
    let mut only_quotes = small();
    (only_quotes.tts, only_quotes.px, only_quotes.qty, only_quotes.side) = Default::default();
    let mut only_trades = Market::default();
    only_trades.trade(5, 100, 1, -1);
    for m in [empty, only_quotes, only_trades] {
        for (name, s) in strategies() {
            let out = backtest::run(&config(s), &m.quotes(), &m.trades(), 1000).unwrap();
            assert!(out.executed.is_empty() && out.parents.is_empty(), "{name}");
            // Without a valid quote there is nothing to mark, hence no equity points.
            assert!(out.equity.iter().all(|p| p.equity == 100_000.0), "{name}");
        }
        assert!(sample_features(&m.quotes(), &m.trades(), 1000).unwrap().ts.is_empty());
    }
}

#[test]
fn bad_configurations_are_refused() {
    let edits: [fn(&mut EngineConfig); 17] = [
        |c| c.model.symbol = "Y".into(),
        |c| c.model.features.swap(0, 1),
        |c| c.model.coef[0] = f64::NAN,
        |c| c.model.horizon_ms = 0,
        |c| c.model.horizon_ms = i64::MAX,
        |c| c.tick = 0.0,
        |c| c.tick = -0.1,
        |c| c.tick = f64::NAN,
        |c| c.lot = 1e-12,
        |c| c.lot = f64::INFINITY,
        |c| c.decision_ms = 0,
        |c| c.latency_ms = -1,
        |c| c.initial_equity = 0.0,
        |c| c.strategy = executor_window(0),
        |c| c.strategy = executor_window(1000), // no time to finish with 100 ms of latency
        |c| c.shabbat = Some(wind_down(0)),
        |c| {
            c.shabbat = Some(wind_down(1));
            c.latency_ms = 30_000;
        },
    ];
    let m = small();
    for (i, edit) in edits.iter().enumerate() {
        let mut cfg = config(taker());
        edit(&mut cfg);
        assert!(Engine::new(&cfg).is_err(), "edit {i}");
        assert!(backtest::run(&cfg, &m.quotes(), &m.trades(), 1000).is_err(), "edit {i}");
    }
    assert!(backtest::run(&config(taker()), &m.quotes(), &m.trades(), 0).is_err());
    assert!(sample_features(&m.quotes(), &m.trades(), 0).is_err());
    assert!(sample_features(&m.quotes(), &m.trades(), -5).is_err());
}

fn executor_window(window_ms: i64) -> Strategy {
    let Strategy::Executor(mut e) = executor(false, None, None) else { unreachable!() };
    e.window_ms = window_ms;
    Strategy::Executor(e)
}

fn wind_down(minutes: i64) -> Shabbat {
    Shabbat {
        latitude: 0.0,
        longitude: 0.0,
        start_before_min: 18,
        end_after_min: 0,
        wind_down_min: minutes,
    }
}

/// TOML, which the live service reads, can express `nan` and `inf`.
#[test]
fn non_finite_equity_is_refused() {
    for equity in [f64::NAN, f64::INFINITY, 1e30] {
        let mut cfg = config(taker());
        cfg.initial_equity = equity;
        let built = std::panic::catch_unwind(|| Engine::new(&cfg).map(|_| ()));
        assert!(matches!(built, Ok(Err(_))), "{equity}: {built:?}");
    }
}

#[test]
fn impossible_trades_and_times_are_ignored() {
    let mut cfg = config(executor(true, None, None));
    cfg.model = model(&[]);
    let mut engine = Engine::new(&cfg).unwrap();
    for s in 0..=601 {
        engine.on_event(s * 1000, &alive(100_000));
        engine.on_event(s * 1000, &q(100_000, 50, 100_010, 50));
    }
    assert_eq!(engine.status().open_orders, 1, "a bid is resting");
    for (px, qty) in [(0, 1000), (-5, 1000), (99_000, 0), (99_000, -7)] {
        let junk = Event::Trade(Trade { px, qty, aggressor: Side::Sell });
        assert!(engine.on_event(601_500, &junk).is_empty());
    }
    let before = engine.status();
    for ts in [i64::MIN, -1, 9_000_000_000_001, i64::MAX] {
        engine.on_event(ts, &q(100_000, 50, 100_010, 50));
    }
    assert_eq!(engine.status().ts, before.ts);
    assert_eq!(engine.status().counters, before.counters);
    let through = Event::Trade(Trade { px: 99_000, qty: 1000, aggressor: Side::Sell });
    assert_eq!(engine.on_event(602_000, &through).len(), 1, "still trading afterwards");
    let mut late = small();
    *late.qts.last_mut().unwrap() = i64::MAX;
    both_fail(&late, "quotes are out of range");
}

#[test]
fn invalid_quotes_do_not_reach_the_equity_curve() {
    let mut m = Market::default();
    m.quote(0, 1000, 5, 1001, 5);
    m.quote(1000, 0, 5, 1001, 5);
    m.quote(2000, 1010, 5, 990, 5);
    m.quote(3000, 1000, 5, 1001, 5);
    let out = backtest::run(&config(Strategy::Observe), &m.quotes(), &m.trades(), 1000).unwrap();
    let mids: Vec<f64> = out.equity.iter().map(|p| p.mid).collect();
    assert!(mids.iter().all(|m| *m == 1000.5), "{mids:?}");
}

/// Fixed seed: the same cases on every run.
fn fixed(cases: u32) -> ProptestConfig {
    let rng_seed = RngSeed::Fixed(1);
    ProptestConfig { cases, rng_seed, failure_persistence: None, ..Default::default() }
}

proptest! {
    #![proptest_config(fixed(64))]

    /// Arbitrary prices and sizes, sorted stamps: nothing may panic.
    #[test]
    fn garbage_values_never_panic(
        rows in prop::collection::vec(
            (0i64..5_000, any::<i32>(), any::<i32>(), any::<i32>(), any::<i32>(), any::<i8>()),
            0..300,
        ),
        which in 0usize..8,
    ) {
        let mut m = Market::default();
        // Warm up so that the strategies actually run on the garbage.
        for s in 0..601 {
            m.trade(s * 1000, 100_000, 1, 1);
            m.quote(s * 1000, 100_000, 50, 100_001, 50);
        }
        let mut ts = 601_000;
        for (dt, a, b, c, d, side) in rows {
            ts += dt;
            m.quote(ts, a.into(), b.into(), c.into(), d.into());
            m.trade(ts, c.into(), d.into(), side);
        }
        let cfg = config(strategies()[which].1);
        let out = backtest::run(&cfg, &m.quotes(), &m.trades(), 1000).unwrap();
        prop_assert!(out.equity.iter().all(|p| p.equity.is_finite()));
        sample_features(&m.quotes(), &m.trades(), 1000).unwrap();
    }
}
