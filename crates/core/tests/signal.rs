//! A planted signal must be found, and latency must not help whoever trades on it.

mod common;

use common::*;
use orpflow_core::engine::Engine;
use orpflow_core::strategy::{Strategy, Taker};

/// Every two seconds the queue leans one way, and 800 ms later the price follows it.
fn planted(seed: u64, cycles: i64) -> Market {
    let mut rng = Rng(seed);
    let mut m = Market::default();
    for s in 0..601 {
        m.trade(START + s * 1000, 100_000, 1, 1);
        m.quote(START + s * 1000, 100_000, 50, 100_001, 50);
    }
    let mut bid = 100_000;
    for c in 0..cycles {
        let t = START + 601_000 + c * 2000;
        let up = if rng.chance(50) { 1 } else { -1 };
        let (bq, aq) = if up > 0 { (95, 5) } else { (5, 95) };
        for k in 0..8 {
            m.quote(t + k * 100, bid, bq, bid + 1, aq);
        }
        bid += 30 * up;
        for k in 8..20 {
            m.quote(t + k * 100, bid, 50, bid + 1, 50);
        }
        m.trade(t + 1900, bid, 1, 1);
    }
    m
}

fn signal_taker(coef: f64, latency_ms: i64, m: &Market) -> Engine {
    let t = Taker { size: 5, enter_bps: 2.0, exit_bps: 0.0, slip_bps: 20.0 };
    let mut cfg = config(Strategy::Taker(t));
    cfg.model = model(&[("queue_imb", coef)]);
    cfg.latency_ms = latency_ms;
    cfg.fees = orpflow_core::ledger::Fees { maker_bps: 0.0, taker_bps: 0.0 };
    drive(&cfg, &m.events()).0
}

#[test]
fn the_forecast_score_has_the_sign_of_the_model() {
    let m = planted(1, 400);
    let right = signal_taker(3.0, 100, &m).score();
    let wrong = signal_taker(-3.0, 100, &m).score();
    assert!(right.n > 700, "{right:?}");
    assert!(right.ic.unwrap() > 0.8 && right.slope.unwrap() > 0.5, "{right:?}");
    assert!((right.ic.unwrap() + wrong.ic.unwrap()).abs() < 1e-9, "{right:?} {wrong:?}");
    assert!(wrong.slope.unwrap() < -0.5);
}

#[test]
fn latency_never_helps_a_taker_on_a_planted_signal() {
    for seed in 1..4 {
        let m = planted(seed, 300);
        let pnl: Vec<f64> = [0, 10, 100, 300, 600, 900, 1200]
            .iter()
            .map(|lat| {
                let e = signal_taker(3.0, *lat, &m);
                e.status().equity - e.status().initial_equity
            })
            .collect();
        assert!(pnl.windows(2).all(|w| w[1] <= w[0] + 1e-9), "seed {seed}: {pnl:?}");
        assert!(pnl[0] > 0.0 && pnl[5] < pnl[0] / 2.0, "seed {seed}: {pnl:?}");
        let reversed = signal_taker(-3.0, 100, &m).status();
        assert!(reversed.equity < reversed.initial_equity);
    }
}
