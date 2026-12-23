//! Shabbat, pause, kill switch and a dead quote feed.

mod common;

use common::*;
use orpflow_core::calendar::{Session, Shabbat};
use orpflow_core::engine::Engine;
use orpflow_core::risk::KillReason;
use orpflow_core::types::{Event, Ms, Side, Trade};

const DAY: Ms = 86_400_000;
/// Friday 2025-12-12, midnight UTC.
const FRIDAY: Ms = 20_434 * DAY;

const SAO_PAULO: Shabbat = Shabbat {
    latitude: -23.5505,
    longitude: -46.6333,
    start_before_min: 18,
    end_after_min: 0,
    wind_down_min: 10,
};

/// A calm, liquid market with enough imbalance to make every strategy trade.
fn liquid(rng: &mut Rng, ts: Ms, bid: &mut i64) -> Vec<(Ms, Event)> {
    *bid = (*bid + rng.int(-3, 3)).clamp(99_000, 101_000);
    let (bq, aq) = (rng.int(50, 500), rng.int(50, 500));
    let quote = (ts, q(*bid, bq, *bid + 1, aq));
    let (px, aggressor) =
        if rng.chance(50) { (*bid - 1, Side::Sell) } else { (*bid + 2, Side::Buy) };
    let trade = (ts, Event::Trade(Trade { px, qty: rng.int(1, 50), aggressor }));
    vec![quote, trade]
}

fn stream(seed: u64, from: Ms, to: Ms, step: Ms) -> Vec<(Ms, Event)> {
    let (mut rng, mut bid) = (Rng(seed), 100_000);
    (0..(to - from) / step).flat_map(|i| liquid(&mut rng, from + i * step, &mut bid)).collect()
}

#[test]
fn nothing_happens_during_shabbat_and_the_book_is_flat_when_it_starts() {
    let calendar = SAO_PAULO;
    let events = stream(11, FRIDAY + 12 * 3_600_000, FRIDAY + 2 * DAY, 2000);
    for (name, s) in [("taker", taker()), ("passive", executor(true, None, None))]
        .into_iter()
        .chain([("maker", maker())])
    {
        let mut cfg = config(s);
        cfg.shabbat = Some(calendar);
        // Long enough to survive a day and a half of fees.
        cfg.fees = orpflow_core::ledger::Fees { maker_bps: 0.0, taker_bps: 0.0 };
        let mut engine = Engine::new(&cfg).unwrap();
        let mut trace = Trace::default();
        let (mut before, mut inside, mut after, mut entered) = (0, 0, 0, false);
        for (ts, e) in &events {
            let session = calendar.session(*ts).0;
            let sent = (engine.counters().orders, engine.counters().cancels);
            let had = trace.executed.len();
            let held = engine.ledger().position();
            trace.step(&mut engine, *ts, e);
            let new = trace.executed.len() - had;
            match session {
                Session::Closed => {
                    if !entered {
                        assert_eq!(held, 0, "{name}: position carried into Shabbat");
                        entered = true;
                    }
                    inside += new;
                    let now = (engine.counters().orders, engine.counters().cancels);
                    assert_eq!(now, sent, "{name}: sent a message at {ts}");
                }
                _ if entered => after += new,
                _ => before += new,
            }
            for x in &trace.executed[had..] {
                assert_ne!(calendar.session(x.fill.ts).0, Session::Closed, "{name}: {x:?}");
            }
        }
        assert!(entered && before > 0 && after > 0, "{name}: {before} {after}");
        assert_eq!(inside, 0, "{name}");
    }
}

/// The feed dies before the wind-down and comes back when it is too late to send anything,
/// with trades through every price we could have been quoting.
#[test]
fn orders_left_by_a_dead_feed_do_not_fill_during_shabbat() {
    let wind_down = SAO_PAULO.session(FRIDAY + 20 * 3_600_000).1;
    let (session, start) = SAO_PAULO.session(wind_down);
    assert_eq!(session, Session::WindDown);
    let events = stream(17, start - 3_600_000, start - 700_000, 200);
    for (name, s) in strategies().into_iter().skip(1) {
        // The second time an order sent on return would arrive 50 ms into the pause.
        for back in [start, start - 50] {
            let mut cfg = config(s);
            cfg.shabbat = Some(SAO_PAULO);
            let mut engine = Engine::new(&cfg).unwrap();
            for (ts, e) in &events {
                engine.on_event(*ts, e);
            }
            let sent = (engine.counters().orders, engine.counters().cancels);
            assert!(sent.0 > 0, "{name}");
            for i in 0..100 {
                let (px, aggressor) = [(50_000, Side::Sell), (150_000, Side::Buy)][i as usize % 2];
                let sweep = Event::Trade(Trade { px, qty: 1000, aggressor });
                engine.on_event(back + i * 50, &q(100_000, 500, 100_001, 500));
                // An order sent before the feed died may be found to have filled back then.
                let fills = engine.on_event(back + i * 50, &sweep);
                assert!(fills.iter().all(|x| x.fill.ts < back), "{name}: {fills:?}");
            }
            assert_eq!((engine.counters().orders, engine.counters().cancels), sent, "{name}");
            assert_eq!(engine.status().open_orders, 0, "{name}");
        }
    }
}

/// Run `events`, applying `stop` a third of the way and `go` two thirds of the way.
fn interrupted(name: &str, mut cfg_engine: Engine, stop: fn(&mut Engine), go: fn(&mut Engine)) {
    let events = stream(12, START, START + 1_500_000, 200);
    let (a, b) = (events.len() * 6 / 10, events.len() * 8 / 10);
    let engine = &mut cfg_engine;
    let mut trace = Trace::default();
    for (ts, e) in &events[..a] {
        trace.step(engine, *ts, e);
    }
    assert!(!trace.executed.is_empty(), "{name}: idle before the stop");
    stop(engine);
    let stopped_at = events[a].0;
    let mut flat_at = None;
    let mut orders = 0;
    for (ts, e) in &events[a..b] {
        trace.step(engine, *ts, e);
        if *ts > stopped_at + 2000 {
            assert_eq!(engine.ledger().position(), 0, "{name} at {ts}");
            if flat_at.is_none() {
                flat_at = Some(*ts);
                orders = engine.counters().orders;
            }
        }
    }
    assert_eq!(engine.counters().orders, orders, "{name}: sent orders while stopped");
    assert_eq!(engine.status().open_orders, 0, "{name}");
    go(engine);
    let fills = trace.executed.len();
    for (ts, e) in &events[b..] {
        trace.step(engine, *ts, e);
    }
    assert!(trace.executed.len() > fills, "{name}: did not resume");
}

#[test]
fn pause_and_kill_flatten_and_stay_flat_until_released() {
    for (name, s) in strategies().into_iter().skip(1) {
        let engine = || Engine::new(&config(s)).unwrap();
        interrupted(name, engine(), |e| e.set_paused(true), |e| e.set_paused(false));
        interrupted(name, engine(), Engine::kill, Engine::rearm);
    }
}

#[test]
fn resume_does_not_release_the_kill_switch() {
    let events = stream(13, START, START + 1_000_000, 200);
    let mut engine = Engine::new(&config(taker())).unwrap();
    engine.kill();
    engine.set_paused(true);
    engine.set_paused(false);
    for (ts, e) in &events {
        assert!(engine.on_event(*ts, e).is_empty());
    }
    assert_eq!(engine.counters().orders, 0);
}

#[test]
fn the_drawdown_kill_latches_through_recoveries() {
    let events = stream(14, START, START + 1_200_000, 200);
    let mut cfg = config(taker());
    // The first entry pays a fee worth more than this.
    cfg.risk.max_drawdown = 1e-7;
    let mut engine = Engine::new(&cfg).unwrap();
    let mut trace = Trace::default();
    let mut tripped = None;
    for (ts, e) in &events {
        trace.step(&mut engine, *ts, e);
        if tripped.is_none() && engine.status().killed.is_some() {
            tripped = Some((*ts, trace.executed.len()));
        }
        if let Some((at, _)) = tripped {
            assert_eq!(engine.status().killed, Some(KillReason::Drawdown));
            if *ts > at + 2000 {
                assert_eq!(engine.ledger().position(), 0);
            }
        }
    }
    let (_, fills) = tripped.expect("never tripped");
    assert!(trace.executed.len() <= fills + 2, "kept trading: {}", trace.executed.len() - fills);
}

#[test]
fn a_dead_quote_feed_stops_all_new_orders() {
    let mut events = stream(15, START, START + 900_000, 200);
    let cut = START + 800_000;
    events.retain(|(t, e)| *t <= cut || matches!(e, Event::Trade(_)));
    let last_quote =
        events.iter().rev().find(|(_, e)| matches!(e, Event::Quote(_))).map(|x| x.0).unwrap();
    for (name, s) in strategies().into_iter().skip(1) {
        let cfg = config(s);
        let mut engine = Engine::new(&cfg).unwrap();
        let mut sent_live = 0;
        for (ts, e) in &events {
            let before = engine.counters().orders;
            engine.on_event(*ts, e);
            if *ts > last_quote + cfg.risk.max_quote_age_ms {
                assert_eq!(engine.counters().orders, before, "{name} at {ts}");
            } else {
                sent_live = engine.counters().orders;
            }
        }
        assert!(sent_live > 0, "{name}");
        assert_eq!(engine.status().open_orders, 0, "{name}: left orders working");
    }
}

/// The exit must stay possible when half the spread is wider than the price band.
#[test]
fn kill_can_still_exit_into_a_wide_spread() {
    let mut cfg = config(taker());
    cfg.risk.price_band_bps = 10.0;
    let mut engine = Engine::new(&cfg).unwrap();
    let events = stream(16, START, START + 900_000, 200);
    let mut last = 0;
    for (ts, e) in &events {
        engine.on_event(*ts, e);
        last = *ts;
        if last > START + 700_000 && engine.ledger().position() != 0 {
            break;
        }
    }
    assert_ne!(engine.ledger().position(), 0);
    engine.kill();
    // 30 bps spread, deep book on both sides.
    for i in 1..200 {
        engine.on_event(last + i * 100, &q(99_850, 500, 100_150, 500));
    }
    assert_eq!(engine.ledger().position(), 0, "{:?}", engine.counters());
}
