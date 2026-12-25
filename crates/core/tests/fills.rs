//! Every simulated fill must have been possible.

mod common;

use common::*;
use orpflow_core::engine::Engine;
use orpflow_core::strategy::{Executor, Strategy};
use orpflow_core::types::{Event, Ms, Quote, Side};
use std::collections::HashMap;

#[test]
fn fills_respect_latency_price_and_displayed_size() {
    for (seed, latency) in [(7, 0), (8, 5), (9, 100), (10, 700)] {
        let market = market(seed);
        let events = market.events();
        let valid: Vec<(Ms, Quote)> = events
            .iter()
            .filter_map(|(t, e)| match e {
                Event::Quote(q) if q.is_valid() => Some((*t, *q)),
                _ => None,
            })
            .collect();
        for (name, s) in strategies() {
            let mut cfg = config(s);
            cfg.latency_ms = latency;
            let (_, trace) = drive(&cfg, &events);
            let mut taken: HashMap<(usize, bool), i64> = HashMap::new();
            // The last quote before this one, going back while the price is unchanged.
            let level = |mut i: usize, side: Side| {
                while i > 0 && valid[i - 1].1.touch(side) == valid[i].1.touch(side) {
                    i -= 1;
                }
                i
            };
            let mut per_order: HashMap<u64, (bool, i64)> = HashMap::new();
            for x in &trace.executed {
                let f = x.fill;
                let sent = trace.sent[&x.order];
                let ctx = format!("{name} seed {seed} latency {latency}: {x:?} sent {sent}");
                let order = per_order.entry(x.order).or_insert((f.maker, 0));
                assert_eq!(order.0, f.maker, "{ctx}");
                order.1 += f.qty;
                assert!(order.1 <= cfg.risk.max_order.max(x.position.abs() + f.qty), "{ctx}");
                if f.maker {
                    assert!(f.ts > sent + latency, "{ctx}");
                    let reached = events.iter().filter(|(t, _)| *t == f.ts).any(|(_, e)| match e {
                        Event::Trade(t) => {
                            t.aggressor != f.side && (f.px - t.px) * f.side.sign() >= 0
                        }
                        Event::Quote(q) => {
                            q.is_valid() && (f.px - q.touch(f.side)) * f.side.sign() >= 0
                        }
                    });
                    assert!(reached, "{ctx}");
                } else {
                    assert_eq!(f.ts, sent + latency, "{ctx}");
                    let i = valid.partition_point(|(t, _)| *t <= f.ts) - 1;
                    let q = valid[i].1;
                    assert_eq!(f.px, q.touch(f.side), "{ctx}");
                    // Everything taken since the touch came to this price, against the most
                    // it has shown.
                    let first = level(i, f.side);
                    let used = taken.entry((first, f.side == Side::Buy)).or_default();
                    *used += f.qty;
                    let size = |q: &Quote| if f.side == Side::Buy { q.ask_qty } else { q.bid_qty };
                    let shown = valid[first..=i].iter().map(|(_, q)| size(q)).max().unwrap();
                    assert!(*used <= shown, "{ctx}: took {used} of {shown}");
                }
            }
        }
    }
}

/// One finishing order in the window [600 s, 660 s), sent at 654 s and filled 100 ms
/// later. The feed says nothing between 654 s and `resume_s`.
fn one_parent(resume_s: i64) -> Trace {
    let e =
        Executor { size: 5, window_ms: 60_000, passive: false, cross_bps: None, pull_bps: None };
    let mut cfg = config(Strategy::Executor(e));
    cfg.model = model(&[]);
    let mut engine = Engine::new(&cfg).unwrap();
    let mut trace = Trace::default();
    for s in (0..=654).chain(resume_s..=730) {
        trace.step(&mut engine, s * 1000, &alive(100_000));
        trace.step(&mut engine, s * 1000, &q(100_000, 50, 100_010, 50));
    }
    let fill = trace.executed.iter().find(|x| x.fill.ts == 654_100).expect("filled in window");
    assert_eq!(fill.fill.qty, 5);
    trace
}

#[test]
fn a_parent_filled_inside_its_window_is_reported() {
    let parents = one_parent(655).parents;
    assert!(parents.iter().any(|p| p.start == 600_000 && p.qty == 5), "{parents:?}");
}

/// The same fill, but the next event, which reveals it, comes after the boundary.
#[test]
fn a_quiet_boundary_does_not_lose_the_parent() {
    let parents = one_parent(661).parents;
    assert!(parents.iter().any(|p| p.start == 600_000 && p.qty == 5), "{parents:?}");
}

/// The finishing order is sent 50 ms before the boundary and arrives 50 ms after it.
#[test]
fn a_parent_finished_just_after_its_window_is_still_reported() {
    let e =
        Executor { size: 5, window_ms: 60_000, passive: false, cross_bps: None, pull_bps: None };
    let mut cfg = config(Strategy::Executor(e));
    cfg.model = model(&[]);
    let mut engine = Engine::new(&cfg).unwrap();
    let mut trace = Trace::default();
    let times = (0..=653).map(|s| s * 1000).chain([659_950]).chain((661..=770).map(|s| s * 1000));
    for ts in times {
        trace.step(&mut engine, ts, &q(100_000, 50, 100_010, 50));
        trace.step(&mut engine, ts, &alive(100_000));
    }
    assert_eq!(trace.executed[0].fill.ts, 660_050);
    let seen: Vec<_> = trace.parents.iter().map(|p| (p.start, p.side, p.qty, p.filled)).collect();
    assert_eq!(seen, [(600_000, Side::Buy, 5, 5), (660_000, Side::Sell, 5, 5)]);
}
