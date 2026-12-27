//! The service has to do exactly what the backtester does with the same events: the same fills,
//! and the same cost for every parent order.

mod common;

use common::*;
use orpflow_core::backtest::{self, Quotes, Trades};
use orpflow_core::types::Side;
use orpflow_live::{config, start};
use serde_json::Value;

const SYMBOLS: [(&str, i64, u32); 2] = [("BTCUSDT", 500_000, 1), ("ETHUSDT", 150_000, 2)];
/// 250 ms each: ten minutes to warm up the features and seven to trade.
const STEPS: i64 = 4_100;
/// Sent together. Shorter than the reordering wait, or late trades could not be put back.
const CHUNK: i64 = 200;

#[derive(Default)]
struct Recorded {
    quotes: [Vec<i64>; 5],
    trades: [Vec<i64>; 4],
}

/// Random walk with sizes from one lot to twice the size of our orders: bid, its size, ask,
/// its size, traded size, and whether a seller was the aggressor.
fn market() -> impl FnMut(usize, i64) -> [i64; 6] {
    let (mut x, mut drift) = (0x9E37_79B9_7F4A_7C15_u64, [0, 0]);
    move |symbol, middle| {
        let mut random = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n) as i64
        };
        drift[symbol] += random(7) - 3;
        let bid = middle + drift[symbol];
        [bid, 1 + random(400), bid + 1 + random(2), 1 + random(400), 1 + random(300), random(2)]
    }
}

/// Order, time, whether it bought, ticks, lots, and whether it rested in the book.
type Fill = (u64, i64, bool, i64, i64, bool);

/// What the service stored for one account, oldest first.
fn recorded_fills(rows: &[Value], book: &str, tick: f64, lot: f64) -> Vec<Fill> {
    let units = |v: &Value, unit: f64| (v.as_f64().unwrap() / unit).round() as i64;
    let mut out: Vec<Fill> = rows
        .iter()
        .filter(|v| v["book"] == *book)
        .map(|v| {
            (
                v["order_id"].as_u64().unwrap(),
                v["ts"].as_i64().unwrap(),
                v["side"] == "buy",
                units(&v["price"], tick),
                units(&v["qty"], lot),
                v["maker"].as_bool().unwrap(),
            )
        })
        .collect();
    out.reverse(); // the database lists the newest first
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn the_service_reproduces_the_backtester() {
    let exchange = Exchange::open().await;
    let dir = workspace("parity", &exchange.url);
    let file = dir.join("live.toml");
    let mut settings: toml::Table = std::fs::read_to_string(&file).unwrap().parse().unwrap();
    settings["feeds"].as_table_mut().unwrap().insert("reorder_ms".into(), 60_000.into());
    std::fs::write(&file, settings.to_string()).unwrap();
    let service = start(options(&dir, None)).await.unwrap();
    connected(&service).await;

    let mut next = market();
    let mut recorded = [Recorded::default(), Recorded::default()];
    let mut late: Vec<Frame> = Vec::new();
    for step in 0..STEPS {
        let ts = START_MS + step * 250;
        // Trades arrive one step after the quotes of the same instant.
        let previous = std::mem::take(&mut late);
        for (i, (symbol, middle, decimals)) in SYMBOLS.into_iter().enumerate() {
            let [bid, bid_qty, ask, ask_qty, qty, sell] = next(i, middle);
            let px = if sell == 1 { bid } else { ask };
            let size = |lots: i64| format!("{}.{:03}", lots / 1000, lots % 1000);
            let price = |ticks: i64| {
                let scale = 10_i64.pow(decimals);
                format!("{}.{:0w$}", ticks / scale, ticks % scale, w = decimals as usize)
            };
            let lower = symbol.to_lowercase();
            let quote = format!(
                r#"{{"stream":"{lower}@bookTicker","data":{{"s":"{symbol}","b":"{}","B":"{}","a":"{}","A":"{}","T":{ts}}}}}"#,
                price(bid),
                size(bid_qty),
                price(ask),
                size(ask_qty)
            );
            let trade = format!(
                r#"{{"stream":"{lower}@aggTrade","data":{{"s":"{symbol}","p":"{}","q":"{}","T":{ts},"m":{}}}}}"#,
                price(px),
                size(qty),
                sell == 1
            );
            exchange.frames.send(Frame::Data { public: true, text: quote }).ok().unwrap();
            late.push(Frame::Data { public: false, text: trade });
            let columns = [ts, bid, bid_qty, ask, ask_qty];
            recorded[i].quotes.iter_mut().zip(columns).for_each(|(c, v)| c.push(v));
            let columns = [ts, px, qty, if sell == 1 { -1 } else { 1 }];
            recorded[i].trades.iter_mut().zip(columns).for_each(|(c, v)| c.push(v));
        }
        for frame in previous {
            exchange.frames.send(frame).ok().unwrap();
        }
        if step % CHUNK == CHUNK - 1 {
            until("the messages sent so far", async || {
                let (_, text) = http(service.addr, "GET", "/metrics/prometheus", "", "").await;
                let received = |feed: &str, n: i64| {
                    text.contains(&format!("orpflow_feed_events_total{{feed=\"{feed}\"}} {n}\n"))
                };
                (received("public", 2 * (step + 1)) && received("market", 2 * step)).then_some(())
            })
            .await;
        }
    }

    // The backtester closes out in the last minute of its data, and the service still holds
    // the last minute back, so the last windows are left out of the comparison.
    let end = START_MS + STEPS * 250 - 130_000;
    let reported = until("the last comparable parent", async || {
        let all = array(&service, "/parents?limit=1000").await;
        let newest = all.iter().filter_map(|p| p["start"].as_i64()).max()?;
        (newest + 60_000 >= end).then_some(all)
    })
    .await;
    let setup = config::load(&file).unwrap();
    let fills = array(&service, "/trades?limit=1000").await;
    assert!(fills.len() < 1000, "the page is full: older fills are missing");
    let (mut compared, mut same_fills) = (0, 0);
    for (i, (symbol, ..)) in SYMBOLS.into_iter().enumerate() {
        let narrow = |c: &[i64]| c.iter().map(|v| *v as i32).collect::<Vec<i32>>();
        let q: Vec<Vec<i32>> = recorded[i].quotes[1..].iter().map(|c| narrow(c)).collect();
        let t: Vec<Vec<i32>> = recorded[i].trades[1..3].iter().map(|c| narrow(c)).collect();
        let sides: Vec<i8> = recorded[i].trades[3].iter().map(|s| *s as i8).collect();
        let ts = &recorded[i].quotes[0];
        let quotes = Quotes { ts, bid_px: &q[0], bid_qty: &q[1], ask_px: &q[2], ask_qty: &q[3] };
        let trades = Trades { ts: &recorded[i].trades[0], px: &t[0], qty: &t[1], side: &sides };
        let price = f64::from(q[0][0] + q[2][0]) / 2.0 * setup.grids[i].tick();
        for (j, strategy) in setup.config.strategies.iter().enumerate() {
            let engine = setup.engine(i, j, price);
            let run = backtest::run(&engine, &quotes, &trades, 60_000).unwrap();
            let book = format!("{symbol}/{}", strategy.name);
            let simulated: Vec<_> = run
                .executed
                .iter()
                .filter(|x| x.fill.ts < end)
                .map(|x| {
                    let f = x.fill;
                    (x.order, f.ts, f.side == Side::Buy, f.px, f.qty, f.maker)
                })
                .collect();
            let mut live = recorded_fills(&fills, &book, engine.tick, engine.lot);
            live.retain(|f| f.1 < end);
            assert_eq!(live, simulated, "{book}");
            same_fills += live.len();
            for p in run.parents.iter().filter(|p| p.start + 60_000 < end) {
                let same = |v: &Value| v["book"] == *book && v["start"] == p.start;
                let live = reported.iter().find(|v| same(v)).unwrap_or_else(|| panic!("{p:?}"));
                for (key, value) in [
                    ("qty", p.qty as f64 * engine.lot),
                    ("filled", p.filled as f64 * engine.lot),
                    ("price_cost_bps", p.cost_bps),
                    ("benchmark_bps", p.benchmark_bps + engine.fees.taker_bps),
                    ("maker_share", p.maker_share),
                ] {
                    let got = live[key].as_f64().unwrap();
                    assert!((got - value).abs() < 1e-9, "{book} {key}: {got} against {value}");
                }
                compared += 1;
            }
        }
    }
    assert!(compared >= 6 * 3, "only {compared} parents compared");
    assert!(same_fills >= 100, "only {same_fills} fills compared");
    service.stop().await.unwrap();
}
