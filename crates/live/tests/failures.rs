//! What goes wrong during months without supervision must be noticed, and must not leave a
//! false number behind.

mod common;

use common::*;
use futures_util::{SinkExt, StreamExt};
use orpflow_live::{Service, start};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::{ErrorResponse, Request, Response};

/// Steps until the features are warm and the first parents are complete.
const WARM: i64 = 1500;

fn quote(symbol: &str, bid: &str, ask: &str, ts: i64) -> Frame {
    let lower = symbol.to_lowercase();
    let text = format!(
        r#"{{"stream":"{lower}@bookTicker","data":{{"s":"{symbol}","b":"{bid}","B":"20.000","a":"{ask}","A":"20.000","T":{ts}}}}}"#
    );
    Frame::Data { public: true, text }
}

fn about(frame: &Frame, what: &str) -> bool {
    matches!(frame, Frame::Data { text, .. } if text.contains(what))
}

/// Parents per book, as published by day.
async fn measured(service: &Service) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for row in array(service, "/daily").await {
        *out.entry(row["book"].as_str().unwrap().to_string()).or_default() +=
            row["n"].as_u64().unwrap();
    }
    out
}

async fn status_of(service: &Service, book: &str) -> Value {
    let all = array(service, "/status").await;
    all.into_iter().find(|b| b["book"] == book).unwrap()["status"].clone()
}

fn edit(dir: &Path, change: impl Fn(&mut toml::Table)) {
    let file = dir.join("live.toml");
    let mut config: toml::Table = std::fs::read_to_string(&file).unwrap().parse().unwrap();
    change(&mut config);
    std::fs::write(&file, config.to_string()).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_timestamp_from_the_future_does_not_stop_a_symbol() {
    let exchange = Exchange::open().await;
    let service = start(options(&workspace("future", &exchange.url), None)).await.unwrap();
    connected(&service).await;
    play(&exchange, 0..WARM, |_, f| Some(f)).await;
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis() as i64;
    let corrupt = quote("BTCUSDT", "50000.0", "50000.1", now + 86_400_000);
    exchange.frames.send(corrupt).ok().unwrap();
    let before = measured(&service).await;
    play(&exchange, WARM..2 * WARM, |_, f| Some(f)).await;
    let after = measured(&service).await;
    assert!(after.iter().all(|(book, n)| *n > before[book] + 8), "{before:?} {after:?}");
    service.stop().await.unwrap();
}

/// Binance makes the tick of one contract ten times finer, so none of its quotes fits the grid.
#[tokio::test(flavor = "multi_thread")]
async fn a_symbol_without_usable_quotes_is_noticed() {
    let exchange = Exchange::open().await;
    let service = start(options(&workspace("tick", &exchange.url), None)).await.unwrap();
    connected(&service).await;
    play(&exchange, 0..WARM, |_, f| Some(f)).await;
    until("a healthy start", async || (get(&service, "/live").await.0 == 200).then_some(())).await;
    let before = measured(&service).await;
    let finer = |step: i64, f: Frame| {
        if !about(&f, "btcusdt@bookTicker") {
            return Some(f);
        }
        Some(quote("BTCUSDT", "50000.03", "50000.04", START_MS + step * STEP_MS))
    };
    play(&exchange, WARM..2 * WARM, finer).await;
    let (code, health) = get(&service, "/health").await;
    assert_eq!(code, 503, "{health}");
    let ages = &health["details"]["feeds"][0]["symbol_age_ms"];
    assert!(ages["BTCUSDT"].as_u64() > Some(1500), "{health}");
    // The process itself is fine: restarting it would help nobody.
    assert_eq!(get(&service, "/live").await.0, 200);
    let after = measured(&service).await;
    let grown = |book: &str| after[book] - before[book];
    assert!(grown("BTCUSDT/passive") <= 1 && grown("ETHUSDT/passive") > 8, "{before:?} {after:?}");
    service.stop().await.unwrap();
}

/// Without trades nothing can fill a resting order, so its cost would be a fiction.
#[tokio::test(flavor = "multi_thread")]
async fn nothing_is_measured_while_the_trades_of_a_symbol_are_missing() {
    let exchange = Exchange::open().await;
    let service = start(options(&workspace("trades", &exchange.url), None)).await.unwrap();
    connected(&service).await;
    play(&exchange, 0..WARM, |_, f| Some(f)).await;
    let before = measured(&service).await;
    let without = |_, f: Frame| (!about(&f, "btcusdt@aggTrade")).then_some(f);
    play(&exchange, WARM..2 * WARM, without).await;
    let after = measured(&service).await;
    let grown = |book: &str| after[book] - before[book];
    assert!(grown("BTCUSDT/passive") <= 1 && grown("ETHUSDT/passive") > 8, "{before:?} {after:?}");
    assert_eq!(get(&service, "/health").await.0, 503);
    service.stop().await.unwrap();
}

/// `/public` works and `/market` refuses the connection, as after a change of address.
#[tokio::test(flavor = "multi_thread")]
async fn nothing_is_measured_while_the_trade_feed_cannot_connect() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("ws://{}", listener.local_addr().unwrap());
    let (frames, _) = tokio::sync::broadcast::channel::<String>(100_000);
    let source = frames.clone();
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let mut rx = source.subscribe();
            tokio::spawn(async move {
                #[allow(clippy::result_large_err)]
                let gate = |request: &Request, ok: Response| {
                    if request.uri().path().starts_with("/market") {
                        let mut refused = ErrorResponse::new(None);
                        *refused.status_mut() = 403.try_into().unwrap();
                        return Err(refused);
                    }
                    Ok(ok)
                };
                let Ok(mut ws) = tokio_tungstenite::accept_hdr_async(stream, gate).await else {
                    return;
                };
                loop {
                    tokio::select! {
                        text = rx.recv() => if let Ok(text) = text
                            && ws.send(Message::text(text)).await.is_err() { return },
                        message = ws.next() => if !matches!(message, Some(Ok(_))) { return },
                    }
                }
            });
        }
    });
    let service = start(options(&workspace("half", &url), None)).await.unwrap();
    until("the public feed", async || {
        let (_, h) = get(&service, "/health").await;
        (h["details"]["feeds"][0]["connected"] == true).then_some(())
    })
    .await;
    for step in 0..2 * WARM {
        for frame in script(step) {
            if let Frame::Data { public: true, text } = frame {
                let _ = frames.send(text);
            }
        }
        tokio::time::sleep(Duration::from_micros(1500)).await;
    }
    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert!(array(&service, "/status").await.len() == 6, "the engines exist");
    assert_eq!(measured(&service).await, BTreeMap::new());
    service.stop().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_locked_database_loses_nothing() {
    let exchange = Exchange::open().await;
    let dir = workspace("locked", &exchange.url);
    let service = start(options(&dir, None)).await.unwrap();
    connected(&service).await;
    play(&exchange, 0..WARM, |_, f| Some(f)).await;
    let other = rusqlite::Connection::open(dir.join("data/orpflow.db")).unwrap();
    other.execute_batch("BEGIN IMMEDIATE").unwrap();
    play(&exchange, WARM..2 * WARM, |_, f| Some(f)).await;
    until("the failure to show", async || {
        let (code, health) = get(&service, "/health").await;
        (code == 503 && health["details"]["database_ok"] == false).then_some(())
    })
    .await;
    other.execute_batch("COMMIT").unwrap();
    until("the database to catch up", async || {
        let (_, health) = get(&service, "/health").await;
        (health["details"]["database_ok"] == true).then_some(())
    })
    .await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    let (_, metrics) = get(&service, "/metrics").await;
    let stored = measured(&service).await;
    for b in metrics["books"].as_array().unwrap() {
        let book = b["book"].as_str().unwrap();
        assert_eq!(b["execution"]["n"].as_u64(), stored.get(book).copied(), "{book}");
        assert!(stored[book] > 10, "most were measured behind the lock: {stored:?}");
    }
    service.stop().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_change_of_fees_or_settings_never_mixes_with_the_past() {
    let exchange = Exchange::open().await;
    let dir = workspace("changes", &exchange.url);
    let service = start(options(&dir, None)).await.unwrap();
    connected(&service).await;
    play(&exchange, 0..WARM, |_, f| Some(f)).await;
    let first = measured(&service).await;
    let orders = status_of(&service, "BTCUSDT/immediate").await["fills"].as_u64().unwrap();
    service.stop().await.unwrap();

    // A better fee tier applies to everything measured so far.
    edit(&dir, |c| {
        let fees = c["fees"].as_table_mut().unwrap();
        fees.insert("maker_bps".into(), 0.0.into());
        fees.insert("taker_bps".into(), 1.7.into());
    });
    let service = start(options(&dir, None)).await.unwrap();
    assert_eq!(measured(&service).await, first);
    for row in array(&service, "/daily").await {
        let cost = row["mean_cost_bps"].as_f64().unwrap();
        if row["book"].as_str().unwrap().ends_with("/immediate") {
            assert!((1.6..1.9).contains(&cost), "1.7 bps and half a tick: {row}");
        }
    }
    // A second process on the same data is refused.
    let error = start(options(&dir, None)).await.err().expect("must refuse");
    assert!(error.contains("another process"), "{error}");
    service.stop().await.unwrap();

    // Another threshold is another experiment for the books that use it, and only for them.
    edit(&dir, |c| {
        let timed = c["strategies"].as_array_mut().unwrap()[1].as_table_mut().unwrap();
        timed.insert("cross_bps".into(), 0.5.into());
    });
    let service = start(options(&dir, None)).await.unwrap();
    let now = measured(&service).await;
    assert!(!now.contains_key("BTCUSDT/timed"), "{now:?}");
    assert_eq!(now["BTCUSDT/immediate"], first["BTCUSDT/immediate"]);
    // Order numbers go on where they stopped.
    connected(&service).await;
    play(&exchange, WARM..2 * WARM, |_, f| Some(f)).await;
    assert!(status_of(&service, "BTCUSDT/immediate").await["fills"].as_u64() > Some(orders));
    let mut seen = std::collections::HashSet::new();
    for t in array(&service, "/trades?limit=1000").await {
        if t["book"] == "BTCUSDT/immediate" {
            assert!(seen.insert(t["order_id"].as_u64().unwrap()), "used twice: {t}");
        }
    }
    service.stop().await.unwrap();
}

/// The daily report has to survive a strategy that got a better name, and has to say so when a
/// book has been stopped.
#[tokio::test(flavor = "multi_thread")]
async fn the_daily_report_survives_a_renamed_strategy() {
    let exchange = Exchange::open().await;
    let dir = workspace("rename", &exchange.url);
    let service = start(options(&dir, None)).await.unwrap();
    connected(&service).await;
    play(&exchange, 0..WARM, |_, f| Some(f)).await;
    service.stop().await.unwrap();
    edit(&dir, |c| {
        let timed = c["strategies"].as_array_mut().unwrap()[1].as_table_mut().unwrap();
        timed.insert("name".into(), "renamed".into());
    });
    let service = start(options(&dir, Some(TOKEN))).await.unwrap();
    connected(&service).await;
    play(&exchange, WARM..WARM + 10, |_, f| Some(f)).await;
    let one = r#"{"book":"ETHUSDT/passive"}"#;
    assert_eq!(http(service.addr, "POST", "/kill", TOKEN, one).await.0, 200);
    let readme = dir.join("README.md");
    std::fs::write(&readme, "<!-- METRICS_START -->\n<!-- METRICS_END -->\n").unwrap();
    let report = tokio::process::Command::new("python3")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reports/generate.py"))
        .arg("--readme")
        .arg(&readme)
        .env("RENDER_SERVICE_URL", format!("http://{}", service.addr))
        .env("no_proxy", "127.0.0.1")
        .output()
        .await
        .unwrap();
    service.stop().await.unwrap();
    assert!(report.status.success(), "{}", String::from_utf8_lossy(&report.stderr));
    let text = std::fs::read_to_string(&readme).unwrap();
    assert!(text.contains("BTCUSDT/renamed") && !text.contains("BTCUSDT/timed"), "{text}");
    assert!(text.contains("ETHUSDT/passive (stopped: manual)"), "{text}");
}
