//! The whole service against a scripted exchange on localhost.

mod common;

use common::*;
use orpflow_live::{Service, start};
use serde_json::Value;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Duration;
use tokio::io::AsyncReadExt;

const BOOKS: usize = 6;

async fn command(service: &Service, path: &str, body: &str) {
    let (code, reply) = http(service.addr, "POST", path, TOKEN, body).await;
    assert_eq!(code, 200, "{path}: {reply}");
}

async fn books(service: &Service) -> Vec<Value> {
    array(service, "/status").await
}

fn field<'a>(books: &'a [Value], name: &str, key: &str) -> &'a Value {
    let book = books.iter().find(|b| b["book"] == name).unwrap_or_else(|| panic!("no {name}"));
    &book["status"][key]
}

async fn all_warm(service: &Service, warm: bool) -> Vec<Value> {
    until(if warm { "warm books" } else { "cold books" }, async || {
        let all = books(service).await;
        (all.len() == BOOKS && all.iter().all(|b| b["status"]["warm"] == warm)).then_some(all)
    })
    .await
}

/// Let `ms` of exchange time pass.
async fn elapse(service: &Service, ms: i64) -> Vec<Value> {
    let from = books(service).await[0]["status"]["ts"].as_i64().unwrap();
    until("exchange time", async || {
        let all = books(service).await;
        (all[0]["status"]["ts"].as_i64().unwrap() >= from + ms).then_some(all)
    })
    .await
}

fn fills(books: &[Value]) -> Vec<u64> {
    books.iter().map(|b| b["status"]["fills"].as_u64().unwrap()).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn trades_reconnects_obeys_and_survives_a_restart() {
    let exchange = Exchange::open().await;
    let dir = workspace("lifecycle", &exchange.url);
    let service = start(options(&dir, Some(TOKEN))).await.unwrap();

    let (code, health) = get(&service, "/health").await;
    assert_eq!((code, health["status"].as_str()), (503, Some("degraded")));
    assert!(books(&service).await.is_empty(), "no engine before the first quote");

    // Engines, warm features, fills and parent orders.
    exchange.pace(2000);
    all_warm(&service, true).await;
    let parents = until("parents of every book", async || {
        let parents = array(&service, "/parents?limit=1000").await;
        let seen: std::collections::HashSet<&str> =
            parents.iter().filter_map(|p| p["book"].as_str()).collect();
        (seen.len() == BOOKS).then_some(parents)
    })
    .await;
    for p in &parents {
        let n = |k: &str| p[k].as_f64().unwrap();
        assert!((n("benchmark_bps") - n("cost_bps") - n("saving_bps")).abs() < 1e-9, "{p}");
        assert!(n("filled") == n("qty"), "{p}");
        if p["strategy"] == "immediate" {
            assert!(n("maker_share") == 0.0 && n("saving_bps").abs() < 1.0, "{p}");
        }
    }
    assert_eq!(array(&service, "/trades?limit=5").await.len(), 5);
    let (code, health) = get(&service, "/health").await;
    assert_eq!((code, health["details"]["shabbat_pause"].as_bool()), (200, Some(false)));
    // Snapshots trail the database by up to a publishing interval.
    let metrics = until("parents in the snapshot", async || {
        let (_, m) = get(&service, "/metrics").await;
        let books = m["books"].as_array()?;
        (books.len() == BOOKS && books.iter().all(|b| b["execution"]["n"].as_u64() > Some(0)))
            .then_some(m)
    })
    .await;
    assert_eq!(metrics["fees"]["taker_bps"], 5.0);
    assert!(metrics["books"][0]["execution"]["n"].as_u64().unwrap() > 0);
    assert!(metrics["generated_at"].as_str().unwrap().ends_with('Z'));
    let daily = array(&service, "/daily").await;
    assert_eq!((daily.len(), daily[0]["day"].as_str()), (BOOKS, Some("2026-12-21")));
    let (_, text) = http(service.addr, "GET", "/metrics/prometheus", "", "").await;
    for series in [
        "orpflow_feed_events_total{feed=\"public\"}",
        "orpflow_engine_delay_seconds_bucket{le=\"+Inf\"}",
        "orpflow_exchange_lag_seconds_count{feed=\"market\"}",
        "orpflow_book_equity{book=\"BTCUSDT/timed\"}",
        "orpflow_book_mean_saving_bps{book=\"ETHUSDT/passive\"}",
    ] {
        assert!(text.contains(series), "missing {series} in\n{text}");
    }

    // Off-grid and hidden trades are counted and dropped.
    for (price, qty) in [("5000.05", "1.000"), ("5000.0", "0")] {
        let text = format!(
            r#"{{"stream":"btcusdt@aggTrade","data":{{"s":"BTCUSDT","p":"{price}","q":"{qty}","T":{START_MS},"m":true}}}}"#
        );
        exchange.frames.send(Frame::Data { public: false, text }).ok().unwrap();
    }
    until("off-grid and hidden counts", async || {
        let (_, text) = http(service.addr, "GET", "/metrics/prometheus", "", "").await;
        (text.contains("orpflow_feed_off_grid_total{feed=\"market\"} 1\n")
            && text.contains("orpflow_feed_hidden_trades_total{feed=\"market\"} 1\n"))
        .then_some(())
    })
    .await;

    // A dropped connection: reconnect, and the features start over.
    exchange.pace(20_000);
    exchange.frames.send(Frame::Drop).ok().unwrap();
    until("reconnection", async || {
        let (code, health) = get(&service, "/health").await;
        let feeds = health["details"]["feeds"].as_array()?.clone();
        (code == 200 && feeds.iter().all(|f| f["reconnects"].as_u64() >= Some(1))).then_some(())
    })
    .await;
    all_warm(&service, false).await;
    exchange.pace(2000);
    all_warm(&service, true).await;

    // Wrong credentials change nothing.
    for (auth, expected) in [("", 401), ("nope", 401), ("test-token2", 401)] {
        for path in ["/pause", "/resume", "/kill", "/rearm"] {
            assert_eq!(http(service.addr, "POST", path, auth, "").await.0, expected, "{path}");
        }
    }
    let unknown = r#"{"book":"BTCUSDT/nothing"}"#;
    assert_eq!(http(service.addr, "POST", "/kill", TOKEN, unknown).await.0, 404);
    assert_eq!(http(service.addr, "POST", "/kill", TOKEN, "{").await.0, 400);
    assert!(books(&service).await.iter().all(|b| b["status"]["killed"].is_null()));

    // Pausing one book flattens and stops it; the others keep trading.
    let one = "BTCUSDT/immediate";
    command(&service, "/pause", &format!(r#"{{"book":"{one}"}}"#)).await;
    let before = elapse(&service, 10_000).await;
    assert_eq!(field(&before, one, "position").as_f64(), Some(0.0));
    let after = elapse(&service, 150_000).await;
    assert_eq!(field(&after, one, "fills"), field(&before, one, "fills"));
    let other = "ETHUSDT/immediate";
    assert!(field(&after, other, "fills").as_u64() > field(&before, other, "fills").as_u64());
    command(&service, "/resume", "").await;
    let resumed = elapse(&service, 150_000).await;
    assert!(field(&resumed, one, "fills").as_u64() > field(&after, one, "fills").as_u64());

    // Killing stops everything until rearmed.
    command(&service, "/kill", "").await;
    let killed = elapse(&service, 10_000).await;
    assert!(killed.iter().all(|b| b["status"]["killed"] == "manual"));
    assert!(killed.iter().all(|b| b["status"]["position"].as_f64() == Some(0.0)));
    let later = elapse(&service, 150_000).await;
    assert_eq!(fills(&later), fills(&killed));
    command(&service, "/rearm", "").await;
    let rearmed = elapse(&service, 150_000).await;
    assert!(fills(&rearmed).iter().zip(fills(&later)).all(|(a, b)| *a > b));

    // Restart: accounts, history and the control state come back.
    command(&service, "/kill", r#"{"book":"ETHUSDT/timed"}"#).await;
    command(&service, "/pause", r#"{"book":"ETHUSDT/passive"}"#).await;
    elapse(&service, 10_000).await;
    exchange.pace(0);
    // Until the events held back for reordering have been processed and published.
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let before = books(&service).await;
    let daily = array(&service, "/daily").await;
    let trades = array(&service, "/trades?limit=1000").await;
    let (_, metrics) = get(&service, "/metrics").await;
    service.stop().await.unwrap();

    let service = start(options(&dir, Some(TOKEN))).await.unwrap();
    assert_eq!(array(&service, "/daily").await, daily);
    assert_eq!(array(&service, "/trades?limit=1000").await, trades);
    exchange.pace(2000);
    let after = until("restored engines", async || {
        let all = books(&service).await;
        (all.len() == BOOKS).then_some(all)
    })
    .await;
    for b in &before {
        let name = b["book"].as_str().unwrap();
        for key in ["fills", "fees", "turnover", "cash", "realized", "position"] {
            assert_eq!(field(&after, name, key), &b["status"][key], "{name} {key}");
        }
    }
    assert_eq!(field(&after, "ETHUSDT/timed", "killed"), "manual");
    assert_eq!(field(&after, "ETHUSDT/passive", "paused"), true);
    let (_, restored) = get(&service, "/metrics").await;
    for (a, b) in
        restored["books"].as_array().unwrap().iter().zip(metrics["books"].as_array().unwrap())
    {
        assert_eq!(a["execution"]["n"], b["execution"]["n"]);
        let mean = |v: &Value| v["execution"]["mean_saving_bps"].as_f64().unwrap();
        assert!((mean(a) - mean(b)).abs() < 1e-9);
    }
    service.stop().await.unwrap();

    // A ledger for another contract must not be overwritten.
    let instruments = dir.join("instruments.toml");
    let changed = std::fs::read_to_string(&instruments).unwrap().replacen("\"0.1\"", "\"0.01\"", 1);
    std::fs::write(&instruments, changed).unwrap();
    for _ in 0..2 {
        let error = start(options(&dir, None)).await.err().expect("must refuse");
        assert!(error.contains("BTCUSDT/immediate") && error.contains("Refusing"), "{error}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_silent_server_is_unhealthy_and_control_is_off_without_a_token() {
    let exchange = Exchange::open().await;
    exchange.silent.store(true, Relaxed);
    exchange.pace(5000);
    let dir = workspace("silent", &exchange.url);
    let service = start(options(&dir, None)).await.unwrap();
    until("silent connections to be replaced", async || {
        let (code, health) = get(&service, "/health").await;
        assert_eq!(code, 503);
        let feeds = health["details"]["feeds"].as_array()?.clone();
        assert!(feeds.iter().all(|f| f["last_message_age_ms"].is_null()));
        feeds.iter().all(|f| f["reconnects"].as_u64() >= Some(2)).then_some(())
    })
    .await;
    for path in ["/pause", "/resume", "/kill", "/rearm"] {
        assert_eq!(http(service.addr, "POST", path, TOKEN, "").await.0, 403);
    }
    service.stop().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn the_binary_passes_its_healthcheck_and_stops_on_sigterm() {
    let exchange = Exchange::open().await;
    exchange.pace(5000);
    let dir = workspace("binary", &exchange.url);
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let binary = env!("CARGO_BIN_EXE_orpflow-live");
    let healthcheck = || {
        let mut c = tokio::process::Command::new(binary);
        c.arg("healthcheck").env("PORT", port.to_string()).stderr(std::process::Stdio::null());
        c
    };
    assert!(!healthcheck().status().await.unwrap().success(), "nothing is listening yet");
    let mut child = tokio::process::Command::new(binary)
        .env("CONFIG", dir.join("live.toml"))
        .env("DATA_DIR", dir.join("data"))
        .env("PORT", port.to_string())
        .env("API_TOKEN", "do-not-log-this")
        .stdout(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    until("a healthy service", async || {
        healthcheck().status().await.unwrap().success().then_some(())
    })
    .await;
    let pid = child.id().unwrap().to_string();
    let signal = tokio::process::Command::new("kill").args(["-TERM", &pid]).status().await;
    assert!(signal.unwrap().success());
    let mut log = String::new();
    child.stdout.take().unwrap().read_to_string(&mut log).await.unwrap();
    let status = tokio::time::timeout(Duration::from_secs(5), child.wait()).await.unwrap().unwrap();
    assert!(status.success(), "{log}");
    assert!(log.contains("effective configuration") && log.contains("engine thread stopped"));
    assert!(!log.contains("do-not-log-this"), "the token must never be logged");
}
