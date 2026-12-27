//! HTTP handlers. They read snapshots and the database, never an engine.

use crate::books::{BookView, Snapshot};
use crate::engine_thread::{Command, Msg};
use crate::metrics::{self, EngineStats, FeedStats};
use crate::store;
use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use orpflow_core::calendar::{Session, Shabbat};
use orpflow_core::ledger::Fees;
use orpflow_core::risk::Reject;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::SyncSender;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{Semaphore, oneshot, watch};

/// The engine publishes four times a second; this much silence means it is stuck.
const ENGINE_STALE: Duration = Duration::from_secs(5);
const MAX_LIMIT: i64 = 1000;
const INDEX: &str = "\
Paper trading on public Binance market data. No real orders are sent.
The features need ten minutes of data after a start. Until then /status shows warm: false.

/status              position, equity, forecast and state of every paper account
/metrics             execution cost, saving against crossing the spread, forecast quality
/daily               mean cost and saving by UTC day
/parents             latest parent orders
/trades              latest fills
/health              200 while every feed delivers and results are stored
/live                200 while the process works
/metrics/prometheus  the same numbers for Prometheus
";

pub struct App {
    pub snapshot: watch::Receiver<Snapshot>,
    pub feeds: Vec<Arc<FeedStats>>,
    pub engine: Arc<EngineStats>,
    pub tx: SyncSender<Msg>,
    pub db: PathBuf,
    pub token: Option<String>,
    pub fees: Fees,
    pub shabbat: Option<Shabbat>,
    pub stale_after: Duration,
    pub symbol_stale_after: Duration,
    pub started: Instant,
    /// Permits for database queries. They read months of rows, so a crowd has to queue.
    pub queries: Semaphore,
}

type Shared = State<Arc<App>>;

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/", get(|| async { INDEX }))
        .route("/live", get(live))
        .route("/health", get(health))
        .route("/status", get(status))
        .route("/metrics", get(summary))
        .route("/metrics/prometheus", get(prometheus))
        .route("/daily", get(daily))
        .route("/trades", get(trades))
        .route("/parents", get(parents))
        .route("/pause", post(|s, h, b| control(Command::Pause, s, h, b)))
        .route("/resume", post(|s, h, b| control(Command::Resume, s, h, b)))
        .route("/kill", post(|s, h, b| control(Command::Kill, s, h, b)))
        .route("/rearm", post(|s, h, b| control(Command::Rearm, s, h, b)))
        .with_state(app)
}

fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

/// Is the process working? For whoever restarts it. A restart does not bring back an exchange
/// that is down, it only costs the features their memory; that is what `/health` is for.
async fn live(State(app): Shared) -> Response {
    let alive = app.snapshot.borrow().at.elapsed() < ENGINE_STALE;
    let code = if alive { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    (code, Json(json!({"alive": alive}))).into_response()
}

/// Is it measuring? Every feed delivers every symbol and what is measured is being stored.
async fn health(State(app): Shared) -> Response {
    let stored = !app.engine.db_failing.load(Relaxed);
    let mut healthy = stored && app.snapshot.borrow().at.elapsed() < ENGINE_STALE;
    let fresh =
        |age: Option<u64>, limit: Duration| age.is_some_and(|a| u128::from(a) < limit.as_millis());
    let feeds: Vec<Value> = app
        .feeds
        .iter()
        .map(|f| {
            let connected = f.connected.load(Relaxed);
            let age = f.last_message_age_ms();
            healthy &= connected && fresh(age, app.stale_after);
            healthy &= f.symbol_ages_ms().all(|(_, age)| fresh(age, app.symbol_stale_after));
            json!({
                "name": f.name, "connected": connected, "last_message_age_ms": age,
                "symbol_age_ms": f.symbol_ages_ms().collect::<BTreeMap<_, _>>(),
                "reconnects": f.reconnects.load(Relaxed),
            })
        })
        .collect();
    let paused = app.shabbat.is_some_and(|s| s.session(now_ms()).0 == Session::Closed);
    let code = if healthy { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    let body = json!({
        "status": if healthy { "healthy" } else { "degraded" },
        "uptime_s": app.started.elapsed().as_secs(),
        "details": {"shabbat_pause": paused, "feeds": feeds, "database_ok": stored},
    });
    (code, Json(body)).into_response()
}

async fn status(State(app): Shared) -> Json<Value> {
    let books = app.snapshot.borrow().books.clone();
    Json(
        books
            .iter()
            .filter_map(|b| {
                let status = b.status.as_ref()?;
                Some(json!({"book": &*b.book, "strategy": b.strategy, "status": status}))
            })
            .collect(),
    )
}

fn book_metrics(b: &BookView) -> Option<Value> {
    let s = b.status.as_ref()?;
    let e = &b.execution;
    let seen = |v: f64| (e.n > 0).then_some(v);
    Some(json!({
        "book": &*b.book, "symbol": b.symbol, "strategy": b.strategy,
        "killed": s.killed, "paused": s.paused,
        "equity": s.equity, "fees_paid": s.fees, "turnover": s.turnover, "fills": s.fills,
        "forecast": s.forecast_score,
        "execution": {
            "n": e.n, "mean_saving_bps": seen(e.mean_saving_bps),
            "sd_saving_bps": e.sd_saving_bps(), "mean_cost_bps": seen(e.mean_cost_bps),
            "maker_share": seen(e.maker_share),
        },
    }))
}

async fn summary(State(app): Shared) -> Json<Value> {
    let books: Vec<Value> = app.snapshot.borrow().books.iter().filter_map(book_metrics).collect();
    Json(json!({
        "generated_at": humantime::format_rfc3339_millis(SystemTime::now()).to_string(),
        "uptime_s": app.started.elapsed().as_secs(),
        "fees": app.fees,
        "books": books,
    }))
}

async fn prometheus(State(app): Shared) -> Response {
    let mut out = String::new();
    metrics::render(&mut out, &app.feeds, &app.engine);
    let books = app.snapshot.borrow().books.clone();
    type Read = fn(&BookView) -> Option<f64>;
    let series: [(&str, &str, Read); 11] = [
        ("orpflow_book_equity", "gauge", |b| Some(b.status.as_ref()?.equity)),
        ("orpflow_book_position", "gauge", |b| Some(b.status.as_ref()?.position)),
        ("orpflow_book_fees_paid", "gauge", |b| Some(b.status.as_ref()?.fees)),
        ("orpflow_book_fills_total", "counter", |b| Some(b.status.as_ref()?.fills as f64)),
        ("orpflow_book_events_total", "counter", |b| {
            Some(b.status.as_ref()?.counters.events as f64)
        }),
        ("orpflow_book_orders_total", "counter", |b| {
            Some(b.status.as_ref()?.counters.orders as f64)
        }),
        ("orpflow_book_warm", "gauge", |b| Some(f64::from(b.status.as_ref()?.warm))),
        ("orpflow_book_paused", "gauge", |b| Some(f64::from(b.status.as_ref()?.paused))),
        ("orpflow_book_killed", "gauge", |b| Some(f64::from(b.status.as_ref()?.killed.is_some()))),
        ("orpflow_book_parents_total", "counter", |b| Some(b.execution.n as f64)),
        ("orpflow_book_mean_saving_bps", "gauge", |b| {
            (b.execution.n > 0).then_some(b.execution.mean_saving_bps)
        }),
    ];
    for (name, kind, read) in series {
        let _ = writeln!(out, "# TYPE {name} {kind}");
        for b in &books {
            if let Some(v) = read(b) {
                let _ = writeln!(out, "{name}{{book=\"{}\"}} {v}", b.book);
            }
        }
    }
    let _ = writeln!(out, "# TYPE orpflow_book_rejects_total counter");
    for b in &books {
        let Some(s) = &b.status else { continue };
        for (why, n) in Reject::ALL.iter().zip(s.counters.rejects) {
            let (book, reason) = (&b.book, why.name());
            let _ = writeln!(
                out,
                "orpflow_book_rejects_total{{book=\"{book}\",reason=\"{reason}\"}} {n}"
            );
        }
    }
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], out).into_response()
}

async fn read_db(
    app: Arc<App>,
    query: impl FnOnce(&std::path::Path) -> rusqlite::Result<Value> + Send + 'static,
) -> Response {
    let shared = app.clone();
    let _permit = shared.queries.acquire().await;
    match tokio::task::spawn_blocking(move || query(&app.db)).await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[derive(Deserialize)]
struct Page {
    limit: Option<i64>,
}

impl Page {
    fn limit(&self) -> i64 {
        self.limit.unwrap_or(100).clamp(1, MAX_LIMIT)
    }
}

async fn daily(State(app): Shared) -> Response {
    let fees = app.fees;
    read_db(app, move |db| store::daily(db, &fees)).await
}

async fn trades(State(app): Shared, Query(page): Query<Page>) -> Response {
    read_db(app, move |db| store::trades(db, page.limit())).await
}

async fn parents(State(app): Shared, Query(page): Query<Page>) -> Response {
    let fees = app.fees;
    read_db(app, move |db| store::parents(db, page.limit(), &fees)).await
}

/// Equality that does not stop at the first difference.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

fn authorize(token: Option<&str>, headers: &HeaderMap) -> Result<(), StatusCode> {
    let token = token.ok_or(StatusCode::FORBIDDEN)?;
    headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.as_bytes().strip_prefix(b"Bearer "))
        .filter(|given| same(given, token.as_bytes()))
        .map(|_| ())
        .ok_or(StatusCode::UNAUTHORIZED)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Target {
    book: Option<String>,
}

async fn control(
    command: Command,
    State(app): Shared,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(code) = authorize(app.token.as_deref(), &headers) {
        return code.into_response();
    }
    let book = if body.iter().all(u8::is_ascii_whitespace) {
        None
    } else {
        match serde_json::from_slice::<Target>(&body) {
            Ok(t) => t.book,
            Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        }
    };
    let (reply, answer) = oneshot::channel();
    let tx = app.tx.clone();
    // A command must not be dropped like market data: wait for room in the channel.
    let msg = Msg::Control { command, book, reply };
    let sent = tokio::task::spawn_blocking(move || tx.send(msg).is_ok()).await;
    match (sent, answer.await) {
        (Ok(true), Ok(books)) if books.is_empty() => {
            (StatusCode::NOT_FOUND, "unknown book").into_response()
        }
        (Ok(true), Ok(books)) => Json(json!({"books": books})).into_response(),
        _ => (StatusCode::SERVICE_UNAVAILABLE, "engine is not running").into_response(),
    }
}
