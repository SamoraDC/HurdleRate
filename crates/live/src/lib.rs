//! Live paper trading: the same engine as the backtester, fed by Binance WebSockets.

mod api;
mod books;
pub mod config;
mod engine_thread;
mod feed;
mod metrics;
mod net;
mod reorder;
mod store;
mod wire;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{self, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::{AbortHandle, JoinHandle as Task};
use tracing::info;

/// Messages the engine thread may lag behind: minutes of normal traffic.
const CHANNEL_CAPACITY: usize = 65_536;

#[derive(Clone, Debug)]
pub struct Options {
    pub config: PathBuf,
    pub data_dir: PathBuf,
    pub listen: SocketAddr,
    pub token: Option<String>,
    pub proxy: Option<String>,
    pub no_proxy: String,
}

/// A running service.
pub struct Service {
    pub addr: SocketAddr,
    tx: SyncSender<engine_thread::Msg>,
    feeds: Vec<AbortHandle>,
    engine: JoinHandle<()>,
    writer: JoinHandle<()>,
    engine_gone: oneshot::Receiver<()>,
    server: Task<()>,
    stop_server: oneshot::Sender<()>,
}

pub async fn start(options: Options) -> Result<Service, String> {
    let started = Instant::now();
    let setup = config::load(&options.config)?;
    let effective = serde_json::to_string(&setup.config).map_err(|e| e.to_string())?;
    info!(config = %effective, data_dir = %options.data_dir.display(),
        control_enabled = options.token.is_some(), "effective configuration");

    std::fs::create_dir_all(&options.data_dir)
        .map_err(|e| format!("{}: {e}", options.data_dir.display()))?;
    let db_path = options.data_dir.join("orpflow.db");
    let db = store::open(&db_path)?;
    let saved = store::load(&db).map_err(|e| format!("{}: {e}", db_path.display()))?;

    let listener = TcpListener::bind(options.listen)
        .await
        .map_err(|e| format!("cannot listen on {}: {e}", options.listen))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;

    let proxy = options.proxy.as_deref().map(net::Proxy::parse).transpose()?;
    let tls = net::tls_config()?;
    let grids: Arc<[wire::Grid]> = setup.grids.clone().into();
    let feeds_config = setup.config.feeds.clone();
    let stale_after = Duration::from_millis(feeds_config.stale_after_ms);
    let fees = setup.config.fees;
    let shabbat = setup.config.shabbat;
    let symbols: Vec<String> = setup.config.symbols.iter().map(|s| s.to_lowercase()).collect();

    let engine_stats = Arc::new(metrics::EngineStats::default());
    let (db_tx, db_rx) = mpsc::channel();
    let (tx, rx) = mpsc::sync_channel(CHANNEL_CAPACITY);
    // Fails on a saved ledger that does not fit, before anything can write.
    let (core, snapshot) = engine_thread::Core::new(setup, saved, db_tx, engine_stats.clone())?;

    let spawn_error = |e: std::io::Error| format!("cannot spawn a thread: {e}");
    let stats = engine_stats.clone();
    let writer = std::thread::Builder::new()
        .name("database".into())
        .spawn(move || store::writer(db, db_rx, stats))
        .map_err(spawn_error)?;
    let (alive, engine_gone) = oneshot::channel::<()>();
    let engine = std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || {
            let _alive = alive;
            core.run(rx);
        })
        .map_err(spawn_error)?;

    let mut feed_stats = Vec::new();
    let mut feeds = Vec::new();
    for (name, base, stream) in [
        ("public", &feeds_config.public_url, "bookTicker"),
        ("market", &feeds_config.market_url, "aggTrade"),
    ] {
        let streams: Vec<String> = symbols.iter().map(|s| format!("{s}@{stream}")).collect();
        let url = format!("{base}?streams={}", streams.join("/"));
        let host = base.split("://").nth(1).unwrap_or(base).split(['/', ':']).next();
        let direct = net::bypasses_proxy(host.unwrap_or_default(), &options.no_proxy);
        let stats = Arc::new(metrics::FeedStats::new(name, started));
        feed_stats.push(stats.clone());
        let feed = feed::Feed {
            url,
            proxy: proxy.clone().filter(|_| !direct),
            tls: tls.clone(),
            stale_after,
            grids: grids.clone(),
            stats,
            tx: tx.clone(),
        };
        feeds.push(tokio::spawn(feed.run()).abort_handle());
    }

    let app = Arc::new(api::App {
        snapshot,
        feeds: feed_stats,
        engine: engine_stats,
        tx: tx.clone(),
        db: db_path,
        token: options.token.filter(|t| !t.is_empty()),
        fees,
        shabbat,
        stale_after,
        started,
    });
    let (stop_server, stopped) = oneshot::channel::<()>();
    let server = tokio::spawn(async move {
        let serve = axum::serve(listener, api::router(app)).with_graceful_shutdown(async {
            let _ = stopped.await;
        });
        if let Err(e) = serve.await {
            tracing::error!(error = %e, "HTTP server failed");
        }
    });
    info!(%addr, "listening");
    Ok(Service { addr, tx, feeds, engine, writer, engine_gone, server, stop_server })
}

impl Service {
    /// Resolves only if the engine thread dies, which should never happen.
    pub async fn failed(&mut self) {
        let _ = (&mut self.engine_gone).await;
    }

    /// Stop taking events, persist every book and close the server.
    pub async fn stop(self) -> Result<(), String> {
        self.feeds.iter().for_each(AbortHandle::abort);
        let tx = self.tx;
        let (engine, writer) = (self.engine, self.writer);
        let joined = tokio::task::spawn_blocking(move || {
            // Fails only if the engine is already gone, which the join reports.
            let _ = tx.send(engine_thread::Msg::Shutdown);
            let engine = engine.join();
            engine.and(writer.join())
        })
        .await;
        let _ = self.stop_server.send(());
        let mut server = self.server;
        if tokio::time::timeout(Duration::from_secs(2), &mut server).await.is_err() {
            server.abort();
        }
        match joined {
            Ok(Ok(())) => Ok(()),
            _ => Err("a worker thread panicked".into()),
        }
    }
}
