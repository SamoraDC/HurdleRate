//! One WebSocket connection, kept alive for ever.

use crate::engine_thread::Msg;
use crate::metrics::FeedStats;
use crate::net::{self, Proxy};
use crate::wire::{self, Grid, MarketData, Parsed, WireError};
use futures_util::StreamExt;
use rustls::ClientConfig;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::SyncSender;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tracing::{info, warn};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const BACKOFF_BASE: Duration = Duration::from_millis(500);
const BACKOFF_CAP: Duration = Duration::from_secs(30);
const STABLE_AFTER: Duration = Duration::from_secs(60);
/// Events stamped farther ahead of the local clock than this are corrupt. Accepting one would
/// stop time for its symbol until the clock catches up.
const MAX_AHEAD_MS: i64 = 10_000;

fn unix_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

/// Exponential delay with jitter, in `[step / 2, step]`.
#[derive(Debug, Default)]
pub struct Backoff {
    attempt: u32,
}

impl Backoff {
    /// `random` is uniform in `[0, 1)`.
    pub fn next(&mut self, random: f64) -> Duration {
        let step = BACKOFF_BASE.saturating_mul(1 << self.attempt.min(16)).min(BACKOFF_CAP);
        self.attempt = self.attempt.saturating_add(1);
        step.mul_f64(0.5 + 0.5 * random)
    }

    /// Call when a connection ends; a stable one starts the sequence again.
    pub fn connection_ended(&mut self, lasted: Duration) {
        if lasted >= STABLE_AFTER {
            self.attempt = 0;
        }
    }
}

pub struct Feed {
    pub url: String,
    pub proxy: Option<Proxy>,
    pub tls: Arc<ClientConfig>,
    /// Silence after which a connection is considered dead.
    pub stale_after: Duration,
    pub grids: Arc<[Grid]>,
    pub stats: Arc<FeedStats>,
    pub tx: SyncSender<Msg>,
}

/// Delivery to the engine thread that never blocks and never hides a loss.
struct Outbox {
    tx: SyncSender<Msg>,
    stats: Arc<FeedStats>,
    /// Data was lost and the engine has not been told yet.
    gap: bool,
}

impl Outbox {
    fn flush_gap(&mut self) -> bool {
        self.gap = self.gap && self.tx.try_send(Msg::Gap).is_err();
        !self.gap
    }

    fn send(&mut self, data: MarketData, received: Instant) {
        if !self.flush_gap() || self.tx.try_send(Msg::Market { data, received }).is_err() {
            self.stats.dropped.fetch_add(1, Relaxed);
            self.gap = true;
        }
    }
}

impl Feed {
    pub async fn run(self) {
        let name = self.stats.name;
        let mut out = Outbox { tx: self.tx.clone(), stats: self.stats.clone(), gap: false };
        let mut backoff = Backoff::default();
        let mut connections = 0_u64;
        loop {
            let proxy = self.proxy.as_ref();
            let attempt = net::connect(&self.url, proxy, self.tls.clone());
            match timeout(CONNECT_TIMEOUT, attempt).await {
                Ok(Ok(socket)) => {
                    connections += 1;
                    if connections > 1 {
                        self.stats.reconnects.fetch_add(1, Relaxed);
                        // Whatever happened while we were away is unknown.
                        out.gap = true;
                    }
                    self.stats.connected.store(true, Relaxed);
                    info!(feed = name, url = %self.url, "connected");
                    let since = Instant::now();
                    let why = self.read(socket, &mut out).await;
                    self.stats.connected.store(false, Relaxed);
                    warn!(feed = name, after_s = since.elapsed().as_secs(), %why, "disconnected");
                    out.gap = true;
                    out.flush_gap();
                    backoff.connection_ended(since.elapsed());
                }
                failed => {
                    let why = match failed {
                        Ok(Err(e)) => e,
                        _ => "connect timed out".to_string(),
                    };
                    self.stats.connect_failures.fetch_add(1, Relaxed);
                    warn!(feed = name, %why, "connection failed");
                }
            }
            tokio::time::sleep(backoff.next(fastrand::f64())).await;
        }
    }

    /// Forward messages until the connection ends; returns the reason.
    async fn read(&self, mut socket: net::Socket, out: &mut Outbox) -> String {
        let mut last = tokio::time::Instant::now();
        loop {
            let message =
                match tokio::time::timeout_at(last + self.stale_after, socket.next()).await {
                    Err(_) => return format!("no data for {:?}", self.stale_after),
                    Ok(None) => return "stream ended".into(),
                    Ok(Some(Err(e))) => return e.to_string(),
                    Ok(Some(Ok(m))) => m,
                };
            let text = match message {
                Message::Text(t) => t,
                Message::Close(frame) => return format!("closed by server: {frame:?}"),
                // Pings are answered by the library and do not count as data.
                _ => continue,
            };
            let received = Instant::now();
            let now_ms = unix_ms();
            match wire::parse(&text, &self.grids) {
                Ok(Parsed::Data(data)) if data.ts <= now_ms + MAX_AHEAD_MS => {
                    last = tokio::time::Instant::now();
                    self.stats.touch();
                    self.stats.touch_symbol(data.symbol);
                    self.stats.events.fetch_add(1, Relaxed);
                    self.stats.lag.observe((now_ms - data.ts) as f64 / 1e3);
                    out.send(data, received);
                }
                Ok(Parsed::Hidden) => {
                    last = tokio::time::Instant::now();
                    self.stats.touch();
                    self.stats.hidden.fetch_add(1, Relaxed);
                }
                Err(WireError::OffGrid) => {
                    last = tokio::time::Instant::now();
                    self.stats.touch();
                    self.stats.off_grid.fetch_add(1, Relaxed);
                }
                Ok(Parsed::Data(_)) | Err(WireError::Malformed) => {
                    if self.stats.malformed.fetch_add(1, Relaxed) == 0 {
                        warn!(feed = self.stats.name, %text, "unreadable message");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delays_double_up_to_the_cap() {
        let mut b = Backoff::default();
        let top: Vec<u64> = (0..9).map(|_| b.next(1.0).as_millis() as u64).collect();
        assert_eq!(top, [500, 1000, 2000, 4000, 8000, 16000, 30000, 30000, 30000]);
        for _ in 0..1000 {
            assert!(b.next(0.999).as_secs() <= 30);
        }
    }

    #[test]
    fn jitter_stays_between_half_and_full() {
        assert_eq!(Backoff::default().next(0.0), Duration::from_millis(250));
        let mid = Backoff::default().next(0.5);
        assert_eq!(mid, Duration::from_millis(375));
    }

    #[test]
    fn only_a_stable_connection_resets_the_sequence() {
        let mut b = Backoff::default();
        for _ in 0..5 {
            b.next(1.0);
        }
        b.connection_ended(Duration::from_secs(59));
        assert_eq!(b.next(1.0), Duration::from_secs(16));
        b.connection_ended(Duration::from_secs(60));
        assert_eq!(b.next(1.0), Duration::from_millis(500));
    }

    #[test]
    fn a_full_channel_drops_counts_and_marks_a_gap() {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let stats = Arc::new(FeedStats::new("test", Instant::now(), &[]));
        let mut out = Outbox { tx, stats: stats.clone(), gap: false };
        let quote = orpflow_core::types::Quote { bid_px: 1, bid_qty: 1, ask_px: 2, ask_qty: 1 };
        let data = MarketData { symbol: 0, ts: 0, event: orpflow_core::types::Event::Quote(quote) };
        out.send(data, Instant::now());
        out.send(data, Instant::now());
        assert_eq!(stats.dropped.load(Relaxed), 1);
        assert!(matches!(rx.try_recv(), Ok(Msg::Market { .. })));
        out.send(data, Instant::now());
        assert!(matches!(rx.try_recv(), Ok(Msg::Gap)), "the gap comes before newer data");
    }
}
