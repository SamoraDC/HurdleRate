//! A scripted exchange on localhost and a small HTTP client.
#![allow(dead_code)]

use futures_util::{SinkExt, StreamExt};
use orpflow_live::{Options, Service};
use serde_json::Value;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::broadcast;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};

pub const TOKEN: &str = "test-token";
/// A Monday, 00:00 UTC.
pub const START_MS: i64 = 1_797_811_200_000;
/// Exchange time between two steps of the script.
pub const STEP_MS: i64 = 500;

#[derive(Clone)]
pub enum Frame {
    Data { public: bool, text: String },
    Drop,
}

pub struct Exchange {
    pub url: String,
    pub frames: broadcast::Sender<Frame>,
    /// Real microseconds between steps; zero stops the market.
    pace_us: Arc<AtomicU64>,
    pub silent: Arc<AtomicBool>,
}

impl Exchange {
    pub async fn open() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());
        let (frames, _) = broadcast::channel::<Frame>(100_000);
        let pace_us = Arc::new(AtomicU64::new(0));
        let silent = Arc::new(AtomicBool::new(false));
        let (tx, mute) = (frames.clone(), silent.clone());
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(serve(stream, tx.subscribe(), mute.clone()));
            }
        });
        let (tx, pace) = (frames.clone(), pace_us.clone());
        tokio::spawn(async move {
            let mut step = 0;
            loop {
                let us = pace.load(Relaxed);
                if us == 0 {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    continue;
                }
                for frame in script(step) {
                    let _ = tx.send(frame);
                }
                step += 1;
                tokio::time::sleep(Duration::from_micros(us)).await;
            }
        });
        Self { url, frames, pace_us, silent }
    }

    pub fn pace(&self, us: u64) {
        self.pace_us.store(us, Relaxed);
    }
}

async fn serve(stream: TcpStream, mut frames: broadcast::Receiver<Frame>, silent: Arc<AtomicBool>) {
    let mut path = String::new();
    #[allow(clippy::result_large_err)]
    let capture = |request: &Request, response: Response| {
        path = request.uri().to_string();
        Ok(response)
    };
    let Ok(mut ws) = tokio_tungstenite::accept_hdr_async(stream, capture).await else { return };
    let public = path.starts_with("/public/");
    let kind = if public { "@bookTicker" } else { "@aggTrade" };
    assert!(path.contains(&format!("btcusdt{kind}/ethusdt{kind}")), "{path}");
    loop {
        tokio::select! {
            frame = frames.recv() => match frame {
                Ok(Frame::Data { public: p, text }) if p == public && !silent.load(Relaxed) => {
                    if ws.send(Message::text(text)).await.is_err() {
                        return;
                    }
                }
                Ok(Frame::Drop) | Err(broadcast::error::RecvError::Closed) => return,
                _ => {}
            },
            message = ws.next() => if !matches!(message, Some(Ok(_))) { return },
        }
    }
}

/// A market that wanders by a few ticks, with trades on both sides of the touch.
pub fn script(step: i64) -> Vec<Frame> {
    let ts = START_MS + step * STEP_MS;
    let wave = [0, 1, 2, 3, 2, 1, 0, -1, -2, -3, -2, -1][(step / 3 % 12) as usize];
    let mut frames = Vec::new();
    for (symbol, mid, decimals) in [("BTCUSDT", 500_000, 1), ("ETHUSDT", 150_000, 2)] {
        let price = |ticks: i64| {
            let scale = 10_i64.pow(decimals);
            format!("{}.{:0w$}", ticks / scale, ticks % scale, w = decimals as usize)
        };
        let (bid, ask) = (mid + wave, mid + wave + 1);
        let lower = symbol.to_lowercase();
        let quote = format!(
            r#"{{"stream":"{lower}@bookTicker","data":{{"e":"bookTicker","s":"{symbol}","b":"{}","B":"20.000","a":"{}","A":"20.000","T":{ts},"E":{ts}}}}}"#,
            price(bid),
            price(ask)
        );
        let sell = step % 2 == 0;
        let trade = format!(
            r#"{{"stream":"{lower}@aggTrade","data":{{"e":"aggTrade","s":"{symbol}","p":"{}","q":"30.000","nq":"30.000","T":{ts},"m":{sell}}}}}"#,
            price(if sell { bid } else { ask })
        );
        frames.push(Frame::Data { public: true, text: quote });
        frames.push(Frame::Data { public: false, text: trade });
    }
    frames
}

/// A fresh directory with a configuration that points at `url`.
pub fn workspace(name: &str, url: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("alpha")).unwrap();
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config");
    for file in ["instruments.toml", "alpha/BTCUSDT.json", "alpha/ETHUSDT.json"] {
        std::fs::copy(repo.join(file), dir.join(file)).unwrap();
    }
    // The shipped file, with local feeds, a short silence limit and no weekly pause.
    let shipped = std::fs::read_to_string(repo.join("live.toml")).unwrap();
    let mut config: toml::Table = shipped.parse().unwrap();
    config.remove("shabbat");
    let feeds = config["feeds"].as_table_mut().unwrap();
    feeds.insert("public_url".into(), format!("{url}/public/stream").into());
    feeds.insert("market_url".into(), format!("{url}/market/stream").into());
    feeds.insert("stale_after_ms".into(), 1500.into());
    feeds.insert("symbol_stale_after_ms".into(), 1500.into());
    std::fs::write(dir.join("live.toml"), config.to_string()).unwrap();
    dir
}

pub fn options(dir: &Path, token: Option<&str>) -> Options {
    Options {
        config: dir.join("live.toml"),
        data_dir: dir.join("data"),
        listen: "127.0.0.1:0".parse().unwrap(),
        token: token.map(String::from),
        // Loopback must be reached directly even with a proxy configured.
        proxy: Some("http://127.0.0.1:1".into()),
        no_proxy: String::new(),
    }
}

pub async fn http(
    addr: SocketAddr,
    method: &str,
    path: &str,
    auth: &str,
    body: &str,
) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let auth = match auth {
        "" => String::new(),
        token => format!("Authorization: Bearer {token}\r\n"),
    };
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n{auth}Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut reply = String::new();
    stream.read_to_string(&mut reply).await.unwrap();
    let (head, body) = reply.split_once("\r\n\r\n").unwrap();
    (head.split(' ').nth(1).unwrap().parse().unwrap(), body.to_string())
}

pub async fn get(service: &Service, path: &str) -> (u16, Value) {
    let (code, body) = http(service.addr, "GET", path, "", "").await;
    (code, serde_json::from_str(&body).unwrap_or(Value::Null))
}

pub async fn array(service: &Service, path: &str) -> Vec<Value> {
    get(service, path).await.1.as_array().cloned().unwrap_or_default()
}

/// Poll until `check` returns something.
pub async fn until<T>(what: &str, mut check: impl AsyncFnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if let Some(found) = check().await {
            return found;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

pub async fn connected(service: &Service) {
    until("both connections", async || {
        let (_, health) = get(service, "/health").await;
        let feeds = health["details"]["feeds"].as_array()?.clone();
        feeds.iter().all(|f| f["connected"] == true).then_some(())
    })
    .await;
}

/// Send steps of the script, each frame as changed by `map`, then wait until the events held
/// back for reordering have been processed, stored and published.
pub async fn play(
    exchange: &Exchange,
    steps: std::ops::Range<i64>,
    map: impl Fn(i64, Frame) -> Option<Frame>,
) {
    for step in steps {
        for frame in script(step).into_iter().filter_map(|f| map(step, f)) {
            let _ = exchange.frames.send(frame);
        }
        tokio::time::sleep(Duration::from_micros(1500)).await;
    }
    tokio::time::sleep(Duration::from_millis(1100)).await;
}
