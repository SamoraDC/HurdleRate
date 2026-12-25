use orpflow_live::Options;
use std::io::{IsTerminal, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::process::ExitCode;
use std::time::Duration;
use tokio::signal::unix::{SignalKind, signal};
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

const HEALTHCHECK_TIMEOUT: Duration = Duration::from_secs(3);

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn port() -> Result<u16, String> {
    var("PORT").map_or(Ok(8000), |p| p.parse().map_err(|_| format!("invalid PORT {p:?}")))
}

fn healthcheck() -> Result<(), String> {
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port()?));
    let io = |e: std::io::Error| e.to_string();
    let mut stream = TcpStream::connect_timeout(&address, HEALTHCHECK_TIMEOUT).map_err(io)?;
    stream.set_read_timeout(Some(HEALTHCHECK_TIMEOUT)).map_err(io)?;
    let request = "GET /live HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    stream.write_all(request.as_bytes()).map_err(io)?;
    let mut status = [0; 12];
    stream.read_exact(&mut status).map_err(io)?;
    match &status {
        b"HTTP/1.1 200" => Ok(()),
        other => Err(String::from_utf8_lossy(other).into_owned()),
    }
}

async fn serve() -> Result<(), String> {
    let options = Options {
        config: var("CONFIG").unwrap_or_else(|| "config/live.toml".into()).into(),
        data_dir: var("DATA_DIR").unwrap_or_else(|| "data/live".into()).into(),
        listen: SocketAddr::from((Ipv4Addr::UNSPECIFIED, port()?)),
        token: var("API_TOKEN"),
        proxy: var("HTTPS_PROXY").or_else(|| var("https_proxy")),
        no_proxy: var("NO_PROXY").or_else(|| var("no_proxy")).unwrap_or_default(),
    };
    let signals = |kind| signal(kind).map_err(|e| e.to_string());
    let mut terminate = signals(SignalKind::terminate())?;
    let mut interrupt = signals(SignalKind::interrupt())?;
    let mut service = orpflow_live::start(options).await?;
    let outcome = tokio::select! {
        _ = terminate.recv() => Ok(()),
        _ = interrupt.recv() => Ok(()),
        () = service.failed() => Err("the engine thread stopped unexpectedly".to_string()),
    };
    info!("shutting down");
    service.stop().await.and(outcome)
}

fn main() -> ExitCode {
    let outcome = match std::env::args().nth(1).as_deref() {
        Some("healthcheck") => healthcheck(),
        Some(other) => Err(format!("unknown argument {other:?}; expected none or healthcheck")),
        None => {
            let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into());
            let ansi = std::io::stdout().is_terminal();
            tracing_subscriber::fmt().with_env_filter(filter).with_ansi(ansi).init();
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .map_err(|e| e.to_string())
                .and_then(|rt| {
                    let outcome = rt.block_on(serve());
                    // Do not wait for the queries of slow clients.
                    rt.shutdown_background();
                    outcome
                })
        }
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            error!("{e}");
            eprintln!("orpflow-live: {e}");
            ExitCode::FAILURE
        }
    }
}
