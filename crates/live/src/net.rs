//! Opening a WebSocket, directly or through an HTTP CONNECT proxy.

use base64::Engine as _;
use rustls::{ClientConfig, RootCertStore};
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::{Connector, MaybeTlsStream, WebSocketStream, client_async_tls_with_config};

pub type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

const MAX_PROXY_REPLY: usize = 8192;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proxy {
    pub host: String,
    pub port: u16,
    credentials: Option<String>,
}

impl Proxy {
    /// Parses `[http://][user:password@]host[:port]`.
    pub fn parse(url: &str) -> Result<Self, String> {
        let rest = match url.split_once("://") {
            Some(("http", rest)) => rest,
            Some((scheme, _)) => return Err(format!("unsupported proxy scheme {scheme}")),
            None => url,
        };
        let rest = rest.split('/').next().unwrap_or_default();
        let (credentials, address) = match rest.rsplit_once('@') {
            Some((c, a)) => (Some(c.to_string()), a),
            None => (None, rest),
        };
        let (host, port) = match address.rsplit_once(':') {
            Some((h, p)) => (h, p.parse().map_err(|_| "invalid proxy port".to_string())?),
            None => (address, 80),
        };
        if host.is_empty() {
            return Err("proxy without a host".into());
        }
        Ok(Self { host: host.to_string(), port, credentials })
    }

    async fn tunnel(&self, host: &str, port: u16) -> Result<TcpStream, String> {
        let io = |e: std::io::Error| format!("proxy {}:{}: {e}", self.host, self.port);
        let mut stream = TcpStream::connect((self.host.as_str(), self.port)).await.map_err(io)?;
        let mut request = format!("CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n");
        if let Some(c) = &self.credentials {
            let token = base64::engine::general_purpose::STANDARD.encode(c);
            request.push_str(&format!("Proxy-Authorization: Basic {token}\r\n"));
        }
        request.push_str("\r\n");
        stream.write_all(request.as_bytes()).await.map_err(io)?;
        // Byte by byte, so that nothing belonging to the tunnel is consumed.
        let mut reply = Vec::new();
        while !reply.ends_with(b"\r\n\r\n") {
            if reply.len() >= MAX_PROXY_REPLY {
                return Err("proxy reply too long".into());
            }
            reply.push(stream.read_u8().await.map_err(io)?);
        }
        let reply = String::from_utf8_lossy(&reply);
        let status = reply.lines().next().unwrap_or_default();
        if status.split_whitespace().nth(1) != Some("200") {
            return Err(format!("proxy refused CONNECT {host}:{port}: {status}"));
        }
        Ok(stream)
    }
}

/// Loopback and `NO_PROXY` hosts are reached directly.
pub fn bypasses_proxy(host: &str, no_proxy: &str) -> bool {
    if matches!(host, "localhost" | "127.0.0.1" | "::1" | "[::1]") {
        return true;
    }
    no_proxy.split(',').map(|p| p.trim().trim_start_matches("*.")).any(|p| {
        let p = p.trim_start_matches('.');
        !p.is_empty() && (p == "*" || host == p || host.ends_with(&format!(".{p}")))
    })
}

/// TLS with the system roots; `SSL_CERT_FILE` replaces them.
pub fn tls_config() -> Result<Arc<ClientConfig>, String> {
    let loaded = rustls_native_certs::load_native_certs();
    let mut roots = RootCertStore::empty();
    roots.add_parsable_certificates(loaded.certs);
    if roots.is_empty() {
        return Err(format!("no root certificates found: {:?}", loaded.errors));
    }
    // Deprecated for lacking post-quantum key exchange; chosen because it builds with a C
    // compiler alone and these streams are public data.
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| e.to_string())?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(config))
}

pub async fn connect(
    url: &str,
    proxy: Option<&Proxy>,
    tls: Arc<ClientConfig>,
) -> Result<Socket, String> {
    let request = url.into_client_request().map_err(|e| format!("{url}: {e}"))?;
    let uri = request.uri();
    let host = uri.host().ok_or_else(|| format!("{url}: no host"))?.to_string();
    let default_port = if uri.scheme_str() == Some("wss") { 443 } else { 80 };
    let port = uri.port_u16().unwrap_or(default_port);
    let stream = match proxy {
        Some(p) => p.tunnel(&host, port).await?,
        None => TcpStream::connect((host.as_str(), port)).await.map_err(|e| e.to_string())?,
    };
    stream.set_nodelay(true).map_err(|e| e.to_string())?;
    let connector = Some(Connector::Rustls(tls));
    let (socket, _) = client_async_tls_with_config(request, stream, None, connector)
        .await
        .map_err(|e| e.to_string())?;
    Ok(socket)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proxy_urls() {
        let p = Proxy::parse("http://127.0.0.1:37557").unwrap();
        assert_eq!((p.host.as_str(), p.port, p.credentials), ("127.0.0.1", 37557, None));
        let p = Proxy::parse("user:secret@proxy.local:8080/").unwrap();
        assert_eq!((p.host.as_str(), p.port), ("proxy.local", 8080));
        assert_eq!(p.credentials.as_deref(), Some("user:secret"));
        assert!(Proxy::parse("socks5://x:1").is_err());
        assert!(Proxy::parse("http://:1").is_err());
    }

    #[test]
    fn loopback_and_no_proxy_are_direct() {
        assert!(bypasses_proxy("127.0.0.1", ""));
        assert!(bypasses_proxy("a.internal", "localhost,.internal"));
        assert!(!bypasses_proxy("fstream.binance.com", "localhost,.internal,"));
    }
}
