//! Counters shared between the feeds, the engine thread and the API. Atomics only.

use std::fmt::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Seconds from receiving a message until the engine thread is done with it.
const DELAY_BOUNDS: &[f64] = &[
    1e-6, 2e-6, 3e-6, 5e-6, 7e-6, 1e-5, 1.5e-5, 2e-5, 3e-5, 5e-5, 7e-5, 1e-4, 1.5e-4, 2e-4, 3e-4,
    5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 5e-2, 0.1,
];
/// Exchange time to local receive time, seconds. Includes the clock offset between the two.
const LAG_BOUNDS: &[f64] =
    &[0.0, 0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0];

#[derive(Debug)]
pub struct Histogram {
    bounds: &'static [f64],
    buckets: Vec<AtomicU64>,
    /// Sum of the observations as `f64` bits; each histogram has a single writer.
    sum: AtomicU64,
}

impl Histogram {
    fn new(bounds: &'static [f64]) -> Self {
        let buckets = (0..=bounds.len()).map(|_| AtomicU64::new(0)).collect();
        Self { bounds, buckets, sum: AtomicU64::new(0f64.to_bits()) }
    }

    pub fn observe(&self, value: f64) {
        let i = self.bounds.partition_point(|b| *b < value);
        self.buckets[i].fetch_add(1, Relaxed);
        let sum = f64::from_bits(self.sum.load(Relaxed)) + value;
        self.sum.store(sum.to_bits(), Relaxed);
    }

    fn render(&self, out: &mut String, name: &str, labels: &str) {
        let sep = if labels.is_empty() { "" } else { "," };
        let mut count = 0;
        for (i, bucket) in self.buckets.iter().enumerate() {
            count += bucket.load(Relaxed);
            let le = self.bounds.get(i).map_or("+Inf".to_string(), |b| b.to_string());
            let _ = writeln!(out, "{name}_bucket{{{labels}{sep}le=\"{le}\"}} {count}");
        }
        let braces = if labels.is_empty() { String::new() } else { format!("{{{labels}}}") };
        let _ = writeln!(out, "{name}_sum{braces} {}", f64::from_bits(self.sum.load(Relaxed)));
        let _ = writeln!(out, "{name}_count{braces} {count}");
    }
}

#[derive(Debug)]
pub struct FeedStats {
    pub name: &'static str,
    pub connected: AtomicBool,
    started: Instant,
    /// Times are milliseconds after `started` plus one; zero means not yet.
    last_message: AtomicU64,
    /// Last event of each symbol that the engine could use.
    symbols: Vec<(String, AtomicU64)>,
    pub events: AtomicU64,
    pub reconnects: AtomicU64,
    pub connect_failures: AtomicU64,
    pub off_grid: AtomicU64,
    pub malformed: AtomicU64,
    pub hidden: AtomicU64,
    pub dropped: AtomicU64,
    pub lag: Histogram,
}

impl FeedStats {
    pub fn new(name: &'static str, started: Instant, symbols: &[String]) -> Self {
        Self {
            name,
            connected: AtomicBool::new(false),
            started,
            last_message: AtomicU64::new(0),
            symbols: symbols.iter().map(|s| (s.clone(), AtomicU64::new(0))).collect(),
            events: AtomicU64::new(0),
            reconnects: AtomicU64::new(0),
            connect_failures: AtomicU64::new(0),
            off_grid: AtomicU64::new(0),
            malformed: AtomicU64::new(0),
            hidden: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            lag: Histogram::new(LAG_BOUNDS),
        }
    }

    fn now(&self) -> u64 {
        self.started.elapsed().as_millis() as u64 + 1
    }

    fn age(&self, time: &AtomicU64) -> Option<u64> {
        let at = time.load(Relaxed);
        (at > 0).then(|| self.now().saturating_sub(at))
    }

    /// The connection delivers something.
    pub fn touch(&self) {
        self.last_message.store(self.now(), Relaxed);
    }

    /// It delivers something usable about this symbol.
    pub fn touch_symbol(&self, symbol: usize) {
        self.symbols[symbol].1.store(self.now(), Relaxed);
    }

    pub fn last_message_age_ms(&self) -> Option<u64> {
        self.age(&self.last_message)
    }

    pub fn symbol_ages_ms(&self) -> impl Iterator<Item = (&str, Option<u64>)> {
        self.symbols.iter().map(|(name, at)| (name.as_str(), self.age(at)))
    }
}

#[derive(Debug)]
pub struct EngineStats {
    /// How far the engine thread lags behind the feeds, not counting the reordering wait.
    pub delay: Histogram,
    pub gaps: AtomicU64,
    /// Events dropped because they came too late to be put back in order.
    pub late_events: AtomicU64,
    pub db_errors: AtomicU64,
    /// The last database write failed and is being repeated.
    pub db_failing: AtomicBool,
    /// The service is shutting down, so nothing may be repeated for ever.
    pub stopping: AtomicBool,
}

impl Default for EngineStats {
    fn default() -> Self {
        Self {
            delay: Histogram::new(DELAY_BOUNDS),
            gaps: AtomicU64::new(0),
            late_events: AtomicU64::new(0),
            db_errors: AtomicU64::new(0),
            db_failing: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
        }
    }
}

fn header(out: &mut String, name: &str, kind: &str) {
    let _ = writeln!(out, "# TYPE {name} {kind}");
}

/// Process-wide series in the Prometheus text format.
pub fn render(out: &mut String, feeds: &[std::sync::Arc<FeedStats>], engine: &EngineStats) {
    type Read = fn(&FeedStats) -> Option<f64>;
    let series: [(&str, &str, Read); 9] = [
        ("orpflow_feed_events_total", "counter", |f| Some(f.events.load(Relaxed) as f64)),
        ("orpflow_feed_reconnects_total", "counter", |f| Some(f.reconnects.load(Relaxed) as f64)),
        ("orpflow_feed_connect_failures_total", "counter", |f| {
            Some(f.connect_failures.load(Relaxed) as f64)
        }),
        ("orpflow_feed_off_grid_total", "counter", |f| Some(f.off_grid.load(Relaxed) as f64)),
        ("orpflow_feed_malformed_total", "counter", |f| Some(f.malformed.load(Relaxed) as f64)),
        ("orpflow_feed_hidden_trades_total", "counter", |f| Some(f.hidden.load(Relaxed) as f64)),
        ("orpflow_feed_dropped_total", "counter", |f| Some(f.dropped.load(Relaxed) as f64)),
        ("orpflow_feed_connected", "gauge", |f| Some(f64::from(f.connected.load(Relaxed)))),
        ("orpflow_feed_seconds_since_last_message", "gauge", |f| {
            f.last_message_age_ms().map(|ms| ms as f64 / 1e3)
        }),
    ];
    for (name, kind, read) in series {
        header(out, name, kind);
        for f in feeds {
            if let Some(v) = read(f) {
                let _ = writeln!(out, "{name}{{feed=\"{}\"}} {v}", f.name);
            }
        }
    }
    header(out, "orpflow_symbol_seconds_since_last_event", "gauge");
    for f in feeds {
        for (symbol, age) in f.symbol_ages_ms() {
            let Some(ms) = age else { continue };
            let labels = format!("feed=\"{}\",symbol=\"{symbol}\"", f.name);
            let seconds = ms as f64 / 1e3;
            let _ = writeln!(out, "orpflow_symbol_seconds_since_last_event{{{labels}}} {seconds}");
        }
    }
    header(out, "orpflow_exchange_lag_seconds", "histogram");
    for f in feeds {
        f.lag.render(out, "orpflow_exchange_lag_seconds", &format!("feed=\"{}\"", f.name));
    }
    header(out, "orpflow_engine_delay_seconds", "histogram");
    engine.delay.render(out, "orpflow_engine_delay_seconds", "");
    for (name, value) in [
        ("orpflow_data_gaps_total", &engine.gaps),
        ("orpflow_late_events_total", &engine.late_events),
        ("orpflow_db_errors_total", &engine.db_errors),
    ] {
        header(out, name, "counter");
        let _ = writeln!(out, "{name} {}", value.load(Relaxed));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_are_cumulative() {
        let h = Histogram::new(&[1.0, 2.0]);
        for v in [0.5, 1.0, 1.5, 9.0] {
            h.observe(v);
        }
        let mut out = String::new();
        h.render(&mut out, "x", "");
        assert_eq!(
            out,
            "x_bucket{le=\"1\"} 2\nx_bucket{le=\"2\"} 3\nx_bucket{le=\"+Inf\"} 4\nx_sum 12\nx_count 4\n"
        );
    }
}
