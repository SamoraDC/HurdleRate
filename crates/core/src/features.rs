//! Streaming order-flow features, O(1) per event.
//!
//! All memory is exponential in *time*, not in number of ticks. A tick-count window means
//! something different in a quiet market and in a busy one, and quotes arrive anywhere from
//! one to several hundred times per second.
//!
//! Features are dimensionless: order flow is scaled by average displayed depth, trade flow
//! by average traded volume, price moves by volatility. That is what lets one set of
//! coefficients survive a change of regime. Every feature is odd under swapping bid and
//! ask, so a model without intercept treats buying and selling symmetrically.

use crate::types::{Event, Ms, Quote, Trade};

/// Memory lengths of the flow and momentum features, in seconds.
pub const TAU_S: [f64; 4] = [0.5, 2.0, 10.0, 60.0];
pub const N_FEATURES: usize = 13;
pub const FEATURE_NAMES: [&str; N_FEATURES] = [
    "queue_imb",
    "ofi_500ms",
    "ofi_2s",
    "ofi_10s",
    "ofi_60s",
    "flow_500ms",
    "flow_2s",
    "flow_10s",
    "flow_60s",
    "mom_500ms",
    "mom_2s",
    "mom_10s",
    "mom_60s",
];

/// Memory of the scale estimates (depth and volume), seconds.
const TAU_SCALE_S: f64 = 600.0;
/// Memory of the volatility estimate, seconds.
const TAU_VOL_S: f64 = 300.0;
/// Scales are not trusted before this much history.
pub const WARMUP_MS: Ms = 600_000;
/// Without quotes, or without trades, for longer than this, part of the market data is
/// missing and the engine restarts from cold. One stream can stop while the other goes on.
/// In the research sample the longest natural silence is 5 s for quotes and 31 s for trades.
const MAX_GAP_MS: Ms = 60_000;
/// Volatility floor, in ticks per square-root second.
const VOL_FLOOR_TICKS: f64 = 0.1;

#[derive(Clone, Copy, Debug)]
pub struct Snapshot {
    pub ts: Ms,
    pub x: [f64; N_FEATURES],
    pub quote: Quote,
    /// Volatility of the mid, basis points per square-root second.
    pub sigma_bps: f64,
}

#[derive(Clone, Debug)]
struct State {
    start: Ms,
    now: Ms,
    last_quote: Ms,
    last_trade: Ms,
    quote: Quote,
    ofi: [f64; TAU_S.len()],
    flow: [f64; TAU_S.len()],
    mid_ema: [f64; TAU_S.len()],
    depth: f64,
    volume: f64,
    var: f64,
    var_weight: f64,
    second_mid: f64,
}

#[derive(Clone, Debug, Default)]
pub struct FeatureEngine {
    state: Option<State>,
}

impl FeatureEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn on_event(&mut self, ts: Ms, event: &Event) {
        if !event.is_valid() {
            return;
        }
        match event {
            Event::Quote(q) => self.on_quote(ts, q),
            Event::Trade(t) => self.on_trade(ts, t),
        }
    }

    fn on_quote(&mut self, ts: Ms, q: &Quote) {
        self.receive(ts);
        let Some(s) = &mut self.state else {
            self.state = Some(State::cold(ts, *q));
            return;
        };
        let e = order_flow(&s.quote, q) as f64;
        for v in &mut s.ofi {
            *v += e;
        }
        s.quote = *q;
        s.last_quote = s.last_quote.max(ts);
    }

    fn on_trade(&mut self, ts: Ms, t: &Trade) {
        self.receive(ts);
        if let Some(s) = &mut self.state {
            let signed = (t.aggressor.sign() * t.qty) as f64;
            for v in &mut s.flow {
                *v += signed;
            }
            s.volume += t.qty as f64;
            s.last_trade = s.last_trade.max(ts);
        }
    }

    /// Something arrived. Silence is measured between arrivals and not from `now`, so that
    /// sampling the features in between cannot hide a hole in the data.
    fn receive(&mut self, ts: Ms) {
        if self.state.as_ref().is_some_and(|s| s.has_hole(ts)) {
            self.state = None;
        }
        self.advance(ts);
    }

    /// Let time pass with no new information.
    pub fn advance(&mut self, ts: Ms) {
        if let Some(s) = &mut self.state
            && ts > s.now
        {
            s.decay_to(ts);
        }
    }

    /// Forget everything, e.g. after a reconnect that may have missed events.
    pub fn reset(&mut self) {
        self.state = None;
    }

    pub fn is_warm(&self) -> bool {
        self.state.as_ref().is_some_and(|s| s.now - s.start >= WARMUP_MS && !s.has_hole(s.now))
    }

    /// Current features, or `None` until the scale estimates are warm.
    pub fn snapshot(&self) -> Option<Snapshot> {
        let s = self.state.as_ref().filter(|_| self.is_warm())?;
        let mid = s.quote.mid();
        let bps = 1e4 / mid;
        let sigma_ticks = (s.var / s.var_weight).sqrt().max(VOL_FLOOR_TICKS);
        let age_s = (s.now - s.start) as f64 / 1e3;
        let coverage = 1.0 - (-age_s / TAU_SCALE_S).exp();
        let volume_rate = (s.volume / (TAU_SCALE_S * coverage)).max(f64::MIN_POSITIVE);

        let mut x = [0.0; N_FEATURES];
        let (bq, aq) = (s.quote.bid_qty as f64, s.quote.ask_qty as f64);
        x[0] = (bq - aq) / (bq + aq);
        let k = TAU_S.len();
        for (i, tau) in TAU_S.iter().enumerate() {
            x[1 + i] = s.ofi[i] / s.depth;
            x[1 + k + i] = s.flow[i] / (volume_rate * tau);
            x[1 + 2 * k + i] = (mid - s.mid_ema[i]) / (sigma_ticks * tau.sqrt());
        }
        Some(Snapshot { ts: s.now, x, quote: s.quote, sigma_bps: sigma_ticks * bps })
    }
}

impl State {
    fn cold(ts: Ms, q: Quote) -> Self {
        Self {
            start: ts,
            now: ts,
            last_quote: ts,
            last_trade: ts,
            quote: q,
            ofi: [0.0; TAU_S.len()],
            flow: [0.0; TAU_S.len()],
            mid_ema: [q.mid(); TAU_S.len()],
            depth: depth(&q),
            volume: 0.0,
            var: 0.0,
            var_weight: 0.0,
            second_mid: q.mid(),
        }
    }

    fn has_hole(&self, ts: Ms) -> bool {
        ts - self.last_quote.min(self.last_trade) > MAX_GAP_MS
    }

    fn decay_to(&mut self, ts: Ms) {
        let dt = (ts - self.now) as f64 / 1e3;
        let mid = self.quote.mid();
        for (i, tau) in TAU_S.iter().enumerate() {
            let d = (-dt / tau).exp();
            self.ofi[i] *= d;
            self.flow[i] *= d;
            self.mid_ema[i] = mid + (self.mid_ema[i] - mid) * d;
        }
        let d = (-dt / TAU_SCALE_S).exp();
        let shown = depth(&self.quote);
        self.depth = shown + (self.depth - shown) * d;
        self.volume *= d;

        // Volatility from one-second mid changes: sampling on a clock rather than on every
        // tick keeps bid-ask flicker out of the estimate. The mid was constant since the
        // previous event, so only the first second boundary crossed can carry a move.
        let seconds = ts.div_euclid(1000) - self.now.div_euclid(1000);
        if seconds > 0 {
            let d = (-1.0 / TAU_VOL_S).exp();
            let r = mid - self.second_mid;
            self.var = self.var * d + r * r * (1.0 - d);
            self.var_weight = self.var_weight * d + (1.0 - d);
            let rest = d.powi((seconds - 1) as i32);
            self.var *= rest;
            self.var_weight = 1.0 - (1.0 - self.var_weight) * rest;
            self.second_mid = mid;
        }
        self.now = ts;
    }
}

fn depth(q: &Quote) -> f64 {
    0.5 * (q.bid_qty + q.ask_qty) as f64
}

/// Order-flow imbalance between two consecutive quotes (Cont, Kukanov and Stoikov, 2014):
/// size added at or above the old bid minus size removed from it, and the mirror image on
/// the ask. Positive values are net buying interest.
pub fn order_flow(old: &Quote, new: &Quote) -> i64 {
    let mut e = 0;
    if new.bid_px >= old.bid_px {
        e += new.bid_qty;
    }
    if new.bid_px <= old.bid_px {
        e -= old.bid_qty;
    }
    if new.ask_px <= old.ask_px {
        e -= new.ask_qty;
    }
    if new.ask_px >= old.ask_px {
        e += old.ask_qty;
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Side;
    use proptest::prelude::*;

    const SOLD: Trade = Trade { px: 1000, qty: 1, aggressor: Side::Sell };

    fn q(bid_px: i64, bid_qty: i64, ask_px: i64, ask_qty: i64) -> Quote {
        Quote { bid_px, bid_qty, ask_px, ask_qty }
    }

    #[test]
    fn order_flow_matches_the_definition() {
        let old = q(100, 10, 101, 20);
        assert_eq!(order_flow(&old, &q(100, 15, 101, 20)), 5); // bid grew
        assert_eq!(order_flow(&old, &q(100, 10, 101, 5)), 15); // ask shrank
        assert_eq!(order_flow(&old, &q(101, 7, 102, 9)), 7 + 20); // both prices up
        assert_eq!(order_flow(&old, &q(99, 7, 100, 9)), -10 - 9); // both prices down
        assert_eq!(order_flow(&old, &old), 0);
    }

    fn warm(events: impl Fn(&mut FeatureEngine)) -> Snapshot {
        let mut f = FeatureEngine::new();
        f.on_quote(0, &q(1000, 10, 1001, 10));
        for s in 1..=600 {
            let up = s % 2;
            f.on_quote(s * 1000, &q(1000 + up, 10, 1001 + up, 10));
            f.on_trade(s * 1000, &Trade { px: 1001, qty: 3, aggressor: Side::Buy });
            f.on_trade(s * 1000, &Trade { px: 1000, qty: 3, aggressor: Side::Sell });
        }
        events(&mut f);
        f.snapshot().expect("warm")
    }

    #[test]
    fn silent_until_warm_and_after_a_gap() {
        let mut f = FeatureEngine::new();
        f.on_quote(0, &q(1000, 10, 1001, 10));
        assert!(f.snapshot().is_none());
        for t in 1..=600 {
            f.on_quote(t * 1000, &q(1000, 10, 1001, 10));
            f.on_trade(t * 1000, &SOLD);
        }
        assert!(f.snapshot().is_some());
        f.on_quote(600_000 + MAX_GAP_MS + 1, &q(1000, 10, 1001, 10));
        assert!(f.snapshot().is_none(), "must restart cold after a long silence");
    }

    #[test]
    fn one_stream_alone_is_not_enough() {
        for quotes_stop in [false, true] {
            let mut f = FeatureEngine::new();
            let mut warm_at = vec![];
            for t in 0..=2000 {
                if t <= 700 || !quotes_stop {
                    f.on_quote(t * 1000, &q(1000, 10, 1001, 10));
                }
                if t <= 700 || quotes_stop {
                    f.on_trade(t * 1000, &SOLD);
                }
                if f.is_warm() {
                    warm_at.push(t);
                }
            }
            assert_eq!((warm_at[0], *warm_at.last().unwrap()), (600, 760), "{quotes_stop}");
        }
    }

    #[test]
    fn volatility_is_measured_per_second() {
        // The mid moves by exactly one tick every second (none in the first one).
        let s = warm(|_| {});
        let ticks = s.sigma_bps * s.quote.mid() / 1e4;
        assert!((ticks - 1.0).abs() < 1e-3, "{ticks}");
    }

    #[test]
    fn buying_pushes_every_flow_feature_up() {
        let base = warm(|f| f.advance(600_100));
        let s = warm(|f| {
            f.on_trade(600_100, &Trade { px: 1001, qty: 50, aggressor: Side::Buy });
            f.on_quote(600_100, &q(1000, 40, 1001, 2));
        });
        for (name, (a, b)) in FEATURE_NAMES.iter().zip(s.x.iter().zip(&base.x)).take(9) {
            assert!(a > b, "{name}");
        }
    }

    proptest! {
        /// Mirroring the market (swap bid and ask around a pivot) must flip the sign of
        /// every feature, otherwise the model would have a built-in directional bias.
        #[test]
        fn features_are_odd_under_mirroring(
            path in prop::collection::vec((-2i64..=2, 1i64..100, 1i64..100, 1i64..4, 1i64..50, any::<bool>(), 1i64..1500), 700..900)
        ) {
            let pivot = 200_000;
            let (mut a, mut b) = (FeatureEngine::new(), FeatureEngine::new());
            let (mut ts, mut bid) = (0, 100_000);
            for (step, bq, aq, spread, tq, buy, dt) in path {
                ts += dt;
                bid += step;
                a.on_quote(ts, &q(bid, bq, bid + spread, aq));
                b.on_quote(ts, &q(pivot - bid - spread, aq, pivot - bid, bq));
                let side = if buy { Side::Buy } else { Side::Sell };
                a.on_trade(ts, &Trade { px: bid, qty: tq, aggressor: side });
                b.on_trade(ts, &Trade { px: pivot - bid, qty: tq, aggressor: side.opposite() });
            }
            if let (Some(x), Some(y)) = (a.snapshot(), b.snapshot()) {
                for (name, (a, b)) in FEATURE_NAMES.iter().zip(x.x.iter().zip(&y.x)) {
                    prop_assert!((a + b).abs() < 1e-6, "{name}: {a} vs {b}");
                }
            }
        }

        /// Sampling in between events must not change what comes later.
        #[test]
        fn sampling_does_not_perturb_the_state(cuts in prop::collection::vec(1i64..1000, 0..30)) {
            let (mut a, mut b) = (FeatureEngine::new(), FeatureEngine::new());
            for f in [&mut a, &mut b] {
                f.on_quote(0, &q(1000, 10, 1001, 12));
                for t in 1..=610 {
                    f.on_quote(t * 1000, &q(1000 + t % 3, 10 + t % 7, 1002 + t % 3, 12));
                    f.on_trade(t * 1000, &SOLD);
                }
            }
            let mut cuts = cuts; cuts.sort_unstable();
            for c in cuts { b.advance(610_000 + c); }
            a.advance(611_000); b.advance(611_000);
            let (x, y) = (a.snapshot().unwrap(), b.snapshot().unwrap());
            for (a, b) in x.x.iter().zip(&y.x) { prop_assert!((a - b).abs() < 1e-9); }
            prop_assert!((x.sigma_bps - y.sigma_bps).abs() < 1e-9);
        }
    }
}
