//! Scores forecasts against what the market then did.
//!
//! Running moments only, so the live service can report the information coefficient it is
//! actually achieving next to the one measured in research.

use crate::types::Ms;
use serde::Serialize;
use std::collections::VecDeque;

/// One forecast is scored per second; more would only add near-duplicates.
const EVERY_MS: Ms = 1000;

#[derive(Clone, Copy, Debug)]
struct Pending {
    ts: Ms,
    forecast: f64,
    start_mid: Option<f64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Score {
    pub n: u64,
    /// Correlation between forecast and realized move.
    pub ic: Option<f64>,
    /// Realized move per unit of forecast: 1 is calibrated, 0 is no information.
    pub slope: Option<f64>,
}

#[derive(Debug)]
pub struct ForecastMonitor {
    delay_ms: Ms,
    horizon_ms: Ms,
    next: Ms,
    pending: VecDeque<Pending>,
    n: f64,
    mean: [f64; 2],
    /// Centered sums: forecast^2, realized^2, forecast * realized.
    m2: [f64; 3],
}

impl ForecastMonitor {
    /// `delay_ms` is the time before a decision could act: moves inside it do not count.
    pub fn new(delay_ms: Ms, horizon_ms: Ms) -> Self {
        Self {
            delay_ms,
            horizon_ms,
            next: Ms::MIN,
            pending: VecDeque::new(),
            n: 0.0,
            mean: [0.0; 2],
            m2: [0.0; 3],
        }
    }

    pub fn update(&mut self, ts: Ms, mid: f64, forecast: Option<f64>) {
        for p in &mut self.pending {
            if ts >= p.ts + self.delay_ms {
                p.start_mid.get_or_insert(mid);
            }
        }
        while let Some(&p) = self.pending.front() {
            if ts < p.ts + self.delay_ms + self.horizon_ms {
                break;
            }
            self.pending.pop_front();
            if let Some(start) = p.start_mid {
                self.record(p.forecast, (mid / start - 1.0) * 1e4);
            }
        }
        if let Some(forecast) = forecast
            && ts >= self.next
        {
            self.next = ts + EVERY_MS;
            self.pending.push_back(Pending { ts, forecast, start_mid: None });
        }
    }

    /// Drop unscored forecasts, e.g. after a gap in the data.
    pub fn reset(&mut self) {
        self.pending.clear();
    }

    fn record(&mut self, f: f64, r: f64) {
        self.n += 1.0;
        let before = [f - self.mean[0], r - self.mean[1]];
        self.mean[0] += before[0] / self.n;
        self.mean[1] += before[1] / self.n;
        self.m2[0] += before[0] * (f - self.mean[0]);
        self.m2[1] += before[1] * (r - self.mean[1]);
        self.m2[2] += before[0] * (r - self.mean[1]);
    }

    pub fn score(&self) -> Score {
        let [ff, rr, fr] = self.m2;
        let defined = ff > 0.0 && rr > 0.0;
        Score {
            n: self.n as u64,
            ic: defined.then(|| fr / (ff * rr).sqrt()),
            slope: defined.then(|| fr / ff),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_perfect_forecast_scores_one() {
        let mut m = ForecastMonitor::new(100, 1000);
        let mid = |t: Ms| 100.0 + ((t / 100) as f64 * 0.7).sin();
        for t in (0..60_000).step_by(100) {
            let f = (mid(t + 1100) / mid(t + 100) - 1.0) * 1e4;
            m.update(t, mid(t), Some(f));
        }
        let s = m.score();
        assert_eq!(s.n, 59, "one per second, minus the ones still pending");
        assert!((s.ic.unwrap() - 1.0).abs() < 1e-9);
        assert!((s.slope.unwrap() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn moves_before_we_could_act_do_not_count() {
        let mut m = ForecastMonitor::new(100, 1000);
        // All of the move happens within the delay; nothing after it.
        for k in 0..20 {
            let up = f64::from(k % 2 == 0);
            m.update(k * 1200, 100.0, Some(2.0 * up - 1.0));
            m.update(k * 1200 + 100, 100.0 + up, None);
            m.update(k * 1200 + 1100, 100.0 + up, None);
        }
        assert_eq!(m.score(), Score { n: 20, ic: None, slope: None });
    }
}
