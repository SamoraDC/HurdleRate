//! Shabbat trading pause.
//!
//! Trading stops before sunset on Friday and resumes after sunset on Saturday at the
//! configured location. Positions are closed during a short wind-down *before* the pause, so
//! that no order of any kind has to be sent while it lasts.

use crate::types::Ms;
use serde::{Deserialize, Serialize};

const DAY_MS: Ms = 86_400_000;
const MINUTE_MS: Ms = 60_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Session {
    Open,
    /// No new risk; existing positions are being closed.
    WindDown,
    /// Nothing is sent to the exchange.
    Closed,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shabbat {
    pub latitude: f64,
    pub longitude: f64,
    /// Pause this many minutes before sunset on Friday.
    pub start_before_min: i64,
    /// Resume this many minutes after sunset on Saturday.
    pub end_after_min: i64,
    /// Length of the wind-down that precedes the pause.
    pub wind_down_min: i64,
}

impl Shabbat {
    /// Near the poles the sun does not set every day and the pause would silently never
    /// start, so such locations are refused.
    pub fn check(&self) -> Result<(), String> {
        // Without a wind-down there would be no time to close positions before the pause.
        let minutes = 0..=720;
        let ok = self.latitude.abs() <= 65.0
            && self.longitude.abs() <= 180.0
            && minutes.contains(&self.start_before_min)
            && minutes.contains(&self.end_after_min)
            && (1..=720).contains(&self.wind_down_min);
        if ok { Ok(()) } else { Err("the Shabbat location or offsets are out of range".into()) }
    }
    /// Session at `ts` and the time until which it is guaranteed to stay the same.
    pub fn session(&self, ts: Ms) -> (Session, Ms) {
        let today = ts.div_euclid(DAY_MS);
        // Sunset can fall on the next UTC date west of Greenwich, hence the margin.
        for friday in (today - 2..=today + 1).filter(|d| (d + 4).rem_euclid(7) == 5) {
            let (Some(fri), Some(sat)) = (
                sunset(friday, self.latitude, self.longitude),
                sunset(friday + 1, self.latitude, self.longitude),
            ) else {
                continue;
            };
            let start = fri - self.start_before_min * MINUTE_MS;
            let end = sat + self.end_after_min * MINUTE_MS;
            let wind_down = start - self.wind_down_min * MINUTE_MS;
            if ts < wind_down {
                return (Session::Open, wind_down.min(ts + DAY_MS));
            }
            if ts < start {
                return (Session::WindDown, start);
            }
            if ts < end {
                return (Session::Closed, end);
            }
        }
        (Session::Open, (today + 1) * DAY_MS)
    }
}

/// Sunset on a civil date (days since the Unix epoch), NOAA solar position algorithm.
/// Accurate to about a minute outside the polar circles; `None` if the sun does not set.
pub fn sunset(day: i64, latitude: f64, longitude: f64) -> Option<Ms> {
    let mut minutes = 1080.0 - 4.0 * longitude;
    for _ in 0..2 {
        let julian_day = 2_440_587.5 + day as f64 + minutes / 1440.0;
        let (declination, equation_of_time) = solar(julian_day);
        let lat = latitude.to_radians();
        // 90.833 degrees: refraction and the apparent radius of the sun.
        let cos_ha = 90.833_f64.to_radians().cos() / (lat.cos() * declination.cos())
            - lat.tan() * declination.tan();
        if !(-1.0..=1.0).contains(&cos_ha) {
            return None;
        }
        minutes = 720.0 - 4.0 * longitude - equation_of_time + 4.0 * cos_ha.acos().to_degrees();
    }
    Some(day * DAY_MS + (minutes * MINUTE_MS as f64).round() as Ms)
}

/// Solar declination (radians) and equation of time (minutes).
fn solar(julian_day: f64) -> (f64, f64) {
    let t = (julian_day - 2_451_545.0) / 36_525.0;
    let mean_long = (280.46646 + t * (36000.76983 + 0.0003032 * t)).to_radians();
    let anomaly = (357.52911 + t * (35999.05029 - 0.0001537 * t)).to_radians();
    let ecc = 0.016708634 - t * (0.000042037 + 0.0000001267 * t);
    let center = anomaly.sin() * (1.914602 - t * (0.004817 + 0.000014 * t))
        + (2.0 * anomaly).sin() * (0.019993 - 0.000101 * t)
        + (3.0 * anomaly).sin() * 0.000289;
    let node = (125.04 - 1934.136 * t).to_radians();
    let apparent_long = mean_long + (center - 0.00569 - 0.00478 * node.sin()).to_radians();
    let seconds = 21.448 - t * (46.815 + t * (0.00059 - t * 0.001813));
    let obliquity = (23.0 + (26.0 + seconds / 60.0) / 60.0 + 0.00256 * node.cos()).to_radians();
    let declination = (obliquity.sin() * apparent_long.sin()).asin();
    let y = (obliquity / 2.0).tan().powi(2);
    let equation = y * (2.0 * mean_long).sin() - 2.0 * ecc * anomaly.sin()
        + 4.0 * ecc * y * anomaly.sin() * (2.0 * mean_long).cos()
        - 0.5 * y * y * (4.0 * mean_long).sin()
        - 1.25 * ecc * ecc * (2.0 * anomaly).sin();
    (declination, 4.0 * equation.to_degrees())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAO_PAULO: Shabbat = Shabbat {
        latitude: -23.5505,
        longitude: -46.6333,
        start_before_min: 18,
        end_after_min: 0,
        wind_down_min: 10,
    };

    /// UTC milliseconds from a date given as days since the epoch plus hours and minutes.
    fn utc(day: i64, h: i64, m: i64) -> Ms {
        day * DAY_MS + (h * 60 + m) * MINUTE_MS
    }
    const FRI_2025_12_12: i64 = 20_434;

    #[test]
    fn sunset_agrees_with_reference_values() {
        // Generated with the Python `astral` 3.2 library, minutes after UTC midnight.
        for (day, lat, lon, expected) in include!("../tests/sunset_reference.in") {
            let got = (sunset(day, lat, lon).unwrap() - day * DAY_MS) as f64 / 60_000.0;
            assert!((got - expected).abs() < 1.0, "{day} {lat} {lon}: {got} vs {expected}");
        }
    }

    #[test]
    fn no_sunset_in_the_polar_summer() {
        assert_eq!(sunset(20_625, 78.2, 15.6), None);
    }

    /// The legacy scheduler paused on Friday evening but resumed at midnight, and so traded
    /// through most of Shabbat.
    #[test]
    fn stays_closed_through_saturday() {
        let s = |t| SAO_PAULO.session(t).0;
        assert_eq!(s(utc(FRI_2025_12_12, 18, 0)), Session::Open);
        assert_eq!(s(utc(FRI_2025_12_12, 21, 20)), Session::WindDown);
        assert_eq!(s(utc(FRI_2025_12_12, 21, 45)), Session::Closed);
        for hour in 3..21 {
            assert_eq!(s(utc(FRI_2025_12_12 + 1, hour, 1)), Session::Closed, "{hour}h UTC");
        }
        assert_eq!(s(utc(FRI_2025_12_12 + 1, 21, 55)), Session::Open);
        assert_eq!(s(utc(FRI_2025_12_12 + 3, 21, 55)), Session::Open);
    }

    #[test]
    fn every_week_of_a_year_has_one_pause_of_about_a_day() {
        let (mut t, end) = (utc(FRI_2025_12_12, 0, 0), utc(FRI_2025_12_12 + 364, 0, 0));
        let (mut pauses, mut closed) = (0, 0);
        let mut last = Session::Open;
        while t < end {
            let (now, until) = SAO_PAULO.session(t);
            assert!(until > t);
            assert_eq!(SAO_PAULO.session(until - 1).0, now, "session changed early");
            if now == Session::Closed {
                closed += until - t;
                pauses += i32::from(last != Session::Closed);
            }
            (last, t) = (now, until);
        }
        assert_eq!(pauses, 52);
        let hours = closed as f64 / 52.0 / 3.6e6;
        assert!((24.1..24.5).contains(&hours), "{hours}");
    }
}
