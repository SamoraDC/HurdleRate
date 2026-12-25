//! `config/live.toml`, plus the instrument sizes and models next to it.

use crate::wire::{Grid, parse_nano};
use orpflow_core::alpha::AlphaModel;
use orpflow_core::calendar::Shabbat;
use orpflow_core::engine::{Engine, EngineConfig};
use orpflow_core::exchange::QueueModel;
use orpflow_core::ledger::Fees;
use orpflow_core::risk::RiskLimits;
use orpflow_core::strategy::{Executor, Strategy};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub symbols: Vec<String>,
    pub initial_equity_usd: f64,
    pub order_usd: f64,
    pub window_s: i64,
    pub latency_ms: i64,
    pub decision_ms: i64,
    pub fees: Fees,
    pub risk: Risk,
    pub feeds: Feeds,
    pub shabbat: Option<Shabbat>,
    pub strategies: Vec<StrategyConfig>,
}

/// Risk limits with sizes in USD; the engine wants them in lots.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Risk {
    pub max_position_usd: f64,
    pub max_order_usd: f64,
    pub price_band_bps: f64,
    pub max_orders_per_sec: f64,
    pub max_drawdown: f64,
    pub max_quote_age_ms: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Feeds {
    pub public_url: String,
    pub market_url: String,
    pub stale_after_ms: u64,
    pub symbol_stale_after_ms: u64,
    pub reorder_ms: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StrategyConfig {
    pub name: String,
    pub passive: bool,
    pub cross_bps: Option<f64>,
    pub pull_bps: Option<f64>,
}

#[derive(Deserialize)]
struct Sizes {
    tick: String,
    lot: String,
}

/// Everything read at start.
#[derive(Debug)]
pub struct Setup {
    pub config: Config,
    /// One per configured symbol, in the same order.
    pub grids: Vec<Grid>,
    pub models: Vec<AlphaModel>,
}

fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn from_toml<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    toml::from_str(&read(path)?).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn load(path: &Path) -> Result<Setup, String> {
    let config: Config = from_toml(path)?;
    config.check()?;
    let dir = path.parent().unwrap_or(Path::new("."));
    let instruments: HashMap<String, Sizes> = from_toml(&dir.join("instruments.toml"))?;
    let mut grids = Vec::new();
    let mut models = Vec::new();
    for symbol in &config.symbols {
        let sizes = instruments
            .get(symbol)
            .ok_or_else(|| format!("{symbol}: not listed in instruments.toml"))?;
        let size = |s: &str| {
            parse_nano(s)
                .ok()
                .filter(|n| *n > 0)
                .ok_or_else(|| format!("{symbol}: invalid tick or lot size {s:?}"))
        };
        grids.push(Grid {
            symbol: symbol.clone(),
            tick_nano: size(&sizes.tick)?,
            lot_nano: size(&sizes.lot)?,
        });
        let file = dir.join("alpha").join(format!("{symbol}.json"));
        let model: AlphaModel =
            serde_json::from_str(&read(&file)?).map_err(|e| format!("{}: {e}", file.display()))?;
        model.compile().map_err(|e| format!("{}: {e}", file.display()))?;
        if model.symbol != *symbol {
            return Err(format!("{}: model is for {}", file.display(), model.symbol));
        }
        models.push(model);
    }
    let setup = Setup { config, grids, models };
    // The engines are created at the first quote. Whatever they would refuse has to come
    // out now, at a made-up price.
    for symbol in 0..setup.config.symbols.len() {
        for strategy in 0..setup.config.strategies.len() {
            Engine::new(&setup.engine(symbol, strategy, 1000.0))?;
        }
    }
    Ok(setup)
}

impl Config {
    fn check(&self) -> Result<(), String> {
        let unique = |names: Vec<&String>| {
            names.len() == names.iter().collect::<HashSet<_>>().len()
                && names.iter().all(|n| !n.is_empty() && !n.contains('/'))
        };
        if self.symbols.is_empty() || !unique(self.symbols.iter().collect()) {
            return Err("symbols must be distinct and not empty".into());
        }
        if self.strategies.is_empty() || !unique(self.strategies.iter().map(|s| &s.name).collect())
        {
            return Err("strategy names must be distinct, not empty and without '/'".into());
        }
        let r = &self.risk;
        let positive = [
            self.initial_equity_usd,
            self.order_usd,
            r.max_position_usd,
            r.max_order_usd,
            r.price_band_bps,
            r.max_orders_per_sec,
            r.max_drawdown,
        ];
        if !positive.iter().all(|v| v.is_finite() && *v > 0.0)
            || self.feeds.stale_after_ms == 0
            || self.feeds.symbol_stale_after_ms == 0
            || !(0..=60_000).contains(&self.feeds.reorder_ms)
        {
            return Err("sizes, limits and intervals must be positive".into());
        }
        if self.order_usd > r.max_position_usd || self.order_usd > r.max_order_usd {
            return Err("order_usd exceeds the risk limits".into());
        }
        Ok(())
    }
}

impl Setup {
    /// Symbol, strategy and name of every book.
    pub fn books(&self) -> Vec<(usize, usize, String)> {
        let strategies = self.config.strategies.iter().enumerate();
        let one = |i: usize, symbol: &String| {
            let name = |(j, s): (usize, &StrategyConfig)| (i, j, format!("{symbol}/{}", s.name));
            strategies.clone().map(name).collect::<Vec<_>>()
        };
        self.config.symbols.iter().enumerate().flat_map(|(i, s)| one(i, s)).collect()
    }

    /// Everything a measured cost depends on. Fees are left out: they are added when a cost is
    /// reported.
    pub fn experiment(&self, symbol: usize, strategy: usize) -> String {
        let c = &self.config;
        serde_json::json!({
            "strategy": c.strategies[strategy], "model": self.models[symbol],
            "order_usd": c.order_usd, "window_s": c.window_s, "latency_ms": c.latency_ms,
            "decision_ms": c.decision_ms,
        })
        .to_string()
    }

    /// Engine configuration for one book, with USD sizes converted at `price`.
    pub fn engine(&self, symbol: usize, strategy: usize, price: f64) -> EngineConfig {
        let c = &self.config;
        let grid = &self.grids[symbol];
        let lots = |usd: f64| ((usd / price / grid.lot()).round() as i64).max(1);
        let s = &c.strategies[strategy];
        EngineConfig {
            symbol: grid.symbol.clone(),
            tick: grid.tick(),
            lot: grid.lot(),
            initial_equity: c.initial_equity_usd,
            fees: c.fees,
            latency_ms: c.latency_ms,
            decision_ms: c.decision_ms,
            queue: QueueModel::Back,
            risk: RiskLimits {
                max_position: lots(c.risk.max_position_usd),
                max_order: lots(c.risk.max_order_usd),
                price_band_bps: c.risk.price_band_bps,
                max_orders_per_sec: c.risk.max_orders_per_sec,
                max_drawdown: c.risk.max_drawdown,
                max_quote_age_ms: c.risk.max_quote_age_ms,
            },
            strategy: Strategy::Executor(Executor {
                size: lots(c.order_usd),
                window_ms: c.window_s * 1000,
                passive: s.passive,
                cross_bps: s.cross_bps,
                pull_bps: s.pull_bps,
            }),
            model: self.models[symbol].clone(),
            shabbat: c.shabbat,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A book that crosses the spread every minute is expected to lose its fees. The drawdown
    /// limit must not end the experiment.
    #[test]
    fn the_shipped_limits_leave_room_for_a_year_of_fees() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/live.toml");
        let c = load(&path).unwrap().config;
        let orders_per_day = 86_400.0 / c.window_s as f64;
        let cost_bps = c.fees.taker_bps + 1.0; // and half a spread, generously
        let per_day = orders_per_day * c.order_usd * cost_bps / 1e4;
        let days = c.initial_equity_usd * c.risk.max_drawdown / per_day;
        assert!(days > 365.0, "the kill switch would trip after {days:.0} days");
    }

    #[test]
    fn the_shipped_configuration_loads_and_sizes_orders() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/live.toml");
        let setup = load(&path).unwrap();
        assert_eq!(setup.config.symbols, ["BTCUSDT", "ETHUSDT"]);
        let names: Vec<&str> = setup.config.strategies.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["immediate", "timed", "passive"]);
        let cfg = setup.engine(0, 0, 50_000.0);
        let Strategy::Executor(e) = cfg.strategy else { panic!() };
        assert_eq!((e.size, e.window_ms), (200, 60_000));
        assert_eq!((cfg.tick, cfg.lot, cfg.risk.max_position), (0.1, 0.001, 600));
    }
}
