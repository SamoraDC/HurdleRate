//! The trading engine for one instrument.
//!
//! `on_event` is the only way in. Given the same configuration and the same events it
//! always produces the same orders and fills, whether the events come from a file or from
//! a live connection.

use crate::alpha::{Alpha, AlphaModel};
use crate::calendar::{Session, Shabbat};
use crate::exchange::{NewOrder, OrderId, Report, SimExchange};
use crate::features::{FeatureEngine, Snapshot};
use crate::ledger::{Booked, Fees, Fill, Ledger};
use crate::monitor::{ForecastMonitor, Score};
use crate::orders::{OrderManager, Take, Targets};
use crate::risk::{KillReason, Reject, Risk, RiskLimits};
use crate::strategy::{Context, Strategy, through_touch};
use crate::tca::{ParentCost, ParentTracker};
use crate::types::{Event, Instrument, Lots, Money, Ms, Quote, Side};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    pub symbol: String,
    pub tick: f64,
    pub lot: f64,
    pub initial_equity: f64,
    pub fees: Fees,
    /// Exchange timestamp of an event to arrival of the order it caused.
    pub latency_ms: Ms,
    /// Interval between decisions.
    pub decision_ms: Ms,
    pub risk: RiskLimits,
    pub strategy: Strategy,
    pub model: AlphaModel,
    #[serde(default)]
    pub shabbat: Option<Shabbat>,
}

/// A fill together with what it did to the account.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Executed {
    pub order: OrderId,
    pub fill: Fill,
    pub booked: Booked,
    pub position: Lots,
    /// Mid price just before the fill, in ticks.
    pub mid: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Counters {
    pub events: u64,
    pub decisions: u64,
    pub orders: u64,
    pub cancels: u64,
    /// Orders refused by risk, in the order of [`REJECT_NAMES`].
    pub rejects: [u64; REJECT_NAMES.len()],
}

pub const REJECT_NAMES: [&str; 6] =
    ["killed", "stale_quote", "order_size", "position", "price_band", "rate_limit"];

/// Point-in-time view of the engine for monitoring.
#[derive(Clone, Debug, Serialize)]
pub struct Status {
    pub symbol: String,
    pub ts: Ms,
    pub quote_ts: Option<Ms>,
    pub mid: Option<f64>,
    pub session: Session,
    pub paused: bool,
    pub killed: Option<KillReason>,
    pub warm: bool,
    pub forecast_bps: Option<f64>,
    pub sigma_bps: Option<f64>,
    pub position: f64,
    pub entry_price: Option<f64>,
    pub open_orders: usize,
    pub initial_equity: f64,
    pub equity: f64,
    pub cash: f64,
    pub realized: f64,
    pub unrealized: f64,
    pub fees: f64,
    pub turnover: f64,
    pub fills: u64,
    pub counters: Counters,
    pub forecast_score: Score,
}

#[derive(Debug)]
pub struct Engine {
    features: FeatureEngine,
    alpha: Alpha,
    strategy: Strategy,
    risk: Risk,
    orders: OrderManager,
    exchange: SimExchange,
    ledger: Ledger,
    monitor: ForecastMonitor,
    tca: Option<ParentTracker>,
    parents: Vec<ParentCost>,
    shabbat: Option<Shabbat>,
    session: Session,
    session_until: Ms,
    paused: bool,
    now: Ms,
    quote: Option<(Ms, Quote)>,
    last: Option<(Snapshot, f64)>,
    decision_ms: Ms,
    next_decision: Ms,
    counters: Counters,
    // Reused buffers: nothing is allocated per event once they have grown.
    reports: Vec<Report>,
    executed: Vec<Executed>,
    cancels: Vec<OrderId>,
    news: Vec<NewOrder>,
}

impl Engine {
    pub fn new(cfg: &EngineConfig) -> Result<Self, String> {
        let inst = Instrument::new(&cfg.symbol, cfg.tick, cfg.lot)
            .ok_or_else(|| format!("{}: invalid tick or lot size", cfg.symbol))?;
        if cfg.model.symbol != cfg.symbol {
            return Err(format!("model is for {}, not {}", cfg.model.symbol, cfg.symbol));
        }
        if cfg.decision_ms <= 0 || cfg.latency_ms < 0 || cfg.initial_equity <= 0.0 {
            return Err("decision interval, latency and equity must be positive".into());
        }
        let alpha = cfg.model.compile()?;
        let equity = Money::from_f64(cfg.initial_equity);
        Ok(Self {
            features: FeatureEngine::new(),
            monitor: ForecastMonitor::new(cfg.latency_ms, alpha.horizon_ms),
            alpha,
            strategy: cfg.strategy,
            tca: match cfg.strategy {
                Strategy::Executor(plan) if plan.window_ms > 0 => {
                    Some(ParentTracker::new(plan, cfg.latency_ms))
                }
                Strategy::Executor(_) => return Err("execution window must be positive".into()),
                _ => None,
            },
            parents: Vec::new(),
            risk: Risk::new(cfg.risk.clone(), equity),
            orders: OrderManager::default(),
            exchange: SimExchange::new(cfg.latency_ms),
            ledger: Ledger::new(inst, cfg.fees, equity),
            shabbat: cfg.shabbat,
            session: Session::Open,
            session_until: Ms::MIN,
            paused: false,
            now: Ms::MIN,
            quote: None,
            last: None,
            decision_ms: cfg.decision_ms,
            next_decision: Ms::MIN,
            counters: Counters::default(),
            reports: Vec::new(),
            executed: Vec::new(),
            cancels: Vec::new(),
            news: Vec::new(),
        })
    }

    /// Process one market event and return the fills it produced.
    pub fn on_event(&mut self, ts: Ms, event: &Event) -> &[Executed] {
        self.executed.clear();
        self.now = ts;
        self.counters.events += 1;
        if let Some(tca) = &mut self.tca {
            self.parents.extend(tca.on_time(ts, self.quote.as_ref().map(|(_, q)| q)));
        }
        self.exchange.on_event(ts, event, &mut self.reports);
        self.settle();
        self.features.on_event(ts, event);
        if let Event::Quote(q) = event
            && q.is_valid()
        {
            self.quote = Some((ts, *q));
        }
        if ts >= self.next_decision {
            self.next_decision = (ts.div_euclid(self.decision_ms) + 1) * self.decision_ms;
            self.decide(ts);
        }
        &self.executed
    }

    fn settle(&mut self) {
        for r in self.reports.drain(..) {
            self.orders.on_report(&r);
            if let Report::Filled { id, fill } = r {
                let booked = self.ledger.apply(&fill);
                if let Some(tca) = &mut self.tca {
                    tca.on_fill(&fill);
                }
                self.executed.push(Executed {
                    order: id,
                    fill,
                    booked,
                    position: self.ledger.position(),
                    mid: self.quote.map_or(fill.px as f64, |(_, q)| q.mid()),
                });
            }
        }
    }

    fn decide(&mut self, ts: Ms) {
        let Some((quote_ts, quote)) = self.quote else { return };
        self.counters.decisions += 1;
        self.risk.on_equity(self.ledger.equity(&quote));
        self.last = self.features.snapshot().map(|s| (s, self.alpha.forecast_bps(&s)));
        let forecast = self.last.map(|(_, f)| f);
        self.monitor.update(ts, quote.mid(), forecast);

        let stale = ts - quote_ts > self.risk.limits().max_quote_age_ms;
        let targets = match self.session_at(ts) {
            Session::Closed => Targets::default(),
            _ if stale => Targets::default(),
            Session::Open if !self.paused && self.risk.killed().is_none() => match forecast {
                Some(forecast_bps) => {
                    let position = self.ledger.position();
                    let open = self.orders.exposure(position);
                    let working = open.open_buy + open.open_sell;
                    self.strategy.decide(&Context { ts, quote, forecast_bps, position, working })
                }
                None => Targets::default(),
            },
            _ => self.flatten(&quote),
        };
        let trading = self.session == Session::Open && !self.paused && self.risk.killed().is_none();
        if (stale || !trading || forecast.is_none())
            && let Some(tca) = &mut self.tca
        {
            tca.discard();
        }
        self.route(ts, &targets, &quote, quote_ts);
    }

    fn session_at(&mut self, ts: Ms) -> Session {
        if ts >= self.session_until {
            (self.session, self.session_until) =
                self.shabbat.map_or((Session::Open, Ms::MAX), |s| s.session(ts));
        }
        self.session
    }

    fn flatten(&self, quote: &Quote) -> Targets {
        let position = self.ledger.position();
        let side = if position > 0 { Side::Sell } else { Side::Buy };
        let limit = through_touch(quote, side, self.risk.limits().price_band_bps / 2.0);
        let take = Take { side, qty: position.abs(), limit };
        Targets { take: (position != 0).then_some(take), ..Default::default() }
    }

    fn route(&mut self, ts: Ms, targets: &Targets, quote: &Quote, quote_ts: Ms) {
        self.orders.stale_quotes(targets, &mut self.cancels);
        for id in self.cancels.drain(..) {
            self.exchange.cancel(ts, id);
            self.counters.cancels += 1;
        }
        self.orders.missing(targets, &mut self.news);
        for o in self.news.drain(..) {
            let exposure = self.orders.exposure(self.ledger.position());
            match self.risk.check(ts, &o, exposure, (quote_ts, quote)) {
                Ok(()) => {
                    self.orders.register(o);
                    self.exchange.submit(ts, o);
                    self.counters.orders += 1;
                }
                Err(why) => self.counters.rejects[why as usize] += 1,
            }
        }
    }

    /// Stop trading and close the position; `false` resumes.
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    /// Stop trading and close the position until [`Engine::rearm`].
    pub fn kill(&mut self) {
        self.risk.kill(KillReason::Manual);
    }

    pub fn rearm(&mut self) {
        let equity = self.equity();
        self.risk.rearm(equity);
    }

    /// Events may have been missed: features built across the gap would be wrong.
    pub fn on_gap(&mut self) {
        self.features.reset();
        self.monitor.reset();
        self.last = None;
        if let Some(tca) = &mut self.tca {
            tca.discard();
        }
    }

    /// Parent orders completed since the last call (execution strategies only).
    pub fn take_parents(&mut self) -> std::vec::Drain<'_, ParentCost> {
        self.parents.drain(..)
    }

    pub fn equity(&self) -> Money {
        self.quote.map_or(self.ledger.cash(), |(_, q)| self.ledger.equity(&q))
    }

    pub fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    /// Resume from a saved ledger. Refused if it belongs to another contract.
    pub fn restore(&mut self, ledger: Ledger) -> Result<(), String> {
        if ledger.instrument() != self.ledger.instrument() {
            return Err("saved ledger is for a different contract specification".into());
        }
        self.risk.rearm(ledger.cash());
        self.ledger = ledger;
        Ok(())
    }

    pub fn counters(&self) -> &Counters {
        &self.counters
    }

    pub fn score(&self) -> Score {
        self.monitor.score()
    }

    pub fn status(&self) -> Status {
        let l = &self.ledger;
        let inst = l.instrument();
        let quote = self.quote.map(|(_, q)| q);
        Status {
            symbol: inst.symbol.clone(),
            ts: self.now,
            quote_ts: self.quote.map(|(t, _)| t),
            mid: quote.map(|q| q.mid() * inst.tick()),
            session: self.session,
            paused: self.paused,
            killed: self.risk.killed(),
            warm: self.features.is_warm(),
            forecast_bps: self.last.map(|(_, f)| f),
            sigma_bps: self.last.map(|(s, _)| s.sigma_bps),
            position: l.position() as f64 * inst.lot(),
            entry_price: l.entry_px().map(|p| p * inst.tick()),
            open_orders: self.orders.open_orders(),
            initial_equity: l.initial().to_f64(),
            equity: self.equity().to_f64(),
            cash: l.cash().to_f64(),
            realized: l.realized().to_f64(),
            unrealized: quote.map_or(0.0, |q| l.unrealized(&q).to_f64()),
            fees: l.fees_paid().to_f64(),
            turnover: l.turnover().to_f64(),
            fills: l.fills(),
            counters: self.counters,
            forecast_score: self.monitor.score(),
        }
    }
}

const _: () = assert!(Reject::RateLimit as usize == REJECT_NAMES.len() - 1);
