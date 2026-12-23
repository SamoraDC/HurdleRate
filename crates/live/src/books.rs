//! A book is one paper account: one symbol traded by one strategy.

use crate::config::Setup;
use crate::engine_thread::Command;
use crate::store::{Costs, FillRow, ParentRow, Saved, Write};
use orpflow_core::engine::{Checkpoint, Engine, Status};
use orpflow_core::ledger::Fees;
use orpflow_core::tca::ParentCost;
use orpflow_core::types::{Event, Instrument, Money, Ms, Side};
use std::sync::Arc;
use std::time::Instant;
use tracing::{info, warn};

/// Running statistics of completed parent orders (Welford).
#[derive(Clone, Copy, Debug, Default)]
pub struct Execution {
    pub n: u64,
    pub mean_saving_bps: f64,
    pub mean_cost_bps: f64,
    pub maker_share: f64,
    squares: f64,
}

impl Execution {
    pub fn add(&mut self, c: &Costs) {
        let (saving, cost, maker_share) = (c.saving(), c.cost, c.maker_share);
        self.n += 1;
        let n = self.n as f64;
        let before = saving - self.mean_saving_bps;
        self.mean_saving_bps += before / n;
        self.squares += before * (saving - self.mean_saving_bps);
        self.mean_cost_bps += (cost - self.mean_cost_bps) / n;
        self.maker_share += (maker_share - self.maker_share) / n;
    }

    pub fn sd_saving_bps(&self) -> Option<f64> {
        (self.n > 1).then(|| (self.squares / (self.n - 1) as f64).sqrt())
    }
}

#[derive(Clone, Debug)]
pub struct BookView {
    pub book: Arc<str>,
    pub symbol: String,
    pub strategy: String,
    /// `None` until the first quote of the symbol.
    pub status: Option<Status>,
    pub execution: Execution,
}

#[derive(Clone, Debug)]
pub struct Snapshot {
    pub at: Instant,
    pub books: Vec<BookView>,
}

impl Snapshot {
    pub fn of(books: &[Book]) -> Self {
        Self { at: Instant::now(), books: books.iter().map(Book::view).collect() }
    }
}

pub struct Book {
    pub name: Arc<str>,
    pub symbol: usize,
    symbol_name: String,
    strategy: usize,
    strategy_name: String,
    engine: Option<Engine>,
    /// State from the database, waiting for the engine to exist.
    saved: Option<Checkpoint>,
    paused: bool,
    killed: bool,
    warm: bool,
    execution: Execution,
}

/// Parse a stored account, refusing one that belongs to another contract. Fees are replaced by
/// the configured ones: they apply to future fills, past fees are already in the cash.
fn restore(setup: &Setup, symbol: usize, name: &str, json: &str) -> Result<Checkpoint, String> {
    let refuse = |why: String| {
        format!(
            "{name}: the saved account {why}. Refusing to start rather than overwrite it; \
             restore the previous instruments.toml or use another DATA_DIR."
        )
    };
    let mut value: serde_json::Value =
        serde_json::from_str(json).map_err(|e| refuse(format!("is unreadable ({e})")))?;
    let fees = serde_json::to_value(setup.config.fees).map_err(|e| e.to_string())?;
    let saved_fees =
        value.pointer_mut("/ledger/fees").ok_or_else(|| refuse("has no fees".into()))?;
    if *saved_fees != fees {
        warn!(book = name, old = %saved_fees, new = %fees, "fee schedule changed");
        *saved_fees = fees;
    }
    let state: Checkpoint =
        serde_json::from_value(value).map_err(|e| refuse(format!("is unreadable ({e})")))?;
    let grid = &setup.grids[symbol];
    let expected = Instrument::new(&grid.symbol, grid.tick(), grid.lot())
        .ok_or_else(|| format!("{}: invalid tick or lot size", grid.symbol))?;
    if state.ledger.instrument() != &expected {
        return Err(refuse("is for a different contract specification".into()));
    }
    let (initial, configured) = (state.ledger.initial(), setup.config.initial_equity_usd);
    if initial != Money::from_f64(configured) {
        warn!(book = name, running = initial.to_f64(), configured, "initial equity not applied");
    }
    Ok(state)
}

fn side_name(side: Side) -> &'static str {
    match side {
        Side::Buy => "buy",
        Side::Sell => "sell",
    }
}

impl Book {
    pub fn new(
        setup: &Setup,
        symbol: usize,
        strategy: usize,
        name: String,
        state: Saved,
    ) -> Result<Self, String> {
        let saved = state.state.as_deref().map(|j| restore(setup, symbol, &name, j)).transpose()?;
        let mut execution = Execution::default();
        for (price, touch, maker_share) in state.parents {
            execution.add(&Costs::new(price, touch, maker_share, &setup.config.fees));
        }
        Ok(Self {
            name: name.into(),
            symbol,
            symbol_name: setup.config.symbols[symbol].clone(),
            strategy,
            strategy_name: setup.config.strategies[strategy].name.clone(),
            engine: None,
            saved,
            paused: state.paused,
            killed: state.killed,
            warm: false,
            execution,
        })
    }

    pub fn has_engine(&self) -> bool {
        self.engine.is_some()
    }

    /// Create the engine, sizing orders at `price`.
    pub fn start(&mut self, setup: &Setup, price: f64) {
        let config = setup.engine(self.symbol, self.strategy, price);
        let mut engine = match Engine::new(&config) {
            Ok(e) => e,
            // The same configuration was accepted at start, so this is a programming error.
            Err(e) => panic!("{}: {e}", self.name),
        };
        if let Some(state) = self.saved.take()
            && let Err(e) = engine.restore(state)
        {
            panic!("{}: {e}", self.name);
        }
        engine.set_paused(self.paused);
        if self.killed {
            engine.kill(); // keeps the original reason, if the saved state has one
        }
        info!(book = %self.name, price, strategy = ?config.strategy, "engine created");
        self.engine = Some(engine);
    }

    pub fn on_event(&mut self, ts: Ms, event: &Event, fees: &Fees) -> Option<Write> {
        let engine = self.engine.as_mut()?;
        let tick = engine.ledger().instrument().tick();
        let lot = engine.ledger().instrument().lot();
        let fills: Vec<FillRow> = engine
            .on_event(ts, event)
            .iter()
            .map(|x| FillRow {
                book: self.name.clone(),
                ts: x.fill.ts,
                order_id: x.order,
                side: side_name(x.fill.side),
                price: x.fill.px as f64 * tick,
                qty: x.fill.qty as f64 * lot,
                maker: x.fill.maker,
                fee: x.booked.fee.to_f64(),
                realized: x.booked.realized.to_f64(),
                position: x.position as f64 * lot,
                mid: x.mid * tick,
            })
            .collect();
        let done: Vec<ParentCost> = engine.take_parents().collect();
        let parents: Vec<ParentRow> = done.iter().map(|p| self.parent(p, lot, fees)).collect();
        (!fills.is_empty() || !parents.is_empty()).then(|| self.write(fills, parents))
    }

    fn parent(&mut self, p: &ParentCost, lot: f64, fees: &Fees) -> ParentRow {
        let costs = Costs::new(p.cost_bps, p.benchmark_bps, p.maker_share, fees);
        self.execution.add(&costs);
        info!(
            book = %self.name, side = side_name(p.side), cost_bps = costs.cost,
            saving_bps = costs.saving(),
            maker_share = p.maker_share, "parent completed"
        );
        ParentRow {
            book: self.name.clone(),
            start: p.start,
            side: side_name(p.side),
            qty: p.qty as f64 * lot,
            filled: p.filled as f64 * lot,
            price_cost_bps: p.cost_bps,
            touch_cost_bps: p.benchmark_bps,
            maker_share: p.maker_share,
        }
    }

    /// The state to persist, together with what changed it.
    pub fn write(&self, fills: Vec<FillRow>, parents: Vec<ParentRow>) -> Write {
        Write {
            book: self.name.clone(),
            fills,
            parents,
            state: self.engine.as_ref().map(Engine::checkpoint).or_else(|| self.saved.clone()),
            paused: self.paused,
            killed: self.killed,
        }
    }

    pub fn on_gap(&mut self) {
        if let Some(engine) = &mut self.engine {
            engine.on_gap();
        }
    }

    pub fn control(&mut self, command: Command) {
        match command {
            Command::Pause => self.paused = true,
            Command::Resume => self.paused = false,
            Command::Kill => self.killed = true,
            Command::Rearm => self.killed = false,
        }
        if let (Command::Rearm, Some(saved)) = (command, &mut self.saved) {
            (saved.killed, saved.peak) = (None, None);
        }
        let Some(engine) = &mut self.engine else { return };
        match command {
            Command::Pause | Command::Resume => engine.set_paused(self.paused),
            Command::Kill => engine.kill(),
            Command::Rearm => engine.rearm(),
        }
    }

    /// Notice what changed inside the engine; true if it must be persisted.
    pub fn observe(&mut self) -> bool {
        let Some(engine) = &self.engine else { return false };
        let status = engine.status();
        if status.warm != self.warm {
            self.warm = status.warm;
            info!(book = %self.name, warm = self.warm, "features");
        }
        let tripped = status.killed.is_some() && !self.killed;
        if tripped {
            warn!(book = %self.name, reason = ?status.killed, "kill switch tripped");
            self.killed = true;
        }
        tripped
    }

    fn view(&self) -> BookView {
        BookView {
            book: self.name.clone(),
            symbol: self.symbol_name.clone(),
            strategy: self.strategy_name.clone(),
            status: self.engine.as_ref().map(Engine::status),
            execution: self.execution,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use orpflow_core::ledger::Ledger;
    use orpflow_core::risk::KillReason;
    use orpflow_core::types::Quote;
    use std::path::Path;

    #[test]
    fn a_restart_keeps_the_drawdown_and_the_reason_of_a_kill() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/live.toml");
        let setup = crate::config::load(&path).unwrap();
        let grid = &setup.grids[0];
        let inst = Instrument::new(&grid.symbol, grid.tick(), grid.lot()).unwrap();
        let ledger = Ledger::new(inst, setup.config.fees, Money::from_f64(100_000.0));
        // 60% below the peak, with a limit of 50%.
        let peak = Some(Money::from_f64(250_000.0));
        let mut state = Checkpoint { ledger, peak, killed: None, last_order: 7 };
        let quote = Quote { bid_px: 500_000, bid_qty: 100, ask_px: 500_001, ask_qty: 100 };
        for _ in 0..2 {
            let json = Some(serde_json::to_string(&state).unwrap());
            let saved = Saved { state: json, ..Default::default() };
            let mut book = Book::new(&setup, 0, 0, "b".into(), saved).unwrap();
            book.start(&setup, 50_000.0);
            book.on_event(1000, &Event::Quote(quote), &setup.config.fees);
            assert!(book.observe(), "must be written to the database");
            let write = book.write(vec![], vec![]);
            assert!(write.killed);
            state = write.state.unwrap();
            assert_eq!((state.killed, state.last_order), (Some(KillReason::Drawdown), 7));
        }
        // Rearming is obeyed even before the first quote creates the engine.
        let json = Some(serde_json::to_string(&state).unwrap());
        let saved = Saved { state: json, killed: true, ..Default::default() };
        let mut book = Book::new(&setup, 0, 0, "b".into(), saved).unwrap();
        book.control(Command::Rearm);
        let write = book.write(vec![], vec![]);
        assert_eq!((write.killed, write.state.unwrap().killed), (false, None));
        book.start(&setup, 50_000.0);
        book.on_event(1000, &Event::Quote(quote), &setup.config.fees);
        assert!(!book.observe());
    }

    #[test]
    fn running_statistics_match_the_direct_formulae() {
        let mut e = Execution::default();
        assert_eq!(e.sd_saving_bps(), None);
        for (s, c) in [(1.0, 4.0), (2.0, 5.0), (6.0, 6.0)] {
            e.add(&Costs { cost: c, benchmark: s + c, maker_share: 0.5 });
        }
        assert_eq!((e.n, e.mean_saving_bps, e.mean_cost_bps, e.maker_share), (3, 3.0, 5.0, 0.5));
        assert!((e.sd_saving_bps().unwrap() - 7.0_f64.sqrt()).abs() < 1e-12);
    }
}
