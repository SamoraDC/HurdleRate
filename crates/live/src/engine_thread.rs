//! The only owner of the engines. No locks, no async, no I/O: market data and commands come
//! in through one channel, rows leave through another, snapshots are published.

use crate::books::{Book, Snapshot};
use crate::config::Setup;
use crate::metrics::EngineStats;
use crate::reorder::Reorder;
use crate::store::{Saved, Write};
use crate::wire::MarketData;
use orpflow_core::types::{Event, Ms};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, watch};
use tracing::info;

const PUBLISH_EVERY: Duration = Duration::from_millis(250);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    Pause,
    Resume,
    Kill,
    Rearm,
}

#[derive(Debug)]
pub enum Msg {
    Market {
        data: MarketData,
        received: Instant,
    },
    /// Events were lost, or may have been.
    Gap,
    Control {
        command: Command,
        /// `None` addresses every book.
        book: Option<String>,
        /// Receives the affected books; empty if the name is unknown.
        reply: oneshot::Sender<Vec<String>>,
    },
    Shutdown,
}

pub struct Core {
    setup: Setup,
    books: Vec<Book>,
    waiting: Reorder,
    /// Time of the last event given to the engines of each symbol. An event that comes even
    /// later than the reordering allows for is moved up to it, so that time never goes back.
    clock: Vec<Ms>,
    db: Sender<Write>,
    stats: Arc<EngineStats>,
    snapshot: watch::Sender<Snapshot>,
}

impl Core {
    pub fn new(
        setup: Setup,
        mut saved: HashMap<String, Saved>,
        db: Sender<Write>,
        stats: Arc<EngineStats>,
    ) -> Result<(Self, watch::Receiver<Snapshot>), String> {
        let mut books = Vec::new();
        for symbol in 0..setup.config.symbols.len() {
            for strategy in 0..setup.config.strategies.len() {
                let name = format!(
                    "{}/{}",
                    setup.config.symbols[symbol], setup.config.strategies[strategy].name
                );
                let state = saved.remove(&name).unwrap_or_default();
                books.push(Book::new(&setup, symbol, strategy, name, state)?);
            }
        }
        let (snapshot, rx) = watch::channel(Snapshot::of(&books));
        let clock = vec![Ms::MIN; setup.config.symbols.len()];
        let waiting = Reorder::new(setup.config.feeds.reorder_ms);
        Ok((Self { setup, books, waiting, clock, db, stats, snapshot }, rx))
    }

    /// Body of the engine thread.
    pub fn run(mut self, rx: Receiver<Msg>) {
        let hold = Duration::from_millis(self.setup.config.feeds.reorder_ms as u64);
        let (mut published, mut last_data) = (Instant::now(), Instant::now());
        loop {
            match rx.recv_timeout(PUBLISH_EVERY) {
                Ok(Msg::Market { data, received }) => {
                    last_data = received;
                    self.waiting.push(data);
                    while let Some(next) = self.waiting.pop() {
                        self.on_market(next);
                    }
                    self.stats.delay.observe(received.elapsed().as_secs_f64());
                }
                Ok(Msg::Gap) => {
                    self.release_all();
                    self.on_gap();
                }
                Ok(Msg::Control { command, book, reply }) => {
                    let affected = self.control(command, book.as_deref());
                    self.publish();
                    let _ = reply.send(affected);
                }
                Ok(Msg::Shutdown) | Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) if last_data.elapsed() >= hold => {
                    self.release_all();
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
            if published.elapsed() >= PUBLISH_EVERY {
                self.publish();
                published = Instant::now();
            }
        }
        self.release_all();
        for book in &self.books {
            let _ = self.db.send(book.write(Vec::new(), Vec::new()));
        }
        info!("engine thread stopped");
    }

    fn release_all(&mut self) {
        for data in self.waiting.drain() {
            self.on_market(data);
        }
    }

    fn on_market(&mut self, data: MarketData) {
        let clock = &mut self.clock[data.symbol];
        if data.ts < *clock {
            self.stats.late_events.fetch_add(1, Relaxed);
        }
        *clock = data.ts.max(*clock);
        let ts = *clock;
        for book in self.books.iter_mut().filter(|b| b.symbol == data.symbol) {
            if !book.has_engine() {
                let Event::Quote(q) = data.event else { continue };
                if !q.is_valid() {
                    continue;
                }
                let price = q.mid() * self.setup.grids[data.symbol].tick();
                book.start(&self.setup, price);
            }
            if let Some(write) = book.on_event(ts, &data.event, &self.setup.config.fees) {
                let _ = self.db.send(write);
            }
        }
    }

    fn on_gap(&mut self) {
        self.stats.gaps.fetch_add(1, Relaxed);
        for book in &mut self.books {
            book.on_gap();
        }
    }

    fn control(&mut self, command: Command, name: Option<&str>) -> Vec<String> {
        let mut affected = Vec::new();
        for book in &mut self.books {
            if name.is_some_and(|n| n != &*book.name) {
                continue;
            }
            book.control(command);
            let _ = self.db.send(book.write(Vec::new(), Vec::new()));
            affected.push(book.name.to_string());
        }
        info!(?command, ?affected, "control");
        affected
    }

    fn publish(&mut self) {
        for book in &mut self.books {
            if book.observe() {
                let _ = self.db.send(book.write(Vec::new(), Vec::new()));
            }
        }
        self.snapshot.send_replace(Snapshot::of(&self.books));
    }
}
