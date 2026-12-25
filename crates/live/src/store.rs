//! SQLite. One thread writes; API handlers read through their own connections.

use crate::metrics::EngineStats;
use orpflow_core::engine::Checkpoint;
use orpflow_core::ledger::Fees;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};
use tracing::{error, info, warn};

/// How long a failing write is repeated once the service is stopping.
const LAST_CHANCE: Duration = Duration::from_secs(8);
const RETRY_EVERY: Duration = Duration::from_secs(1);

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS fills (
  id INTEGER PRIMARY KEY AUTOINCREMENT, book TEXT NOT NULL, ts INTEGER NOT NULL,
  order_id INTEGER NOT NULL, side TEXT NOT NULL, price REAL NOT NULL, qty REAL NOT NULL,
  maker INTEGER NOT NULL, fee REAL NOT NULL, realized REAL NOT NULL, position REAL NOT NULL,
  mid REAL NOT NULL);
CREATE TABLE IF NOT EXISTS parents (
  id INTEGER PRIMARY KEY AUTOINCREMENT, book TEXT NOT NULL, start INTEGER NOT NULL,
  side TEXT NOT NULL, qty REAL NOT NULL, filled REAL NOT NULL, price_cost_bps REAL NOT NULL,
  touch_cost_bps REAL NOT NULL, maker_share REAL NOT NULL);
CREATE INDEX IF NOT EXISTS parents_by_book ON parents (book, id);
CREATE TABLE IF NOT EXISTS books (
  book TEXT PRIMARY KEY, state TEXT, paused INTEGER NOT NULL, killed INTEGER NOT NULL,
  settings TEXT NOT NULL, counted_from INTEGER NOT NULL);
";

/// What a parent order cost with fees, basis points. The database holds the parts before fees,
/// so a change of fee tier applies to the whole history and never mixes two tiers.
#[derive(Clone, Copy, Debug)]
pub struct Costs {
    pub cost: f64,
    /// The same for crossing on arrival.
    pub benchmark: f64,
    pub maker_share: f64,
}

impl Costs {
    pub fn new(price_cost: f64, touch_cost: f64, maker_share: f64, fees: &Fees) -> Self {
        let fee = maker_share * fees.maker_bps + (1.0 - maker_share) * fees.taker_bps;
        Self { cost: price_cost + fee, benchmark: touch_cost + fees.taker_bps, maker_share }
    }

    pub fn saving(&self) -> f64 {
        self.benchmark - self.cost
    }
}

#[derive(Clone, Debug)]
pub struct FillRow {
    pub book: Arc<str>,
    pub ts: i64,
    pub order_id: u64,
    pub side: &'static str,
    pub price: f64,
    pub qty: f64,
    pub maker: bool,
    pub fee: f64,
    pub realized: f64,
    pub position: f64,
    pub mid: f64,
}

#[derive(Clone, Debug)]
pub struct ParentRow {
    pub book: Arc<str>,
    pub start: i64,
    pub side: &'static str,
    pub qty: f64,
    /// Size traded in time; the cost of the rest is an estimate.
    pub filled: f64,
    /// Costs against the arrival mid before fees: of the order, and of crossing on arrival.
    pub price_cost_bps: f64,
    pub touch_cost_bps: f64,
    pub maker_share: f64,
}

/// State of one book, written in the same transaction as what changed it.
#[derive(Clone, Debug)]
pub struct Write {
    pub book: Arc<str>,
    pub fills: Vec<FillRow>,
    pub parents: Vec<ParentRow>,
    /// `None` keeps the state already stored.
    pub state: Option<Checkpoint>,
    pub paused: bool,
    pub killed: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Saved {
    /// A [`Checkpoint`] as JSON.
    pub state: Option<String>,
    pub paused: bool,
    pub killed: bool,
    /// `(price_cost_bps, touch_cost_bps, maker_share)` of the parents that count, oldest first.
    pub parents: Vec<(f64, f64, f64)>,
}

fn configure(db: &Connection) -> rusqlite::Result<()> {
    db.busy_timeout(Duration::from_secs(5))
}

pub fn open(path: &Path) -> Result<Connection, String> {
    let run = || -> rusqlite::Result<Connection> {
        let db = Connection::open(path)?;
        configure(&db)?;
        db.pragma_update(None, "journal_mode", "wal")?;
        db.pragma_update(None, "synchronous", "normal")?;
        db.execute_batch(SCHEMA)?;
        Ok(db)
    };
    run().map_err(|e| format!("{}: {e}", path.display()))
}

/// Register the configured books, given with their settings, and read what is known of them.
/// When the settings of a book change, its statistics start over: costs measured under
/// different settings must not be averaged. The older rows stay in the database.
pub fn load(
    db: &mut Connection,
    books: &[(String, String)],
) -> rusqlite::Result<HashMap<String, Saved>> {
    let tx = db.transaction()?;
    let mut out = HashMap::new();
    for (book, settings) in books {
        let known: Option<String> = tx
            .query_row("SELECT settings FROM books WHERE book = ?1", [book], |r| r.get(0))
            .optional()?;
        if known.as_ref() != Some(settings) {
            if known.is_some() {
                warn!(book, "settings changed; the statistics of this book start over");
            }
            tx.execute(
                "INSERT INTO books (book, paused, killed, settings, counted_from) VALUES
                 (?1, 0, 0, ?2, (SELECT COALESCE(MAX(id), 0) FROM parents WHERE book = ?1))
                 ON CONFLICT (book) DO UPDATE SET
                 settings = excluded.settings, counted_from = excluded.counted_from",
                params![book, settings],
            )?;
        }
        let sql = "SELECT state, paused, killed, counted_from FROM books WHERE book = ?1";
        let (mut saved, from) = tx.query_row(sql, [book], |r| {
            let (state, paused, killed) = (r.get(0)?, r.get(1)?, r.get(2)?);
            Ok((Saved { state, paused, killed, parents: Vec::new() }, r.get::<_, i64>(3)?))
        })?;
        let mut parents = tx.prepare_cached(
            "SELECT price_cost_bps, touch_cost_bps, maker_share FROM parents
             WHERE book = ?1 AND id > ?2 ORDER BY id",
        )?;
        let rows =
            parents.query_map(params![book, from], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
        saved.parents = rows.collect::<rusqlite::Result<_>>()?;
        out.insert(book.clone(), saved);
    }
    tx.commit()?;
    Ok(out)
}

fn apply(db: &mut Connection, w: &Write) -> rusqlite::Result<()> {
    let tx = db.transaction()?;
    for f in &w.fills {
        tx.prepare_cached(
            "INSERT INTO fills (book, ts, order_id, side, price, qty, maker, fee, realized,
             position, mid) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        )?
        .execute(params![
            &*f.book,
            f.ts,
            f.order_id as i64,
            f.side,
            f.price,
            f.qty,
            f.maker,
            f.fee,
            f.realized,
            f.position,
            f.mid
        ])?;
    }
    for p in &w.parents {
        tx.prepare_cached(
            "INSERT INTO parents (book, start, side, qty, filled, price_cost_bps, touch_cost_bps,
             maker_share) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        )?
        .execute(params![
            &*p.book,
            p.start,
            p.side,
            p.qty,
            p.filled,
            p.price_cost_bps,
            p.touch_cost_bps,
            p.maker_share
        ])?;
    }
    let state = w.state.as_ref().map(serde_json::to_string).transpose();
    let state = state.map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?;
    tx.prepare_cached(
        "UPDATE books SET state = COALESCE(?2, state), paused = ?3, killed = ?4 WHERE book = ?1",
    )?
    .execute(params![&*w.book, state, w.paused, w.killed])?;
    tx.commit()
}

/// Body of the writer thread; returns when every sender is gone. A write that fails, because
/// the disk is full or somebody holds a lock, is repeated until it succeeds. Skipping it would
/// lose orders without a trace.
pub fn writer(mut db: Connection, rx: Receiver<Write>, stats: Arc<EngineStats>) {
    let mut deadline = None;
    for w in rx {
        while let Err(e) = apply(&mut db, &w) {
            stats.db_errors.fetch_add(1, Relaxed);
            if !stats.db_failing.swap(true, Relaxed) {
                error!(book = %w.book, error = %e, "database write failed; repeating it");
            }
            if stats.stopping.load(Relaxed)
                && Instant::now() > *deadline.get_or_insert(Instant::now() + LAST_CHANCE)
            {
                error!(book = %w.book, error = %e, "stopping with writes left undone");
                return;
            }
            std::thread::sleep(RETRY_EVERY);
        }
        if stats.db_failing.swap(false, Relaxed) {
            info!("the database accepts writes again");
        }
    }
}

fn reader(path: &Path) -> rusqlite::Result<Connection> {
    let db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    configure(&db)?;
    Ok(db)
}

fn query(
    path: &Path,
    sql: &str,
    limit: Option<i64>,
    row: impl Fn(&rusqlite::Row) -> rusqlite::Result<Value>,
) -> rusqlite::Result<Value> {
    let db = reader(path)?;
    let mut stmt = db.prepare(sql)?;
    let rows = stmt.query_map(rusqlite::params_from_iter(limit), row)?;
    Ok(Value::Array(rows.collect::<rusqlite::Result<_>>()?))
}

fn split(book: &str) -> (&str, &str) {
    book.split_once('/').unwrap_or((book, ""))
}

pub fn trades(path: &Path, limit: i64) -> rusqlite::Result<Value> {
    let sql = "SELECT book, ts, order_id, side, price, qty, maker, fee, realized, position, mid
               FROM fills ORDER BY id DESC LIMIT ?1";
    query(path, sql, Some(limit), |r| {
        let book: String = r.get(0)?;
        let (symbol, strategy) = split(&book);
        Ok(json!({
            "book": book, "symbol": symbol, "strategy": strategy,
            "ts": r.get::<_, i64>(1)?, "order_id": r.get::<_, i64>(2)?,
            "side": r.get::<_, String>(3)?, "price": r.get::<_, f64>(4)?,
            "qty": r.get::<_, f64>(5)?, "maker": r.get::<_, bool>(6)?,
            "fee": r.get::<_, f64>(7)?, "realized": r.get::<_, f64>(8)?,
            "position": r.get::<_, f64>(9)?, "mid": r.get::<_, f64>(10)?,
        }))
    })
}

/// Price cost, touch cost and maker share, in three columns from `i` on.
fn costs(r: &rusqlite::Row, i: usize, fees: &Fees) -> rusqlite::Result<Costs> {
    Ok(Costs::new(r.get(i)?, r.get(i + 1)?, r.get(i + 2)?, fees))
}

pub fn parents(path: &Path, limit: i64, fees: &Fees) -> rusqlite::Result<Value> {
    let sql = "SELECT book, start, side, qty, filled, price_cost_bps, touch_cost_bps, maker_share
               FROM parents ORDER BY id DESC LIMIT ?1";
    query(path, sql, Some(limit), |r| {
        let book: String = r.get(0)?;
        let (symbol, strategy) = split(&book);
        let c = costs(r, 5, fees)?;
        Ok(json!({
            "book": book, "symbol": symbol, "strategy": strategy,
            "start": r.get::<_, i64>(1)?, "side": r.get::<_, String>(2)?,
            "qty": r.get::<_, f64>(3)?, "filled": r.get::<_, f64>(4)?,
            "price_cost_bps": r.get::<_, f64>(5)?, "cost_bps": c.cost,
            "benchmark_bps": c.benchmark, "saving_bps": c.saving(), "maker_share": c.maker_share,
        }))
    })
}

/// Means per UTC day. Costs are linear in the three averages, so averaging before adding the
/// fees gives the same as the other way round.
pub fn daily(path: &Path, fees: &Fees) -> rusqlite::Result<Value> {
    let sql = "SELECT date(p.start / 1000, 'unixepoch') AS day, p.book, COUNT(*),
               AVG(p.price_cost_bps), AVG(p.touch_cost_bps), AVG(p.maker_share)
               FROM parents p JOIN books b ON b.book = p.book AND p.id > b.counted_from
               GROUP BY day, p.book ORDER BY day, p.book";
    query(path, sql, None, |r| {
        let c = costs(r, 3, fees)?;
        Ok(json!({
            "day": r.get::<_, String>(0)?, "book": r.get::<_, String>(1)?,
            "n": r.get::<_, i64>(2)?, "mean_saving_bps": c.saving(), "mean_cost_bps": c.cost,
            "maker_share": c.maker_share,
        }))
    })
}
