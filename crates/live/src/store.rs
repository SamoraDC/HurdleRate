//! SQLite. One thread writes; API handlers read through their own connections.

use crate::metrics::EngineStats;
use orpflow_core::engine::Checkpoint;
use rusqlite::{Connection, OpenFlags, params};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::Receiver;
use std::time::Duration;
use tracing::error;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS fills (
  id INTEGER PRIMARY KEY AUTOINCREMENT, book TEXT NOT NULL, ts INTEGER NOT NULL,
  order_id INTEGER NOT NULL, side TEXT NOT NULL, price REAL NOT NULL, qty REAL NOT NULL,
  maker INTEGER NOT NULL, fee REAL NOT NULL, realized REAL NOT NULL, position REAL NOT NULL,
  mid REAL NOT NULL);
CREATE TABLE IF NOT EXISTS parents (
  id INTEGER PRIMARY KEY AUTOINCREMENT, book TEXT NOT NULL, start INTEGER NOT NULL,
  side TEXT NOT NULL, qty REAL NOT NULL, filled REAL NOT NULL, price_cost_bps REAL NOT NULL,
  cost_bps REAL NOT NULL, benchmark_bps REAL NOT NULL, saving_bps REAL NOT NULL,
  maker_share REAL NOT NULL);
CREATE TABLE IF NOT EXISTS books (
  book TEXT PRIMARY KEY, state TEXT, paused INTEGER NOT NULL, killed INTEGER NOT NULL);
";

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
    /// Cost against the arrival mid before fees.
    pub price_cost_bps: f64,
    /// Cost including fees.
    pub cost_bps: f64,
    /// Cost of crossing on arrival, including the taker fee.
    pub benchmark_bps: f64,
    pub saving_bps: f64,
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
    /// `(saving_bps, cost_bps, maker_share)` of the completed parents, oldest first.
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

pub fn load(db: &Connection) -> rusqlite::Result<HashMap<String, Saved>> {
    let mut out: HashMap<String, Saved> = HashMap::new();
    let mut stmt = db.prepare("SELECT book, state, paused, killed FROM books")?;
    let mut rows = stmt.query([])?;
    while let Some(r) = rows.next()? {
        let saved = out.entry(r.get(0)?).or_default();
        (saved.state, saved.paused, saved.killed) = (r.get(1)?, r.get(2)?, r.get(3)?);
    }
    let mut stmt =
        db.prepare("SELECT book, saving_bps, cost_bps, maker_share FROM parents ORDER BY id")?;
    let mut rows = stmt.query([])?;
    while let Some(r) = rows.next()? {
        out.entry(r.get(0)?).or_default().parents.push((r.get(1)?, r.get(2)?, r.get(3)?));
    }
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
            "INSERT INTO parents (book, start, side, qty, filled, price_cost_bps, cost_bps,
             benchmark_bps, saving_bps, maker_share)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
        )?
        .execute(params![
            &*p.book,
            p.start,
            p.side,
            p.qty,
            p.filled,
            p.price_cost_bps,
            p.cost_bps,
            p.benchmark_bps,
            p.saving_bps,
            p.maker_share
        ])?;
    }
    let state = w.state.as_ref().map(serde_json::to_string).transpose();
    let state = state.map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?;
    tx.prepare_cached(
        "INSERT INTO books (book, state, paused, killed) VALUES (?1, ?2, ?3, ?4)
         ON CONFLICT (book) DO UPDATE SET
         state = COALESCE(excluded.state, state), paused = excluded.paused,
         killed = excluded.killed",
    )?
    .execute(params![&*w.book, state, w.paused, w.killed])?;
    tx.commit()
}

/// Body of the writer thread; returns when every sender is gone.
pub fn writer(mut db: Connection, rx: Receiver<Write>, stats: Arc<EngineStats>) {
    for w in rx {
        if let Err(e) = apply(&mut db, &w) {
            stats.db_errors.fetch_add(1, Relaxed);
            error!(book = %w.book, error = %e, "database write failed");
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
    row: fn(&rusqlite::Row) -> rusqlite::Result<Value>,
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

pub fn parents(path: &Path, limit: i64) -> rusqlite::Result<Value> {
    let sql = "SELECT book, start, side, qty, filled, price_cost_bps, cost_bps, benchmark_bps,
               saving_bps, maker_share FROM parents ORDER BY id DESC LIMIT ?1";
    query(path, sql, Some(limit), |r| {
        let book: String = r.get(0)?;
        let (symbol, strategy) = split(&book);
        Ok(json!({
            "book": book, "symbol": symbol, "strategy": strategy,
            "start": r.get::<_, i64>(1)?, "side": r.get::<_, String>(2)?,
            "qty": r.get::<_, f64>(3)?, "filled": r.get::<_, f64>(4)?,
            "price_cost_bps": r.get::<_, f64>(5)?, "cost_bps": r.get::<_, f64>(6)?,
            "benchmark_bps": r.get::<_, f64>(7)?, "saving_bps": r.get::<_, f64>(8)?,
            "maker_share": r.get::<_, f64>(9)?,
        }))
    })
}

pub fn daily(path: &Path) -> rusqlite::Result<Value> {
    let sql = "SELECT date(start / 1000, 'unixepoch') AS day, book, COUNT(*), AVG(saving_bps),
               AVG(cost_bps), AVG(maker_share) FROM parents GROUP BY day, book ORDER BY day, book";
    query(path, sql, None, |r| {
        Ok(json!({
            "day": r.get::<_, String>(0)?, "book": r.get::<_, String>(1)?,
            "n": r.get::<_, i64>(2)?, "mean_saving_bps": r.get::<_, f64>(3)?,
            "mean_cost_bps": r.get::<_, f64>(4)?, "maker_share": r.get::<_, f64>(5)?,
        }))
    })
}
