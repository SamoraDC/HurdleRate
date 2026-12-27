//! Python bindings. Deliberately thin: arrays in, arrays out, configuration as the same
//! JSON the live service reads. All behaviour lives in `orpflow-core`.

use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray1};
use orpflow_core::backtest::{self, Quotes, Trades};
use orpflow_core::engine::EngineConfig;
use orpflow_core::features::{FEATURE_NAMES, N_FEATURES};
use orpflow_core::risk::Reject;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

type I64<'py> = PyReadonlyArray1<'py, i64>;
type I32<'py> = PyReadonlyArray1<'py, i32>;
type I8<'py> = PyReadonlyArray1<'py, i8>;
/// ts, bid_px, bid_qty, ask_px, ask_qty
type PyQuotes<'py> = (I64<'py>, I32<'py>, I32<'py>, I32<'py>, I32<'py>);
/// ts, px, qty, side
type PyTrades<'py> = (I64<'py>, I32<'py>, I32<'py>, I8<'py>);

fn quotes<'a>(q: &'a PyQuotes<'_>) -> PyResult<Quotes<'a>> {
    Ok(Quotes {
        ts: q.0.as_slice()?,
        bid_px: q.1.as_slice()?,
        bid_qty: q.2.as_slice()?,
        ask_px: q.3.as_slice()?,
        ask_qty: q.4.as_slice()?,
    })
}

fn trades<'a>(t: &'a PyTrades<'_>) -> PyResult<Trades<'a>> {
    Ok(Trades {
        ts: t.0.as_slice()?,
        px: t.1.as_slice()?,
        qty: t.2.as_slice()?,
        side: t.3.as_slice()?,
    })
}

/// Sample the feature engine on a regular time grid.
#[pyfunction]
fn sample_features<'py>(
    py: Python<'py>,
    q: PyQuotes<'py>,
    t: PyTrades<'py>,
    grid_ms: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let (qs, ts) = (quotes(&q)?, trades(&t)?);
    let table = py
        .detach(|| backtest::sample_features(&qs, &ts, grid_ms))
        .map_err(PyValueError::new_err)?;
    let rows = table.ts.len();
    let out = PyDict::new(py);
    out.set_item("ts", table.ts.into_pyarray(py))?;
    out.set_item("x", table.x.into_pyarray(py).reshape([rows, N_FEATURES])?)?;
    out.set_item("mid", table.mid.into_pyarray(py))?;
    out.set_item("spread", table.spread.into_pyarray(py))?;
    out.set_item("sigma_bps", table.sigma_bps.into_pyarray(py))?;
    Ok(out)
}

/// Run one backtest. `config` is an `EngineConfig` as JSON.
#[pyfunction]
fn run_backtest<'py>(
    py: Python<'py>,
    config: &str,
    q: PyQuotes<'py>,
    t: PyTrades<'py>,
    sample_ms: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg: EngineConfig =
        serde_json::from_str(config).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (qs, ts) = (quotes(&q)?, trades(&t)?);
    let r =
        py.detach(|| backtest::run(&cfg, &qs, &ts, sample_ms)).map_err(PyValueError::new_err)?;

    let fills = PyDict::new(py);
    macro_rules! column {
        ($into:expr, $items:expr, $name:literal, $get:expr) => {
            $into.set_item($name, $items.iter().map($get).collect::<Vec<_>>().into_pyarray(py))?
        };
    }
    column!(fills, r.executed, "ts", |e| e.fill.ts);
    column!(fills, r.executed, "side", |e| e.fill.side.sign() as i8);
    column!(fills, r.executed, "px", |e| e.fill.px);
    column!(fills, r.executed, "qty", |e| e.fill.qty);
    column!(fills, r.executed, "maker", |e| e.fill.maker);
    column!(fills, r.executed, "mid", |e| e.mid);
    column!(fills, r.executed, "position", |e| e.position);
    column!(fills, r.executed, "fee", |e| e.booked.fee.to_f64());
    column!(fills, r.executed, "realized", |e| e.booked.realized.to_f64());

    let parents = PyDict::new(py);
    column!(parents, r.parents, "start", |p| p.start);
    column!(parents, r.parents, "side", |p| p.side.sign() as i8);
    column!(parents, r.parents, "qty", |p| p.qty);
    column!(parents, r.parents, "filled", |p| p.filled);
    column!(parents, r.parents, "cost_bps", |p| p.cost_bps);
    column!(parents, r.parents, "benchmark_bps", |p| p.benchmark_bps);
    column!(parents, r.parents, "maker_share", |p| p.maker_share);

    let equity = PyDict::new(py);
    column!(equity, r.equity, "ts", |p| p.ts);
    column!(equity, r.equity, "equity", |p| p.equity);
    column!(equity, r.equity, "position", |p| p.position);
    column!(equity, r.equity, "mid", |p| p.mid);

    let counters = PyDict::new(py);
    counters.set_item("events", r.counters.events)?;
    counters.set_item("decisions", r.counters.decisions)?;
    counters.set_item("orders", r.counters.orders)?;
    counters.set_item("cancels", r.counters.cancels)?;
    for (why, n) in Reject::ALL.iter().zip(r.counters.rejects) {
        counters.set_item(format!("reject_{}", why.name()), n)?;
    }

    let out = PyDict::new(py);
    out.set_item("fills", fills)?;
    out.set_item("parents", parents)?;
    out.set_item("equity", equity)?;
    out.set_item("counters", counters)?;
    out.set_item("ic", r.score.ic)?;
    out.set_item("slope", r.score.slope)?;
    out.set_item("n_scored", r.score.n)?;
    Ok(out)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("FEATURE_NAMES", FEATURE_NAMES.to_vec())?;
    m.add_function(wrap_pyfunction!(sample_features, m)?)?;
    m.add_function(wrap_pyfunction!(run_backtest, m)?)?;
    Ok(())
}
