# Deployment

The live service is one binary, `orpflow-live`, with one configuration file. It needs no API
key and no database server. It places no real orders.

**Nothing is deployed at the moment.** The workflows below run only when started by hand, and
none of them is needed to use the project.

## Run it locally

```bash
make run                  # needs Rust 1.97; http://localhost:8000
docker compose up --build # the same in a container, with a volume for its data
```

`/health` answers 200 as soon as both feeds deliver every symbol. The books start trading after
ten minutes, once the features are warm.

## Deploy on Render

`render.yaml` is a [Blueprint](https://render.com/docs/blueprint-spec): in Render, choose
**New → Blueprint**, pick this repository and apply. It creates the web service
`orp-flow-trading` with a 1 GB disk at `/data`. Render asks for `API_TOKEN` when it creates
the service; for a service that already exists, add it by hand in the dashboard. Without a
token the control endpoints stay switched off.

After that, Render deploys every commit on the linked branch whose CI checks pass, so it needs
`ci.yml` to run on that branch. Commits that only touch documentation, research or `legacy/` do
not deploy. Render restarts the service
when `/live` fails, which means that the process hangs. A feed that is down does not cause
restarts.

The database grows by about 2 MB a day, so the disk lasts for more than a year.

**Coming from the previous version:** the service name and the disk are the same. The old
environment variables (`SYMBOLS`, `INITIAL_BALANCE`, `RISK_*`, `IMBALANCE_THRESHOLD`,
`MIN_CONFIDENCE`) are ignored and can be deleted; their successors live in
`config/live.toml`. The new service writes `/data/orpflow.db` and leaves the old files on
the disk alone.

## Settings

Everything about trading is in `config/live.toml`, which documents each value. The ones most
likely to change:

| Setting | Meaning |
|---|---|
| `symbols` | Must have an entry in `instruments.toml` and a model in `alpha/`. |
| `order_usd`, `window_s` | Size of each parent order and time to complete it. |
| `latency_ms` | Simulated time from an exchange event to the arrival of our order. |
| `[fees]` | Your own fee tier. The base tier is 2 bps maker, 5 bps taker. |
| `[risk]` | Position and order limits, drawdown that trips the kill switch. |
| `[shabbat]` | Location and margins of the weekly pause. Remove the table to disable it. |

Costs are stored without fees, so a new fee tier applies to the whole history. Any other change
to what is measured (thresholds, order size, window, latency, model) starts the statistics of
the affected books over. The older orders stay in the database.

| Environment variable | Default | Meaning |
|---|---|---|
| `PORT` | `8000` | HTTP port |
| `API_TOKEN` | none | Enables `/pause`, `/resume`, `/kill` and `/rearm` |
| `CONFIG` | `config/live.toml` | Instruments and models are read from the same folder |
| `DATA_DIR` | `data/live` (`/data` in the image) | Where `orpflow.db` is kept |
| `RUST_LOG` | `info` | Log filter |
| `HTTPS_PROXY`, `NO_PROXY` | none | Reach Binance through an HTTP proxy |

## HTTP API

| Endpoint | Returns |
|---|---|
| `GET /live` | 200 while the process works. For whoever restarts it |
| `GET /health` | 200 while the service measures: every feed delivers every symbol, and results are being stored. Otherwise 503 |
| `GET /status` | Position, equity, forecast, limits and counters of every book |
| `GET /metrics` | Execution cost, saving and forecast quality of every book |
| `GET /daily` | Mean cost and saving per UTC day and book |
| `GET /parents?limit=100`, `GET /trades?limit=100` | Latest parent orders and fills |
| `GET /metrics/prometheus` | Everything above, plus feed lag and delay, for Prometheus |
| `POST /pause`, `POST /resume` | Close the position and stop; start again |
| `POST /kill`, `POST /rearm` | Kill switch; `resume` does not release it, `rearm` does |

```bash
curl -X POST "$URL/pause" -H "Authorization: Bearer $API_TOKEN"
curl -X POST "$URL/kill" -H "Authorization: Bearer $API_TOKEN" -d '{"book": "BTCUSDT/timed"}'
```

Without a body, a command applies to every book. Control state survives restarts.

## Workflows

| Workflow | When | What |
|---|---|---|
| `ci.yml` | By hand | Format, lint and tests for Rust and Python, image build, vulnerability scan |
| `daily-report.yml` | By hand; meant for once a day | Reads `/daily` and `/metrics`, updates the table in the README |
| `health-check.yml` | By hand; meant for every few minutes | Probes `/health`; after three failures it fails and sends an alert. It restarts nothing |
| `deploy-render.yml` | By hand | Triggers a deploy and waits until the new process is healthy |

Repository secrets, all optional: `RENDER_SERVICE_URL` (defaults to
`https://orp-flow-trading.onrender.com`), `RENDER_DEPLOY_HOOK_URL` for the manual deploy, and
`TELEGRAM_BOT_TOKEN` with `TELEGRAM_CHAT_ID` for the daily summary and alerts.

## When something looks wrong

- **`/health` says 503.** `details` names the cause. A feed with `connected: true` and an old
  `last_message_age_ms` was accepted by Binance and receives nothing, which is what a wrong
  stream address looks like. One old entry in `symbol_age_ms` means that nothing usable comes for
  that symbol: compare its tick and lot size with `instruments.toml`. `database_ok: false` means
  that the disk is full or the database is locked; writes are repeated until they succeed.
- **Healthy, but nothing trades.** `/status` shows why: `warm: false` in the first ten
  minutes after a start or a reconnect, `session` during the weekly pause, `paused`, or
  `killed` with its reason.
- **The daily table says that a book is stopped.** Somebody paused or killed it, or it reached
  the drawdown limit. `rearm` starts it again and measures the drawdown from there.
- **It refuses to start and names a saved account.** The tick or lot size of a contract
  changed. Set `DATA_DIR` to an empty folder, or restore the previous `instruments.toml`.
- **Binance answers HTTP 451.** Its REST API is closed to some locations. The service does not
  use it. The public WebSocket feeds still worked from such a location in December 2026.
