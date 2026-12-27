# Running the live service

`orpflow-live` is a single binary with one configuration file. It reads public market data, needs no API
key and no database server, and never sends a real order.

There is no public instance. Everything below can be run on a laptop.

## Locally

```bash
make run                  # builds the service, then http://localhost:8000
docker compose up --build # the same in a container, with a volume for its data
```

`/health` answers 200 as soon as both feeds deliver every symbol. For the first ten minutes `/status` shows
`warm: false` and no orders, because the features need that much data. After that each of the six paper accounts
works one order a minute. Trading pauses from Friday evening to Saturday evening, São Paulo time. Remove
`[shabbat]` from `config/live.toml` to switch the pause off.

## Settings

`config/live.toml` holds everything about trading and documents each value. These are the most likely to
change:

| Setting | Meaning |
|---|---|
| `symbols` | Each needs an entry in `instruments.toml` and a model in `alpha/` |
| `order_usd`, `window_s` | Size of each parent order and the time to complete it |
| `latency_ms` | Simulated time from an exchange event to the arrival of an order |
| `[fees]` | Fee tier. The base tier is 2 bps maker, 5 bps taker |
| `[risk]` | Position and order limits, and the drawdown that trips the kill switch |
| `[shabbat]` | Location and margins of the weekly pause |

Costs are stored without fees, so a new fee tier applies to the whole history. Any other change to what is
measured (thresholds, order size, window, latency, model) starts the statistics of the affected accounts over.
Older orders stay in the database, which grows by about 2 MB a day.

| Environment variable | Default | Meaning |
|---|---|---|
| `PORT` | `8000` | HTTP port |
| `API_TOKEN` | none | Enables `/pause`, `/resume`, `/kill` and `/rearm` |
| `CONFIG` | `config/live.toml` | Instruments and models are read from the same folder |
| `DATA_DIR` | `data/live` (`/data` in the image) | Where `orpflow.db` is kept |
| `RUST_LOG` | `info` | Log filter |
| `HTTPS_PROXY`, `NO_PROXY` | none | Reach Binance through an HTTP proxy |

## HTTP API

A *book* is one paper account: one symbol traded by one execution policy.

| Endpoint | Returns |
|---|---|
| `GET /` | List of the pages below |
| `GET /live` | 200 while the process works. Meant for whatever restarts it |
| `GET /health` | 200 while the service measures: every feed delivers every symbol and results are being stored. Otherwise 503 |
| `GET /status` | Position, equity, forecast, state and counters of every book |
| `GET /metrics` | Execution cost, saving and forecast quality of every book, as JSON |
| `GET /daily` | Mean cost and saving per UTC day and book |
| `GET /parents?limit=100`, `GET /trades?limit=100` | Latest parent orders and fills |
| `GET /metrics/prometheus` | Equity, position, fills, orders, refusals and mean saving of every book, plus feed lag and delay, for Prometheus |
| `POST /pause`, `POST /resume` | Close the position and stop; start again |
| `POST /kill`, `POST /rearm` | Kill switch. `resume` does not release it, `rearm` does |

```bash
curl -X POST "$URL/pause" -H "Authorization: Bearer $API_TOKEN"
curl -X POST "$URL/kill" -H "Authorization: Bearer $API_TOKEN" -d '{"book": "BTCUSDT/timed"}'
```

Without a body, a command applies to every book. Paused and killed books stay that way after a restart.

## Deploying it on Render

`render.yaml` is a [Blueprint](https://render.com/docs/blueprint-spec): in Render, choose **New → Blueprint**,
pick this repository and apply. It creates the web service `orp-flow-trading` with a 1 GB disk at `/data`, which
lasts for more than a year. Render asks for `API_TOKEN` when it creates the service. Without a token the control
endpoints stay switched off.

Commits do not deploy by themselves (`autoDeployTrigger: "off"`). Render restarts the service when `/live` fails,
which means that the process hangs. A feed that is down does not cause restarts.

Four workflows go with it, all started by hand:

| Workflow | What it does |
|---|---|
| `ci.yml` | Format, lint and tests for Rust and Python, image build, vulnerability scan |
| `deploy-render.yml` | Triggers a deploy and waits until the new process is healthy |
| `health-check.yml` | Probes `/health` three times and sends an alert if all of them fail. It restarts nothing |
| `daily-report.yml` | Reads `/daily` and `/metrics` and updates the table under [live results](#live-results) |

They read the repository secrets `RENDER_SERVICE_URL`, `RENDER_DEPLOY_HOOK_URL` (manual deploy), and
`TELEGRAM_BOT_TOKEN` with `TELEGRAM_CHAT_ID` (summary and alerts, optional).

### Live results

<!-- METRICS_START -->
No live results have been published.
<!-- METRICS_END -->

## Troubleshooting

- **`/health` says 503.** `details` names the cause. A feed with `connected: true` and an old
  `last_message_age_ms` was accepted by Binance but receives nothing, which is what a wrong stream address looks
  like. One old entry in `symbol_age_ms` means that nothing usable arrives for that symbol: compare its tick and
  lot size with `instruments.toml`. `database_ok: false` means that the disk is full or the database is locked.
  Writes are repeated until they succeed.
- **Healthy, but nothing trades.** `/status` shows why: `warm: false` in the first ten minutes after a start or a
  reconnect, `session` during the weekly pause, `paused`, or `killed` with its reason.
- **The table of live results says that a book is stopped.** Somebody paused or killed it, or it reached the
  drawdown limit. `rearm` starts it again and measures the drawdown from there.
- **It refuses to start and names a saved account.** The tick or lot size of a contract changed. Set `DATA_DIR` to
  an empty folder, or restore the previous `instruments.toml`.
- **Binance answers HTTP 451.** Its REST API is closed to some locations. The service does not use it. The public
  WebSocket feeds still worked from such a location in December 2026.
