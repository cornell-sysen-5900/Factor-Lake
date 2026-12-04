# Factor-Lake Interface 2.0

A self-contained, server-rendered **FastAPI + Jinja2 + HTMX 2.0.4** web interface and **AWS CDK** serverless deployment for Factor-Lake. Built under the **add-only** rule: every file lives inside `interface2.0/` and never modifies the existing engine, Streamlit app, backtest Lambda, or S3 data.

---

## 1. What Interface 2.0 Is

Interface 2.0 is a lightweight, fast alternative to the Streamlit UI for running and reviewing **WRDS** quantitative factor backtests (2002–2026) and reading/comparing older saved **Legacy** analyses.

### Key Features
- **WRDS-only new analyses** mirroring `origin/main`:
  - 40 WRDS factors across 8 groups with hover tooltips and default directions (*Higher is better* / *Lower is better*)
  - Starter presets (Quality + Value, Momentum + Quality, Low-Vol Value)
  - Semi-annual, Quarterly, and Monthly rebalancing
  - **Weighting:** Equal Weight, Market Cap Weight, or Rank Weight (more money to higher-ranked stocks; needs
    at least one factor)
  - **Hold size:** Top X% of ranked stocks, fixed Top N stocks, or Top 100% (whole filtered universe)
  - **4-level GICS filter:** Sector (11), Industry Group (27), Industry (83), or Sub-Industry (206), plus Fossil Fuel exclusion
  - **Liquidity limit** (20%, 10%, 5% of daily dollar volume) and **Trading costs** (0–500 bps)
  - **Volatility targeting** (off by default): a target of 5–40% a year, the estimation window and estimator, a
    leverage cap of 1.0x, 1.5x or 2.0x and the borrowing spread, as in the Streamlit app. Not combined with a
    liquidity limit yet
  - **Factor Risk** (Fama-French 5-Factor + Momentum Newey-West regression)
  - **Gated WRDS Data Preview** (10-company sample via the existing backtest Lambda). Off by default: rows are
    shown only when this app's `FACTOR_LAKE_WRDS_PREVIEW_APPROVED` is `true` and the Lambda's own flag is on.
    Otherwise the Data Viewer says "WRDS sample rows aren't available yet.", as the Streamlit app does.
- **Read-only Legacy support:** Open and compare older saved Legacy S3 analysis IDs without running new Legacy backtests.
- **No chart library:** Growth of \$1 (with benchmark selector: IWM / IWO / IWN), Drawdown, Yearly Returns Heatmap, and Top vs Bottom Cohorts are rendered as crisp server-side SVG directly from real backtest outputs.
- **Asynchronous execution:** `POST /runs` returns immediately (`202 Accepted`) and the UI polls `GET /runs/{id}` every 2 seconds. The panel shows only what is known (*Queued* → *Running in AWS Lambda* → *Done*, with the seconds elapsed), with exact error reporting, timeout detection, and a one-click **Re-run** button.
- **Strategy JSON Import/Export:** Save and reload complete WRDS strategies (`schema_version: 1`).
- **Two Skins in One Stylesheet** (`fl_web/static/theme.css`, CSS variables):
  - **Terminal** *(default)*: Bloomberg-inspired black background (`#000000`), amber accent (`#ffa028`), monospace typography, square corners, green/red reserved strictly for gains/losses, amber status bar, and `F1`–`F6` tab labels.
  - **Modern**: Clean light/dark-aware (`prefers-color-scheme`) interface with Cornell Red (`#b31b1b`) accents.
  - Switch anytime from the top-right toggle (remembered in the browser via cookie) or override via `?skin=terminal` / `?skin=modern`.

---

## 2. Quick Start (Local Development)

### Prerequisites
- Python **3.12+** (tested on Python 3.12–3.14)
- Optional for live backtests: AWS credentials with permission to invoke the existing Factor-Lake backtest Lambda and read the data S3 bucket. (You can still explore the UI, presets, strategy JSON import/export, and validation without AWS credentials.)

### Install
```bash
cd interface2.0
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Run Locally
```bash
# From inside interface2.0/
uvicorn fl_web.main:app --reload --host 127.0.0.1 --port 8000
```

To connect to your existing AWS backtest Lambda and S3 bucket locally, export the non-secret resource names first (AWS credentials come from your standard AWS CLI profile / SSO session, never from code):
```bash
export FACTOR_LAKE_BACKTEST_LAMBDA="<your-existing-backtest-lambda-name>"
export FACTOR_LAKE_S3_BUCKET="<your-existing-data-bucket>"
export FACTOR_LAKE_S3_PREFIX="factor-lake-data"
export AWS_DEFAULT_REGION="us-east-1"

uvicorn fl_web.main:app --reload --host 127.0.0.1 --port 8000
```

### What You Should See
Open `http://127.0.0.1:8000` in your browser:
- Top bar with the **Terminal / Modern** skin switch and six tabs (`F1 Analysis`, `F2 Results`, `F3 Compare`, `F4 Scoreboard`, `F5 Data Viewer`, `F6 About`).
- Left sidebar with WRDS settings (frequency, weighting, combination, fossil fuel filter, 4-level GICS filter, hold size, liquidity limit, volatility targeting, trading costs, year range, initial AUM, and **Clear Parameters**).
- Main workspace with starter presets, 40 factor pills grouped by category, direction toggles, Strategy JSON import/export, and the sticky **Run Backtest** bar at the bottom (disabled with a visible reason until at least one factor is selected or Hold is set to Top 100%).

---

## 3. How to Use It (Analyst Guide)

### Building a Strategy
1. Open **F1 Analysis**.
2. Choose a **Starter Preset** (e.g., *Quality + Value*) or click individual factor pills across the 8 groups. Hover any pill to read its definition.
3. For each selected factor, toggle **Higher is better** (`top`) or **Lower is better** (`bottom`).
4. Adjust sidebar parameters: rebalancing frequency, Equal / Market Cap / Rank weighting, Mixing vs. Integrating, fossil fuel exclusion, 4-level GICS filter, hold size (Top X% / Top N / Top 100%), liquidity limit, volatility targeting, trading costs, and start/end year.
5. Optionally enter a **Run Name** and **Notes** in the sticky bottom bar.

### Running a Backtest
1. Click **Run Backtest**. The request is validated against strict allowlists before reaching AWS.
2. A live progress panel polls `GET /runs/{id}` every 2 seconds and shows **Queued → Running in AWS Lambda → Done** with the seconds elapsed. The backtest Lambda reports no progress while it runs, so there are no finer stages.
3. If the backtest Lambda returns an error or times out, the exact message is displayed alongside a **Re-run** button.
4. On completion, the page automatically redirects to **F2 Results**.

### Reading Results
- **Saved-Run Tabs:** Up to 5 recent runs (newest first) appear at the top of Results, plus an **Open Saved ID** box for loading any WRDS or read-only Legacy analysis from S3.
- **Settings Strip:** Exact factors, directions, frequency, weighting, filters, hold size, and costs behind the active run.
- **KPI Strip:** CAGR, Sharpe Ratio, Max Drawdown, Win Rate, and Information Ratio (with benchmark comparisons).
- **SVG Charts:**
  - *Growth of \$1* with an HTMX benchmark selector (**IWM** / **IWO** / **IWN**) and optional pre-cost overlay.
  - *Drawdown* curve.
  - *Yearly / Period Returns Heatmap*.
  - *Top vs Bottom Cohorts* (on-demand button) and *Ranked Stocks* table for any rebalance date.
- **Factor Risk & Liquidity:** Fama-French 5-Factor + Momentum exposures/t-stats and cash drag under the liquidity limit.
- **Volatility Targeting** (runs with it): realized volatility with and without targeting, average exposure,
  rebalances at the cap and borrowing cost; a with/without table; a chart of volatility against the target and of
  the exposure; and tables by year and by rebalance. The setting is on the Results line and in Compare.

### Comparing Runs
Open **F3 Compare**, enter 2 to 4 run IDs (from your session or saved WRDS/Legacy S3 IDs), and click **Compare** to view their settings and KPIs side by side. Green marks the best value in each row (ties are all green; none when every analysis ties), as in the Streamlit app. There is no Compare chart yet.

### Exporting and Importing a Strategy File
- **Export:** On **F1 Analysis**, click **Export JSON** to download `factor_lake_strategy.json` (`schema_version: 1`).
- **Import:** Upload or POST a valid WRDS strategy JSON file to restore all factors, directions, sidebar settings, name, and notes. (Legacy strategy files are rejected with a clear message.)

---

## 4. FastAPI Guide (Maintainer Reference)

### Project Layout
```text
interface2.0/
├── .gitignore                 # Ignores build/, .venv/, cdk.out/, caches
├── pyproject.toml             # Self-contained dependencies & ruff/pytest config
├── README.md                  # This guide
├── docs/
│   ├── ARCHITECTURE.md        # End-to-end flow, request/response shapes, IAM
│   ├── AWS_ACCESS_REQUEST.md  # What an admin must add in the class account, as policy JSON
│   └── stress-test-report.md  # Mocked stress-test results across all 40 factors
├── fl_web/                    # Python package (renamed from app/ to avoid clash)
│   ├── catalog.py             # 40 WRDS factors, presets, GICS, allowlists
│   ├── gics_data.json         # Exported 4-level GICS hierarchy
│   ├── validation.py          # Strict allowlist validator & WRDS job builder
│   ├── run_store.py           # RunStore ABC + InMemoryRunStore + S3RunStore + DynamoDBRunStore
│   ├── runner.py              # BacktestLambdaInvoker + RunCoordinator
│   ├── storage.py             # ReadOnlyS3Store (WRDS & Legacy saved analyses)
│   ├── strategy_io.py         # Strategy JSON v1 export/import
│   ├── svg_charts.py          # Pure-Python server-side SVG chart generators
│   ├── main.py                # FastAPI factory, routes, HTMX partials, url()
│   ├── lambda_handler.py      # AWS Lambda entrypoint (worker + Mangum)
│   ├── login.py               # Shared-password login (signed cookie)
│   ├── ui_state.py            # The user's settings in a signed cookie (no server-side session)
│   ├── vol_target.py          # Volatility targeting: the sidebar's state and what Results shows
│   ├── selfcheck.py           # What the Lambda's role may do, for a deployer
│   ├── static/theme.css       # Terminal & Modern skins via CSS variables
│   └── templates/             # Jinja2 pages + partials/
├── DEPLOY.md                  # The two deploy paths, access, cost
├── infra/
│   ├── ui_lambda.py           # The UI Lambda described once, for both deploy paths
│   ├── cdk/                   # AWS CDK app (app.py, stack.py, cdk.json, requirements.txt)
│   └── direct/deploy.py       # boto3 deploy script (no CloudFormation, existing role)
├── scripts/
│   ├── build_lambda.sh        # Builds Linux x86_64 Lambda bundle into build/
│   └── check_only_new_files.sh# Enforces the add-only rule under interface2.0/
└── tests/                     # Unit, drift, parity, async, function URL, login, deploy, CDK synth tests
```

### Route List
| Method & Path | Purpose |
|---|---|
| `GET /health` | Health check returning version, `root_path`, the run store, whether the login is on, and the Lambda config flag. Always open |
| `GET /login`, `POST /login`, `POST /logout` | Shared-password login (only when `FACTOR_LAKE_APP_PASSWORD` is set) |
| `GET /` | **F1 Analysis** page (strategy builder) |
| `GET /results` | **F2 Results** page (`?run_id=...&bench=benchmark\|growth\|value`) |
| `GET /compare` | **F3 Compare** page (side-by-side runs) |
| `GET /scoreboard` | **F4 Scoreboard** page: every saved WRDS analysis ranked like the Streamlit scoreboard (`?rank_by=sharpe\|cagr\|outperformance\|max_drawdown\|volatility\|win_rate\|total_return\|final_value`, `&source=wrds\|all`, `&show=all`, `&refresh=1`) |
| `GET /data-viewer` | **F5 Data Viewer** page (gated 10-company WRDS preview) |
| `GET /about` | **F6 About** page (methodology & 40-factor reference) |
| `POST /runs` | Validate strategy, create run record, dispatch async worker (`202 Accepted`) |
| `GET /runs/{run_id}` | Poll run stage/status (JSON or HTMX fragment; `HX-Redirect` on complete) |
| `POST /runs/{run_id}/rerun` | Re-submit an existing/failed/timed-out run's job (`202 Accepted`) |
| `POST /partials/sidebar` | Update sidebar settings; returns updated sidebar + triggers `runbar-refresh` |
| `POST /partials/factors/add` | Add a factor pill with its default direction |
| `POST /partials/factors/remove` | Remove a factor pill |
| `POST /partials/factors/direction` | Toggle a factor between `top` and `bottom` |
| `POST /partials/factors/preset` | Apply a starter preset |
| `POST /partials/clear` | Reset parameters while preserving saved runs |
| `GET /partials/runbar` | Refresh sticky Run bar enabled/disabled state |
| `GET /partials/results/growth` | Swap benchmark SVG on Growth of \$1 chart |
| `POST /partials/results/{run_id}/cohort` | Compute & render Top vs Bottom cohort SVG |
| `POST /partials/results/{run_id}/ranked` | Fetch & render ranked stocks table for a rebalance date |
| `POST /partials/results/open` | Load a saved WRDS or Legacy S3 analysis ID read-only |
| `POST /partials/compare/update` | Update Compare slots |
| `POST /partials/preview` | Request gated 10-company WRDS preview |
| `GET /strategy/export` | Download current strategy as `factor_lake_strategy.json` |
| `POST /strategy/import` | Validate & load a WRDS strategy JSON file |

### How Templates, HTMX Fragments, and the Root Path Fit Together
- `create_app()` registers a Jinja2 global `url(path)` that prepends `ROOT_PATH` (empty behind a function URL; `/prod` behind an API Gateway stage) to every link, form `action`, static asset `src`, `hx-get`, `hx-post`, and `HX-Redirect` header.
- Full pages extend `base.html`, which pins HTMX at `2.0.4` (`htmx.org@2.0.4`).
- Interactive controls swap only their local partial (`partials/sidebar.html`, `partials/factors.html`, `partials/runbar.html`, `partials/run_status.html`, `partials/ranked_table.html`, `partials/preview_table.html`).

### How to Add a New Screen or Factor
- **New Screen:** Add a template in `fl_web/templates/`, add a `@app.get("/your-screen")` route in `fl_web/main.py`, append the tab entry in `base_ctx()`, and add the route to `tests/test_rendering.py` and `tests/test_prod_prefix.py`.
- **New Factor:** Interface 2.0 mirrors `app/streamlit_config.py`. If the core repo adds a new WRDS factor, update `fl_web/catalog.py` (label, column, group, tooltip, default direction) and run `pytest tests/test_catalog_drift.py` to confirm zero drift.

---

## 5. AWS Deployment

> **Note:** Do not deploy until explicitly approved. Nothing has been deployed yet.

In AWS the app is **one Lambda function behind a public function URL**, with run records in the data bucket under
`<prefix>/interface2-runs/` and an optional shared-password login (off by default; turn it on before production).
There is no API Gateway and no DynamoDB table. It never
creates or changes the backtest Lambda, the data bucket or the market data.

There are two ways to deploy the same function, and only one deployment may be live at a time:

- **Direct script** (`infra/direct/deploy.py`): boto3 only, with an existing role. For keys that cannot use
  CloudFormation or IAM.
- **CDK** (`infra/cdk/`): CloudFormation, with an existing role or one the stack creates.

**[DEPLOY.md](DEPLOY.md)** has the commands, how to switch between the paths, the exact access each needs, and the
cost (under \$1 a month at class usage).

### Smoke Tests with `curl`
After a deploy prints the URL (`https://<id>.lambda-url.<region>.on.aws/`):
```bash
APP="https://<id>.lambda-url.<region>.on.aws"

# 1. Health check (open without the login; reports root_path, the run store and whether the login is on)
curl -sS "$APP/health"

# 2. Home page without signing in (303 to /login when the login is on)
curl -sS -o /dev/null -w "%{http_code}\n" "$APP/"

# 3. API call without signing in (401 with a readable "detail" message)
curl -sS -i -X POST "$APP/runs" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{"factors": []}'
```

### Reading Logs
```bash
aws logs tail "/aws/lambda/<UI function name>" --follow
```

---

## 6. Configuration & Environment Variables

No AWS keys, tokens, or secrets are stored in code, tests, logs, or this README.

| Variable | Default | Description |
|---|---|---|
| `ROOT_PATH` | `""` | URL prefix. Empty behind a function URL (pages at the root); set it to the stage (e.g. `/prod`) only behind an API Gateway stage |
| `FACTOR_LAKE_BACKTEST_LAMBDA` | `""` | Name of the existing backtest Lambda to invoke |
| `FACTOR_LAKE_S3_BUCKET` | `""` | Name of the existing read-only S3 data bucket |
| `FACTOR_LAKE_S3_PREFIX` | `factor-lake-data` | S3 key prefix for saved analyses & scoreboard |
| `FACTOR_LAKE_RUN_STORE` | `memory` | Where run records are kept: `memory` (one process), `s3` (objects under `<prefix>/interface2-runs/`, deleted after 24 hours) or `dynamodb` |
| `RUNS_TABLE_NAME` | `""` | DynamoDB table name, for `FACTOR_LAKE_RUN_STORE=dynamodb` only |
| `FACTOR_LAKE_WRDS_PREVIEW_APPROVED` | `""` (off) | `true` lets the Data Viewer ask the Lambda for sample rows |
| `FACTOR_LAKE_APP_PASSWORD` | `""` (login off) | Shared password for the login page. A deploy path sets it in the Lambda's environment when you ask for the login; never in code |
| `AWS_DEFAULT_REGION` | `us-east-1` | AWS region for boto3 clients |
| `AWS_LAMBDA_FUNCTION_NAME` | *(set by AWS)* | Used by `RunCoordinator` to self-invoke in AWS |

---

## 7. Testing

All tests live inside `interface2.0/tests/` and use **mocks only** (0 real AWS Lambda calls):

```bash
cd interface2.0

# Lint
ruff check fl_web tests infra

# Full test suite (validation, catalog drift, Streamlit parity, async lifecycle,
# rendering, skin switching, function URL and /prod prefix, login, S3 run store,
# the direct deploy script against fake AWS clients, and CDK synth)
pytest

# Verify the add-only rule before every commit
./scripts/check_only_new_files.sh
```

See [docs/stress-test-report.md](docs/stress-test-report.md) for the mocked stress-test report covering all 40 WRDS factors, invalid inputs, saved-run limits, repeated runs, and slow/failing/timed-out Lambdas.

---

## 8. Troubleshooting

- **Links or HTMX requests return 404 behind an API Gateway stage:** A function URL serves pages at the root and needs no `ROOT_PATH`. Behind a stage, set `ROOT_PATH` to the stage (e.g. `/prod`), and make sure new templates use `{{ url('/path') }}` rather than hard-coded `/path`.
- **Every page redirects to `/login`:** `FACTOR_LAKE_APP_PASSWORD` is set, so the login is on. `/health` shows `"login": true`.
- **A run takes the whole request and then shows Done:** the function's role may not invoke the function itself, so the run was done inside the `POST /runs` request. `deploy.py --check` reports it.
- **Request time limits:** A function URL waits as long as the Lambda runs (up to 15 minutes). Behind API Gateway the limit is 29 seconds, which the synchronous fragments (`/partials/results/{id}/cohort` or `/ranked`) can reach on a cold start.
- **Worker stuck in `running`:** `RunCoordinator.get_run()` automatically transitions runs that exceed `worker_timeout_seconds` (default 900s) to `timeout` and presents a **Re-run** button.
- **CORS errors:** Interface 2.0 serves HTML and HTMX fragments from the same origin, so CORS headers are not required for browser usage. If you call `/runs` from an external origin, add FastAPI `CORSMiddleware` scoped to that origin.
- **IAM `AccessDeniedException`:** Run `python infra/direct/deploy.py --check --function-name <UI function name>`; it lists what the function's role may do. [DEPLOY.md](DEPLOY.md), under Access, lists what it needs.

---

## 9. Known Limitations & What Is Not Yet Verified

- **Settings are kept in the browser:** The sidebar settings, selected factors and the IDs of recent runs travel in one signed cookie (`fl_state`, see `fl_web/ui_state.py`), so every Lambda container shows the same page. Clearing the browser's cookies resets them. Strategy JSON export/import and saved S3 analysis IDs provide durable sharing.
- **Not yet verified against live AWS:**
  - A live deploy by either path (the direct script or `cdk deploy`) and a smoke test of the function URL.
  - End-to-end invocation of the real Factor-Lake backtest Lambda and real S3 bucket reads (0 live Lambda calls were made per policy; all parity and lifecycle checks used mocks and direct comparisons against `src/wrds_jobs.py` and `app/streamlit_config.py`).
  - Browser visual inspection of the deployed URL (local rendering, function URL events and stage prefixing are verified by automated tests).
