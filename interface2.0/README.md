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
- Left sidebar with WRDS settings (frequency, weighting, combination, fossil fuel filter, 4-level GICS filter, hold size, liquidity limit, trading costs, year range, initial AUM, and **Clear Parameters**).
- Main workspace with starter presets, 40 factor pills grouped by category, direction toggles, Strategy JSON import/export, and the sticky **Run Backtest** bar at the bottom (disabled with a visible reason until at least one factor is selected or Hold is set to Top 100%).

---

## 3. How to Use It (Analyst Guide)

### Building a Strategy
1. Open **F1 Analysis**.
2. Choose a **Starter Preset** (e.g., *Quality + Value*) or click individual factor pills across the 8 groups. Hover any pill to read its definition.
3. For each selected factor, toggle **Higher is better** (`top`) or **Lower is better** (`bottom`).
4. Adjust sidebar parameters: rebalancing frequency, Equal / Market Cap / Rank weighting, Mixing vs. Integrating, fossil fuel exclusion, 4-level GICS filter, hold size (Top X% / Top N / Top 100%), liquidity limit, trading costs, and start/end year.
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
│   ├── static/theme.css       # Terminal & Modern skins via CSS variables
│   └── templates/             # Jinja2 pages + partials/
├── infra/                     # AWS CDK Python stack
│   ├── app.py
│   ├── stack.py
│   ├── cdk.json
│   └── requirements.txt
├── scripts/
│   ├── build_lambda.sh        # Builds Linux x86_64 Lambda bundle into build/
│   └── check_only_new_files.sh# Enforces the add-only rule under interface2.0/
└── tests/                     # Unit, drift, parity, async, /prod, CDK synth tests
```

### Route List
| Method & Path | Purpose |
|---|---|
| `GET /health` | Health check returning version, `root_path`, and Lambda config flag |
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

### How Templates, HTMX Fragments, and `/prod` Fit Together
- `create_app()` registers a Jinja2 global `url(path)` that prepends `ROOT_PATH` (e.g., `/prod`) to every link, form `action`, static asset `src`, `hx-get`, `hx-post`, and `HX-Redirect` header.
- Full pages extend `base.html`, which pins HTMX at `2.0.4` (`htmx.org@2.0.4`).
- Interactive controls swap only their local partial (`partials/sidebar.html`, `partials/factors.html`, `partials/runbar.html`, `partials/run_status.html`, `partials/ranked_table.html`, `partials/preview_table.html`).

### How to Add a New Screen or Factor
- **New Screen:** Add a template in `fl_web/templates/`, add a `@app.get("/your-screen")` route in `fl_web/main.py`, append the tab entry in `base_ctx()`, and add the route to `tests/test_rendering.py` and `tests/test_prod_prefix.py`.
- **New Factor:** Interface 2.0 mirrors `app/streamlit_config.py`. If the core repo adds a new WRDS factor, update `fl_web/catalog.py` (label, column, group, tooltip, default direction) and run `pytest tests/test_catalog_drift.py` to confirm zero drift.

---

## 5. AWS Deployment with CDK

> **Note:** Do not deploy until explicitly approved. Interface 2.0's CDK stack creates **only** its own DynamoDB table, Web/Worker Lambda, and API Gateway REST API. It never creates or modifies the existing backtest Lambda or S3 data bucket.

### Prerequisites
- AWS CLI v2 configured for the target account (`aws sts get-caller-identity`)
- Node.js 18+ and AWS CDK CLI (`npm install -g aws-cdk`)
- Python 3.12+ with `pip` (no Docker required; `build_lambda.sh` installs `manylinux2014_x86_64` wheels directly)

### Required CDK Context Values
Never hard-code account-specific values. Pass them via `-c` flags (or a local, git-ignored `cdk.context.json`):
- `stack_name` — CloudFormation stack name (e.g., `FactorLakeInterface2Stack`)
- `backtest_lambda_name` — Exact name of the **existing** Factor-Lake backtest Lambda
- `data_bucket` — Exact name of the **existing** S3 data bucket
- `data_prefix` — S3 key prefix (default: `factor-lake-data`)
- `stage_name` — API Gateway stage (default: `prod`)
- `reserved_concurrency` — Lambda reserved concurrency limit (default: `5`)
- `throttle_rate_limit` / `throttle_burst_limit` — API Gateway stage throttle (default: `20` / `40`)
- `lambda_timeout_minutes` — Web/Worker Lambda timeout, 1–15 minutes (default: `15`)
- `preview_approved` — `true` sets `FACTOR_LAKE_WRDS_PREVIEW_APPROVED=true` on the Web Lambda, after the
  preview is approved (default: off; see `DOCS/WRDS_DATA_PREVIEW_ADMIN.md`)

### Build the Lambda Bundle
```bash
cd interface2.0
./scripts/build_lambda.sh
```
This installs Linux `x86_64` wheels (`fastapi`, `jinja2`, `mangum`) and copies `fl_web/` into `interface2.0/build/` (git-ignored).

### Bootstrap, Diff, and Deploy
```bash
cd interface2.0/infra
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# One-time per AWS account/region (skip if already bootstrapped)
cdk bootstrap

# Review exact CloudFormation changes
cdk diff \
  -c stack_name=FactorLakeInterface2 \
  -c backtest_lambda_name=<EXISTING_BACKTEST_LAMBDA> \
  -c data_bucket=<EXISTING_DATA_BUCKET>

# Deploy
cdk deploy \
  -c stack_name=FactorLakeInterface2 \
  -c backtest_lambda_name=<EXISTING_BACKTEST_LAMBDA> \
  -c data_bucket=<EXISTING_DATA_BUCKET>
```

### Smoke Tests with `curl`
After `cdk deploy` prints `ApiUrl` (e.g., `https://<api-id>.execute-api.us-east-1.amazonaws.com/prod/`):
```bash
API="https://<api-id>.execute-api.us-east-1.amazonaws.com/prod"

# 1. Health check (confirms root_path="/prod")
curl -sS "$API/health"

# 2. Home page HTML (confirms 200 and /prod/ links)
curl -sS -o /dev/null -w "%{http_code}\n" "$API/"

# 3. Validation check (returns 422 with a readable "detail" message)
curl -sS -i -X POST "$API/runs" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{"factors": []}'
```

### Reading Logs
```bash
aws logs tail "/aws/lambda/FactorLakeInterface2-web" --follow
```

### Estimated Monthly Cost (Light Academic / Analyst Usage)
Assuming ~5,000 page/fragment requests and ~200 backtest runs per month:
- **API Gateway REST API:** ~\$0.02/month (\$3.50 per million requests)
- **Web/Worker Lambda (512 MB):** ~\$0.00–\$0.20/month (mostly within AWS Free Tier)
- **DynamoDB (On-Demand + TTL):** ~\$0.01/month (tiny run records, auto-expired after 24h)
- **Total Interface 2.0 overhead:** **< \$1/month** (excludes the existing backtest Lambda and S3 storage).

### Fallback Mode (`event_s3_poll`)
If your AWS account restricts DynamoDB creation or Lambda self-invocation, set `RUN_MODE=event_s3_poll`. In that mode, `POST /runs` invokes the existing backtest Lambda with `InvocationType="Event"` directly. Note that **error reporting is weaker** in fallback mode because async Lambda errors do not return synchronously to the run record.

### Rollback and Destroy
- **Rollback:** Re-deploy the previous git commit with `cdk deploy`, or roll back the CloudFormation stack in the AWS Console.
- **Destroy:** Removes only Interface 2.0's API Gateway, Web Lambda, and DynamoDB table (never touches the existing backtest Lambda or S3 bucket):
```bash
cdk destroy \
  -c stack_name=FactorLakeInterface2 \
  -c backtest_lambda_name=<EXISTING_BACKTEST_LAMBDA> \
  -c data_bucket=<EXISTING_DATA_BUCKET>
```

---

## 6. Configuration & Environment Variables

No AWS keys, tokens, or secrets are stored in code, tests, logs, or this README.

| Variable | Default | Description |
|---|---|---|
| `ROOT_PATH` | `""` (AWS: `/prod`) | URL prefix for API Gateway stage routing |
| `FACTOR_LAKE_BACKTEST_LAMBDA` | `""` | Name of the existing backtest Lambda to invoke |
| `FACTOR_LAKE_S3_BUCKET` | `""` | Name of the existing read-only S3 data bucket |
| `FACTOR_LAKE_S3_PREFIX` | `factor-lake-data` | S3 key prefix for saved analyses & scoreboard |
| `FACTOR_LAKE_RUN_STORE` | `memory` | Where run records are kept: `memory` (one process), `s3` (objects under `<prefix>/interface2-runs/`, deleted after 24 hours) or `dynamodb` |
| `RUNS_TABLE_NAME` | `""` | DynamoDB table name, for `FACTOR_LAKE_RUN_STORE=dynamodb` only |
| `FACTOR_LAKE_WRDS_PREVIEW_APPROVED` | `""` (off) | `true` lets the Data Viewer ask the Lambda for sample rows |
| `RUN_MODE` | `worker` | `worker` (self-invoking Lambda / local thread) or `event_s3_poll` |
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
# rendering, skin switching, /prod prefix, and CDK synth)
pytest

# Verify the add-only rule before every commit
./scripts/check_only_new_files.sh
```

See [docs/stress-test-report.md](docs/stress-test-report.md) for the mocked stress-test report covering all 40 WRDS factors, invalid inputs, saved-run limits, repeated runs, and slow/failing/timed-out Lambdas.

---

## 8. Troubleshooting

- **Links or HTMX requests return 404 under `/prod`:** Ensure `ROOT_PATH=/prod` is set in the Lambda environment (CDK sets this automatically) and that all new templates use `{{ url('/path') }}` rather than hard-coded `/path`.
- **API Gateway 29-second timeout (`504 Endpoint request timed out`):** Normal `POST /runs` returns in milliseconds because execution happens in the async worker. If a synchronous fragment (`/partials/results/{id}/cohort` or `/ranked`) approaches 29 seconds on a cold start, retry once the backtest Lambda is warm.
- **Worker stuck in `running`:** `RunCoordinator.get_run()` automatically transitions runs that exceed `worker_timeout_seconds` (default 900s) to `timeout` and presents a **Re-run** button.
- **CORS errors:** Interface 2.0 serves HTML and HTMX fragments from the same API Gateway origin, so CORS headers are not required for browser usage. If you call `/runs` from an external origin, add FastAPI `CORSMiddleware` scoped to that origin.
- **IAM `AccessDeniedException`:** Verify the CDK context `backtest_lambda_name` and `data_bucket` match the exact names in the target region, and confirm the account allows `lambda:InvokeFunction` on self and DynamoDB table creation.

---

## 9. Known Limitations & What Is Not Yet Verified

- **Session state in Lambda:** UI builder state (selected factors, sidebar settings, active saved-run tabs) is kept in an in-memory session dict per Lambda container (`fl_sid` cookie). While completed run records persist in DynamoDB (24h TTL), a cold container start resets the form builder state. Strategy JSON export/import and saved S3 analysis IDs provide durable sharing.
- **Not yet verified against live AWS:**
  - Live `cdk deploy` and live API Gateway `/prod` smoke test in the target AWS account.
  - End-to-end invocation of the real Factor-Lake backtest Lambda and real S3 bucket reads (0 live Lambda calls were made per policy; all parity and lifecycle checks used mocks and direct comparisons against `src/wrds_jobs.py` and `app/streamlit_config.py`).
  - Browser visual inspection of the deployed `/prod` URL (local rendering and `/prod` URL prefixing are verified by automated tests).
