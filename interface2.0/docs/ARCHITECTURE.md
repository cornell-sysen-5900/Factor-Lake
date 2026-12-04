# Interface 2.0 — Architecture

> Branch: `interface-2-0` (clean worktree from `origin/main` `52c0f34`)
> Package: `interface2.0/fl_web/` (self-contained, add-only)

## 1. Design Decisions

1. **Add-only isolation (`interface2.0/`):** Every file created lives inside `interface2.0/`. No existing repository file (`src/`, `app/`, `aws_lambda/`, `tests/`, `DOCS/`, `pyproject.toml`, `uv.lock`, etc.) is modified, ensuring `ENGINE_SOURCES` and `WRDS_ENGINE_SOURCES` hashes remain untouched and existing saved run IDs remain valid. Enforced by `interface2.0/scripts/check_only_new_files.sh`.
2. **Package naming (`fl_web/`):** Named `fl_web/` rather than `app/` so parity and drift tests can import the repository's existing `app/` and `src/` packages cleanly without module shadowing.
3. **WRDS-only new analyses (matching `origin/main`):**
   - New backtests always use `data_mode: "wrds"` with 40 WRDS factors across 8 categories, Semi-annual / Quarterly / Monthly rebalancing, Equal / Market Cap / Rank weighting, Hold size (`Top X%`, `Top N stocks`, or `100%` whole filter), Mixing / Integrating, 4-level GICS filter (`sector`, `industry_group`, `industry`, `sub_industry`), Fossil Fuel ESG filter, Liquidity limit (`No limit`, `20%`, `10%`, `5%`), Volatility targeting (off by default), Trading costs (`0–500 bps`), and Fama-French 5-factor + Momentum Factor Risk regression.
   - Legacy analyses remain **read-only** for opening and comparing older saved analysis IDs from S3. No new Legacy backtests are submitted.
4. **One Lambda behind a function URL (Mangum) with a Self-Invoking Worker:**
   - The deployed app is one Lambda function with a public function URL, the S3 run store, and a role that can be an existing one. `infra/ui_lambda.py` describes it once for both deploy paths (`infra/cdk` and `infra/direct/deploy.py`); see `DEPLOY.md`. Pages are served at the root path; the app also works under an API Gateway stage (`ROOT_PATH`).
   - No per-user state is kept in the function's memory: the sidebar settings, selected factors and recent run IDs travel in a signed cookie (`fl_web/ui_state.py`), so every container gives the same page.
   - A shared-password login (`fl_web/login.py`, signed cookie, on when `FACTOR_LAKE_APP_PASSWORD` is set) stands in front of every route except `/health`, the login page and the static files.
   - `POST /runs` validates inputs against strict allowlists, creates a run record in `RunStore`, async-invokes the same web Lambda (`InvocationType="Event"`) with a worker event payload `{"_worker": "run_backtest", "run_id": ..., "job": ...}`, and returns `run_id` immediately. When the role may not invoke the function itself, the run is done inside that request instead.
   - The worker branch in `fl_web.lambda_handler.handler` calls the **existing** backtest Lambda synchronously (`InvocationType="RequestResponse"`), marks the `RunStore` record `Running in AWS Lambda` when it starts and `Done` / `Failed` when the call returns (a run is `Queued` until then), and records exact errors.
   - `GET /runs/{id}` reads the record from `RunStore` (detecting worker timeouts if elapsed > `WORKER_TIMEOUT_SECONDS`) and returns an HTMX fragment polling with `hx-trigger="every 2s"` until terminal state.
   - `RunStore` is behind a small interface with three implementations, chosen by `FACTOR_LAKE_RUN_STORE`:
     - `InMemoryRunStore` (`memory`) for local `uvicorn` development (background thread worker).
     - `S3RunStore` (`s3`) for AWS: one JSON object per run under `<prefix>/interface2-runs/`, deleted after 24 hours.
     - `DynamoDBRunStore` (`dynamodb`), kept for accounts that prefer a table; neither deploy path creates one.
5. **No chart library:** All Results visualizations (growth of $1 against selectable benchmark, drawdown, yearly returns heatmap, top vs. bottom cohorts, volatility targeting) are rendered as pure server-side SVG in `fl_web/svg_charts.py`.

---

## 2. End-to-End Request Flow

```
Browser (HTMX 2.0.4, Terminal / Modern CSS variables, Server-Side SVG)
   │
   │  POST /runs   (form/JSON validated against allowlists; login cookie required when the login is on)
   ▼
Lambda function URL (public, HTTPS, pages at the root path)
   │
   ▼
Interface 2.0 Web Lambda (Mangum + Worker, timeout up to 15 min)
   ├── HTTP mode (function URL event):
   │     ├── POST /runs -> RunStore.create() -> self-invoke (Event) -> 202 + run_id + polling HTML
   │     ├── GET /runs/{id} -> RunStore.get(id) -> polling HTML (every 2s) or Results redirect/fragment
   │     └── GET /results, /compare, /scoreboard, /data-viewer, /about -> read-only S3 + Jinja2/SVG
   └── Worker mode ({"_worker": "run_backtest", ...}):
         ├── RunStore.update(running: "Running in AWS Lambda")
         ├── invoke  ── RequestResponse ──▶ Existing Backtest Lambda (UNCHANGED)
         │           ◀── result / S3 link ──  (reads WRDS Parquet, caches in S3)
         └── RunStore.update(completed | failed, result/hash/error)
```

---

## 3. Exact Lambda Request & Response Shapes

### 3.1 WRDS Backtest Job (`kind: "backtest"`)
Matches `src/wrds_jobs.build_wrds_job` byte-for-byte (verified by `tests/test_parity.py`):

```json
{
  "kind": "backtest",
  "data_mode": "wrds",
  "wrds_job_version": 1,
  "factors": ["mom_12_1", "f_book_to_price"],
  "factor_directions": {"mom_12_1": "top", "f_book_to_price": "top"},
  "factor_labels": {"mom_12_1": "12-1 Mo Momentum", "f_book_to_price": "Book/Price"},
  "frequency": "quarterly",
  "start_year": 2002,
  "end_year": 2026,
  "initial_aum": 1000.0,
  "top_pct": 10.0,
  "use_market_cap_weight": false,
  "factor_combination": "mixing",
  "restrict_fossil_fuels": false,
  "selected_sectors": [],
  "cohort_pct": null,
  "rebalance_date": null
}
```

Optional keys (included only when active, matching `src/wrds_jobs.py` cache-key rules):
- `"trading_cost_bps"` (`0 < bps <= 500`, omitted for `kind: "ranked"`).
- `"gics_filter": {"level": "sector|industry_group|industry|sub_industry", "codes": [...]}` (mutually exclusive with non-empty `selected_sectors`).
- `"top_n"` (`int >= 1`, sets `"top_pct": null`, omitted for `kind: "cohort"`).
- `"liquidity_limit"` (`20.0 | 10.0 | 5.0`, `kind: "backtest"` only).
- `"vol_target": {"target_pct", "window_days", "estimator", "max_leverage", "borrow_spread_bps"}` (`kind: "backtest"` only, never with `liquidity_limit`; normalized as `src/wrds_vol_target.job_vol_target` does). A job without volatility targeting has no such key, so its saved-result ID is unchanged.

### 3.2 WRDS Cohort, Ranked & Preview Requests
- **Cohort (`kind: "cohort"`):** `cohort_pct` in `(0, 50]`, `top_pct: 10.0`, no `top_n` or `liquidity_limit`.
- **Ranked (`kind: "ranked"`):** `rebalance_date: "YYYY-MM"`, no `trading_cost_bps` or `liquidity_limit`.
- **WRDS Data Preview:** `{"action": "wrds_preview", "request": {"gics_filter": null | {"level": ..., "codes": [...]}}}` -> returns up to 10 distinct companies or `disabled` / `unavailable` status.

### 3.3 Backtest Lambda Response Envelope
- Inline (`<= 5 MB`): `{"status": "ok", "hash": "<64-hex>", "cached": bool, "computed_at": "...", "compute_seconds": float, "size_bytes": int, "result": {...}}`
- Large (`> 5 MB`): `"result_url"` (1-hour HTTPS presigned S3 URL to encoded `{format: 2, job, result}` JSON).
- Error: `{"status": "error", "error_type": "...", "error": "..."}`

---

## 4. File Tree (`interface2.0/`)

```
interface2.0/
├── .gitignore
├── pyproject.toml
├── README.md
├── docs/
│   ├── ARCHITECTURE.md
│   ├── AWS_ACCESS_REQUEST.md
│   └── stress-test-report.md
├── DEPLOY.md                  # The two deploy paths, access, cost
├── scripts/
│   ├── check_only_new_files.sh
│   └── build_lambda.sh
├── fl_web/
│   ├── __init__.py
│   ├── catalog.py             # WRDS 40-factor + GICS + preset allowlists (drift-tested)
│   ├── validation.py          # Allowlist validation + Streamlit-parity WRDS job builder
│   ├── run_store.py           # RunStore interface: InMemoryRunStore, S3RunStore (expiry), DynamoDBRunStore
│   ├── runner.py              # Self-invoking worker + local thread worker
│   ├── storage.py             # Read-only S3 reader (saved analyses, scoreboard, holdings)
│   ├── strategy_io.py         # Strategy JSON export & import (schema_version=1 parity)
│   ├── svg_charts.py          # Pure Python server-side SVG charts (no JS chart library)
│   ├── main.py                # FastAPI app (root_path aware), routes, HTMX fragments
│   ├── lambda_handler.py      # AWS Lambda entrypoint (worker dispatch + Mangum)
│   ├── login.py               # Shared-password login (signed cookie)
│   ├── ui_state.py            # The user's settings in a signed cookie (no server-side session)
│   ├── vol_target.py          # Volatility targeting: the sidebar's state and what Results shows
│   ├── selfcheck.py           # What the Lambda's role may do, for a deployer
│   ├── static/
│   │   ├── theme.css          # Terminal (default) & Modern skins via CSS variables
│   │   └── htmx.min.js        # Pinned HTMX 2.0.4
│   └── templates/             # Jinja2 base, 6 tabs, HTMX partials (all root_path prefixed)
├── infra/
│   ├── ui_lambda.py           # The UI Lambda described once: settings, environment, role policy
│   ├── cdk/                   # CDK app: app.py, cdk.json, requirements.txt, stack.py (Lambda + function URL)
│   └── direct/deploy.py       # boto3 deploy script: same Lambda and URL, existing role, --destroy
└── tests/
    ├── conftest.py
    ├── test_catalog_drift.py
    ├── test_validation.py
    ├── test_parity.py
    ├── test_async_runs.py
    ├── test_rendering.py
    ├── test_prod_prefix.py
    ├── test_function_url.py
    ├── test_s3_run_store.py
    ├── test_login.py
    ├── test_vol_target.py
    ├── test_direct_deploy.py
    └── test_cdk_synth.py
```
