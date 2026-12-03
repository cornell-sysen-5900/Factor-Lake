# Factor-Lake Interface 2.0 — Stress-Test Report

**Date:** 2026-12-03
**Branch:** `interface-2-0` (based on `origin/main` `52c0f34`)
**Real AWS Lambda Calls Made:** **0** (all scenarios exercised using deterministic mocks in `interface2.0/tests/fakes.py`)

---

## 1. Test Coverage Matrix

| Stress Dimension | Scenario Tested | Verification Test | Result |
|---|---|---|---|
| **All 40 WRDS Factors** | Every factor in `WRDS_FACTOR_METADATA` (8 groups: Momentum, Value, Profitability, Quality, Growth, Risk/Volatility, Liquidity, Size) validated through `validate_and_build_wrds_job` | `tests/test_validation.py::test_every_wrds_factor_validates` (40 parametrized cases) | **PASS (40/40)** |
| **Catalog Drift** | Factor labels, columns, groups, default directions, calendar bounds (`2002–2026`), frequencies (`semiannual`, `quarterly`, `monthly`), liquidity limits (`20/10/5%`), and 4-level GICS hierarchy (11/27/83/206) compared against `origin/main` | `tests/test_catalog_drift.py` (3 tests) | **PASS (3/3)** |
| **Streamlit Parity** | Lambda request bodies built by `fl_web.validation.validate_and_build_wrds_job` compared byte-for-byte against `src.wrds_jobs.build_wrds_job` across multi-factor, Top N, Top 100% whole filter, 4-level GICS, liquidity limit, trading costs, cohort, and ranked jobs | `tests/test_parity.py` (5 parametrized cases) | **PASS (5/5)** |
| **Data Modes** | New WRDS analyses across all 3 frequencies (`semiannual`, `quarterly`, `monthly`); Legacy mode blocked for new runs and Strategy JSON import (`422`); saved Legacy S3 IDs opened read-only in Results and compared side-by-side against WRDS runs | `tests/test_validation.py`, `tests/test_rendering.py::test_readonly_legacy_saved_analysis_open_and_compare` | **PASS** |
| **Bad / Hostile Inputs** | Unknown factor names, invalid directions, out-of-range years (`<2002` / `>2026` / `start > end`), invalid frequencies, invalid factor combinations, invalid liquidity limits, out-of-range trading costs (`<0` / `>500`), invalid GICS levels/codes, NaN/Inf/negative AUM, empty factors when hold `< 100%`, >64 KB strategy JSON, Legacy strategy JSON | `tests/test_validation.py`, `tests/test_rendering.py::test_strategy_export_and_import_roundtrip` | **PASS** |
| **Saved-Run Limits** | Submitting 6 runs in one session; verifies newest-first ordering and hard cap of 5 saved-run tabs (oldest automatically evicted) | `tests/test_async_runs.py::test_same_settings_run_twice_and_max_five_saved_runs` | **PASS** |
| **Repeated Identical Settings** | Submitting the exact same WRDS job 6 times in a row; verifies each submission gets a distinct `run_id` and records completion cleanly without overwriting prior run records | `tests/test_async_runs.py::test_same_settings_run_twice_and_max_five_saved_runs` | **PASS** |
| **Slow Lambda** | Gated mock Lambda holding `invoke_job` open; verifies `POST /runs` returns `202` immediately, `GET /runs/{id}` renders `hx-trigger="every 2s"` while running, and transitions to `HX-Redirect: /results?run_id=...` upon completion | `tests/test_async_runs.py::test_slow_lambda_polls_every_2s_then_completes` | **PASS** |
| **Failing Lambda** | Mock Lambda raising `BacktestInvocationError("WRDS parquet missing for 2026-09")`; verifies exact error surfaces in UI, polling stops (`every 2s` removed), and clicking **Re-run Strategy** (`POST /runs/{id}/rerun`) succeeds once fixed | `tests/test_async_runs.py::test_failed_lambda_records_exact_error_and_supports_rerun` | **PASS** |
| **Worker Never Finishes (Timeout)** | Simulated vanished worker (`background_launcher=lambda fn: None`) with short `worker_timeout_seconds`; verifies `GET /runs/{id}` transitions the record to `status="timeout"` and renders a clear timeout alert with a **Re-run Strategy** button | `tests/test_async_runs.py::test_worker_never_finishes_transitions_to_timeout_state` | **PASS** |
| **Self-Invoking Worker** | Verifies `RunCoordinator` emits `{"_worker": "run_backtest", "run_id": ..., "job": ...}` to `self_lambda_name` and `fl_web.lambda_handler.handler` dispatches it to `execute_worker`. (The `event_s3_poll` mode this row also covered was removed: it never read a result back.) | `tests/test_async_runs.py` (1 test) | **PASS (1/1)** |
| **`/prod` Stage Prefix** | Every page (`/`, `/results`, `/compare`, `/scoreboard`, `/data-viewer`, `/about`) and HTMX partial inspected via regex for `href`, `action`, `src`, `hx-get`, `hx-post`, and `HX-Redirect` under `root_path="/prod"` | `tests/test_prod_prefix.py` | **PASS** |
| **Skins & Server-Side SVG** | Terminal (default) and Modern skins via CSS variables (`?skin=` override + cookie), HTMX pinned at `2.0.4`, no Plotly/Chart.js, server-side `<svg>` charts for Growth of \$1 (with benchmark switch), Drawdown, Heatmap, and Cohorts | `tests/test_rendering.py` | **PASS** |
| **CDK Infrastructure Synthesis** | Verifies `FactorLakeInterface2Stack` synthesizes DynamoDB `PAY_PER_REQUEST` + TTL, Lambda 15-min timeout + reserved concurrency + `ROOT_PATH=/prod`, API Gateway `/prod` stage throttle + `cloud_watch_role=False`, 0 new S3 buckets, and least-privilege IAM (no `s3:PutObject`/`s3:DeleteObject`) | `tests/test_cdk_synth.py` + `cdk synth` CLI | **PASS** |

---

## 2. Issues Found & Fixed During Testing

1. **Legacy Saved Analysis Template Guard (`fl_web/templates/results.html`):** Older saved Legacy jobs loaded from S3 do not include a `factor_labels` dictionary. `test_readonly_legacy_saved_analysis_open_and_compare` caught a Jinja2 `UndefinedError` on `job.factor_labels.get(...)`. Fixed by safely defaulting `job.get('factor_labels') or {}` and `job.get('factor_directions') or {}`.
2. **Completed Run Status Link (`fl_web/templates/partials/run_status.html`):** When a run completes synchronously (e.g., cached or local fast run) before the initial `202` response renders, the status card now renders a direct `{{ url('/results?run_id=' ~ run.run_id) }}` link so `/prod` prefixing and fallback navigation always work.

---

## 3. Unverified Live-AWS Items (Deferred Until Deploy Approval)

- Live `cdk deploy` into the target AWS account and live `curl` smoke tests against API Gateway `/prod`.
- Real invocation of the existing Factor-Lake backtest Lambda (inline response `< 5 MB` and presigned S3 `result_url` download `> 5 MB`) and live DynamoDB TTL expiration.
- Live S3 read of historical WRDS and Legacy analysis IDs and scoreboard entries.
