# Factor-Lake Test Suite

## Setup

```bash
uv sync --group dev
```

## Test Layout

```
tests/
├── README.md
├── conftest.py
├── unit/                      # No credentials needed
│   ├── test_backtest.py       # Portfolio construction, rebalance loop, benchmarks
│   ├── test_daily_publish.py  # Daily CSV cleaning, yearly Parquet, S3 publish + read back
│   ├── test_data_viewer.py    # Data Viewer filtering, CSV export, clearing (AppTest)
│   ├── test_delisting.py      # Time-adjusted delisting strategies
│   ├── test_factors.py        # Factor registry and signal normalization
│   ├── test_filters.py        # Sector and ESG universe filters
│   ├── test_portfolio.py      # Portfolio object CRUD and valuation
│   ├── test_s3_data.py        # S3 data source, source selection, publish script
│   └── test_saved_runs.py     # Saved-run helpers + AppTest of Results run tabs
├── pipeline/                  # WRDS data pipeline (pipeline/), synthetic data only
│   ├── test_run.py            # CLI stage selection, stage folders, Parquet/summary helpers, checks
│   └── test_s00_inventory.py  # Raw file inventory: counts, dates, checks, reruns
└── integration/               # Live data: skipped without credentials
    ├── test_backtest_regression.py  # Legacy regression: known-good portfolio values (Supabase)
    ├── test_s3_data.py              # Loads the real S3 data (needs AWS creds)
    └── test_supabase.py             # Legacy fallback: connection, pagination, data quality
```

## WRDS-only app and retained Legacy coverage

`test_wrds_preview_app`, `test_wrds_saved`, `test_share_links`, `test_compare_tab` and
WRDS strategy-import tests exercise the real production entry point. They verify
WRDS-only launches, rejected Legacy imports, saved Legacy IDs, share links and comparisons.
`test_wrds_preview` tests the gated Lambda contract and compact index with synthetic data.

`legacy_components.py` is an isolated test-only composition of the retained Legacy
loading, calculation and rendering functions. Legacy-focused tests use it to keep
historical behavior covered without restoring a Legacy launch path in production.
Its old viewer/export tests do not describe the current WRDS viewer, which has no download.

## Running Tests

All commands run from the project root (`Factor-Lake/`).

### Unit tests (default)

```bash
uv run pytest
```

`pyproject.toml` sets `testpaths = ["tests"]`. Bare `uv run pytest` runs the suite; live-data tests skip unless their explicit environment prerequisites are present.

### Integration tests

```bash
uv run pytest tests/integration -v
```

Integration tests read live data and are skipped without credentials. `test_s3_data.py` reads the S3 data and needs the AWS keys:

**Linux / macOS (bash/zsh):**
```bash
export AWS_ACCESS_KEY_ID="your-access-key-id"
export AWS_SECRET_ACCESS_KEY="your-secret-access-key"
uv run pytest tests/integration -v
```

**Windows PowerShell:**
```powershell
$env:AWS_ACCESS_KEY_ID = "your-access-key-id"
$env:AWS_SECRET_ACCESS_KEY = "your-secret-access-key"
uv run pytest tests/integration -v
```

The live backtest Lambda is checked by a script, not by pytest: `uv run python scripts/check_backtest_lambda.py` (needs the AWS keys and `FACTOR_LAKE_BACKTEST_LAMBDA`; see `DOCS/AWS_LAMBDA_BACKTESTS.md`).

Legacy: `test_supabase.py` and `test_backtest_regression.py` cover the Supabase fallback and run only when `SUPABASE_URL` and `SUPABASE_KEY` are set (see `DOCS/SUPABASE_LEGACY.md`).

### All tests (unit + integration)

```bash
uv run pytest tests
```

### A single file or test

```bash
uv run pytest tests/unit/test_portfolio.py
uv run pytest tests/unit/test_portfolio.py::TestPortfolio::test_add_investment -v
```

### By marker

```bash
uv run pytest -m unit                  # unit-marked tests only
uv run pytest -m integration           # integration-marked tests only
uv run pytest -m "not slow"            # skip slow tests
```

### Coverage

```bash
uv run pytest --cov=src --cov-report=term --cov-report=html
```

HTML report lands in `htmlcov/index.html`.

## Debugging Failures

```bash
uv run pytest tests/unit/test_factors.py -v -s     # show print output
uv run pytest tests/unit -v -l                      # show locals on failure
uv run pytest tests/unit --pdb                      # drop into debugger on failure
```

## Markers

Defined in `pyproject.toml` under `[tool.pytest.ini_options]`:

| Marker        | Purpose                             |
|---------------|-------------------------------------|
| `unit`        | No external services needed         |
| `integration` | Reads live data; needs credentials  |
| `slow`        | Long-running tests                  |
| `fast`        | Quick-running tests                 |

## Troubleshooting

**Import errors** -- run from project root, not from inside `tests/`.

**Integration tests skipped** -- the credentials they need are not set. See the env var commands above.

**Regression value mismatch** -- expected values in `test_backtest_regression.py` were calibrated against the live Legacy Supabase data. If upstream data changes, recalibrate the expected constants.
