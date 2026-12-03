# Factor-Lake

An interactive factor-investing toolkit with a clean Streamlit UI, market data stored in AWS S3, and a pytest test suite. The codebase uses a modern `src/` layout and a clean UX.

## Use the App

- Hosted: Share your Streamlit Community Cloud app URL. Users only need the link to use the app (open access, no password required).
- Data and backtests: the app runs on WRDS data in AWS S3, and every backtest runs in AWS Lambda. Set the AWS keys and the Lambda's name in Streamlit secrets for cloud deploys (or `.env` / `.streamlit/secrets.toml` for local runs). See [Architecture](DOCS/ARCHITECTURE.md) for how the parts connect.

Example secrets (TOML):
```toml
AWS_ACCESS_KEY_ID = "your-access-key-id"
AWS_SECRET_ACCESS_KEY = "your-secret-access-key"
AWS_DEFAULT_REGION = "us-east-1"
FACTOR_LAKE_BACKTEST_LAMBDA = "factor-lake-backtest"   # the backtest Lambda's name
```

The key needs to read the S3 data and invoke the Lambda; see [AWS S3 Data Source](DOCS/AWS_S3_DATA.md) and [Backtests in AWS Lambda](DOCS/AWS_LAMBDA_BACKTESTS.md).

Legacy fallback (optional): `SUPABASE_URL` and `SUPABASE_KEY` are read only by the retained Legacy code; see [Supabase (Legacy)](DOCS/SUPABASE_LEGACY.md).

## Quick Start (Local)

### 1. Install uv (one-time)

**Linux / macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows PowerShell:**
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clone and run

```bash
git clone https://github.com/cornell-sysen-5900/Factor-Lake.git
cd Factor-Lake
uv sync --group dev
uv run pytest                                      # run unit tests
uv run streamlit run app/streamlit_app.py           # launch the app
```

Then open http://localhost:8501

## Features

- WRDS factor selection with definitions, default directions and reviewed Legacy relationships
- ESG exclusion (fossil fuel filter)
- Universe filtering at all four GICS levels: sector, industry group, industry and sub-industry
- New analyses use WRDS only, with data in AWS S3 and backtests in AWS Lambda; saved Legacy analyses remain viewable.
- WRDS: point-in-time WRDS data with semi-annual, quarterly or monthly rebalancing, run in AWS Lambda ([user guide](DOCS/FACTOR_LAKE_USER_GUIDE.md); design in `DOCS/WRDS_MODE_DESIGN.md`)
- Rank weighting (WRDS): more money to the stocks your factors rank higher (the best of n stocks gets n points, the last 1), to test against equal and market cap weighting; see [Weight by rank](DOCS/FACTOR_LAKE_USER_GUIDE.md#weight-by-rank)
- Liquidity limit (WRDS): no position above 20%, 10% or 5% of its stock's average daily dollar volume, checked at each rebalance at the portfolio's value; see [Limit positions by daily volume](DOCS/FACTOR_LAKE_USER_GUIDE.md#limit-positions-by-daily-volume)
- WRDS benchmark comparison against IWM, IWN and IWO ETF total returns
- Performance metrics: CAGR, period and calendar-year returns, drawdown, Sharpe, Information Ratio, win rate
- Ranked-stock table and top-vs-bottom cohort analysis
- Calculation preview: live WRDS strategy formulas in Analysis and the original saved calculation in Results.
- Saved runs: each backtest run is kept as its own tab in Results (newest first, last 5; cleared when the page is refreshed), shows the settings that produced it, and can be removed
- Strategy files and names: export settings, import WRDS JSON, and rename saved runs. Legacy exports remain available for reference; new Legacy runs are disabled.
- Clear and rerun: Clear Parameters restores WRDS defaults without changing saved runs or analysis history.
- Data Viewer: up to 10 WRDS rows, each a different company, from Lambda, with four GICS levels, no download and an approval gate. See [WRDS Data Preview](DOCS/WRDS_DATA_PREVIEW_ADMIN.md).

## Project Layout

```
Factor-Lake/
├── app/                    # Streamlit app and UI components
│   ├── streamlit_app.py    # Main entrypoint
│   ├── streamlit_utils.py  # Session state, Lambda calls, saved analyses
│   ├── streamlit_config.py # Factor and UI metadata
│   ├── saved_runs.py       # Saved-run list helpers (Results tabs)
│   └── components/         # Sidebar, factor selection, results, compare, scoreboard, data viewer, about
├── src/                    # Library & core logic
│   ├── wrds_engine.py      # WRDS backtest engine (runs in Lambda)
│   ├── wrds_service.py     # Runs WRDS jobs in Lambda and caches results in S3
│   ├── wrds_jobs.py        # The job the app sends: inputs, validation, code version
│   ├── wrds_data.py        # Reads the WRDS data folder
│   ├── lambda_client.py    # Sends jobs from the app to the Lambda
│   ├── s3_client.py        # S3 access
│   ├── saved_analyses.py   # Opens and lists saved analyses in S3
│   ├── backtest_engine.py  # Legacy engine (keeps older saved runs reproducible)
│   ├── supabase_client.py  # Legacy fallback data source
│   └── ...
├── aws_lambda/             # Backtest Lambda entry point
├── pipeline/               # WRDS data pipeline: builds the Parquet files published to S3
├── scripts/                # Deploy and check the Lambda, publish data, delete old results, CI helpers
├── Visualizations/         # Plot helpers
├── tests/
│   ├── unit/               # Unit tests (no credentials needed)
│   ├── pipeline/           # Pipeline tests (synthetic data only)
│   └── integration/        # Live-data tests (skipped without credentials)
├── .github/workflows/      # Tests, Lambda deploy, results clean-up, docs site, security, load test
├── DOCS/                   # Documentation site (MkDocs)
├── mkdocs.yml              # Docs site navigation and settings
├── pyproject.toml          # Dependencies, project metadata, pytest config
├── uv.lock                 # Pinned dependency lockfile
└── README.md
```

## Import Conventions

Always import from `src`:
```python
from src.backtest_engine import rebalance_portfolio
from src.portfolio import Portfolio
from src.factor_registry import get_factor_column
```

## Code Style

The Python code follows [PEP 8](https://peps.python.org/pep-0008/), checked by [ruff](https://docs.astral.sh/ruff/) on every pull request (the CI **Lint** step fails on any error):

```bash
uv run ruff check .          # list problems
uv run ruff check --fix .    # fix whitespace, import order and other safe fixes
```

The rules are in `pyproject.toml` (`[tool.ruff]`): PEP 8's errors and warnings (`E`, `W`), its naming rules (`N`), import order (`I`) and imports at the top of the file (`PLC0415`), with lines up to **120 characters**, the width the code was already written at. Three exceptions are allowed, each explained there: the fake AWS clients in `tests/` take boto3's argument names (`Bucket=`, `Key=`), `app/streamlit_app.py` sets up the environment before its imports, and the `Visualizations` package keeps its capitalized name. An import inside a function is allowed only with `# noqa: PLC0415` and a comment saying why it can't be at the top: a circular import, a module that exists only on some platforms, an app module that needs `app/` on `sys.path`, or a function that `AppTest.from_function` runs as its own script. When a test replaces a function in its home module, import the module (`from src import backtest_engine`) rather than the function, so the replacement is seen.

### Commit hook: fix lint errors before you commit

A git hook (`.pre-commit-config.yaml`, run by [pre-commit](https://pre-commit.com)) runs the same check on every `git commit`, on the Python files you staged. Install it once per clone:

```bash
uv run pre-commit install --allow-missing-config
```

Then on each commit:

- **Nothing to fix:** the commit goes through.
- **ruff can fix it** (whitespace, import order, escapes): it fixes the files and stops the commit with "files were modified by this hook". Review the changes, `git add` them and commit again.
- **ruff can't fix it** (e.g. a line over 120 characters): the commit stops and lists each problem with its file, line and rule. Fix it, `git add` and commit again.

The hook uses the project's own ruff (`uv run --frozen ruff`), so it always agrees with CI. It checks only staged files and leaves unstaged edits alone. `--allow-missing-config` lets commits through on branches from before the hook existed (git worktrees share one hooks folder). A hook can be skipped (`git commit --no-verify`) or not installed, so the CI Lint step still checks every pull request. To check every file without committing: `uv run pre-commit run --all-files`.

Changing a backtest engine file (`ENGINE_SOURCES` in `src/backtest_jobs.py`, `WRDS_ENGINE_SOURCES` in `src/wrds_jobs.py`), even only its formatting, changes the backtest code version: after the deploy, each backtest run again is computed once more and gets a new analysis ID. Old IDs still open.

## Documentation

- `DOCS/index.md` - Documentation home
- `DOCS/ARCHITECTURE.md` - How the app, the Lambda, S3, the pipeline and the GitHub Actions connect
- `DOCS/AWS_S3_DATA.md` - The data in S3 and the keys the app needs
- `DOCS/AWS_LAMBDA_BACKTESTS.md` - Backtests in Lambda: deploy, check, results clean-up
- `DOCS/CONTRIBUTING.md` - Contribution guidelines
- `DOCS/DEPLOYMENT.md` - Streamlit Community Cloud deployment
- `DOCS/STREAMLIT_STYLING_GUIDE.md` - Styling and UI customization
- `DOCS/SECURITY_SCANNING.md` - Security scanning notes

## Deployment

For detailed deployment instructions (Streamlit Community Cloud, secrets management, and troubleshooting), see `DOCS/DEPLOYMENT.md`.

Run locally with:

```bash
uv run streamlit run app/streamlit_app.py
```

## Contributing

1. Create a feature branch from `main`.
2. Add/modify tests in `tests/unit/` and/or `tests/integration/`.
3. Run unit tests: `uv run pytest`, and the PEP 8 check: `uv run ruff check .` (see [Code Style](#code-style))
4. Run the integration tests against the live S3 data (needs the AWS keys), and check the live Lambda against a local run (also needs the Lambda's name):
   ```bash
   AWS_ACCESS_KEY_ID="..." AWS_SECRET_ACCESS_KEY="..." uv run pytest tests/integration -v
   AWS_ACCESS_KEY_ID="..." AWS_SECRET_ACCESS_KEY="..." FACTOR_LAKE_BACKTEST_LAMBDA="..." uv run python scripts/check_backtest_lambda.py
   ```
   The Legacy Supabase tests in `tests/integration` are skipped unless `SUPABASE_URL` and `SUPABASE_KEY` are set.
5. Submit a PR describing UX/data impacts.

## Market Data in S3

The app reads its data from Parquet files in AWS S3 (`s3://sysen-5900-factor-lake/factor-lake-data/`). Publish new data with `scripts/publish_data_to_s3.py` and the daily CRSP prices with `scripts/publish_daily_data_to_s3.py`, and check the live app with 5 simultaneous sessions using `scripts/load_test_sessions.py` (or on demand from the Load Test workflow in GitHub Actions). See `DOCS/AWS_S3_DATA.md`.

### Latest WRDS data

The app's WRDS mode and the backtest Lambda read **`s3://sysen-5900-factor-lake/factor-lake-data/wrds_2026_11/`**
(data version 2026-11-07), a point-in-time Russell 2000 panel from **2002-07 to 2026-09**, built by the WRDS pipeline
in [`pipeline/`](pipeline/README.md). Files, new columns, source dates and rollback:
[`DOCS/AWS_S3_DATA.md`](DOCS/AWS_S3_DATA.md#latest-wrds-data). Columns:
[`pipeline/DATA_DICTIONARY.md`](pipeline/DATA_DICTIONARY.md). Next refresh:
[`pipeline/DATA_UPDATE_GUIDE.md`](pipeline/DATA_UPDATE_GUIDE.md).
