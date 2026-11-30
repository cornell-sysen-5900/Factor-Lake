# Factor-Lake

An interactive factor-investing toolkit with a clean Streamlit UI, market data stored in AWS S3, and a pytest test suite. The codebase uses a modern `src/` layout and a clean UX.

## Use the App

- Hosted: Share your Streamlit Community Cloud app URL. Users only need the link to use the app (open access, no password required).
- Data: Set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_DEFAULT_REGION` in Streamlit secrets for cloud deploys (or `.env` for local runs). The app then loads its data from S3; see `DOCS/AWS_S3_DATA.md`. Supabase (`SUPABASE_URL`, `SUPABASE_KEY`) still works as a fallback.

Example secrets (TOML):
```
AWS_ACCESS_KEY_ID = "your-access-key-id"
AWS_SECRET_ACCESS_KEY = "your-secret-access-key"
AWS_DEFAULT_REGION = "us-east-1"

# Optional fallback
SUPABASE_URL = "https://your-project.supabase.co"
SUPABASE_KEY = "your-anon-public-key"
```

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
- WRDS: point-in-time WRDS data with semi-annual, quarterly or monthly rebalancing, run in AWS Lambda (user guide section 15; design in `DOCS/WRDS_MODE_DESIGN.md`)
- Rank weighting (WRDS): more money to the stocks your factors rank higher (the best of n stocks gets n points, the last 1), to test against equal and market cap weighting; see [Weight by rank](DOCS/FACTOR_LAKE_USER_GUIDE.md#weight-by-rank)
- Liquidity limit (WRDS): no position above 20%, 10% or 5% of its stock's average daily dollar volume, checked at each rebalance at the portfolio's value; see [Limit positions by daily volume](DOCS/FACTOR_LAKE_USER_GUIDE.md#limit-positions-by-daily-volume)
- WRDS benchmark comparison against IWM, IWN and IWO ETF total returns
- Performance metrics: CAGR, period and calendar-year returns, drawdown, Sharpe, Information Ratio, win rate
- Ranked-stock table and top-vs-bottom cohort analysis
- Calculation preview: live WRDS strategy formulas in Analysis and the original saved calculation in Results.
- Saved runs: each backtest run is kept as its own tab in Results (newest first, last 5; cleared when the page is refreshed), shows the settings that produced it, and can be removed
- Strategy files and names: export settings, import WRDS JSON, and rename saved runs. Legacy exports remain available for reference; new Legacy runs are disabled.
- Clear and rerun: Clear Parameters restores WRDS defaults without changing saved runs or analysis history.
- Data Viewer: up to 10 WRDS rows, each a different company, from Lambda, with four GICS levels, no download and an approval gate. See [WRDS preview](DOCS/WRDS_DATA_PREVIEW.md).

## Project Layout

```
Factor-Lake/
├── app/                    # Streamlit app and UI components
│   ├── streamlit_app.py    # Main entrypoint
│   ├── streamlit_utils.py  # Session state / orchestration helpers
│   ├── streamlit_config.py # Factor and UI metadata
│   ├── saved_runs.py       # Saved-run list helpers (Results tabs)
│   ├── viewer_data.py      # Retained Legacy viewer helpers
│   └── components/         # Sidebar, factor selection, results, data viewer, about
├── src/                    # Library & core logic
│   ├── backtest_engine.py
│   ├── benchmarks.py
│   ├── performance_metrics.py
│   ├── portfolio.py
│   ├── portfolio_filters.py
│   ├── factor_registry.py
│   ├── factor_utils.py
│   ├── factors_doc.py
│   ├── s3_client.py        # S3 data source (default)
│   ├── supabase_client.py  # Supabase data source (fallback)
│   ├── data_standardization.py
│   └── ...
├── Visualizations/         # Plot helpers
├── tests/
│   ├── unit/               # Unit tests (default pytest target)
│   └── integration/        # Integration tests (require Supabase creds)
├── scripts/                # CI / helper scripts
├── DOCS/                   # Supplementary documentation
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
- `DOCS/CONTRIBUTING.md` - Contribution guidelines
- `DOCS/DEPLOYMENT.md` - Streamlit Community Cloud deployment
- `DOCS/SUPABASE_SETUP.md` - Environment and credentials setup
- `DOCS/STREAMLIT_STYLING_GUIDE.md` - Styling and UI customization
- `DOCS/Bandit & Safety.md` - Security scanning notes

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
4. Run integration tests (requires Supabase and/or AWS creds):
   ```bash
   SUPABASE_URL="..." SUPABASE_KEY="..." uv run pytest tests/integration -v
   ```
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

## Supabase Archiver

The `scripts/archive_supabase_tables.py` script automatically discovers, downloads, and archives all of your Supabase tables to Parquet format. It creates a GitHub Release to store the large `.parquet` binary files efficiently without bloating your repository history.

**Usage:**
1. Copy `.env.example` to `.env` and fill in your `SUPABASE_URL` and `SUPABASE_KEY` (must be the `service_role` secret to bypass RLS and fetch the schema).
2. Ensure you have the GitHub CLI (`gh`) installed and authenticated (`gh auth login`).
3. Run the archiver:

```pwsh
python scripts/archive_supabase_tables.py
```
