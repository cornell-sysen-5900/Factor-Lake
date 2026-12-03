# Factor-Lake

**Quantitative portfolio analysis and backtesting platform built on factor investing principles.**

Factor-Lake lets you compose multi-factor stock selection models, run historical simulations against benchmark indices, and visualise performance through a Streamlit UI using WRDS data in AWS S3 and backtests in AWS Lambda. Saved Legacy results remain accessible.

---

## Quick links

The menu has six sections, one for each kind of reader.

### Using the app

| Page | What it covers |
|---|---|
| [Factor Lake User Guide](FACTOR_LAKE_USER_GUIDE.md) | Student-focused walkthrough for NBA5220/Equity Research workflows |
| [Strategy Settings and Run Names](STRATEGY_SETTINGS.md) | Export and import strategy JSON files, name saved runs, and add notes |
| [WRDS Factor Review](WRDS_FACTOR_REVIEW.md) | The WRDS factor that replaces each Legacy factor, and the default directions with their reasons |

### Developers

| Page | What it covers |
|---|---|
| [Developer Onboarding](DEV_ONBOARDING.md) | Getting access, workspace setup, and understanding workflow for new team members |
| [Contributing](CONTRIBUTING.md) | Development workflow and standards |
| [Documentation Contributor](DOCS_CONTRIBUTOR_GUIDE.md) | How to add and edit guides, update navigation, and publish docs to the site |
| [Streamlit Styling](STREAMLIT_STYLING_GUIDE.md) | How to change the app's colors, layout and CSS |
| [Security Scanning](SECURITY_SCANNING.md) | Bandit and Safety CI integration |
| [API Reference](reference/SUMMARY.md) | Auto-generated docs for every function and class in the codebase |

### Operations

| Page | What it covers |
|---|---|
| [Deployment](DEPLOYMENT.md) | How to deploy the Streamlit app and keep the Lambda in step with it |
| [Streamlit Admin Guide](STREAMLIT_ADMIN_GUIDE.md) | Team runbook for production deploys, secret rotation, and app operations |
| [AWS S3 Data Source](AWS_S3_DATA.md) | Where the WRDS data lives in S3, and how to configure, publish and roll it back |
| [Backtests in AWS Lambda](AWS_LAMBDA_BACKTESTS.md) | How backtests run in Lambda, how the Lambda is deployed and checked, and the 1-year results clean-up |
| [WRDS Data Preview](WRDS_DATA_PREVIEW_ADMIN.md) | How the Data Viewer's sample rows work, and how to turn them on or off |

### Data

| Page | What it covers |
|---|---|
| [WRDS Data Update Guide](DATA_UPDATE_GUIDE.md) | How to pull a new WRDS data version, run the pipeline and publish it |
| [Data Dictionary](DATA_DICTIONARY.md) | Every file the pipeline exports and every column in it: meaning, unit and source (schema only) |
| [WRDS Pulls](WRDS_PULLS.md) | Every WRDS query behind the current data version, so a pull can be rerun or extended |
| [GICS Mapping](GICS_MAPPING.md) | How the GICS codes and names are built, and how the app's GICS filter uses them |

### Design

| Page | What it covers |
|---|---|
| [Architecture](ARCHITECTURE.md) | One page on how the app, the backtest Lambda, S3, the pipeline and the GitHub Actions connect |
| [WRDS Mode Design](WRDS_MODE_DESIGN.md) | The design of WRDS backtests: factors, rebalance dates, benchmarks, jobs and how Lambda loads the data |

### Archive (Legacy)

| Page | What it covers |
|---|---|
| [Supabase (Legacy)](SUPABASE_LEGACY.md) | What is left of Supabase in the repo: settings, the table archiver and the upload tool. Not needed to run the app |

---

## Codebase overview

| Package | Purpose |
|---|---|
| `src/` | Core engine — WRDS backtests, factors, portfolio construction, performance metrics, and the S3 and Lambda clients |
| `app/` | Streamlit UI — pages, components, config, session utilities |
| `Visualizations/` | Plotly chart builders for growth curves and portfolio composition |
| `aws_lambda/` | The backtest Lambda's handler; it runs the engines in `src/` |
| `pipeline/` | WRDS data pipeline — turns the WRDS downloads into the Parquet files published to S3 |
| `scripts/` | Command-line tools — deploy and check the Lambda, publish data to S3, delete old results, CI helpers |

---

> The **API Reference** section is generated automatically from source code at every `mkdocs build` / `mkdocs serve` run.
> No manual updates are necessary when functions are added, changed, or removed.
