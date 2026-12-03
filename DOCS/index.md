# Factor-Lake

**Quantitative portfolio analysis and backtesting platform built on factor investing principles.**

Factor-Lake lets you compose multi-factor stock selection models, run historical simulations against benchmark indices, and visualise performance through a Streamlit UI using WRDS data in AWS S3 and backtests in AWS Lambda. Saved Legacy results remain accessible.

---

## Quick links

| Section | Description |
|---|---|
| [Factor Lake User Guide](FACTOR_LAKE_USER_GUIDE.md) | Student-focused walkthrough for NBA5220/Equity Research workflows |
| [Architecture](ARCHITECTURE.md) | One page on how the app, the backtest Lambda, S3, the pipeline and the GitHub Actions connect |
| [AWS S3 Data Source](AWS_S3_DATA.md) | Where the WRDS data lives in S3, and how to configure, publish and roll it back |
| [Backtests in AWS Lambda](AWS_LAMBDA_BACKTESTS.md) | How backtests run in Lambda, how the Lambda is deployed and checked, and the 1-year results clean-up |
| [Strategy Settings and Run Names](STRATEGY_SETTINGS.md) | Export and import strategy JSON files, name saved runs, and add notes |
| [WRDS Data Preview](WRDS_DATA_PREVIEW.md) | Bounded sample rows, GICS filtering and approval-gated release |
| [WRDS Factor Review](WRDS_FACTOR_REVIEW.md) | The WRDS factor that replaces each Legacy factor, and the default directions with their reasons |
| [Developer Onboarding](DEV_ONBOARDING.md) | Getting access, workspace setup, and understanding workflow for new team members |
| [Documentation Contributor](DOCS_CONTRIBUTOR_GUIDE.md) | How to add and edit guides, update navigation, and publish docs to the site |
| [Streamlit Admin Guide](STREAMLIT_ADMIN_GUIDE.md) | Team runbook for production deploys, secret rotation, and app operations |
| [API Reference](reference/SUMMARY.md) | Auto-generated docs for every function and class in the codebase |
| [Deployment](DEPLOYMENT.md) | How to deploy the Streamlit app and keep the Lambda in step with it |
| [Contributing](CONTRIBUTING.md) | Development workflow and standards |
| [Supabase Setup](SUPABASE_SETUP.md) | Legacy fallback only: Supabase credentials and the table archiver |
| [Supabase Maintenance](SUPABASE_MAINTENANCE_GUIDE.md) | Legacy fallback only: Supabase UI operations, schema changes, and code mapping updates |
| [Security Scanning](<Bandit & Safety.md>) | Bandit and Safety CI integration |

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
