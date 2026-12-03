# Architecture

How Factor-Lake runs today, on one page. The app runs on WRDS data in AWS S3, and every backtest runs in AWS Lambda. Each part links to the page with its details.

```mermaid
flowchart TB
    pipeline["WRDS pipeline<br/>(run by hand)"]
    user([Browser]) --> app["Streamlit app<br/>(Streamlit Community Cloud)"]
    app -- "job: inputs only" --> lambda["Backtest Lambda"]

    subgraph s3 ["AWS S3: factor-lake-data/"]
        wrds[("WRDS data folder<br/>wrds_YYYY_MM/")]
        results[("Saved results<br/>backtest-results/")]
    end

    pipeline -- "uploads a new folder" --> wrds
    lambda -- "reads" --> wrds
    lambda -- "saves" --> results
    app -- "reads saved analyses<br/>and holdings" --> results

    subgraph gha ["GitHub Actions"]
        direction TB
        load["Load Test<br/>(manual)"]
        tests["Tests"] --> deploy["Deploy Backtest Lambda"]
        cleanup["Delete old results<br/>(weekly)"]
        docs["Deploy MkDocs to GitHub Pages"]
        security["Security Scanning"]
    end

    load -. "5 browser sessions" .-> app
    deploy -. "updates, then checks" .-> lambda
    results ~~~ site
    cleanup -. "deletes results<br/>older than 1 year" .-> results
    docs -. "publishes" .-> site([Docs site])
```

## The parts

| Part | What it does | Secrets and variables it needs | Details |
|---|---|---|---|
| **Streamlit app** (`app/`) | Collects the inputs, sends the job to the Lambda and shows the result. Opens saved analyses and holdings straight from S3. Streamlit Community Cloud redeploys it from `main` on every merge. | Streamlit secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `FACTOR_LAKE_BACKTEST_LAMBDA`. Optional: `FACTOR_LAKE_WRDS_PREVIEW_APPROVED`, `FACTOR_LAKE_S3_BUCKET`, `FACTOR_LAKE_S3_PREFIX`. | [Deployment](DEPLOYMENT.md), [Streamlit Admin Guide](STREAMLIT_ADMIN_GUIDE.md) |
| **Backtest Lambda** (`aws_lambda/`, `src/`) | Reads the WRDS data folder, runs the backtest and saves the result under a hash of the inputs, the data version and the code version. A repeat is served from the saved result. | Function variables, set by the deploy script: `FACTOR_LAKE_S3_BUCKET`, `FACTOR_LAKE_S3_PREFIX`, `FACTOR_LAKE_WRDS_DIR`, `FACTOR_LAKE_WRDS_PREVIEW_APPROVED`. | [Backtests in AWS Lambda](AWS_LAMBDA_BACKTESTS.md) |
| **S3** (`factor-lake-data/`) | Holds one WRDS data folder per data pull (`wrds_YYYY_MM/`) and the saved results (`backtest-results/`). | None of its own. | [AWS S3 Data Source](AWS_S3_DATA.md) |
| **WRDS pipeline** (`pipeline/`, `scripts/upload_wrds.py`) | Turns the WRDS downloads into Parquet files on a teammate's machine. The upload is a separate script, run by hand, and always goes to a new folder. | Local AWS keys that can write to the bucket: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`. | [WRDS Data Update Guide](https://github.com/cornell-sysen-5900/Factor-Lake/blob/main/pipeline/DATA_UPDATE_GUIDE.md) |

## GitHub Actions

Secrets and variables live under Settings → Secrets and variables → Actions.

| Workflow | Runs | What it does | Secrets and variables |
|---|---|---|---|
| **Tests** | Every pull request and push to `main` | Lint (ruff) and unit tests. | None |
| **Deploy Backtest Lambda** | A push to `main` that changes `src/`, `aws_lambda/`, the deploy script or `uv.lock`; or by hand | Runs Tests, redeploys the Lambda, then checks it against a local run. See [Deploy from CI](AWS_LAMBDA_BACKTESTS.md#deploy-from-ci). | Secrets `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`; variables `LAMBDA_ROLE_ARN`, `LAMBDA_FUNCTION_NAME` |
| **Delete old results** | Mondays; or by hand (a dry run unless **Delete them** is ticked) | Deletes saved results older than 1 year. See [Deleting old results](AWS_LAMBDA_BACKTESTS.md#12-deleting-old-results). | Secrets `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` |
| **Deploy MkDocs to GitHub Pages** | Every push to `main` | Builds and publishes this site. See the [Documentation Contributor Guide](DOCS_CONTRIBUTOR_GUIDE.md). | None |
| **Security Scanning** | Every push and pull request, and weekly | Bandit and Safety scans. See [Security Scanning](SECURITY_SCANNING.md). | Secret `SAFETY_API_KEY` |
| **Load Test** | By hand | Runs 5 browser sessions at once through a backtest on the live app. | None |
| **Keepalive** | Daily | Wakes the Streamlit app if it has gone to sleep. It also pings the Legacy Supabase project. | Secrets `SUPABASE_URL`, `SUPABASE_KEY` (Legacy only) |

## What a merge to `main` does

1. Streamlit Community Cloud redeploys the app.
2. If the merge changed code the Lambda runs, **Deploy Backtest Lambda** redeploys the function, so the Lambda never runs older code than the app. A redeploy keeps the [preview gate](WRDS_DATA_PREVIEW.md#preparation-and-release) as it is.
3. **Deploy MkDocs to GitHub Pages** republishes the docs.

## Legacy fallback

Supabase is no longer part of the running system. The code keeps it only as a Legacy fallback (`app/streamlit_utils.py`, `src/supabase_client.py`), and analyses saved before the app became WRDS-only still open by ID. The [Supabase (Legacy)](SUPABASE_LEGACY.md) page covers it.
