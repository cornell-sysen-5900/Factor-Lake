# Deployment Guide - Streamlit Community Cloud

This guide walks you through deploying the Factor-Lake app to [Streamlit Cloud](https://share.streamlit.io/) so Cornell students can use it from a URL, and keeping the backtest Lambda in step with it. (This is for SYSEN 5900 - Software Systems Engineering in Quant Finance students.)

The app holds no market data. It sends each backtest's inputs to AWS Lambda, which reads the WRDS data in AWS S3. [Architecture](ARCHITECTURE.md) shows how the parts connect.

## Project links

- [Factor-Lake GitHub Repo](https://github.com/cornell-sysen-5900/Factor-Lake)
- [Factor-Lake Streamlit App](https://cornellfactorlake.streamlit.app/)

## Prerequisites

- Access to the [Factor-Lake GitHub Repo](https://github.com/cornell-sysen-5900/Factor-Lake)
- AWS keys for the app (they read the S3 data and invoke the Lambda)
- The backtest Lambda is deployed; see [Backtests in AWS Lambda](AWS_LAMBDA_BACKTESTS.md#2-deploy-the-lambda)

## Step 1: Prepare the secrets

The app reads these from Streamlit Cloud's **Secrets** (or `.streamlit/secrets.toml` / `.env` locally):

| Secret | Needed | What it is |
|---|---|---|
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | Yes | A key that can read `factor-lake-data/` in S3, list `backtest-results/` and invoke the Lambda. It needs no write access to S3; see [AWS S3 Data Source](AWS_S3_DATA.md#2-configure-the-app) |
| `AWS_DEFAULT_REGION` | Yes | `us-east-1` |
| `FACTOR_LAKE_BACKTEST_LAMBDA` | Yes | The backtest Lambda's name: the same value as the repository variable `LAMBDA_FUNCTION_NAME`. Without it, Run Portfolio Analysis is disabled |
| `FACTOR_LAKE_WRDS_PREVIEW_APPROVED` | No | `"true"` shows sample rows in the Data Viewer. Only after approval; see [The preview gate](#the-preview-gate) |
| `FACTOR_LAKE_S3_BUCKET`, `FACTOR_LAKE_S3_PREFIX` | No | Point the app at another bucket or folder |

```toml
AWS_ACCESS_KEY_ID = "your-access-key-id"
AWS_SECRET_ACCESS_KEY = "your-secret-access-key"
AWS_DEFAULT_REGION = "us-east-1"
FACTOR_LAKE_BACKTEST_LAMBDA = "the-backtest-function-name"
```

To try them locally first, copy the template (`cp .streamlit/secrets.toml.example .streamlit/secrets.toml`) and fill it in. **Never commit `secrets.toml`**; it is in `.gitignore`.

Legacy: Supabase is only a fallback in the code, and a new deployment does not need it; see [Supabase (Legacy)](SUPABASE_LEGACY.md).

## Step 2: Deploy to Streamlit Cloud

1. Go to [Streamlit Cloud](https://share.streamlit.io/), sign in with GitHub and authorize it to access the repository.
2. Click **New app** and fill in the form:
    - **Repository:** [Factor-Lake GitHub Repo](https://github.com/cornell-sysen-5900/Factor-Lake)
    - **Branch:** `main`
    - **Main file path:** `app/streamlit_app.py`
    - **App URL:** choose a name (e.g., `cornell-factor-lake`)
3. Click **Deploy**.
4. While it deploys, open **Settings → Secrets**, paste the secrets from step 1 and click **Save**. The app restarts with them.
5. Open the app. The sidebar should name the backtest Lambda. Select a factor and click **Run Portfolio Analysis**.

## Step 3: Set up GitHub Actions

A repository admin adds these under Settings → Secrets and variables → Actions:

| Kind | Name | Used by |
|---|---|---|
| Secret | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | **Deploy Backtest Lambda** and **Delete old results**. The permissions the key needs are in [Deploy from CI](AWS_LAMBDA_BACKTESTS.md#deploy-from-ci) and [Deleting old results](AWS_LAMBDA_BACKTESTS.md#12-deleting-old-results) |
| Variable | `LAMBDA_ROLE_ARN` | **Deploy Backtest Lambda**: the role the function runs as |
| Variable | `LAMBDA_FUNCTION_NAME` | **Deploy Backtest Lambda**: the function to update |
| Secret | `SAFETY_API_KEY` | **Security Scanning** |

Until the two AWS secrets and the two variables are set, the Lambda deploy stops at its first step and names what is missing.

## Step 4: Share with Cornell students

The app is open access. Share the link:

```
Subject: Access to Factor-Lake Portfolio Analysis Tool

Hi [Student Name],

The Factor-Lake Portfolio Analysis tool is available online:

https://cornellfactorlake.streamlit.app/

No installation required - just click the link and start analyzing portfolios!
The app works on any device with a web browser (laptop, tablet, phone).

Questions? Reply to this email or check the documentation link in the app banner.

Best,
[Your Name]
```

## Updating the app

Nobody deploys by hand. A pull request merged to `main` does this:

1. **Streamlit Cloud redeploys the app** (about 1-2 minutes).
2. **The Lambda is redeployed** when the merge changed `src/`, `aws_lambda/`, `scripts/deploy_backtest_lambda.py` or `uv.lock`. The **Deploy Backtest Lambda** workflow runs the unit tests, deploys, then checks the new function against a local run. Nothing is deployed unless the tests pass.
3. **The docs site is republished.**

After a merge, check that **Deploy Backtest Lambda** is green in the Actions tab. A red run means the Lambda may be behind `main`; to redeploy by hand, open Actions → Deploy Backtest Lambda → Run workflow. Details: [Deploy from CI](AWS_LAMBDA_BACKTESTS.md#deploy-from-ci).

### The preview gate

Sample rows in the Data Viewer stay hidden until Prof. Steward approves showing them. The gate is a flag on the Lambda, and the app needs the matching secret:

- `--preview-approved` on `scripts/deploy_backtest_lambda.py` turns the Lambda's flag on; `--preview-disabled` turns it off.
- A deploy with neither flag keeps the function's current setting, so the redeploy on a merge never changes it. A new function starts disabled.
- The app shows rows only when its own `FACTOR_LAKE_WRDS_PREVIEW_APPROVED` secret is also `"true"`. The app's secret alone cannot open the gate.

To change it, run the deploy by hand with the repository variables' values, then set or unset the app's secret and reboot the app:

```bash
uv run python scripts/deploy_backtest_lambda.py --role-arn "<LAMBDA_ROLE_ARN>" \
    --function-name "<LAMBDA_FUNCTION_NAME>" --leave-lifecycle-rules --preview-approved
```

The full release steps are in [WRDS Data Preview](WRDS_DATA_PREVIEW.md#preparation-and-release).

### The 1-year results clean-up

Every backtest result is saved in S3 under `factor-lake-data/backtest-results/` and kept for 1 year. The **Delete old results** workflow runs every Monday and deletes older results with their holdings files; the market data is never touched. Run by hand (Actions → Delete old results → Run workflow), it only lists what it would delete unless **Delete them** is ticked. Details: [Deleting old results](AWS_LAMBDA_BACKTESTS.md#12-deleting-old-results).

## Security notes

- The AWS keys are encrypted in Streamlit Cloud and in GitHub Actions secrets. Give the app a key that cannot write to S3.
- The code is in the public [Factor-Lake GitHub Repo](https://github.com/cornell-sysen-5900/Factor-Lake). The WRDS data is licensed: it stays in the private S3 bucket and never goes in the repo.
- The app is open to anyone with the URL (no password). Saved results are shared: the app lists everyone's saved analyses, and anyone with an analysis ID can open it.

If you need access control later:

- Use [Streamlit Authenticator](https://github.com/mkhorasani/Streamlit-Authenticator) for per-user logins
- Deploy to Google Cloud Run with [Identity-Aware Proxy](https://cloud.google.com/iap)
- Restrict to Cornell single sign-on (ask Cornell IT)

Password protection code is commented in the source for easy re-enablement.

## Troubleshooting

| Problem | Fix |
|---|---|
| The app won't start | Check the Streamlit Cloud logs (Manage app → Logs). Check the secrets are valid TOML and `pyproject.toml` includes every dependency |
| The sidebar says Lambda "is not configured" | Add `FACTOR_LAKE_BACKTEST_LAMBDA` to the app's secrets |
| "AWS credentials are not configured" or an S3 `AccessDenied` | See [AWS S3 Data Source: Troubleshoot](AWS_S3_DATA.md#7-troubleshoot) |
| "Could not call the backtest Lambda" or "The backtest Lambda failed" | See [Backtests in AWS Lambda: Troubleshoot](AWS_LAMBDA_BACKTESTS.md#7-troubleshoot) |
| New code is live in the app but results look old | Check the **Deploy Backtest Lambda** run for the merge |

After fixing secrets, reboot the app so the new values load.

More help: [Streamlit Community Forum](https://discuss.streamlit.io/), [Streamlit Documentation](https://docs.streamlit.io/).

## Cost

- **Streamlit Community Cloud:** free for public apps (1 GB RAM, 1 CPU core per app).
- **AWS:** class use stays inside the Lambda free tier, and S3 costs well under $1 per month. See [S3 cost](AWS_S3_DATA.md#8-cost) and [Lambda cost](AWS_LAMBDA_BACKTESTS.md#8-cost).
- **GitHub:** free for public repositories, including Actions.

## Additional resources

- [Streamlit Docs](https://docs.streamlit.io/streamlit-community-cloud/get-started)
- [Secrets Management](https://docs.streamlit.io/streamlit-community-cloud/deploy-your-app/secrets-management)
- [Manage your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)
