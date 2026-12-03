# Deployment Guide - Streamlit Community Cloud

How to deploy the Factor-Lake app to [Streamlit Cloud](https://share.streamlit.io/) and keep the backtest
Lambda in step with it. The app holds no market data: it sends each backtest to AWS Lambda, which reads the
WRDS data in AWS S3 ([Architecture](ARCHITECTURE.md)). Running the app day to day is in the
[Streamlit Admin Guide](STREAMLIT_ADMIN_GUIDE.md).

Before you start you need access to the
[Factor-Lake GitHub Repo](https://github.com/cornell-sysen-5900/Factor-Lake), AWS keys for the app, and the
backtest Lambda [deployed](AWS_LAMBDA_BACKTESTS.md#2-deploy-the-lambda).

## 1. Prepare the secrets

The app reads these from Streamlit Cloud's **Secrets** (or `.streamlit/secrets.toml` / `.env` locally):

| Secret | Needed | What it is |
|---|---|---|
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | Yes | The app's key |
| `AWS_DEFAULT_REGION` | Yes | `us-east-1` |
| `FACTOR_LAKE_BACKTEST_LAMBDA` | Yes | The backtest Lambda's name |
| `FACTOR_LAKE_WRDS_PREVIEW_APPROVED` | No | `"true"` shows sample rows in the Data Viewer |
| `FACTOR_LAKE_S3_BUCKET`, `FACTOR_LAKE_S3_PREFIX` | No | Point the app at another bucket or folder |

- **The app's key** reads `factor-lake-data/` in S3, lists `backtest-results/` and invokes the Lambda. It needs
  no write access to S3; see [AWS S3 Data Source](AWS_S3_DATA.md#2-configure-the-app).
- **The Lambda's name** is the same value as the repository variable `LAMBDA_FUNCTION_NAME`. Without it, Run
  Portfolio Analysis is disabled.
- **The preview secret** is set only after approval; see [WRDS Data Preview](WRDS_DATA_PREVIEW_ADMIN.md#the-gate).

`.streamlit/secrets.toml.example` has every name in TOML form. To try the values locally first, copy it to
`.streamlit/secrets.toml` and fill it in. **Never commit `secrets.toml`**; it is in `.gitignore`.

## 2. Deploy to Streamlit Cloud

1. Go to [Streamlit Cloud](https://share.streamlit.io/), sign in with GitHub and let it access the repository.
2. Click **New app** and fill in the form:
    - **Repository:** `cornell-sysen-5900/Factor-Lake`
    - **Branch:** `main`
    - **Main file path:** `app/streamlit_app.py`
    - **App URL:** choose a name (e.g., `cornell-factor-lake`)
3. Click **Deploy**.
4. While it deploys, open **Settings → Secrets**, paste the secrets and click **Save**. The app restarts.
5. Run the [smoke test](STREAMLIT_ADMIN_GUIDE.md#2-check-the-app-after-a-merge).

## 3. Set up GitHub Actions

A repository admin adds these under Settings → Secrets and variables → Actions:

| Kind | Name | Used by |
|---|---|---|
| Secret | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | **Deploy Backtest Lambda**, **Delete old results** |
| Variable | `LAMBDA_ROLE_ARN` | **Deploy Backtest Lambda**: the role the function runs as |
| Variable | `LAMBDA_FUNCTION_NAME` | **Deploy Backtest Lambda**: the function to update |
| Secret | `SAFETY_API_KEY` | **Security Scanning** |

The permissions this key needs are in [Deploy from CI](AWS_LAMBDA_BACKTESTS.md#deploy-from-ci) and
[Deleting old results](AWS_LAMBDA_BACKTESTS.md#12-deleting-old-results). Until the two AWS secrets and the two
variables are set, the Lambda deploy stops at its first step and names what is missing.

## 4. Share the app

The app is open access. Share the link: <https://cornellfactorlake.streamlit.app/>. Nothing needs installing,
and it works in any web browser.

## What a merge to `main` does

Nobody deploys by hand.

1. **Streamlit Cloud redeploys the app** (about 1-2 minutes).
2. **The Lambda is redeployed** when the merge changed `src/`, `aws_lambda/`,
   `scripts/deploy_backtest_lambda.py` or `uv.lock`. The **Deploy Backtest Lambda** workflow runs the unit
   tests, deploys, then checks the new function against a local run. Nothing is deployed unless the tests
   pass. Details: [Deploy from CI](AWS_LAMBDA_BACKTESTS.md#deploy-from-ci).
3. **The docs site is republished.**

What to check afterwards, and what to do when something fails, is in the
[Streamlit Admin Guide](STREAMLIT_ADMIN_GUIDE.md#2-check-the-app-after-a-merge). A merge never changes the
preview gate, and saved results are kept for 1 year
([Deleting old results](AWS_LAMBDA_BACKTESTS.md#12-deleting-old-results)).

## Security

- The AWS keys are encrypted in Streamlit Cloud and in GitHub Actions secrets.
- The code is public. The WRDS data is licensed: it stays in the private S3 bucket and never goes in the repo.
- The app is open to anyone with the URL. Saved results are shared: the app lists everyone's saved analyses,
  and anyone with an analysis ID can open it.

If you need access control later, the options are per-user logins with
[Streamlit Authenticator](https://github.com/mkhorasani/Streamlit-Authenticator), Google Cloud Run behind
[Identity-Aware Proxy](https://cloud.google.com/iap), or Cornell single sign-on (ask Cornell IT). A password
check is commented out in `app/streamlit_app.py`, ready to re-enable.

## Cost

- **Streamlit Community Cloud:** free for public apps (1 GB RAM, 1 CPU core per app).
- **AWS:** class use stays inside the Lambda free tier, and S3 costs well under $1 per month. See
  [S3 cost](AWS_S3_DATA.md#8-cost) and [Lambda cost](AWS_LAMBDA_BACKTESTS.md#8-cost).
- **GitHub:** free for public repositories, including Actions.

More help: [Streamlit Community Cloud docs](https://docs.streamlit.io/streamlit-community-cloud/get-started),
[secrets management](https://docs.streamlit.io/streamlit-community-cloud/deploy-your-app/secrets-management)
and the [Streamlit forum](https://discuss.streamlit.io/).
