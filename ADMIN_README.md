# Admin Runbook

Audience: admins who manage Factor-Lake across AWS, GitHub and Streamlit Cloud.

The app runs on WRDS data in AWS S3, and every backtest runs in AWS Lambda. [DOCS/ARCHITECTURE.md](DOCS/ARCHITECTURE.md) shows how the parts connect. This page lists the access an admin needs; it holds no keys or account IDs, and none belong in the repo.

## What you administer
- AWS (the S3 data, the saved results, the backtest Lambda and the access keys)
- GitHub (repo access, Actions secrets and variables, the deploy source)
- Streamlit Cloud (app deployment, secrets, URL)

## Access an admin needs

### AWS
Ask the AWS account owner for console access to the class account with these abilities:

- **S3**: browse the `sysen-5900-factor-lake` bucket. `factor-lake-data/wrds_YYYY_MM/` holds the WRDS data and `factor-lake-data/backtest-results/` the saved results.
- **Lambda**: open the backtest function (its name is the repository variable `LAMBDA_FUNCTION_NAME`), see its Monitor tab and CloudWatch logs, and read its environment variables.
- **Access keys (IAM)**: create and delete the two keys below. The class student keys cannot use IAM; if yours cannot either, the AWS account owner rotates them.

| Key | Stored in | What it may do |
|---|---|---|
| The app's key | Streamlit Cloud secrets | Read `factor-lake-data/`, list `backtest-results/`, invoke the Lambda. No write access to S3 |
| The GitHub Actions key | GitHub Actions secrets | Update the Lambda and pass its role, upload to `factor-lake-data/_deploy/`, read the data, delete under `backtest-results/` |

Exact permissions: [DOCS/AWS_S3_DATA.md](DOCS/AWS_S3_DATA.md) and [DOCS/AWS_LAMBDA_BACKTESTS.md](DOCS/AWS_LAMBDA_BACKTESTS.md).

### GitHub
- **Admin** on `cornell-sysen-5900/Factor-Lake`, to open Settings → Secrets and variables → Actions:
  - Secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `SAFETY_API_KEY`
  - Variables: `LAMBDA_ROLE_ARN`, `LAMBDA_FUNCTION_NAME`
- Run workflows by hand from the Actions tab: **Deploy Backtest Lambda**, **Delete old results**, **Load Test**.
- Protect `main` if desired; use PRs for changes.

### Streamlit Cloud
- Sign in at https://share.streamlit.io with GitHub. An app admin can deploy and restart the app, edit its secrets and set its URL.

## Streamlit Cloud: deploy/manage the app
1. Click **New app**:
   - Repository: `https://github.com/cornell-sysen-5900/Factor-Lake`
   - Branch: `main`
   - Main file: `app/streamlit_app.py`
   - App URL: choose a name (e.g., `cornell-factor-lake`).
2. Add the secrets (Settings → Secrets):

```toml
AWS_ACCESS_KEY_ID = "<the app's key id>"
AWS_SECRET_ACCESS_KEY = "<the app's secret key>"
AWS_DEFAULT_REGION = "us-east-1"
FACTOR_LAKE_BACKTEST_LAMBDA = "<the value of LAMBDA_FUNCTION_NAME>"
```

3. Save; the app restarts. Open the app URL: the sidebar should name the Lambda, and Run Portfolio Analysis should return results. The app is open access (the password gate is disabled in the code).

Details: [DOCS/DEPLOYMENT.md](DOCS/DEPLOYMENT.md).

## What a merge to `main` does
- Streamlit Cloud redeploys the app.
- **Deploy Backtest Lambda** runs the tests and redeploys the Lambda when the merge changed `src/`, `aws_lambda/`, `scripts/deploy_backtest_lambda.py` or `uv.lock`. A red run means the Lambda may be behind `main`: rerun it with Run workflow.
- The docs site is republished.

## The preview gate
Sample rows in the Data Viewer stay hidden until Prof. Steward approves them. An admin turns them on by deploying the Lambda with `--preview-approved` and setting `FACTOR_LAKE_WRDS_PREVIEW_APPROVED = "true"` in the app's secrets, and off with `--preview-disabled`. A redeploy with neither flag keeps the current setting. Steps: [DOCS/WRDS_DATA_PREVIEW.md](DOCS/WRDS_DATA_PREVIEW.md).

## The 1-year results clean-up
**Delete old results** runs every Monday and deletes saved results older than 1 year from `backtest-results/`; it never touches the market data. Run by hand, it is a dry run unless **Delete them** is ticked. GitHub pauses scheduled workflows after 60 days without repo activity, so check it at the start of a semester.

## Ops checklist for a new admin
- [ ] Has GitHub admin access to `cornell-sysen-5900/Factor-Lake` and can see the Actions secrets and variables
- [ ] Can open the S3 bucket and the backtest Lambda in the AWS console
- [ ] Knows who can rotate the two AWS keys
- [ ] Can open the Streamlit Cloud app settings, edit secrets, and trigger a redeploy
- [ ] Has run the smoke test in [DOCS/STREAMLIT_ADMIN_GUIDE.md](DOCS/STREAMLIT_ADMIN_GUIDE.md)

## Maintenance tips
- If a key leaks, rotate it: create a new key in AWS, replace it in Streamlit Cloud or GitHub, check it works, then delete the old key.
- If the sidebar says Lambda is not configured, set `FACTOR_LAKE_BACKTEST_LAMBDA` in the app's secrets.
- If a backtest fails, see the troubleshooting table in [DOCS/AWS_LAMBDA_BACKTESTS.md](DOCS/AWS_LAMBDA_BACKTESTS.md).
- Keep `.env` and `.streamlit/secrets.toml` out of git (already in `.gitignore`).

Legacy: Supabase is only a fallback in the code and needs no admin work; see [DOCS/SUPABASE_SETUP.md](DOCS/SUPABASE_SETUP.md).

## Need stronger access control later?
- Re-enable the password gate, or use Streamlit Authenticator (per-user logins).
- Move to a private Streamlit Cloud workspace or Cloud Run behind an identity-aware proxy.
