# Streamlit Admin Guide

How to keep the production [Factor-Lake app](https://cornellfactorlake.streamlit.app/) running. The app runs
`app/streamlit_app.py` from `main` on [Streamlit Cloud](https://share.streamlit.io/). Every backtest runs in
the backtest Lambda, which reads the WRDS data in AWS S3 and saves each result there. See
[Architecture](ARCHITECTURE.md) for how the parts connect and [Deployment](DEPLOYMENT.md) to set them up.

## 1. Get access

- **GitHub.** Admin on `cornell-sysen-5900/Factor-Lake`, to open Settings → Secrets and variables → Actions and
  to run workflows by hand (**Deploy Backtest Lambda**, **Delete old results**, **Load Test**).
- **Streamlit Cloud.** Sign in with GitHub. An app admin can reboot the app, read its logs, edit its secrets
  and set its URL.
- **AWS.** Ask the AWS account owner for console access to the class account. You need to browse the
  `sysen-5900-factor-lake` bucket (`factor-lake-data/wrds_YYYY_MM/` is the data, `backtest-results/` the saved
  results), open the backtest function and its CloudWatch logs, and create and delete the two keys below. The
  class student keys cannot use IAM; if yours cannot either, the account owner rotates the keys.

| Key | Stored in | What it may do |
|---|---|---|
| The app's key | Streamlit Cloud secrets | Read the data, list the results, invoke the Lambda. No S3 writes |
| The GitHub Actions key | GitHub Actions secrets | Deploy the Lambda, read the data, delete old results |

Exact permissions: [AWS S3 Data Source](AWS_S3_DATA.md#2-configure-the-app),
[Deploy from CI](AWS_LAMBDA_BACKTESTS.md#deploy-from-ci) and
[Deleting old results](AWS_LAMBDA_BACKTESTS.md#12-deleting-old-results).

## 2. Check the app after a merge

1. In the Streamlit Cloud dashboard, confirm the latest commit is the one you expect and the build finished.
2. If the merge changed `src/`, `aws_lambda/`, `scripts/deploy_backtest_lambda.py` or `uv.lock`, confirm
   **Deploy Backtest Lambda** passed in GitHub Actions. A red run means the Lambda may be behind `main`; rerun
   it with Run workflow.
3. If the merge changed the docs, confirm **Deploy MkDocs to GitHub Pages** passed and the change is on the
   [docs site](https://cornell-sysen-5900.github.io/Factor-Lake/).
4. Run the **smoke test** on the live app:
    1. The sidebar names the backtest Lambda.
    2. Select a factor and click **Run Portfolio Analysis**. Results shows metrics, charts and an Analysis ID.
    3. Change a factor or direction and run again. A second run tab appears and is selected, and the first
       tab still shows its own settings.

If the app did not redeploy, read its logs in Streamlit Cloud for import, dependency or secret errors, confirm
`pyproject.toml` has any new dependency, then reboot the app.

## 3. Manage secrets

No keys or account IDs belong in the repo or in these docs. `.env` and `.streamlit/secrets.toml` stay on your
computer. The app's secrets are in Streamlit Cloud and the workflows' secrets and variables in GitHub Actions;
[Deployment](DEPLOYMENT.md#step-1-prepare-the-secrets) lists each one.

- **Keep the two keys apart.** The app's key cannot write to S3; the GitHub Actions key can do more.
- **To rotate a key**, create the new one in AWS and replace it in Streamlit Cloud or GitHub. Check it (the
  smoke test for the app's key; Run workflow on **Deploy Backtest Lambda** for the GitHub key), then delete
  the old key in AWS.
- **After changing the app's secrets**, reboot the app and run the smoke test.

## 4. Handle incidents

Read the message in the app, then the app's logs. Run the smoke test after every fix.

- **Run Portfolio Analysis is disabled** and the sidebar says Lambda is not configured: add
  `FACTOR_LAKE_BACKTEST_LAMBDA` to the app's secrets.
- **An error that names the Lambda**: see [Lambda troubleshooting](AWS_LAMBDA_BACKTESTS.md#7-troubleshoot).
  The function's CloudWatch logs show each run.
- **An error about AWS credentials or `AccessDenied`**: see [S3 troubleshooting](AWS_S3_DATA.md#7-troubleshoot).
- **Results look older than the code**: check the last **Deploy Backtest Lambda** run. If it failed, the
  Lambda is running older code than the app.
- **The app will not start**: check that the secrets are valid TOML and `pyproject.toml` has every dependency.

## 5. Preview gate and results clean-up

- **Preview gate.** Sample rows in the Data Viewer need Prof. Steward's approval, a flag on the Lambda and a
  matching secret in the app. A merge never changes it. To turn it on or off, see
  [WRDS Data Preview](WRDS_DATA_PREVIEW_ADMIN.md#the-gate).
- **Results clean-up.** The **Delete old results** workflow runs every Monday and deletes saved results older
  than 1 year; its job summary says how many. GitHub pauses scheduled workflows after 60 days without
  repository activity, so check it at the start of a semester. Details:
  [Deleting old results](AWS_LAMBDA_BACKTESTS.md#12-deleting-old-results).

## 6. Hand off at the end of a semester

1. Run the smoke test and record the result.
2. Confirm the keys in Streamlit Cloud and GitHub Actions are still active, and that the last **Deploy
   Backtest Lambda** and **Delete old results** runs passed.
3. Give the next admin the access in section 1. Confirm they can use each part of it and know who can rotate
   the two keys, and tell the course staff who the admin now is.

Supabase is only a Legacy fallback in the code; see [Supabase (Legacy)](SUPABASE_LEGACY.md).
