# Streamlit Admin Workflow

Use this guide when you need to keep the production [Factor-Lake Streamlit App](https://cornellfactorlake.streamlit.app/) running correctly.

## 1. Know the production path

1. Source of truth lives in the [Factor-Lake GitHub Repo](https://github.com/cornell-sysen-5900/Factor-Lake).
2. Production app runs from `app/streamlit_app.py`.
3. Every backtest runs in the backtest Lambda, which reads the WRDS data in AWS S3 and saves each result there. The app holds no market data. See [Architecture](ARCHITECTURE.md).
4. The app deploys through [Streamlit Cloud](https://share.streamlit.io/). The Lambda deploys through the **Deploy Backtest Lambda** GitHub Action.

## 2. Check the app after every merge

1. Confirm the change is merged to `main`.
2. Open the Streamlit Cloud app dashboard.
3. Confirm the latest commit is the one you expect.
4. Wait for the build or restart to finish.
5. If the merge changed `src/`, `aws_lambda/`, `scripts/deploy_backtest_lambda.py` or `uv.lock`, open GitHub Actions and confirm **Deploy Backtest Lambda** passed. It runs the tests, redeploys the Lambda and checks it against a local run. A red run means the Lambda may be behind `main`; rerun it with Run workflow.
6. Open the live app URL.

## 3. Run the production smoke test

1. Leave the default sidebar settings in place. The sidebar should name the backtest Lambda; if it says Lambda
   is not configured, check `FACTOR_LAKE_BACKTEST_LAMBDA` in the app's secrets.
2. Select at least one factor in Analysis.
3. Click Run Portfolio Analysis. There is nothing to load first: the backtest runs in AWS Lambda.
4. Confirm the Results tab renders metrics and charts, with an Analysis ID.
5. Change one factor or direction and run again. Confirm a second run tab appears and is selected, and that clicking the first tab still shows its original settings.

## 4. If the app did not redeploy

1. Sign in to Streamlit Cloud with your GitHub account, then open the app logs from the app control panel.
2. Check for import, dependency, or secret errors.
3. Confirm `pyproject.toml` includes new dependencies.
4. Trigger a restart or redeploy from the control panel if needed.
5. Re-test the app after the fix.

## 5. Manage secrets safely

1. Streamlit Cloud secrets hold what the app needs: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION` and `FACTOR_LAKE_BACKTEST_LAMBDA`, plus `FACTOR_LAKE_WRDS_PREVIEW_APPROVED` once the preview is approved (section 8).
2. GitHub Actions holds what the workflows need (Settings → Secrets and variables → Actions): the secrets `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `SAFETY_API_KEY`, and the variables `LAMBDA_ROLE_ARN` and `LAMBDA_FUNCTION_NAME`.
3. Give the app its own key that cannot write to S3. The GitHub Actions key deploys the Lambda and deletes old results, so it needs more; keep the two apart.
4. Keep `.env` and `.streamlit/secrets.toml` local for development. Never commit real secrets.
5. To rotate a key: create the new one in AWS, replace it in Streamlit Cloud or GitHub, check it (the smoke test for the app's key; Run workflow on **Deploy Backtest Lambda** for the GitHub key), then delete the old key in AWS.
6. After any secret change, reboot the app and rerun the smoke test.

What each secret is for: [Deployment](DEPLOYMENT.md#step-1-prepare-the-secrets).

## 6. Review app settings when needed

1. Open the Streamlit Cloud app settings.
2. Review app visibility and access.
3. Review restart and resource settings.
4. Review any deployment-related configuration.
5. Use caching or usage windows if you need to reduce pressure on the app.

## 7. Handle common incidents

### Run Portfolio Analysis is disabled

1. The sidebar says Lambda is not configured: add `FACTOR_LAKE_BACKTEST_LAMBDA` to the app's secrets.
2. Reboot the app and rerun the smoke test.

### Analysis fails or a saved analysis will not open

1. Read the message in the app, then the app logs.
2. For "Could not call the backtest Lambda" or "The backtest Lambda failed", use the table in [Backtests in AWS Lambda](AWS_LAMBDA_BACKTESTS.md#7-troubleshoot). The function's CloudWatch logs show each run.
3. For "AWS credentials are not configured" or an S3 `AccessDenied`, use [AWS S3 Data Source](AWS_S3_DATA.md#7-troubleshoot).
4. Check the last **Deploy Backtest Lambda** run. If it failed, the Lambda may be running older code than the app.
5. Re-test after the fix.

## 8. Keep the preview gate and the results clean-up in order

1. **Preview gate.** Sample rows in the Data Viewer need Prof. Steward's approval. Deploying the Lambda with `--preview-approved` turns them on and `--preview-disabled` turns them off; the app also needs `FACTOR_LAKE_WRDS_PREVIEW_APPROVED = "true"` in its secrets. The redeploy on a merge passes neither flag, so it keeps the current setting. Steps: [Deployment](DEPLOYMENT.md#the-preview-gate).
2. **Results clean-up.** The **Delete old results** GitHub Action runs every Monday and deletes saved results older than 1 year. Its job summary says how many files it deleted. GitHub pauses scheduled workflows in a repository with no activity for 60 days, so check it at the start of a semester. Details: [Deleting old results](AWS_LAMBDA_BACKTESTS.md#12-deleting-old-results).

## 9. Check docs deploys when docs change

1. Open GitHub Actions in the [Factor-Lake GitHub Repo](https://github.com/cornell-sysen-5900/Factor-Lake).
2. Confirm `Deploy MkDocs to GitHub Pages` passed.
3. Open the published docs site.
4. Confirm the new guide appears under Guides.

## 10. Finish a semester handoff

1. Confirm app access still works.
2. Confirm the AWS keys in Streamlit Cloud and GitHub Actions are still active.
3. Confirm the last **Deploy Backtest Lambda** and **Delete old results** runs passed.
4. Run and record a smoke test.
5. Share the current access and support path with the course staff. The access a new admin needs is in the repo's [ADMIN_README.md](https://github.com/cornell-sysen-5900/Factor-Lake/blob/main/ADMIN_README.md).

## 11. Related guides

1. [Factor Lake User Guide](FACTOR_LAKE_USER_GUIDE.md)
2. [Architecture](ARCHITECTURE.md)
3. [Deployment](DEPLOYMENT.md)
4. [AWS S3 Data Source](AWS_S3_DATA.md)
5. [Backtests in AWS Lambda](AWS_LAMBDA_BACKTESTS.md)

Supabase is only a Legacy fallback in the code; see [Supabase Setup](SUPABASE_SETUP.md).

## 12. Reference

Use this section when you want the operational details that sit behind the checklist.

1. The app entrypoint is `app/streamlit_app.py`.
2. The app sends each backtest to the Lambda named in `FACTOR_LAKE_BACKTEST_LAMBDA`, and opens saved analyses straight from S3.
3. Streamlit Cloud redeploys the app after pushes to `main`; **Deploy Backtest Lambda** redeploys the Lambda when the code it runs changed.
4. The AWS keys and `FACTOR_LAKE_BACKTEST_LAMBDA` must exist in production secrets.
5. The smoke test should always include an analysis run, Results rendering and an Analysis ID.
6. If docs changed, verify the GitHub Actions workflow for MkDocs as part of the same release check.
