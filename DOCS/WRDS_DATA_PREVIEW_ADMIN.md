# WRDS Data Preview: how it works and how to turn it on/off

For admins and developers. The **Data Viewer** tab shows a small sample of the WRDS data; what the user sees
and does is in the [user guide](FACTOR_LAKE_USER_GUIDE.md#8-preview-the-data). This page covers how the Lambda
serves the sample, its limits, and the gate that turns it on or off.

## How it works

- **The Lambda action.** `wrds_preview` accepts only `gics_filter` in `request`. It never calls the backtest
  engine, creates an analysis ID, or downloads the returns or market files.
- **Rows.** One per company: its most recent matching row, newest first (ties by PERMNO). It is never one
  company's time series.
- **Filter.** The deepest GICS level with a choice defines the filter, and an empty list means everything
  inside its parent. Sector falls back to the SIC code; the finer levels need a GICS code, exactly as in the
  backtest filter.
- **The index.** `scripts/build_wrds_preview.py` scans the panel and keeps, for every sector and sub-industry
  cell, the 10 companies with the most recent rows, one row each. Every supported filter is a union of cells,
  so picking from the index gives the same 10 rows as filtering the full panel, including for rare
  classifications.
- **Never stale.** The index is a small Parquet file tied to the panel's ETag and to an algorithm version
  (`v2`; `v1` indexes are ignored). The Lambda reads only the index, keeps one version in memory and checks the
  panel's ETag on every request. A changed panel without a rebuilt index returns an unavailable message, not
  old rows. There is no per-filter cache.
- **In the app.** The table is escaped static HTML, with no CSV button and no dataframe toolbar. An empty
  result is explained and a missing value is shown as a dash. The session keeps one result at most and never
  loads the panel or the index.

## Limits

- **Rows.** At most 10, enforced twice: the Lambda returns at most 10 rows, one per company, and the app
  checks the response again (at most 10 rows, no repeated PERMNO).
- **Fields.** Only identifiers, classification fields, price, market cap and the allowlisted factor fields,
  under their raw column names. Forward returns are excluded.
- **Sizes.** Index: at most 100,000 rows and 16 MiB compressed. Response: at most 2 MiB.
- **Not copy prevention.** Values on screen are still readable in the browser.
- **Speed.** The target is a few seconds. Measure cold and warm Lambda latency and the app's memory on the
  development deployment; a warm request says nothing about a cold start.

## The gate

Sample display is off by default in the Lambda and in the app. **Prof. Steward must approve showing sample rows
before it is turned on for users.** Record the approval in the team's release checklist; this page is not
approval.

Rows are shown only when both flags are on:

| Where | Flag | Set by |
|---|---|---|
| Lambda | Environment variable `FACTOR_LAKE_WRDS_PREVIEW_APPROVED` | Deploying with `--preview-approved` |
| App | Secret `FACTOR_LAKE_WRDS_PREVIEW_APPROVED = "true"` | Streamlit Cloud secrets (or `.env` locally) |

The app's secret alone cannot open the gate, and a request cannot override the Lambda's flag. A deploy with
neither `--preview-approved` nor `--preview-disabled` keeps the function's current setting, so the redeploy on
a merge never changes it. A new function starts disabled.

## Turn it on

1. **Build the index** with your own AWS credentials. Never add them, or real sample files, to git.

    ```bash
    uv run python scripts/build_wrds_preview.py            # prepare it; AWS is not changed
    uv run python scripts/build_wrds_preview.py --upload   # upload it when the team is ready
    ```

    The upload writes only a versioned key under the current WRDS folder's `preview/`, overwrites nothing and
    verifies the uploaded bytes. It does not turn display on. Rebuild after each new panel version.

2. **Check it while disabled**, on the development Lambda first. The action should return `status: disabled`
   and no rows. Run the synthetic tests:

    ```bash
    uv run pytest tests/unit/test_wrds_preview.py tests/unit/test_wrds_preview_app.py
    ```

3. **After approval**, deploy with the flag, using the repository variables' values:

    ```bash
    uv run python scripts/deploy_backtest_lambda.py --role-arn "<LAMBDA_ROLE_ARN>" \
        --function-name "<LAMBDA_FUNCTION_NAME>" --leave-lifecycle-rules --preview-approved
    ```

4. **Set the app's secret** `FACTOR_LAKE_WRDS_PREVIEW_APPROVED = "true"` and reboot the app.
5. **Verify**: unfiltered previews, every GICS level, rare and empty filters, partial years, timeouts, a missing
   index, cold and warm latency, and the app's memory after repeated filters. Reopen saved analyses in Results
   and Compare.

Permissions: the Lambda's role reads the panel's metadata and the index under the WRDS prefix (the existing
read policy covers both). Whoever builds the index needs write access to the index key.

## Turn it off

1. Deploy as in step 3 with `--preview-disabled` (or set the Lambda's variable to `false`).
2. Remove the app's secret or set it to `"false"`, and reboot the app.

The app clears its session's preview the next time the viewer is drawn. Values already on a user's screen
cannot be recalled.

## Keep the data out of the repo

All committed tests use synthetic data. Keep real rows, statistics of the data, credentials and private
measurement logs out of this public repository, its PR text and its commit messages.
