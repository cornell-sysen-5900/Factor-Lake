# Supabase (Legacy)

> **Archive.** Factor-Lake runs on WRDS data in AWS S3 with backtests in AWS Lambda ([Architecture](ARCHITECTURE.md)). You do not need Supabase to use, develop or deploy the app. This page replaces the Supabase Setup, Upload Tool and Maintenance guides and keeps only what is still true.

## What is still in the repo

The app no longer reads Supabase: new analyses are WRDS only, and the Legacy data load is no longer called from the app. The code below is kept so the old data can still be read, archived or copied.

| Part | What it does |
|---|---|
| `src/supabase_client.py` | `SupabaseManager` reads the `Full Precision Test` table and the `last_price_mapping` delisting table |
| `app/streamlit_utils.py` | `get_data_source()` picks Supabase only when `FACTOR_LAKE_DATA_SOURCE` is `supabase`, or when no AWS key is set |
| `scripts/archive_supabase_tables.py` | Saves every Supabase table as Parquet in a GitHub Release |
| `scripts/publish_data_to_s3.py --from-supabase` | Copies the old tables to S3 (see [AWS S3 Data Source](AWS_S3_DATA.md)) |
| `tools/run_data_upload_supabase.sh` | Creates one Supabase table per CSV, Excel or Parquet file and uploads it |
| `tests/integration/test_supabase.py`, `test_backtest_regression.py` | Run only when the two Supabase settings below are set |
| **Keepalive** workflow | Pings the Supabase project once a day so the free tier does not pause it |

## Settings

| Name | Where | Value |
|---|---|---|
| `SUPABASE_URL` | `.env`, `.streamlit/secrets.toml`, or GitHub Actions secrets (Keepalive) | The project URL |
| `SUPABASE_KEY` | Same places | The publishable (anon) key, which can only read |

Both come from the [Factor Lake Supabase Project](https://supabase.com/dashboard/project/ozusfgnnzanaxpcfidbm) (Project settings, API Keys). The service role key bypasses row-level security: use it only for the archiver and the upload tool, and never put it in the app, in Streamlit secrets or in git.

## Archive the tables

1. Copy `.env.example` to `.env`, then uncomment and fill in `SUPABASE_URL` and `SUPABASE_KEY` (here the service role key, so the script can read the schema).
2. Install the GitHub CLI (`gh`) and sign in (`gh auth login`).
3. Run the archiver:

    ```bash
    uv run python scripts/archive_supabase_tables.py
    ```

## Upload a file

1. Once per project, create the `execute_sql` function in the Supabase SQL Editor. The SQL is at the top of `tools/data_upload_supabase.py`.
2. From the repo root, with `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` set in the environment:

    ```bash
    bash tools/run_data_upload_supabase.sh <file-or-folder> [table-name]
    ```

The tool creates the table (named after the file unless you give a name), turns on row-level security with a public read policy, uploads in batches and checks the row count.

## If you change a table

`SupabaseManager` expects these columns, so keep their names and types:

- In `Full Precision Test`: `Ticker` (or `Ticker-Region`), `Year`, `Ending_Price`, `Next-Years_Return`, and the factor columns listed in `app/streamlit_config.py` and `src/factor_registry.py`.
- In `last_price_mapping`: `ticker`, `last_date`, `last_price`.

After a change, run `uv run pytest tests/integration/test_supabase.py -v` with the two settings set.

## The old guides

The full step-by-step guides are in the repo history: [Supabase Setup](https://github.com/cornell-sysen-5900/Factor-Lake/blob/905a633/DOCS/SUPABASE_SETUP.md), [Supabase Upload Tool](https://github.com/cornell-sysen-5900/Factor-Lake/blob/905a633/DOCS/SUPABASE_UPLOAD_TOOL.md) and [Supabase Maintenance](https://github.com/cornell-sysen-5900/Factor-Lake/blob/905a633/DOCS/SUPABASE_MAINTENANCE_GUIDE.md).
