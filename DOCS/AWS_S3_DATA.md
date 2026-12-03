# AWS S3 Data Source

Use this guide when you need to configure, update, or troubleshoot where the Factor-Lake app loads its market data from.

## Latest WRDS data

The newest data version is **`s3://sysen-5900-factor-lake/factor-lake-data/wrds_2026_11/`** (data version
2026-11-07), built by the WRDS pipeline in [`pipeline/`](https://github.com/cornell-sysen-5900/Factor-Lake/blob/main/pipeline/README.md) from the November 2026 WRDS,
Fama-French and FRED pulls ([`pipeline/PULLS_V2.md`](https://github.com/cornell-sysen-5900/Factor-Lake/blob/main/pipeline/PULLS_V2.md) lists every query). The point-in-time
panel runs from **2002-07 to 2026-09**. Every column is described in
[`pipeline/DATA_DICTIONARY.md`](https://github.com/cornell-sysen-5900/Factor-Lake/blob/main/pipeline/DATA_DICTIONARY.md) (schema only; its "Data version 2" note at the top
sums up coverage, membership eras, index weights, GICS and thin early analyst data). To build the next version,
follow [`pipeline/DATA_UPDATE_GUIDE.md`](https://github.com/cornell-sysen-5900/Factor-Lake/blob/main/pipeline/DATA_UPDATE_GUIDE.md). **The app's WRDS mode and the backtest Lambda read
this folder** (`DEFAULT_WRDS_DIR` in `src/wrds_data.py`); Legacy reads its own files and is unchanged.

| key under wrds_2026_11/ | contents |
|---|---|
| `factor_panel_monthly.parquet` | point-in-time factor panel: every Russell 2000 member at each month end from 2002-07, with fundamental, price and analyst factors, betas and next-month return |
| `universe_periods.parquet` | each stock's Russell 2000 membership periods, with their source |
| `returns_monthly.parquet` | monthly returns of every stock ever in the index, delisting returns included |
| `prices_daily/year=YYYY/data.parquet` | daily CRSP prices, returns, shares and market cap, one file per year from 1997 |
| `prices_daily/_manifest.json` | the years, rows and columns of the daily files (uploaded last) |
| `market_daily.parquet`, `market_monthly.parquet` | Russell 2000 index and ETF returns, Fama-French factors, Treasury and Moody's yields, from 1997 (IWM from 2000-05, IWN and IWO from 2000-07) |
| `rv_multiples_monthly.parquet` | valuation multiples with their GICS industry and sector percentile ranks |
| `rv_peer_stats_monthly.parquet` | peer percentiles of every multiple by GICS industry and month |
| `dcf_inputs_annual.parquet` | annual statements and FCFF for DCF valuation |
| `estimates_consensus.parquet` | the full IBES consensus (7 measures, FY1-FY3 and long-term growth), linked to permno |
| `fundamentals_quarterly.parquet` | quarterly Compustat statements, TTM sums and quarter-end factors |
| `security_master.parquet` | ids, names and GICS classification of every stock |
| `column_stats.parquet` | statistics of every column of the other files |

Two files are added to the folder after the upload, each by its own script, built from the folder's
`prices_daily/` and read by the backtest Lambda only for the runs that need it:

| key under wrds_2026_11/ | contents | built by | read for |
|---|---|---|---|
| `dollar_volume_monthly.parquet` | each stock's average daily dollar volume over its last 63 trading days, at each month end | `scripts/build_dollar_volume.py` | the liquidity limit |
| `returns_daily.parquet` | every stock's daily return (delisting returns included) from 2001-06 | `scripts/build_daily_returns.py` | volatility targeting |

Both scripts are dry runs unless `--upload`, and never replace a file that exists. See
[Backtests in AWS Lambda, section 13](AWS_LAMBDA_BACKTESTS.md#13-volatility-targeting).

New in this version:
- **Membership from 2002.** `membership_source` says where a stock's membership comes from: `client_list` (the
  annual Russell 2000 lists on each 9/30, used before 2008-02; each list counts from the June reconstitution until the
  next, with no mid-year additions), `iwm` (IWM's holdings, from 2008-02) or `client_fill` (list members the old IWM
  fund id hides, 2008-02 to 2010-05).
- **`index_weight_source`**: `iwm`, or `client_list_static_930` before 2008-02, where `index_weight` is the list's 9/30
  weight held for the year. Don't weight portfolios with it; backtests use market cap.
- **GICS at four levels** with names (`gsector_name`, `ggroup_name`, `gind_name`, `gsubind_name`) and `gics_source`
  (`current_header`: each company's current classification applied to all history; there is no historical GICS).

Where each source ends: CRSP prices 2026-09-30, IWM holdings 2026-06-30, Compustat 2026-11 (datadate), IBES
2026-08-20, Fama-French 2026-09-30, FRED 2026-11-05.

**Previous version.** `wrds_2026_10/` (data version 2026-10-25, panel 2008-04 to 2026-09) stays in S3 unchanged.
To roll back, set `DEFAULT_WRDS_DIR = 'wrds_2026_10'` and `FIRST_MONTH = '2008-04'` (`src/wrds_calendar.py`) and
merge: CI redeploys the Lambda with that folder. Analyses saved on either version keep opening by their ID. Each new
data pull gets its own `wrds_YYYY_MM/` folder, and this section is updated to point at it. How the folder is built,
uploaded and inspected: [`pipeline/README.md`](https://github.com/cornell-sysen-5900/Factor-Lake/blob/main/pipeline/README.md); the S3 setup:
[Configure the app](#2-configure-the-app) below.

## 1. Know the setup

1. The Streamlit app still runs on Streamlit Community Cloud.
2. The market data lives in AWS S3 as two Parquet files, not in a database.
3. S3 is always on. It does not pause after a week without traffic the way the free-tier Supabase project did.
4. The app downloads the data once per server process (about 1–2 seconds) and shares that copy with every user session for 6 hours.

| File | Former Supabase table | Contents |
|---|---|---|
| `s3://sysen-5900-factor-lake/factor-lake-data/full_precision_test.parquet` | `Full Precision Test` | Yearly factor data for the investment universe |
| `s3://sysen-5900-factor-lake/factor-lake-data/last_price_mapping.parquet` | `last_price_mapping` | Delisting dates and last prices |

Every publish also keeps a copy under `factor-lake-data/archive/<UTC timestamp>/` for rollback.

## 2. Configure the app

Add these to the Streamlit Cloud app's **Secrets** (or `.streamlit/secrets.toml` / `.env` locally):

```toml
AWS_ACCESS_KEY_ID = "your-access-key-id"
AWS_SECRET_ACCESS_KEY = "your-secret-access-key"
AWS_DEFAULT_REGION = "us-east-1"
```

1. The app reads saved analyses and WRDS holdings from S3 with these keys.
2. Optional: `FACTOR_LAKE_S3_BUCKET` (default `sysen-5900-factor-lake`) and `FACTOR_LAKE_S3_PREFIX` (default `factor-lake-data`) point the app at other files.
3. The app only needs read access. Ask the AWS account owner for a key whose policy allows just `s3:GetObject` on `arn:aws:s3:::sysen-5900-factor-lake/factor-lake-data/*`, rather than reusing a key that can write or delete.
4. Never commit keys. `.env` and `.streamlit/secrets.toml` are in `.gitignore`.

## 3. Publish new data

Use `scripts/publish_data_to_s3.py` with a key that can write to the bucket.

1. Put `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in `.env`.
2. Check the files first without uploading:

```bash
uv run python scripts/publish_data_to_s3.py --universe new_data.xlsx --delisting last_price_mapping.csv --dry-run
```

3. Publish:

```bash
uv run python scripts/publish_data_to_s3.py --universe new_data.xlsx --delisting last_price_mapping.csv
```

4. Files can be `.csv`, `.xlsx`, `.xls` or `.parquet`, with the same columns as the former Supabase tables.
5. The script refuses files the app could not use (for example, no `Date` column), uploads, and reads the file back to confirm the row count.
6. The app picks up the new data within 6 hours. To see it immediately, reboot the app from Streamlit Cloud (Manage app → Reboot app).
7. Legacy: `--from-supabase` copies the old Supabase tables instead; it applies only to the Legacy fallback (see [Supabase (Legacy)](SUPABASE_LEGACY.md)).

## 4. Publish the daily stock data

The daily CRSP prices for the Russell 2000 universe (`russell2000_cleaned.csv`, about 7.5 million rows) are published separately with `scripts/publish_daily_data_to_s3.py`. The app does not use them: volatility
targeting reads the WRDS folder's own daily returns (`returns_daily.parquet`, above).

1. Put `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` (a key that can write to the bucket) in `.env`.
2. Check the file first. This cleans it and writes the Parquet files locally without uploading:

```bash
uv run python scripts/publish_daily_data_to_s3.py path/to/russell2000_cleaned.csv --dry-run --output-dir daily_parquet
```

3. Publish:

```bash
uv run python scripts/publish_daily_data_to_s3.py path/to/russell2000_cleaned.csv
```

   Add `--start-date 2010-01-01` to drop earlier rows. The data published on 2026-10-15 used this option: 6.57M rows, 5,117 securities, 2010-01-04 to 2024-12-31.
4. It first checks that the AWS keys can write to the bucket (a few seconds), so a wrong key fails right away with a readable message. Expect about 1 minute and under 1 GB of memory for 7.5 million rows.

The cleaning matches the old daily loader and the yearly data:

- Column names can be upper or lower case: `date`, `permno`, `ticker`, `prc`, `cfacpr`, `shrout`, `ret`, `vol`. Other columns are not published, and the script lists them.
- Placeholders such as `--`, CRSP letter codes, and CRSP's numeric missing codes become missing values. That covers returns below -100% (-66, -77, -88, -99), negative volume, and shares outstanding of 0.
- Rows without a date, a price or an identifier are dropped. A price of 0 counts as missing.
- `prc` is made positive, because CRSP marks bid/ask midpoints with a negative price.
- `prc_adj` = `prc / cfacpr` (split-adjusted).
- `mkt_cap` = `prc × shrout`, in $ thousands.
- For duplicate `permno`/date rows, the first one is kept. If the file has no `permno` column, only exact copies are dropped, because share classes can share a ticker. The script reports how many ticker/date pairs still have more than one row.

What ends up in S3:

| File | Contents |
|---|---|
| `factor-lake-data/daily_prices/year=YYYY/data.parquet` | One file per year, sorted by security and date |
| `factor-lake-data/daily_last_prices.parquet` | Each security's last trading day and price. `ended_early` is set when its rows stop more than 7 days before the data ends. That is a delisting, or leaving the universe if the file only covers Russell 2000 membership periods |
| `factor-lake-data/daily_prices/_manifest.json` | Years, row counts, columns and the cleaning summary. Uploaded last, so readers never see a half-published set |

Read it in Python with `S3DataManager().read_daily_prices(years=[2020, 2021])`. Leave out `years` to load everything.

Re-publishing replaces the yearly files in place and uploads the manifest last. If a re-publish is interrupted, run it again before using the data.

## 5. Roll back a bad publish

1. Find the previous good copy under `factor-lake-data/archive/` in the S3 console.
2. Download its two files and publish them again with step 3.

## 6. Check the app under load

`scripts/load_test_sessions.py` opens 5 browser sessions at the same time, and each runs a full WRDS backtest in AWS Lambda: it sets a rebalancing frequency and an initial AUM (different for every session and run, so nothing comes from the result cache), picks a factor, clicks Run Portfolio Analysis, opens Results and runs the cohort comparison.

1. Run it against the live app from the Actions tab (Load Test → Run workflow, `.github/workflows/load-test.yml`). It only runs when someone starts it. A failed run means at least one session failed; screenshots are attached to the run.
2. Or run it locally:

```bash
pip install playwright && playwright install chromium
python scripts/load_test_sessions.py --url http://localhost:8501 --rounds 3
```

## 7. Troubleshoot

1. **"AWS credentials are not configured"**: add `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` to the app's secrets.
2. **"Could not read s3://... (AccessDenied)"**: the key cannot read that file. Check its IAM policy.
3. **"Could not read s3://... (NoSuchKey)"**: the file was not published, or the bucket or prefix setting is wrong.
4. After fixing secrets, reboot the app so the new values load.

## 8. Cost

At standard S3 prices (us-east-1), costs are well under $1 per month, far inside the $50 per month budget:

- Storage is about $0.023 per GB-month. The yearly data is about 8 MB per publish and the daily data about 300 MB.
- Downloads cost about $0.0004 per 1,000 requests.
- Data transfer out stays within the AWS free tier at this volume.
