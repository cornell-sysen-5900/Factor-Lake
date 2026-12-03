# Save, import and name backtests

Each run in **Results** has a row of actions beside **Remove this run**:

- **Rename** names the run (up to 100 characters) and adds a note (up to 1,000 characters).
  The tab label shows the name, then the automatic label's details in brackets, e.g.
  **Run 3: Value test (WRDS, Quarterly, 25 bps)**; leave the name empty to restore the
  automatic label. The note is shown under the actions. Names and notes are session-only;
  exported settings files keep them.
- **Export settings (JSON)** downloads the exact inputs used for that run, with its name and
  note, independently of the current sidebar.
- **Use these settings** loads the run's inputs into the Analysis tab and opens it, so you can
  change them and run again. It runs nothing.

To restore a configuration from a file, open **Import settings from file** on the **Analysis**
tab (below the factors, above the run buttons) and choose the file. The settings are applied
as soon as the file is chosen: the factors and sidebar show them, and the box says
**Settings imported** (or why the file could not be imported) and empties, ready for another
file. Import does not execute a backtest or fetch market data. If the file has a name, the next run gets it
(shown above the run buttons); **Clear Parameters** forgets it. **Clear Parameters**
preserves saved runs and their names, notes and results.

New runs support WRDS settings, including factors and directions, years, investment, weighting, factor
combination, ESG and GICS filters, trading costs, holding size, liquidity limit, volatility targeting and
rebalancing frequency.
WRDS import requires a configured backtest Lambda. Legacy files remain parseable and exportable for reference,
but the app rejects their import for a new run and disables Use these settings on saved Legacy runs.
Opening the original Legacy result by ID or share link remains supported.

Files contain inputs and annotations only: no credentials, source data, calculation
results, AWS configuration or analysis IDs. Exporting and importing the same file restores
the same settings. Identical results also require the same market data and calculation
logic. Import invalidates the currently filtered local data and Data Viewer while keeping
cached source data and saved results.

## File format and validation

Version 1 uses `schema_version`, `data_mode`, `name`, `note`, `settings`, and `factors`.
Factors are identified by data columns rather than display labels. All required fields,
types, modes, supported factors/sectors, directions, ranges and date ordering are checked
before any inputs change. Files larger than 64 KB, duplicate JSON keys, extra fields,
unknown schema versions, nonfinite values and malformed JSON are rejected with an error.

WRDS settings with a GICS filter (the sidebar's Filter level) also have `gics_filter`
(`{"level": "industry", "codes": [401010]}`; levels `sector`, `industry_group`, `industry`,
`sub_industry`) and an empty `selected_sectors`. Older WRDS files, with `selected_sectors`
only, still import, at the Sector level.

WRDS settings with rank weighting also have `use_rank_weight` (`true`), with `use_market_cap_weight`
`false`, and at least one factor, even at `top_pct` 100. Files without it, including older ones, import at
equal or market cap weight.

WRDS settings with a liquidity limit also have `liquidity_limit` (`20`, `10` or `5`: the most a
position may be, in percent of the stock's daily dollar volume). Files without it, including older
ones, import at No limit.

WRDS settings with volatility targeting also have `vol_target`
(`{"target_pct": 15.0, "window_days": 63, "estimator": "sample", "max_leverage": 2.0, "borrow_spread_bps": 50.0}`;
windows 21, 63, 100, 126 or 252 days, estimator `sample` or `ewma`, cap 1.0, 1.5 or 2.0). It is never combined with
`liquidity_limit`. Files without it, including older ones, import with volatility targeting off.

This version supports the portfolio percentage and benchmark exposed by the current app
(default 10% and benchmark index 1). Export and Use these settings are unavailable (with the
reason on hover) for previously saved Legacy runs with other values, instead of silently
dropping them. Trading costs must be whole basis points, matching the current input control.

Names retain the unique run number in tab labels, so duplicate names are safe. Renaming
keeps the run's tab open and renames it in **This session's analyses** too. Annotation
edits affect session presentation only; they do not alter engine inputs, results, shared
analysis IDs or cache keys. Historical/shared analysis records retain their original labels.

## Demo (WRDS)

1. Select **ROA**, choose **Lower is better**, and set 2010-2020 and $2,500.
2. Run the analysis in the development Lambda.
3. **Rename** the run to **Value hypothesis** with a short note; show that its metrics stay the
   same. Click **Export settings (JSON)**.
4. Return to Analysis and click Clear Parameters. The saved run remains available.
5. In Results, click **Use these settings**: the Analysis tab opens with the run's factor,
   direction, dates and investment.
6. Clear Parameters again, then import the downloaded file under **Import settings from file**.
   The same inputs return, and the next run will be named **Value hypothesis**.
7. Click **Run Portfolio Analysis**. The same inputs give the same job, so it returns from the Lambda result
   cache with the first run's Analysis ID and metrics.
8. Import an invalid JSON file. The error appears in the import box and current inputs remain intact.

## Developer checks

```bash
uv sync --locked --group dev
uv run pytest tests/unit/test_strategy_config.py
uv run pytest
uv run streamlit run app/streamlit_app.py
```

The tests use synthetic data and fake AWS services. AppTest supplies file bytes at its
unsupported uploader boundary and exercises the Analysis tab's import and rerun, Use these settings,
widget updates, backtest execution, round trips and annotation edits.
