# WRDS pipeline plan

The rules of stages s00 to s09. Every stage is implemented and every phase is done (see [Status](#status)).
[Final outputs](#final-outputs) is what the pipeline delivers; every stage builds toward it. The review answers are in
[Decisions](#decisions) and are written into the stage rules below.

This file holds no statistics of the data: the repo is public and the data is licensed from WRDS. Each stage's
numbers are in its `processed/<stage>/summary.json`, the full data dictionary with stats is
`processed/DATA_DICTIONARY.md`, and the validation report is `processed/s09_validation/VALIDATION.md`, all next to
the data. The schema-only dictionary is [DATA_DICTIONARY.md](DATA_DICTIONARY.md).

## Final outputs

s08_export writes these files to `processed/final/` (Parquet, pyarrow, zstd). `scripts/upload_wrds.py` uploads the
Parquet files and `prices_daily/_manifest.json` to `s3://sysen-5900-factor-lake/factor-lake-data/wrds_YYYY_MM/`:
34 keys for the 2026-10 pull (11 tables, column_stats, the 21 yearly daily files, and the daily manifest last).
Every factor and multiple is a raw value; the app z-scores or ranks at each rebalance.

| S3 key under wrds_YYYY_MM/ | one row per | contents | built in | used by |
|---|---|---|---|---|
| factor_panel_monthly.parquet | index member, month end t (point in time) | ids, GICS at four levels with names and gics_source, membership_source, index weight, price, listed and company market cap, momentum, volatility, betas, the fundamentals used and their 12 statement factors, 8 price-scaled factors and 5 quarter-end versions, 9 analyst factors, ret_next_1m | s07 | factor selection, backtests, sector filter, Data Viewer |
| universe_periods.parquet | stock, membership period | permno, index_effective, index_through, first_known, n_snapshots, n_excluded, excluded_non_member, membership_source, ticker, security_name | s01 | universe selection |
| returns_monthly.parquet | stock, month (every permno ever in the universe, also after it leaves) | month-end price, shares, market cap, ret_m with delisting returns, delisting flags, trading days, is_adr | s02 | backtest holding returns |
| prices_daily/year=YYYY/data.parquet (one per year) | stock, trading day | permno, ticker, date, prc, prc_adj, cfacpr, shrout, mkt_cap_musd, ret, vol, is_delisting_row | s02 | daily loader, sub-annual rebalancing |
| prices_daily/_manifest.json | - | years, rows, bytes and columns of the daily files (uploaded last) | s08 | readers of the daily files |
| market_daily.parquet, market_monthly.parquet | trading day / month | Russell 2000 index and ETF returns, Fama-French factors, Treasury and Moody's yields, term and credit spreads | s06 | benchmarks, risk-free rate, betas, DCF discount rates |
| rv_multiples_monthly.parquet | index member, month end | 15 valuation multiples and their percentile ranks within GICS industry and sector | s07 | RV screen |
| rv_peer_stats_monthly.parquet | GICS industry, month end | peer counts and the 25th, 50th, 75th percentile of every multiple | s07 | RV peer comparison |
| dcf_inputs_annual.parquet | stock, fiscal year | annual statements for DCF, FCFF, tax rates, interest, dcf_applicable | s04 | DCF valuation |
| estimates_consensus.parquet | stock, IBES statistics date, measure, forecast period | the full IBES consensus (7 measures, FPI 0-3, USD), CRSP share-basis factor, outlier flags | s05 | DCF forecasts, forward multiples |
| fundamentals_quarterly.parquet | stock, fiscal quarter | quarterly statements, TTM sums, building blocks, quarter-end factors | s03 | factor research, Data Viewer |
| security_master.parquet | permno | latest ids, names, GICS, first and last dates | s07 | ticker and name lookup |
| column_stats.parquet | final table, column | the statistics of every column, rebuilt on every export | s08 | data checks, the full dictionary |

Local only (not uploaded): `final/manifest.json` (data version, git commit, raw checksums, per-file rows, dates and
types, units, sectors, known gaps, where each source ends), `final/UPLOAD.md`, and `processed/DATA_DICTIONARY.md`.

**Sources.** `archive/WRDS_Cleaning.ipynb` (code, markdown and printed outputs of its last run, 2026-10-22) and
the s00 inventory of `raw/`. `archive/data_audit/report.md` is **not in the data folder**, so the audit decisions
below (A5, A7, A8, B2, D4, G2, H2) are taken from the notebook's comments and markdown, which cite them. The
notebook's last-run counts are the expected values of the "vs last run" checks; they are kept next to the data in
`<data folder>/pipeline_last_run.json`, not in the repo.

## Conventions for every stage

- **Keys:** `permno` (int32) plus a date. Company-level data also keeps `gvkey` (text) and `permco` (int32).
- **Dates:** tz-naive `datetime64[ns]`. `month_end` = last CRSP trading day of the month (from s02's calendar).
- **Units:** returns and yields are decimals. `mkt_cap_musd` is in $ millions. Compustat amounts are $ millions,
  Compustat shares are millions, CRSP `shrout` is thousands.
- **Point in time:** a value may be used at date `t` only if it was public by `t`: snapshot `eff_dt`,
  fundamentals `report_date`, IBES `statpers`, surprise `anndats`. s07 asserts this.
- **Checks:** FAIL = the output is wrong and the run stops. WARN = unusual, reported, run continues. Checks that
  compare to the last run use a tolerance (usually ±2% on counts), so a refresh with more months passes.
- **Text ids:** CUSIPs, tickers and gvkeys are read as text with `keep_default_na=False`, because `NA` is a real
  IBES ticker.

## Decisions

Decisions 1-10 are from the first review, 11-15 from the second, 16-20 from the fourth, 21-24 from the fifth,
25-27 from the sixth, 28-29 from the seventh, 30-31 and the current 29 from the eighth, 32 from the ninth (all
2026-10-25). Decisions 33-41 are data version 2 (2026-11-07): membership back to 2002 from the client's Russell 2000
lists, and every WRDS pull extended to match.

| # | decision | where |
|---|---|---|
| 1 | IBES FY4 is dropped. Use FPI 0 (long-term growth) and FPI 1-3. | s05; `config.IBES_FPI` |
| 2 | Non-USD fundamentals: price-based ratios (B/P, E/P, S/P, EV multiples, dividend yield) are missing for those rows. Ratios within the statements (ROA, ROE, margins, growth, leverage) are kept. | s03 rule 6, s07 rule 7 |
| 3 | Share classes: market cap is summed across share classes by permco for company-level ratios. Per-share ratios stay per share. | s07 rule 3 |
| 4 | Sectors from Compustat GICS: gsector for the sector filter, gind (industry) for RV peer groups. The SIC mapping is only a fallback where GICS is missing, and it is fixed (SIC 28 is not all Healthcare; medical devices are Health Care). GICS here is the **current** classification, not historical. The app's sector list must change to the GICS names. | s07 rule 6 |
| 5 | Analyst data: keep the full consensus table, and add forward sales yield, forward EBITDA/EV, cash flow yield, FY2 E/P and long-term growth to the panel. | s05, s07 rule 8 |
| 6 | DCF data: the annual statements stay their own table and are not merged into the monthly panel. | s04, s07 |
| 7 | Upload lists: the pipeline writes permno_list.txt and ibes_tickers.txt to processed/; they are copied to raw/query_inputs/ by hand. | s01 rule 5, s05 rule 1 |
| 8 | The empty folders in the data folder (`cleaned/`, `parquests/`, `scripts/`) are deleted by hand; the pipeline never touches them. | - |
| 9 | Delisting rows (DlyDelFlg = Y) never provide a month-end price or market cap. Those come from the last real trading day; the delisting row only contributes its return. | s02 rule 8 |
| 10 | Annual report date = the rdq of the matching quarterly Q4 row (same gvkey and fiscal year, and the same period end), otherwise datadate + 90 days. | s04 rule 2 |
| 11 | Non-member stocks from mergers: a stock-snapshot is excluded from the universe if (a) its month-end market cap is more than 3x the largest among the other stocks in that snapshot **and** its weight is below 0.05%, or (b) the stock appears in 3 or fewer snapshots in total, all with weight 0.00%, **and** its market cap is above that snapshot's 95th percentile. Their data is kept; they are only excluded from the universe, and listed in processed/s01_membership/excluded_non_members.parquet and the s01 summary. | s01 rule 6 |
| 12 | Missing share classes: s07 compares the company market cap from our permnos with Compustat's share count, by year, and flags a gap above 1% of total universe market cap in any year. | s07 checks |
| 13 | Interest expense is never filled with 0. The DCF uses annual xint, else xintd; where both are missing, the cost of debt falls back to the FRED Baa yield. | s03, s04 rule 4 |
| 14 | Prices below $0.01: price-based ratios are missing for those rows, and the rows are counted. | s03 rule 6, s07 rule 7 |
| 15 | IBES forward E/P uses the price on the same restated basis as the estimate; its 0.1% and 99.9% values are reported as a check. | s05 rule 7, s07 rule 8 |
| 16 | GICS industry 601020 = Real Estate Management & Development (code used 2016-2023, renumbered 602010 in 2023), sector 60. | config.GICS_INDUSTRIES |
| 17 | FCFF uses tax_rate_fcff: the effective tax rate, or 0% when pretax income <= 0 (no tax on a loss); tax_rate stays the reported effective rate. s04 adds statutory_tax_rate (35% up to fiscal 2017, 21% from 2018) and dcf_applicable (False for GICS sectors 40 Financials and 60 Real Estate). | s04 rules 5-6 |
| 18 | Near-zero denominators in s03: f_sales_growth_1yr needs prior TTM sales >= $1M, f_rd_to_sales current TTM sales >= $1M, f_capex_growth_1yr prior TTM capex >= $1M, f_sue a std of EPS changes >= $0.01; otherwise NaN. | s03 rule 7 |
| 19 | The s04 annual vs quarterly revenue check is informational, threshold 90%. | s04 checks |
| 20 | s05 outputs estimates_consensus with the CRSP basis factor (the analyst factors are built in s07); s06 is named s06_market and adds term and credit spreads and holiday-filled yields. | s05, s06 |
| 21 | f_sue is NaN when its absolute value is above 50 (counted). | s03 rule 8 |
| 22 | The IBES 100x rule compares each total-measure estimate with its neighbours: flagged only when more than 100x both the previous and the next estimate of the same ticker, measure and FPI (the one neighbour at the ends). | s05 rule 6 |
| 23 | The Fama-French monthly vs compounded daily check is strict (50 bp) for mktrf and rf, informational for smb, hml, rmw, cma and umd. | s06 checks |
| 24 | s07: the share-class gap compares Compustat cshoq (millions) with CRSP shrout (thousands) on the quarter-end date of cshoq; the analyst surprise uses the CRSP price and share basis of the last trading day before anndats_act; the neighbour rule runs on IBES tickers before linking; late-filed older quarters are dropped before the as-of merge (counted). | s07 rules 5, 9, checks; s05 rule 6 |
| 25 | Company market cap: where Compustat cshoq, put on the CRSP share basis at t with cfacshr, exceeds the summed CRSP shares of our permnos with the same permco by more than 5%, company_mkt_cap_musd uses the Compustat count at the listed price (flag company_cap_from_compustat). mkt_cap_musd stays the listed security, for portfolio weights; company_mkt_cap_musd is for valuation. | s07 rule 3 |
| 26 | RV multiples: TTM and forward total denominators (ib_ttm, ebitda_ttm, ebit_ttm, revenue_ttm, EBT FY1, SAL FY1) must be >= $1M, forward EPS on the CRSP basis >= $0.01 for fwd_pe; otherwise NaN. | s07 rule 10 |
| 27 | Panel yield caps: f_forward_ep, f_forward_ep_fy2, f_forward_cfp NaN beyond +-5, f_analyst_surprise NaN beyond +-1 (counted). The median-multiples check is informational. | s07 rules 8-9, checks |
| 28 | The Compustat share count is never used for a company with an ADR (CRSP share type, the second part of the security name, has the word ADR). | s02 monthly is_adr, s07 rule 3 |
| 29 | The Compustat share count is used at month end t only when the gap (more than 5%, no ADR) has held at t and at each of the 2 calendar month ends before it, checked on every month with CRSP rows, in or out of the universe; otherwise CRSP's count. Causal: nothing after t is used. (Replaces a first version that used how long the flag lasted, known only afterwards.) | s07 rule 3 |
| 30 | IBES scale rule: a total (SAL, EBT, EBI, CPX) estimate or actual more than 100x the largest of the company's Compustat TTM revenue, total assets and company market cap known at statpers (latest report_date <= statpers; market cap on the last trading day <= statpers, at most 7 days back) is NaN (suspect_scale); skipped when none of the three is known. | s05 rule 8 |
| 31 | estimates_consensus drops cfacpr_last (always 1.0 in CIZ); crsp_basis_factor stays. s07 takes each permno's last cfacpr from the daily prices. | s05, s07 |
| 32 | IBES margin rule, on top of the scale rule: with Compustat TTM revenue >= $50M known at statpers, a positive EBIT or EBITDA estimate (EBI, EBT) or a capex estimate (CPX) more than 20x that revenue is NaN. Negative EBIT and EBITDA are never touched; pre-revenue companies (< $50M) are skipped. Both rules set suspect_scale; suspect_scale_reason says which (scale or margin). | s05 rule 9 |
| 33 | **Membership from three sources**, marked `membership_source` on snapshots and universe periods. (a) Before 2008-02: the client's 9/30 lists only (`client_list`). The 9/30/Y list counts from the first month end after year Y's reconstitution date until the next list does: June in most years, July when the reconstitution is on June's last trading day (2002, so the first list starts at the 2002-07 month end). A stock whose first CRSP trading day is after that year's reconstitution date (an IPO added after June) counts only from the September Y month end. Choices made with this decision (2026-11-07): client rows carry the list's 9/30 index weight; every client row (list and fill) counts only while CRSP names show it trading on the date; client-list snapshots are dated report_dt = eff_dt = the month's last CRSP trading day; the reconstitution date is the last Friday of June, or the Friday before when that is the 29th or 30th; the first CRSP trading day is the permno's first non-delisting row in the CIZ daily file; a membership period never mixes sources. (b) 2008-02 to 2010-05: IWM holdings plus the list members missing from that IWM snapshot (`client_fill`; the old fund id 1004185 hides some members behind relabelled security records), same list timing, only when still trading at the month end. (c) From 2010-06: IWM only (`iwm`). (d) The IWM known-gap fixes, the merger exclusions and the non-member rule 6 apply to every source. (e) Months without an IWM report (2009-04 to 2009-06) keep the existing carry-forward: s07 uses the latest effective snapshot. | s01 rules 7-10; `config.MEMBERSHIP_SOURCES` |
| 34 | **Client mapping is pipeline stages**, reproducible and without scratch scripts: s00b_client cleans the client file, s00c_client_map gives each row a permno (CUSIP valid on the 9/30, then ticker + name; a CUSIP of another company is corrected by ticker + name; a ticker with two permnos takes the share class named in the client name; the same permno twice in one list keeps the row whose name matches CRSP, else the CUSIP row; unmatched rows are known gaps). Its result must equal the reviewed map of 2026-11-07, row for row. | s00b, s00c |
| 35 | **Start dates** of the WRDS pulls: prices 1997-09-01 (60-month beta from 2002), fundamentals datadate 1999-01-01, IBES statpers 2001-01-01, ETFs 2000-05, index levels, Fama-French and FRED 1997-01-01. The panel starts at the first membership month (2002-07). | `config` start dates; s00 `first_date_by` |
| 36 | **Folders:** run.py takes `--raw-dir`, `--processed-dir`, `--client-dir`, `--permno-list` and `--ibes-tickers` (defaults unchanged: raw/, processed/, raw/client/, raw/query_inputs/), so data version 2 runs in place from raw_v2/ into processed_v2/ with the v2 upload lists. s09's rerun passes the same options. | `config.DataPaths`, run.py |
| 37 | **RAW_FILES lists every column a stage reads** (dlyopen, securitynm, ticker, highest, lowest included) and the new raw files (the client file and crsp_names_history). Other columns (primaryexch, ewretd, ewretx, sprtrn, delpermno, delstatustype, delretmisstype) are allowed and ignored, except primaryexch, which is kept through s02 for a future Nasdaq volume adjustment (optional: WARN when missing). | `config.RAW_FILES`, s02 |
| 38 | ETFs: s06 drops exact duplicate rows (as s02 does for prices); IWN and IWO start 2000-07, IWM 2000-05. | s06 |
| 39 | GICS: there is no historical GICS, so GICS stays the current codes from the fundamentals files. All four levels get names (sector, industry group, industry, sub-industry) from a GICS code-to-name table in config, and `gics_source` = `current_header`. A limitation, documented in the dictionary. | s03, s07; `config` GICS tables |
| 40 | IBES links ending 2025-12-31 (the link table's last update) are open-ended, as before (each permno's latest link, H2). | s05 rule 4 |
| 41 | Expected thin data, not errors: IBES CPX starts 2006; EBI, DPS and CPS are thin in 2001-2004. | s05 checks |

## s00_inventory

**Inputs:** every file in `config.RAW_FILES` (in the raw folder; the client file in the client folder) and the two
upload lists. **Output:** `processed/s00_inventory/inventory.json`.

Per raw file: size, sha256, rows, lowercase columns, date range of its date column, blank and bad dates, required
columns and values (e.g. the IWM fund portnos, the 7 IBES measures, FPI 0-3), distinct ids, and the IBES rows
by measure and FPI; per upload list: lines, duplicates and blanks. The 5 GB CIZ and 1.1 GB IBES files are
streamed. Missing files, missing required columns or values FAIL; a missing optional column (primaryexch) and
unknown files in the raw folder WARN. The client file has two title lines above its header, blank header cells and
m/d/Y dates (`skip_lines`, `date_format` in its RawFile). Paths in the inventory are relative to the data folder
(e.g. `raw_v2/...`). s08 copies the checksums into the manifest, and re-hashes the raw files to check they did not
change.

## s00b_client

**Inputs:** `<client folder>/FR2000 Annual Quant Data(Data).csv` (the client's Russell 2000 lists as of each 9/30,
from FactSet; licensed: the file and everything derived from it stay out of the repo). **Output:**
`processed/s00b_client/client_lists.parquet`: row, date, year, name, ticker_region, ticker, cusip9, cusip8, method,
weight.

**Rules:**
1. The header is the third line (two title lines above it); rows blank in every column are dropped. Text is read
   as text (`keep_default_na=False`). `row` = the pandas row index + 5, the key of the client map.
2. ticker = Ticker-Region without "-US". CUSIP "#Calc" (FactSet has none) -> method `ticker`; otherwise method
   `cusip`, cusip8 = the first 8 characters, upper case.
3. weight = "Russell 2000 Port. Weight" (percent of the index on that 9/30). The FactSet factor columns are not
   read.

**Checks:** unique row key (FAIL); every list dated 9/30 (FAIL); one list per year, none missing (FAIL); rows per
list 1,800-2,150, weights summing to 99-101%, every row with a weight, CUSIPs 9 characters or #Calc, no CUSIP
twice in one list (WARN; a repeated CUSIP is a FactSet error that s00c rule 3 resolves).

**Tests:** title lines, blank row, row key, -US suffix, #Calc, CUSIP case; a list not dated 9/30 FAILs.

## s00c_client_map

**Inputs:** `processed/s00b_client/client_lists.parquet`, `raw/crsp_names_history.csv` (every CRSP name row with
its validity dates), `raw/r2000_price_crsp_ciz.csv` (streamed; only each year's last September trading day).
**Outputs** (`processed/s00c_client_map/`): `client_permno_map.parquet` (one row per client row: status,
candidates, CRSP names, suggested_permno, fallback_rejected, final_permno, final_method), `known_gaps.parquet` and
`known_gaps.md` (client securities without a permno, with the reason).

**Rules** (decision 34; reviewed by hand on 2026-11-07, and the stage reproduces that review row for row):
1. **CUSIP rows:** cusip8 equals a CRSP CUSIP whose names row is valid on the 9/30.
2. **Rows without a CUSIP:** the ticker valid on the 9/30, and the client name matches a CRSP name of that permno.
   FactSet back-fills today's names, so every name the permno ever had counts. Names match when, after dropping
   punctuation and legal words (`config.NAME_STOPWORDS`), one's words contain the other's; or the first word is
   the same (and not generic, `config.NAME_GENERIC_WORDS`, unless the second is the same too); or one joined name
   contains the other (5+ letters); or the first words start alike (4+ letters, not generic).
3. **A CUSIP of another company:** a CUSIP match whose company never had the client's name, while the client ticker
   + name point to a different permno trading on the 9/30, takes that permno (`cusip_corrected_by_ticker`).
4. **Fallback** for rows still without a permno: the ticker without FactSet's `.XXn` suffix on any date, names
   matching, the permno trading on the 9/30, exactly one candidate, and a CRSP price (a real trading row, DlyPrc not
   0) on the last September trading day (`ticker_any_date`, or `cusip_row_ticker_any_date` for CUSIP rows). Without
   the price the fallback is rejected. (The hand review could check the price only from 2007, when the first price
   file began; with prices from 1997 every year is checked, and every earlier row passes.)
5. **A ticker with two permnos:** the one whose CRSP share class on the 9/30 is the class in the client name
   ("... Class B" -> `ticker_shareclass_B`).
6. **The same permno twice in one list:** keep the row whose client name matches CRSP; when both or neither do,
   the CUSIP row. The other row is `dropped_duplicate`.
7. Everything else has no permno (`unmatched`) and is listed in known_gaps with the reason.

**Checks:** one map row per client row (FAIL); no permno twice in one list (FAIL); every row has a permno or is a
known gap or a dropped duplicate (FAIL); every fallback has its September price (FAIL); match rate per list at
least 99% (WARN); every mapped permno is in the permno upload list (WARN: rerun the permno-based queries).

**Tests:** the name rule; each matching rule on invented companies (CUSIP, ticker + name, the fallback with and
without a price, the share class, a CUSIP of another company, unmatched); duplicates keep the name match, else the
CUSIP row; the September price uses the last trading day and skips delisting rows and zero prices; an end-to-end
run.

## s01_membership

**Inputs:** `raw/iwm_holdings_raw.csv`, `raw/r2000_price_crsp_ciz.csv` (permno, date, flag, price, shares only:
month ends, first trading days, and market caps for rule 6), `raw/crsp_names_history.csv` (trading on a date,
names of client rows), `processed/s00c_client_map/client_permno_map.parquet` (the lists' permnos), the permno
upload list (only to compare).

**Outputs** (`processed/s01_membership/`):

| file | one row per | columns |
|---|---|---|
| snapshots.parquet | report_dt, permno | report_dt, eff_dt, permno, weight, ticker, security_name, cusip, n_lines, permno_from_cusip, permno_from_gap_fix, membership_source, list_year, mkt_cap_musd, max_other_mkt_cap_musd, p95_mkt_cap_musd, n_snapshots_total, exclusion_rule, in_universe |
| periods.parquet | membership period | permno, index_effective, index_through, first_known, n_snapshots, n_excluded, excluded_non_member, membership_source, ticker, security_name |
| gap_fixes.parquet | known-gap CUSIP before the fixes | the gap, crsp_permnos_valid, crsp_permnos_any, client_permnos, client_via, fix_permno, fix_source |
| excluded_non_members.parquet | excluded stock-snapshot | report_dt, permno, ticker, security_name, mkt_cap_musd, max_other_mkt_cap_musd, weight, n_snapshots_total, rule (`a`, `b` or `a+b`) |
| known_gaps.parquet, known_gaps.md | security without a permno | cusip, security_name, ticker, first, last, snapshots, max_weight |
| permno_list.txt | permno | the upload list for the permno-based queries (every snapshot permno, excluded ones too, since their data is kept) |

**Rules** (ported):
1. A holdings line without a permno gets the permno of the same CUSIP on other report dates (the most common one)
   (audit A8).
2. Lines that still have no permno, have a CUSIP and a ticker, and whose name does not match the non-stock pattern
   (cash, futures, swaps, rights, CVRs, notes, ...; the regex is ported unchanged into config) are the known gaps.
   No extra WRDS pull (A8).
   **2b. Known-gap fixes** (decision 33d). The IWM file labels old holdings with the security's current CUSIP, so a
   gap CUSIP gets CRSP's permno for it when that permno traded at any time during the gap's IWM dates (a permno
   still trading at the end of the names file counts for IWM dates after it); several such permnos are left for
   review. Otherwise a client-list row with that CUSIP, or with the ticker and a matching name, whose 9/30 is
   within 3 months of the gap's IWM dates (`config.GAP_FIX_CLIENT_WINDOW_MONTHS`). A gap whose lines all hold fewer
   than 100 shares (`config.GAP_FIX_MIN_SHARES`) is a stray line and stays a gap. The lines get the permno
   (`permno_from_gap_fix`) before the snapshots are built; the gaps left are known_gaps. These rules reproduce the
   hand review of 2026-11-07 CUSIP for CUSIP.
3. One row per stock per snapshot: share-class lines are summed (`weight` = sum of percent_tna), `eff_dt` = the
   earliest line. ticker, security_name and cusip come from the line with the largest weight, then the most shares,
   instead of the last line in file order, so the result does not depend on row order (equal weights happen when a
   SPAC and its new name are both listed; the share tie-break picks the new name, as the notebook did).
4. Membership periods: a stock missing from 2 or more consecutive snapshots starts a new period; one missing
   snapshot is bridged (A7). `index_effective` and `index_through` are report_dt values; `first_known` = the
   period's first eff_dt, when that report became public (A5).
5. permno_list.txt = every permno in the snapshots, sorted. It is written to processed/ only; you copy it to
   raw/query_inputs/ before the permno-based queries (decision 7; the pipeline never writes raw/).
6. **Non-member stocks from mergers** (decision 11). A stock-snapshot gets `in_universe` = False if
   (a) its month-end market cap is more than 3x the largest market cap among the other stocks in that snapshot and
   its weight is below 0.05%, or
   (b) the stock is in 3 or fewer snapshots in total, its weight is 0.00% in all of them (rounded to 2 decimals, as
   IWM reports it), and its market cap is above that snapshot's 95th percentile (`p95_mkt_cap_musd`).
   The data of these stocks is kept everywhere; only the universe drops them. The weight condition in (a) keeps a
   real member that grew large; the size condition in (b) keeps small members that were in the index briefly or
   are in the last snapshots of the data.
   - **Where rule (a) runs.** The month-end market cap is s02's: the last real trading day of the report_dt's
     month (DlyDelFlg = N), |DlyPrc| x ShrOut. s01 cannot read s02's output, because s01 must run first: its
     permno_list.txt is the upload list for the CIZ query that s02 cleans. So s01 reads the four needed CIZ
     columns from raw/ and calls the same function s02 uses (`s02_prices.month_end_market_caps`), so both stages
     give identical market caps. During a refresh, the first s01 run (before the CIZ query is re-pulled) cannot
     price new stocks. Those snapshots are counted (WARN), and the `--stage all` run after the pull applies the
     rule fully.
   - Rule (a) compares each stock with the others in the same snapshot, so only a snapshot's largest stock can
     trip it. A stock without a CIZ market cap is never excluded by rule (a).
   - `periods.parquet` keeps the excluded stocks' periods with `excluded_non_member` = True when every snapshot of
     the period is excluded.
   - The rule runs on every source (decision 33d). Client rows carry the list's 9/30 index weight as `weight`.
7. **Client-list snapshots** (decision 33a). One snapshot per month end from 2002-07 to 2008-01
   (`config.CLIENT_LIST_FIRST_MONTH`, `IWM_FIRST_MONTH`), membership_source `client_list`. report_dt = eff_dt = the
   month's last CRSP trading day, so s07 uses the snapshot at that month end. weight = the list's 9/30 index weight
   (percent); ticker, security_name and cusip = CRSP's on the date (latest names row starting on or before it);
   `list_year` = the list used.
8. **Client fill** (decision 33b). Each IWM snapshot from 2008-02 to 2010-05 (`config.CLIENT_FILL_LAST_MONTH`)
   gets the members of the list in force that it does not hold, membership_source `client_fill`, with the
   snapshot's latest eff_dt (the snapshot becomes effective when it did before) and the list weight.
9. **List timing** (rules 7 and 8). The list in force at a month end is decided on the month's last CRSP
   trading day t (`config.client_list_year`): the 9/30/Y list once t is after year Y's reconstitution date
   (`config.reconstitution_date`: the last Friday of June, or the Friday before when that is the 29th or 30th), so
   from the June month end in most years and from July when the reconstitution is June's last trading day (2002).
   The fill uses the same rule on its IWM report month, so the June IWM snapshot, which already holds the
   reconstituted index, is filled from the new list. A member counts only while trading on the date (a CRSP names
   row covers it). A member whose first CRSP trading day (its first non-delisting row in the CIZ daily file) is
   after year Y's reconstitution date counts from the September Y month end.
10. **Periods never mix sources:** a change of membership_source starts a new period, so a stock that moves from a
    client list to IWM in 2008-02 has two adjacent periods. The months without an IWM report (2009-04 to 2009-06)
    are not filled; s07 keeps using the latest effective snapshot (decision 33e).

**Checks:** no duplicate (report_dt, permno) (FAIL); eff_dt >= report_dt (FAIL); membership_source is one of the
three, client_list only before 2008-02 and iwm only from it, client_fill only 2008-02 to 2010-05, a client_list
snapshot every month 2002-07 to 2008-01 (FAIL); list members without CRSP prices, fill rows whose company IWM
already holds under another share class (WARN); no CUSIP maps to two permnos
(WARN, list them); in-universe stocks per snapshot 1,800-2,150 (WARN); weight sum per snapshot 90-110% (WARN);
missing months are exactly the known ones in `config.KNOWN_MISSING_MONTHS` (WARN on any new one); stocks missing
from a snapshot but in both neighbours (WARN above 20); permno_list.txt equals raw/query_inputs/permno_list.txt
(WARN: the permno-based queries must be rerun); snapshot stocks without a CIZ market cap (WARN if more than 1%);
excluded stock-snapshots listed in the summary; counts within 2% of the last run (WARN). The summary's
`membership` block has stocks per month and source, the fill's share of market cap, the July list switches
(entered, left), the IPO rule by list, the gap fixes, and the overlap of IWM on each 9/30 with that year's list.

**Tests:** CUSIP fill (including a CUSIP with no permno anywhere -> gap); non-stock names are not gaps; share
classes summed; ticker from the largest line regardless of row order; a one-snapshot absence is bridged and a
two-snapshot absence splits the period; first_known = min eff_dt of the period; rule (a) excludes a stock at
3.1x the next largest with weight 0.04%, but not at 2.9x or with weight 0.05%; rule (b) excludes a large stock in
3 zero-weight snapshots, but not a small one, one with 4 snapshots, or one with a non-zero weight; ties in weight
broken on shares; the reconstitution date and the July list switch; list members count only while trading, an IPO
after the reconstitution from September; client-list snapshots and the fill (members IWM misses, only in the fill
months, the snapshot's eff_dt); periods split at a source change; gap fixes from CRSP, from a client row within 3
months (not one years away), a stray line and no fix; reruns give identical files.

## s02_prices

**Inputs:** `raw/r2000_price_crsp_ciz.csv` (columns permno, permco, dlycaldt, ticker, siccd, dlydelflg,
securitynm, dlyprc, dlyret, dlyvol, shrout, dlyopen, dlyhigh, dlylow, dlycumfacpr, dlycumfacshr, and primaryexch
when the file has it), `raw/delistings.csv`. primaryexch (N, Q, A, ...) is kept in the daily files for a future
Nasdaq volume adjustment (decision 37); s08 does not export it.

**Outputs** (`processed/s02_prices/`):

| file | one row per | columns |
|---|---|---|
| daily/year=YYYY/data.parquet | permno, trading day | date, permno, permco, ticker, siccd, prc, prc_adj, cfacpr, cfacshr, shrout, mkt_cap, mkt_cap_musd, ret, vol, is_delisting_row, delist_ret_filled, mom_1m, mom_6m, mom_12m, vol_gk_{1m,3m,6m,12m}, vol_close_{1m,3m,6m,12m} |
| monthly.parquet | permno, month | month_end, permno, permco, ticker, siccd, last_trade_date, prc, shrout, mkt_cap_musd, mom_*, vol_*, ret_m, trading_days, delisted_in_month, delist_ret_filled, is_adr (s08 exports returns_monthly from it) |
| calendar.parquet | month | month, month_end, trading_days |
| delistings.parquet | delisting | permno, delisting_date, flagged_row_date, flagged_row_prc, delactiontype, delreasontype, delpaymenttype, delret, delret_used |

**Rules** (ported):
1. Read the needed columns with pyarrow. Rolling windows run per permno.
2. Drop exact duplicate rows (B2). If two rows share permno and date but differ, FAIL.
3. `prc` = |DlyPrc| (negative = bid/ask midpoint); 0 = missing. `ret` < -1 = missing code. `vol` < 0 and
   `shrout` <= 0 = missing. `mkt_cap` = prc x shrout ($ thousands), `prc_adj` = prc / cfacpr. On delisting rows
   prc, prc_adj and mkt_cap are missing (decision 9), so no reader can take a price from them; a post-delisting
   price CIZ gives is kept in delistings.parquet as `flagged_row_prc`.
4. **Delisting returns (G2):** the flagged row (DlyDelFlg = Y, the day after the last trade, always the permno's
   last row) already holds the delisting return in DlyRet. It is never added again. If it is missing, fill -30%
   when delactiontype = GDR, else 0% (`config.DELISTING_FILL`).
5. Momentum: compounded from log returns over 21 / 126 / 252 rows, NaN unless 80% of the rows have a return.
   Using returns (not prices) makes it split safe.
6. Volatility, annualized with 252 days: close-to-close std of log returns, and Garman-Klass from
   open/high/low/close, windows 21 / 63 / 126 / 252 rows, 80% rule.
7. Monthly return = compounded daily returns of the month including the flag row (`min_count=1`). A flag row in the
   month after the last trade gives a month with one row whose return is the delisting return.
8. **Delisting rows never provide a month-end price or market cap** (decision 9). Month-end market data (prc,
   shrout, mkt_cap_musd, ticker, mom, vol, `last_trade_date`) come from the last real trading day in the month
   (DlyDelFlg = N). The delisting row only contributes its return to `ret_m`. A month that holds only the
   delisting row has a return and no month-end price. `siccd` = last non-zero SIC on or before the month end.
9. Calendar: month_end = the latest trading date of any permno in the month.
10. `is_adr` (monthly): the share type, the second part of CRSP's security name ("...; COM NONE ADR; CONS"), has
    the word ADR (decision 28).

**Checks:** unique (permno, date) after dedup (FAIL); duplicate count vs last run (WARN); one flag row per
delisted permno, and it is the permno's last row (FAIL); flag rows = delistings.csv rows (FAIL); every delisting
falls in exactly one month (FAIL); fills = blank delret in delistings.csv (FAIL); the flag row's return equals
delistings.csv delret where both exist (WARN below 99%); ret_m equals the compounded daily returns for 25 random
permnos (FAIL); no month-end prc or mkt_cap taken from a delisting row (FAIL); daily returns above +1000% or prices
above $100,000 (WARN, list); permnos vs permno_list.txt (WARN); no gaps in the calendar (FAIL); rows vs last run
(WARN).

**Tests:** duplicates dropped, conflicting duplicates FAIL; negative and zero prices; -99 return code; a flag row
with a return is not changed; missing flag-row return filled -30% for GDR and 0% for MER; momentum and
volatility against hand-computed values, including the 80% rule; a split (cfacpr change) does not move momentum;
monthly compounding; month-end price and market cap from the last trading row when the flag row is in the same
month, including a flag row that carries a price; flag row alone in the next month (return, no price); the ADR
flag reads the share type, not the company name.

## s03_fundamentals_q

**Inputs:** `raw/fundamentals_raw.csv` (all columns).

**Output** (`processed/s03_fundamentals_q/fundamentals_quarterly.parquet`, exported as fundamentals_quarterly), one
row per permno per fiscal quarter:

- **Ids and timing:** permno, gvkey, tic, conm, period_end (datadate), report_date, report_date_source (`rdq` /
  `proxy`), rdq, fyearq, fqtr, curcdq, is_usd, ajexq.
- **Industry (decision 4):** gsector, gsector_name, ggroup, gind, gind_name, gsubind, naics. Names come from the
  GICS tables in config. Compustat's GICS is each company's latest classification, so inactive companies keep
  discontinued codes (e.g. 254010 Media before 2018, 404020 REITs before 2016, 601020 Real Estate Management &
  Development 2016-2023); they keep their last name.
- **Quarter-end market data:** price_qe (prccq), cshoq, mkt_cap_qe_musd (prccq x cshoq; missing for non-USD rows).
- **As reported:** balance sheet (atq, ltq, actq, lctq, cheq, invtq, rectq, apq, ppentq, gdwlq, intanq, dlcq,
  dlttq, pstkq, mibtq, seqq, ceqq, txditcq), income (saleq, revtq, cogsq, xsgaq, xrdq, oibdpq, dpq, oiadpq, xintq,
  piq, txtq, niq, ibq, epsfxq, epspxq, dvpsxq) and the quarterly cash flows from the YTD items (oancf_q, capx_q,
  dv_q, sstk_q, prstkc_q, dltis_q, dltr_q, aqc_q).
- **RV and DCF building blocks:**

| column | rule |
|---|---|
| revenue_ttm, revt_ttm, cogs_ttm, xsga_ttm, xrd_ttm | saleq, revtq, cogsq, xsgaq, xrdq over 4 quarters |
| ebitda_ttm, ebit_ttm, da_ttm | oibdpq, oiadpq, dpq over 4 quarters |
| interest_ttm | xintq over 4 quarters, never 0-filled (decision 13): missing when any of the 4 is missing |
| pretax_ttm, tax_ttm, ni_ttm, ib_ttm | piq, txtq, niq, ibq over 4 quarters |
| tax_rate_ttm | tax_ttm / pretax_ttm, only when pretax_ttm > 0, clipped to 0-60% |
| oancf_ttm, capx_ttm, dv_ttm, sstk_ttm, prstkc_ttm, dltis_ttm, dltr_ttm, aqc_ttm | the quarterly cash flows over 4 quarters |
| fcf_ttm | oancf_ttm - capx_ttm |
| book_equity | seqq (else ceqq + pstkq, else atq - ltq) + txditcq - pstkq (Fama-French; missing parts 0) |
| total_debt, cash, net_debt | dlttq + dlcq (missing parts 0); cheq; total_debt - cheq |
| preferred, minority_interest, ev_claims | pstkq; mibtq; net_debt + preferred + minority interest (missing parts 0). EV = market cap + ev_claims |
| nwc, d_nwc_4q | (actq - cheq) - (lctq - dlcq); its change vs exactly 4 quarters earlier |
| epsfxq_ttm_adj, dvpsxq_ttm_adj | diluted EPS and dividends per share: each quarter / ajexq, summed, x this quarter's ajexq (D4) |
| diluted_shares, csho_adj, cshfd_adj | cshfdq; cshoq x ajexq; cshfdq x ajexq (comparable across splits) |

- **The 17 factors at quarter end** (ported from the notebook): f_book_to_price, f_earnings_to_price,
  f_sales_to_price, f_ebitda_to_ev (EV = market cap + net debt, as the notebook), f_dividend_yield, f_roe, f_roa,
  f_gross_profitability, f_accruals_to_assets, f_leverage, f_current_ratio, f_rd_to_sales (R&D missing = 0),
  f_asset_growth_1yr, f_sales_growth_1yr, f_capex_growth_1yr, f_net_share_issuance, f_sue. s07 recomputes the
  price-scaled five at month end.

**Rules:**
1. Keep rows with permno, datadate, fyearq and fqtr. One row per (permno, fyearq, fqtr): the most complete row,
   then the latest rdq (the duplicates come from fiscal-year changes).
2. `report_date` = rdq; if missing, datadate + 45 days for fiscal Q1-Q3 and + 90 days for Q4.
3. YTD cash flows to quarterly: Q1 = YTD; later quarters = YTD - the previous quarter's YTD of the same fiscal
   year, else missing. **TTM = exactly 4 consecutive fiscal quarters** (index fyearq x 4 + fqtr); one missing
   quarter makes the sum missing. Growth and changes use exactly 4 quarters earlier.
4. Split adjustment with ajexq for EPS, dividends per share and share counts (D4). SUE = (split-adjusted basic EPS
   minus the same 4 quarters earlier) / std of the previous 8 such changes, at least 6 of them.
5. Impossible values to NaN: sales or capex growth below -100%, negative R&D ratio; inf to NaN. Other values stay as
   reported and are counted (negative sales or D&A, zero shares or assets).
6. **Non-USD rows** (decision 2) and **prices below $0.01** (decision 14): the 5 price-based factors are missing;
   non-USD rows also have no mkt_cap_qe_musd. Statement ratios are kept.
7. **Near-zero denominators** (decision 18): f_sales_growth_1yr needs prior TTM sales >= $1M, f_rd_to_sales
   current TTM sales >= $1M, f_capex_growth_1yr prior TTM capex >= $1M, f_sue a std of the previous 8 EPS
   changes >= $0.01.
8. **SUE cap** (decision 21): |f_sue| > 50 is NaN (counted).

**Checks:** unique (permno, fyearq, fqtr) (FAIL); duplicates and rows vs the last run (WARN); report_date on or
after period_end (WARN); rdq proxy at most 2% (WARN); no price-based ratio on non-USD or sub-$0.01 rows (FAIL);
ajexq > 0 (FAIL); tax rate within 0-60% (FAIL); interest_ttm present exactly where all 4 xintq are (FAIL);
revenue_ttm equals an independent sum of 4 fiscal quarters for 200 random rows (FAIL); factor coverage 2015+ within
5 points of the last run (WARN); every gind has a name (WARN). The summary has count / missing % / mean / p1 / p50 /
p99 for every factor and building block, and coverage overall and for 2015+.

**Tests:** a missing quarter makes every TTM window that needs it missing; interest never 0-filled; YTD to
quarterly including Q1 and a missing previous quarter; growth vs exactly 4 quarters earlier (missing when that
quarter is missing); a 2-for-1 split keeps EPS and dividends TTM in current shares and share counts comparable;
tax rate rule (normal, clipped at 60%, negative taxes to 0, pretax <= 0 missing); non-USD and sub-$0.01 rows lose
only the price ratios; duplicate quarters keep the most complete row; rdq proxy +45 / +90; book equity fallback;
SUE against a hand value; an end-to-end run.

## s04_fundamentals_a

**Inputs:** `raw/fundamentals_annual_raw.csv`, `processed/s03_fundamentals_q/fundamentals_quarterly.parquet` (Q4
rdq, and TTM revenue for a cross-check).

**Output** (`processed/s04_fundamentals_a/dcf_inputs_annual.parquet`, exported as dcf_inputs_annual), one row per
permno per fiscal year:

- **Ids and timing:** permno, gvkey, tic, conm, fyear, fyr, period_end, report_date, report_date_source
  (`q4_rdq` / `proxy`), curcd, is_usd, ajex, price_fye (prcc_f), epsfx, emp, sich, GICS codes and names.
- **DCF inputs:** revenue (sale), ebitda (oibdp), ebit (oiadp), da (dp), capex (capx), oancf, pretax_income (pi),
  taxes (txt), tax_rate, interest_expense and interest_source, net_income (ni), nwc and d_nwc, total_debt, cash
  (che), net_debt, preferred (pstk), minority_interest (mib), diluted_shares (cshfd), basic_shares (csho),
  book_equity, dividends (dvc, common) and dividends_total (dv), buybacks (prstkc), share_issuance (sstk), fcff,
  revenue_growth, ebitda_growth.

**Rules:**
1. One row per (permno, fyear): the most complete row, then the latest datadate.
2. **report_date** (decision 10): the rdq of the quarterly Q4 row with the same gvkey and fiscal year **that ends
   on the same date as the annual row**, otherwise datadate + 90 days. The same-date condition matters after a
   fiscal-year-end change: the Q4 of the same fiscal year is then the old quarter, and its rdq can predate the
   annual period end, a look-ahead.
3. Changes and growth only vs exactly fyear - 1; a missing or changed year gives missing values. Revenue and EBITDA
   growth need a positive previous value.
4. **Interest expense** (decision 13): xint, else xintd, never 0-filled; `interest_source` = xint / xintd /
   missing. Where it is missing, the DCF's cost of debt falls back to the FRED Baa yield.
5. tax_rate = txt / pi, only when pi > 0, clipped to 0-60% (as s03; the reported effective rate).
   **tax_rate_fcff** = tax_rate, or 0% when pi <= 0 (no tax on a loss; decision 17). statutory_tax_rate = 35%
   for fiscal years up to 2017, 21% from 2018. nwc = (act - che) - (lct - dlc); total debt, cash, net debt and
   book equity as in s03.
6. **fcff** = ebit x (1 - tax_rate_fcff) + da - capex - d_nwc, missing if any part is missing.
   **dcf_applicable** = False for GICS sectors 40 (Financials) and 60 (Real Estate), else True.
7. **Own table** (decision 6): not merged into the monthly panel. DCF code joins it by permno with report_date <=
   the valuation date.

**Checks:** unique (permno, fyear) (FAIL); report_date on or after period_end (WARN); proxy report dates at most
10% (WARN); tax rate within 0-60% (FAIL); interest never filled where xint and xintd are missing (FAIL); FCFF
present exactly when all its parts are (FAIL); annual revenue within 1% of the quarterly TTM at the matching Q4
for at least 90% of years (informational, decision 19; differences are mostly restatements, since Compustat
restates annual figures and keeps quarters as first reported). The summary has the count / missing % / mean / p1 /
p50 / p99 of every column, the report date and interest source counts, and coverage.

**Tests:** report date from the matching Q4 rdq, proxy when the Q4 ends on another date or is missing; FCFF against
a hand value and missing when a part is missing; 0% tax in a loss year; statutory rate and dcf_applicable; changes
only vs exactly the previous fiscal year; interest xint, then xintd, never 0; tax rate rule; duplicate years keep
the most complete row; an end-to-end run.

## s05_ibes

**Inputs:** `raw/forward_estimates.csv` (needed columns only), `raw/crsp_ibes_link.csv`,
`processed/s01_membership/snapshots.parquet` (our permnos), `processed/s02_prices/daily/` (date, permno, permco,
prc, cfacpr, mkt_cap_musd), `processed/s03_fundamentals_q/fundamentals_quarterly.parquet` (company size at
statpers), `raw/query_inputs/ibes_tickers.txt` (only to compare).

**Outputs** (`processed/s05_ibes/`):

| file | one row per | columns |
|---|---|---|
| estimates_consensus.parquet | permno, statpers, measure, fpi | permno, ibes_ticker, statpers, measure, fpi, fpedats, numest, numup, numdown, meanest, medest, stdev, highest, lowest, actual, anndats_act, price_statpers, cfacpr_statpers, crsp_basis_factor, suspect_total, suspect_scale, suspect_scale_reason |
| link.parquet | link | ticker, permno, ncusip, sdate, edate, edate_used, score |
| ibes_tickers.txt | IBES ticker | the upload list for the IBES query (decision 7) |

`actual` and `anndats_act` are future information at statpers: s07 may use an actual only when anndats_act <= t.

**Rules:**
1. Keep CURCODE = USD and FPI 0-3 (decision 1).
2. If IBES gives two different actuals for one (ticker, measure, fpedats), the actual is blanked (not trusted for
   surprises; ported).
3. Duplicate (ticker, statpers, measure, fpi) rows: keep the one with more analysts (numest), then the first in the
   file.
4. **Link** (ported): crsp_ibes_link.csv with scores 1-2, our permnos only; a row gets a permno when sdate <=
   statpers <= edate. Each permno's latest link (latest sdate) is open-ended past its edate, because WRDS ends active
   links at the table's last update (H2). If two tickers give the same permno, statpers, measure and fpi, the better
   link (score 1) wins, then more analysts. One IBES ticker can link to two permnos (share classes), so there can be
   more linked rows than raw rows.
5. **Units:** SAL, EBT, EBI, CPX are totals in $ millions; EPS, CPS, DPS are $ per share; FPI 0 (long-term
   growth) is converted from percent to decimal (meanest, medest, stdev, highest, lowest / 100).
6. **Neighbour rule** (decision 22): a SAL, EBT, EBI or CPX mean estimate (FPI 1-3) more than 100 times both the
   previous and the next estimate of the same ticker, measure and FPI (only the one neighbour for the first and
   last; neighbours that are missing or 0 are skipped) is set to NaN (all 5 values) and flagged `suspect_total`.
   It runs on IBES tickers before linking, so two share classes of one company never neighbour each other. The
   summary lists the 20 largest.
7. **Share basis.** CRSP's cumulative price factor `cfacpr` falls at each split and is 1.0 at the end of the data,
   so `prc / cfacpr` is a price in end-of-data shares. IBES summary values are restated to the latest share basis
   too (an estimate made before a split is already in post-split shares). So:
   - `cfacpr_statpers` = CRSP cfacpr on the last trading day with a price on or before statpers (at most 7 days
     earlier), `price_statpers` = that day's price; cfacpr_last = the permno's last cfacpr in the data (1.0 in CIZ;
     not exported, decision 31).
   - `crsp_basis_factor` = cfacpr_statpers / cfacpr_last. **An IBES per-share value x crsp_basis_factor is in
     statpers shares**, the same basis as price_statpers.
   - At a month end t in s07: per-share estimate on the basis of prc(t) = meanest x cfacpr(t) / cfacpr_last.
     Forward E/P = meanest x cfacpr(t) / cfacpr_last / prc(t). Totals need no factor.
   - Caveat: cfacpr_last is CRSP's last day, IBES's basis is its pull date. A split between the two would be
     missed; pull both together.
8. **Scale rule** (decision 30): a total estimate or actual more than 100x the company's size known at statpers
   (the largest of Compustat TTM revenue, total assets and company market cap) is NaN, flag `suspect_scale`
   (reason `scale`); skipped when no size is known.
9. **Margin rule** (decision 32): with TTM revenue >= $50M known at statpers, a positive EBI or EBT estimate, or a
   CPX estimate, above 20x that revenue is NaN; `suspect_scale` with reason `margin` (`scale` when the scale rule
   also hit it).
10. The analyst factors (forward E/P, revision, dispersion, surprise, and the yields of decision 5) are computed in
    s07 from this table, at the month end, so they use the month-end price and market cap (decision 15 included).

**Checks:** only USD and FPI 0-3 (FAIL); unique (permno, statpers, measure, fpi) (FAIL); every measure present
(FAIL); every row inside one of its links' date windows (FAIL); long-term growth in decimals (EPS FPI 0 median
0.03-0.30) (FAIL); suspect totals under 0.01% (WARN); CRSP price on statpers for 90%+ of EPS FY1 rows (WARN);
crsp_basis_factor > 0 (FAIL); EPS FY1 rows and permnos vs the last run (WARN); ibes_tickers.txt vs
raw/query_inputs (WARN). The summary has rows and coverage by measure and FPI, linked rows and permnos by year,
the scale and margin rule counts by measure, and count / missing % / mean / p1 / p50 / p99 of meanest for every
measure and FPI.

**Tests:** USD and FPI filters; duplicates keep more analysts; conflicting actuals blanked; link date windows,
score filter, our permnos only, the latest link open-ended; two tickers for one permno keep the better link;
long-term growth to decimals; the neighbour rule; crsp_basis_factor across a 4-for-1 split and the 7-day price
rule; the scale rule uses only the size known at statpers; the margin rule catches EBIT and capex far above
revenue and spares losses and pre-revenue companies.

## s06_market

**Inputs:** `raw/index_close.csv`, `raw/benchmark_etfs.csv`, `raw/ff_daily.csv`, `raw/ff_monthly.csv`,
`raw/fred_DGS10.csv`, `raw/fred_DGS3MO.csv`, `raw/fred_DBAA.csv`, `raw/fred_DAAA.csv`,
`processed/s02_prices/calendar.parquet` (month ends).

**Outputs** (`processed/s06_market/`, exported as market_daily and market_monthly):

| file | one row per | columns |
|---|---|---|
| market_daily.parquet | date (trading day or FRED business day) | date, r2000_price_ret, r2000_growth_price_ret, r2000_value_price_ret, iwm_total_ret, iwn_total_ret, iwo_total_ret, mktrf, smb, hml, rmw, cma, umd, rf, ust_10y, tbill_3m, moodys_baa, moodys_aaa, term_spread, credit_spread, was_filled |
| market_monthly.parquet | month of the CRSP calendar | month, month_end, the same return, yield and spread columns |

**Rules:**
1. Index levels (Compustat I0124 Russell 2000, I0120 Growth, I0122 Value): market-closed days without CRSP rows
   (`config.CLOSED_MARKET_DAYS`, e.g. Hurricane Sandy) are dropped, so the next return spans them. Price return
   from consecutive levels; monthly = the level on the last day <= month_end vs the previous month's.
2. ETFs (CRSP IWM, IWN, IWO): exact duplicate rows are dropped first (decision 38; rows that share permno and
   date but differ are counted and FAIL); daily total returns as CRSP gives them; monthly = compounded. IWM starts
   2000-05, IWN and IWO 2000-07 (`config.ETF_FIRST_BY`); before that their columns are empty.
3. Fama-French: daily as given (decimals); monthly = the published monthly factors, matched by the month of dateff.
4. FRED: percent / 100. Blank days (bond-market holidays when stocks trade) are forward-filled, and `was_filled` =
   True on those days. term_spread = ust_10y - tbill_3m, credit_spread = moodys_baa - moodys_aaa. Monthly = the
   value on the last day <= month_end.
5. The first month (no previous index level) is dropped. Each monthly row is that month's return; the panel's
   ret_next_1m at month t lines up with month t+1.

**Checks:** market-closed days have no index return (FAIL); yields in range: ust_10y 0-8%, tbill_3m -0.5-7%,
moodys_baa 2-10%, moodys_aaa 1-9% (FAIL; ust_10y up to 8%
since data version 2, because 1997-2000 yields were near 7%); ETF exact duplicates dropped and none conflicting (FAIL);
each ETF starting by its first month (WARN); Fama-French daily rf mean below 0.001 (FAIL: units); IWM total minus
Russell 2000 price return 0.5-2.0% a year (WARN); published monthly mktrf and rf within 50 bp of the compounded
daily factors (FAIL; decision 23); the same comparison for smb, hml, rmw, cma, umd reported as information (the
daily long-short portfolios are formed differently from the monthly ones); no yield filled for more than 5 days in
a row (WARN); every month present (FAIL). The summary has the end date of every source, coverage, and count /
missing % / mean / p1 / p50 / p99 of every column, daily and monthly.

**Tests:** closed days dropped and the next return spans them; percent to decimal; a holiday forward-filled and
flagged; spreads; first month dropped; ETF and Fama-French monthly compounding; the index monthly return from
month-end levels; yields at the month end.

## s07_panel

**Inputs:** s01 snapshots.parquet and permno_list.txt; s02 monthly.parquet, calendar.parquet and daily/ (date,
permno, prc, ret, cfacpr, cfacshr, is_delisting_row); s03 fundamentals_quarterly.parquet; s05
estimates_consensus.parquet (EPS, CPS, SAL, EBT; FPI 0-2) and link.parquet; s06 market_daily and market_monthly
(mktrf, rf). Not s04: the annual statements stay their own table (decision 6).

**Outputs** (`processed/s07_panel/`; s08 exports the first four under the same names):

| file | one row per | columns |
|---|---|---|
| factor_panel_monthly.parquet | universe stock, month end t | identity (permno, permco, gvkey, ticker, security_name, gsector, gsector_name, ggroup, ggroup_name, gind, gind_name, gsubind, gsubind_name, gics_source, sector_name, gics_from_sic, siccd), index_weight, membership_source, snapshot_report_dt, snapshot_eff_dt, new_entrant, price_date, prc, shrout, mkt_cap_musd, company_mkt_cap_musd, company_mkt_cap_crsp_musd, company_cap_from_compustat, is_adr, n_share_classes, company_shares_crsp_m, company_shares_compustat_m, cfacpr_t, cfacpr_last (s08 drops these two), mom_1m, mom_6m, mom_12m, mom_12_1, vol_gk_* and vol_close_*, beta_252d, beta_60m, fund_period_end, fund_report_date, fund_is_usd, fund_stale, the building blocks used (book_equity, ib_ttm, revenue_ttm, dv_ttm, fcf_ttm, ev_claims, ebitda_ttm, ebit_ttm, cshoq), ev, the 12 statement factors, the 8 price-scaled factors, the 5 quarter-end versions (`_qe`), ibes_statpers, numest_fy1, the 9 analyst factors, surprise_anndats, surprise_fpedats, ret_next_1m, delisted_next_month, and the statpers of each IBES series used |
| rv_multiples_monthly.parquet | same rows | date, permno, gsector, gind, prc, company_mkt_cap_musd, company_cap_from_compustat, ev, the 15 multiples, and `<multiple>_pct_gind`, `<multiple>_pct_gsector` |
| rv_peer_stats_monthly.parquet | gind, month end | date, gind, gind_name, n_peers, and per multiple `_n`, `_p25`, `_p50`, `_p75` |
| security_master.parquet | permno in permno_list.txt | permco, gvkey, ibes_ticker (all linked tickers, `;`-separated), ticker, security_name, GICS codes and names, siccd, first and last price date, first and last universe date, excluded_non_member |
| compustat_share_flags.parquet | company ever above the 5% share gap | the audit of decisions 25, 28 and 29 (not exported) |

The monthly returns table is s02's monthly.parquet; s08 exports it as returns_monthly.

**Rules:**
1. **Calendar:** every month end t (last CRSP trading day) from the first month with an effective snapshot to the
   last month with prices. With data version 2 the first snapshot is the 2002-07 client list, so the panel starts
   at the 2002-07 month end (decision 35); the earlier prices only feed the momentum, volatility and beta windows.
   membership_source and index_weight come from the snapshot in use (client rows carry the list's 9/30 weight).
   index_weight_source says which: `iwm` (IWM's weight that month) or `client_list_static_930` (the list's 9/30
   weight held for the whole year, on client_list and client_fill rows). Those static weights must not be used to
   weight portfolios before 2008-02; backtests weight by market cap (mkt_cap_musd).
2. **Universe at t:** the latest s01 snapshot whose every line has eff_dt <= t, lines with in_universe = True
   (decision 11). In the known missing months the previous snapshot is used. new_entrant = not in the universe at
   the previous t.
3. **Market at t:** prc, shrout and mkt_cap_musd from the last real trading day of month t (s02 monthly; never a
   delisting row); mkt_cap_musd is the listed security, the one for portfolio weights. company_mkt_cap_musd (for
   valuation: B/P, EV, multiples) = sum over our permnos with the same permco at t (decision 3; kept as
   company_mkt_cap_crsp_musd), except where Compustat's common shares exceed ours by more than 5% (decision 25):
   company_shares_compustat_m = cshoq at the fundamentals' quarter end x cfacshr at the quarter end / cfacshr at t;
   then company_mkt_cap_musd = the CRSP company cap + (company_shares_compustat_m - company_shares_crsp_m) x the price
   of the company's largest listed class (with one listed class: Compustat shares x its price), and
   company_cap_from_compustat = True. Never for companies with an ADR (decision 28), and only once the gap has held
   at t and the 2 month ends before it (decision 29; computed on every month with CRSP rows by `company_months`).
   Stale fundamentals give no Compustat count. mom_12_1 = (1 + mom_12m) / (1 + mom_1m) - 1. ret_next_1m = the
   stock's ret_m of month t+1, delisting returns included.
4. **Betas:** excess return = return - rf. beta_252d = cov(stock daily excess return, mktrf) / var(mktrf) over the
   stock's last 252 trading rows ending t, with at least 80% of them (202); beta_60m the same with monthly returns
   over the last 60 calendar months (at least 48).
5. **Fundamentals:** merge_asof by permno on report_date <= t. Before the merge, a quarter reported after a newer
   quarter of the same permno is dropped (a late-filed older quarter never replaces a newer one; counted). After a
   fiscal-year change Compustat can list one quarter twice (old and new numbering, same period end and report date);
   the new numbering is used. If t - fund_period_end > 365 days the fundamentals are stale: every fundamental factor
   and building block is NaN (fund_stale; counted).
6. **Sector:** GICS from the fundamentals row used at t, else the permno's latest row with GICS (decision 4);
   sector_name is the GICS sector name. Where GICS is missing, the SIC code as of t is mapped to a GICS sector name
   with `config.SIC_TO_GICS_SECTOR` (the table below) and gics_from_sic = True.
7. **Price-scaled factors at t** (all $ millions, company market cap; NaN for non-USD fundamentals and prices below
   $0.01): f_book_to_price = book_equity / company mkt cap (NaN if book_equity <= 0); f_earnings_to_price = ib_ttm /
   company mkt cap; f_sales_to_price = revenue_ttm / company mkt cap; f_dividend_yield = dv_ttm / company mkt cap;
   f_fcf_yield = fcf_ttm / company mkt cap; ev = company mkt cap + ev_claims (debt + preferred + minority interest -
   cash), NaN if ev <= 0; f_ebitda_to_ev, f_ebit_to_ev, f_sales_to_ev = ebitda_ttm, ebit_ttm, revenue_ttm / ev. The
   quarter-end versions from s03 are kept with `_qe`. (Earnings and dividend yields use company totals, ib_ttm and
   dv_ttm, instead of the notebook's per-share EPS and DPS over the price.)
8. **Analyst factors at t** (decision 5): for each series (EPS FY1, EPS FY2, CPS FY1, SAL FY1, EBT FY1, EPS FPI 0) the
   latest statpers <= t, at most 60 days old. Per-share values are put on the CRSP basis at t, estimate x cfacpr(t) /
   cfacpr_last (s05 rule 7), then divided by prc(t): f_forward_ep (EPS FY1), f_forward_ep_fy2, f_forward_cfp (CPS
   FY1). f_forward_sales_to_ev = SAL FY1 / ev, f_forward_ebitda_to_ev = EBT FY1 / ev, f_ltg = EPS FPI 0 (decimal),
   f_eps_revision = (numup - numdown) / numest, f_eps_dispersion = stdev / |meanest| (NaN if |meanest| < 0.01 or
   numest < 2), all EPS FY1. f_forward_ep, f_forward_ep_fy2 and f_forward_cfp are NaN beyond +-5 (decision 27;
   counted). f_forward_ep's 0.1% and 99.9% values are in the summary (decision 15).
9. **Analyst surprise:** for each EPS FY1 announcement, (actual - the last consensus before anndats_act), both
   converted to the CRSP share basis of the last trading day before anndats_act (cfacpr that day / cfacpr_last),
   divided by that day's CRSP price (at most 10 days before; NaN below $0.01). Two fiscal years announced the same
   day: the later one wins. At t: the latest announcement on or before t, at most 120 days old. NaN beyond +-1
   (decision 27; counted).
10. **RV multiples** (same rows): pe = company mkt cap / ib_ttm, pb = / book_equity, ps = / revenue_ttm, ev_ebitda,
    ev_ebit, ev_sales; NaN when the denominator is below $1M (pb: book_equity <= 0) (decision 26); yields (may be
    negative): fcf_yield, dividend_yield, earnings_yield; forward: fwd_pe_fy1, fwd_pe_fy2 = price / EPS estimate on
    the CRSP basis (NaN below $0.01), fwd_ev_ebitda = ev / EBT FY1, fwd_ev_sales = ev / SAL FY1 (NaN below $1M);
    ltg; peg = fwd_pe_fy1 / (ltg x 100), only when ltg > 0. `<multiple>_pct_gind` and `_pct_gsector` = percentile
    rank (0-1) within the GICS industry and sector at t, NaN when the group has fewer than 5 stocks with a value.
11. **Peer stats:** per gind and t: n_peers, and per multiple the count and the 25th, 50th, 75th percentile (NaN
    with fewer than 5 values).
12. **Security master:** one row per permno in permno_list.txt: the latest CRSP permco, ticker and SIC, the latest
    Compustat gvkey and GICS, all linked IBES tickers, the latest IWM name, first and last CRSP price date, first
    and last date in the panel, and whether any of its snapshots was excluded (decision 11).

SIC fallback (rule 6), checked in order, the first match wins:

| # | GICS sector | SIC |
|---|---|---|
| 1 | Unclassified | missing, 0, or 9900-9999 |
| 2 | Health Care | 2830-2836 (drugs, biologics), 3841-3851 (medical devices and instruments), 8000-8099, 8731 |
| 3 | Consumer Staples | 0100-0999, 2000-2199, 2840-2844 (soap, cosmetics), 5140-5149, 5400-5499, 5912 |
| 4 | Consumer Discretionary | 2200-2399, 2500-2599, 3630-3639, 3651, 3710-3716, 3750-3751, 3940-3949, 5200-5999, 7000-7099, 7200-7299, 7500-7599, 7900-7999, 8200-8299 |
| 5 | Energy | 1200-1399, 2900-2999 |
| 6 | Utilities | 4900-4949, 4960-4999 |
| 7 | Real Estate | 6500-6599, 6798 (REITs) |
| 8 | Financials | 6000-6799 |
| 9 | Communication Services | 2710-2799 (publishing), 4800-4899, 7810-7899 |
| 10 | Information Technology | 3570-3579, 3600-3699, 3820-3829, 7370-7379 |
| 11 | Materials | 1000-1199, 1400-1499, 2400-2499, 2600-2699, 2800-2899 (the rest of chemicals), 3200-3399 |
| 12 | Industrials | every other SIC code |

**Checks:** no duplicate (t, permno) (FAIL); 1,800-2,150 stocks per month (WARN); look-ahead asserts: no
fund_report_date, IBES statpers, snapshot eff_dt, surprise anndats or price date after t, every IBES series within
60 days (FAIL); excluded non-members not in the panel (FAIL); company mkt cap >= the stock's (FAIL); no price-scaled
factor on non-USD or sub-$0.01 rows (FAIL); stale rows have no factors (FAIL); every row has a sector (FAIL);
**share-class gap** (decision 12): on the quarter-end date of cshoq, Compustat cshoq (millions) vs the summed CRSP
shrout (thousands / 1000) of our permnos with the same permco; a company counts when the gap is above 5% of its
Compustat shares, its market cap at t does not already use the Compustat count, and it has no ADR; its missing
market cap at t is the missing share fraction applied to its CRSP company market cap; by year, the sum vs the
universe's company market cap, WARN above 1%; median pe, pb, ev_ebitda by year vs 15-25, 1-3, 8-15
(informational, decision 27). The summary has coverage by year (prc, roa, book-to-price, forward E/P, beta_252d,
ret_next_1m and every multiple), the share-flag counts, and count / missing % / mean / p1 / p50 / p99 of every
factor and multiple.

**Tests:** the universe uses the latest snapshot whose every line is effective, without excluded lines; the as-of
merge waits for the report date, ignores a late-filed older quarter, takes the new numbering after a fiscal-year
change, and goes stale after 365 days; the SIC fallback at boundary codes; beta on a series with a known beta, NaN
below 80% of days; EV and the <= 0 rules, sub-$0.01 and non-USD rows; the Compustat count needs the gap at 3 month
ends, never for an ADR, uses no later data (a later quarter does not change earlier months), and is on the CRSP
share basis across a split; the $1M and $0.01 denominator floors; the yield caps; percentile ranks and the 5-peer
minimum; peer percentiles; forward E/P across a 4-for-1 split; the surprise uses the price and share basis of the
day before the announcement.

## s08_export

**Inputs:** the outputs of s01-s07, and `processed/s00_inventory/inventory.json` (raw checksums and date ranges).

**Outputs:** `processed/final/`, exactly these files (s08's summary.json goes to `processed/s08_export/`), and the
two data dictionaries:

| file | from |
|---|---|
| factor_panel_monthly.parquet | s07 (without the share-basis helpers cfacpr_t, cfacpr_last) |
| universe_periods.parquet | s01 periods.parquet |
| returns_monthly.parquet | s02 monthly.parquet without siccd, momentum and volatility (those are in the panel) |
| prices_daily/year=YYYY/data.parquet, prices_daily/_manifest.json | s02 daily: permno, ticker, date, prc, prc_adj, cfacpr, shrout, mkt_cap_musd, ret, vol, is_delisting_row |
| market_daily.parquet, market_monthly.parquet | s06 |
| rv_multiples_monthly.parquet, rv_peer_stats_monthly.parquet, security_master.parquet | s07 |
| dcf_inputs_annual.parquet | s04 |
| estimates_consensus.parquet | s05 |
| fundamentals_quarterly.parquet | s03 |
| column_stats.parquet | computed by s08 from the other final tables (prices_daily's years combined): numeric dtype, rows, non-null %, min, p1, p25, median, mean, p75, p99, max; dates non-null %, min, max, unique; text non-null %, unique, top 5 with their share of rows; booleans non-null %, share True |
| manifest.json | data_version (build date), created_at, pipeline git commit (and whether the tree was dirty), sha256 of every raw file (from s00), per output file path, rows, MB, date range, permnos, column types; units, membership (the three sources, list timing, snapshot rows by source, IWM gap fixes, client rows without a permno as counts only), sectors (GICS at four levels, gics_source, and the SIC fallback), delisting fill rule, month-end convention, which market cap to use for what, point-in-time note, known gaps (unmatched IWM holdings, unlisted share classes, where each source starts and ends), factor coverage by year |
| UPLOAD.md | how to run `scripts/upload_wrds.py` on this folder (dry run, upload, check) |
| processed/DATA_DICTIONARY.md (next to final/, not uploaded) | rendered from `pipeline/dictionary.py`: per file what it is, its key and rows, every column with type, meaning, unit, source and stage, a Stats table from column_stats.parquet (4 significant figures), and for factor_panel_monthly the non-null % of every factor by year |
| pipeline/DATA_DICTIONARY.md (in the repo) | the same files and columns with meaning, unit, source and stage only: nothing from the data |

**Rules:** permno int32, permco nullable int32, dates datetime64[ns] without time zone, floats float64, market cap in
$ millions, returns and yields as decimals. Helper columns are dropped by name (`SOURCES` in s08_export.py), so a
new column in an earlier stage stops s08 until it is documented in `pipeline/dictionary.py`. The daily files keep
the layout of the repo's `scripts/publish_daily_data_to_s3.py` (year=YYYY/data.parquet, sorted by permno and
date, row groups of 250,000, a `_manifest.json` with years, rows, bytes and columns) under `prices_daily/`, with
mkt_cap_musd instead of the old mkt_cap in $ thousands. **Nothing is uploaded by the pipeline**; the upload is
`scripts/upload_wrds.py`, run by hand.

**dollar_volume_monthly.parquet (not exported by s08 yet).** The app's liquidity limit reads
`wrds_YYYY_MM/dollar_volume_monthly.parquet`: (date, permno, dollar_vol_3m), each stock's mean daily price x share
volume over its last 63 trading days (80% needed) at each month end (`src/wrds_liquidity.read_dollar_volume`). For
wrds_2026_11 the file was built after the upload from the folder's S3 `prices_daily/` by
`scripts/build_dollar_volume.py`, which only adds that file. At the next refresh, s08 should export it directly with
the other outputs (and the dictionary should document it), so the script can be retired.

**returns_daily.parquet (not exported by s08 yet).** The app's volatility targeting reads
`wrds_YYYY_MM/returns_daily.parquet`: (date, permno, ret as float32), every stock's daily return from 2001-06 (13
months before the panel's first month), the delisting return on CRSP's delisting row, no row for a missing return
(`src/wrds_vol_target.read_daily_returns`). For wrds_2026_11 it is built from the folder's S3 `prices_daily/` by
`scripts/build_daily_returns.py`, which only adds that file. At the next refresh s08 should export it too.

**Checks:** every file reads back with its source's row count (FAIL); no duplicate keys in any file (FAIL);
permno int32 and dates datetime64[ns] (FAIL); every output column is in DATA_DICTIONARY.md and every column there
is in the outputs, read from the written files (FAIL); every output column has a column_stats row and the
dictionary's Stats tables equal column_stats.parquet read back (FAIL); the repo dictionary lists the same files and
columns as the full one and holds no value from column_stats (FAIL); final/ holds exactly the planned files
(FAIL); the manifest sha256 of every raw file equals the raw file re-hashed now (FAIL); total size and size per
file (reported).

**Tests:** types are standardized; the dictionary renders every column and parses back; column stats of every kind
across several files, 4 significant figures, coverage by year, a missing stats row or a changed number FAILs; an
undocumented or a stale column FAILs; the repo dictionary holds no data values and matches the full one; the daily
files keep the publish layout and sort; UPLOAD.md points at the repo script and the new folder.

## s09_validate

**Inputs:** `processed/final/` and `raw/`, the old notebook panel (`config.OLD_PANEL_PATHS`) for check 3, and for
checks 9 and 10 the client file (its FactSet values are the app's Legacy data) with
`processed/s00c_client_map/client_permno_map.parquet` (its permnos).
**Outputs:** `processed/s09_validation/` (summary.json, VALIDATION.md for teammates, the recompute sample and its
raw-side values). Never writes into final/.

**Checks** (all WARN): (1) index tracking: universe at t weighted by mkt_cap_musd, returns_monthly in t+1, vs IWM
total return and the Russell 2000 price index: correlation >= 0.99, tracking error <= 2% a year, every year's
difference, and for years off by more than 2 pp the same stocks at IWM's own weights, the July-August share (the
snapshot in use predates the June reconstitution) and the largest weighting effects; (2) factor sanity:
value-weighted top 30% minus bottom 30% within the universe vs HML (B/P), UMD (12-1), RMW (gross profitability; ROE
informational), CMA (asset growth, low minus high): correlation >= 0.5 (UMD 0.7), mean and t-stat; (3) top 10% by
ROA each June, equal weight, held July-June, on the new and the old panel vs IWM: no year more than 3 pp apart;
(4) 100 random panel rows (fixed seed) recomputed from the raw CSVs by `scripts/wrds_independent_recompute.py` (no
pipeline imports): B/P, ROA, 12-1 momentum, E/P, EV/EBITDA, the month's return within 1e-6 relative; (5) every
stage rerun into a temporary folder (`--processed-dir`), each final file and the full dictionary compared by rows
and a hash of the data sorted by its key (JSON and Markdown as text, created_at ignored), full run time; (6) memory
of factor_panel_monthly in pandas, full and with 9 columns, vs the ~1 GB Streamlit free tier (WARN above half); (7)
`scripts/upload_wrds.py --offline` with no credentials and network blocked: one key per Parquet file plus the daily
manifest last, nothing else, under factor-lake-data/wrds_YYYY_MM/.
Data version 2 adds: (1) and (2) also by membership era of the formation month (client lists to 2008-01, IWM +
client fill 2008-02 to 2010-05, IWM after), each era's correlation with IWM >= 0.99; IWM's monthly return drops
the ETF file's exact duplicate rows first; (8) membership by source: panel rows and stocks per month by
membership_source, each source only in its own snapshot months (a panel month uses an older snapshot until the next is effective, so 2008-02 and 2008-03 still hold the 2008-01 list), 1,800-2,150 stocks every month; (9) client lists vs IWM:
each 9/30 list against the IWM universe periods covering that 9/30, at least 99% of the list in IWM or (2008-2010)
the client fill; (10) WRDS vs Legacy, 2002-2007: each Legacy stock-year matched by permno to the panel's September
month end (at least 98% found), and per FactSet column (price, compared with CRSP's split-adjusted prc_adj because FactSet adjusts historical prices for later splits; market cap, 12/6/1-month momentum, 1-year
volatility, Book/Price, ROA, next-FY E/P, asset growth, accruals, next-year return from returns_monthly October to
September) the rank correlation, median difference and share within a tolerance, overall and by year; rank
correlation at least 0.99 for price, 0.95 for market cap, 0.90 for 12-month momentum and next-year return; (11)
GICS: share of rows with each of the four levels by year, every code named, gics_source = current_header wherever
there is GICS.

**Tests:** cap-weighted next-month returns, tracking statistics, long-short sorts both ways, the June portfolio,
the rerun comparison (changed data found, row order and created_at ignored), the offline dry run, the recompute
script on tiny raw files; the membership eras and tracking by era; the next-year return window and the Legacy
comparison; a source outside its months found.

## Problems in the old notebook

Ordered by how much they can move results. Each now has a fix in the stage rules above.

1. **Canadian-dollar fundamentals mixed with USD prices.** Quarterly rows with curcdq = CAD are used unconverted in
   book-to-price, sales-to-price, EBITDA/EV, E/P and dividend yield. Ratios that do not involve price (ROA,
   leverage, growth) are fine. Fixed by decision 2.
2. **Share classes.** Compustat amounts are per company (gvkey), but market cap is per CRSP security, so each
   class's book-to-price, sales-to-price and EBITDA/EV divide company totals by one class's market cap. Fixed by
   decisions 3, 25, 28 and 29.
3. **Month-end data can come from the delisting row.** The monthly table takes the month's last row. When CIZ gives
   a post-delisting price and no shares, that month's prc is the delisting price and mkt_cap is missing. Fixed by
   decision 9.
4. **A late-filed older quarter can replace a newer one.** The panel's as-of merge picks the row with the latest
   report_date <= t; if a company files an old quarter (or restatement) after a newer one, the older period wins.
   Fixed in s07 rule 5.
5. **Row-order dependence.** Membership ticker/name/cusip take the "last" line, and IBES duplicates keep the
   "first" row, both in file order. Fix: largest weight; most estimates.
6. **Sector map.** SIC major group 28 (all chemicals, e.g. paints and fertilizers) is Healthcare, while medical
   devices (SIC 3841-3851) fall in Technology through major group 38. Fixed by decision 4: GICS, with a corrected
   SIC fallback.
7. **SUE uses basic EPS (epspxq), E/P uses diluted (epsfxq).** Probably harmless, but unclear whether intended.
8. **IBES restatement uses CRSP's last cfacpr**, not the IBES adjustment date; a split between the CRSP end and the
   IBES pull would be missed. Pull them together.
9. **The audit files are not in the archive.** `data_audit/report.md`, `verify_data.py`, `progress.md` and
   `known_gaps.md` are missing, so their checks cannot be compared. Their checks that the notebook prints are
   ported into the stage checks above.

## Data versions

| data version | built from | raw files | output |
|---|---|---|---|
| wrds_2026_10 (published, in S3) | tag `data-wrds_2026_10` (commit 6943a80) | the 2026-10 pull, kept as `raw_2026_10/` | `processed/final/` |
| wrds_2026_11 (local only) | branch feature/data-v2 | `raw_v2/` with the client lists and the v2 upload lists | `processed_v2/final/` |

v1 is rebuilt from the tag with the 2026-10 raw files: check out `data-wrds_2026_10` and run
`python -m pipeline.run --data-dir <folder> --stage all`, where `<folder>/raw/` holds the files of `raw_2026_10/`
(that version reads `<data-dir>/raw/` and has no folder options). The current code does not rebuild v1: it needs the
client lists, the names history and the v2 columns.

## Status

| phase | scope | status |
|---|---|---|
| 1 | structure, s00_inventory, this plan | done |
| 2a | s01_membership, s02_prices | done |
| 2b | s03_fundamentals_q, s04_fundamentals_a | done |
| 2c | s05_ibes, s06_market | done |
| 2d | s07_panel | done |
| 2e | s08_export, data dictionary | done |
| 3 | s09_validate; causal share flag, IBES scale and margin rules, column stats | done |
| upload | the 2026-10 pull to `s3://sysen-5900-factor-lake/factor-lake-data/wrds_2026_10/` (34 keys), checked by size, ETag and content | done |
| v2 A | data version 2: folder options, every raw column, start dates, s00 on raw_v2, s00b_client, s00c_client_map, s01 with three membership sources | done |
| v2 B | s02-s07 on the v2 data, s08 export as wrds_2026_11 (local only, not uploaded), s09 extended to 2002 | done |

Every stage was compared with the notebook's cells rerun unchanged on the same raw files; each difference comes
from a decision above. The results of each phase and of the validation are in the stages' summary.json files and
VALIDATION.md next to the data.

**Known limits:**
- The margin rule (decision 32) removes real EBIT and EBITDA estimates of Strategy Inc (MicroStrategy), whose
  operating income includes bitcoin fair-value gains.
- Long-term growth (IBES FPI 0) and PEG coverage is thin after 2015; see the coverage by year in
  `processed/DATA_DICTIONARY.md`.
- The full factor_panel_monthly takes about 540 MB in pandas, more than half of Streamlit's free tier: the app
  should load only the columns it needs.
- GICS is the current classification applied to all history (decisions 4 and 39); no historical GICS is
  available.
- Before 2008-02 membership comes from the client's 9/30 lists only: no IPO additions between lists, and the list's
  9/30 weight is held all year (index_weight_source = client_list_static_930), so index_weight must not be used for
  weighting before 2008-02; backtests use market cap.
- The app still reads the older S3 files; switching it to wrds_YYYY_MM (with `SECTOR_OPTIONS` as GICS names and the
  daily reader on `prices_daily/` and `mkt_cap_musd`) is a separate story.
