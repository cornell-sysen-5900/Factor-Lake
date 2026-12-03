# Factor-Lake User Guide

Factor-Lake builds factor-based portfolios of Russell 2000 stocks and shows how they would have performed.
Every analysis runs on point-in-time WRDS data (CRSP, Compustat, IBES and IWM's Russell 2000 holdings). At each
rebalance it uses the index members known on that date and only data public by then; returns start after it.

The sections follow the app's tabs: **Analysis** (1 to 3), **Results** (4 and 7), **Compare** (5),
**Scoreboard** (6) and **Data Viewer** (8). A collapsed **Details** block under a topic holds its exact rules.

> **Legacy analyses.** Analyses saved by the earlier Legacy version of the app still open by ID or share link,
> and can be compared and ranked. They keep their annual method and Russell 2000 index benchmark, so do not
> compare their numbers directly with new ones. New Legacy runs are not available; the
> [Legacy-to-WRDS table](WRDS_FACTOR_REVIEW.md#legacy-to-wrds) gives each Legacy factor's replacement.

## 1. Configure an analysis

Set the sidebar, then add factors on the **Analysis** tab.

- **Restrict Fossil Fuel Companies** leaves out coal, oil, gas and petroleum companies.
- **Portfolio Weighting**: Equal Weight, Market Cap Weight or [Rank Weight](#weight-by-rank).
- **Hold**: how many stocks to hold; see [Hold size](#hold-size).
- **Factor Combination**: **Mixing** gives each factor an equal share of the money to buy its own top stocks
  (its sleeve). **Integrating** ranks stocks once by their average score across all factors; stocks missing
  any factor are left out.
- **Rebalancing frequency**: Quarterly (the default: March, June, September, December), Semi-annual (June,
  December) or Monthly, at month ends. Positions are bought and held until the next rebalance.
- **Trading cost** and **Liquidity Limit**: see [Trading costs](#trading-costs) and
  [Limit positions by daily volume](#limit-positions-by-daily-volume).
- **Volatility Targeting**: see [Target a volatility](#target-a-volatility).
- **Enable Sector Filter**: see [Filter by GICS industry](#filter-by-gics-industry).
- **Analysis Period**: start and end years, 2002 to 2026. The caption under the years lists the rebalances.
- **Initial AUM**: the starting portfolio value, $1,000 by default.

**Factors.** Add factors from eight groups: Momentum, Value, Profitability, Quality, Growth, Risk, Analyst and
Size. Each has a Higher or Lower direction, and its tooltip gives the default and why. The
[factor review](WRDS_FACTOR_REVIEW.md) defines every factor.

### Hold size

**Hold** sets how many of the filtered stocks are held at each rebalance, best scores first.

- **Top X%** (1 to 100, default 10). **100%** holds every stock in the filter, with or without a score.
- **Top N stocks** (from 1, default 50) holds N different stocks in total.

Top 100% with Equal or Market Cap Weight needs no factor, for example to hold a whole sector. Every other
choice needs at least one, and Run is disabled until you add it.

??? note "Details"

    - **Top X% in Mixing.** Each factor's sleeve buys its own top X%. At least one stock is always held.
    - **Top N in Integrating** takes the top N by the combined score.
    - **Top N in Mixing.** The factors take turns in the order they were added. Each adds its next-best stock
      that is not picked yet (ties go to the lower PERMNO), and the holdings' **Picked By** names the factor.
    - **Fewer than N.** Only stocks with a score are held, so a date with fewer than N scored stocks holds all
      of those.
    - **Older saves.** Analyses and settings files saved before this setting existed hold the top 10%.

### Weight by rank

**Rank Weight** gives more money to the stocks your factors rank higher, to test against Equal or Market Cap
Weight on the same stocks. Of the n stocks held, the best-ranked gets n points, the next
n − 1, down to 1 point for the last, and a stock's weight is its points divided by the total. With 5 stocks
the weights are 33%, 27%, 20%, 13% and 7%. It always needs at least one factor.

In the results, the holdings show **Weight Rank**, the rank each weight came from, next to **Weight %**.

??? note "Details"

    - **Integrating** ranks by the combined score.
    - **Mixing with Top X%** ranks each factor's sleeve by its own score, and each sleeve keeps its equal
      share of the money.
    - **Mixing with Top N** weights by turn: stocks picked in the same turn get the same weight. With 2
      factors holding 4 stocks the weights are 33.3%, 33.3%, 16.7% and 16.7%. With 3 stocks the first factor
      gets two turns, so the factors' shares of the money are 60% and 40%.
    - **Top 100%.** A stock held without a score gets 1 point, like the last scored stock.
    - **Weight Rank and Rank.** Rank is the stock's rank by score. Weight Rank differs from it in Mixing with
      Top N, where it is the turn, and for a stock without a score.
    - **Each factor's part.** In Mixing, the holdings show each factor's part of every weight
      (**From ROE %**, …), and **Each factor's weight contribution** totals them by factor. A stock two
      factors picked gets both parts, so its weight can be larger than a better-ranked stock's.

### Filter by GICS industry

1. Tick **Enable Sector Filter** and pick a **Filter level**: Sector, Industry group, Industry or Sub-industry.
2. One list appears per level down to the one you picked. Each list offers only what is inside your choices
   above it. An empty list in the middle means all of it.
3. The portfolio can hold only stocks in your choices at the picked level. If that list is empty, the filter
   is off.

Where the codes and names come from: [GICS mapping](GICS_MAPPING.md).

??? note "Details"

    - **No GICS code.** At the Sector level a stock without a GICS code is placed by its SIC code; at the
      finer levels it is left out.
    - **Current classification.** GICS is each company's classification today, applied to all of its history
      (section 9).

### Limit positions by daily volume

**Liquidity Limit** caps each position at a share of its stock's daily volume, so the backtest buys only what
your portfolio could realistically trade: **No limit** (the default), **20%**, **10%** or **5%**. Money that
cannot be placed is held in cash until the next rebalance.

The limit depends on the money invested. At the default $1,000 nothing is capped; at $100 million many small
stocks are capped and much of the portfolio can sit in cash. Try a small and a large **Initial AUM**.

??? note "Details"

    - **Liquidity** is a stock's average daily dollar volume (price × shares traded) over its last 63 trading
      days.
    - **Sizing.** At each rebalance every position is sized at the portfolio's value on that date. A position
      above the limit is cut to the limit, and a stock with no volume data gets no position.
    - **Cash** earns the risk-free rate. Nothing is redistributed: every other position keeps the weight the
      strategy gave it.

### Target a volatility

**Target a volatility** scales the whole portfolio up or down at each rebalance so its expected volatility matches
a target, 15% a year by default. The strategy still picks the same stocks with the same weights; only the share
of the money in them changes. The rest earns the risk-free rate, or above 1.0x is borrowed.

The exposure changes only at rebalances, so **Monthly** rebalancing tracks the target most closely. A quarterly
or semi-annual run keeps one exposure for 3 or 6 months and can be caught by a sudden crash, as in March 2020.
Volatility targeting can't be combined with a liquidity limit yet: while one is set, the other is disabled.

??? note "Details"

    - **Exposure** = target / estimated volatility, at most the **Leverage cap** (1.0x, 1.5x or the default
      2.0x; 1.0x never borrows and only cuts risk).
    - **Estimate.** The new portfolio's volatility from its stocks' daily returns over the last **Estimation
      window** trading days up to the rebalance (63 by default; 21, 100, 126 or 252). **Sample** weighs every
      day the same, **EWMA** recent days more. A stock without a return on a day moves like the rest that day;
      a missing return is never 0%. With fewer than 20 usable days the exposure is 1.0x.
    - **Borrowing** above 1.0x costs the risk-free rate plus the **Borrowing spread** (50 bps a year by
      default). Trading costs are charged on the scaled portfolio's trades.
    - **On the WRDS data**, ROE (higher), top 10%, 2002-2026, 15% target: monthly, realized volatility 16.5%
      against 24.2% without targeting, CAGR 8.3% against 12.0%, max drawdown -48.9% against -54.1%.
      Quarterly: 18.4% against 24.0%, CAGR 6.1% against 11.0%, max drawdown -58.1% against -50.7%.
      Targeting cuts volatility, but holding less in stocks also gives up return.
    - **Not scaled**: cohort comparisons and ranked lists.

### Trading costs

**Trading cost (bps per trade)** (0 to 500, default 0) charges every buy and every sell at each rebalance on
its dollar value, so the results are after costs and show what a strategy's turnover costs it. At 25 bps, a
rebalance that turns over 100% of a $10,000 portfolio costs $25.

Russell 2000 stocks often cost roughly 20 to 60 bps per side, and more for the smallest and least liquid
names.

??? note "Details"

    - **Charged**: the first purchase (the backtest starts in cash) and putting a delisted stock's cash back
      into stocks. **Not charged**: a delisting itself, holding cash, and selling at the end.
    - **Turnover** is the sum over all stocks of |target weight − weight after drift|. Buys and sells both
      count, so selling one stock to buy another is 2 × its weight.
    - **Cost** = bps / 10,000 × turnover × portfolio value. It comes out of the portfolio at the rebalance,
      before the next period's return.

## 2. Check the calculation preview

Expand **Calculation preview** on the Analysis tab, below Factor Selection. Without running or downloading
anything, it shows what Run would calculate for the current settings: the rebalance dates, the universe after
your filters, the factor scoring, the holdings and weights, how returns are measured, the trading cost and
liquidity limit when set, and the benchmarks. **Step-by-step calculation** walks through it.

In Results, each run keeps its own **Calculation used in this run** below Performance Summary.

## 3. Run the analysis

Click **Run Portfolio Analysis**. The backtest runs in AWS, so there is no data to load first. When it
finishes, Results opens on a new tab for the run, for example "Run 2: WRDS, Quarterly". Results keeps the last
5 runs as tabs, newest first, and each can be removed. Refreshing the page clears the tabs; the analyses stay
saved (section 7).

Run is disabled until the settings have the factor they need (section 1), or when the sidebar says the Lambda
is not configured: tell the app's admin.

## 4. Read the results

Each run's tab starts with the settings that produced it and its Analysis ID, then:

- **Performance Summary**: final value, total return, CAGR and the comparison with the benchmark.
- **Growth chart** against **IWM** (Russell 2000), **IWN** (Value) and **IWO** (Growth), with each period's
  return below it.
- **Holdings and Ranks**: pick a rebalance date to see what was held from that date, with weights, returns,
  factor values and the four GICS levels, and a CSV download. **All ranked stocks on this date** ranks every
  stock the strategy could buy.
- **Period-by-Period Performance**: one row per period, or **By calendar year**.
- The top-vs-bottom cohort comparison, **Advanced Backtest Statistics** (annualized by the frequency; the
  caption says how), [Factor Risk](#factor-risk) and a win/loss table per period.

### Factor Risk

Factor Risk shows how much of the return is exposure to common factors rather than alpha. It needs at least
36 months, so shorter runs do not show it.

- **Alpha**: the yearly return the factors do not explain.
- **t-stat**: how sure each number is. A |t| of 2 or more counts as significant.
- **R²**: the share of the return's ups and downs the factors explain.
- **Exposures**: how strongly the portfolio moves with each factor, each with its t-stat. One line names the
  two strongest significant tilts, for example "Mostly a value and momentum tilt; alpha not significant."
- **Size is always positive.** The factors are measured against the whole US market, so every Russell 2000
  strategy shows a small-cap exposure. The summary line leaves Size out.

??? note "Details"

    - **The regression.** The run's monthly returns after trading costs, minus the risk-free rate, are
      regressed on the Fama-French five factors (market, size, value, profitability, investment) and
      momentum.
    - **Alpha** is the intercept × 12. The t-stats use Newey-West standard errors.

### Costs and liquidity in the results

- **With a trading cost**, the Performance Summary and every statistic are after costs. A caption gives the
  final value, total return and CAGR before costs, and the growth chart adds a dashed **Before costs** line.
- **With a liquidity limit**, a line under Performance Summary gives the average cash share, the most cash at
  one rebalance (with its date) and the average number of positions capped.

??? note "Details"

    - **Advanced Backtest Statistics** adds a Trading Costs row: average turnover per rebalance, total cost
      paid, annualized cost drag (CAGR before costs minus CAGR after) and CAGR before costs.
    - **The period table** adds **Turnover %** and **Cost %**. By calendar year, turnover is summed and cost
      compounded over the year's rebalances.
    - **Holdings and Ranks** adds **Traded %**, and its caption gives that rebalance's turnover and cost. With
      a liquidity limit it also adds **Avg Daily $ Volume** and **% of Daily Volume**.
    - **Positions capped at each rebalance** lists every date with its capped positions, stocks without
      volume data and cash share.

### Volatility targeting in the results

A run with volatility targeting has a **Volatility Target** caption. Under Performance Summary, tiles give the
realized volatility against the target and without targeting, the average exposure, the rebalances at the cap
and the borrowing cost. A table compares CAGR, volatility, Sharpe, max drawdown and final value with and without
targeting, and a chart shows the volatility and the exposure over time.

??? note "Details"

    - **Realized volatility** comes from the portfolio's daily returns; the chart's lines are over the last
      3 months at each month end. **Without targeting** is the same strategy, always fully invested.
    - **Realized volatility by year** and **Exposure at each rebalance** are in expanders under the chart.
    - **Holdings and Ranks** adds **Exposure**. **Weight %** is still each stock's share of the stocks;
      **Dollar Value** and **Contribution %** are those of the scaled portfolio.
    - Compare has a **Volatility Target** row, the calculation preview shows the formula, and exported settings
      files keep the settings.

## 5. Compare analyses

The **Compare** tab shows 2 to 4 saved analyses side by side. No backtest runs.

1. Paste an analysis ID in a box; **+ Add analysis** adds a box, up to 4. Or click **Add to comparison** on an
   entry in the lists under the boxes, or beside a run's ID in Results.
2. The comparison appears as soon as 2 boxes hold valid IDs. A box whose ID cannot be used shows a short
   error, and the other analyses still compare.

**The table** has one column per analysis and four groups of rows: Settings, Performance, Risk and Costs.
The best value in each row is green. A ≠ after a row's name means its values differ, and **Show only
differences** hides the rows that are the same. **Sort by** reorders the columns best first by a metric;
**Entered order** puts them back.

**The chart** overlays every analysis's portfolio after costs and draws each benchmark once, grey and dotted.
When the initial AUMs differ, every line is scaled to start at $1,000 and the title says **Growth of $1,000**.

??? note "Details"

    - **IDs that cannot be used**: a mistyped, expired or repeated ID, or the ID of a cohort comparison or
      ranked list.
    - **Settings rows**: every input from section 1, and the benchmark.
    - **Performance rows**: final value, total return, CAGR, cumulative outperformance against the benchmark,
      and the best and worst period.
    - **Risk rows**: volatility, Sharpe, max drawdown, beta and information ratio, then the Factor Risk
      alpha, its t-stat and R².
    - **Costs rows**: CAGR before costs, average turnover per rebalance, total cost paid and annualized cost
      drag.
    - **Sort by** offers CAGR, total return, Sharpe, max drawdown, volatility, information ratio and cost
      drag.
    - **Best** is the highest return or ratio, or the lowest drawdown, volatility, turnover or cost. Tied
      analyses are all green; when every analysis ties, none is.
    - **Never highlighted**: settings, beta, the alpha t-stat and R². The Factor Risk rows show n/a for an
      analysis without that section.
    - **Highlighted only when comparable**: best and worst period and turnover per rebalance need the same
      frequency. Final value and total cost paid are in dollars, so they need the same initial AUM.

## 6. Scoreboard

The **Scoreboard** tab ranks every saved analysis, everyone's, by the metric you choose.

1. The table starts ranked by **Sharpe**, best first, 20 at a time. **Show all** lists the rest.
2. **Rank by** changes the metric: Sharpe, CAGR, cumulative outperformance, max drawdown, volatility, win rate,
   total return or final value.
3. Filter by **Data source** (with its frequency), **Factor combination**, **Uses every factor** (only
   analyses with all the factors you pick) and **Period within** (only analyses inside those years).
4. Pick one under **Open an analysis**. **Open** shows it in Results as a new tab; **Compare** adds it to the
   Compare tab.

Analyses cover different periods and start with different amounts. To compare fairly, rank by Sharpe, CAGR or
another rate rather than final value, and use **Period within**.

??? note "Details"

    - The smallest drawdown and the lowest volatility rank first. Ties share a rank.
    - The scoreboard reads the saved metrics at most once a minute; **Refresh** reads them now.
    - Cohort comparisons and ranked lists are not analyses, so they are not ranked.
    - A few very old analyses have no saved settings to score; the scoreboard leaves them out and says how
      many.

## 7. Save and share

- **Analysis ID and share link.** Every run is saved with an Analysis ID. Paste the ID in Results, or use
  **Copy share link**, to open the saved result in another session without running it again. A link copied
  from an app running on localhost works only on that computer.
- **Lists in Results.** **This session's analyses**, **Earlier analyses on this browser** and **All saved
  analyses** open any saved analysis without its ID.
- **Kept for 1 year.** A weekly clean-up deletes older results. An expired, mistyped or missing ID shows a
  message; run the analysis again to get a new ID.
- **Settings files.** **Export settings (JSON)** saves a run's inputs. **Import settings from file** on the
  Analysis tab, or a run's **Use these settings**, prepares another analysis without running it. **Rename**
  gives a run a name and a note. See [Strategy settings](STRATEGY_SETTINGS.md).
- **Clear Parameters** resets the factors and the sidebar to the defaults. Saved runs, IDs and names stay.

## 8. Preview the data

The **Data Viewer** tab shows a small sample of the WRDS data, so you can see the fields behind the factors.

1. Filter by Sector, Industry group, Industry or Sub-industry. These filters are separate from the Analysis
   sidebar.
2. Click **Load preview**. The table shows up to 10 companies that match, each with its most recent row.
3. **Clear preview**, a new filter or leaving the tab removes the rows.

Values are in the data's own units (ROA is a ratio, for example). The rows are examples, not a portfolio, and
there is no download. If the viewer says sample rows are not available, the preview is turned off: ask the
app's admin.

## 9. Data notes and limits

**Returns.** CRSP delisting returns are included. The benchmarks IWM, IWN and IWO are ETF total returns: they
include dividends and are net of the funds' fees, so they differ slightly from the index returns.

??? note "Details"

    - **Delistings.** After a stock delists, its money earns the risk-free rate until the next rebalance.
    - **Missing returns.** A month without a return (not a delisting) counts as 0%. The results say how many
      stock-months that was.
    - **Risk-free rate.** The Fama-French one-month T-bill. A month not published yet is filled from the
      3-month T-bill / 12, and the results list those months.

**Limits.**

- **Period.** The data runs from July 2002 to September 2026.
- **Index members before 2008** come from annual Russell 2000 lists. From 2008 they are IWM's monthly
  holdings.
- **Sectors and industries are each company's current GICS classification**, applied to all of its history.
  The GICS filter is the one input that is not strictly point in time.
- **Analyst data is thin in the early years**, so analyst factors cover fewer stocks then.
- **Early Nasdaq volume** can be overstated, so the liquidity limit is looser for those stocks.
- **Trading costs are the same for every stock.** Real costs are higher for small, illiquid stocks and for
  large trades.

??? note "Details"

    - **First and last periods.** A backtest ending in 2026 holds until September 2026 (semi-annual: June
      2026). One starting in 2002 starts with the first rebalance month in the data: July 2002 monthly,
      September 2002 quarterly, December 2002 semi-annual.
    - **Annual lists.** Each list is used from the June reconstitution until the next one. There are no
      mid-year additions, and a stock leaves when it stops trading.
    - **Analyst estimates.** IBES capital expenditure estimates start in 2006, and EBIT, dividend and cash
      flow estimates are sparse in 2001-2004.
    - **Nasdaq volume** is not adjusted for double counting before about 2004.
