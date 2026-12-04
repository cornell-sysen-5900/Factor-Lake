"""
PROJECT: Factor-Lake Portfolio Analysis
MODULE: src/wrds_engine.py
PURPOSE: Vectorized WRDS backtest: point-in-time universe, factor scores, buy-and-hold periods.
VERSION: 1.0.0

See DOCS/WRDS_MODE_DESIGN.md, sections 3, 4 and 7. At each rebalance date t:

1. Universe: the panel rows at t (Russell 2000 members known at t) with a price and a
   market cap, after the GICS (src/wrds_gics.py) and fossil fuel filters. Nothing dated
   after t is read.
2. Scores: each factor's z-score per date, exactly as Legacy's normalize_series
   (winsorize at 1% / 99%, negate for 'bottom', z-score with ddof=1).
   Integrating ranks the mean z-score of stocks that have every factor; Mixing ranks
   each factor in its own sleeve with an equal share of the money.
3. Selection: the top max(1, floor(n * top_pct / 100)), or the top min(top_n, n), of the
   n stocks with a score, by score, ties broken by permno. In Mixing, top_pct applies
   to each sleeve; top_n is top_n different stocks in total, the sleeves taking turns in
   factor order, each adding its next-best stock and skipping stocks already picked.
   top_n only ever holds stocks with a score (all of them when there are at most top_n).
   At top_pct 100 every stock in the filter is held, with or without a score (a run
   without factors holds the whole filter, so it needs top_pct 100). Equal, market cap
   (mkt_cap_musd at t) or rank weighted: within each sleeve, or for Mixing with top_n
   across all the picked stocks. Rank weighting (rank_weights) gives the best of n
   stocks n points, the next n - 1, down to 1 for the last, and weights by points; the
   positions and holdings then have weight_rank, the rank the weight came from (in Mixing
   with top_n, the turn that picked the stock, which can differ from its rank).
4. Holding period (t, t']: buy and hold, so weights drift with each stock's compounded
   monthly returns (delisting returns included). After a stock's delisting month its
   money earns the risk-free rate until t'. A month without a return, before any
   delisting, counts as 0% and is counted in missing_return_stock_months.
5. Trading costs (trading_cost_bps, src/trading_costs.py): each rebalance's turnover
   (target weights vs the weights after drift; the delisted stocks' cash counts as no
   stock) is charged at the rebalance, before the period's return. A date with nothing
   to buy sells everything into cash; the cash period costs nothing.
6. Monthly returns: within each holding period, the buy-and-hold portfolio's value at
   each month end gives its month-by-month return, the rebalance's cost charged in the
   period's first month. Compounded over a period they equal its return after costs.
7. Liquidity limit (liquidity_limit, src/wrds_liquidity.py): with one, at each rebalance
   each position is min(weight x the portfolio's value at t, the limit's share of the
   stock's average daily dollar volume), and a stock without volume gets none. The money
   that cannot be placed is held in cash for the period and earns rf; the other weights
   are left as the strategy picked them.
8. Volatility targeting (vol_target, src/wrds_vol_target.py): with it, at each rebalance
   the whole stock book is scaled by one exposure k = min(target / estimated volatility,
   cap), estimated from the bought stocks' daily returns up to t. The rest is cash at rf,
   or a loan at rf plus a spread, until the next rebalance. Trading costs are charged on
   the scaled book's turnover. Not combined with a liquidity limit.

Stocks are keyed on permno (two securities can share a ticker on one date).
"""

from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from .performance_metrics import compute_comprehensive_metrics
from .trading_costs import cost_fraction, cost_results, drifted_weights, net_return, turnover, validate_trading_cost_bps
from .wrds_calendar import FIRST_MONTH, LAST_MONTH, PERIODS_PER_YEAR, period_boundaries
from .wrds_data import WrdsData
from .wrds_factors import WRDS_FACTOR_COLUMNS
from .wrds_gics import gics_mask, job_gics_filter
from .wrds_liquidity import LIQUIDITY_COLUMN, add_volume, cap_positions, job_liquidity_limit, liquidity_summary
from .wrds_vol_target import (
    NO_DAILY_RETURNS_MESSAGE,
    book_daily_path,
    book_vol,
    exposure,
    job_vol_target,
    scaled_daily_path,
    scaled_monthly_returns,
    vol_target_summary,
)

FACTOR_COMBINATIONS = ('mixing', 'integrating')
# Key of the liquidity limit's cash among a period's holdings (permnos are positive)
CASH_KEY = -1
# Share of the stocks each selection holds when no top_pct or top_n is given
DEFAULT_TOP_PCT = 10.0
# picked_by of the holdings of a run without factors (it holds the whole filter)
WHOLE_FILTER_LABEL = 'Every stock in the filter'
# Tail share capped at both ends before z-scoring (Legacy's normalize_series default)
WINSORIZE_PCT = 0.01
# Fossil fuel companies, matching Legacy's five FactSet industries (design 2.3):
# GICS sub-industries, and SIC codes for stocks without GICS
FOSSIL_GSUBIND = (10101010, 10101020, 10102010, 10102020, 10102030, 10102050)
FOSSIL_SIC = (1221, 1222, 1231, 1311, 1381, 1382, 1389, 2911)
BENCHMARK_COLUMNS = {'benchmark': 'iwm_total_ret', 'growth': 'iwo_total_ret', 'value': 'iwn_total_ret'}
BENCHMARK_LABELS = {'benchmark': 'IWM (ETF, total return)', 'growth': 'IWO (ETF, total return)',
                    'value': 'IWN (ETF, total return)'}
RISK_FREE_SOURCE = "Fama-French one-month T-bill (a missing month: 3-month T-bill / 12)"
# Panel columns every run reads besides its factors
UNIVERSE_COLUMNS = ['date', 'permno', 'ticker', 'security_name', 'sector_name', 'gsubind', 'siccd', 'prc',
                    'mkt_cap_musd']
# The panel's four GICS name columns -> their holdings columns
HOLDINGS_GICS_COLUMNS = {'gsector_name': 'gics_sector', 'ggroup_name': 'gics_industry_group',
                         'gind_name': 'gics_industry', 'gsubind_name': 'gics_sub_industry'}


def validate_weighting(use_market_cap_weight: bool, use_rank_weight: bool, factors: List[str]) -> None:
    """Raises ValueError when two weightings are chosen, or rank weighting has no factor to rank by."""
    if use_market_cap_weight and use_rank_weight:
        raise ValueError("Choose one weighting: market cap or rank, not both.")
    if use_rank_weight and not factors:
        raise ValueError("Rank weighting needs at least one factor to rank the stocks by.")


def rank_weights(rank: pd.Series, dates: pd.Series) -> pd.Series:
    """
    Rank weighting's points on each date: with n stocks ranked 1 (best) to n, the stock at
    rank r gets n - r + 1 points, so the best gets n and the last 1. A stock without a
    rank (held at top_pct 100 without a score) gets 1, like the last. Not normalized.
    """
    n = rank.groupby(dates).transform('max')
    return (n - rank + 1).fillna(1.0).clip(lower=1.0).astype(float)


def weight_ranks(points: pd.Series, dates: pd.Series) -> pd.Series:
    """
    The rank each stock's rank weight came from (1 = the most points): n + 1 - points on a
    date whose best has n points, so a stock held without a score has the last rank.
    """
    return (points.groupby(dates).transform('max') + 1 - points).astype(int)


def hold_rule(top_pct: Optional[float] = None, top_n: Optional[int] = None) -> Tuple[Optional[float], Optional[int]]:
    """
    How many stocks each selection holds, as (top_pct, None) or (None, top_n): the top
    top_pct% (above 0, at most 100) or the top top_n stocks (a whole number from 1). Only
    one of the two can be given; neither is the default, the top 10%.
    """
    if top_n is not None:
        if top_pct is not None:
            raise ValueError("Hold either a top_pct or a top_n of the stocks, not both.")
        if not isinstance(top_n, (int, np.integer)) or isinstance(top_n, bool) or top_n < 1:
            raise ValueError("top_n must be a whole number of at least 1.")
        return None, int(top_n)
    top_pct = DEFAULT_TOP_PCT if top_pct is None else top_pct
    if not 0 < top_pct <= 100:
        raise ValueError("top_pct must be above 0 and at most 100.")
    return float(top_pct), None


def holds_whole_filter(top_pct: Optional[float] = None, top_n: Optional[int] = None) -> bool:
    """True when every date holds every stock in the filter whatever the scores (top_pct 100)."""
    return hold_rule(top_pct, top_n) == (100.0, None)


def validate_inputs(factors: List[str], factor_directions: Dict[str, str], factor_combination: str,
                    top_pct: Optional[float], selected_sectors: Optional[Iterable[str]],
                    gics_filter: Optional[Dict[str, Any]] = None,
                    top_n: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """
    Raises ValueError for inputs a WRDS backtest cannot run. Returns the GICS filter to
    apply (src/wrds_gics.job_gics_filter): gics_filter, or selected_sectors as a sector filter.
    A run without factors is allowed only at top_pct 100, which holds every stock in the filter.
    """
    hold_rule(top_pct, top_n)
    if not factors and not holds_whole_filter(top_pct, top_n):
        raise ValueError("A backtest needs at least one factor, unless it holds every stock in the filter "
                         "(top_pct 100).")
    if bad := [f for f in factors if f not in WRDS_FACTOR_COLUMNS]:
        raise ValueError(f"Not WRDS factors: {bad}. Factors must be columns known at the rebalance date.")
    if bad := [d for d in (factor_directions.get(f, 'top') for f in factors) if d not in ('top', 'bottom')]:
        raise ValueError(f"Factor directions must be 'top' or 'bottom', not {bad}.")
    if factor_combination not in FACTOR_COMBINATIONS:
        raise ValueError(f"factor_combination must be one of {FACTOR_COMBINATIONS}, not '{factor_combination}'.")
    return job_gics_filter(gics_filter, selected_sectors)


def eligible_universe(panel: pd.DataFrame, restrict_fossil_fuels: bool = False,
                      selected_sectors: Optional[Iterable[str]] = None,
                      gics_filter: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """
    The panel rows a backtest can buy: a positive price and market cap at t, kept by the
    GICS filter (gics_filter, or an older job's selected_sectors as a sector filter; see
    src/wrds_gics.py) and, with restrict_fossil_fuels, not a fossil fuel company.
    """
    keep = (panel['prc'] > 0) & (panel['mkt_cap_musd'] > 0)
    gics_filter = job_gics_filter(gics_filter, selected_sectors)
    if gics_filter:
        keep &= gics_mask(panel, gics_filter)
    if restrict_fossil_fuels:
        gsubind = panel['gsubind']
        fossil = (gsubind.isin(FOSSIL_GSUBIND).to_numpy(dtype=bool, na_value=False)
                  | (gsubind.isna().to_numpy() & panel['siccd'].isin(FOSSIL_SIC).to_numpy()))
        keep &= ~fossil
    return panel[keep.to_numpy()]


def factor_zscores(universe: pd.DataFrame, column: str, higher_is_better: bool) -> pd.Series:
    """
    One factor's z-scores within each date, as Legacy's normalize_series computes them
    for one year: non-numbers and infinities become NaN, values are capped at the date's
    1% and 99% quantiles, negated when lower is better, then z-scored (ddof=1). A date
    whose values do not vary is only centered.
    """
    s = pd.to_numeric(universe[column], errors='coerce').replace([np.inf, -np.inf], np.nan)
    by_date = s.groupby(universe['date'])
    s = s.clip(by_date.transform('quantile', WINSORIZE_PCT), by_date.transform('quantile', 1 - WINSORIZE_PCT))
    if not higher_is_better:
        s = -s
    by_date = s.groupby(universe['date'])
    centered = s - by_date.transform('mean')
    sigma = by_date.transform('std')
    return pd.Series(np.where(sigma > 1e-12, centered / sigma, centered), index=s.index)


def _top_ranked(universe: pd.DataFrame, scores: pd.Series, top_pct: Optional[float], top_n: Optional[int],
                use_market_cap_weight: bool, use_rank_weight: bool = False) -> pd.DataFrame:
    """
    On each date, the top top_pct% (at least one) or the top top_n of the stocks with a
    score, best first with ties broken by permno, and each one's weight within the
    selection (equal, market cap, or by rank_weights of the stocks with a score). top_n
    holds only stocks with a score, all of them when there are at most top_n. At top_pct
    100 every stock in universe is picked, those without a score ranked last by permno.
    """
    ranked = pd.DataFrame({'date': universe['date'], 'permno': universe['permno'], 'score': scores,
                           'cap': universe['mkt_cap_musd']})
    ranked = ranked.sort_values(['date', 'score', 'permno'], ascending=[True, False, True],
                                na_position='last', kind='mergesort')
    by_date = ranked.groupby('date', sort=False)
    ranked['rank'] = by_date.cumcount() + 1
    scored = ranked['score'].notna()
    if top_n is not None:
        limit, whole = top_n, False
    else:
        limit = np.maximum(1, np.floor(scored.groupby(ranked['date']).transform('sum') * (top_pct / 100.0)))
        whole = top_pct >= 100.0
    picked = ranked[whole | (scored & (ranked['rank'] <= limit))].copy()
    if use_market_cap_weight:
        raw = picked['cap']
    elif use_rank_weight:
        raw = rank_weights(picked['rank'].where(picked['score'].notna()), picked['date'])
        picked['weight_rank'] = weight_ranks(raw, picked['date'])
    else:
        raw = pd.Series(1.0, index=picked.index)
    picked['weight'] = raw / raw.groupby(picked['date']).transform('sum')
    return picked.drop(columns='cap')


def select_positions(universe: pd.DataFrame, factors: List[str], factor_directions: Dict[str, str],
                     factor_combination: str = 'mixing', top_pct: Optional[float] = None,
                     use_market_cap_weight: bool = False, top_n: Optional[int] = None,
                     use_rank_weight: bool = False) -> pd.DataFrame:
    """
    The positions bought at every date in universe: date, sleeve, permno, rank (within
    the sleeve), score, and weight (share of the whole portfolio; each date sums to 1).
    Rank weighted, also weight_rank: the rank its weight came from (see rank_weights).

    Integrating is one sleeve ranked by the mean z-score of the stocks that have every
    factor. Mixing with top_pct is one sleeve per factor, each with 1 / len(factors) of
    the money and its own top_pct%. Mixing with top_n holds top_n different stocks in
    total, the sleeves taking turns (see _take_turns), weighted across them. Without
    factors (top_pct 100 only), one sleeve holds every stock, ranked by permno.
    """
    top_pct, top_n = hold_rule(top_pct, top_n)
    validate_weighting(use_market_cap_weight, use_rank_weight, factors)
    zscores = {f: factor_zscores(universe, f, factor_directions.get(f, 'top') == 'top') for f in factors}
    if not factors:
        unscored = pd.Series(np.nan, index=universe.index)
        sleeves = [_top_ranked(universe, unscored, top_pct, top_n, use_market_cap_weight).assign(sleeve=0)]
    elif factor_combination == 'integrating':
        composite = pd.concat(zscores.values(), axis=1)
        composite = composite.mean(axis=1).where(composite.notna().all(axis=1))
        sleeves = [_top_ranked(universe, composite, top_pct, top_n, use_market_cap_weight,
                               use_rank_weight).assign(sleeve=0)]
    elif top_n is not None:
        sleeves = [_take_turns(universe, [zscores[f] for f in factors], top_n, use_market_cap_weight,
                               use_rank_weight)]
    else:
        sleeves = []
        for i, f in enumerate(factors):
            sleeve = _top_ranked(universe, zscores[f], top_pct, top_n, use_market_cap_weight, use_rank_weight)
            sleeves.append(sleeve.assign(sleeve=i, weight=sleeve['weight'] / len(factors)))
    positions = pd.concat(sleeves, ignore_index=True)
    return positions[['date', 'sleeve', 'permno', 'rank', 'score', 'weight']
                     + (['weight_rank'] if use_rank_weight else [])]


def _take_turns(universe: pd.DataFrame, sleeve_scores: List[pd.Series], top_n: int,
                use_market_cap_weight: bool, use_rank_weight: bool = False) -> pd.DataFrame:
    """
    Mixing with top_n: on each date, top_n different stocks in total. The sleeves take turns
    in factor order, each adding its next-best stock by its own score (ties by permno) and
    skipping stocks already picked, until top_n are picked or every sleeve runs out (then
    every stock with a score is held). A stock without a score in any sleeve is never held,
    even when top_n is at least the stocks in the filter. Each position has the sleeve that
    picked it, its rank and score in that sleeve, and a weight across all the picked stocks
    (equal, market cap, or rank), not a sleeve's share. Rank weighting ranks the stocks by
    the turn that picked them: the first turn's stocks (each sleeve's best) share rank 1.
    """
    k = len(sleeve_scores)
    queues = {}
    for i, scores in enumerate(sleeve_scores):
        ranked = pd.DataFrame({'date': universe['date'].to_numpy(), 'permno': universe['permno'].to_numpy(),
                               'score': scores.to_numpy()})
        ranked = ranked[ranked['score'].notna()].sort_values(
            ['date', 'score', 'permno'], ascending=[True, False, True], kind='mergesort')
        for date, rows in ranked.groupby('date', sort=False):
            queues[date, i] = (rows['permno'].to_numpy(), rows['score'].to_numpy())

    picks = []                        # (date, sleeve, permno, rank, score)
    for date in universe['date'].drop_duplicates().sort_values():
        lists = [queues.get((date, i), (np.array([], dtype=np.int64), np.array([]))) for i in range(k)]
        next_up, picked = [0] * k, set()
        while len(picked) < top_n:
            added = False
            for i, (permnos, scores) in enumerate(lists):
                if len(picked) >= top_n:
                    break
                j = next_up[i]
                while j < len(permnos) and permnos[j] in picked:
                    j += 1
                if j < len(permnos):
                    picked.add(permnos[j])
                    picks.append((date, i, permnos[j], j + 1, scores[j]))
                    added = True
                    j += 1
                next_up[i] = j
            if not added:             # every sleeve ran out: every scored stock is held
                break

    positions = pd.DataFrame(picks, columns=['date', 'sleeve', 'permno', 'rank', 'score'])
    positions['permno'] = positions['permno'].astype(universe['permno'].dtype)
    if use_market_cap_weight:
        caps = universe.set_index(['date', 'permno'])['mkt_cap_musd']
        raw = pd.Series(caps.reindex(pd.MultiIndex.from_frame(positions[['date', 'permno']])).to_numpy(),
                        index=positions.index)
    elif use_rank_weight:
        turn = positions.groupby(['date', 'sleeve']).cumcount() + 1
        raw = rank_weights(turn.astype(float), positions['date'])
        positions['weight_rank'] = turn.astype(int)
    else:
        raw = pd.Series(1.0, index=positions.index)
    positions['weight'] = raw / raw.groupby(positions['date']).transform('sum')
    return positions


def _ranks(scores: pd.Series, permnos: pd.Series) -> pd.Series:
    """1 for the highest score, ties broken by permno; NaN for stocks without a score."""
    order = pd.DataFrame({'score': scores, 'permno': permnos})
    order = order[order['score'].notna()].sort_values(['score', 'permno'], ascending=[False, True], kind='mergesort')
    return pd.Series(np.arange(1, len(order) + 1, dtype=float), index=order.index).reindex(scores.index)


def rank_stocks(data: WrdsData, date: pd.Timestamp, factors: List[str], factor_directions: Dict[str, str],
                factor_combination: str = 'mixing', top_pct: Optional[float] = None,
                use_market_cap_weight: bool = False, restrict_fossil_fuels: bool = False,
                selected_sectors: Optional[Iterable[str]] = None,
                gics_filter: Optional[Dict[str, Any]] = None, top_n: Optional[int] = None,
                use_rank_weight: bool = False) -> pd.DataFrame:
    """
    Every stock a backtest could buy on one rebalance date, ranked: its raw factor
    values and z-scores (z_<column>), the composite score (mean z-score, only for stocks
    with every factor) with its rank, each factor's own rank (rank_<column>, the Mixing
    sleeves), and whether the strategy holds it and with what weight. Without factors
    there is no score or rank, and every stock is held.
    """
    gics_filter = validate_inputs(factors, factor_directions, factor_combination, top_pct, selected_sectors,
                                  gics_filter, top_n)
    columns = list(dict.fromkeys(UNIVERSE_COLUMNS + list(factors)))
    panel = data.panel.loc[(data.panel['date'] == date).to_numpy(), columns]
    if panel.empty:
        raise ValueError(f"The WRDS panel has no rows on {date.date()}.")
    universe = eligible_universe(panel, restrict_fossil_fuels, gics_filter=gics_filter)

    table = universe[['permno', 'ticker', 'security_name', 'sector_name', 'prc', 'mkt_cap_musd']].copy()
    zscores = {}
    for f in factors:
        zscores[f] = factor_zscores(universe, f, factor_directions.get(f, 'top') == 'top')
        table[f] = universe[f]
        table[f'z_{f}'] = zscores[f]
    if factors:
        z = pd.concat(zscores.values(), axis=1)
        table['score'] = z.mean(axis=1).where(z.notna().all(axis=1))
    else:
        table['score'] = np.nan
    table['rank'] = _ranks(table['score'], table['permno'])
    if factor_combination == 'mixing':
        for f in factors:
            table[f'rank_{f}'] = _ranks(zscores[f], table['permno'])

    held = select_positions(universe, factors, factor_directions, factor_combination, top_pct,
                            use_market_cap_weight, top_n, use_rank_weight).groupby('permno')['weight'].sum()
    table['held'] = table['permno'].isin(held.index)
    table['weight'] = table['permno'].map(held).fillna(0.0)
    table = table.rename(columns={'security_name': 'name', 'sector_name': 'sector', 'prc': 'price'})
    for col in ('ticker', 'name', 'sector'):
        table[col] = table[col].astype(object)
    return table.sort_values(['rank', 'permno'], na_position='last').reset_index(drop=True)


def _risk_free(data: WrdsData) -> Tuple[np.ndarray, np.ndarray]:
    """Monthly risk-free rate (Fama-French rf; a missing month is tbill_3m / 12) and which months were filled."""
    rf = data.market['rf'].to_numpy(dtype=float)
    filled = np.isnan(rf)
    return np.where(filled, data.market['tbill_3m'].to_numpy(dtype=float) / 12.0, rf), filled


def _month_range(data: WrdsData, start: pd.Timestamp, end: pd.Timestamp) -> slice:
    """The months of the holding period (start, end] as a slice of data.months."""
    return slice(data.months.get_loc(start) + 1, data.months.get_loc(end) + 1)


def monthly_growth(data: WrdsData, permnos: np.ndarray, start: pd.Timestamp, end: pd.Timestamp,
                   rf_monthly: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Each stock's month-by-month growth over (start, end]: 1 + its monthly return, and
    after its delisting month 1 + risk-free instead. A month without a return before any
    delisting counts as 0%.

    Returns (growth: months x stocks, delisted in the period, missing return months), the
    last two per stock.
    """
    months = _month_range(data, start, end)
    cols = data.permnos.get_indexer(permnos)
    known = cols >= 0                                      # stocks never in returns_monthly have no returns
    returns = np.where(known, data.returns[months][:, cols], np.nan)
    delisted = np.where(known, data.delisted[months][:, cols], False)
    after_delisting = (np.cumsum(delisted, axis=0) - delisted) > 0
    missing = np.isnan(returns) & ~after_delisting
    monthly = np.where(after_delisting, 1.0 + rf_monthly[months][:, None],
                       np.where(missing, 1.0, 1.0 + np.nan_to_num(returns)))
    return monthly, delisted.any(axis=0), missing.sum(axis=0)


def _growth_frame(permnos: np.ndarray, monthly: np.ndarray, delisted: np.ndarray,
                  missing: np.ndarray) -> pd.DataFrame:
    """One row per permno: growth over the period (the product of its months), delisted, missing_return_months."""
    return pd.DataFrame({'permno': permnos, 'growth': monthly.prod(axis=0),
                         'delisted': delisted, 'missing_return_months': missing})


def portfolio_monthly_returns(weights: np.ndarray, monthly: np.ndarray) -> np.ndarray:
    """
    A buy-and-hold portfolio's return in each month of a holding period, before costs.

    weights: each stock's weight at the start (summing to 1); monthly: the stocks'
    monthly growth (months x stocks, see monthly_growth). The portfolio is worth
    weights @ (compounded growth) at each month end, starting at 1, so the months
    compound to the period's return. After the value reaches 0 the returns are 0.
    """
    value = np.concatenate(([1.0], weights @ np.cumprod(monthly, axis=0).T))
    previous = value[:-1]
    return np.divide(value[1:], previous, out=np.ones_like(previous), where=previous != 0) - 1.0


def run_periods(data: WrdsData, dates: List[pd.Timestamp], factors: List[str],
                factor_directions: Dict[str, str], initial_aum: float, periods_per_year: int,
                frequency: Optional[str] = None, top_pct: Optional[float] = None,
                use_market_cap_weight: bool = False, factor_combination: str = 'mixing',
                restrict_fossil_fuels: bool = False, selected_sectors: Optional[Iterable[str]] = None,
                factor_labels: Optional[Dict[str, str]] = None,
                trading_cost_bps: float = 0.0,
                gics_filter: Optional[Dict[str, Any]] = None,
                top_n: Optional[int] = None,
                liquidity_limit: Optional[float] = None,
                use_rank_weight: bool = False,
                vol_target: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Backtests the holding periods between consecutive dates (rebalancing at every date
    but the last). See run_wrds_backtest for the arguments and the results.
    """
    gics_filter = validate_inputs(factors, factor_directions, factor_combination, top_pct, selected_sectors,
                                  gics_filter, top_n)
    validate_weighting(use_market_cap_weight, use_rank_weight, factors)
    liquidity_limit = job_liquidity_limit(liquidity_limit)
    trading_cost_bps = validate_trading_cost_bps(trading_cost_bps)
    vol_target = job_vol_target(vol_target)
    if vol_target and liquidity_limit:
        raise ValueError("Volatility targeting and a liquidity limit cannot be combined yet: choose one.")
    if vol_target and data.daily_returns is None:
        raise ValueError(NO_DAILY_RETURNS_MESSAGE)
    if len(dates) < 2:
        raise ValueError("A backtest needs at least one holding period.")
    factor_labels = factor_labels or {}
    rebalance_dates, period_ends = list(dates[:-1]), list(dates[1:])
    in_panel = pd.DatetimeIndex(rebalance_dates).isin(data.panel_dates())
    if missing := [d.date().isoformat() for d, ok in zip(rebalance_dates, in_panel) if not ok]:
        raise ValueError(f"The WRDS panel has no rows on the rebalance dates {missing}.")

    # Only the columns this run needs, and only the rebalance dates' rows, are copied
    columns = list(dict.fromkeys(UNIVERSE_COLUMNS + list(HOLDINGS_GICS_COLUMNS) + list(factors)))
    panel = data.panel.loc[data.panel['date'].isin(rebalance_dates).to_numpy(), columns]
    if liquidity_limit:      # the daily dollar volume, loaded only for jobs with a limit
        panel = add_volume(panel, data.dollar_volume)
    universe = eligible_universe(panel, restrict_fossil_fuels, gics_filter=gics_filter)
    positions = select_positions(universe, factors, factor_directions, factor_combination,
                                 top_pct, use_market_cap_weight, top_n, use_rank_weight)

    rf_monthly, rf_filled = _risk_free(data)
    by_date = dict(tuple(positions.groupby('date')))
    # Liquidity limit: each date's dollar volumes, the positions bought (after the limit),
    # and per date the stocks picked, positions capped, stocks without volume and cash share
    volumes = (dict(tuple(universe.set_index('permno')[LIQUIDITY_COLUMN].groupby(universe['date'].to_numpy())))
               if liquidity_limit else {})
    bought, picked, capped, without_volume, cash_shares, empty_dates = [], [], [], [], [], []
    value = float(initial_aum)          # the portfolio's value at each rebalance, before its cost
    period_returns, rf_period, growth_rows = [], [], []
    # Each month's return after costs (decimals) and its month end
    month_returns, month_ends = [], []
    benchmarks = {role: [] for role in BENCHMARK_COLUMNS}
    used_months = np.zeros(len(data.months), dtype=bool)
    # Trading costs: the weights after drift at the end of the last period (empty = all
    # cash, before the first purchase), each period's return before costs, its turnover
    # and cost (fraction of the value), and |target - drifted| of every stock bought
    drifted = pd.Series(dtype=float)
    gross_returns, turnovers, costs, traded_rows = [], [], [], []
    # Volatility targeting: each rebalance's estimate, exposure, whether it held stocks and
    # its borrowing cost ($ above rf); the book's own (unscaled) path after its costs, with
    # its drifted weights; and the daily diagnostic paths
    vt_vols, vt_exposures, vt_held, vt_borrow = [], [], [], []
    book_drifted, book_returns = pd.Series(dtype=float), []
    daily_dates, book_daily, scaled_daily = [], [], []
    for start, end in zip(rebalance_dates, period_ends):
        months = _month_range(data, start, end)
        used_months[months] = True
        rf_period.append(float(np.prod(1.0 + rf_monthly[months]) - 1.0))
        for role, column in BENCHMARK_COLUMNS.items():
            monthly = data.market[column].to_numpy(dtype=float)[months]
            if np.isnan(monthly).any():
                raise ValueError(f"market_monthly has no {column} for a month of {start.date()} to {end.date()}.")
            benchmarks[role].append(float(np.prod(1.0 + monthly) - 1.0))

        held = by_date.get(start)
        cash = 0.0         # share of the value the liquidity limit leaves in cash (earning rf)
        if liquidity_limit:
            picked.append(0 if held is None else int(held['permno'].nunique()))
            n_capped = n_no_volume = 0
            if held is None:
                cash = 1.0
            else:
                held, n_capped, n_no_volume, cash = cap_positions(
                    held, volumes.get(start, pd.Series(dtype=float)), value, liquidity_limit)
            capped.append(n_capped)
            without_volume.append(n_no_volume)
            cash_shares.append(cash)
        if held is None:
            empty_dates.append(start)
        else:
            bought.append(held)
        if held is None:          # nothing to buy (e.g. a narrow GICS filter): the money earns rf
            gross = rf_period[-1]
            target = end_weights = pd.Series(dtype=float)     # sold into cash, held as cash
            gross_months = rf_monthly[months]
        else:
            permnos = held['permno'].unique()
            monthly, delisted, missing = monthly_growth(data, permnos, start, end, rf_monthly)
            growth = _growth_frame(permnos, monthly, delisted, missing)
            growth_rows.append(growth.assign(date=start))
            g = held['permno'].map(growth.set_index('permno')['growth'])
            by_permno = growth.set_index('permno')
            target = held.groupby('permno')['weight'].sum()   # Mixing sleeves netted: one position per stock
            if cash > 0:      # the liquidity limit's cash: one more holding, growing at rf
                cash_growth = 1.0 + rf_monthly[months]
                gross = float((held['weight'] * g).sum() + cash * np.prod(cash_growth) - 1.0)
                end_weights = drifted_weights(
                    pd.concat([target, pd.Series({CASH_KEY: cash})]),
                    pd.concat([by_permno['growth'], pd.Series({CASH_KEY: float(np.prod(cash_growth))})]),
                    by_permno['delisted']).drop(CASH_KEY, errors='ignore')
                gross_months = portfolio_monthly_returns(np.append(target.reindex(permnos).to_numpy(), cash),
                                                         np.column_stack([monthly, cash_growth]))
            else:
                gross = float((held['weight'] * g).sum() - 1.0)
                end_weights = drifted_weights(target, by_permno['growth'], by_permno['delisted'])
                gross_months = portfolio_monthly_returns(target.reindex(permnos).to_numpy(), monthly)
        if vol_target:
            # The book (the strategy's own portfolio) at k = 1, after its own costs, for comparison
            book_turnover, _ = turnover(target, book_drifted)
            book_returns.append(net_return(gross, cost_fraction(trading_cost_bps, book_turnover)))
            book_drifted = end_weights
            # Scale the book by k, estimated from the bought stocks' daily returns up to start
            book_gross = gross
            vol = None
            if held is None:
                k = 0.0            # nothing to buy: all cash, as without volatility targeting
            else:
                vol = book_vol(data.daily_returns, target.index.to_numpy(), target.to_numpy(), start,
                               vol_target['window_days'], vol_target['estimator'])
                k = exposure(vol_target['target_pct'], vol, vol_target['max_leverage'])
            gross_months, borrow = scaled_monthly_returns(gross_months, rf_monthly[months], k,
                                                          vol_target['borrow_spread_bps'])
            gross = float(np.prod(1.0 + gross_months) - 1.0)
            # The scaled book's weights after drift, as shares of the portfolio's value at end
            end_weights = (end_weights * (k * (1.0 + book_gross) / (1.0 + gross)) if 1.0 + gross > 0
                           else pd.Series(dtype=float))
            days, daily = book_daily_path(data.daily_returns, target.index.to_numpy(), target.to_numpy(), start, end)
            daily_dates.append(days)
            book_daily.append(daily)
            scaled_daily.append(scaled_daily_path(daily, k))
            target = target * k
            vt_vols.append(vol)
            vt_exposures.append(k)
            vt_held.append(held is not None)
            vt_borrow.append(borrow * value)
        period_turnover, traded = turnover(target, drifted)
        cost = cost_fraction(trading_cost_bps, period_turnover)
        # The rebalance's cost is paid in the period's first month
        month_returns.extend([net_return(float(gross_months[0]), cost)] + [float(r) for r in gross_months[1:]])
        month_ends.extend(data.months[months])
        if held is not None:
            traded_rows.append(pd.DataFrame({'date': start, 'permno': target.index,
                                             'traded': traded.reindex(target.index).to_numpy()}))
        drifted = end_weights
        gross_returns.append(gross)
        turnovers.append(period_turnover)
        costs.append(cost)
        period_returns.append(net_return(gross, cost))
        value *= 1.0 + period_returns[-1]

    values = [float(initial_aum)]
    for r in period_returns:
        values.append(values[-1] * (1.0 + r))

    p_ret = np.array(period_returns)
    results = compute_comprehensive_metrics(
        p_ret, np.array(benchmarks['benchmark']), np.array(benchmarks['growth']),
        np.array(benchmarks['value']), np.array(rf_period), values, 0, len(p_ret),
        periods_per_year=periods_per_year)

    labels = [d.strftime('%Y-%m-%d') for d in dates]
    for i, comparison in enumerate(results['yearly_comparisons']):
        comparison.update(year=period_ends[i].year, period_start=labels[i], period_end=labels[i + 1])
    growth = (pd.concat(growth_rows, ignore_index=True) if growth_rows      # typed, so an all-cash run merges
              else pd.DataFrame({'date': pd.Series(dtype='datetime64[ns]'),
                                 'permno': pd.Series(dtype=positions['permno'].dtype),
                                 'growth': pd.Series(dtype=float), 'delisted': pd.Series(dtype=bool),
                                 'missing_return_months': pd.Series(dtype=np.int64)}))
    results.update(
        data_mode='wrds',
        frequency=frequency,
        periods_per_year=periods_per_year,
        years=labels,                       # start of the first period, then each period's end
        rebalance_dates=labels[:-1],
        period_end_dates=labels[1:],
        cagr=(values[-1] / values[0]) ** (periods_per_year / len(p_ret)) - 1.0,
        rf_returns=(np.array(rf_period) * 100).tolist(),
        benchmark_labels=dict(BENCHMARK_LABELS),
        risk_free_rate_source=RISK_FREE_SOURCE,
        rf_filled_months=[m.strftime('%Y-%m') for m in data.months[rf_filled & used_months]],
        factor_combination=factor_combination,
        total_delisted_positions=int(growth['delisted'].sum()),
        missing_return_stock_months=int(growth['missing_return_months'].sum()),
        empty_rebalance_dates=[d.strftime('%Y-%m-%d') for d in empty_dates],
        monthly_dates=[d.strftime('%Y-%m-%d') for d in month_ends],
        monthly_returns=(np.array(month_returns) * 100).tolist(),
    )
    if liquidity_limit:      # only with a limit, so results without one are as before
        results['liquidity_limit'] = liquidity_summary(liquidity_limit, labels[:-1], picked, capped,
                                                       without_volume, cash_shares)
        positions = (pd.concat(bought, ignore_index=True) if bought
                     else positions.iloc[0:0])
    exposures = None     # holdings get an 'exposure' column only with volatility targeting
    if vol_target:
        book_values = [float(initial_aum)]
        for r in book_returns:
            book_values.append(book_values[-1] * (1.0 + r))
        book = compute_comprehensive_metrics(
            np.array(book_returns), np.array(benchmarks['benchmark']), np.array(benchmarks['growth']),
            np.array(benchmarks['value']), np.array(rf_period), book_values, 0, len(book_returns),
            periods_per_year=periods_per_year)
        unscaled = {'final_value': book_values[-1], 'portfolio_values': book_values,
                    'period_returns': (np.array(book_returns) * 100).tolist(),
                    'cagr': (book_values[-1] / book_values[0]) ** (periods_per_year / len(book_returns)) - 1.0,
                    'vol': book['vol_raw_portfolio'], 'sharpe': book['sharpe_portfolio'],
                    'max_drawdown': book['max_drawdown_portfolio']}
        results['vol_target'] = vol_target_summary(
            vol_target, labels[:-1], vt_vols, vt_exposures, vt_held, vt_borrow,
            pd.DatetimeIndex(np.concatenate([d.to_numpy() for d in daily_dates])),
            np.concatenate(scaled_daily), np.concatenate(book_daily), month_ends, unscaled)
        exposures = vt_exposures
    traded = None     # holdings get a 'traded' column only with trading costs
    if trading_cost_bps > 0:
        results.update(cost_results(trading_cost_bps, gross_returns, turnovers, values, periods_per_year))
        traded = pd.concat(traded_rows, ignore_index=True) if traded_rows else None
    # Positions are bought with what is left after paying the rebalance's cost
    invested = [v * (1.0 - c) for v, c in zip(values, costs)] + values[len(costs):]
    holdings = _holdings_table(positions, growth, panel, invested, rebalance_dates, factors,
                               factor_combination, factor_labels, traded, with_volume=bool(liquidity_limit),
                               exposures=exposures)
    return results, holdings


def _holdings_table(positions: pd.DataFrame, growth: pd.DataFrame, panel: pd.DataFrame,
                    values: List[float], rebalance_dates: List[pd.Timestamp], factors: List[str],
                    factor_combination: str, factor_labels: Dict[str, str],
                    traded: Optional[pd.DataFrame] = None, with_volume: bool = False,
                    exposures: Optional[List[float]] = None) -> pd.DataFrame:
    """
    One row per stock held per rebalance date, merged over Mixing sleeves the way
    Legacy's holdings table merges them: weights summed, rank and score from the sleeve
    where it ranked best, picked_by listing every sleeve that bought it. Rank weighted runs
    also have weight_rank (from that sleeve) before 'weight'; rank weighted Mixing runs with
    factors also have sleeve_weight_<i> after 'weight', the part of the weight that factor i's
    sleeve gave the stock (they add up to 'weight').

    values are the money invested at each rebalance date (after its trading cost).
    traded (date, permno, traded: |target - drifted weight|), given for runs with
    trading costs, adds a 'traded' column after 'weight'. with_volume (runs with a
    liquidity limit) adds 'dollar_volume' (the stock's average daily dollar volume at
    the rebalance date) and 'volume_share' (dollar_value / dollar_volume) after
    'dollar_value'. exposures (runs with volatility targeting: each rebalance's k) adds an
    'exposure' column after 'weight'; 'weight' stays the stock's share of the book, and
    dollar_value, shares and contribution are those of the scaled book (k x weight).

    Weights, returns and contributions are decimals (Legacy's table shows percent).
    """
    best = positions.sort_values(['date', 'permno', 'rank', 'sleeve']).drop_duplicates(['date', 'permno'])
    with_weight_rank = 'weight_rank' in positions.columns
    table = best[['date', 'permno', 'rank', 'score'] + (['weight_rank'] if with_weight_rank else [])].merge(
        positions.groupby(['date', 'permno'], as_index=False)['weight'].sum(), on=['date', 'permno'])
    if factor_combination == 'mixing':
        # Each stock's sleeves as a bitmask (a sleeve buys a stock at most once; at most 40
        # factors exist, so it fits an int64), then one label per distinct mask
        # A run without factors (Top 100%) has one sleeve, holding the whole filter
        names = [factor_labels.get(f, f) for f in factors] or [WHOLE_FILTER_LABEL]
        masks = positions.assign(mask=np.left_shift(1, positions['sleeve'].to_numpy(dtype=np.int64)))
        picked = masks.groupby(['date', 'permno'], as_index=False)['mask'].sum()
        labels = {m: ', '.join(n for i, n in enumerate(names) if m >> i & 1) for m in picked['mask'].unique()}
        picked['picked_by'] = picked.pop('mask').map(labels)
        table = table.merge(picked, on=['date', 'permno'])
    sleeve_columns = [f'sleeve_weight_{i}' for i in range(len(factors))]
    with_sleeve_weights = with_weight_rank and factor_combination == 'mixing' and bool(factors)
    if with_sleeve_weights:
        # Rank weighted Mixing: the part of each stock's weight that each factor's sleeve gave it
        # (0 where that factor did not pick it); they add up to 'weight'
        sleeves = positions.pivot_table(index=['date', 'permno'], columns='sleeve', values='weight',
                                        aggfunc='sum', fill_value=0.0)
        sleeves = sleeves.reindex(columns=range(len(factors)), fill_value=0.0)
        sleeves.columns = sleeve_columns
        table = table.merge(sleeves.reset_index(), on=['date', 'permno'])
    attributes = panel[['date', 'permno', 'ticker', 'security_name', 'sector_name', 'prc']
                       + list(HOLDINGS_GICS_COLUMNS) + ([LIQUIDITY_COLUMN] if with_volume else [])
                       + list(dict.fromkeys(factors))]
    table = table.merge(attributes, on=['date', 'permno'], how='left').merge(growth, on=['date', 'permno'], how='left')
    if traded is not None:
        table = table.merge(traded.astype({'permno': table['permno'].dtype}), on=['date', 'permno'], how='left')
    with_traded = traded is not None

    start_value = pd.Series(values[:-1], index=rebalance_dates)
    scale = 1.0
    if exposures is not None:
        table['exposure'] = table['date'].map(pd.Series(exposures, index=rebalance_dates))
        scale = table['exposure']
    table['dollar_value'] = table['weight'] * scale * table['date'].map(start_value)
    table['shares'] = table['dollar_value'] / table['prc']
    if with_volume:
        table['dollar_volume'] = table[LIQUIDITY_COLUMN]
        table['volume_share'] = table['dollar_value'] / table['dollar_volume']
    table['period_return'] = table['growth'] - 1.0
    table['contribution'] = table['weight'] * scale * table['period_return']
    table = table.rename(columns={'date': 'rebalance_date', 'security_name': 'name', 'sector_name': 'sector',
                                  'prc': 'buy_price', **HOLDINGS_GICS_COLUMNS})
    table['_order'] = -table['score'].round(10)
    table = table.sort_values(['rebalance_date', 'rank', '_order', 'permno']).drop(columns=['_order', 'growth'])
    gics = list(HOLDINGS_GICS_COLUMNS.values())
    columns = (['rebalance_date', 'rank', 'permno', 'ticker', 'name', 'sector'] + gics
               + (['picked_by'] if factor_combination == 'mixing' else []) + ['score']
               + list(dict.fromkeys(factors))
               + (['weight_rank'] if with_weight_rank else []) + ['weight']
               + (['exposure'] if exposures is not None else [])
               + (sleeve_columns if with_sleeve_weights else []) + (['traded'] if with_traded else [])
               + ['shares', 'buy_price', 'dollar_value']
               + (['dollar_volume', 'volume_share'] if with_volume else [])
               + ['period_return', 'contribution', 'delisted', 'missing_return_months'])
    for col in ['ticker', 'name', 'sector'] + gics:     # only the values still used
        table[col] = table[col].cat.remove_unused_categories()
    return table[columns].reset_index(drop=True)


def run_wrds_backtest(data: WrdsData, factors: List[str], factor_directions: Dict[str, str],
                      frequency: str, start_year: int, end_year: int, initial_aum: float,
                      top_pct: Optional[float] = None, use_market_cap_weight: bool = False,
                      factor_combination: str = 'mixing', restrict_fossil_fuels: bool = False,
                      selected_sectors: Optional[Iterable[str]] = None,
                      factor_labels: Optional[Dict[str, str]] = None,
                      first_month: str = FIRST_MONTH,
                      last_month: str = LAST_MONTH,
                      trading_cost_bps: float = 0.0,
                      gics_filter: Optional[Dict[str, Any]] = None,
                      top_n: Optional[int] = None,
                      liquidity_limit: Optional[float] = None,
                      use_rank_weight: bool = False,
                      vol_target: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Backtests factor portfolios on the WRDS data, rebalanced at the frequency's month
    ends over the calendar years start_year to end_year (src/wrds_calendar.py).

    Args:
        factors: allowlisted panel columns (src/wrds_factors.WRDS_FACTOR_COLUMNS); none
            only at top_pct 100.
        factor_directions: column -> 'top' (higher is better) or 'bottom'.
        frequency: 'semiannual', 'quarterly' or 'monthly'.
        top_pct, top_n: how many stocks each selection holds, the top top_pct% or the top
            top_n (one or neither, see hold_rule; neither is the top 10%).
        use_market_cap_weight, use_rank_weight: weight the stocks picked by market cap or
            by rank (at most one; neither is equal weight). Rank weight needs a factor.
        factor_labels: column -> display name, for picked_by in the holdings.
        first_month: the data's first month, 'YYYY-MM' (tests use shorter data).
        last_month: the data's last month with returns, 'YYYY-MM'.
        trading_cost_bps: cost of every buy and sell in basis points (0 to 500), charged on
            each rebalance's turnover (see src/trading_costs.py). Metrics use the returns
            after costs.
        gics_filter: {'level', 'codes'} (src/wrds_gics.py), or None. selected_sectors (GICS
            sector names, from older jobs) is the same as a sector-level gics_filter; a run
            takes one or the other.
        liquidity_limit: the most a position may be, in percent of the stock's average
            daily dollar volume (one of src/wrds_liquidity.LIQUIDITY_LIMITS), or None for no
            limit. See src/wrds_liquidity.py.
        vol_target: volatility targeting's settings (src/wrds_vol_target.job_vol_target), or
            None for none. It needs data.daily_returns and no liquidity limit.

    Returns:
        (results, holdings). results has the keys of compute_comprehensive_metrics, with
        per-period returns (in percent, under the Legacy key names such as yearly_returns),
        metrics annualized by frequency, 'years' as the period boundary dates, plus
        rebalance_dates, period_end_dates, cagr, benchmark_labels, rf_returns,
        rf_filled_months, total_delisted_positions, missing_return_stock_months,
        empty_rebalance_dates, monthly_dates (every month end of the holding periods) and
        monthly_returns (each month's return after costs, in percent; a period's months
        compound to its return), and above 0 bps the fields of
        src/trading_costs.cost_results. holdings is one row per stock held per rebalance
        date (see _holdings_table), with a 'traded' column above 0 bps. At 0 bps both are
        exactly what they are without trading costs. With a liquidity limit, results has
        'liquidity_limit' (src/wrds_liquidity.liquidity_summary) and the holdings have
        'dollar_volume' and 'volume_share'; without one both are as before. With volatility
        targeting, every return, value and metric is the scaled portfolio's, results has
        'vol_target' (src/wrds_vol_target.vol_target_summary) and the holdings have 'exposure';
        without it both are as before.
    """
    months = period_boundaries(frequency, start_year, end_year, first_month, last_month)
    dates = [data.month_date(m) for m in months]
    return run_periods(data, dates, factors, factor_directions, initial_aum, PERIODS_PER_YEAR[frequency],
                       frequency=frequency, top_pct=top_pct, use_market_cap_weight=use_market_cap_weight,
                       factor_combination=factor_combination, restrict_fossil_fuels=restrict_fossil_fuels,
                       selected_sectors=selected_sectors, factor_labels=factor_labels,
                       trading_cost_bps=trading_cost_bps, gics_filter=gics_filter, top_n=top_n,
                       liquidity_limit=liquidity_limit, use_rank_weight=use_rank_weight,
                       vol_target=vol_target)
