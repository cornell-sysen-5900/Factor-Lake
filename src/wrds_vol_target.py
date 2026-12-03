"""
PROJECT: Factor-Lake Portfolio Analysis
MODULE: src/wrds_vol_target.py
PURPOSE: Volatility targeting of a WRDS backtest: its settings, the volatility estimate, the
         exposure, and the scaled returns.
VERSION: 1.0.0

Volatility targeting scales the strategy's whole stock book by one exposure k, set at each
rebalance (the run's rebalancing frequency) and held until the next one. The stocks and
their weights are the strategy's, unchanged. At a rebalance date t:

1. Estimate: the book's annualized volatility from the daily returns of the stocks just
   bought, over the last window_days trading days up to and including t. With book weights
   w, the book's daily return on day d is p_d = sum(w_i r_i,d), and the estimate is
   std(p) x sqrt(252) (sample, ddof=1), which is exactly sqrt(w' S w x 252) with S the
   sample covariance of the window, or the RiskMetrics EWMA of p (lambda 0.94, mean 0).
   Missing returns are not 0: each day uses the stocks with a return that day, their
   weights scaled up to the book's (so a stock without one moves like the others). A stock
   with returns on less than MIN_COVERAGE of the window is left out the same way, a day on
   which the stocks with a return hold less than MIN_DAY_WEIGHT of the book is skipped, and
   with fewer than MIN_DAYS days there is no estimate: the exposure is then 1 (fallback).
2. Exposure: k = min(target / estimate, max_leverage). The rest of the money, 1 - k, is
   cash earning the risk-free rate rf, or with k above 1 a loan costing rf plus
   borrow_spread_bps a year (spread / 12 a month). Both stay fixed in dollars until the
   next rebalance, so the portfolio is worth k x book + (1 - k) x cash at each month end.
3. Trading costs: the scaled book's turnover, sum |k x target weight - drifted weight|,
   charged at the rebalance as before (src/trading_costs.py).

The estimate only uses returns known at t's close, where the engine trades (it already
picks the stocks with the panel at t): the exposure never sees a return after t.

The daily returns come from the WRDS folder's daily prices (prices_daily/year=YYYY/,
pipeline/DATA_DICTIONARY.md), reduced by read_daily_returns to (date, permno, ret) from
DAILY_RETURNS_START on, and published as the folder's returns_daily.parquet by
scripts/build_daily_returns.py, so the Lambda reads one small file instead of every year.
CRSP's delisting row (a day after the stock's last trade, with no price) keeps its
delisting return. A day without a return has no row.

The results' vol_target block (vol_target_summary) also has a daily diagnostic path: the
book's buy-and-hold daily returns and the scaled portfolio's (cash counted at 0% a day,
which moves volatility by far less than 0.1 point), for the realized volatility shown
against the target. The returns, metrics and portfolio values come from the monthly
returns as in every run; the daily path is only for this comparison.
"""

import io
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .wrds_calendar import FIRST_MONTH
from .wrds_liquidity import DAILY_DIR

# Trading days a year: annualizes daily volatility
TRADING_DAYS = 252
# The longest estimation window, in trading days (about a year)
MAX_WINDOW_DAYS = TRADING_DAYS
# The first day kept: 13 months before the panel's first month, so the first rebalance
# has a full MAX_WINDOW_DAYS window behind it
DAILY_RETURNS_START = (pd.Period(FIRST_MONTH, 'M') - 13).start_time
DAILY_RETURN_COLUMNS = ('date', 'permno', 'ret')

# The settings (a job's vol_target), their choices and defaults
VOL_TARGET_FIELDS = ('target_pct', 'window_days', 'estimator', 'max_leverage', 'borrow_spread_bps')
MIN_TARGET_PCT, MAX_TARGET_PCT = 1.0, 100.0
WINDOW_DAYS = (21, 63, 100, 126, 252)
ESTIMATORS = ('sample', 'ewma')
MAX_LEVERAGES = (1.0, 1.5, 2.0)
MAX_BORROW_SPREAD_BPS = 1000.0
DEFAULT_VOL_TARGET = {'target_pct': 15.0, 'window_days': 63, 'estimator': 'sample', 'max_leverage': 2.0,
                      'borrow_spread_bps': 50.0}
# RiskMetrics decay of the EWMA estimate (daily)
EWMA_LAMBDA = 0.94
# Missing returns (see the module docstring)
MIN_COVERAGE = 0.5
MIN_DAY_WEIGHT = 0.5
MIN_DAYS = 20
# Trading days of the realized volatility shown against the target (about 3 months)
REALIZED_WINDOW = 63

NO_DAILY_RETURNS_MESSAGE = ("The daily returns (the WRDS folder's returns_daily.parquet) are not loaded, so "
                            "volatility targeting cannot run. Turn Volatility Targeting off.")


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def job_vol_target(value: Any) -> Optional[Dict[str, Any]]:
    """
    A job's or settings' volatility targeting, normalized (floats, an int window) so equal
    settings hash the same; None when it is off (None). Raises ValueError with a readable
    message for anything else than a dict with exactly VOL_TARGET_FIELDS and valid values.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("vol_target must be an object with " + ', '.join(VOL_TARGET_FIELDS) + ".")
    if missing := [k for k in VOL_TARGET_FIELDS if k not in value]:
        raise ValueError(f"vol_target is missing {missing}.")
    if unknown := [k for k in value if k not in VOL_TARGET_FIELDS]:
        raise ValueError(f"vol_target has unknown fields {unknown}.")
    target, window, estimator = value['target_pct'], value['window_days'], value['estimator']
    leverage, spread = value['max_leverage'], value['borrow_spread_bps']
    if not _number(target) or not MIN_TARGET_PCT <= target <= MAX_TARGET_PCT:
        raise ValueError(f"The target volatility must be from {MIN_TARGET_PCT:g}% to {MAX_TARGET_PCT:g}% a year, "
                         f"not {target!r}.")
    if not _number(window) or float(window) not in WINDOW_DAYS:
        raise ValueError(f"The estimation window must be one of {list(WINDOW_DAYS)} trading days, not {window!r}.")
    if estimator not in ESTIMATORS:
        raise ValueError(f"The estimator must be one of {list(ESTIMATORS)}, not {estimator!r}.")
    if not _number(leverage) or float(leverage) not in MAX_LEVERAGES:
        raise ValueError(f"The leverage cap must be one of {list(MAX_LEVERAGES)}, not {leverage!r}.")
    if not _number(spread) or not 0 <= spread <= MAX_BORROW_SPREAD_BPS:
        raise ValueError(f"The borrowing spread must be from 0 to {MAX_BORROW_SPREAD_BPS:g} bps a year, "
                         f"not {spread!r}.")
    return {'target_pct': float(target), 'window_days': int(window), 'estimator': estimator,
            'max_leverage': float(leverage), 'borrow_spread_bps': float(spread)}


def describe_vol_target(value: Any) -> str:
    """'Off', or e.g. '15% (63-day sample, max 2.0x)'."""
    vt = job_vol_target(value)
    if vt is None:
        return 'Off'
    estimator = 'EWMA' if vt['estimator'] == 'ewma' else 'sample'
    return (f"{vt['target_pct']:g}% ({vt['window_days']}-day {estimator}, "
            f"max {vt['max_leverage']:.1f}x)")


# ---------------------------------------------------------------------------
# Daily returns
# ---------------------------------------------------------------------------

def read_daily_returns(read_bytes: Callable[[str], bytes], years: Iterable[int],
                       start: pd.Timestamp = DAILY_RETURNS_START) -> pd.DataFrame:
    """
    (date, permno, ret) of every stock and trading day from start on, with a return:
    ret is the decimal daily return (float32; on a delisting row, the delisting return).
    read_bytes(filename) reads one file of the WRDS folder; the years are read one at a
    time and only these columns are decoded. Sorted by permno, then date.

    Raises ValueError when a stock has two rows on one date (the daily files have none).
    """
    start = pd.Timestamp(start)
    frames = []
    for year in sorted(int(y) for y in years):
        if year < start.year:
            continue
        px = pd.read_parquet(io.BytesIO(read_bytes(f'{DAILY_DIR}/year={year}/data.parquet')),
                             columns=list(DAILY_RETURN_COLUMNS))
        dates = pd.to_datetime(px['date']).astype('datetime64[ns]')
        keep = ((dates >= start) & px['ret'].notna()).to_numpy()
        frames.append(pd.DataFrame({'date': dates.to_numpy()[keep],
                                    'permno': px['permno'].to_numpy()[keep].astype('int32'),
                                    'ret': px['ret'].to_numpy()[keep].astype('float32')}))
        del px
    if not frames:
        return pd.DataFrame({'date': pd.Series(dtype='datetime64[ns]'), 'permno': pd.Series(dtype='int32'),
                             'ret': pd.Series(dtype='float32')})
    table = pd.concat(frames, ignore_index=True)
    if (duplicated := table.duplicated(['permno', 'date'])).any():
        first = table[duplicated].iloc[0]
        raise ValueError(f"The daily prices have {int(duplicated.sum())} repeated stock/date rows "
                         f"(e.g. permno {first['permno']} on {first['date'].date()}).")
    return table.sort_values(['permno', 'date'], ignore_index=True)


@dataclass
class DailyReturns:
    """
    Every stock's daily returns as a days x permnos matrix (float32, NaN where a stock has
    no return that day): rows are the trading days, sorted; columns the permnos, sorted.
    """
    dates: pd.DatetimeIndex
    permnos: pd.Index
    returns: np.ndarray

    @classmethod
    def build(cls, table: pd.DataFrame) -> 'DailyReturns':
        """From (date, permno, ret) rows, as read_daily_returns gives them."""
        dates = pd.DatetimeIndex(np.sort(pd.to_datetime(table['date']).unique()))
        permnos = pd.Index(np.sort(table['permno'].unique()))
        returns = np.full((len(dates), len(permnos)), np.nan, dtype=np.float32)
        returns[dates.get_indexer(pd.to_datetime(table['date'])), permnos.get_indexer(table['permno'])] = \
            table['ret'].to_numpy(dtype=np.float32)
        return cls(dates=dates, permnos=permnos, returns=returns)

    def columns(self, permnos: np.ndarray) -> np.ndarray:
        """Each permno's column, -1 for a stock without daily returns."""
        return self.permnos.get_indexer(permnos)

    def window(self, date: pd.Timestamp, n: int) -> slice:
        """The rows of the last n trading days up to and including date (fewer at the data's start)."""
        end = int(self.dates.searchsorted(pd.Timestamp(date), side='right'))
        return slice(max(0, end - n), end)

    def between(self, start: pd.Timestamp, end: pd.Timestamp) -> slice:
        """The rows of the trading days in (start, end]."""
        return slice(int(self.dates.searchsorted(pd.Timestamp(start), side='right')),
                     int(self.dates.searchsorted(pd.Timestamp(end), side='right')))

    def block(self, rows: slice, cols: np.ndarray) -> np.ndarray:
        """Returns of those rows and columns as float64; a column of -1 (no daily returns) is all NaN."""
        block = np.full((rows.stop - rows.start, len(cols)), np.nan)
        known = cols >= 0
        block[:, known] = self.returns[rows][:, cols[known]]
        return block


# ---------------------------------------------------------------------------
# Estimate and exposure
# ---------------------------------------------------------------------------

def book_daily_window(daily: DailyReturns, permnos: np.ndarray, weights: np.ndarray, date: pd.Timestamp,
                      window_days: int) -> np.ndarray:
    """
    The book's daily returns p_d over the last window_days trading days up to and including
    date, with missing returns handled as the module docstring says. Skipped days are left
    out, so the result can be shorter than the window (or empty).
    """
    weights = np.asarray(weights, dtype=float)
    total = float(weights.sum())
    if not total > 0:
        return np.array([])
    r = daily.block(daily.window(date, window_days), daily.columns(np.asarray(permnos)))
    covered = np.isfinite(r).sum(axis=0) >= MIN_COVERAGE * window_days
    have = np.isfinite(r) & covered
    day_weight = have.astype(float) @ weights
    sums = np.where(have, r, 0.0) @ weights
    usable = day_weight >= MIN_DAY_WEIGHT * total
    return sums[usable] / day_weight[usable] * total


def estimate_vol(returns: np.ndarray, estimator: str) -> Optional[float]:
    """Annualized volatility of daily returns (sample std, ddof 1; or EWMA); None with fewer than MIN_DAYS."""
    returns = np.asarray(returns, dtype=float)
    if len(returns) < MIN_DAYS:
        return None
    if estimator == 'ewma':
        decay = EWMA_LAMBDA ** np.arange(len(returns) - 1, -1, -1)     # the latest day weighs most
        variance = float((decay * returns ** 2).sum() / decay.sum())
    else:
        variance = float(np.var(returns, ddof=1))
    return math.sqrt(variance * TRADING_DAYS)


def book_vol(daily: DailyReturns, permnos: np.ndarray, weights: np.ndarray, date: pd.Timestamp,
             window_days: int, estimator: str = 'sample') -> Optional[float]:
    """The book's estimated annualized volatility at date (decimal), or None (too little data)."""
    return estimate_vol(book_daily_window(daily, permnos, weights, date, window_days), estimator)


def exposure(target_pct: float, vol: Optional[float], max_leverage: float) -> float:
    """k = min(target / vol, max_leverage); 1 without an estimate (or a volatility of 0)."""
    if vol is None or not vol > 0:
        return 1.0
    return min(target_pct / 100.0 / vol, max_leverage)


# ---------------------------------------------------------------------------
# Scaled returns
# ---------------------------------------------------------------------------

def carry_rates(rf_months: np.ndarray, k: float, borrow_spread_bps: float) -> np.ndarray:
    """Each month's rate on the money outside the book: rf for cash (k <= 1), rf + spread / 12 for a loan."""
    rf_months = np.asarray(rf_months, dtype=float)
    return rf_months + (borrow_spread_bps / 10_000.0 / 12.0 if k > 1.0 else 0.0)


def scaled_monthly_returns(book_months: np.ndarray, rf_months: np.ndarray, k: float,
                           borrow_spread_bps: float) -> Tuple[np.ndarray, float]:
    """
    The portfolio's monthly returns over one holding period with exposure k, before costs:
    worth k x book + (1 - k) x cash at each month end (the cash, or the loan, fixed in dollars
    at the start), starting at 1. Once the value reaches 0 (a loan larger than the book) it
    stays 0. Also returns the period's borrowing cost above rf, as a fraction of the start value.
    """
    book_months = np.asarray(book_months, dtype=float)
    rf_months = np.asarray(rf_months, dtype=float)
    book = np.cumprod(1.0 + book_months)
    cash = np.cumprod(1.0 + carry_rates(rf_months, k, borrow_spread_bps))
    value = np.concatenate(([1.0], np.maximum(k * book + (1.0 - k) * cash, 0.0)))
    if value[1:].min(initial=1.0) <= 0:          # after a wipe-out the value stays 0
        value[int(np.argmax(value <= 0)):] = 0.0
    previous = value[:-1]
    months = np.divide(value[1:], previous, out=np.zeros_like(previous), where=previous != 0) - \
        (previous != 0).astype(float)
    borrow = (k - 1.0) * (float(cash[-1]) - float(np.prod(1.0 + rf_months))) if k > 1.0 and len(cash) else 0.0
    return months, borrow


def book_daily_path(daily: DailyReturns, permnos: np.ndarray, weights: np.ndarray, start: pd.Timestamp,
                    end: pd.Timestamp) -> Tuple[pd.DatetimeIndex, np.ndarray]:
    """
    The buy-and-hold book's daily returns over (start, end], for the diagnostic path: each
    stock's daily growth compounded from start (a day without a return counts as 0%, so a
    delisted stock's money stays flat). Weights may sum to less than 1; the rest is cash at 0%.
    """
    rows = daily.between(start, end)
    dates = daily.dates[rows]
    weights = np.asarray(weights, dtype=float)
    if not len(dates):
        return dates, np.array([])
    r = np.nan_to_num(daily.block(rows, daily.columns(np.asarray(permnos))))
    value = np.concatenate(([1.0], weights @ np.cumprod(1.0 + r, axis=0).T + (1.0 - weights.sum())))
    previous = value[:-1]
    return dates, np.divide(value[1:], previous, out=np.ones_like(previous), where=previous != 0) - 1.0


def scaled_daily_path(book_daily: np.ndarray, k: float) -> np.ndarray:
    """The scaled portfolio's daily returns for a book's daily returns: k x book + (1 - k) x cash at 0%."""
    book = np.cumprod(1.0 + np.asarray(book_daily, dtype=float))
    value = np.concatenate(([1.0], np.maximum(k * book + (1.0 - k), 0.0)))
    previous = value[:-1]
    return np.divide(value[1:], previous, out=np.zeros_like(previous), where=previous != 0) - \
        (previous != 0).astype(float)


def realized_vol(returns: np.ndarray) -> Optional[float]:
    """Annualized volatility of daily returns (ddof 1), None with fewer than 2."""
    returns = np.asarray(returns, dtype=float)
    return float(np.std(returns, ddof=1) * math.sqrt(TRADING_DAYS)) if len(returns) > 1 else None


def trailing_realized_vol(dates: pd.DatetimeIndex, returns: np.ndarray, at: Sequence[pd.Timestamp],
                          window: int = REALIZED_WINDOW) -> List[Optional[float]]:
    """At each date of at, the realized volatility of the last window daily returns up to it (None until full)."""
    returns = np.asarray(returns, dtype=float)
    out = []
    for date in at:
        end = int(dates.searchsorted(pd.Timestamp(date), side='right'))
        out.append(realized_vol(returns[end - window:end]) if end >= window else None)
    return out


def yearly_realized_vol(dates: pd.DatetimeIndex, scaled: np.ndarray, book: np.ndarray) -> List[Dict[str, Any]]:
    """Each calendar year's realized volatility of the scaled portfolio and of the book (decimals)."""
    years = pd.Series(dates.year)
    rows = []
    for year, idx in years.groupby(years).groups.items():
        idx = np.asarray(idx)
        rows.append({'year': int(year), 'days': int(len(idx)), 'realized_vol': realized_vol(scaled[idx]),
                     'unscaled_realized_vol': realized_vol(book[idx])})
    return rows


def _none_if_nan(value: Optional[float]) -> Optional[float]:
    return None if value is None or not math.isfinite(value) else float(value)


def vol_target_summary(settings: Dict[str, Any], rebalance_dates: List[str], vols: List[Optional[float]],
                       exposures: List[float], held: List[bool], borrow_dollars: List[float],
                       daily_dates: pd.DatetimeIndex, scaled_daily: np.ndarray, book_daily: np.ndarray,
                       month_ends: Sequence[pd.Timestamp], unscaled: Dict[str, Any]) -> Dict[str, Any]:
    """
    The results' vol_target block. Volatilities are decimals a year, like the results'
    vol_raw_portfolio; exposures are multiples of the portfolio's value.

    Per rebalance: est_vol (None without an estimate or with nothing held), exposure, at_cap.
    Then avg/min/max_exposure and periods_at_cap over the rebalances that held stocks,
    fallback_dates (held stocks but had no estimate: exposure 1), borrow_cost_total ($ above rf),
    realized_vol and unscaled_realized_vol over the whole daily path, monthly_dates with
    realized_vol_3m and unscaled_realized_vol_3m (the last REALIZED_WINDOW trading days),
    yearly_realized_vol, and unscaled: the same strategy without volatility targeting.
    """
    invested = [k for k, h in zip(exposures, held) if h]
    cap = settings['max_leverage']
    return {
        **settings,
        'rebalance_dates': list(rebalance_dates),
        'est_vol': [_none_if_nan(v) if h else None for v, h in zip(vols, held)],
        'exposure': [float(k) for k in exposures],
        'at_cap': [bool(h and k >= cap - 1e-12) for k, h in zip(exposures, held)],
        'avg_exposure': float(np.mean(invested)) if invested else 0.0,
        'min_exposure': float(min(invested)) if invested else 0.0,
        'max_exposure': float(max(invested)) if invested else 0.0,
        'periods_at_cap': int(sum(h and k >= cap - 1e-12 for k, h in zip(exposures, held))),
        'fallback_dates': [d for d, v, h in zip(rebalance_dates, vols, held) if h and v is None],
        'borrow_cost_total': float(sum(borrow_dollars)),
        'realized_vol': realized_vol(scaled_daily),
        'unscaled_realized_vol': realized_vol(book_daily),
        'monthly_dates': [pd.Timestamp(d).strftime('%Y-%m-%d') for d in month_ends],
        'realized_vol_3m': trailing_realized_vol(daily_dates, scaled_daily, month_ends),
        'unscaled_realized_vol_3m': trailing_realized_vol(daily_dates, book_daily, month_ends),
        'yearly_realized_vol': yearly_realized_vol(daily_dates, scaled_daily, book_daily),
        'unscaled': unscaled,
    }
