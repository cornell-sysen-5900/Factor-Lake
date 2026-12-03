"""
PROJECT: Factor-Lake Portfolio Analysis
MODULE: src/wrds_vol_target.py
PURPOSE: Volatility targeting of a WRDS backtest: the daily returns it estimates volatility from.
VERSION: 0.1.0

Volatility targeting scales a strategy's whole stock book by one exposure k, set at each
rebalance from the book's estimated volatility (see the plan on the Trello card "add vol
targeting to the app"). The estimate needs each held stock's daily returns before the
rebalance date. They come from the WRDS folder's daily prices (prices_daily/year=YYYY/,
pipeline/DATA_DICTIONARY.md), reduced by read_daily_returns to (date, permno, ret) from
DAILY_RETURNS_START on, and published as the folder's returns_daily.parquet by
scripts/build_daily_returns.py, so the Lambda reads one small file instead of every year.

CRSP's delisting row (a day after the stock's last trade, with no price) keeps its
delisting return. A day without a return has no row: a missing return is never 0.
"""

import io
from typing import Callable, Iterable

import pandas as pd

from .wrds_calendar import FIRST_MONTH
from .wrds_liquidity import DAILY_DIR

# The longest estimation window, in trading days (about a year)
MAX_WINDOW_DAYS = 252
# The first day kept: 13 months before the panel's first month, so the first rebalance
# has a full MAX_WINDOW_DAYS window behind it
DAILY_RETURNS_START = (pd.Period(FIRST_MONTH, 'M') - 13).start_time
DAILY_RETURN_COLUMNS = ('date', 'permno', 'ret')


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
