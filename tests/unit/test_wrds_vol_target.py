"""
Tests of volatility targeting's daily returns: src/wrds_vol_target.read_daily_returns and
scripts/build_daily_returns.py, which publishes them as the WRDS folder's returns_daily.parquet.
"""

import io

import numpy as np
import pandas as pd
import pytest

import scripts.build_daily_returns as build_script
from src.wrds_data import DEFAULT_WRDS_DIR, RETURNS_DAILY_FILE
from src.wrds_vol_target import DAILY_RETURNS_START, MAX_WINDOW_DAYS, read_daily_returns
from tests.unit.test_wrds_liquidity import daily_files, daily_prices
from tests.unit.test_wrds_service import PREFIX
from tests.unit.wrds_fixtures import RangeS3, put_wrds_files, synthetic_frames

RETURNS_KEY = f'{PREFIX}/{DEFAULT_WRDS_DIR}/{RETURNS_DAILY_FILE}'


def daily_with_returns(permnos, first='2009-06-01', last='2013-03-31', seed=1):
    """daily_prices with random returns, some missing, and a delisting row (no price) after one stock's last day."""
    px = daily_prices(permnos, first, last, seed=seed, gap=True)
    rng = np.random.default_rng(seed)
    px['ret'] = rng.normal(0.0, 0.02, len(px))
    px.loc[rng.random(len(px)) < 0.03, 'ret'] = np.nan
    px['is_delisting_row'] = False
    last_row = px[px['permno'] == permnos[-1]].iloc[-1]
    delisting = last_row.copy()
    delisting['date'] = last_row['date'] + pd.offsets.BDay(1)
    delisting[['prc', 'vol', 'ret', 'is_delisting_row']] = [np.nan, np.nan, -0.3, True]
    px = pd.concat([px, delisting.to_frame().T.astype(px.dtypes.to_dict())], ignore_index=True)
    return px.sort_values(['permno', 'date'], ignore_index=True)


def reader(files):
    return lambda filename: files[filename]


# ---------------------------------------------------------------------------
# read_daily_returns
# ---------------------------------------------------------------------------

def test_every_return_from_the_start_is_kept_and_nothing_else():
    px = daily_with_returns([11, 12, 13])
    start = pd.Timestamp('2010-03-01')
    table = read_daily_returns(reader(daily_files(px)), range(2009, 2014), start=start)
    want = px[(px['date'] >= start) & px['ret'].notna()].sort_values(['permno', 'date'], ignore_index=True)
    assert list(table.columns) == ['date', 'permno', 'ret']
    assert table.dtypes.to_dict() == {'date': np.dtype('datetime64[ns]'), 'permno': np.dtype('int32'),
                                      'ret': np.dtype('float32')}
    pd.testing.assert_series_equal(table['date'], want['date'].astype('datetime64[ns]'))
    np.testing.assert_array_equal(table['permno'], want['permno'])
    np.testing.assert_allclose(table['ret'], want['ret'], rtol=1e-6)


def test_a_missing_return_has_no_row_and_the_delisting_return_is_kept():
    px = daily_with_returns([11, 12])
    table = read_daily_returns(reader(daily_files(px)), range(2009, 2014), start=px['date'].min())
    assert table['ret'].notna().all() and len(table) == px['ret'].notna().sum()
    assert table[table['permno'] == 12]['ret'].iloc[-1] == pytest.approx(-0.3)


def test_years_before_the_start_are_never_read():
    px = daily_with_returns([11, 12])
    files = daily_files(px)
    read = []
    read_daily_returns(lambda f: read.append(f) or files[f], range(2009, 2014), start=pd.Timestamp('2011-01-01'))
    assert read == [f'prices_daily/year={y}/data.parquet' for y in (2011, 2012, 2013)]


def test_a_repeated_stock_and_date_is_refused():
    px = daily_with_returns([11, 12])
    px = pd.concat([px, px.iloc[[5]]], ignore_index=True)
    with pytest.raises(ValueError, match='repeated stock/date'):
        read_daily_returns(reader(daily_files(px)), range(2009, 2014), start=px['date'].min())


def test_the_first_rebalance_has_a_full_window_behind_it():
    first_rebalance = pd.Period('2002-07', 'M').end_time
    assert len(pd.bdate_range(DAILY_RETURNS_START, first_rebalance)) > MAX_WINDOW_DAYS


# ---------------------------------------------------------------------------
# scripts/build_daily_returns.py
# ---------------------------------------------------------------------------

def _with_daily_prices():
    """A fake S3 with the WRDS files and the folder's daily prices, with returns."""
    frames = synthetic_frames()
    s3 = RangeS3()
    put_wrds_files(s3, frames)
    px = daily_with_returns(sorted(frames.panel['permno'].unique()), first='2001-01-02')
    for name, body in daily_files(px).items():
        s3.objects[f'{PREFIX}/{DEFAULT_WRDS_DIR}/{name}'] = (body, {})
    return s3, px


def test_the_script_adds_only_the_returns_file_built_from_the_daily_prices(capsys, tmp_path):
    s3, px = _with_daily_prices()
    before = dict(s3.objects)
    out = tmp_path / 'returns_daily.parquet'
    assert build_script.main(['--bucket', 'test-bucket', '--output', str(out)], s3=s3) == 0     # dry run
    assert s3.puts == [] and 'nothing uploaded' in capsys.readouterr().out
    assert build_script.main(['--bucket', 'test-bucket', '--upload'], s3=s3) == 0
    assert s3.puts == [RETURNS_KEY]
    assert {k: v for k, v in s3.objects.items() if k != RETURNS_KEY} == before
    assert 'content read back matches' in capsys.readouterr().out    # the fake's ETag is not an MD5
    table = pd.read_parquet(io.BytesIO(s3.objects[RETURNS_KEY][0]))
    pd.testing.assert_frame_equal(table, pd.read_parquet(out))
    want = px[(px['date'] >= DAILY_RETURNS_START) & px['ret'].notna()]
    assert table['date'].min() >= DAILY_RETURNS_START and len(table) == len(want)


def test_the_script_never_replaces_the_file_and_only_writes_to_a_wrds_folder(capsys):
    s3, _ = _with_daily_prices()
    assert build_script.main(['--bucket', 'test-bucket', '--upload'], s3=s3) == 0
    body, puts = s3.objects[RETURNS_KEY], list(s3.puts)
    s3.gets.clear()
    capsys.readouterr()
    assert build_script.main(['--bucket', 'test-bucket', '--upload'], s3=s3) == 1
    assert s3.objects[RETURNS_KEY] == body and s3.puts == puts
    assert not [key for key, _ in s3.gets if '/prices_daily/' in key]
    assert 'already exists' in capsys.readouterr().out
    with pytest.raises(SystemExit, match='Refusing'):
        build_script.main(['--data-dir', 'daily_prices', '--upload'], s3=s3)
