"""
Tests of volatility targeting (src/wrds_vol_target.py and its part of src/wrds_engine.py): the
daily returns and scripts/build_daily_returns.py, which publishes them as the WRDS folder's
returns_daily.parquet; the estimate, the exposure and the scaled returns; and the engine with it.
"""

import io

import numpy as np
import pandas as pd
import pytest

import scripts.build_daily_returns as build_script
from src.backtest_jobs import job_hash
from src.backtest_service import BacktestService
from src.s3_client import S3DataManager
from src.wrds_data import DEFAULT_WRDS_DIR, RETURNS_DAILY_FILE
from src.wrds_engine import monthly_growth, portfolio_monthly_returns, run_wrds_backtest
from src.wrds_jobs import describe_wrds_job, engine_arguments, validate_wrds_job
from src.wrds_service import summarize_wrds_job
from src.wrds_vol_target import (
    DAILY_RETURNS_START,
    DEFAULT_VOL_TARGET,
    EWMA_LAMBDA,
    MAX_WINDOW_DAYS,
    MIN_DAYS,
    TRADING_DAYS,
    DailyReturns,
    book_daily_path,
    book_daily_window,
    book_vol,
    describe_vol_target,
    estimate_vol,
    exposure,
    job_vol_target,
    read_daily_returns,
    scaled_monthly_returns,
)
from tests.unit.test_wrds_liquidity import daily_files, daily_prices
from tests.unit.test_wrds_service import PREFIX, wrds_job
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


# ---------------------------------------------------------------------------
# The estimate, the exposure and the scaled returns (src/wrds_vol_target.py)
# ---------------------------------------------------------------------------

FACTORS = ['f_roe', 'mom_12_1']
DIRECTIONS = {'f_roe': 'top', 'mom_12_1': 'bottom'}


def matrix(n_days=150, n_stocks=8, seed=3, first='2010-01-04'):
    """Random daily returns of n_stocks stocks (permnos 1..n) as a DailyReturns, and the same as a DataFrame."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(first, periods=n_days)
    vols = rng.uniform(0.01, 0.03, n_stocks)
    common = rng.normal(0, 0.01, (n_days, 1))
    r = common + rng.normal(0, 1, (n_days, n_stocks)) * vols
    frame = pd.DataFrame(r, index=dates, columns=np.arange(1, n_stocks + 1, dtype=np.int32))
    table = frame.stack().rename('ret').reset_index().rename(columns={'level_0': 'date', 'level_1': 'permno'})
    return DailyReturns.build(table), frame


def test_the_estimate_is_the_prototypes_w_sigma_w():
    daily, frame = matrix()
    w = np.full(8, 1 / 8)
    date = frame.index[120]
    window = frame.iloc[121 - 63:121].to_numpy(dtype=np.float32).astype(float)
    want = np.sqrt(w @ np.cov(window, rowvar=False) @ w * TRADING_DAYS)
    assert book_vol(daily, np.arange(1, 9), w, date, 63) == pytest.approx(want, rel=1e-12)


def test_prototype_parity_on_complete_data():
    """vol_target_mvp.py's daily loop (window t-100..t-1, k = target / estimate, no cap) on the same returns."""
    daily, frame = matrix(n_days=180, n_stocks=10, seed=7)
    r = frame.to_numpy(dtype=np.float32).astype(float)
    w = np.full(10, 1 / 10)
    for target in (0.10, 0.15, 0.20, 0.25):
        prototype, ours = [], []
        for t in range(100, len(frame)):
            est = np.sqrt(w.T @ pd.DataFrame(r[t - 100:t]).cov().values @ w) * np.sqrt(252)
            prototype.append(np.dot(w * (target / est), r[t]))
            k = exposure(target * 100, book_vol(daily, frame.columns.to_numpy(), w, frame.index[t - 1], 100),
                         np.inf)
            ours.append(k * float(w @ r[t]))
        np.testing.assert_allclose(ours, prototype, rtol=1e-12)


def test_ewma_weighs_recent_days_most():
    p = np.random.default_rng(0).normal(0, 0.01, 63)
    decay = EWMA_LAMBDA ** np.arange(62, -1, -1)
    want = np.sqrt((decay * p ** 2).sum() / decay.sum() * TRADING_DAYS)
    assert estimate_vol(p, 'ewma') == pytest.approx(want, rel=1e-12)
    assert estimate_vol(p[:MIN_DAYS - 1], 'sample') is None


def test_a_missing_return_is_not_zero_but_moves_like_the_rest_of_the_book():
    daily, frame = matrix(n_days=70, n_stocks=3)
    r = daily.returns.copy()
    r[5, 0] = np.nan                                   # stock 1 has no return on day 5
    daily = DailyReturns(daily.dates, daily.permnos, r)
    w = np.array([0.5, 0.3, 0.2])
    p = book_daily_window(daily, np.arange(1, 4), w, daily.dates[-1], 63)
    day5 = 5 - (70 - 63)                                # day 5 is outside the last 63 days...
    assert len(p) == 63 and day5 < 0
    p = book_daily_window(daily, np.arange(1, 4), w, daily.dates[62], 63)     # ...and inside this window
    rest = r[5, 1:].astype(float)
    assert p[5] == pytest.approx((rest @ w[1:]) / w[1:].sum())
    np.testing.assert_allclose(np.delete(p, 5), np.delete(r[:63].astype(float) @ w, 5), rtol=1e-12)


def test_thin_stocks_and_days_are_left_out_and_too_little_data_falls_back_to_1():
    daily, _ = matrix(n_days=63, n_stocks=2)
    r = daily.returns.copy()
    r[:40, 1] = np.nan                                 # stock 2: 23 of 63 days, under half the window
    daily = DailyReturns(daily.dates, daily.permnos, r)
    p = book_daily_window(daily, np.array([1, 2]), np.array([0.5, 0.5]), daily.dates[-1], 63)
    np.testing.assert_allclose(p, r[:, 0].astype(float), rtol=1e-12)          # stock 1 stands for the book
    assert book_vol(daily, np.array([99]), np.array([1.0]), daily.dates[-1], 63) is None   # no daily returns
    assert exposure(15.0, None, 2.0) == 1.0


def test_the_exposure_is_target_over_estimate_up_to_the_cap():
    assert exposure(15.0, 0.30, 2.0) == pytest.approx(0.5)
    assert exposure(15.0, 0.10, 2.0) == pytest.approx(1.5)
    assert exposure(15.0, 0.05, 2.0) == 2.0
    assert exposure(15.0, 0.05, 1.0) == 1.0


def test_scaled_months_are_k_times_the_book_plus_cash_or_a_loan():
    book, rf = np.array([0.02, -0.01, 0.03]), np.array([0.001, 0.001, 0.002])
    months, borrow = scaled_monthly_returns(book, rf, 1.0, 50.0)
    np.testing.assert_allclose(months, book, rtol=1e-15)
    assert borrow == 0.0
    months, borrow = scaled_monthly_returns(book, rf, 0.5, 50.0)                # half in cash at rf
    period = np.prod(1 + months) - 1
    assert period == pytest.approx(0.5 * (np.prod(1 + book) - 1) + 0.5 * (np.prod(1 + rf) - 1), rel=1e-13)
    assert borrow == 0.0
    months, borrow = scaled_monthly_returns(book, rf, 2.0, 50.0)                # borrow 1x at rf + 0.5%
    loan = np.prod(1 + rf + 0.005 / 12)
    assert np.prod(1 + months) - 1 == pytest.approx(2 * (np.prod(1 + book) - 1) - (loan - 1), rel=1e-13)
    assert borrow == pytest.approx(loan - np.prod(1 + rf), rel=1e-13)


def test_a_loan_bigger_than_the_book_wipes_the_portfolio_out_for_good():
    months, _ = scaled_monthly_returns(np.array([-0.6, 0.5, 0.5]), np.zeros(3), 2.0, 0.0)
    np.testing.assert_allclose(months, [-1.0, 0.0, 0.0])


def test_settings_are_normalized_and_bad_ones_refused_readably():
    assert job_vol_target(None) is None
    vt = job_vol_target({'target_pct': 15, 'window_days': 63.0, 'estimator': 'sample', 'max_leverage': 2,
                         'borrow_spread_bps': 50})
    assert vt == DEFAULT_VOL_TARGET and isinstance(vt['window_days'], int)
    assert describe_vol_target(vt) == '15% (63-day sample, max 2.0x)'
    for bad, match in (({**vt, 'target_pct': 0}, 'target volatility'), ({**vt, 'window_days': 50}, 'window'),
                       ({**vt, 'estimator': 'garch'}, 'estimator'), ({**vt, 'max_leverage': 3.0}, 'leverage cap'),
                       ({**vt, 'borrow_spread_bps': -1}, 'spread'), ({**vt, 'extra': 1}, 'unknown'),
                       ({'target_pct': 15}, 'missing'), (15, 'object')):
        with pytest.raises(ValueError, match=match):
            job_vol_target(bad)


# ---------------------------------------------------------------------------
# The engine with volatility targeting (src/wrds_engine.run_periods)
# ---------------------------------------------------------------------------

def daily_for(frames, seed=11, pre_start='2009-01'):
    """
    Daily returns that compound exactly to each stock's monthly return (noise around the
    month's geometric mean), plus random days before the monthly data, so the first
    rebalance has a full window.
    """
    rng = np.random.default_rng(seed)
    # A market factor shared by every stock, calm in 2010, wild in 2011: the book's volatility moves
    all_days = pd.bdate_range(pd.Period(pre_start).start_time, frames.returns['month_end'].max())
    market_sd = np.select([all_days.year == 2010, all_days.year == 2011], [0.004, 0.03], 0.012)
    market = pd.Series(rng.normal(0, 1, len(all_days)) * market_sd, index=all_days)
    rows = []
    for (month_end, permno), ret in frames.returns.set_index(['month_end', 'permno'])['ret_m'].items():
        if np.isnan(ret):
            continue
        days = pd.bdate_range(month_end.to_period('M').start_time, month_end)
        e = rng.normal(0, 0.015, len(days)) + market[days].to_numpy()
        rows.append(pd.DataFrame({'date': days, 'permno': permno,
                                  'ret': (1 + ret) ** (1 / len(days)) * np.exp(e - e.mean()) - 1}))
    first = frames.returns['month_end'].min().to_period('M').start_time
    pre = pd.bdate_range(pd.Period(pre_start).start_time, first - pd.Timedelta(days=1))
    for permno in frames.returns['permno'].unique():
        rows.append(pd.DataFrame({'date': pre, 'permno': permno,
                                  'ret': rng.normal(0, 0.02, len(pre)) + market[pre].to_numpy()}))
    table = pd.concat(rows, ignore_index=True)
    table['permno'] = table['permno'].astype('int32')
    return DailyReturns.build(table)


@pytest.fixture(scope='module')
def frames():
    return synthetic_frames(n_stocks=40, seed=5)


@pytest.fixture(scope='module')
def daily(frames):
    return daily_for(frames)


def run(frames, daily, vol_target=DEFAULT_VOL_TARGET, frequency='quarterly', **options):
    data = frames.data()
    data.daily_returns = daily
    return run_wrds_backtest(data, FACTORS, DIRECTIONS, frequency, 2010, 2012, 1000.0, first_month='2009-11',
                             last_month='2013-02', vol_target=vol_target, **options)


@pytest.mark.parametrize('frequency', ['monthly', 'quarterly', 'semiannual'])
def test_each_period_is_k_times_the_book_plus_cash_or_a_loan(frames, daily, frequency):
    vt = {**DEFAULT_VOL_TARGET, 'target_pct': 25.0}          # some periods borrow, some hold cash
    results, _ = run(frames, daily, vt, frequency)
    plain, _ = run(frames, daily, None, frequency)
    block = results['vol_target']
    book = np.array(block['unscaled']['period_returns']) / 100
    np.testing.assert_allclose(book * 100, plain['yearly_returns'], rtol=1e-12)
    assert block['unscaled']['final_value'] == pytest.approx(plain['final_value'], rel=1e-12)
    rf = pd.Series(frames.market.set_index('month_end')['rf'])
    ends = pd.to_datetime(results['years'])
    for i, k in enumerate(block['exposure']):
        rf_months = rf[(rf.index > ends[i]) & (rf.index <= ends[i + 1])].to_numpy()
        carry = np.prod(1 + rf_months + (0.005 / 12 if k > 1 else 0.0)) - 1
        assert results['yearly_returns'][i] / 100 == pytest.approx(k * book[i] + (1 - k) * carry, rel=1e-10)
    assert min(block['exposure']) < 1 < max(block['exposure'])
    assert all(0 < k <= 2.0 for k in block['exposure'])
    assert block['borrow_cost_total'] > 0


def test_exposure_one_everywhere_is_exactly_the_plain_run(frames):
    far = DailyReturns(pd.DatetimeIndex(['2030-01-02']), pd.Index([10001], dtype='int32'),
                       np.zeros((1, 1), dtype=np.float32))        # no estimate anywhere: fallback k = 1
    for bps in (0.0, 30.0):
        results, holdings = run(frames, far, trading_cost_bps=bps)
        plain, plain_holdings = run(frames, far, None, trading_cost_bps=bps)
        assert results['vol_target']['exposure'] == [1.0] * len(plain['yearly_returns'])
        assert results['vol_target']['fallback_dates'] == plain['rebalance_dates']
        for key in ('yearly_returns', 'monthly_returns', 'portfolio_values'):
            np.testing.assert_allclose(results[key], plain[key], rtol=1e-13, atol=1e-13)
        pd.testing.assert_frame_equal(holdings.drop(columns='exposure'), plain_holdings)


def test_without_vol_targeting_nothing_new_is_in_the_results_or_holdings(frames, daily):
    results, holdings = run(frames, daily, None)
    assert 'vol_target' not in results and 'exposure' not in holdings.columns


def test_the_exposure_never_sees_a_return_after_the_rebalance(frames, daily):
    results, _ = run(frames, daily)
    cut = pd.Timestamp(results['rebalance_dates'][4])
    changed = daily.returns.copy()
    changed[daily.dates > cut] *= 3.0
    later, _ = run(frames, DailyReturns(daily.dates, daily.permnos, changed))
    assert later['vol_target']['exposure'][:5] == results['vol_target']['exposure'][:5]
    assert later['vol_target']['exposure'][5:] != results['vol_target']['exposure'][5:]


def test_trading_costs_are_charged_on_the_scaled_book(frames, daily):
    results, holdings = run(frames, daily, trading_cost_bps=40.0)
    k = results['vol_target']['exposure']
    assert results['turnover_pct'][0] == pytest.approx(100 * k[0])        # the first purchase: k of the value
    first = holdings[holdings['rebalance_date'] == holdings['rebalance_date'].min()]
    assert first['traded'].sum() == pytest.approx(k[0])
    assert (first['exposure'] == k[0]).all()
    # The stocks are k x the money invested after the cost
    assert first['dollar_value'].sum() == pytest.approx(1000.0 * (1 - 0.004 * k[0]) * k[0])


def test_the_daily_path_compounds_to_the_books_returns_and_tracks_the_target(frames, daily):
    data = frames.data()
    start, end = data.month_date('2010-12'), data.month_date('2011-03')
    permnos = np.array([10001, 10002, 10003, 10004])
    weights = np.array([0.4, 0.3, 0.2, 0.1])
    monthly, _, _ = monthly_growth(data, permnos, start, end, np.zeros(len(data.months)))
    by_month = portfolio_monthly_returns(weights, monthly)
    days, path = book_daily_path(daily, permnos, weights, start, end)
    months = pd.Series(1 + path, index=days).groupby(days.to_period('M')).prod().to_numpy() - 1
    np.testing.assert_allclose(months, by_month, rtol=1e-5)          # float32 daily returns

    results, _ = run(frames, daily, frequency='monthly')
    block = results['vol_target']
    assert len(block['realized_vol_3m']) == len(results['monthly_dates']) == len(block['monthly_dates'])
    assert block['realized_vol_3m'][0] is None and block['realized_vol_3m'][-1] > 0
    assert [row['year'] for row in block['yearly_realized_vol']] == [2010, 2011, 2012]
    # Monthly rebalancing aims at 15%: realized volatility is much closer to it than the book's
    assert abs(block['realized_vol'] - 0.15) < abs(block['unscaled_realized_vol'] - 0.15)
    assert block['est_vol'][0] > 0 and len(block['est_vol']) == len(results['rebalance_dates'])


def test_vol_targeting_is_refused_with_a_liquidity_limit_or_without_daily_returns(frames, daily):
    with pytest.raises(ValueError, match='cannot be combined'):
        run(frames, daily, liquidity_limit=10.0)
    data = frames.data()
    with pytest.raises(ValueError, match='returns_daily.parquet'):
        run_wrds_backtest(data, FACTORS, DIRECTIONS, 'quarterly', 2010, 2012, 1000.0, first_month='2009-11',
                          last_month='2013-02', vol_target=DEFAULT_VOL_TARGET)
    with pytest.raises(ValueError, match='leverage cap'):
        run(frames, daily, {**DEFAULT_VOL_TARGET, 'max_leverage': 5.0})


# ---------------------------------------------------------------------------
# The job field and the Lambda (src/wrds_jobs.py, src/wrds_service.py)
# ---------------------------------------------------------------------------

def test_the_job_has_vol_target_only_for_backtests_that_set_it():
    plain = wrds_job()
    assert 'vol_target' not in plain and engine_arguments(plain)[2]['vol_target'] is None
    job = wrds_job(vol_target={**DEFAULT_VOL_TARGET, 'target_pct': 20, 'window_days': 100.0})
    assert job['vol_target'] == {**DEFAULT_VOL_TARGET, 'target_pct': 20.0, 'window_days': 100}
    assert engine_arguments(job)[2]['vol_target'] == job['vol_target']
    assert {k: v for k, v in job.items() if k != 'vol_target'} == plain       # nothing else changes
    for kind in ('cohort', 'ranked'):
        assert 'vol_target' not in wrds_job(kind, vol_target=DEFAULT_VOL_TARGET)
    assert 'vol target 15% (63-day sample, max 2.0x)' in describe_wrds_job(job.copy() | {'vol_target':
                                                                                        DEFAULT_VOL_TARGET})
    assert summarize_wrds_job(wrds_job(vol_target=DEFAULT_VOL_TARGET)).endswith(
        '| Vol target 15% (63-day sample, max 2.0x)')


def test_bad_vol_target_jobs_are_refused_readably():
    job = wrds_job(vol_target=DEFAULT_VOL_TARGET)
    for bad, match in (({**job, 'vol_target': {**DEFAULT_VOL_TARGET, 'max_leverage': 3.0}}, 'leverage cap'),
                       ({**job, 'vol_target': {**DEFAULT_VOL_TARGET, 'window_days': 63.0}}, 'normalized'),
                       ({**job, 'vol_target': None}, 'has no vol_target'),
                       ({**wrds_job('cohort'), 'vol_target': DEFAULT_VOL_TARGET}, 'only for backtests'),
                       ({**job, 'liquidity_limit': 10.0}, 'cannot be combined')):
        with pytest.raises(ValueError, match=match):
            validate_wrds_job(bad)
    with pytest.raises(ValueError, match='cannot be combined'):
        wrds_job(vol_target=DEFAULT_VOL_TARGET, liquidity_limit=10)


@pytest.fixture
def lambda_s3():
    """A fake S3 with the WRDS files, the daily prices and returns_daily.parquet, built by the script."""
    s3, _ = _with_daily_prices()
    assert build_script.main(['--bucket', 'test-bucket', '--upload'], s3=s3) == 0
    s3.gets.clear()
    return s3


def _service(s3):
    return BacktestService(S3DataManager(bucket='test-bucket', prefix=PREFIX, client=s3))


def test_only_vol_target_jobs_read_the_daily_file_once_and_hash_its_etag(lambda_s3):
    s3 = lambda_s3
    service = _service(s3)
    plain = service.run(wrds_job())
    assert not [key for key, _ in s3.gets if RETURNS_DAILY_FILE in key]
    plain_key = job_hash(wrds_job(), service.wrds.runner.data_version(), service.wrds.code_version)
    assert plain['hash'] == plain_key and RETURNS_DAILY_FILE not in plain['data_version']

    job = wrds_job(vol_target=DEFAULT_VOL_TARGET)
    response = service.run(job)
    service.run(wrds_job(vol_target={**DEFAULT_VOL_TARGET, 'target_pct': 20.0}))
    assert len([key for key, _ in s3.gets if RETURNS_DAILY_FILE in key]) == 1      # kept in the container
    assert not [key for key, _ in s3.gets if '/prices_daily/' in key]               # never the daily prices
    assert f'{RETURNS_DAILY_FILE}:' in response['data_version']
    result = response['result']
    assert result['vol_target']['target_pct'] == 15.0
    assert len(result['vol_target']['exposure']) == len(result['rebalance_dates'])
    assert service.run(job)['cached'] is True                                       # the same job: from the cache

    table = pd.read_parquet(io.BytesIO(s3.objects[RETURNS_KEY][0]))
    body = io.BytesIO()
    table.assign(ret=table['ret'] * 2).to_parquet(body, index=False)
    s3.objects[RETURNS_KEY] = (body.getvalue(), {})                                 # republished
    again = service.run(job)
    assert again['hash'] != response['hash'] and again['cached'] is False
    assert len([key for key, _ in s3.gets if RETURNS_DAILY_FILE in key]) == 2
    assert service.run(wrds_job())['hash'] == plain_key                             # other jobs keep their key


def test_a_vol_target_job_is_refused_without_the_daily_file(lambda_s3):
    del lambda_s3.objects[RETURNS_KEY]
    service = _service(lambda_s3)
    response = service.handle_event({'job': wrds_job(vol_target=DEFAULT_VOL_TARGET)})
    assert response['status'] == 'error' and response['error_type'] == 'invalid_request'
    assert RETURNS_DAILY_FILE in response['error'] and 'scripts/build_daily_returns.py' in response['error']
    assert service.handle_event({'job': wrds_job()})['status'] == 'ok'              # other jobs still run
