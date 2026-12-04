#!/usr/bin/env python3
"""
PROJECT: Factor-Lake Portfolio Analysis
MODULE: scripts/check_vol_target.py
PURPOSE: Checks volatility targeting (src/wrds_vol_target.py) against the prototype on the Trello card, and shows
         what each of the app's methodology changes does to its numbers. Prints only; stores nothing.

Usage (from the repo root; AWS keys from .env or the environment):
    uv run python scripts/check_vol_target.py
    uv run python scripts/check_vol_target.py --daily-returns returns_daily.parquet   # before it is uploaded

1. Prototype: vol_target_mvp.py's logic, unchanged, on the S3 copy of its input (the root daily_prices/, the
   published russell2000_cleaned.csv, 2010-2024): the 100 permnos with the most rows, 1/N weights, missing returns
   as 0, each day k = target / (sample w' S w over the previous 100 days x 252)^0.5, uncapped and unfinanced.
2. Parity: the app's estimate and exposure functions in that same setting must give the same daily returns
   (relative difference at most 1e-10), or the script fails.
3. One change at a time, on the same 100 stocks, at each target: missing returns not 0; the 2.0x cap; cash at rf and
   borrowing at rf + 50 bps (the WRDS folder's daily rf); the exposure set once a month instead of every day.
4. The app's engine (with --engine): the point-in-time universe, an equal weighted run of every Russell 2000 member
   (Top 100%, no factors), monthly, 2010-2024, at a 15% target with a 100-day window, from the WRDS folder in S3.
"""

from __future__ import annotations

import argparse
import io
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.s3_client import S3DataManager  # noqa: E402
from src.wrds_data import RETURNS_DAILY_FILE, read_s3_wrds_data, wrds_dir  # noqa: E402
from src.wrds_engine import run_wrds_backtest  # noqa: E402
from src.wrds_vol_target import (  # noqa: E402
    DEFAULT_VOL_TARGET,
    DailyReturns,
    book_daily_window,
    estimate_vol,
    exposure,
)

TARGETS = (0.10, 0.15, 0.20, 0.25)
WINDOW = 100          # the prototype's BURN_IN
N_STOCKS = 100
SPREAD_BPS = DEFAULT_VOL_TARGET['borrow_spread_bps']
CAP = DEFAULT_VOL_TARGET['max_leverage']
PARITY_TOLERANCE = 1e-10


def prototype_matrix(daily: pd.DataFrame) -> pd.DataFrame:
    """The prototype's returns matrix: the N_STOCKS permnos with the most returns, dates x permnos, NaN kept."""
    df = daily[['date', 'permno', 'ret']].copy()
    df['date'] = pd.to_datetime(df['date'])
    df['ret'] = pd.to_numeric(df['ret'], errors='coerce')
    df = df.dropna(subset=['ret'])
    top = df['permno'].value_counts().head(N_STOCKS).index
    df = df[df['permno'].isin(top)].drop_duplicates(subset=['date', 'permno'])
    return df.pivot(index='date', columns='permno', values='ret').sort_index()


def prototype_run(matrix: pd.DataFrame, target: float) -> pd.DataFrame:
    """vol_target_mvp.py's loop, unchanged: returns date, ret, k, est_vol per day after the burn-in."""
    r = matrix.fillna(0)
    n = len(r.columns)
    w = np.ones(n) / n
    rows = []
    for t in range(WINDOW, len(r)):
        cov = r.iloc[t - WINDOW:t].cov().values
        est = np.sqrt(w.T @ cov @ w) * np.sqrt(252)
        k = 1.0 if est == 0 else target / est
        rows.append((r.index[t], float(np.dot(w * k, r.iloc[t].values)), k, est))
    return pd.DataFrame(rows, columns=['date', 'ret', 'k', 'est_vol'])


def app_run(matrix: pd.DataFrame, target: float, fill_zero: bool = True, cap: float = math.inf,
            rf: Optional[pd.Series] = None, spread_bps: float = 0.0, monthly: bool = False) -> pd.DataFrame:
    """
    The same strategy through the app's functions (book_daily_window, estimate_vol, exposure). The defaults are the
    prototype's choices; each argument switches one of them to the app's: fill_zero=False (a missing return is not
    0), cap, rf with spread_bps (cash at rf, a loan at rf + spread), monthly (k set on each month's last day).
    """
    values = matrix.fillna(0).to_numpy() if fill_zero else matrix.to_numpy()
    daily = DailyReturns(matrix.index, pd.Index(matrix.columns), values.astype(float))
    w = np.ones(len(matrix.columns)) / len(matrix.columns)
    permnos = matrix.columns.to_numpy()
    rf_day = (rf.reindex(matrix.index).fillna(0.0).to_numpy() if rf is not None else np.zeros(len(matrix)))
    months = matrix.index.to_period('M')
    rows, k, est = [], 1.0, None
    for t in range(WINDOW, len(matrix)):
        # The estimate through day t-1 (the prototype's window), refreshed every day or on each month's last day
        if not monthly or t == WINDOW or months[t] != months[t - 1]:
            est = estimate_vol(book_daily_window(daily, permnos, w, matrix.index[t - 1], WINDOW), 'sample')
            k = exposure(target * 100, est, cap)
        today = values[t]
        book = float(np.nansum(today * w) / (w[~np.isnan(today)].sum() or 1.0))
        carry = rf_day[t] + (spread_bps / 10_000 / 252 if k > 1 else 0.0)
        rows.append((matrix.index[t], k * book + (1 - k) * carry if rf is not None else k * book, k, est))
    return pd.DataFrame(rows, columns=['date', 'ret', 'k', 'est_vol'])


def summary(run: pd.DataFrame) -> Dict[str, float]:
    """The prototype's printout: realized volatility, return (mean x 252), average k, and each year's volatility."""
    returns = run.set_index('date')['ret']
    return {'realized_vol': float(returns.std() * np.sqrt(252)), 'ann_return': float(returns.mean() * 252),
            'avg_k': float(run['k'].mean()),
            'yearly': (returns.groupby(returns.index.year).std() * np.sqrt(252)).to_dict()}


def parity(matrix: pd.DataFrame) -> float:
    """
    The largest difference between the prototype's daily returns and the app's, over every target, relative to
    the largest daily return.
    """
    worst = 0.0
    for target in TARGETS:
        a, b = prototype_run(matrix, target)['ret'].to_numpy(), app_run(matrix, target)['ret'].to_numpy()
        worst = max(worst, float(np.max(np.abs(a - b)) / np.max(np.abs(a))))
    return worst


def _row(label: str, s: Dict[str, float]) -> str:
    return f"  {label:<44} {s['realized_vol']:>8.2%} {s['ann_return']:>9.2%} {s['avg_k']:>7.2f}x"


def engine_check(manager: S3DataManager, daily_path: Optional[Path]) -> None:
    """The app's engine on the point-in-time universe (section 4 of the docstring)."""
    data = read_s3_wrds_data(manager)
    body = daily_path.read_bytes() if daily_path else manager.read_bytes(f'{wrds_dir()}/{RETURNS_DAILY_FILE}')
    data.daily_returns = DailyReturns.build(pd.read_parquet(io.BytesIO(body)))
    vt = dict(DEFAULT_VOL_TARGET, window_days=WINDOW)
    results, _ = run_wrds_backtest(data, [], {}, 'monthly', 2010, 2024, 1000.0, top_pct=100.0, vol_target=vt)
    block = results['vol_target']
    print("\n4. The app's engine: every Russell 2000 member at each month end, equal weight, monthly, 2010-2024, "
          f"{vt['target_pct']:g}% target, {WINDOW}-day window, cap {vt['max_leverage']:.1f}x")
    print(f"  realized volatility {block['realized_vol']:.2%} (without targeting {block['unscaled_realized_vol']:.2%}),"
          f" CAGR {results['cagr']:.2%} (without {block['unscaled']['cagr']:.2%}), average exposure "
          f"{block['avg_exposure']:.2f}x ({block['min_exposure']:.2f}-{block['max_exposure']:.2f}x), "
          f"{block['periods_at_cap']} of {len(block['exposure'])} rebalances at the cap")
    print("  by year: " + ', '.join(f"{y['year']} {y['realized_vol']:.1%}" for y in block['yearly_realized_vol']))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--engine', action='store_true', help="also run the app's engine (step 4; loads ~1 GB)")
    parser.add_argument('--daily-returns', type=Path, default=None,
                        help="local returns_daily.parquet for step 4 (default: the WRDS folder's, in S3)")
    args = parser.parse_args(argv)
    # The repo's .env; from a git worktree (no .env of its own), the nearest one above it: the main checkout's
    env = next((d / '.env' for d in (PROJECT_ROOT, *PROJECT_ROOT.parents) if (d / '.env').is_file()), None)
    if env:
        load_dotenv(env)
    manager = S3DataManager()

    print("Loading the prototype's data (root daily_prices/, the published russell2000_cleaned.csv)...")
    matrix = prototype_matrix(manager.read_daily_prices())
    print(f"  {len(matrix.columns)} stocks, {len(matrix):,} days, {matrix.index[0].date()} to "
          f"{matrix.index[-1].date()}, {int(matrix.isna().sum().sum()):,} missing returns (the prototype's 0s)")
    market = pd.read_parquet(io.BytesIO(manager.read_bytes(f'{wrds_dir()}/market_daily.parquet')),
                             columns=['date', 'rf'])
    rf = market.set_index(pd.to_datetime(market['date']))['rf']

    worst = parity(matrix)
    ok = worst <= PARITY_TOLERANCE
    print(f"\n2. Parity with the prototype: largest relative difference of the daily returns {worst:.1e} "
          f"({'match' if ok else 'NO MATCH'})")

    print("\n1 and 3. Realized volatility, return (mean x 252) and average exposure, one change at a time")
    print(f"  {'':<44} {'Vol':>8} {'Return':>9} {'Avg k':>8}")
    yearly = {}
    for target in TARGETS:
        print(f" Target {target:.0%}")
        steps = [
            ('prototype', prototype_run(matrix, target)),
            ('+ missing returns not 0', app_run(matrix, target, fill_zero=False)),
            (f'+ cap {CAP:.1f}x', app_run(matrix, target, fill_zero=False, cap=CAP)),
            (f'+ cash at rf, loan at rf + {SPREAD_BPS:g} bps', app_run(matrix, target, fill_zero=False, cap=CAP,
                                                                       rf=rf, spread_bps=SPREAD_BPS)),
            ('+ exposure set monthly, not daily', app_run(matrix, target, fill_zero=False, cap=CAP, rf=rf,
                                                          spread_bps=SPREAD_BPS, monthly=True)),
        ]
        for label, run in steps:
            s = summary(run)
            print(_row(label, s))
            yearly[(target, label)] = s['yearly']
    prototype_years = pd.DataFrame({f"{t:.0%}": yearly[(t, 'prototype')] for t in TARGETS})
    print("\n1. The prototype's yearly realized volatility\n" + prototype_years.map(lambda v: f"{v:.1%}").to_string())

    if args.engine:
        engine_check(manager, args.daily_returns)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
