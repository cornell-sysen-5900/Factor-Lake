"""
scripts/check_vol_target.py on synthetic data: the prototype's loop and the app's functions in its setting agree,
and each methodology change does what it says.
"""
import numpy as np
import pandas as pd
import pytest

import scripts.check_vol_target as check


@pytest.fixture(scope='module')
def matrix():
    rng = np.random.default_rng(4)
    dates = pd.bdate_range('2015-01-02', periods=260)
    rows = []
    for permno in range(1, 13):
        r = rng.normal(0, 0.02, len(dates)) + rng.normal(0, 0.01, 1)
        keep = rng.random(len(dates)) > (0.1 if permno == 1 else 0.0)        # stock 1 misses some days
        rows.append(pd.DataFrame({'date': dates[keep], 'permno': permno, 'ret': r[keep]}))
    daily = pd.concat(rows, ignore_index=True)
    return check.prototype_matrix(daily)


def test_the_app_reproduces_the_prototype(matrix):
    assert matrix.isna().any().any()                      # the prototype's 0s are in play
    assert check.parity(matrix) <= check.PARITY_TOLERANCE


def test_each_change_does_what_it_says(matrix):
    plain = check.app_run(matrix, 0.15, fill_zero=False)
    capped = check.app_run(matrix, 0.15, fill_zero=False, cap=1.0)
    assert plain['k'].max() > 1.0 and capped['k'].max() == 1.0
    rf = pd.Series(0.0001, index=matrix.index)
    financed = check.app_run(matrix, 0.15, fill_zero=False, cap=1.0, rf=rf)
    cash = 1 - financed['k']
    np.testing.assert_allclose(financed['ret'], capped['ret'] + cash * 0.0001, rtol=1e-12)
    monthly = check.app_run(matrix, 0.15, fill_zero=False, monthly=True)
    months = monthly['date'].dt.to_period('M')
    assert (monthly.groupby(months)['k'].nunique() == 1).all()       # one exposure per month
