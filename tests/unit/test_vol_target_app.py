"""
Tests of volatility targeting in the app: the sidebar's widgets and captions
(app/vol_target_ui.py, app/components/sidebar.py), saved strategy files, the Compare row,
the calculation preview, the holdings' Exposure column, the chart
(Visualizations/vol_target_plot.py), and a run end to end, reopened by its ID.
"""
import numpy as np
import pytest

from app import strategy_config as cfg
from app import vol_target_ui as ui
from app.calculation_preview import build_wrds_calculation_preview
from app.compare import _vol_target
from app.wrds_tables import EXPOSURE_HEADER, holdings_display_table
from src.wrds_engine import run_wrds_backtest
from src.wrds_jobs import build_wrds_job
from src.wrds_vol_target import DEFAULT_VOL_TARGET
from tests.unit.test_saved_runs import _assert_clean, _click_main_tab, _open_tab
from tests.unit.test_strategy_config import document
from tests.unit.test_wrds_check_script import _put_daily_returns
from tests.unit.test_wrds_saved import _run_wrds, manager, new_session, s3  # noqa: F401 (fixtures)
from tests.unit.test_wrds_vol_target import DIRECTIONS, FACTORS, daily_for
from tests.unit.wrds_fixtures import WRDS_SETTINGS, synthetic_frames
from Visualizations.vol_target_plot import plot_vol_target

VT = dict(DEFAULT_VOL_TARGET)


@pytest.fixture(scope='module')
def run_results():
    frames = synthetic_frames(n_stocks=40, seed=5)
    data = frames.data()
    data.daily_returns = daily_for(frames)
    return run_wrds_backtest(data, FACTORS, DIRECTIONS, 'quarterly', 2010, 2012, 1000.0, first_month='2009-11',
                             last_month='2013-02', vol_target=VT, trading_cost_bps=20.0)


# ---------------------------------------------------------------------------
# Widgets, captions and text
# ---------------------------------------------------------------------------

def test_the_widgets_default_to_the_default_settings_and_round_trip():
    d = ui.DEFAULTS
    assert ui.settings_from_widgets(False, 15, d[ui.WINDOW_KEY], d[ui.ESTIMATOR_KEY], d[ui.LEVERAGE_KEY], 50) is None
    assert ui.settings_from_widgets(True, d[ui.TARGET_KEY], d[ui.WINDOW_KEY], d[ui.ESTIMATOR_KEY],
                                    d[ui.LEVERAGE_KEY], d[ui.SPREAD_KEY]) == VT
    other = {**VT, 'target_pct': 22.0, 'window_days': 100, 'estimator': 'ewma', 'max_leverage': 1.0,
             'borrow_spread_bps': 0.0}
    values = ui.widget_values(other)
    assert values[ui.ON_KEY] is True
    assert ui.settings_from_widgets(True, values[ui.TARGET_KEY], values[ui.WINDOW_KEY], values[ui.ESTIMATOR_KEY],
                                    values[ui.LEVERAGE_KEY], values[ui.SPREAD_KEY]) == other
    assert ui.widget_values(None) == ui.DEFAULTS and ui.DEFAULTS[ui.ON_KEY] is False


def test_the_caption_advises_monthly_rebalancing_only_when_it_is_not():
    assert 'monthly rebalancing tracks the target most closely' in ui.sidebar_caption(VT, 'quarterly')
    assert 'monthly rebalancing' not in ui.sidebar_caption(VT, 'monthly')
    assert ui.sidebar_caption(None, 'quarterly') == "The portfolio is always fully invested in its stocks."
    assert ui.results_line({}) is None
    assert ui.results_line({'vol_target': VT}) == "**Volatility Target:** 15% (63-day sample, max 2.0x)"


def test_tiles_and_tables_come_from_the_result(run_results):
    results, _ = run_results
    block = results['vol_target']
    tiles = {label: value for label, value, _ in ui.results_tiles(block)}
    assert list(tiles) == ['Realized Volatility', 'Without Targeting', 'Avg Exposure', 'Rebalances at Cap',
                           'Borrowing Cost']
    assert tiles['Realized Volatility'] == f"{block['realized_vol']:.1%}"
    assert tiles['Rebalances at Cap'] == f"{block['periods_at_cap']} of {len(results['rebalance_dates'])}"
    assert ui.results_tiles(None) == []
    table = ui.comparison_table(results)
    assert list(table['Metric']) == ['CAGR', 'Volatility (annualized)', 'Sharpe', 'Max Drawdown', 'Final Value']
    assert table.iloc[0, 1] == f"{results['cagr']:.2%}" and table.iloc[0, 2] == f"{block['unscaled']['cagr']:.2%}"
    assert list(ui.yearly_table(block)['Year']) == [2010, 2011, 2012]
    rebalances = ui.rebalance_table(block)
    assert len(rebalances) == len(results['rebalance_dates'])
    assert list(rebalances['Exposure']) == [f"{k:.2f}x" for k in block['exposure']]


def test_the_holdings_show_the_exposure_after_the_weight(run_results):
    _, holdings = run_results
    date = holdings['rebalance_date'].min()
    table = holdings_display_table(holdings[holdings['rebalance_date'] == date], FACTORS, {})
    columns = list(table.columns)
    assert columns[columns.index('Weight %') + 1] == EXPOSURE_HEADER
    assert table['Weight %'].sum() == pytest.approx(100.0)
    k = table[EXPOSURE_HEADER].iloc[0]
    # Dollar values are the scaled portfolio's: k x the money invested at the rebalance (after its cost)
    assert table['Dollar Value'].sum() == pytest.approx(1000.0 * (1 - 0.002 * k) * k)


def test_the_chart_is_two_panels_on_one_date_axis(run_results):
    results, _ = run_results
    block = results['vol_target']
    fig = plot_vol_target(block).to_plotly_json()
    names = [t['name'] for t in fig['data']]
    assert names == ['Target (15%)', 'With targeting', 'Without targeting', 'Estimated at rebalance', 'Exposure',
                     'Cap (2.0x)', 'Fully invested (1.0x)']
    assert {t['yaxis'] for t in fig['data'][:4]} == {'y'} and {t['yaxis'] for t in fig['data'][4:]} == {'y2'}
    exposure = fig['data'][4]
    assert exposure['line']['shape'] == 'hv' and list(exposure['y'][:-1]) == block['exposure']
    assert fig['layout']['xaxis2']['type'] == 'date'
    one_x = plot_vol_target({**block, 'max_leverage': 1.0}).to_plotly_json()
    assert [t['name'] for t in one_x['data']][-1] == 'Fully invested (1.0x)' and len(one_x['data']) == 6


# ---------------------------------------------------------------------------
# Strategy files, Compare and the calculation preview
# ---------------------------------------------------------------------------

def _wrds_document(**settings):
    doc = document('wrds')
    doc['settings'].update(settings)
    return doc


def test_strategy_files_keep_vol_target_and_refuse_it_with_a_liquidity_limit():
    doc = cfg.loads(cfg.dumps(_wrds_document(vol_target=VT)))
    assert doc['settings']['vol_target'] == VT
    values = cfg.widget_values(doc)
    assert values[ui.ON_KEY] is True and values[ui.TARGET_KEY] == 15
    assert cfg.widget_values(document('wrds'))[ui.ON_KEY] is False                   # older files: off
    for bad, match in (({'vol_target': {**VT, 'max_leverage': 4.0}}, 'leverage cap'),
                       ({'vol_target': None}, 'Leave vol_target out'),
                       ({'vol_target': VT, 'liquidity_limit': 10}, 'cannot be combined')):
        with pytest.raises(ValueError, match=match):
            cfg.validate(_wrds_document(**bad))
    built = cfg.build({**document('wrds')['settings'], 'data_mode': 'wrds', 'vol_target': VT}, ['f_roe'],
                      {'f_roe': 'top'})
    assert built['settings']['vol_target'] == VT


def test_compare_shows_the_volatility_target():
    assert _vol_target({'mode': 'wrds', 'job': {'vol_target': VT}}) == '15% (63-day sample, max 2.0x)'
    assert _vol_target({'mode': 'wrds', 'job': {}}) == 'Off'


def test_the_calculation_preview_has_the_vol_target_step_only_when_it_is_on():
    def preview(**settings):
        return build_wrds_calculation_preview(build_wrds_job('backtest', ['f_roe'], {'f_roe': 'top'},
                                                             dict(WRDS_SETTINGS, **settings)))
    on, off = preview(vol_target=VT), preview()
    assert 'Target the volatility' in [s[0] for s in on['steps']]
    assert 'Target the volatility' not in [s[0] for s in off['steps']]
    assert 'k(t) = min(15% / sigma(t), 2.0)' in on['formula'] and 'k(t) = min(' not in off['formula']


# ---------------------------------------------------------------------------
# In the app: the sidebar, a run, and the run reopened by its ID
# ---------------------------------------------------------------------------

def _sidebar_keys(at):
    return {w.key for kind in ('checkbox', 'slider', 'selectbox', 'radio', 'number_input')
            for w in getattr(at.sidebar, kind)}


def test_the_sidebar_shows_the_settings_only_when_on_and_never_with_a_liquidity_limit(new_session):
    at = new_session()
    keys = _sidebar_keys(at)
    assert ui.ON_KEY in keys and ui.TARGET_KEY not in keys
    at.sidebar.checkbox(key=ui.ON_KEY).check().run()
    assert {ui.TARGET_KEY, ui.WINDOW_KEY, ui.ESTIMATOR_KEY, ui.LEVERAGE_KEY, ui.SPREAD_KEY} <= _sidebar_keys(at)
    assert at.sidebar.slider(key=ui.TARGET_KEY).value == 15
    assert at.sidebar.selectbox(key=ui.WINDOW_KEY).value == '63 days (3 months)'
    assert at.sidebar.radio(key=ui.LEVERAGE_KEY).value == '2.0x'
    assert at.sidebar.radio(key='wrds_liquidity_limit_input').disabled          # not combined yet
    at.sidebar.checkbox(key=ui.ON_KEY).uncheck().run()
    at.sidebar.radio(key='wrds_liquidity_limit_input').set_value('10%').run()
    assert at.sidebar.checkbox(key=ui.ON_KEY).disabled
    assert ui.NO_LIQUIDITY_CAPTION in [c.value for c in at.sidebar.caption]


def test_a_vol_target_run_shows_its_section_and_reopens_the_same(new_session, manager):
    _put_daily_returns(manager)
    mine = new_session()
    mine.sidebar.checkbox(key=ui.ON_KEY).check().run()
    mine.sidebar.slider(key=ui.TARGET_KEY).set_value(20).run()
    run = _run_wrds(mine, 'w_roe', 'w_mom_12_1')
    assert run['settings']['vol_target'] == {**VT, 'target_pct': 20.0}
    block = run['results']['vol_target']
    assert block['target_pct'] == 20.0 and len(block['exposure']) == len(run['results']['rebalance_dates'])
    _click_main_tab(mine, 'Results')
    _assert_clean(mine)
    captions = [c.value for c in mine.caption]
    assert "**Volatility Target:** 20% (63-day sample, max 2.0x)" in captions
    assert any(m.value.startswith('**Volatility Targeting: 20%') for m in mine.main.markdown)
    labels = [m.label for m in mine.main.metric]
    tiles = ['Realized Volatility', 'Without Targeting', 'Avg Exposure', 'Rebalances at Cap', 'Borrowing Cost']
    start = labels.index(tiles[0])
    assert labels[start:start + len(tiles)] == tiles
    titles = [c.proto.spec for c in mine.main.get('plotly_chart')]
    assert any('Volatility Targeting' in t for t in titles)

    theirs = new_session()
    _click_main_tab(theirs, 'Results')
    theirs.text_input(key='open_analysis_id').set_value(run['compute']['hash']).run()
    theirs.button(key='open_analysis_btn').click().run()
    opened = theirs.session_state['saved_runs'][0]
    _open_tab(theirs, opened['label'])
    _assert_clean(theirs)
    assert opened['settings']['vol_target'] == run['settings']['vol_target']
    assert "**Volatility Target:** 20% (63-day sample, max 2.0x)" in [c.value for c in theirs.caption]
    np.testing.assert_allclose(opened['results']['vol_target']['exposure'], block['exposure'])


def test_a_plain_run_has_no_vol_target_section(new_session):
    at = new_session()
    run = _run_wrds(at, 'w_roe')
    assert 'vol_target' not in run['settings'] and 'vol_target' not in run['results']
    _click_main_tab(at, 'Results')
    assert not any('Volatility Target' in c.value for c in at.caption)
    assert not any(m.label == 'Avg Exposure' for m in at.main.metric)
