"""
Tests for the Results tab of WRDS runs (app/components/wrds_results.py, app/wrds_tables.py,
Visualizations/wrds_plots.py): a WRDS run is drawn by Legacy's own render functions, so its
sections, titles, metric names, table headers, widgets and chart styles are compared with
Legacy's Results tab as main rendered it (tests/fixtures/legacy_results_render_main.json),
with only the names that must differ (period for year, the ETFs for Legacy's indices).
Also: holdings and ranked stocks in Legacy's units, reopening a WRDS ID in a new session,
and Legacy's Results tab unchanged from main.
"""
import importlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.calculation_preview import PREVIEW_LABEL, SAVED_LABEL, build_calculation_preview, preview_for_run
from app.wrds_tables import (
    FACTOR_RISK_SIZE_NOTE,
    GICS_HEADERS,
    benchmark_label,
    calendar_year_results,
    factor_header,
    factor_risk_caption,
    factor_risk_table,
    frequency_caption,
    holdings_display_table,
    period_by_period_columns,
    ranked_display_table,
    result_notes,
    table_number_formats,
    win_loss_columns,
)
from scripts.check_backtest_lambda import TOLERANCE, max_difference
from src.factor_risk import FACTOR_COLUMNS, describe_factor_risk
from src.wrds_engine import rank_stocks, run_wrds_backtest
from tests.unit.results_snapshot import (
    comparable,
    legacy_results_snapshot,
    main_area,
    moved_to_panel,
    without_calculation,
    without_strategy_controls,
)
from tests.unit.test_backtest_lambda import DELISTING_FILE, UNIVERSE_FILE, _delisting, _parquet, _raw_universe
from tests.unit.test_saved_runs import _assert_clean, _click_main_tab, _open_tab
from tests.unit.test_wrds_saved import _run_wrds, manager, new_session  # noqa: F401 (fixtures)
from tests.unit.wrds_fixtures import RangeS3, month_ends, put_wrds_files, synthetic_frames
from Visualizations.portfolio_growth_plot import plot_portfolio_growth
from Visualizations.top_bottom_portfolio_plot import plot_top_bottom_percent
from Visualizations.wrds_plots import plot_wrds_period_returns

FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures'
FACTORS = ['f_roe', 'mom_12_1', 'mkt_cap_musd', 'f_book_to_price']
LABELS = {'f_roe': 'ROE', 'mom_12_1': '12-1 Mo Momentum', 'mkt_cap_musd': 'Market Cap', 'f_book_to_price': 'Book/Price'}
DIRECTIONS = {f: 'top' for f in FACTORS}
BOUNDS = dict(first_month='2009-11', last_month='2013-02')
# Legacy's holdings columns around the factor values (backtest_engine's holdings rows)
LEGACY_HOLDINGS_BEFORE = ['Rank', 'Ticker', 'Name', 'Sector', 'Picked By', 'Score']
LEGACY_HOLDINGS_AFTER = ['Weight %', 'Shares', 'Buy Price', 'Dollar Value', 'Period Return %', 'Contribution %',
                         'Delisted']
# The style of a chart, everything but its data and names
TRACE_STYLE = ('type', 'mode', 'line', 'marker', 'opacity', 'legendrank', 'hovertemplate')
LAYOUT_STYLE = ('legend', 'height', 'hovermode', 'yaxis')


@pytest.fixture(scope='module')
def backtest():
    frames = synthetic_frames()
    data = frames.data()
    results, holdings = run_wrds_backtest(data, FACTORS, DIRECTIONS, 'quarterly', 2010, 2012, 1000.0,
                                          factor_labels=LABELS, **BOUNDS)
    return data, results, holdings


@pytest.fixture(scope='module')
def legacy():
    """Legacy's Results tab after a cohort comparison, as main rendered it."""
    return json.loads((FIXTURES / 'legacy_results_render_main.json').read_text(encoding='utf-8'))['run2_cohort']


def _style(trace) -> dict:
    trace = trace if isinstance(trace, dict) else trace.to_plotly_json()
    return {k: trace.get(k) for k in TRACE_STYLE}


def _layout(fig) -> dict:
    layout = fig['layout'] if isinstance(fig, dict) else fig.to_plotly_json()['layout']
    return {k: layout.get(k) for k in LAYOUT_STYLE} | {'title_font': layout['title']['font']}


# ---------------------------------------------------------------------------
# Tables: Legacy's columns, order and units, WRDS display names
# ---------------------------------------------------------------------------

def test_factor_headers_show_their_unit():
    assert factor_header('f_roe', 'ROE') == 'ROE %'
    assert factor_header('mkt_cap_musd', 'Market Cap') == 'Market Cap ($M)'
    assert factor_header('f_book_to_price', 'Book/Price') == 'Book/Price'
    assert factor_header('beta_252d', 'Beta (1-Yr Daily)') == 'Beta (1-Yr Daily)'


def test_holdings_table_has_legacys_columns_order_and_units(backtest):
    _, _, holdings = backtest
    date = holdings['rebalance_date'].iloc[-1]
    raw = holdings[holdings['rebalance_date'] == date].reset_index(drop=True)
    table = holdings_display_table(raw, FACTORS, LABELS)
    # Legacy's columns, with the four WRDS GICS names after Sector
    before = LEGACY_HOLDINGS_BEFORE[:4] + list(GICS_HEADERS.values()) + LEGACY_HOLDINGS_BEFORE[4:]
    assert list(table.columns) == before + ['ROE %', '12-1 Mo Momentum %', 'Market Cap ($M)',
                                            'Book/Price'] + LEGACY_HOLDINGS_AFTER + [
        'PERMNO', 'Months Without Return']
    np.testing.assert_allclose(table['Weight %'], raw['weight'] * 100)
    np.testing.assert_allclose(table['Period Return %'], raw['period_return'] * 100)
    np.testing.assert_allclose(table['Contribution %'], raw['contribution'] * 100)
    np.testing.assert_allclose(table['ROE %'], raw['f_roe'] * 100)
    np.testing.assert_allclose(table['Market Cap ($M)'], raw['mkt_cap_musd'])
    np.testing.assert_allclose(table['Book/Price'], raw['f_book_to_price'])
    assert table['Weight %'].sum() == pytest.approx(100.0)
    assert set(', '.join(table['Picked By']).split(', ')) <= set(LABELS.values())     # display names
    formats = table_number_formats(table, FACTORS, LABELS)
    assert formats['Weight %'] == '%.2f' and formats['Period Return %'] == '%.2f' and formats['ROE %'] == '%.4f'
    assert formats['Buy Price'] == 'dollar' and formats['PERMNO'] == '%d' and formats['Rank'] == '%d'


@pytest.mark.parametrize('combination', ['mixing', 'integrating'])
def test_ranked_table_follows_the_holdings_tables_order(backtest, combination):
    data, results, _ = backtest
    date = pd.Timestamp(results['rebalance_dates'][2])
    rows = rank_stocks(data, date, FACTORS, DIRECTIONS, combination)
    table = ranked_display_table(rows, FACTORS, LABELS, combination)
    expected = ['Rank', 'Ticker', 'Name', 'Sector', 'Held', 'Score']
    for f in FACTORS:
        expected += [factor_header(f, LABELS[f]), f"{LABELS[f]} Z-Score"] + (
            [f"Rank by {LABELS[f]}"] if combination == 'mixing' else [])
    assert list(table.columns) == expected + ['Weight %', 'Price', 'PERMNO']
    assert table['Weight %'].sum() == pytest.approx(100.0)
    np.testing.assert_allclose(table['ROE %'], rows['f_roe'] * 100)
    assert table_number_formats(table, FACTORS, LABELS)['ROE Z-Score'] == '%.4f'


def test_legacys_table_headers_with_the_period_and_the_etfs(backtest):
    _, results, _ = backtest
    assert period_by_period_columns(results) == ['Period', 'Portfolio Value', 'Period Return', 'IWM Returns',
                                                 'IWO (Growth) Returns', 'IWN (Value) Returns']
    assert period_by_period_columns(results, 'Year', 'YoY Return')[:3] == ['Year', 'Portfolio Value', 'YoY Return']
    assert win_loss_columns(results) == ['Period', 'Portfolio Return', 'IWM Return', 'Outperformed IWM',
                                         'IWO (Growth) Return', 'Outperformed IWO (Growth)', 'IWN (Value) Return',
                                         'Outperformed IWN (Value)']


def test_calendar_years_compound_their_periods(backtest):
    _, results, _ = backtest
    years, by_year = calendar_year_results(results)
    assert years == [2010, 2011, 2012]
    first_year = (np.prod([1 + r / 100 for r in results['yearly_returns'][:4]]) - 1) * 100
    assert by_year['yearly_returns'][0] == pytest.approx(first_year)
    iwm = (np.prod([1 + r / 100 for r in results['benchmark_returns'][4:8]]) - 1) * 100
    assert by_year['benchmark_returns'][1] == pytest.approx(iwm)
    # Values at each year's last period end, from the initial AUM to the final value
    assert by_year['portfolio_values'][0] == 1000.0
    assert by_year['portfolio_values'][-1] == pytest.approx(results['final_value'])
    assert by_year['portfolio_values'][1] == pytest.approx(results['portfolio_values'][4])


def test_frequency_caption_and_notes(backtest):
    _, results, _ = backtest
    assert frequency_caption(results) == (
        "Quarterly returns (4 per year, 12 periods = 3.0 years): volatility, Sharpe and information ratios are "
        "annualized by √4, and win rates count quarterly periods. Benchmark = IWM, Growth = IWO, Value = IWN "
        "(ETF total returns).")
    quiet = {'total_delisted_positions': 0, 'missing_return_stock_months': 0, 'rf_filled_months': [],
             'empty_rebalance_dates': []}
    assert result_notes(quiet) == []
    notes = result_notes(dict(quiet, missing_return_stock_months=3, rf_filled_months=['2026-09'],
                              empty_rebalance_dates=['2011-03-31']))
    assert notes == ["**Stock-months without a return (counted as 0%):** 3",
                     "**Risk-free months filled from the 3-month T-bill / 12:** 2026-09",
                     "**Rebalance dates with nothing to buy (the money earned the risk-free rate):** 2011-03-31"]


# ---------------------------------------------------------------------------
# Charts: Legacy's functions and styles on a date axis
# ---------------------------------------------------------------------------

def _names(results):
    return {role: benchmark_label(results, role) for role in ('benchmark', 'value', 'growth')}


def test_growth_chart_is_legacys_on_dates(backtest):
    _, results, _ = backtest
    values, n = results['portfolio_values'], len(results['years'])
    legacy = plot_portfolio_growth(list(range(2000, 2000 + n)), values, values, values, values, ['ROE'])
    wrds = plot_portfolio_growth(results['years'], values, values, values, values, ['ROE'],
                                 names=_names(results), dates=True)
    assert [t.name for t in legacy.data] == ['Russell 2000', 'Value Index', 'Growth Index', 'Portfolio']
    assert [t.name for t in wrds.data] == ['IWM (ETF, total return)', 'Value: IWN (ETF, total return)',
                                           'Growth: IWO (ETF, total return)', 'Portfolio']
    assert [_style(t) for t in wrds.data] == [_style(t) for t in legacy.data]
    assert _layout(wrds) == _layout(legacy)
    assert list(wrds.data[-1].x) == results['years']
    axis = wrds.layout.xaxis
    assert (axis.type, axis.tickformat, axis.dtick, axis.hoverformat) == ('date', '%Y', 'M12', '%Y-%m-%d')
    assert axis.title.font.size == legacy.layout.xaxis.title.font.size and axis.griddash == 'dash'


def test_cohort_chart_is_legacys_on_dates(backtest):
    _, results, _ = backtest
    values, n = results['portfolio_values'], len(results['years'])
    legacy = plot_top_bottom_percent(list(range(2000, 2000 + n)), 10, True, values, values, values,
                                     initial_investment=1000.0, baseline_portfolio_values=values,
                                     precomputed_top=values, precomputed_bot=values)
    names = _names(results)
    wrds = plot_top_bottom_percent(results['years'], 10, True, values, values, values,
                                   benchmark_label=names['benchmark'], initial_investment=1000.0,
                                   baseline_portfolio_values=values, precomputed_top=values, precomputed_bot=values,
                                   growth_label=names['growth'], value_label=names['value'], dates=True)
    assert [t.name for t in legacy.data][:3] == ['Russell 2000', 'Growth Index', 'Value Index']
    assert [t.name for t in wrds.data] == [names['benchmark'], names['growth'], names['value'], 'Bottom 10%',
                                           'Top 10%', 'Active Strategy']
    assert [_style(t) for t in wrds.data] == [_style(t) for t in legacy.data]
    assert _layout(wrds) == _layout(legacy) and wrds.layout.xaxis.type == 'date'


def test_period_returns_chart_has_legacys_style(backtest):
    _, results, _ = backtest
    legacy = plot_portfolio_growth([2000, 2001], [1, 2], [1, 2], None, None, ['ROE'])
    fig = plot_wrds_period_returns(results['period_end_dates'], results['yearly_returns'],
                                   results['benchmark_returns'], 'IWM (ETF, total return)', 'Quarterly')
    assert fig.data[0].type == 'bar' and fig.data[0].marker.color == legacy.data[-1].line.color
    assert list(fig.data[0].x) == results['period_end_dates']
    benchmark = {k: v for k, v in _style(fig.data[1]).items() if k != 'hovertemplate'}
    assert benchmark == {k: v for k, v in _style(legacy.data[0]).items() if k != 'hovertemplate'}
    assert fig.layout.title.text == '<b>Quarterly Returns</b>' and fig.layout.yaxis.ticksuffix == '%'
    layout, legacy_layout = _layout(fig), _layout(legacy)
    assert {k: layout[k] for k in ('legend', 'height', 'hovermode', 'title_font')} == \
        {k: legacy_layout[k] for k in ('legend', 'height', 'hovermode', 'title_font')}
    assert fig.layout.xaxis.tickformat == '%Y' and fig.layout.xaxis.hoverformat == '%Y-%m-%d'


@pytest.mark.parametrize('n, mode', [(60, 'lines+markers'), (61, 'lines')])
def test_series_over_60_points_have_no_markers(n, mode):
    """Monthly runs (about 220 points) are drawn as lines; Legacy's yearly charts never reach 60 points."""
    dates = [d.strftime('%Y-%m-%d') for d in month_ends('2008-04', '2026-09')][:n]
    values = [1.0 + i for i in range(n)]
    growth = plot_portfolio_growth(dates, values, values, values, values, ['ROE'], dates=True)
    cohort = plot_top_bottom_percent(dates, 10, True, values, values, values, initial_investment=1.0,
                                     baseline_portfolio_values=values, precomputed_top=values,
                                     precomputed_bot=values, dates=True)
    period = plot_wrds_period_returns(dates, values, values, 'IWM (ETF, total return)', 'Monthly')
    assert len(growth.data) == 4 and len(cohort.data) == 6
    assert {t.mode for t in growth.data + cohort.data} == {mode} and period.data[1].mode == mode


# ---------------------------------------------------------------------------
# Every view in the app, against Legacy's Results tab as main rendered it
# ---------------------------------------------------------------------------

@pytest.fixture
def s3():
    """Fake S3 with WRDS data that has a missing risk-free month and a month without returns."""
    frames = synthetic_frames()
    frames.market.loc[frames.market['month_end'] == month_ends('2011-02', '2011-02')[0], 'rf'] = np.nan
    frames.returns.loc[frames.returns['month_end'] == month_ends('2011-05', '2011-05')[0], 'ret_m'] = np.nan
    s3 = RangeS3()
    s3.objects['factor-lake-data/' + UNIVERSE_FILE] = (_parquet(_raw_universe()), {})
    s3.objects['factor-lake-data/' + DELISTING_FILE] = (_parquet(_delisting()), {})
    put_wrds_files(s3, frames)
    return s3


def _plot_x_types(at):
    return [json.loads(c.proto.spec)['layout']['xaxis']['type'] for c in at.main.get('plotly_chart')]


def _bold_labels(captions):
    """The bold labels of the captions ('Factors', 'Period', ...), in order, without the holdings' period."""
    return [re.sub(r'^Portfolio return \(.*\)$', 'Portfolio return', label)
            for c in captions for label in re.findall(r'\*\*(.+?):\*\*', c)]


def _is_subsequence(part, whole):
    it = iter(whole)
    return all(x in it for x in part)


def _wrds_names(text):
    """Legacy's names as a quarterly WRDS run shows them."""
    for legacy, wrds in [('Year-by-Year', 'Period-by-Period'), ('Yearly', 'Quarterly'), ('R2000', 'IWM')]:
        text = text.replace(legacy, wrds)
    return text


def _header(csv_text):
    return csv_text.splitlines()[0].split(',')


def _factor_risk_parts(risk):
    """Every element the Factor Risk section shows for a saved factor_risk, by kind."""
    return {'header': ['Factor Risk'], 'caption': [factor_risk_caption(risk), FACTOR_RISK_SIZE_NOTE],
            'metric': [['Alpha (annualized)', f"{risk['alpha_annual']:+.2%}", ''],
                       ['Alpha t-stat', f"{risk['alpha_t']:.2f}", ''],
                       ['R²', f"{risk['r_squared']:.2f}", ''], ['Months', f"{risk['months']}", '']],
            'dataframe': [factor_risk_table(risk).to_csv(index=False)],
            'markdown': [f"**{describe_factor_risk(risk)}**"]}


def without_factor_risk(render, risk):
    """render without the Factor Risk section (WRDS only, so not in Legacy's snapshot); each part must be there."""
    out = {kind: list(values) if isinstance(values, list) else values for kind, values in render.items()}
    for kind, values in _factor_risk_parts(risk).items():
        for value in values:
            out[kind].remove(value)
    return out


def test_a_wrds_run_looks_like_legacys_results(new_session, legacy):
    at = new_session()
    run = _run_wrds(at, 'w_roe', 'w_mom_12_1', 'w_mcap')
    at.button(key=f"cohort_btn_{run['id']}").click().run()
    _assert_clean(at)
    # main's Legacy snapshot predates the calculation box: check it is the WRDS one, then compare the rest
    results, shown = run['results'], without_calculation(main_area(at), run['calculation_preview'])
    # Factor Risk is WRDS only: after Advanced Backtest Statistics, before the Win/Loss Summary
    assert shown['header'][-3:] == ['Advanced Backtest Statistics', 'Factor Risk', 'Quarterly Win/Loss Summary']
    shown = without_factor_risk(shown, results['factor_risk'])
    assert run['calculation_preview']['formula'].startswith(WRDS_FORMULA)
    assert run['label'] == 'Run 1: WRDS, Quarterly'
    # The Saved analyses panel beside the runs shows the boxes Legacy's snapshot has above them
    panel = shown.pop('panel')
    assert panel['expander'][0] == 'Open a saved analysis'
    legacy = moved_to_panel(legacy, panel, strict=False)

    # Sections, titles and metric tiles: Legacy's, with the period and the ETF for its names
    assert shown['header'] == [_wrds_names(h) for h in legacy['header']]
    assert shown['subheader'] == [_wrds_names(h) for h in legacy['subheader']]
    assert [m[0] for m in shown['metric']] == [_wrds_names(m[0]) for m in legacy['metric']]
    tiles = {m[0]: m[1] for m in shown['metric']}
    assert tiles['CAGR'] == f"{results['cagr']:.2%}" and tiles['Beta vs IWM'] == f"{results['portfolio_beta']:.3f}"
    assert tiles['Quarterly Win Rate (vs IWM)'] == f"{results['win_rate']:.2%}"
    # The RF Rate Source tile: a short label, the full description in its tooltip
    rf = next(m for m in at.main.markdown if m.value.startswith('**RF Rate Source**'))
    assert rf.value == '**RF Rate Source**\n\nFama-French 1-month T-bill'
    assert rf.proto.help == results['risk_free_rate_source'] and len(rf.proto.help) > len('Fama-French 1-month T-bill')
    assert next(m for m in at.main.metric if m.label == 'Cumulative Outperformance').help == \
        'Against the same initial AUM invested in IWM (ETF, total return).'

    # Captions: Legacy's labels in Legacy's order, plus the data source, the ID and the WRDS counts
    labels = _bold_labels(shown['caption'])
    assert _is_subsequence(_bold_labels(legacy['caption']), labels)
    assert set(labels) - set(_bold_labels(legacy['caption'])) == {
        'Data Source', 'Rebalancing', 'Liquidity Limit', 'Computed', 'Analysis ID',
        'Stock-months without a return (counted as 0%)',
        'Risk-free months filled from the 3-month T-bill / 12'}
    assert "**Delisting Strategy:** CRSP delisting returns included, then the risk-free rate until the next " \
           "rebalance" in shown['caption']
    assert "**Risk-free months filled from the 3-month T-bill / 12:** 2011-02" in shown['caption']
    assert "**Factors:** 12-1 Mo Momentum (Higher is better), ROE (Higher is better), Market Cap (Lower is better)" \
        in shown['caption']

    # Tables: holdings, then Legacy's Year-by-Year and Win/Loss headers with the period and the ETFs
    holdings, periods, win_loss = (_header(t) for t in shown['dataframe'])
    legacy_holdings = [c for c in _header(legacy['dataframe'][0])
                       if c in LEGACY_HOLDINGS_BEFORE + LEGACY_HOLDINGS_AFTER]
    assert _is_subsequence(legacy_holdings, holdings) and holdings[-2:] == ['PERMNO', 'Months Without Return']
    assert periods == period_by_period_columns(results)
    assert win_loss == win_loss_columns(results)
    assert len(_header(legacy['dataframe'][1])) == len(periods)
    assert len(_header(legacy['dataframe'][2])) == len(win_loss)
    period_rows = at.main.dataframe[1].value
    assert list(period_rows['Period'])[0] == f"{results['rebalance_dates'][0]} to {results['period_end_dates'][0]}"
    assert list(at.main.dataframe[-1].value['Period']) == list(period_rows['Period'])        # win/loss, last
    assert shown['table'][0].splitlines()[0] == legacy['table'][0].splitlines()[0]          # cohort stats
    assert [r.split(',')[0] for r in shown['table'][0].splitlines()] == \
        [r.split(',')[0] for r in legacy['table'][0].splitlines()]

    # Widgets: Legacy's, with a date picker and the ranked stocks added
    assert [s[0] for s in shown['selectbox']] == ['Rebalance date']
    assert shown['selectbox'][0][2] == results['rebalance_dates'][-1]                       # newest, as Legacy
    assert [s[0] for s in shown['slider']] == [s[0] for s in legacy['slider']]
    assert _is_subsequence(legacy['button'], shown['button'])
    # The snapshot's runs were computed in the app (no ID); this WRDS run has an ID, so it also has
    # the Add to comparison button beside its Analysis ID (the one new button in Results)
    assert set(shown['button']) - set(legacy['button']) == {
        'Rank every stock on this date', 'Add to comparison', 'Apply', 'Use these settings'}
    def uncounted(labels):          # "This session's analyses (2)": main's snapshot had two runs
        return [re.sub(r' \(\d+\)$', '', label) for label in labels]
    assert _is_subsequence(uncounted(legacy['expander']), uncounted(shown['expander']))

    # Charts: Legacy's growth chart, the period returns, Legacy's cohort chart, on dates
    growth, period_returns, cohort = shown['plotly']
    legacy_growth, legacy_cohort = legacy['plotly']
    assert [_style(t) for t in growth['data']] == [_style(t) for t in legacy_growth['data']]
    assert _layout(growth) == _layout(legacy_growth)
    assert [_style(t) for t in cohort['data']] == [_style(t) for t in legacy_cohort['data']]
    assert _layout(cohort) == _layout(legacy_cohort)
    assert [t['name'] for t in cohort['data']][:3] == ['IWM (ETF, total return)', 'Growth: IWO (ETF, total return)',
                                                      'Value: IWN (ETF, total return)']
    assert period_returns['data'][0]['type'] == 'bar'
    assert _plot_x_types(at) == ['date', 'date', 'date'] and cohort['data'][-1]['x'] == results['years']

    # The calendar-year view: Legacy's Year-by-Year table by calendar year
    at.button_group(key=f"wrds_period_view_{run['id']}").set_value('By calendar year').run()
    years = at.main.dataframe[1].value
    assert list(years.columns) == period_by_period_columns(results, 'Year', 'YoY Return')
    assert list(years['Year']) == [2010, 2011, 2012]


def test_holdings_ranked_stocks_and_csvs_of_another_date(new_session):
    at = new_session()
    run = _run_wrds(at, 'w_roe', 'w_mom_12_1', 'w_mcap')
    results = run['results']
    holdings = at.main.dataframe[0].value
    assert {'12-1 Mo Momentum %', 'ROE %', 'Market Cap ($M)', 'Weight %', 'Period Return %'} <= set(holdings.columns)
    assert holdings['Weight %'].sum() == pytest.approx(100.0)
    newest = results['rebalance_dates'][-1]
    caption = (f"**Method:** Mixing | **Holdings:** {len(holdings)} | **Portfolio return ({newest} to "
               f"{results['period_end_dates'][-1]}):** {results['yearly_returns'][-1]:.2f}%")
    assert caption in [c.value for c in at.caption]
    assert [d.proto.label for d in at.main.get('download_button')
            if d.proto.label not in ('Export settings (JSON)', 'Export this run’s settings (JSON)')] == ['Download CSV']

    # Another date: only that date's row group is read
    other = results['rebalance_dates'][3]
    at.selectbox(key=f"ranked_year_{run['id']}").set_value(other).run()
    _assert_clean(at)
    assert any(c.value.startswith("**Method:** Mixing | **Holdings:** ") and f"({other} to" in c.value
               for c in at.caption)

    # Ranked stocks on that date, with the same names and its own CSV
    at.button(key=f"wrds_rank_btn_{run['id']}").click().run()
    _assert_clean(at)
    ranked = at.main.dataframe[1].value
    assert list(ranked.columns[:6]) == ['Rank', 'Ticker', 'Name', 'Sector', 'Held', 'Score']
    assert {'ROE %', 'ROE Z-Score', 'Rank by ROE', 'Market Cap ($M)', 'PERMNO'} <= set(ranked.columns)
    assert len([d for d in at.main.get('download_button')
                if d.proto.label not in ('Export settings (JSON)', 'Export this run’s settings (JSON)')]) == 2


def test_a_reopened_wrds_id_shows_every_view_in_a_new_session(new_session):
    mine = new_session()
    run = _run_wrds(mine, 'w_roe', 'w_btp')
    _click_main_tab(mine, 'Results')      # drop the Analysis elements of the run st.rerun() interrupted
    theirs = new_session()
    _click_main_tab(theirs, 'Results')
    theirs.text_input(key='open_analysis_id').set_value(run['compute']['hash']).run()
    theirs.button(key='open_analysis_btn').click().run()
    opened = theirs.session_state['saved_runs'][0]
    _open_tab(theirs, opened['label'])
    _assert_clean(theirs)
    assert opened['label'] == 'Run 1: WRDS, Quarterly (opened)'
    assert main_area(theirs)['subheader'] == main_area(mine)['subheader']
    assert main_area(theirs)['header'][-2:] == main_area(mine)['header'][-2:]
    assert _plot_x_types(theirs) == ['date', 'date']
    assert theirs.main.dataframe[0].value.equals(mine.main.dataframe[0].value)       # the same holdings
    assert any(c.value.startswith('**Computed:** Opened from a saved analysis') for c in theirs.caption)


def test_data_viewer_is_wrds_only_and_gated_by_default(new_session, monkeypatch):
    monkeypatch.delenv('FACTOR_LAKE_WRDS_PREVIEW_APPROVED', raising=False)
    at = new_session()
    _click_main_tab(at, 'Data Viewer')
    assert any(i.value == "WRDS sample rows aren't available yet." for i in at.info)
    assert not any('Legacy data' in c.value for c in at.main.caption)
    assert not any(r.key == 'data_mode_input' for r in at.sidebar.radio)
    assert not at.get('download_button')


# The Legacy formula's first line; the WRDS formula's first line
LEGACY_FORMULA, WRDS_FORMULA = 'U = market data with Year in', 'Rebalance at month ends, '


def _formulas(at):
    """Every calculation formula on the page (the st.code blocks)."""
    return [c.value for c in at.main.code if LEGACY_FORMULA in c.value or WRDS_FORMULA in c.value]


def test_wrds_shows_the_wrds_calculation_never_the_legacy_one(new_session):
    # The Legacy formula describes the Legacy engine (annual rebalance on Next-Years_Return, its
    # delisting options, FactSet industries); WRDS mode, its runs and opened WRDS runs show the WRDS one
    # Imported here: test_calculation_preview imports this module's s3 fixture (a circular import at the top)
    from tests.unit.test_calculation_preview import outline, preview_box  # noqa: PLC0415
    at = new_session()
    at.sidebar.number_input(key='wrds_start_year_input').set_value(2010).run()
    at.sidebar.number_input(key='wrds_end_year_input').set_value(2012).run()
    _click_main_tab(at, 'Analysis')
    [empty] = _formulas(at)
    assert empty.startswith(WRDS_FORMULA) and '[select at least one factor]' in empty
    at.button(key='factor_add_w_roe').click().run()
    run = _run_wrds(at)
    # Results: the results first, then the run's calculation, collapsed
    shown = outline(at)
    assert shown.index('Performance Summary') < shown.index(SAVED_LABEL) < shown.index('Holdings and Ranks')
    preview_box(at, SAVED_LABEL)
    saved = run['calculation_preview']['formula']
    # (AppTest also keeps the Analysis tab's elements of the run that st.rerun() interrupted)
    assert set(_formulas(at)) == {saved} and saved.startswith(WRDS_FORMULA)
    assert 'Sleeve[ROE]' in saved and 'Quarterly (Mar, Jun, Sep, Dec)' in saved
    # The guard: a WRDS run never gets the Legacy formula, even from a stored Legacy one
    legacy = build_calculation_preview(run['settings'], run['factor_labels'], {})
    assert preview_for_run({**run, 'calculation_preview': legacy})['formula'] == saved
    assert preview_for_run({k: v for k, v in run.items() if k != 'calculation_preview'})['formula'] == saved
    _click_main_tab(at, 'Analysis')
    preview_box(at, PREVIEW_LABEL)
    assert set(_formulas(at)) == {saved}                            # the same selections, the same calculation
    # Opened in another session from its ID: the calculation of its stored job
    theirs = new_session()
    _click_main_tab(theirs, 'Results')
    theirs.text_input(key='open_analysis_id').set_value(run['compute']['hash']).run()
    theirs.button(key='open_analysis_btn').click().run()
    _open_tab(theirs, theirs.session_state['saved_runs'][0]['label'])
    assert set(_formulas(theirs)) == {saved}
    for app in (at, theirs):
        assert not any(LEGACY_FORMULA in c.value for c in app.main.code)
        _assert_clean(app)


# ---------------------------------------------------------------------------
# Legacy's Results tab is exactly as on main
# ---------------------------------------------------------------------------

def test_legacy_results_tab_renders_exactly_as_on_main(monkeypatch):
    # Calculation visibility is an intentional addition covered by its own AppTests.
    # Keep comparing every pre-existing result metric, table, chart and control.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'app'))
    # Import the app's bare modules (the isolated Legacy harness reuses them across tests) before
    # anything is patched: a module first imported while app.calculation_preview holds the stub would
    # bind the stub, and keep it after this test, hiding the preview from later tests.
    for name in ('streamlit_app', 'components.results_tab', 'components.wrds_results'):
        importlib.import_module(name)
    for name in ('streamlit_app', 'components.results_tab', 'components.wrds_results', 'app.calculation_preview'):
        monkeypatch.setattr(f'{name}.render_calculation_preview', lambda *args, **kwargs: None)
    expected = json.loads((FIXTURES / 'legacy_results_render_main.json').read_text(encoding='utf-8'))
    actual = json.loads(json.dumps(legacy_results_snapshot(), sort_keys=True))
    # The changes: the main tab bar's new Compare and Scoreboard tabs, right after Results (and its
    # run tabs). Everything else, including every other tab, is compared with main's snapshot unchanged.
    for step, render in actual.items():
        assert render['tabs'].count('Compare') == 1 and render['tabs'].count('Scoreboard') == 1, step
        assert render['tabs'].index('Compare') == render['tabs'].index('Data Viewer') - 2, step
        assert render['tabs'].index('Scoreboard') == render['tabs'].index('Data Viewer') - 1, step
        render['tabs'].remove('Compare')
        render['tabs'].remove('Scoreboard')
    # The Saved analyses panel: beside the runs, it shows the boxes main drew above them (and
    # Import settings). Take it out of both, after checking each of its items is one main showed.
    for step, render in actual.items():
        assert 'Use these settings' in render['button'] and 'Apply' in render['button'], step
        panel = without_strategy_controls(render.pop('panel'))
        assert panel['expander'][0] == 'Open a saved analysis', step
        expected[step] = moved_to_panel(expected[step], panel)
    actual = {step: without_strategy_controls(render) for step, render in actual.items()}
    # Text, widgets and table cells must be equal; numbers to the Lambda check's relative 1e-9
    # (main's snapshot was rendered on Windows, CI renders on Linux)
    difference, where = max_difference(comparable(actual), comparable(expected))
    assert difference <= TOLERANCE, f"{where} differs from main's rendering (relative difference {difference:.2e})"


# ---------------------------------------------------------------------------
# Factor Risk
# ---------------------------------------------------------------------------

def test_factor_risk_table_and_caption():
    risk = {'months': 40, 'newey_west_lag': 3, 'first_month': '2010-01', 'last_month': '2013-04',
            'factors': [{'factor': f, 'exposure': 0.1234 * i, 't_stat': -1.987 * i}
                        for i, f in enumerate(FACTOR_COLUMNS)]}
    table = factor_risk_table(risk)
    assert list(table.columns) == ['Factor', 'Exposure', 't-stat']
    assert list(table['Factor']) == ['Market', 'Size (SMB)', 'Value (HML)', 'Profitability (RMW)', 'Investment (CMA)',
                                     'Momentum (UMD)']
    assert list(table['Exposure'])[:3] == [0.0, 0.12, 0.25] and list(table['t-stat'])[:3] == [0.0, -1.99, -3.97]
    assert factor_risk_caption(risk).startswith('Monthly returns after costs minus the risk-free rate, regressed on '
                                                'the Fama-French five factors and momentum, 2010-01 to 2013-04 '
                                                '(40 months). t-stats use Newey-West standard errors (3 lags)')


def _factor_risk_shown(at):
    """The Factor Risk section's elements as shown, or {} when it is hidden."""
    render = main_area(at)
    if 'Factor Risk' not in render['header']:
        return {}
    return {'caption': [c for c in render['caption']
                        if c.startswith('Monthly returns after costs') or c == FACTOR_RISK_SIZE_NOTE],
            'metric': [m for m in render['metric'] if m[0] in ('Alpha (annualized)', 'Alpha t-stat', 'R²', 'Months')],
            'dataframe': [d for d in render['dataframe'] if d.startswith('Factor,Exposure,t-stat')],
            'markdown': [m for m in render['markdown'] if m.startswith('**') and 'alpha' in m]}


def test_factor_risk_shows_the_saved_numbers_and_opens_the_same_in_a_new_session(new_session):
    mine = new_session()
    run = _run_wrds(mine, 'w_roe', 'w_btp')
    risk = run['results']['factor_risk']
    assert risk['months'] == 36 and risk['first_month'] == '2010-01'
    expected = {k: v for k, v in _factor_risk_parts(risk).items() if k != 'header'}
    # Size is in the table, with the note under it, but never in the plain-language line
    assert 'Size (SMB)' in expected['dataframe'][0] and 'cap' not in expected['markdown'][0]
    assert _factor_risk_shown(mine) == expected

    theirs = new_session()
    _click_main_tab(theirs, 'Results')
    theirs.text_input(key='open_analysis_id').set_value(run['compute']['hash']).run()
    theirs.button(key='open_analysis_btn').click().run()
    _open_tab(theirs, theirs.session_state['saved_runs'][0]['label'])
    _assert_clean(theirs)
    assert theirs.session_state['saved_runs'][0]['results']['factor_risk'] == risk
    assert _factor_risk_shown(theirs) == expected


@pytest.mark.parametrize('saved', ['too_short', 'saved_before_factor_risk'])
def test_factor_risk_is_hidden_without_a_regression(new_session, saved):
    at = new_session()
    run = _run_wrds(at, 'w_roe')
    if saved == 'too_short':
        run['results']['factor_risk'] = None
    else:
        del run['results']['factor_risk']
    _click_main_tab(at, 'Results')
    _assert_clean(at)
    assert _factor_risk_shown(at) == {} and 'Advanced Backtest Statistics' in main_area(at)['header']
    assert FACTOR_RISK_SIZE_NOTE not in main_area(at)['caption']
