"""
PROJECT: Factor-Lake Portfolio Analysis
MODULE: app/components/wrds_results.py
PURPOSE: Results of a WRDS run, shown like Legacy's: the same sections, order, titles, widgets,
         tables and charts, drawn by Legacy's own render functions (results_tab.py) with the
         WRDS result passed in the shape they expect. WRDS adds the period returns chart,
         the calendar-year view, the ranked stocks of a rebalance date and Factor Risk.
VERSION: 3.0.0

Everything comes from the run's snapshot (and, for holdings, the run's holdings file in
S3, read one date at a time), never from the live sidebar. See DOCS/WRDS_MODE_DESIGN.md,
section 8.
"""

from typing import Any, Dict

import pandas as pd
import streamlit as st

from app import liquidity_ui, rank_weight_ui, vol_target_ui
from app.calculation_preview import preview_for_run, render_calculation_preview
from app.streamlit_utils import describe_compute, load_wrds_holdings, run_wrds_ranked
from app.wrds_tables import (
    FACTOR_RISK_SIZE_NOTE,
    FREQUENCY_LABELS,
    benchmark_label,
    calendar_year_results,
    factor_risk_caption,
    factor_risk_table,
    frequency_caption,
    holdings_display_table,
    period_by_period_columns,
    period_label,
    ranked_display_table,
    result_notes,
    short_benchmark,
    table_number_formats,
    win_loss_columns,
)
from components.results_tab import (
    _build_wealth_series,
    _pick_rebalance,
    _render_advanced_stats_grid,
    _render_cohort_analysis_section,
    _render_growth_plot,
    _render_header_captions,
    _render_holdings_caption,
    _render_holdings_dataframe,
    _render_summary_metrics,
    _render_win_loss_ledger,
    _render_year_by_year_table,
)
from src.factor_risk import describe_factor_risk
from Visualizations.vol_target_plot import plot_vol_target
from Visualizations.wrds_plots import plot_wrds_period_returns

WRDS_DELISTING = "CRSP delisting returns included, then the risk-free rate until the next rebalance"
# The RF Rate Source tile's text; the result's full description is in its tooltip
RISK_FREE_LABEL = "Fama-French 1-month T-bill"


def render_wrds_results(run: Dict[str, Any]) -> None:
    """One WRDS run, section by section as Legacy's render_results_tab."""
    results, settings = run['results'], run['settings']
    frequency = FREQUENCY_LABELS.get(results['frequency'], results['frequency'])
    names = {role: benchmark_label(results, role) for role in ('benchmark', 'value', 'growth')}
    dates = results['rebalance_dates']

    # 1. Header Information
    _render_header_captions(
        run,
        data_source=f"**Data Source:** WRDS | **Rebalancing:** {frequency} "
                    f"({len(dates)} rebalances, {dates[0]} to {dates[-1]})",
        delisting=WRDS_DELISTING,
    )

    # 2. Performance Summary
    st.subheader("Performance Summary")
    _render_summary_metrics(results, settings,
                            outperformance_help=f"Against the same initial AUM invested in {names['benchmark']}.")
    total_delisted = results.get('total_delisted_positions', 0)
    if total_delisted > 0:
        st.caption(f"**Delisted positions encountered:** {total_delisted}")
    for note in result_notes(results):
        st.caption(note)
    # What the liquidity limit left in cash (runs with one): tiles, then every rebalance's counts
    if tiles := liquidity_ui.results_tiles(results.get('liquidity_limit')):
        st.write(liquidity_ui.results_title(results['liquidity_limit']))
        for column, (label, value, help_text) in zip(st.columns(len(tiles)), tiles):
            column.metric(label, value, help=help_text)
        with st.expander("Positions capped at each rebalance", expanded=False,
                         key=f"wrds_liquidity_expander_{run['id']}"):
            st.dataframe(liquidity_ui.capped_table(results['liquidity_limit']), hide_index=True, width='stretch')
    # Volatility targeting (runs with it): tiles, with and without it, the chart, and the tables
    if results.get('vol_target'):
        _render_vol_target(run)
    # The WRDS engine's calculation for this run's job, collapsed below the results (saved with the
    # run; opened runs: their stored job)
    render_calculation_preview(preview_for_run(run), saved=True)
    st.divider()

    # 3. Holdings bought at each rebalance date
    st.subheader("Holdings and Ranks")
    _render_holdings(run)
    st.divider()

    # 4. Growth plot, then each period's return
    st.subheader("Portfolio Growth Over Time")
    _render_growth_plot(results, settings, run['factor_labels'], names=names, dates=True)
    st.plotly_chart(plot_wrds_period_returns(results['period_end_dates'], results['yearly_returns'],
                                             results['benchmark_returns'], names['benchmark'], frequency),
                    width="stretch")
    st.divider()

    # 5. Period-by-Period Performance
    st.subheader("Period-by-Period Performance")
    _render_period_table(run, frequency)
    st.divider()

    # 6. Top vs Bottom Cohort Analysis, at the run's frequency on its dates (a run without
    # factors holds the whole filter: there is nothing to rank into cohorts)
    if run['factors']:
        initial = float(settings['initial_aum'])
        _render_cohort_analysis_section(
            run,
            n_years=len(results['yearly_returns']) / int(results['periods_per_year']),
            chart=dict(benchmark_returns=_build_wealth_series(results['benchmark_returns'], initial),
                       benchmark_label=names['benchmark'], growth_label=names['growth'],
                       value_label=names['value'], dates=True),
        )
        st.divider()

    # 7. Advanced Backtest Statistics
    st.header("Advanced Backtest Statistics")
    st.caption(frequency_caption(results))
    _render_advanced_stats_grid(results, index=short_benchmark(results, 'benchmark'), period=frequency,
                                rf_label=RISK_FREE_LABEL)
    st.divider()

    # 8. Factor Risk: only for results that have it (not too short, not saved before it existed)
    if results.get('factor_risk'):
        _render_factor_risk(results['factor_risk'])
        st.divider()

    # 9. Win/Loss Summary, one row per period
    st.header(f"{frequency} Win/Loss Summary")
    _render_win_loss_ledger(results, columns=win_loss_columns(results),
                            period=lambda c: period_label(c['period_start'], c['period_end']))
    st.divider()


def _render_vol_target(run: Dict[str, Any]) -> None:
    """A run's volatility targeting: what it did to the volatility, the returns and the exposure."""
    results = run['results']
    block = results['vol_target']
    st.write(vol_target_ui.results_title(block))
    tiles = vol_target_ui.results_tiles(block)
    for column, (label, value, help_text) in zip(st.columns(len(tiles)), tiles):
        column.metric(label, value, help=help_text)
    st.dataframe(vol_target_ui.comparison_table(results), hide_index=True, width='stretch')
    st.plotly_chart(plot_vol_target(block), width='stretch', key=f"wrds_vol_target_chart_{run['id']}")
    with st.expander("Realized volatility by year", expanded=False, key=f"wrds_vol_yearly_{run['id']}"):
        st.dataframe(vol_target_ui.yearly_table(block), hide_index=True, width='stretch')
    with st.expander("Exposure at each rebalance", expanded=False, key=f"wrds_vol_rebalances_{run['id']}"):
        st.dataframe(vol_target_ui.rebalance_table(block), hide_index=True, width='stretch')


def _render_factor_risk(risk: Dict[str, Any]) -> None:
    """Alpha and R-squared, each factor's exposure and t-stat, and a plain-language line (src/factor_risk.py)."""
    st.header("Factor Risk")
    st.caption(factor_risk_caption(risk))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Alpha (annualized)", f"{risk['alpha_annual']:+.2%}",
              help="The regression's intercept: the monthly return the factors do not explain, x 12.")
    c2.metric("Alpha t-stat", f"{risk['alpha_t']:.2f}")
    c3.metric("R²", f"{risk['r_squared']:.2f}",
              help="The share of the monthly excess return's variance the factors explain.")
    c4.metric("Months", f"{risk['months']}")
    st.dataframe(factor_risk_table(risk), width="stretch", hide_index=True,
                 column_config={'Exposure': st.column_config.NumberColumn(format="%.2f"),
                                't-stat': st.column_config.NumberColumn(format="%.2f")})
    st.caption(FACTOR_RISK_SIZE_NOTE)
    st.markdown(f"**{describe_factor_risk(risk)}**")


def _labels(run: Dict[str, Any]) -> Dict[str, str]:
    """Factor column -> display name."""
    return dict(zip(run['factors'], run['factor_labels']))


def _render_holdings(run: Dict[str, Any]) -> None:
    """
    The stocks held from the picked rebalance date (only that date is read from S3), as
    Legacy's holdings table, then every stock ranked on that date.
    """
    results, labels = run['results'], _labels(run)
    dates = list(results['rebalance_dates'])
    date = _pick_rebalance(run, "Rebalance date", dates)
    i = dates.index(date)
    period, period_return = period_label(date, results['period_end_dates'][i]), results['yearly_returns'][i]
    holdings = results.get('holdings') or {}
    raw = None
    if date not in holdings.get('dates', []):
        _render_holdings_caption(results, 0, period, period_return, index=i)
        st.info("The backtest held no stocks on this date; the money earned the risk-free rate.")
    else:
        try:
            raw = load_wrds_holdings(holdings['file'], holdings['dates'].index(date), date)
        except Exception as e:
            st.error(f"Could not read the holdings for {date}: {e}")
            raw = None
        if raw is not None:
            table = holdings_display_table(raw, run['factors'], labels)
            _render_holdings_caption(results, len(table), period, period_return, index=i)
            if note := rank_weight_ui.holdings_note(run['settings'], results['factor_combination']):
                st.caption(note)
            contributions = rank_weight_ui.factor_contributions(raw, run['factors'], labels)
            if contributions is not None:
                st.markdown(f"**{rank_weight_ui.CONTRIBUTIONS_TITLE}** ({date})")
                st.dataframe(contributions, hide_index=True,
                             column_config={rank_weight_ui.CONTRIBUTION_HEADERS[2]:
                                            st.column_config.NumberColumn(format="%.2f")})
            _render_holdings_dataframe(run, table, table_number_formats(table, run['factors'], labels),
                                       f"holdings_{date}.csv")

    if not run['factors']:          # every stock in the filter is held, unranked
        return
    with st.expander("All ranked stocks on this date", expanded=False, key=f"wrds_ranked_expander_{run['id']}"):
        st.caption("Every stock the strategy could buy on this date, ranked by the composite score "
                   "(the mean of the factors' z-scores). Computed in AWS Lambda.")
        ranked_key = f"wrds_ranked_{run['id']}"
        if st.button("Rank every stock on this date", key=f"wrds_rank_btn_{run['id']}"):
            try:
                with st.spinner("Ranking the stocks in AWS Lambda..."):
                    rows, info = run_wrds_ranked(run, date[:7])
                st.session_state[ranked_key] = {'date': date, 'rows': rows, 'compute': info}
            except Exception as e:
                st.error(f"Ranked List Error: {e}")
        ranked = st.session_state.get(ranked_key)
        if ranked and ranked['date'] == date:
            rows = ranked['rows']
            if run['settings'].get('liquidity_limit') is not None:
                # What is held depends on the portfolio's value, which only the run's holdings know
                held = raw if raw is not None else pd.DataFrame({'permno': [], 'weight': []})
                rows = liquidity_ui.ranked_with_holdings(rows, held)
            table = ranked_display_table(rows, run['factors'], labels, results['factor_combination'])
            st.caption(f"**Ranked stocks:** {len(table)} | **Held:** {int(table['Held'].sum())} | "
                       f"Ranking {describe_compute(ranked['compute'])}.")
            _render_holdings_dataframe(run, table, table_number_formats(table, run['factors'], labels),
                                       f"ranked_{date}.csv", csv_key="wrds_ranked_csv")


def _render_period_table(run: Dict[str, Any], frequency: str) -> None:
    """Legacy's Year-by-Year table with one row per period, or per calendar year."""
    results = run['results']
    view = st.segmented_control("View", options=["By period", "By calendar year"], default="By period",
                                key=f"wrds_period_view_{run['id']}", label_visibility="collapsed")
    if view == "By calendar year":
        years, by_year = calendar_year_results(results)
        st.caption(f"Each calendar year's {frequency.lower()} periods compounded. The first year starts at "
                   f"{results['years'][0]} and the last ends at {results['years'][-1]}, so they can be partial.")
        _render_year_by_year_table(by_year, periods=years,
                                   columns=period_by_period_columns(results, 'Year', 'YoY Return'))
    else:
        n = len(results['yearly_returns'])
        periods = [period_label(s, e) for s, e in zip(results['rebalance_dates'][:n], results['period_end_dates'][:n])]
        _render_year_by_year_table(results, periods=periods, columns=period_by_period_columns(results))
