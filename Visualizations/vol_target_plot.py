"""
PROJECT: Factor-Lake Portfolio Analysis
MODULE: Visualizations/vol_target_plot.py
PURPOSE: Volatility targeting's chart: realized volatility against the target, and the exposure.
VERSION: 1.0.0

Two panels on one date axis (not two y scales on one panel): above, the target, the
portfolio's realized volatility over the last 3 months with and without targeting, and the
volatility estimated at each rebalance; below, the exposure each rebalance set, held until
the next, with the leverage cap and 1.0x marked. The colors are the app's (portfolio blue,
comparison orange, as Legacy's growth chart), the reference lines neutral gray; the
comparison is also dashed, so it is not told apart by color alone.
"""

from typing import Any, Dict

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from Visualizations.portfolio_growth_plot import date_axis

PORTFOLIO, COMPARISON, REFERENCE = '#1f77b4', '#ff7f0e', '#6b6b6b'
PERCENT_HOVER = '%{fullData.name}: %{y:.1f}%<extra></extra>'
EXPOSURE_HOVER = '%{fullData.name}: %{y:.2f}x<extra></extra>'


def _percent(values):
    return [None if v is None else v * 100.0 for v in values]


def plot_vol_target(block: Dict[str, Any]) -> go.Figure:
    """The chart of a result's vol_target block (src/wrds_vol_target.vol_target_summary)."""
    months, rebalances = block['monthly_dates'], block['rebalance_dates']
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.08,
                        subplot_titles=('Volatility (annualized, last 3 months)',
                                        'Exposure (share of value in stocks)'))
    target = block['target_pct']
    fig.add_trace(go.Scatter(x=[rebalances[0], months[-1]], y=[target, target], name=f'Target ({target:g}%)',
                             mode='lines', line=dict(color=REFERENCE, width=2, dash='dash'),
                             legendrank=1, hovertemplate=PERCENT_HOVER), row=1, col=1)
    fig.add_trace(go.Scatter(x=months, y=_percent(block['realized_vol_3m']), name='With targeting',
                             mode='lines', line=dict(color=PORTFOLIO, width=2), connectgaps=False,
                             legendrank=2, hovertemplate=PERCENT_HOVER), row=1, col=1)
    fig.add_trace(go.Scatter(x=months, y=_percent(block['unscaled_realized_vol_3m']), name='Without targeting',
                             mode='lines', line=dict(color=COMPARISON, width=2, dash='dot'), connectgaps=False,
                             legendrank=3, hovertemplate=PERCENT_HOVER), row=1, col=1)
    fig.add_trace(go.Scatter(x=rebalances, y=_percent(block['est_vol']), name='Estimated at rebalance',
                             mode='markers', marker=dict(color=REFERENCE, size=8, symbol='circle-open',
                                                         line=dict(width=2)),
                             legendrank=4, hovertemplate=PERCENT_HOVER), row=1, col=1)
    # The exposure holds from each rebalance to the next: a step, extended to the last month end
    fig.add_trace(go.Scatter(x=list(rebalances) + [months[-1]], y=list(block['exposure']) + [block['exposure'][-1]],
                             name='Exposure', mode='lines', line=dict(color=PORTFOLIO, width=2, shape='hv'),
                             legendrank=5, hovertemplate=EXPOSURE_HOVER), row=2, col=1)
    for level, dash, name in ((block['max_leverage'], 'dot', f"Cap ({block['max_leverage']:.1f}x)"),
                              (1.0, 'dash', 'Fully invested (1.0x)')):
        if name.startswith('Cap') and level == 1.0:
            continue                      # a 1.0x cap is the fully invested line
        fig.add_trace(go.Scatter(x=[rebalances[0], months[-1]], y=[level, level], name=name, mode='lines',
                                 line=dict(color=REFERENCE, width=1, dash=dash), legendrank=6,
                                 hovertemplate=EXPOSURE_HOVER), row=2, col=1)
    fig.update_layout(
        title=dict(text='<b>Volatility Targeting</b>', font=dict(size=14)),
        height=660,
        hovermode='x unified',
        # Below the date axis, clear of its year labels
        legend=dict(orientation='h', x=0.0, y=-0.16, xanchor='left', yanchor='top'),
        margin=dict(t=80, b=120),
    )
    fig.update_yaxes(title=dict(text='Volatility (%)', font=dict(size=12)), ticksuffix='%', rangemode='tozero',
                     showgrid=True, griddash='dash', row=1, col=1)
    fig.update_yaxes(title=dict(text='Exposure (x)', font=dict(size=12)), ticksuffix='x', rangemode='tozero',
                     showgrid=True, griddash='dash', row=2, col=1)
    fig = date_axis(fig, font_size=12)
    fig.update_xaxes(title=None, row=1, col=1)
    return fig
