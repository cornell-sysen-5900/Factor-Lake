"""
PROJECT: Factor-Lake Portfolio Analysis
MODULE: app/vol_target_ui.py
PURPOSE: What the app says about volatility targeting: the sidebar's widgets, options and
         captions, the Results header line, tiles and tables. Text and tables only, no
         Streamlit calls.

The settings, their choices and their meaning are src/wrds_vol_target.py's; nothing here
repeats a rule. A run has settings['vol_target'] only when it is on.
"""

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.wrds_calendar import FREQUENCY_LABELS
from src.wrds_vol_target import (
    DEFAULT_VOL_TARGET,
    MAX_BORROW_SPREAD_BPS,
    MAX_LEVERAGES,
    describe_vol_target,
    job_vol_target,
)

# Sidebar widgets (WRDS mode only), all with their defaults
ON_KEY = "wrds_vol_target_on_input"
TARGET_KEY = "wrds_vol_target_pct_input"
WINDOW_KEY = "wrds_vol_window_input"
ESTIMATOR_KEY = "wrds_vol_estimator_input"
LEVERAGE_KEY = "wrds_vol_max_leverage_input"
SPREAD_KEY = "wrds_vol_spread_input"
TARGET_RANGE = (5, 40)
WINDOW_OPTIONS = {'21 days (1 month)': 21, '63 days (3 months)': 63, '100 days': 100,
                  '126 days (6 months)': 126, '252 days (1 year)': 252}
ESTIMATOR_OPTIONS = {'Sample': 'sample', 'EWMA': 'ewma'}
LEVERAGE_OPTIONS = {f"{v:.1f}x": v for v in MAX_LEVERAGES}
DEFAULTS = {
    ON_KEY: False,
    TARGET_KEY: int(DEFAULT_VOL_TARGET['target_pct']),
    WINDOW_KEY: next(k for k, v in WINDOW_OPTIONS.items() if v == DEFAULT_VOL_TARGET['window_days']),
    ESTIMATOR_KEY: next(k for k, v in ESTIMATOR_OPTIONS.items() if v == DEFAULT_VOL_TARGET['estimator']),
    LEVERAGE_KEY: next(k for k, v in LEVERAGE_OPTIONS.items() if v == DEFAULT_VOL_TARGET['max_leverage']),
    SPREAD_KEY: int(DEFAULT_VOL_TARGET['borrow_spread_bps']),
}
MAX_SPREAD_BPS = int(MAX_BORROW_SPREAD_BPS)

ON_HELP = (
    "Scales the whole portfolio up or down at each rebalance so its expected volatility matches your target. "
    "The stocks and their weights stay the strategy's; only how much of the money is in them changes. "
    "The exposure is the target divided by the portfolio's volatility estimated from its stocks' daily "
    "returns before the rebalance, up to the leverage cap. The rest is cash earning the risk-free rate, or "
    "money borrowed at the risk-free rate plus the spread.")
TARGET_HELP = "The annual volatility the portfolio aims for. Russell 2000 stocks usually run at 20-25%."
WINDOW_HELP = ("How many trading days of daily returns, up to the rebalance date, estimate the volatility. "
               "Shorter reacts faster; longer is steadier.")
ESTIMATOR_HELP = ("Sample: every day of the window counts the same. EWMA: recent days count more "
                  "(RiskMetrics, decay 0.94).")
LEVERAGE_HELP = ("The most the portfolio may hold in stocks, as a multiple of its value. 1.0x never borrows "
                 "(it only cuts risk); 2.0x is the usual margin limit.")
SPREAD_HELP = "What borrowing costs above the risk-free rate, in basis points a year (used only above 1.0x)."
NO_LIQUIDITY_CAPTION = ("Volatility targeting can't be combined with a liquidity limit yet: set Liquidity Limit "
                        "to No limit.")
NO_VOL_TARGET_CAPTION = "Turn Volatility Targeting off to set a liquidity limit."


def settings_from_widgets(on: bool, target: float, window_label: str, estimator_label: str,
                          leverage_label: str, spread: float) -> Optional[Dict[str, Any]]:
    """The run's vol_target from the sidebar's widgets, normalized; None when it is off."""
    if not on:
        return None
    return job_vol_target({'target_pct': float(target), 'window_days': WINDOW_OPTIONS[window_label],
                           'estimator': ESTIMATOR_OPTIONS[estimator_label],
                           'max_leverage': LEVERAGE_OPTIONS[leverage_label], 'borrow_spread_bps': float(spread)})


def widget_values(vol_target: Any) -> Dict[str, Any]:
    """The sidebar's widgets for saved settings' vol_target (off, at the defaults, without one)."""
    vt = job_vol_target(vol_target)
    if vt is None:
        return dict(DEFAULTS)
    return {ON_KEY: True, TARGET_KEY: int(vt['target_pct']) if float(vt['target_pct']).is_integer()
            else vt['target_pct'],
            WINDOW_KEY: next(k for k, v in WINDOW_OPTIONS.items() if v == vt['window_days']),
            ESTIMATOR_KEY: next(k for k, v in ESTIMATOR_OPTIONS.items() if v == vt['estimator']),
            LEVERAGE_KEY: next(k for k, v in LEVERAGE_OPTIONS.items() if v == vt['max_leverage']),
            SPREAD_KEY: int(vt['borrow_spread_bps']) if float(vt['borrow_spread_bps']).is_integer()
            else vt['borrow_spread_bps']}


def sidebar_caption(vol_target: Optional[Dict[str, Any]], frequency: Optional[str]) -> str:
    """The line under the sidebar's settings: when the exposure is reset."""
    if vol_target is None:
        return "The portfolio is always fully invested in its stocks."
    label = FREQUENCY_LABELS.get(frequency, frequency or '').lower()
    advice = ("" if frequency == 'monthly' else
              " A volatility estimate is good for a few weeks, so monthly rebalancing tracks the target most "
              "closely.")
    return f"The exposure is reset at each {label} rebalance and held until the next.{advice}"


def results_line(settings: Dict[str, Any]) -> Optional[str]:
    """The Results header's caption for a run with volatility targeting; None without it."""
    if settings.get('vol_target') is None:
        return None
    return f"**Volatility Target:** {describe_vol_target(settings['vol_target'])}"


def results_title(block: Dict[str, Any]) -> str:
    """The heading of a run's volatility targeting section."""
    return f"**Volatility Targeting: {describe_vol_target({k: block[k] for k in DEFAULT_VOL_TARGET})}**"


def _pct(value: Optional[float]) -> str:
    return '–' if value is None else f"{value:.1%}"


def results_tiles(block: Optional[Dict[str, Any]]) -> List[Tuple[str, str, str]]:
    """(label, value, help) of the Results tab's volatility targeting tiles; [] for a run without it."""
    if not block:
        return []
    cap = block['max_leverage']
    return [
        ("Realized Volatility", _pct(block['realized_vol']),
         f"The portfolio's annualized volatility from its daily returns over the whole run, against the "
         f"{block['target_pct']:g}% target."),
        ("Without Targeting", _pct(block['unscaled_realized_vol']),
         "The same strategy's realized volatility, always fully invested."),
        ("Avg Exposure", f"{block['avg_exposure']:.2f}x",
         f"The share of the portfolio's value in stocks, averaged over the rebalances "
         f"(from {block['min_exposure']:.2f}x to {block['max_exposure']:.2f}x)."),
        ("Rebalances at Cap", f"{block['periods_at_cap']} of {len(block['exposure'])}",
         f"Rebalances where the exposure was cut to the {cap:.1f}x cap."),
        ("Borrowing Cost", f"${block['borrow_cost_total']:,.2f}",
         f"Paid above the risk-free rate on money borrowed for exposure above 1.0x "
         f"(spread {block['borrow_spread_bps']:g} bps a year)."),
    ]


def comparison_table(results: Dict[str, Any]) -> pd.DataFrame:
    """CAGR, volatility, Sharpe, max drawdown and final value, with and without volatility targeting."""
    block, unscaled = results['vol_target'], results['vol_target']['unscaled']
    rows = [('CAGR', results['cagr'], unscaled['cagr']),
            ('Volatility (annualized)', results['vol_raw_portfolio'], unscaled['vol']),
            ('Sharpe', results['sharpe_portfolio'], unscaled['sharpe']),
            ('Max Drawdown', results['max_drawdown_portfolio'], unscaled['max_drawdown'])]
    table = pd.DataFrame({
        'Metric': [r[0] for r in rows] + ['Final Value'],
        f"With Target ({block['target_pct']:g}%)": [f"{r[1]:.4f}" if r[0] == 'Sharpe' else f"{r[1]:.2%}"
                                                    for r in rows] + [f"${results['final_value']:,.2f}"],
        'Without Targeting': [f"{r[2]:.4f}" if r[0] == 'Sharpe' else f"{r[2]:.2%}" for r in rows]
        + [f"${unscaled['final_value']:,.2f}"],
    })
    return table


def yearly_table(block: Dict[str, Any]) -> pd.DataFrame:
    """Each calendar year's realized volatility, with and without targeting, against the target."""
    rows = block['yearly_realized_vol']
    return pd.DataFrame({
        'Year': [r['year'] for r in rows],
        'Trading Days': [r['days'] for r in rows],
        'Target': [f"{block['target_pct']:g}%"] * len(rows),
        'Realized Volatility': [_pct(r['realized_vol']) for r in rows],
        'Without Targeting': [_pct(r['unscaled_realized_vol']) for r in rows],
    })


def rebalance_table(block: Dict[str, Any]) -> pd.DataFrame:
    """One row per rebalance: the estimated volatility, the exposure and whether it hit the cap."""
    fallback = set(block['fallback_dates'])
    return pd.DataFrame({
        'Rebalance Date': block['rebalance_dates'],
        'Estimated Volatility': [('no estimate (1.0x)' if d in fallback else '–') if v is None else f"{v:.1%}"
                                 for d, v in zip(block['rebalance_dates'], block['est_vol'])],
        'Exposure': [f"{k:.2f}x" for k in block['exposure']],
        'At Cap': ['yes' if c else '' for c in block['at_cap']],
    })
