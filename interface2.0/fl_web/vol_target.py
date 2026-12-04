"""
Volatility targeting in Interface 2.0: the sidebar's state, and what Results shows.

The rules are the backtest Lambda's (src/wrds_vol_target.py) and the words are the
Streamlit app's (app/vol_target_ui.py); tests/test_vol_target.py compares both. A job has
vol_target only when it is on, so every other job keeps its saved-result ID.

Volatility targeting and a liquidity limit cannot be combined yet. As in the Streamlit
app, whichever is set first stays: while volatility targeting is on, the liquidity limit
is not used (its choice is remembered), and while a liquidity limit is set, the switch
stays off.
"""

import math
from typing import Any, Dict, List, Optional

from fl_web import catalog, svg_charts

STATE_FIELDS = {
    "target_pct": "vol_target_pct",
    "window_days": "vol_window_days",
    "estimator": "vol_estimator",
    "max_leverage": "vol_max_leverage",
    "borrow_spread_bps": "vol_borrow_spread_bps",
}
NO_VALUE = "\u2013"


# ---- Sidebar ---------------------------------------------------------------------------


def settings_from_state(st: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The run's vol_target from the sidebar's state; None when it is off."""
    if not st.get("vol_target_on"):
        return None
    return {field: st[key] for field, key in STATE_FIELDS.items()}


def state_from_settings(vol_target: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The sidebar's state for a job's vol_target: off, at the defaults, without one (older files too)."""
    values = vol_target if isinstance(vol_target, dict) else catalog.DEFAULT_VOL_TARGET
    return {"vol_target_on": isinstance(vol_target, dict),
            **{key: values[field] for field, key in STATE_FIELDS.items()}}


def blocked(st: Dict[str, Any]) -> bool:
    """A liquidity limit is set, so the switch is off and cannot be turned on."""
    return not st.get("vol_target_on") and st.get("liquidity_limit") is not None


def sidebar_caption(vol_target: Optional[Dict[str, Any]], frequency: Optional[str]) -> str:
    """The line under the settings: when the exposure is reset."""
    if vol_target is None:
        return catalog.VOL_OFF_CAPTION
    label = catalog.WRDS_FREQUENCY_LABELS.get(frequency, frequency or "").lower()
    advice = ("" if frequency == "monthly" else
              " A volatility estimate is good for a few weeks, so monthly rebalancing tracks the target most "
              "closely.")
    return f"The exposure is reset at each {label} rebalance and held until the next.{advice}"


def sidebar_context(st: Dict[str, Any]) -> Dict[str, Any]:
    """What the sidebar template needs to draw the section."""
    is_blocked = blocked(st)
    return {
        "blocked": is_blocked,
        "caption": (catalog.VOL_NO_LIQUIDITY_CAPTION if is_blocked
                    else sidebar_caption(settings_from_state(st), st.get("frequency"))),
        "liquidity_caption": (catalog.VOL_NO_VOL_TARGET_CAPTION
                              if st.get("vol_target_on") and st.get("liquidity_limit") is not None else ""),
        "target_range": catalog.VOL_TARGET_SIDEBAR_RANGE,
        "windows": list(catalog.VOL_WINDOW_LABELS.items()),
        "estimators": list(catalog.VOL_ESTIMATOR_LABELS.items()),
        "leverages": [(value, f"{value:.1f}x") for value in catalog.VOL_MAX_LEVERAGES],
        "max_spread": int(catalog.VOL_MAX_BORROW_SPREAD_BPS),
        "spread_disabled": float(st.get("vol_max_leverage") or 0) <= 1.0,
        "help": {"on": catalog.VOL_TARGET_ON_HELP, "target": catalog.VOL_TARGET_PCT_HELP,
                 "window": catalog.VOL_WINDOW_HELP, "estimator": catalog.VOL_ESTIMATOR_HELP,
                 "leverage": catalog.VOL_LEVERAGE_HELP, "spread": catalog.VOL_SPREAD_HELP},
    }


def _number(params: Dict[str, List[str]], name: str) -> Optional[float]:
    try:
        value = float(params[name][0])
    except (KeyError, IndexError, ValueError):
        return None
    return value if math.isfinite(value) else None


def update_state_from_form(st: Dict[str, Any], params: Dict[str, List[str]], was_on: bool, had_limit: bool) -> None:
    """
    Applies a sidebar post to the state. A value the sidebar does not offer keeps the last
    good one. `was_on` and `had_limit` are the state before this post: the switch cannot be
    turned on while a liquidity limit that was already set stays set.
    """
    if "has_sidebar" in params:
        wants = "vol_target_on" in params
        st["vol_target_on"] = wants and not (not was_on and had_limit and st.get("liquidity_limit") is not None)
    low, high = catalog.VOL_TARGET_SIDEBAR_RANGE
    target = _number(params, "vol_target_pct")
    if target is not None and low <= target <= high:
        st["vol_target_pct"] = target
    window = _number(params, "vol_window_days")
    if window is not None and window in catalog.VOL_WINDOW_LABELS:
        st["vol_window_days"] = int(window)
    if params.get("vol_estimator", [""])[0] in catalog.VOL_ESTIMATOR_LABELS:
        st["vol_estimator"] = params["vol_estimator"][0]
    leverage = _number(params, "vol_max_leverage")
    if leverage is not None and leverage in catalog.VOL_MAX_LEVERAGES:
        st["vol_max_leverage"] = leverage
    spread = _number(params, "vol_borrow_spread_bps")
    if spread is not None and 0 <= spread <= catalog.VOL_MAX_BORROW_SPREAD_BPS:
        st["vol_borrow_spread_bps"] = spread


# ---- Results ---------------------------------------------------------------------------


def _describe(block: Dict[str, Any]) -> str:
    estimator = "EWMA" if block["estimator"] == "ewma" else "sample"
    return (f"{float(block['target_pct']):g}% ({int(block['window_days'])}-day {estimator}, "
            f"max {float(block['max_leverage']):.1f}x)")


def _pct(value: Optional[float], digits: int = 1) -> str:
    return NO_VALUE if value is None else f"{value:.{digits}%}"


def results_title(block: Dict[str, Any]) -> str:
    """The heading of a run's volatility targeting section."""
    return f"Volatility Targeting: {_describe(block)}"


def results_tiles(block: Dict[str, Any]) -> List[Dict[str, str]]:
    """The section's tiles: [{'label', 'value', 'help'}]."""
    cap = block["max_leverage"]
    tiles = [
        ("Realized Volatility", _pct(block["realized_vol"]),
         f"The portfolio's annualized volatility from its daily returns over the whole run, against the "
         f"{block['target_pct']:g}% target."),
        ("Without Targeting", _pct(block["unscaled_realized_vol"]),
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
    return [{"label": label, "value": value, "help": text} for label, value, text in tiles]


def comparison_table(result: Dict[str, Any]) -> Dict[str, Any]:
    """CAGR, volatility, Sharpe, max drawdown and final value, with and without volatility targeting."""
    block, unscaled = result["vol_target"], result["vol_target"]["unscaled"]
    rows = [("CAGR", result["cagr"], unscaled["cagr"]),
            ("Volatility (annualized)", result["vol_raw_portfolio"], unscaled["vol"]),
            ("Sharpe", result["sharpe_portfolio"], unscaled["sharpe"]),
            ("Max Drawdown", result["max_drawdown_portfolio"], unscaled["max_drawdown"])]

    def show(name: str, value: float) -> str:
        return f"{value:.4f}" if name == "Sharpe" else f"{value:.2%}"

    return {
        "headers": ["Metric", f"With Target ({block['target_pct']:g}%)", "Without Targeting"],
        "rows": [[name, show(name, with_target), show(name, without)] for name, with_target, without in rows]
        + [["Final Value", f"${result['final_value']:,.2f}", f"${unscaled['final_value']:,.2f}"]],
    }


def yearly_table(block: Dict[str, Any]) -> Dict[str, Any]:
    """Each calendar year's realized volatility, with and without targeting, against the target."""
    return {
        "headers": ["Year", "Trading Days", "Target", "Realized Volatility", "Without Targeting"],
        "rows": [[str(r["year"]), str(r["days"]), f"{block['target_pct']:g}%", _pct(r["realized_vol"]),
                  _pct(r["unscaled_realized_vol"])] for r in block["yearly_realized_vol"]],
    }


def rebalance_table(block: Dict[str, Any]) -> Dict[str, Any]:
    """One row per rebalance: the estimated volatility, the exposure and whether it hit the cap."""
    fallback = set(block["fallback_dates"])
    rows = []
    for date, estimate, exposure, at_cap in zip(block["rebalance_dates"], block["est_vol"], block["exposure"],
                                                block["at_cap"]):
        shown = (("no estimate (1.0x)" if date in fallback else NO_VALUE) if estimate is None
                 else f"{estimate:.1%}")
        rows.append([str(date), shown, f"{exposure:.2f}x", "yes" if at_cap else ""])
    return {"headers": ["Rebalance Date", "Estimated Volatility", "Exposure", "At Cap"], "rows": rows}


def results_display(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Everything Results shows for a run with volatility targeting; None for a run without it.
    A block this code cannot read (a newer or damaged result) gives only its settings line.
    """
    block = result.get("vol_target")
    if not isinstance(block, dict):
        return None
    try:
        return {
            "title": results_title(block),
            "tiles": results_tiles(block),
            "comparison": comparison_table(result),
            "chart_svg": svg_charts.vol_target_svg(block),
            "yearly": yearly_table(block),
            "rebalances": rebalance_table(block),
        }
    except (KeyError, TypeError, ValueError, IndexError):
        return None
