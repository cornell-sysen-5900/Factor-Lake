"""
How settings are named on screen, matching the Streamlit app (src/wrds_jobs.py).
Verified against it by tests/test_catalog_drift.py.
"""

from typing import Any, Dict

from fl_web import catalog


def weighting_key(job: Dict[str, Any]) -> str:
    """A job's weighting as the sidebar's key: 'rank', 'mcap' or 'equal'."""
    if job.get("use_rank_weight"):
        return "rank"
    return "mcap" if job.get("use_market_cap_weight") else "equal"


def describe_weighting(job: Dict[str, Any]) -> str:
    """'Equal Weighted', 'Market Cap Weighted' or 'Rank Weighted', of a job (WRDS or Legacy)."""
    return catalog.WEIGHTING_RESULT_LABELS[weighting_key(job)]


def source_label(job: Dict[str, Any]) -> str:
    """'WRDS' or 'Legacy'."""
    return "WRDS" if job.get("data_mode") == "wrds" else "Legacy"


def frequency_label(job: Dict[str, Any]) -> str:
    """'Quarterly', 'Semi-annual' or 'Monthly' for a WRDS job; 'Annual' for a Legacy one."""
    if job.get("data_mode") != "wrds":
        return "Annual"
    return catalog.WRDS_FREQUENCY_LABELS.get(job.get("frequency"), str(job.get("frequency")))


def combination_label(job: Dict[str, Any]) -> str:
    """'Mixing' or 'Integrating'."""
    return catalog.FACTOR_COMBINATION_LABELS.get(job.get("factor_combination"), "Mixing")


def describe_hold(job: Dict[str, Any]) -> str:
    """'Top 10%', 'Top 20 stocks' or 'Every stock in the filter (100%)'. Without either (older jobs), the top 10%."""
    top_n = job.get("top_n")
    if top_n is not None:
        return f"Top {top_n} stock{'s' if top_n != 1 else ''}"
    top_pct = job.get("top_pct")
    top_pct = catalog.DEFAULT_TOP_PCT if top_pct is None else float(top_pct)
    return "Every stock in the filter (100%)" if top_pct >= 100 else f"Top {top_pct:g}%"


def describe_trading_cost(job: Dict[str, Any]) -> str:
    """'25 bps', '12.5 bps'; '0 bps' without a cost."""
    return f"{float(job.get('trading_cost_bps') or 0):g} bps"


def describe_liquidity_limit(job: Dict[str, Any]) -> str:
    """'No limit', or e.g. 'Max 10% of daily volume'."""
    limit = job.get("liquidity_limit")
    return "No limit" if limit is None else f"Max {float(limit):g}% of daily volume"


def describe_vol_target(job: Dict[str, Any]) -> str:
    """'Off', or e.g. '15% (63-day sample, max 2.0x)' (src/wrds_vol_target.describe_vol_target)."""
    vt = job.get("vol_target")
    if not isinstance(vt, dict):
        return "Off"
    try:
        estimator = "EWMA" if vt["estimator"] == "ewma" else "sample"
        return (f"{float(vt['target_pct']):g}% ({int(vt['window_days'])}-day {estimator}, "
                f"max {float(vt['max_leverage']):.1f}x)")
    except (KeyError, TypeError, ValueError):
        return "On"


def compare_vol_target(job: Dict[str, Any]) -> str:
    """Compare's Volatility Target cell: a WRDS job's (Off without one); n/a for Legacy, which has none."""
    return describe_vol_target(job) if job.get("data_mode") == "wrds" else "n/a"


def describe_filter(job: Dict[str, Any]) -> str:
    """The GICS filter as 'Industry: Banks, Insurance', the older sector list, or 'All sectors'."""
    gics = job.get("gics_filter")
    if gics:
        names = catalog.GICS_TABLES.get(gics.get("level"), {})
        level = catalog.GICS_LEVEL_LABELS.get(gics.get("level"), str(gics.get("level")))
        return f"{level}: {', '.join(str(names.get(code, code)) for code in gics.get('codes', []))}"
    sectors = job.get("selected_sectors") or []
    return f"Sector: {', '.join(sectors)}" if sectors else "All sectors"
