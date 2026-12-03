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
