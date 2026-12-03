"""
Parity tests: prove Interface 2.0 produces the EXACT same Lambda JSON request body
as the Streamlit app (`src/wrds_jobs.build_wrds_job`) for identical settings.
"""

import json

import pytest
from src.wrds_jobs import build_wrds_job

from fl_web.validation import validate_and_build_wrds_job


@pytest.mark.parametrize(
    "case",
    [
        {
            "kind": "backtest",
            "cols": ["mom_12_1", "f_book_to_price"],
            "labels": {"mom_12_1": "12-1 Mo Momentum", "f_book_to_price": "Book/Price"},
            "dirs": {"mom_12_1": "top", "f_book_to_price": "top"},
            "settings": {
                "frequency": "quarterly",
                "start_year": 2002,
                "end_year": 2026,
                "initial_aum": 1000.0,
                "use_market_cap_weight": False,
                "factor_combination": "mixing",
                "restrict_fossil_fuels": False,
                "selected_sectors": None,
            },
        },
        {
            "kind": "backtest",
            "cols": ["f_roe", "vol_close_12m"],
            "labels": {"f_roe": "ROE", "vol_close_12m": "12-Mo Volatility"},
            "dirs": {"f_roe": "top", "vol_close_12m": "bottom"},
            "settings": {
                "frequency": "monthly",
                "start_year": 2010,
                "end_year": 2025,
                "initial_aum": 50000.0,
                "use_market_cap_weight": True,
                "factor_combination": "integrating",
                "restrict_fossil_fuels": True,
                "selected_sectors": [],
                "gics_filter": {"level": "industry_group", "codes": [4510, 4530]},
                "top_n": 30,
                "trading_cost_bps": 25.0,
                "liquidity_limit": 10.0,
            },
        },
        {
            "kind": "backtest",
            "cols": [],
            "labels": {},
            "dirs": {},
            "settings": {
                "frequency": "semiannual",
                "start_year": 2005,
                "end_year": 2024,
                "initial_aum": 10000.0,
                "use_market_cap_weight": False,
                "factor_combination": "mixing",
                "restrict_fossil_fuels": False,
                "selected_sectors": None,
                "top_pct": 100.0,
            },
        },
        {
            "kind": "backtest",
            "cols": ["mom_12_1", "f_roe"],
            "labels": {"mom_12_1": "12-1 Mo Momentum", "f_roe": "ROE"},
            "dirs": {"mom_12_1": "top", "f_roe": "top"},
            "settings": {
                "frequency": "quarterly",
                "start_year": 2010,
                "end_year": 2020,
                "initial_aum": 1000.0,
                "use_market_cap_weight": False,
                "use_rank_weight": True,
                "factor_combination": "mixing",
                "restrict_fossil_fuels": False,
                "selected_sectors": [],
                "gics_filter": {"level": "industry", "codes": [201010, 201020]},
                "top_n": 20,
                "trading_cost_bps": 25.0,
                "liquidity_limit": 10.0,
            },
        },
        {
            "kind": "cohort",
            "cols": ["f_roe"],
            "labels": {"f_roe": "ROE"},
            "dirs": {"f_roe": "top"},
            "cohort_pct": 10.0,
            "settings": {
                "frequency": "quarterly",
                "start_year": 2012,
                "end_year": 2024,
                "initial_aum": 5000.0,
                "use_market_cap_weight": False,
                "use_rank_weight": True,
                "factor_combination": "integrating",
                "restrict_fossil_fuels": False,
                "selected_sectors": None,
            },
        },
        {
            "kind": "ranked",
            "cols": ["f_book_to_price"],
            "labels": {"f_book_to_price": "Book/Price"},
            "dirs": {"f_book_to_price": "top"},
            "rebalance_date": "2024-06",
            "settings": {
                "frequency": "quarterly",
                "start_year": 2020,
                "end_year": 2025,
                "initial_aum": 1000.0,
                "use_market_cap_weight": False,
                "use_rank_weight": True,
                "factor_combination": "mixing",
                "restrict_fossil_fuels": False,
                "selected_sectors": None,
                "top_n": 20,
            },
        },
        {
            "kind": "cohort",
            "cols": ["f_roe"],
            "labels": {"f_roe": "ROE"},
            "dirs": {"f_roe": "top"},
            "cohort_pct": 20.0,
            "settings": {
                "frequency": "quarterly",
                "start_year": 2012,
                "end_year": 2024,
                "initial_aum": 5000.0,
                "use_market_cap_weight": False,
                "factor_combination": "mixing",
                "restrict_fossil_fuels": False,
                "selected_sectors": None,
                "trading_cost_bps": 15.0,
            },
        },
        {
            "kind": "ranked",
            "cols": ["f_book_to_price"],
            "labels": {"f_book_to_price": "Book/Price"},
            "dirs": {"f_book_to_price": "top"},
            "rebalance_date": "2024-06",
            "settings": {
                "frequency": "quarterly",
                "start_year": 2020,
                "end_year": 2025,
                "initial_aum": 1000.0,
                "use_market_cap_weight": False,
                "factor_combination": "mixing",
                "restrict_fossil_fuels": False,
                "selected_sectors": None,
            },
        },
    ],
)
def test_lambda_request_body_matches_streamlit_byte_for_byte(case):
    s = case["settings"]
    expected = build_wrds_job(
        case["kind"],
        case["cols"],
        case["dirs"],
        s,
        factor_labels=case["labels"],
        cohort_pct=case.get("cohort_pct"),
        rebalance_date=case.get("rebalance_date"),
    )
    actual = validate_and_build_wrds_job(
        kind=case["kind"],
        factors=case["cols"],
        factor_directions=case["dirs"],
        frequency=s["frequency"],
        start_year=s["start_year"],
        end_year=s["end_year"],
        initial_aum=s["initial_aum"],
        use_market_cap_weight=s["use_market_cap_weight"],
        use_rank_weight=s.get("use_rank_weight", False),
        factor_combination=s["factor_combination"],
        restrict_fossil_fuels=s["restrict_fossil_fuels"],
        selected_sectors=s.get("selected_sectors") or None,
        gics_filter=s.get("gics_filter"),
        top_pct=s.get("top_pct", 10.0) if s.get("top_n") is None else None,
        top_n=s.get("top_n"),
        trading_cost_bps=s.get("trading_cost_bps", 0.0),
        liquidity_limit=s.get("liquidity_limit"),
        cohort_pct=case.get("cohort_pct"),
        rebalance_date=case.get("rebalance_date"),
    )
    assert json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
