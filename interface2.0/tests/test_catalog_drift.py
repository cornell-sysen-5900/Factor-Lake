"""Drift tests: fail if interface2.0/fl_web/catalog.py diverges from origin/main."""

from app import streamlit_config as orig_config
from src import wrds_calendar, wrds_factors, wrds_gics, wrds_liquidity

from fl_web import catalog


def test_wrds_factors_match_origin():
    assert set(catalog.WRDS_FACTOR_METADATA.keys()) == set(orig_config.WRDS_FACTOR_METADATA.keys())
    assert catalog.WRDS_FACTOR_GROUPS == orig_config.WRDS_FACTOR_GROUPS
    assert set(catalog.WRDS_FACTOR_COLUMNS) == set(wrds_factors.WRDS_FACTOR_COLUMNS)
    for label, orig_meta in orig_config.WRDS_FACTOR_METADATA.items():
        copy_meta = catalog.WRDS_FACTOR_METADATA[label]
        assert copy_meta["column"] == orig_meta["column"]
        assert copy_meta["group"] == orig_meta["group"]
        assert copy_meta["higher_is_better"] == orig_meta["higher_is_better"]


def test_wrds_calendar_and_limits_match_origin():
    assert catalog.WRDS_FIRST_YEAR == wrds_calendar.FIRST_YEAR
    assert catalog.WRDS_LAST_YEAR == wrds_calendar.LAST_YEAR
    assert catalog.WRDS_FIRST_MONTH == wrds_calendar.FIRST_MONTH
    assert catalog.WRDS_LAST_MONTH == wrds_calendar.LAST_MONTH
    assert catalog.WRDS_FREQUENCIES == wrds_calendar.FREQUENCIES
    assert catalog.LIQUIDITY_LIMITS == wrds_liquidity.LIQUIDITY_LIMITS
    assert catalog.WRDS_SECTORS == wrds_factors.WRDS_SECTORS


def test_gics_hierarchy_matches_origin():
    assert catalog.GICS_TABLES["sector"] == wrds_gics.GICS_SECTORS
    assert catalog.GICS_TABLES["industry_group"] == wrds_gics.GICS_INDUSTRY_GROUPS
    assert catalog.GICS_TABLES["industry"] == wrds_gics.GICS_INDUSTRIES
    assert catalog.GICS_TABLES["sub_industry"] == wrds_gics.GICS_SUB_INDUSTRIES
