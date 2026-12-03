"""Allowlist validation tests covering every WRDS factor, setting, and bad input."""

import pytest

from fl_web import catalog
from fl_web.strategy_io import export_strategy_json, import_strategy_json
from fl_web.validation import ValidationError, validate_and_build_wrds_job


@pytest.mark.parametrize("factor_label", catalog.WRDS_FACTOR_OPTIONS)
def test_every_wrds_factor_validates(factor_label):
    meta = catalog.WRDS_FACTOR_METADATA[factor_label]
    direction = "top" if meta["higher_is_better"] else "bottom"
    job = validate_and_build_wrds_job(factors=[factor_label], factor_directions={factor_label: direction})
    assert job["factors"] == [meta["column"]]
    assert job["factor_directions"] == {meta["column"]: direction}
    assert job["data_mode"] == "wrds"


@pytest.mark.parametrize("freq", catalog.WRDS_FREQUENCIES)
def test_every_frequency_validates(freq):
    job = validate_and_build_wrds_job(factors=["ROE"], factor_directions={"ROE": "top"}, frequency=freq)
    assert job["frequency"] == freq


@pytest.mark.parametrize("limit", catalog.LIQUIDITY_LIMITS)
def test_every_liquidity_limit_validates(limit):
    job = validate_and_build_wrds_job(factors=["ROE"], factor_directions={"ROE": "top"}, liquidity_limit=limit)
    assert job["liquidity_limit"] == limit


def test_whole_filter_allows_zero_factors():
    job = validate_and_build_wrds_job(factors=[], factor_directions={}, top_pct=100.0)
    assert job["factors"] == []
    assert job["top_pct"] == 100.0


def test_top_n_clears_top_pct():
    job = validate_and_build_wrds_job(factors=["ROE"], factor_directions={"ROE": "top"}, top_n=25)
    assert job["top_n"] == 25
    assert job["top_pct"] is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"factors": [], "factor_directions": {}, "top_pct": 10.0},
        {"factors": ["NON_EXISTENT_FACTOR"], "factor_directions": {"NON_EXISTENT_FACTOR": "top"}},
        {"factors": ["ROE", "ROE"], "factor_directions": {"ROE": "top"}},
        {"factors": ["ROE"], "factor_directions": {"ROE": "sideways"}},
        {"factors": ["ROE"], "factor_directions": {"ROE": "top"}, "frequency": "daily"},
        {"factors": ["ROE"], "factor_directions": {"ROE": "top"}, "start_year": 2025, "end_year": 2020},
        {"factors": ["ROE"], "factor_directions": {"ROE": "top"}, "start_year": 1990},
        {"factors": ["ROE"], "factor_directions": {"ROE": "top"}, "initial_aum": 0},
        {"factors": ["ROE"], "factor_directions": {"ROE": "top"}, "trading_cost_bps": 600},
        {"factors": ["ROE"], "factor_directions": {"ROE": "top"}, "liquidity_limit": 15.0},
        {"factors": ["ROE"], "factor_directions": {"ROE": "top"}, "selected_sectors": ["FakeSector"]},
        {"factors": ["ROE"], "factor_directions": {"ROE": "top"}, "gics_filter": {"level": "sector", "codes": [999]}},
        {
            "factors": ["ROE"],
            "factor_directions": {"ROE": "top"},
            "selected_sectors": ["Energy"],
            "gics_filter": {"level": "sector", "codes": [10]},
        },
        {"factors": ["ROE"], "factor_directions": {"ROE": "top"}, "kind": "cohort", "cohort_pct": 60},
        {"factors": ["ROE"], "factor_directions": {"ROE": "top"}, "kind": "ranked", "rebalance_date": "bad-date"},
    ],
)
def test_bad_inputs_rejected(kwargs):
    with pytest.raises(ValidationError):
        validate_and_build_wrds_job(**kwargs)


def test_strategy_json_round_trip_and_legacy_rejection():
    job = validate_and_build_wrds_job(
        factors=["12-1 Mo Momentum", "ROE"],
        factor_directions={"12-1 Mo Momentum": "top", "ROE": "top"},
        frequency="monthly",
        trading_cost_bps=25,
        liquidity_limit=10.0,
        gics_filter={"level": "sector", "codes": [45]},
    )
    exported = export_strategy_json(job, name="Test Strat", note="Notes")
    imported = import_strategy_json(exported.encode("utf-8"))
    assert imported["name"] == "Test Strat"
    assert imported["job"] == job

    with pytest.raises(ValidationError):
        import_strategy_json(b'{"schema_version": 1, "data_mode": "legacy", "settings": {}, "factors": []}')
