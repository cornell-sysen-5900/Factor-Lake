"""
Volatility targeting (main's #99) in Interface 2.0, checked against main's own code:
the settings and their rules (src/wrds_vol_target.py), the job (src/wrds_jobs.py), the
words (app/vol_target_ui.py), Compare (app/compare.py) and strategy files
(app/strategy_config.py). A result's vol_target block is built by main's own summary
function, so the pages are tested on the structure the Lambda returns.
"""

import html
import json
import re

import numpy as np
import pandas as pd
import pytest
from app import compare as main_compare
from app import strategy_config as main_strategy
from app import vol_target_ui as main_ui
from fakes import FakeBacktestInvoker, sample_wrds_result
from fastapi.testclient import TestClient
from form_html import invalid_number_inputs, parse_form, submitted_fields, with_values
from src import wrds_vol_target as main_vt
from src.backtest_jobs import job_hash
from src.wrds_jobs import build_wrds_job, validate_wrds_job

from fl_web import catalog, labels, svg_charts, ui_state, vol_target
from fl_web.main import create_app
from fl_web.run_store import InMemoryRunStore
from fl_web.storage import ReadOnlyS3Store
from fl_web.validation import ValidationError, normalize_vol_target, validate_and_build_wrds_job

SIDEBAR = "/partials/sidebar"
DEFAULT = dict(main_vt.DEFAULT_VOL_TARGET)
CHANGED = {"target_pct": 20.0, "window_days": 126, "estimator": "ewma", "max_leverage": 1.5, "borrow_spread_bps": 75.0}
SETTINGS = {"frequency": "quarterly", "start_year": 2010, "end_year": 2020, "initial_aum": 1000.0,
            "use_market_cap_weight": False, "factor_combination": "mixing", "restrict_fossil_fuels": False,
            "selected_sectors": None}


def main_block(settings=None):
    """A result's vol_target block, built by main (with a rebalance without an estimate, and one at the cap)."""
    settings = settings or DEFAULT
    days = pd.bdate_range("2018-01-02", "2019-03-29")
    book = np.random.default_rng(7).normal(0.0004, 0.012, len(days))
    unscaled = {"final_value": 2100.0, "portfolio_values": [1000.0, 2100.0], "period_returns": [110.0],
                "cagr": 0.101, "vol": 0.22, "sharpe": 0.61, "max_drawdown": -0.19}
    block = main_vt.vol_target_summary(
        settings, ["2018-03-31", "2018-06-30", "2018-09-30", "2018-12-31"], [0.21, None, 0.07, 0.30],
        [0.714, 1.0, settings["max_leverage"], 0.5], [True, True, True, True], [0.0, 0.0, 3.25, 0.0],
        days, book * 0.8, book, pd.date_range("2018-01-31", "2019-03-31", freq=pd.offsets.MonthEnd()), unscaled)
    return json.loads(json.dumps(block))          # as it arrives from the Lambda


def result_with_block(job):
    result = {**sample_wrds_result(float(job["initial_aum"])), "vol_raw_portfolio": 0.171}
    result.pop("liquidity_limit")
    if job.get("vol_target"):
        result["vol_target"] = main_block(job["vol_target"])
    return result


def make_app(s3_store=None):
    invoker = FakeBacktestInvoker(result_factory=result_with_block)
    app = create_app(root_path="", store=InMemoryRunStore(), invoker=invoker,
                     s3_store=s3_store or ReadOnlyS3Store(bucket="", prefix="factor-lake-data"),
                     self_lambda_name="", background_launcher=lambda fn: fn())
    return app, invoker, TestClient(app)


def post_sidebar(client, form, fields):
    response = client.post(form["url"], content="&".join(f"{k}={v}" for k, v in fields),
                           headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert response.status_code == 200
    return parse_form(response.text, SIDEBAR), response.text


def turn_on(client, **changes):
    """Ticks the switch on the form as rendered, then changes the settings it shows."""
    client.post("/partials/factors/add", data={"name": "ROE"})
    form = parse_form(client.get("/").text, SIDEBAR)
    form, page = post_sidebar(client, form, with_values(submitted_fields(form), vol_target_on="1"))
    if changes:
        form, page = post_sidebar(client, form, with_values(submitted_fields(form), **changes))
    return form, page


def run_job(client, invoker):
    response = client.post("/runs", data={"next_run_name": "Vol run", "next_run_note": ""})
    assert response.status_code == 202, response.text
    return invoker.calls[-1]


# ---- The settings, their rules and their words are main's ---------------------------------


def test_settings_choices_and_defaults_match_main():
    assert catalog.VOL_TARGET_FIELDS == main_vt.VOL_TARGET_FIELDS
    assert (catalog.VOL_TARGET_MIN_PCT, catalog.VOL_TARGET_MAX_PCT) == (main_vt.MIN_TARGET_PCT, main_vt.MAX_TARGET_PCT)
    assert tuple(catalog.VOL_WINDOW_LABELS) == main_vt.WINDOW_DAYS
    assert tuple(catalog.VOL_ESTIMATOR_LABELS) == main_vt.ESTIMATORS
    assert catalog.VOL_MAX_LEVERAGES == main_vt.MAX_LEVERAGES
    assert catalog.VOL_MAX_BORROW_SPREAD_BPS == main_vt.MAX_BORROW_SPREAD_BPS
    assert catalog.DEFAULT_VOL_TARGET == main_vt.DEFAULT_VOL_TARGET
    assert "vol_target" in catalog.WRDS_OPTIONAL_JOB_FIELDS


def test_sidebar_words_match_main():
    assert {label: days for days, label in catalog.VOL_WINDOW_LABELS.items()} == main_ui.WINDOW_OPTIONS
    assert {label: key for key, label in catalog.VOL_ESTIMATOR_LABELS.items()} == main_ui.ESTIMATOR_OPTIONS
    assert catalog.VOL_TARGET_SIDEBAR_RANGE == main_ui.TARGET_RANGE
    assert int(catalog.VOL_MAX_BORROW_SPREAD_BPS) == main_ui.MAX_SPREAD_BPS
    assert [label for _, label in vol_target.sidebar_context(ui_state.default_state())["leverages"]] \
        == list(main_ui.LEVERAGE_OPTIONS)
    assert (catalog.VOL_TARGET_ON_HELP, catalog.VOL_TARGET_PCT_HELP, catalog.VOL_WINDOW_HELP,
            catalog.VOL_ESTIMATOR_HELP, catalog.VOL_LEVERAGE_HELP, catalog.VOL_SPREAD_HELP) == (
        main_ui.ON_HELP, main_ui.TARGET_HELP, main_ui.WINDOW_HELP, main_ui.ESTIMATOR_HELP, main_ui.LEVERAGE_HELP,
        main_ui.SPREAD_HELP)
    assert catalog.VOL_NO_LIQUIDITY_CAPTION == main_ui.NO_LIQUIDITY_CAPTION
    assert catalog.VOL_NO_VOL_TARGET_CAPTION == main_ui.NO_VOL_TARGET_CAPTION
    for frequency in catalog.WRDS_FREQUENCIES:
        assert vol_target.sidebar_caption(None, frequency) == main_ui.sidebar_caption(None, frequency)
        assert vol_target.sidebar_caption(DEFAULT, frequency) == main_ui.sidebar_caption(DEFAULT, frequency)


def test_the_sidebar_starts_where_mains_does():
    state = ui_state.default_state()
    assert state["vol_target_on"] is main_ui.DEFAULTS[main_ui.ON_KEY] is False
    assert vol_target.settings_from_state(state) is None
    assert vol_target.settings_from_state({**state, "vol_target_on": True}) == main_ui.settings_from_widgets(
        True, main_ui.DEFAULTS[main_ui.TARGET_KEY], main_ui.DEFAULTS[main_ui.WINDOW_KEY],
        main_ui.DEFAULTS[main_ui.ESTIMATOR_KEY], main_ui.DEFAULTS[main_ui.LEVERAGE_KEY],
        main_ui.DEFAULTS[main_ui.SPREAD_KEY])


@pytest.mark.parametrize("value", [
    None, DEFAULT, CHANGED,
    {"target_pct": 15, "window_days": 63.0, "estimator": "sample", "max_leverage": 2, "borrow_spread_bps": 0},
    "15%", {}, {**DEFAULT, "extra": 1}, {k: v for k, v in DEFAULT.items() if k != "estimator"},
    {**DEFAULT, "target_pct": 0.5}, {**DEFAULT, "target_pct": 101}, {**DEFAULT, "target_pct": True},
    {**DEFAULT, "target_pct": float("nan")}, {**DEFAULT, "window_days": 60}, {**DEFAULT, "window_days": "63"},
    {**DEFAULT, "estimator": "garch"}, {**DEFAULT, "estimator": ["sample"]}, {**DEFAULT, "max_leverage": 3.0},
    {**DEFAULT, "borrow_spread_bps": -1}, {**DEFAULT, "borrow_spread_bps": 1000.5},
])
def test_normalizing_follows_mains_rules_and_messages(value):
    try:
        expected = main_vt.job_vol_target(value)
    except ValueError as exc:
        with pytest.raises(ValidationError) as refused:
            normalize_vol_target(value)
        assert str(refused.value) == str(exc)
        return
    actual = normalize_vol_target(value)
    assert json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


@pytest.mark.parametrize("value", [None, DEFAULT, CHANGED, {**DEFAULT, "target_pct": 12.5, "max_leverage": 1.0}])
def test_the_label_is_mains(value):
    job = {"data_mode": "wrds", **({"vol_target": value} if value else {})}
    assert labels.describe_vol_target(job) == main_vt.describe_vol_target(value)
    assert labels.compare_vol_target(job) == main_compare._vol_target({"job": job, "mode": "wrds"})
    legacy = {"data_mode": "legacy"}
    assert labels.compare_vol_target(legacy) == main_compare._vol_target({"job": legacy, "mode": "legacy"}) == "n/a"


# ---- The job ---------------------------------------------------------------------------------


def build(**extra):
    return validate_and_build_wrds_job(
        factors=["f_roe"], factor_directions={"f_roe": "top"}, frequency="quarterly", start_year=2010,
        end_year=2020, **extra)


@pytest.mark.parametrize("given", [
    DEFAULT, CHANGED,
    {"target_pct": 15, "window_days": 63.0, "estimator": "sample", "max_leverage": 2, "borrow_spread_bps": 50},
])
@pytest.mark.parametrize("extra", [{}, {"trading_cost_bps": 25.0}, {"use_rank_weight": True, "top_n": 20}])
def test_the_job_is_mains_job_byte_for_byte(given, extra):
    settings = {**SETTINGS, **extra, "vol_target": given}
    expected = build_wrds_job("backtest", ["f_roe"], {"f_roe": "top"}, settings, factor_labels={"f_roe": "ROE"})
    actual = build(vol_target=given, **{k: v for k, v in extra.items() if k != "top_n"},
                   **({"top_n": extra["top_n"], "top_pct": None} if "top_n" in extra else {}))
    assert json.dumps(actual) == json.dumps(expected)             # the same keys in the same order
    validate_wrds_job(actual)                                     # and the Lambda accepts it
    assert job_hash(actual, "data", "code") == job_hash(expected, "data", "code")


def test_jobs_without_volatility_targeting_keep_their_keys_and_ids():
    without = build()
    assert "vol_target" not in without and "vol_target" not in build(vol_target=None)
    expected = build_wrds_job("backtest", ["f_roe"], {"f_roe": "top"}, SETTINGS, factor_labels={"f_roe": "ROE"})
    assert json.dumps(without) == json.dumps(expected)
    assert job_hash(without, "data", "code") == job_hash(expected, "data", "code")
    assert job_hash(build(vol_target=DEFAULT), "data", "code") != job_hash(without, "data", "code")


def test_not_with_a_liquidity_limit_and_only_for_backtests_as_on_main():
    with pytest.raises(ValidationError) as refused:
        build(vol_target=DEFAULT, liquidity_limit=10.0)
    with pytest.raises(ValueError) as main_refused:
        build_wrds_job("backtest", ["f_roe"], {"f_roe": "top"},
                       {**SETTINGS, "vol_target": DEFAULT, "liquidity_limit": 10.0})
    assert str(refused.value) == str(main_refused.value)

    with pytest.raises(ValidationError, match="only for backtests"):
        validate_and_build_wrds_job(kind="cohort", factors=["f_roe"], factor_directions={"f_roe": "top"},
                                    cohort_pct=10.0, vol_target=DEFAULT)
    with pytest.raises(ValueError, match="only for backtests"):
        validate_wrds_job({**build(vol_target=DEFAULT), "kind": "cohort", "cohort_pct": 10.0})


def test_the_json_api_takes_vol_target_and_refuses_a_bad_one():
    _, invoker, client = make_app()
    body = {"factors": ["ROE"], "factor_directions": {"ROE": "top"}, "vol_target": CHANGED}
    accepted = client.post("/runs", json=body, headers={"Accept": "application/json"})
    assert accepted.status_code == 202 and invoker.calls[-1]["vol_target"] == CHANGED
    refused = client.post("/runs", json={**body, "vol_target": {**CHANGED, "window_days": 60}},
                          headers={"Accept": "application/json"})
    assert refused.status_code == 422 and "estimation window" in refused.text
    assert len(invoker.calls) == 1


# ---- The sidebar -----------------------------------------------------------------------------


def test_off_by_default_and_the_default_job_has_no_vol_target():
    _, invoker, client = make_app()
    client.post("/partials/factors/add", data={"name": "ROE"})
    page = client.get("/").text
    form = parse_form(page, SIDEBAR)
    names = {a.get("name") for a in form["inputs"]} | {s["attrs"].get("name") for s in form["selects"]}
    assert "vol_target_on" in names and "vol_target_pct" not in names and "vol_window_days" not in names
    assert "Volatility Targeting" in page and "Target a volatility" in page
    assert main_ui.sidebar_caption(None, "quarterly") in html.unescape(page)
    assert "vol_target" not in run_job(client, invoker)


def test_turning_it_on_shows_mains_defaults_and_they_reach_the_job():
    _, invoker, client = make_app()
    form, page = turn_on(client)
    shown = dict(submitted_fields(form))
    assert (shown["vol_target_pct"], shown["vol_window_days"], shown["vol_estimator"], shown["vol_max_leverage"],
            shown["vol_borrow_spread_bps"]) == ("15", "63", "sample", "2.0", "50")
    assert invalid_number_inputs(form) == []
    for text in ("Target volatility (% a year)", "Estimation window", "Leverage cap",
                 "Borrowing spread over the risk-free rate (bps a year)", "Estimator",
                 *main_ui.WINDOW_OPTIONS, *main_ui.LEVERAGE_OPTIONS, *main_ui.ESTIMATOR_OPTIONS):
        assert text in page, text
    assert main_ui.sidebar_caption(DEFAULT, "quarterly") in html.unescape(page)

    job = run_job(client, invoker)
    assert job["vol_target"] == DEFAULT
    assert json.dumps(job) == json.dumps(build_wrds_job(
        "backtest", ["f_roe"], {"f_roe": "top"},
        {**SETTINGS, "start_year": catalog.WRDS_FIRST_YEAR, "end_year": catalog.WRDS_LAST_YEAR,
         "vol_target": DEFAULT}, factor_labels={"f_roe": "ROE"}))


def test_changed_settings_reach_the_job_and_survive_a_reload():
    _, invoker, client = make_app()
    form, _ = turn_on(client, vol_target_pct=20, vol_window_days=126, vol_estimator="ewma",
                      vol_max_leverage="1.5", vol_borrow_spread_bps=75, frequency="monthly")
    assert invalid_number_inputs(form) == []
    assert run_job(client, invoker)["vol_target"] == CHANGED

    page = client.get("/").text
    shown = dict(submitted_fields(parse_form(page, SIDEBAR)))
    assert (shown["vol_target_on"], shown["vol_target_pct"], shown["vol_window_days"]) == ("1", "20", "126")
    assert main_ui.sidebar_caption(CHANGED, "monthly") in html.unescape(page)


def test_a_value_the_sidebar_does_not_offer_keeps_the_last_good_one():
    _, invoker, client = make_app()
    form, _ = turn_on(client, vol_target_pct=20)
    form, _ = post_sidebar(client, form, with_values(
        submitted_fields(form), vol_target_pct=45, vol_window_days=60, vol_estimator="garch",
        vol_max_leverage="3.0", vol_borrow_spread_bps=5000))
    assert run_job(client, invoker)["vol_target"] == {**DEFAULT, "target_pct": 20.0}


def test_at_a_one_times_cap_the_spread_is_disabled_and_the_job_keeps_it():
    _, invoker, client = make_app()
    form, _ = turn_on(client, vol_borrow_spread_bps=80)
    form, _ = post_sidebar(client, form, with_values(submitted_fields(form), vol_max_leverage="1.0"))
    spread = next(a for a in form["inputs"] if a.get("name") == "vol_borrow_spread_bps")
    assert "disabled" in spread and "vol_borrow_spread_bps" not in dict(submitted_fields(form))
    form, _ = post_sidebar(client, form, submitted_fields(form))          # a later change of anything else
    assert run_job(client, invoker)["vol_target"] == {**DEFAULT, "max_leverage": 1.0, "borrow_spread_bps": 80.0}


def test_while_it_is_on_the_liquidity_limit_is_disabled_and_not_used():
    _, invoker, client = make_app()
    client.post("/partials/factors/add", data={"name": "ROE"})
    form = parse_form(client.get("/").text, SIDEBAR)
    # Both changed before the form is sent: volatility targeting wins, as in the Streamlit app
    form, page = post_sidebar(client, form, with_values(submitted_fields(form), vol_target_on="1",
                                                        liquidity_limit="10.0"))
    liquidity = next(s for s in form["selects"] if s["attrs"].get("name") == "liquidity_limit")
    assert "disabled" in liquidity["attrs"] and "liquidity_limit" not in dict(submitted_fields(form))
    assert main_ui.NO_VOL_TARGET_CAPTION in page
    job = run_job(client, invoker)
    assert job["vol_target"] == DEFAULT and "liquidity_limit" not in job

    # Turned off again: the remembered limit is used
    form, page = post_sidebar(client, form, with_values(submitted_fields(form), vol_target_on=None))
    assert main_ui.NO_VOL_TARGET_CAPTION not in page
    job = run_job(client, invoker)
    assert job["liquidity_limit"] == 10.0 and "vol_target" not in job


def test_while_a_liquidity_limit_is_set_the_switch_is_disabled_and_stays_off():
    _, invoker, client = make_app()
    client.post("/partials/factors/add", data={"name": "ROE"})
    form = parse_form(client.get("/").text, SIDEBAR)
    form, page = post_sidebar(client, form, with_values(submitted_fields(form), liquidity_limit="10.0"))
    switch = next(a for a in form["inputs"] if a.get("name") == "vol_target_on")
    assert "disabled" in switch and main_ui.NO_LIQUIDITY_CAPTION in html.unescape(page)

    # A request that ticks it anyway (the browser cannot) changes nothing
    form, _ = post_sidebar(client, form, with_values(submitted_fields(form), vol_target_on="1"))
    job = run_job(client, invoker)
    assert job["liquidity_limit"] == 10.0 and "vol_target" not in job

    # Back to No limit: the switch works again
    form, _ = post_sidebar(client, form, with_values(submitted_fields(form), liquidity_limit=""))
    form, _ = post_sidebar(client, form, with_values(submitted_fields(form), vol_target_on="1"))
    assert run_job(client, invoker)["vol_target"] == DEFAULT


def test_the_settings_travel_in_the_cookie_and_are_checked_on_the_way_in():
    state = {**ui_state.default_state(), **vol_target.state_from_settings(CHANGED)}
    key = ui_state.signing_key(None)
    assert ui_state.decode(ui_state.encode(state, key), key) == state
    assert ui_state.encode(ui_state.default_state(), key) == ui_state.encode(
        {**ui_state.default_state(), **vol_target.state_from_settings(None)}, key)

    bad = ui_state.sanitize({"vol_target_on": "yes", "vol_target_pct": 500, "vol_window_days": 60,
                             "vol_estimator": ["sample"], "vol_max_leverage": 9, "vol_borrow_spread_bps": -5})
    assert bad == ui_state.default_state()
    kept = ui_state.sanitize({"vol_target_on": True, "vol_target_pct": 12.5, "vol_window_days": 252,
                              "vol_estimator": "ewma", "vol_max_leverage": 1.0, "vol_borrow_spread_bps": 0})
    assert vol_target.settings_from_state(kept) == {
        "target_pct": 12.5, "window_days": 252, "estimator": "ewma", "max_leverage": 1.0, "borrow_spread_bps": 0.0}
    assert main_vt.job_vol_target(vol_target.settings_from_state(kept)) is not None


def test_clear_parameters_turns_it_off():
    _, invoker, client = make_app()
    turn_on(client, vol_target_pct=20)
    client.post("/partials/clear")
    client.post("/partials/factors/add", data={"name": "ROE"})
    assert "vol_target" not in run_job(client, invoker)


# ---- Results ---------------------------------------------------------------------------------


def frame(table):
    return table["headers"], table["rows"]


def of_main(dataframe):
    return list(dataframe.columns), [[str(cell) for cell in row] for row in dataframe.to_numpy().tolist()]


@pytest.mark.parametrize("settings", [DEFAULT, CHANGED, {**DEFAULT, "max_leverage": 1.0}])
def test_the_results_numbers_and_words_are_mains(settings):
    result = result_with_block({"initial_aum": 1000.0, "vol_target": settings})
    block = result["vol_target"]
    assert f"**{vol_target.results_title(block)}**" == main_ui.results_title(block)
    assert [(t["label"], t["value"], t["help"]) for t in vol_target.results_tiles(block)] \
        == main_ui.results_tiles(block)
    assert frame(vol_target.comparison_table(result)) == of_main(main_ui.comparison_table(result))
    assert frame(vol_target.yearly_table(block)) == of_main(main_ui.yearly_table(block))
    assert frame(vol_target.rebalance_table(block)) == of_main(main_ui.rebalance_table(block))
    # The block has a rebalance without an estimate and one at the cap, so both wordings are covered
    rows = vol_target.rebalance_table(block)["rows"]
    assert rows[1][:3] == ["2018-06-30", "no estimate (1.0x)", "1.00x"] and rows[2][3] == "yes"


def test_a_run_with_it_shows_the_setting_and_the_section():
    app, invoker, client = make_app()
    turn_on(client)
    run_job(client, invoker)
    run_id = next(iter(app.state.store._records))
    page = client.get(f"/results?run_id={run_id}").text
    text = html.unescape(page)
    block = main_block(DEFAULT)

    assert "<strong>Volatility target:</strong> 15% (63-day sample, max 2.0x)" in page
    assert "<strong>Liquidity limit:</strong>" not in page
    assert f"<h2>{main_ui.results_title(block).strip('*')}</h2>" in page
    for label, value, help_text in main_ui.results_tiles(block):
        assert f"<small>{label}</small>" in page and f"<b>{value}</b>" in page and help_text in text
    for header in ("With Target (15%)", "Without Targeting", "Realized volatility by year",
                   "Exposure at each rebalance", "Trading Days", "Estimated Volatility", "At Cap"):
        assert header in page, header
    assert "no estimate (1.0x)" in page and 'aria-label="Volatility targeting:' in page
    assert "None" not in page.split("Volatility Targeting: ")[1] and "nan" not in page.lower().split("<svg")[-1]


def test_a_run_without_it_shows_nothing_about_it():
    app, invoker, client = make_app()
    client.post("/partials/factors/add", data={"name": "ROE"})
    run_job(client, invoker)
    page = client.get(f"/results?run_id={next(iter(app.state.store._records))}").text
    assert "Volatility target:" not in page and "Volatility Targeting:" not in page
    assert "Without Targeting" not in page


SAVED_ID, PLAIN_ID, LEGACY_ID, BROKEN_ID = "a" * 64, "b" * 64, "c" * 64, "d" * 64


class SavedStore(ReadOnlyS3Store):
    """Saved analyses as the Streamlit app leaves them in S3: with, without, Legacy, and one this code cannot read."""

    def load_saved_analysis(self, raw_id):
        job = build(vol_target=CHANGED if raw_id in (SAVED_ID, BROKEN_ID) else None)
        if raw_id == LEGACY_ID:
            job = {"data_mode": "legacy", "factors": ["ROE"], "factor_directions": {"ROE": "top"},
                   "start_year": 2010, "end_year": 2020, "initial_aum": 1000.0}
        result = result_with_block(job)
        if raw_id == BROKEN_ID:
            result["vol_target"] = {"target_pct": 20.0, "something_newer": True}
        return {"id": raw_id, "job": job, "result": result, "summary": f"Saved {raw_id[:2]}"}


def test_a_saved_run_opens_with_its_volatility_target_labeled():
    _, _, client = make_app(SavedStore(bucket="mock-bucket"))
    opened = client.post("/partials/results/open", data={"analysis_id": SAVED_ID})
    assert opened.headers.get("HX-Redirect") == f"/results?run_id={SAVED_ID}"
    page = client.get(f"/results?run_id={SAVED_ID}").text
    assert f"<strong>Volatility target:</strong> {main_vt.describe_vol_target(CHANGED)}" in page
    assert f"<h2>Volatility Targeting: {main_vt.describe_vol_target(CHANGED)}</h2>" in page
    assert "Cap (1.5x)" in page

    plain = client.get(f"/results?run_id={PLAIN_ID}").text
    assert "Volatility target:" not in plain


def test_a_block_this_code_cannot_read_still_opens_with_the_setting_labeled():
    _, _, client = make_app(SavedStore(bucket="mock-bucket"))
    response = client.get(f"/results?run_id={BROKEN_ID}")
    assert response.status_code == 200
    assert f"<strong>Volatility target:</strong> {main_vt.describe_vol_target(CHANGED)}" in response.text
    assert "Volatility Targeting:" not in response.text


def test_compare_has_mains_volatility_target_row():
    _, _, client = make_app(SavedStore(bucket="mock-bucket"))
    client.post("/partials/compare/update", data={"slot_0": SAVED_ID, "slot_1": PLAIN_ID, "slot_2": LEGACY_ID})
    page = client.get("/compare").text
    row = re.search(r"<td>Volatility Target</td>(.*?)</tr>", page, flags=re.S).group(1)
    assert re.findall(r"<td>([^<]*)</td>", row) == [main_vt.describe_vol_target(CHANGED), "Off", "n/a"]
    names = [row.name for row in main_compare.ROWS if row.group == "Settings"]
    assert names.index("Volatility Target") == names.index("Liquidity Limit") + 1
    assert page.index("<td>Liquidity Limit</td>") < page.index("<td>Volatility Target</td>")


# ---- The chart -------------------------------------------------------------------------------


def test_the_chart_has_two_panels_on_one_date_axis_and_every_series():
    block = main_block(DEFAULT)
    svg = svg_charts.vol_target_svg(block)
    for text in ("Volatility (annualized, last 3 months)", "Exposure (share of value in stocks)", "Target (15%)",
                 "With targeting", "Without targeting", "Estimated at rebalance", "Cap (2.0x)",
                 "Fully invested (1.0x)"):
        assert text in svg, text
    # One marker per estimate (the rebalance without one has none), plus the legend's sample
    assert svg.count("<title>") == sum(v is not None for v in block["est_vol"]) == 3
    assert svg.count("<circle") == 4
    # The first months have no 3-month volatility yet: the lines start later, they are not drawn to zero
    assert block["realized_vol_3m"][0] is None and "None" not in svg and "nan" not in svg
    assert svg.count("<polyline") == 2 and svg.count("<path") == 1
    assert 'stroke-dasharray="2 3"' in svg and 'stroke-dasharray="6 4"' in svg     # not told apart by colour alone
    assert "var(--series2" in svg and "var(--pos)" not in svg and "var(--neg)" not in svg
    assert re.findall(r">(20\d\d)</text>", svg) == ["2018", "2019"]


def test_the_chart_with_a_one_times_cap_and_with_nothing_to_draw():
    svg = svg_charts.vol_target_svg(main_block({**DEFAULT, "max_leverage": 1.0}))
    assert "Cap (" not in svg and "Fully invested (1.0x)" in svg
    assert "No volatility targeting series" in svg_charts.vol_target_svg({"target_pct": 15.0, "max_leverage": 2.0})
    assert "No volatility targeting series" in svg_charts.vol_target_svg(
        {**main_block(DEFAULT), "monthly_dates": ["not a date"]})


def test_every_skin_defines_the_second_series_colour():
    css = (svg_charts.__file__.replace("svg_charts.py", "static/theme.css"))
    with open(css, encoding="utf-8") as handle:
        text = handle.read()
    assert text.count("--series2:") == text.count("--accent:") == 3


# ---- Strategy files --------------------------------------------------------------------------


def test_an_exported_strategy_has_vol_target_and_main_accepts_it():
    _, _, client = make_app()
    turn_on(client, vol_target_pct=20, vol_window_days=126, vol_estimator="ewma", vol_max_leverage="1.5",
            vol_borrow_spread_bps=75)
    document = json.loads(client.get("/strategy/export").text)
    assert document["settings"]["vol_target"] == CHANGED and "liquidity_limit" not in document["settings"]
    main_strategy.validate(document)
    assert main_strategy.widget_values(document)[main_ui.ON_KEY] is True

    client.post("/partials/factors/remove", data={"name": "ROE"})
    plain = client.post("/partials/clear") and client.post("/partials/factors/add", data={"name": "ROE"})
    assert plain.status_code == 200
    assert "vol_target" not in json.loads(client.get("/strategy/export").text)["settings"]


def test_importing_a_strategy_sets_the_sidebar_and_a_file_without_it_turns_it_off():
    _, invoker, client = make_app()
    settings = {**SETTINGS, "selected_sectors": [], "vol_target": CHANGED}
    with_target = main_strategy.dumps(main_strategy.build(settings, ["f_roe"], {"f_roe": "top"}, mode="wrds"))
    imported = client.post("/strategy/import", content=with_target, headers={"Content-Type": "application/json"})
    assert imported.status_code == 200, imported.text
    shown = dict(submitted_fields(parse_form(client.get("/").text, SIDEBAR)))
    assert (shown["vol_target_on"], shown["vol_target_pct"], shown["vol_window_days"], shown["vol_estimator"],
            shown["vol_max_leverage"], shown["vol_borrow_spread_bps"]) == ("1", "20", "126", "ewma", "1.5", "75")
    assert run_job(client, invoker)["vol_target"] == CHANGED

    older = main_strategy.dumps(main_strategy.build({**SETTINGS, "selected_sectors": []}, ["f_roe"],
                                                    {"f_roe": "top"}, mode="wrds"))
    assert client.post("/strategy/import", content=older,
                       headers={"Content-Type": "application/json"}).status_code == 200
    assert "vol_target" not in run_job(client, invoker)
    # And the settings are back at the defaults for the next time it is turned on
    form = parse_form(client.get("/").text, SIDEBAR)
    form, _ = post_sidebar(client, form, with_values(submitted_fields(form), vol_target_on="1"))
    assert run_job(client, invoker)["vol_target"] == DEFAULT


@pytest.mark.parametrize("change, message", [
    ({"vol_target": None}, "Leave vol_target out when volatility targeting is off."),
    ({"liquidity_limit": 10}, "Volatility targeting and a liquidity limit cannot be combined yet"),
    ({"vol_target": {**CHANGED, "estimator": "garch"}}, "The estimator must be one of"),
])
def test_a_strategy_file_main_refuses_is_refused_here(change, message):
    _, _, client = make_app()
    turn_on(client)
    document = json.loads(client.get("/strategy/export").text)
    document["settings"].update(change)
    with pytest.raises(ValueError):
        main_strategy.validate(document)
    refused = client.post("/strategy/import", content=json.dumps(document),
                          headers={"Content-Type": "application/json"})
    assert refused.status_code == 422 and message in html.unescape(refused.text)
