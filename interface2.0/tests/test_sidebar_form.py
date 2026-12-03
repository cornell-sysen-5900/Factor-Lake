"""
The sidebar form as a browser submits it.

htmx does not send a form that fails HTML validation, so a default value its own input
refuses (Initial AUM 1000 with min 1 and step 100) silently dropped every sidebar setting.
These tests read the rendered form, check each number input accepts its own value, post
the fields a browser would send, and check the job the server builds.
"""

from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient
from form_html import invalid_number_inputs, number_input_problem, parse_form, submitted_fields, with_values

from fl_web import catalog
from fl_web.validation import validate_and_build_wrds_job

SIDEBAR = "/partials/sidebar"


def _post_sidebar(client: TestClient, form, fields):
    """Posts the fields to the form's own URL and returns the redrawn form."""
    response = client.post(
        form["url"], content=urlencode(fields), headers={"Content-Type": "application/x-www-form-urlencoded"}
    )
    assert response.status_code == 200
    return parse_form(response.text, SIDEBAR)


def _run_and_get_job(client: TestClient, invoker):
    response = client.post("/runs", data={"next_run_name": "", "next_run_note": ""})
    assert response.status_code == 202, response.text
    return invoker.calls[-1]


def test_every_default_number_input_accepts_its_own_value(sync_app):
    app, _, _ = sync_app
    client = TestClient(app)

    form = parse_form(client.get("/").text, SIDEBAR)
    assert invalid_number_inputs(form) == []

    # The inputs that only appear after a choice: Top N, and the page after Clear Parameters
    form = _post_sidebar(client, form, with_values(submitted_fields(form), hold_mode="count"))
    assert {a.get("name") for a in form["inputs"]} >= {"top_n"}
    assert invalid_number_inputs(form) == []

    client.post("/partials/clear")
    assert invalid_number_inputs(parse_form(client.get("/").text, SIDEBAR)) == []


def test_the_form_is_sent_even_when_a_value_fails_html_validation(sync_app):
    app, _, _ = sync_app
    form = parse_form(TestClient(app).get("/").text, SIDEBAR)
    # htmx validates a form before sending it unless the form has novalidate
    assert "novalidate" in form["attrs"]


@pytest.mark.parametrize(
    "name, value",
    [
        ("initial_aum", "1000"),
        ("initial_aum", "5000"),
        ("initial_aum", "1234.56"),
        ("initial_aum", "1000000"),
        ("trading_cost_bps", "12"),
        ("trading_cost_bps", "25"),
        ("top_pct", "12.5"),
        ("top_pct", "100"),
        ("start_year", "2010"),
        ("end_year", "2020"),
    ],
)
def test_number_inputs_accept_values_the_server_accepts(sync_app, name, value):
    app, _, _ = sync_app
    form = parse_form(TestClient(app).get("/").text, SIDEBAR)
    attrs = next(a for a in form["inputs"] if a.get("name") == name)
    assert number_input_problem(attrs, value) is None


def test_real_form_with_defaults_builds_the_default_job(sync_app):
    app, invoker, _ = sync_app
    client = TestClient(app)
    client.post("/partials/factors/add", data={"name": "ROE"})

    form = parse_form(client.get("/").text, SIDEBAR)
    _post_sidebar(client, form, submitted_fields(form))

    job = _run_and_get_job(client, invoker)
    assert job == validate_and_build_wrds_job(factors=["ROE"], factor_directions={"ROE": "top"})
    assert (job["start_year"], job["end_year"]) == (catalog.WRDS_FIRST_YEAR, catalog.WRDS_LAST_YEAR)
    assert job["initial_aum"] == 1000.0
    assert job["top_pct"] == catalog.DEFAULT_TOP_PCT
    assert job["frequency"] == catalog.WRDS_DEFAULT_FREQUENCY


def test_real_form_with_changed_values_reaches_the_job(sync_app):
    app, invoker, _ = sync_app
    client = TestClient(app)
    client.post("/partials/factors/add", data={"name": "ROE"})
    industries = sorted(catalog.GICS_TABLES["industry"])[:2]

    # Each step changes the form as rendered, like a user, and posts everything it holds
    form = parse_form(client.get("/").text, SIDEBAR)
    form = _post_sidebar(client, form, with_values(
        submitted_fields(form),
        frequency="monthly", start_year=2010, end_year=2020, initial_aum=250000,
        trading_cost_bps=25, liquidity_limit="10.0", factor_combination="integrating",
        use_market_cap_weight="mcap", restrict_fossil_fuels="1",
    ))
    form = _post_sidebar(client, form, with_values(submitted_fields(form), hold_mode="count"))
    form = _post_sidebar(client, form, with_values(submitted_fields(form), top_n=20))
    form = _post_sidebar(client, form, with_values(submitted_fields(form), sector_filter_enabled="1"))
    form = _post_sidebar(client, form, with_values(submitted_fields(form), gics_level="industry"))
    form = _post_sidebar(client, form, with_values(submitted_fields(form), gics_codes=industries))

    # The redrawn form shows what the server kept
    shown = dict(submitted_fields(form))
    assert (shown["start_year"], shown["end_year"], shown["initial_aum"]) == ("2010", "2020", "250000")
    assert (shown["top_n"], shown["trading_cost_bps"], shown["liquidity_limit"]) == ("20", "25", "10.0")
    assert invalid_number_inputs(form) == []

    job = _run_and_get_job(client, invoker)
    assert job["frequency"] == "monthly"
    assert (job["start_year"], job["end_year"]) == (2010, 2020)
    assert job["initial_aum"] == 250000.0
    assert (job["top_n"], job["top_pct"]) == (20, None)
    assert job["trading_cost_bps"] == 25.0
    assert job["liquidity_limit"] == 10.0
    assert job["factor_combination"] == "integrating"
    assert job["use_market_cap_weight"] is True
    assert job["restrict_fossil_fuels"] is True
    assert job["gics_filter"] == {"level": "industry", "codes": industries}


def test_a_refused_value_keeps_the_last_good_one_and_is_shown(sync_app):
    app, _, _ = sync_app
    client = TestClient(app)

    form = parse_form(client.get("/").text, SIDEBAR)
    form = _post_sidebar(client, form, with_values(
        submitted_fields(form), initial_aum=-5, trading_cost_bps=9999, start_year=1990,
    ))
    shown = dict(submitted_fields(form))
    assert shown["initial_aum"] == "1000"                               # refused: kept
    assert shown["trading_cost_bps"] == str(catalog.MAX_TRADING_COST_BPS)  # clamped
    assert shown["start_year"] == str(catalog.WRDS_FIRST_YEAR)             # clamped
    assert invalid_number_inputs(form) == []
