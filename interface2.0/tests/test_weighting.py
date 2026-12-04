"""
Portfolio weighting: every weighting the engine accepts is offered, sent in the job the
way the Streamlit app sends it, and named the same way on saved runs.

Interface 2.0 was built before Rank Weight (#94) and none of its tests noticed the option
was missing; the first three tests here fail when the engine or the job gains a weighting
or an optional field this package does not have.
"""

import inspect
import json
from urllib.parse import urlencode

import pytest
from fakes import FakeBacktestInvoker, sample_wrds_result
from fastapi.testclient import TestClient
from form_html import parse_form, submitted_fields, with_values
from src import wrds_engine, wrds_jobs

from fl_web import catalog, labels
from fl_web.main import create_app
from fl_web.run_store import InMemoryRunStore
from fl_web.storage import ReadOnlyS3Store
from fl_web.validation import ValidationError, validate_and_build_wrds_job

SIDEBAR = "/partials/sidebar"


def _engine_weighting_flags():
    """The engine's weighting switches: run_wrds_backtest's use_*_weight arguments."""
    parameters = inspect.signature(wrds_engine.run_wrds_backtest).parameters
    return {name for name in parameters if name.startswith("use_") and name.endswith("_weight")}


def test_every_weighting_the_engine_accepts_is_offered(sync_app):
    flags = _engine_weighting_flags()
    assert flags, "run_wrds_backtest has no use_*_weight arguments; update this test"
    assert {flag for flag in catalog.WEIGHTING_JOB_FLAGS.values() if flag} == flags
    assert set(catalog.WEIGHTINGS) == set(catalog.WEIGHTING_JOB_FLAGS)

    # ... and the sidebar has a radio for each
    app, _, _ = sync_app
    form = parse_form(TestClient(app).get("/").text, SIDEBAR)
    offered = [a["value"] for a in form["inputs"] if a.get("type") == "radio" and a.get("name") == "weighting"]
    assert offered == list(catalog.WEIGHTINGS)


def test_every_optional_job_field_is_known():
    assert set(catalog.WRDS_OPTIONAL_JOB_FIELDS) == set(wrds_jobs.WRDS_OPTIONAL_JOB_FIELDS)
    # Each optional field is an argument of this package's job builder
    arguments = set(inspect.signature(validate_and_build_wrds_job).parameters)
    assert set(catalog.WRDS_OPTIONAL_JOB_FIELDS) <= arguments


def test_weighting_names_match_the_streamlit_app():
    assert catalog.WEIGHTING_RESULT_LABELS == {
        "equal": wrds_jobs.EQUAL_WEIGHTED,
        "mcap": wrds_jobs.MARKET_CAP_WEIGHTED,
        "rank": wrds_jobs.RANK_WEIGHTED,
    }
    for job in ({}, {"use_market_cap_weight": True}, {"use_rank_weight": True},
                {"use_market_cap_weight": False, "use_rank_weight": True}):
        assert labels.describe_weighting(job) == wrds_jobs.describe_weighting(job)
    source = (wrds_jobs.__file__.replace("src/wrds_jobs.py", "app/rank_weight_ui.py"))
    text = open(source, encoding="utf-8").read()
    assert f'RANK_WEIGHT = "{catalog.WEIGHTING_OPTION_LABELS["rank"]}"' in text


def _post(client, form, fields):
    response = client.post(
        form["url"], content=urlencode(fields), headers={"Content-Type": "application/x-www-form-urlencoded"}
    )
    assert response.status_code == 200
    return parse_form(response.text, SIDEBAR)


@pytest.mark.parametrize("choice, market_cap, rank", [("equal", False, False), ("mcap", True, False),
                                                       ("rank", False, True)])
def test_each_weighting_reaches_the_job(sync_app, choice, market_cap, rank):
    app, invoker, _ = sync_app
    client = TestClient(app)
    client.post("/partials/factors/add", data={"name": "ROE"})
    form = parse_form(client.get("/").text, SIDEBAR)
    form = _post(client, form, with_values(submitted_fields(form), weighting=choice))
    assert dict(submitted_fields(form))["weighting"] == choice

    assert client.post("/runs", data={}).status_code == 202
    job = invoker.calls[-1]
    assert job["use_market_cap_weight"] is market_cap
    assert ("use_rank_weight" in job) is rank          # the key exists only for rank weight
    wrds_jobs.validate_wrds_job(job)                    # the Lambda's own check accepts it


def test_rank_weight_needs_a_factor_even_at_top_100(sync_app):
    app, invoker, _ = sync_app
    client = TestClient(app)
    form = parse_form(client.get("/").text, SIDEBAR)
    form = _post(client, form, with_values(submitted_fields(form), top_pct=100))
    assert "disabled" not in client.get("/partials/runbar").text        # Top 100% runs without a factor

    _post(client, form, with_values(submitted_fields(form), weighting="rank"))
    bar = client.get("/partials/runbar").text
    assert "disabled" in bar and "Rank Weight needs at least one factor" in bar
    assert client.post("/runs", data={}).status_code == 422
    assert invoker.calls == []

    with pytest.raises(ValidationError, match="at least one factor"):
        validate_and_build_wrds_job(factors=[], factor_directions={}, top_pct=100.0, use_rank_weight=True)
    with pytest.raises(ValidationError, match="not both"):
        validate_and_build_wrds_job(factors=["ROE"], factor_directions={}, use_market_cap_weight=True,
                                    use_rank_weight=True)


def test_rank_weight_survives_strategy_export_import_and_follow_up_jobs(sync_app):
    app, invoker, store = sync_app
    client = TestClient(app)
    client.post("/partials/factors/add", data={"name": "ROE"})
    form = parse_form(client.get("/").text, SIDEBAR)
    _post(client, form, with_values(submitted_fields(form), weighting="rank"))

    exported = client.get("/strategy/export").text
    assert json.loads(exported)["settings"]["use_rank_weight"] is True
    client.post("/partials/clear")
    assert dict(submitted_fields(parse_form(client.get("/").text, SIDEBAR)))["weighting"] == "equal"
    client.post("/strategy/import", content=exported, headers={"Content-Type": "application/json"})
    assert dict(submitted_fields(parse_form(client.get("/").text, SIDEBAR)))["weighting"] == "rank"

    # Equal and market cap weighted strategies have no use_rank_weight key, as in the Streamlit app
    _post(client, parse_form(client.get("/").text, SIDEBAR),
          with_values(submitted_fields(parse_form(client.get("/").text, SIDEBAR)), weighting="equal"))
    assert "use_rank_weight" not in json.loads(client.get("/strategy/export").text)["settings"]
    bad = json.loads(exported)
    bad["settings"]["use_rank_weight"] = False
    assert client.post("/strategy/import", content=json.dumps(bad),
                       headers={"Content-Type": "application/json"}).status_code == 422

    # A rank weighted run's cohort comparison and ranked list are rank weighted too
    client.post("/strategy/import", content=exported, headers={"Content-Type": "application/json"})
    assert client.post("/runs", data={}).status_code == 202
    run_id = next(iter(store._records))
    client.get(f"/runs/{run_id}")
    client.post(f"/partials/results/{run_id}/cohort", data={"cohort_pct": "10"})
    client.post(f"/partials/results/{run_id}/ranked", data={"rebalance_date": "2018-12-31"})
    kinds = {job["kind"]: job for job in invoker.calls}
    assert set(kinds) == {"backtest", "cohort", "ranked"}
    assert all(job.get("use_rank_weight") is True for job in kinds.values())


def _saved_app(job):
    class Store(ReadOnlyS3Store):
        def load_saved_analysis(self, raw_id):
            return {"id": "d" * 64, "job": job, "result": sample_wrds_result(1000.0), "summary": "Saved run"}

    return create_app(root_path="", store=InMemoryRunStore(), invoker=FakeBacktestInvoker(),
                      s3_store=Store(bucket="mock-bucket"), self_lambda_name="",
                      background_launcher=lambda fn: fn())


@pytest.mark.parametrize("flags, shown", [
    ({"use_market_cap_weight": False, "use_rank_weight": True}, "Rank Weighted"),
    ({"use_market_cap_weight": True}, "Market Cap Weighted"),
    ({"use_market_cap_weight": False}, "Equal Weighted"),
])
def test_saved_runs_show_their_weighting(flags, shown):
    job = {"kind": "backtest", "data_mode": "wrds", "factors": ["f_roe"], "factor_directions": {"f_roe": "top"},
           "factor_labels": {"f_roe": "ROE"}, "frequency": "quarterly", "start_year": 2010, "end_year": 2020,
           "initial_aum": 1000.0, "top_pct": 10.0, "factor_combination": "mixing", **flags}
    client = TestClient(_saved_app(job))
    client.post("/partials/results/open", data={"analysis_id": "d" * 64})
    page = client.get(f"/results?run_id={'d' * 64}").text
    assert f"<strong>Weighting:</strong> {shown}" in page
    others = set(catalog.WEIGHTING_RESULT_LABELS.values()) - {shown}
    assert not any(f"<strong>Weighting:</strong> {other}" in page for other in others)
