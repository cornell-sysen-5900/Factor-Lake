"""Favicon, readable validation messages, Streamlit-style labels and x-axis years."""

import re

import pytest
from app import compare as main_compare
from fakes import FakeBacktestInvoker, sample_wrds_result
from fastapi.testclient import TestClient
from src import trading_costs, wrds_calendar, wrds_jobs, wrds_liquidity

from fl_web import catalog, labels, svg_charts
from fl_web.main import create_app
from fl_web.run_store import InMemoryRunStore
from fl_web.storage import ReadOnlyS3Store

# ---- favicon ---------------------------------------------------------------------------


@pytest.mark.parametrize("root_path", ["", "/prod"])
def test_every_page_links_a_favicon_that_exists(root_path):
    app = create_app(root_path=root_path, store=InMemoryRunStore(), invoker=FakeBacktestInvoker(),
                     s3_store=ReadOnlyS3Store(bucket=""), self_lambda_name="", background_launcher=lambda fn: fn())
    client = TestClient(app)
    for path in ("/", "/results", "/compare", "/scoreboard", "/data-viewer", "/about"):
        assert f'<link rel="icon" type="image/svg+xml" href="{root_path}/static/favicon.svg">' in client.get(path).text
    icon = client.get(f"{root_path}/static/favicon.svg")
    assert icon.status_code == 200 and icon.text.lstrip().startswith("<svg")


# ---- validation messages ---------------------------------------------------------------


@pytest.mark.parametrize("body, expected", [
    ({"factors": []}, "Missing required field(s): factor_directions."),
    ({}, "Missing required field(s): factors, factor_directions."),
    ({"factors": ["ROE"], "factor_directions": {}, "colour": "red"}, "Unknown field(s): colour."),
    ({"factors": ["ROE"], "factor_directions": ["top"]}, "factor_directions must be an object"),
    ({"factors": [], "factor_directions": {}}, "Select at least one factor"),
    ({"factors": ["Not A Factor"], "factor_directions": {}}, "Unsupported WRDS factor"),
    (["ROE"], "The request body must be a JSON object."),
])
def test_json_requests_get_a_readable_message(sync_app, body, expected):
    app, invoker, _ = sync_app
    response = TestClient(app).post("/runs", json=body, headers={"Accept": "application/json"})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert expected in detail
    assert "validate_and_build_wrds_job" not in detail and "keyword" not in detail and "argument" not in detail
    assert invoker.calls == []


def test_a_body_that_is_not_json_and_the_name_and_note_fields(sync_app):
    app, invoker, _ = sync_app
    client = TestClient(app)
    bad = client.post("/runs", content="{not json", headers={"Content-Type": "application/json",
                                                              "Accept": "application/json"})
    assert bad.status_code == 422 and bad.json()["detail"] == "The request body is not valid JSON."

    ok = client.post("/runs", json={"factors": ["ROE"], "factor_directions": {"ROE": "top"}, "name": "My run",
                                    "note": "A note"}, headers={"Accept": "application/json"})
    assert ok.status_code == 202
    record = client.get(ok.json()["poll_url"], headers={"Accept": "application/json"}).json()
    assert (record["name"], record["note"]) == ("My run", "A note")


# ---- labels ----------------------------------------------------------------------------

HOLD_JOBS = [{"top_pct": 10.0}, {"top_pct": 12.5}, {"top_pct": 100.0}, {"top_pct": None, "top_n": 20},
             {"top_pct": None, "top_n": 1}, {}]


def test_labels_match_the_streamlit_app():
    assert catalog.WRDS_FREQUENCY_LABELS == wrds_calendar.FREQUENCY_LABELS
    assert catalog.FACTOR_COMBINATION_LABELS == main_compare.COMBINATION_LABELS
    for job in HOLD_JOBS:
        assert labels.describe_hold(job) == wrds_jobs.describe_hold(job)
    for bps in (0, 25.0, 12.5):
        assert labels.describe_trading_cost({"trading_cost_bps": bps}) == trading_costs.describe_trading_cost(bps)
    for limit in (None, 20.0, 10.0, 5.0):
        assert labels.describe_liquidity_limit({"liquidity_limit": limit}) == \
               wrds_liquidity.describe_liquidity_limit(limit)
    assert labels.frequency_label({"data_mode": "wrds", "frequency": "quarterly"}) == "Quarterly"
    assert labels.frequency_label({"frequency": "anything"}) == "Annual"          # Legacy
    assert labels.source_label({"data_mode": "wrds"}) == "WRDS" and labels.source_label({}) == "Legacy"


def test_results_and_compare_show_labels_not_raw_values(sync_app):
    app, _, store = sync_app
    client = TestClient(app)
    client.post("/partials/factors/add", data={"name": "ROE"})
    industry = sorted(catalog.GICS_TABLES["industry"])[0]
    client.post("/partials/sidebar", data={"has_sidebar": "1", "sector_filter_enabled": "1", "gics_level": "industry"})
    client.post("/partials/sidebar", data={"has_sidebar": "1", "sector_filter_enabled": "1", "has_gics_list": "1",
                                           "gics_codes": str(industry), "trading_cost_bps": "25",
                                           "liquidity_limit": "10.0", "hold_mode": "count", "top_n": "20"})
    assert client.post("/runs", data={}).status_code == 202
    run_id = next(iter(store._records))
    client.get(f"/runs/{run_id}")

    page = client.get(f"/results?run_id={run_id}").text
    strip = re.sub(r"\s+", " ", page.split('<div class="card">')[1].split("</div>")[0])
    industry_name = catalog.GICS_TABLES["industry"][industry].replace("&", "&amp;")
    for shown in ("<strong>Data source:</strong> WRDS", "<strong>Frequency:</strong> Quarterly",
                  "<strong>Combination:</strong> Mixing", "<strong>Weighting:</strong> Equal Weighted",
                  "<strong>Hold:</strong> Top 20 stocks", "<strong>Trading cost:</strong> 25 bps",
                  "<strong>Liquidity limit:</strong> Max 10% of daily volume",
                  f"<strong>Filter:</strong> Industry: {industry_name}"):
        assert shown in strip, shown
    for raw in ("quarterly", "mixing", "10.0%", "25.0 bps"):
        assert raw not in strip, raw
    assert f"Run {run_id[:6]} (Quarterly)" in page

    client.post("/partials/sidebar", data={"has_sidebar": "1", "hold_mode": "pct", "top_pct": "10",
                                           "liquidity_limit": ""})
    client.post("/runs", data={})
    other = next(r for r in store._records if r != run_id)
    client.get(f"/runs/{other}")
    assert "<strong>Hold:</strong> Top 10%" in client.get(f"/results?run_id={other}").text

    client.post("/partials/compare/update", data={"slot_0": run_id, "slot_1": other})
    table = client.get("/compare").text.split("<tbody>")[1]
    for shown in ("<td>WRDS</td>", "<td>Quarterly</td>", "<td>Mixing</td>", "<td>Top 20 stocks</td>",
                  "<td>Top 10%</td>", "<td>25 bps</td>", "<td>Max 10% of daily volume</td>", "<td>No limit</td>"):
        assert shown in table, shown
    assert "<td>quarterly</td>" not in table and "<td>mixing</td>" not in table


# ---- x-axis years ----------------------------------------------------------------------


def _quarter_ends(first_year, last_year, start_month=3):
    days = {3: 31, 6: 30, 9: 30, 12: 31}
    return [f"{y}-{m:02d}-{days[m]}" for y in range(first_year, last_year + 1) for m in (3, 6, 9, 12)
            if (y, m) >= (first_year, start_month)]


def _axis_years(svg):
    return re.findall(r'text-anchor="middle"[^>]*>(\d{4})</text>', svg)


@pytest.mark.parametrize("dates", [
    _quarter_ends(2009, 2020, start_month=12),                 # the run that showed "2020 2020"
    _quarter_ends(2002, 2026),
    [f"{y}-{m:02d}-28" for y in range(2015, 2021) for m in range(1, 13)],
    [str(y) for y in range(2008, 2025)],                       # Legacy: one label per year
    ["2018-03-31", "2018-06-30"],
])
def test_no_year_is_printed_twice_on_the_x_axis(dates):
    values = [1000.0 * (1 + 0.01 * i) for i in range(len(dates))]
    for svg in (svg_charts.growth_of_one_svg(dates, values, [1.0] * (len(dates) - 1)),
                svg_charts.drawdown_svg(dates, values)):
        years = _axis_years(svg)
        assert years, "the chart has no year labels"
        assert len(years) == len(set(years)), years
        assert years == sorted(years) and len(years) <= 8

    ticks = svg_charts.year_tick_indices(dates)
    assert all(i == 0 or str(dates[i])[:4] != str(dates[i - 1])[:4] for i in ticks)   # each at a year's first point


def test_a_short_first_year_does_not_crowd_the_left_edge():
    dates = _quarter_ends(2009, 2020, start_month=12)          # 2009 has one point
    labels_shown = [dates[i][:4] for i in svg_charts.year_tick_indices(dates)]
    assert labels_shown[0] == "2010" and "2020" in labels_shown or labels_shown[-1] >= "2019"
    assert sample_wrds_result()["years"]                       # the fixture still drives the other chart tests
