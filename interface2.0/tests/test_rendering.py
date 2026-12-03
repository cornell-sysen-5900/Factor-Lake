"""Rendering, skin switching, SVG charts, strategy IO, and read-only Legacy saved analysis tests."""

import json

from fakes import FakeBacktestInvoker, sample_wrds_result
from fastapi.testclient import TestClient

from fl_web.main import create_app
from fl_web.run_store import InMemoryRunStore
from fl_web.storage import ReadOnlyS3Store


def test_all_six_tabs_and_htmx_version(sync_app):
    app, _, _ = sync_app
    client = TestClient(app)

    for path in ("/", "/results", "/compare", "/scoreboard", "/data-viewer", "/about"):
        resp = client.get(path)
        assert resp.status_code == 200, f"Failed {path}"
        assert "htmx.org@2.0.4" in resp.text
        assert "F1" in resp.text and "F6" in resp.text
        assert "plotly" not in resp.text.lower()
        assert "chart.js" not in resp.text.lower()


def test_skin_switching_terminal_default_and_modern_override(sync_app):
    app, _, _ = sync_app
    client = TestClient(app)

    # Default is Terminal
    r1 = client.get("/")
    assert 'data-skin="terminal"' in r1.text

    # Query param ?skin=modern overrides and persists in cookie
    r2 = client.get("/?skin=modern")
    assert 'data-skin="modern"' in r2.text

    # Subsequent request remembers modern via cookie
    r3 = client.get("/about")
    assert 'data-skin="modern"' in r3.text

    # ?skin=terminal switches back
    r4 = client.get("/about?skin=terminal")
    assert 'data-skin="terminal"' in r4.text

    # Stylesheet serves both skins via CSS variables
    css = client.get("/static/theme.css")
    assert css.status_code == 200
    assert '[data-skin="terminal"]' in css.text
    assert '[data-skin="modern"]' in css.text
    assert "#b31b1b" in css.text.lower()  # Cornell red
    assert "#ffa028" in css.text.lower()  # Bloomberg amber


def test_sticky_runbar_disabled_until_factor_selected_or_100pct(sync_app):
    app, _, _ = sync_app
    client = TestClient(app)

    r = client.get("/")
    assert "disabled" in r.text
    assert "Select at least one factor" in r.text

    # Adding a factor enables the Run button
    client.post("/partials/factors/add", data={"name": "ROE"})
    bar = client.get("/partials/runbar")
    assert "disabled" not in bar.text
    assert "1 factor(s) selected" in bar.text

    # Removing it disables again
    client.post("/partials/factors/remove", data={"name": "ROE"})
    bar2 = client.get("/partials/runbar")
    assert "disabled" in bar2.text

    # Setting Hold to Top 100% enables Run with 0 factors (whole filter)
    client.post("/partials/sidebar", data={"hold_mode": "pct", "top_pct": "100"})
    bar3 = client.get("/partials/runbar")
    assert "disabled" not in bar3.text


def test_results_kpis_svg_charts_cohorts_ranked_and_benchmark_switch(sync_app):
    app, _, _ = sync_app
    client = TestClient(app)

    client.post("/partials/factors/preset", data={"preset": "quality_momentum"})
    r = client.post("/runs", data={"next_run_name": "QV Strategy"})
    assert r.status_code == 202

    # Poll JSON to get run_id, then HTML to register it
    run_id = next(iter(app.state.store._records.keys()))
    client.get(f"/runs/{run_id}")

    page = client.get(f"/results?run_id={run_id}")
    assert page.status_code == 200
    assert "QV Strategy" in page.text
    # KPIs from sample_wrds_result (real values, never placeholders)
    assert "11.80%" in page.text  # CAGR
    assert "0.912" in page.text   # Sharpe
    assert "-12.59%" in page.text # Max Drawdown
    assert "75.0%" in page.text   # Win Rate
    assert "0.642" in page.text   # Information Ratio
    # Server-side SVGs rendered
    assert page.text.count("<svg ") >= 3
    # Factor Risk & Liquidity sections rendered
    assert "Factor Risk" in page.text
    assert "Liquidity" in page.text

    # Benchmark selector fragment
    bench_svg = client.get(f"/partials/results/growth?run_id={run_id}&bench=growth")
    assert bench_svg.status_code == 200
    assert "<svg " in bench_svg.text
    assert "IWO" in bench_svg.text

    # Top vs Bottom cohort SVG fragment
    coh = client.post(f"/partials/results/{run_id}/cohort", data={"cohort_pct": "10"})
    assert coh.status_code == 200
    assert "<svg " in coh.text
    assert "Top 10%" in coh.text

    # Ranked stocks table fragment
    ranked = client.post(f"/partials/results/{run_id}/ranked", data={"rebalance_date": "2018-12-31"})
    assert ranked.status_code == 200
    assert "AAPL" in ranked.text
    assert "MSFT" in ranked.text


def test_strategy_export_and_import_roundtrip(sync_app):
    app, _, _ = sync_app
    client = TestClient(app)

    client.post("/partials/factors/add", data={"name": "ROE"})
    client.post("/partials/sidebar", data={"frequency": "monthly", "trading_cost_bps": "25", "liquidity_limit": "10.0"})

    exp = client.get("/strategy/export")
    assert exp.status_code == 200
    doc = json.loads(exp.text)
    assert doc["schema_version"] == 1
    assert doc["data_mode"] == "wrds"
    assert doc["settings"]["frequency"] == "monthly"
    assert doc["settings"]["trading_cost_bps"] == 25
    assert doc["settings"]["liquidity_limit"] == 10.0

    # Clear parameters, then import the exported JSON back
    client.post("/partials/clear")
    imp = client.post("/strategy/import", content=exp.text, headers={"Content-Type": "application/json"})
    assert imp.status_code == 200
    assert imp.headers.get("HX-Redirect") == "/"

    # Reject Legacy strategy JSON on import
    bad_doc = json.loads(exp.text)
    bad_doc["data_mode"] = "legacy"
    bad_imp = client.post(
        "/strategy/import",
        content=json.dumps(bad_doc),
        headers={"Content-Type": "application/json"},
    )
    assert bad_imp.status_code == 422


def test_readonly_legacy_saved_analysis_open_and_compare():
    """Legacy analyses cannot be run fresh, but saved Legacy IDs can be opened and compared read-only."""

    class FakeLegacyS3Store(ReadOnlyS3Store):
        def load_saved_analysis(self, raw_id: str):
            return {
                "id": "a" * 64,
                "mode": "legacy",
                "summary": "Legacy ROE 2010-2020",
                "job": {
                    "data_mode": "legacy",
                    "factors": ["ROE"],
                    "factor_directions": {"ROE": "top"},
                    "start_year": 2010,
                    "end_year": 2020,
                    "initial_aum": 1000.0,
                },
                "result": sample_wrds_result(1000.0),
            }

    app = create_app(
        root_path="",
        store=InMemoryRunStore(),
        invoker=FakeBacktestInvoker(),
        s3_store=FakeLegacyS3Store(bucket="mock-bucket"),
        self_lambda_name="",
        background_launcher=lambda fn: fn(),
    )
    client = TestClient(app)

    # Open saved Legacy ID
    r = client.post("/partials/results/open", data={"analysis_id": "a" * 64})
    assert r.status_code == 200
    assert r.headers.get("HX-Redirect") == f"/results?run_id={'a' * 64}"

    # View it on Results
    res = client.get(f"/results?run_id={'a' * 64}")
    assert res.status_code == 200
    assert "Legacy ROE 2010-2020" in res.text

    # Run a WRDS strategy so we can compare Legacy vs WRDS side-by-side
    client.post("/partials/factors/add", data={"name": "ROE"})
    client.post("/runs", data={"next_run_name": "WRDS ROE"})
    wrds_id = next(iter(app.state.store._records.keys()))
    client.get(f"/runs/{wrds_id}")

    # Compare saved Legacy ID vs WRDS run on Compare page
    client.post("/partials/compare/update", data={"slot_0": "a" * 64, "slot_1": wrds_id})
    cmp = client.get("/compare")
    assert cmp.status_code == 200
    assert "Legacy ROE 2010-2020" in cmp.text
    assert "WRDS ROE" in cmp.text


def test_data_viewer_gated_preview(sync_app, monkeypatch):
    app, _, _ = sync_app
    client = TestClient(app)
    monkeypatch.setenv("FACTOR_LAKE_WRDS_PREVIEW_APPROVED", "true")

    preview = client.post("/partials/preview")
    assert preview.status_code == 200
    assert "MSFT" in preview.text
    assert "AAPL" in preview.text
