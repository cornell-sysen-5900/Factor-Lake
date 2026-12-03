"""Async run lifecycle tests: success, slow Lambda, failed Lambda, worker timeout, repeats, and self-invoke."""

import threading
import time
from typing import Any, Dict

from fakes import FakeBacktestInvoker
from fastapi.testclient import TestClient

from fl_web import lambda_handler
from fl_web.main import create_app
from fl_web.run_store import InMemoryRunStore
from fl_web.runner import RunCoordinator
from fl_web.storage import ReadOnlyS3Store


def _valid_json_payload() -> Dict[str, Any]:
    return {
        "factors": ["ROE", "12-1 Mo Momentum"],
        "factor_directions": {"ROE": "top", "12-1 Mo Momentum": "top"},
        "frequency": "quarterly",
        "start_year": 2018,
        "end_year": 2020,
        "initial_aum": 1000.0,
    }


def test_async_run_success_html_and_json(sync_app):
    app, invoker, _ = sync_app
    client = TestClient(app)

    # Add a factor via HTMX first
    r = client.post("/partials/factors/add", data={"name": "ROE"})
    assert r.status_code == 200

    # Submit async run via HTML form
    r = client.post("/runs", data={"next_run_name": "Quality Run", "next_run_note": "Testing"})
    assert r.status_code == 202
    assert len(invoker.calls) == 1

    # Also test JSON submit + poll
    r_json = client.post(
        "/runs",
        json=_valid_json_payload(),
        headers={"Accept": "application/json"},
    )
    assert r_json.status_code == 202
    data = r_json.json()
    run_id = data["run_id"]
    assert data["poll_url"] == f"/runs/{run_id}"

    poll_json = client.get(f"/runs/{run_id}", headers={"Accept": "application/json"})
    assert poll_json.status_code == 200
    rec = poll_json.json()
    assert rec["status"] == "completed"
    assert rec["result"]["cagr"] == 0.118

    # HTML poll on completed run returns HX-Redirect to /results?run_id=...
    poll_html = client.get(f"/runs/{run_id}")
    assert poll_html.status_code == 200
    assert poll_html.headers.get("HX-Redirect") == f"/results?run_id={run_id}"


def test_slow_lambda_polls_every_2s_then_completes():
    gate = threading.Event()

    class GatedInvoker(FakeBacktestInvoker):
        def invoke_job(self, job):
            gate.wait(timeout=5.0)
            return super().invoke_job(job)

    invoker = GatedInvoker()
    store = InMemoryRunStore()
    app = create_app(
        root_path="",
        store=store,
        invoker=invoker,
        s3_store=ReadOnlyS3Store(bucket=""),
        self_lambda_name="",
    )
    client = TestClient(app)

    r = client.post("/runs", json=_valid_json_payload(), headers={"Accept": "application/json"})
    assert r.status_code == 202
    run_id = r.json()["run_id"]

    # While worker is blocked on the slow Lambda, HTML poll must show running + hx-trigger="every 2s"
    poll_running = client.get(f"/runs/{run_id}")
    assert poll_running.status_code == 200
    assert 'hx-trigger="every 2s"' in poll_running.text
    assert f'hx-get="/runs/{run_id}"' in poll_running.text

    # Unblock the slow Lambda and wait briefly for background thread to finish
    gate.set()
    for _ in range(50):
        rec = store.get(run_id)
        if rec and rec["status"] == "completed":
            break
        time.sleep(0.02)

    poll_done = client.get(f"/runs/{run_id}")
    assert poll_done.headers.get("HX-Redirect") == f"/results?run_id={run_id}"


def test_failed_lambda_records_exact_error_and_supports_rerun():
    invoker = FakeBacktestInvoker(fail_message="WRDS parquet missing for 2026-09")
    store = InMemoryRunStore()
    app = create_app(
        root_path="",
        store=store,
        invoker=invoker,
        s3_store=ReadOnlyS3Store(bucket=""),
        self_lambda_name="",
        background_launcher=lambda fn: fn(),
    )
    client = TestClient(app)

    r = client.post("/runs", json=_valid_json_payload(), headers={"Accept": "application/json"})
    run_id = r.json()["run_id"]

    poll = client.get(f"/runs/{run_id}")
    assert poll.status_code == 200
    assert "WRDS parquet missing for 2026-09" in poll.text
    assert f"/runs/{run_id}/rerun" in poll.text
    assert 'hx-trigger="every 2s"' not in poll.text

    # Fix the invoker and trigger Re-run
    invoker.fail_message = None
    rerun = client.post(f"/runs/{run_id}/rerun")
    assert rerun.status_code == 202
    assert len(invoker.calls) == 2


def test_worker_never_finishes_transitions_to_timeout_state():
    invoker = FakeBacktestInvoker()
    store = InMemoryRunStore()
    # Background launcher is a no-op, simulating a worker that crashed/vanished before finishing
    app = create_app(
        root_path="",
        store=store,
        invoker=invoker,
        s3_store=ReadOnlyS3Store(bucket=""),
        worker_timeout_seconds=0.05,
        self_lambda_name="",
        background_launcher=lambda fn: None,
    )
    client = TestClient(app)

    r = client.post("/runs", json=_valid_json_payload(), headers={"Accept": "application/json"})
    run_id = r.json()["run_id"]

    time.sleep(0.08)
    poll_json = client.get(f"/runs/{run_id}", headers={"Accept": "application/json"})
    assert poll_json.status_code == 200
    assert poll_json.json()["status"] == "timeout"
    assert "did not finish" in poll_json.json()["error"].lower()

    poll_html = client.get(f"/runs/{run_id}")
    assert "did not finish" in poll_html.text.lower()
    assert f"/runs/{run_id}/rerun" in poll_html.text


def test_same_settings_run_twice_and_max_five_saved_runs(sync_app):
    app, invoker, _ = sync_app
    client = TestClient(app)

    run_ids = []
    for _ in range(6):
        r = client.post("/runs", json=_valid_json_payload(), headers={"Accept": "application/json"})
        assert r.status_code == 202
        rid = r.json()["run_id"]
        run_ids.append(rid)
        # Poll to register the completed run in the session's saved_run_ids
        client.get(f"/runs/{rid}")

    # Repeated identical settings get distinct run IDs
    assert len(set(run_ids)) == 6
    assert len(invoker.calls) == 6

    # Results page keeps at most 5 saved runs (newest first), dropping the oldest
    res_page = client.get("/results")
    assert res_page.status_code == 200
    assert run_ids[-1] in res_page.text
    assert run_ids[0] not in res_page.text


def test_self_invoking_worker_payload_and_lambda_handler_dispatch():
    invoker = FakeBacktestInvoker()
    store = InMemoryRunStore()
    coord = RunCoordinator(
        store=store,
        invoker=invoker,
        self_lambda_name="fl-interface2-web",
        run_mode="worker",
    )

    job = {
        "data_mode": "wrds",
        "kind": "backtest",
        "factors": ["f_roe"],
        "factor_directions": {"f_roe": "top"},
        "frequency": "quarterly",
        "start_year": 2018,
        "end_year": 2020,
        "initial_aum": 1000.0,
    }
    run_id = coord.submit_run(job, name="AWS Self-Invoke")
    assert len(invoker.event_calls) == 1
    fn_name, payload = invoker.event_calls[0]
    assert fn_name == "fl-interface2-web"
    assert payload == {"_worker": "run_backtest", "run_id": run_id, "job": job}

    # Now invoke lambda_handler.handler with that exact worker event
    old_coord = lambda_handler.app.state.coordinator
    try:
        lambda_handler.app.state.coordinator = coord
        result = lambda_handler.handler(payload, None)
        assert result["status"] == "completed"
        assert store.get(run_id)["status"] == "completed"
    finally:
        lambda_handler.app.state.coordinator = old_coord


def test_event_s3_poll_fallback_mode():
    invoker = FakeBacktestInvoker()
    store = InMemoryRunStore()
    coord = RunCoordinator(
        store=store,
        invoker=invoker,
        self_lambda_name="fl-interface2-web",
        run_mode="event_s3_poll",
    )
    job = {"data_mode": "wrds", "kind": "backtest", "initial_aum": 1000.0}
    run_id = coord.submit_run(job)
    assert len(invoker.event_calls) == 1
    fn_name, payload = invoker.event_calls[0]
    assert fn_name == "mock-backtest-lambda"
    assert payload == job
    assert store.get(run_id)["mode"] == "event_s3_poll"
