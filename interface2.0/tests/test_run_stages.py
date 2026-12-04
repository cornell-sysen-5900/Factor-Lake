"""
Run progress shows only what is known: Queued until the worker starts, Running in AWS
Lambda while the backtest Lambda works, Done when its result is back. The old four stages
("Loading data", "Ranking", "Rebalancing", "Metrics") were set before the call was made.
"""

import threading

from fakes import FakeBacktestInvoker
from fastapi.testclient import TestClient

from fl_web.main import create_app
from fl_web.run_store import RUN_STAGES, InMemoryRunStore
from fl_web.runner import RunCoordinator
from fl_web.storage import ReadOnlyS3Store

JOB = {"kind": "backtest", "initial_aum": 1000.0}


def test_stage_names():
    assert RUN_STAGES == ("Queued", "Running in AWS Lambda", "Done")


def test_a_run_is_queued_until_its_worker_starts_then_running_then_done():
    """AWS mode: the web Lambda starts a worker (an Event) and the worker runs later."""
    store, invoker = InMemoryRunStore(), FakeBacktestInvoker()
    coordinator = RunCoordinator(store=store, invoker=invoker, self_lambda_name="web-lambda")
    seen = []

    class Watching(FakeBacktestInvoker):
        def invoke_job(self, job):
            seen.append(dict(store.get(run_id)))          # the record while the backtest Lambda works
            return super().invoke_job(job)

    run_id = coordinator.submit_run(JOB)
    queued = coordinator.get_run(run_id)
    assert (queued["status"], queued["stage"], queued["stage_index"]) == ("queued", "Queued", 0)
    assert invoker.event_calls and invoker.event_calls[0][0] == "web-lambda"
    assert invoker.calls == []                             # the backtest Lambda has not been called yet

    coordinator.invoker = Watching()
    coordinator.execute_worker(run_id, JOB)
    assert [(r["status"], r["stage"], r["stage_index"]) for r in seen] == [("running", "Running in AWS Lambda", 1)]
    done = coordinator.get_run(run_id)
    assert (done["status"], done["stage"], done["stage_index"]) == ("completed", "Done", 3)


def test_failed_and_timed_out_runs_say_so():
    store = InMemoryRunStore()
    failing = RunCoordinator(store=store, invoker=FakeBacktestInvoker(fail_message="Lambda said no"),
                             self_lambda_name="", background_launcher=lambda fn: fn())
    failed = failing.get_run(failing.submit_run(JOB))
    assert (failed["status"], failed["stage"], failed["error"]) == ("failed", "Failed", "Lambda said no")
    assert failed["stage_index"] == 1                      # it failed while running: "Done" is not marked

    stalled = RunCoordinator(store=store, invoker=FakeBacktestInvoker(), self_lambda_name="web-lambda",
                             worker_timeout_seconds=-1)
    timed_out = stalled.get_run(stalled.submit_run(JOB))
    assert (timed_out["status"], timed_out["stage"]) == ("timeout", "Timed out")


def test_the_status_panel_shows_the_true_stage_while_the_lambda_works():
    gate, entered = threading.Event(), threading.Event()

    class Gated(FakeBacktestInvoker):
        def invoke_job(self, job):
            entered.set()
            gate.wait(timeout=5.0)
            return super().invoke_job(job)

    app = create_app(root_path="", store=InMemoryRunStore(), invoker=Gated(),
                     s3_store=ReadOnlyS3Store(bucket=""), self_lambda_name="")
    client = TestClient(app)
    client.post("/partials/factors/add", data={"name": "ROE"})
    submitted = client.post("/runs", data={})
    assert submitted.status_code == 202
    assert entered.wait(timeout=5.0)
    run_id = next(iter(app.state.store._records))

    panel = client.get(f"/runs/{run_id}").text
    assert "RUNNING" in panel and "Running in AWS Lambda" in panel
    assert '<span class="stage done">' in panel                 # 1. Queued is behind it
    assert '<span class="stage active">' in panel               # 2. Running in AWS Lambda
    assert panel.count('class="stage done"') == 1
    assert "reports no progress until it finishes" in panel
    for old in ("Loading data", "Ranking", "Rebalancing", "Metrics"):
        assert old not in panel

    gate.set()
    for _ in range(100):
        if app.state.coordinator.get_run(run_id)["status"] == "completed":
            break
        threading.Event().wait(0.02)
    done = client.get(f"/runs/{run_id}", headers={"Accept": "application/json"}).json()
    assert (done["status"], done["stage"]) == ("completed", "Done")
