"""
The S3 run store: records under their own prefix, read by every Lambda container, that expire.

All S3 calls go to an in-memory fake with a clock the test moves.
"""

import json

import pytest
from fake_aws import FakeClientError, FakeS3
from fakes import FakeBacktestInvoker, sample_wrds_result
from fastapi.testclient import TestClient

from fl_web.main import create_app
from fl_web.run_store import (
    DEFAULT_TTL_SECONDS,
    PURGE_INTERVAL_SECONDS,
    RUN_STORE_ENV,
    RUNS_DIR,
    DynamoDBRunStore,
    InMemoryRunStore,
    RunStoreConfigError,
    S3RunStore,
    build_run_store,
)
from fl_web.runner import RunCoordinator
from fl_web.storage import RESULTS_DIR, ReadOnlyS3Store

BUCKET = "test-bucket"
PREFIX = "factor-lake-data"
RUNS = f"{PREFIX}/{RUNS_DIR}/"
HOUR = 3600.0


class Clock:
    def __init__(self, now: float = 1_800_000_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def s3(clock):
    return FakeS3(clock=clock)


@pytest.fixture
def store(s3, clock):
    return S3RunStore(bucket=BUCKET, prefix=PREFIX, client=s3, clock=clock)


def _other_container(s3, clock) -> S3RunStore:
    """A second store on the same bucket, as another Lambda container has."""
    return S3RunStore(bucket=BUCKET, prefix=PREFIX, client=s3, clock=clock)


# ---- Records -----------------------------------------------------------------


def test_a_record_is_one_json_object_under_the_runs_prefix(store, s3, clock):
    store.create("abc123def456", {"status": "queued", "job": {"kind": "backtest"}, "result": None})

    assert s3.keys(BUCKET) == [f"{RUNS}abc123def456.json"]
    saved = json.loads(s3.objects[(BUCKET, f"{RUNS}abc123def456.json")]["Body"])
    assert saved["run_id"] == "abc123def456"
    assert saved["created_at"] == clock.now
    assert saved["expires_at"] == int(clock.now + DEFAULT_TTL_SECONDS)
    assert s3.objects[(BUCKET, f"{RUNS}abc123def456.json")]["ContentType"] == "application/json"


def test_create_get_update_round_trip(store, clock):
    store.create("run1", {"status": "queued", "result": None, "error": None})
    assert store.get("run1")["status"] == "queued"

    clock.now += 5
    updated = store.update("run1", {"status": "completed", "result": sample_wrds_result()})
    assert updated["status"] == "completed"
    assert updated["updated_at"] == clock.now

    read = store.get("run1")
    assert read["result"] == sample_wrds_result()        # floats, lists, nested dicts and None survive
    assert read["created_at"] == clock.now - 5


def test_another_container_reads_what_the_worker_wrote(store, s3, clock):
    store.create("run1", {"status": "queued"})
    worker = _other_container(s3, clock)
    worker.update("run1", {"status": "completed", "analysis_id": "a" * 64})
    assert store.get("run1")["analysis_id"] == "a" * 64


def test_a_result_larger_than_a_dynamodb_item_is_kept(store):
    big = {"portfolio_values": [float(i) for i in range(120_000)]}     # about 1 MB of JSON
    store.create("big", {"status": "completed", "result": big})
    assert store.get("big")["result"] == big


def test_missing_records(store):
    assert store.get("nothere") is None
    assert store.update("nothere", {"status": "running"}) is None


def test_a_missing_record_reads_as_missing_without_list_bucket(store, s3):
    s3.can_list = False                    # S3 then answers AccessDenied for a missing object
    assert store.get("nothere") is None


def test_other_read_errors_are_not_hidden(store, s3, monkeypatch):
    def slow_down(Bucket, Key):  # noqa: N803
        raise FakeClientError("SlowDown", "GetObject")
    monkeypatch.setattr(s3, "get_object", slow_down)
    with pytest.raises(FakeClientError):
        store.get("run1")


@pytest.mark.parametrize("run_id", ["", "../backtest-results/x", "a/b", "a.json", "x" * 65, "run 1"])
def test_only_run_ids_reach_s3(store, s3, run_id):
    assert store.get(run_id) is None
    assert store.update(run_id, {"status": "running"}) is None
    with pytest.raises(ValueError):
        store.create(run_id, {"status": "queued"})
    assert s3.calls == []


def test_nothing_is_written_or_deleted_outside_the_runs_prefix(store, s3, clock):
    analysis = f"{PREFIX}/{RESULTS_DIR}/{'a' * 64}.json"
    s3.put_object(Bucket=BUCKET, Key=analysis, Body=b"{}")
    s3.put_object(Bucket=BUCKET, Key=f"{PREFIX}/{RUNS_DIR}-other/keep.json", Body=b"{}")
    s3.calls.clear()

    store.create("run1", {"status": "queued"})
    store.update("run1", {"status": "running"})
    clock.now += DEFAULT_TTL_SECONDS + PURGE_INTERVAL_SECONDS + 1
    store.create("run2", {"status": "queued"})          # triggers the clean-up, which deletes run1
    store.purge_expired()

    changed = [key for call, key in s3.calls if call in ("put_object", "delete_object")]
    assert changed and all(key.startswith(RUNS) for key in changed)
    assert set(s3.keys(BUCKET)) == {analysis, f"{RUNS}run2.json", f"{PREFIX}/{RUNS_DIR}-other/keep.json"}


def test_list_recent_is_newest_first(store, clock):
    for i in range(5):
        store.create(f"run{i}", {"status": "queued"})
        clock.now += 10
    assert [r["run_id"] for r in store.list_recent(limit=3)] == ["run4", "run3", "run2"]


# ---- Expiry ------------------------------------------------------------------


def test_a_record_read_after_its_time_is_gone(store, s3, clock):
    store.create("run1", {"status": "completed"})
    clock.now += DEFAULT_TTL_SECONDS - 1
    assert store.get("run1") is not None

    clock.now += 2
    assert store.get("run1") is None
    assert s3.keys(BUCKET) == []            # and it was deleted


def test_an_update_does_not_extend_the_expiry(store, clock):
    store.create("run1", {"status": "queued"})
    expires = store.get("run1")["expires_at"]
    clock.now += 600
    assert store.update("run1", {"status": "completed"})["expires_at"] == expires


def test_an_expired_record_that_cannot_be_deleted_is_still_hidden(store, s3, clock):
    store.create("run1", {"status": "completed"})
    s3.can_delete = False
    clock.now += DEFAULT_TTL_SECONDS + 1
    assert store.get("run1") is None


def test_purge_deletes_only_old_records_on_every_page(clock):
    s3 = FakeS3(clock=clock, page_size=3)
    store = S3RunStore(bucket=BUCKET, prefix=PREFIX, client=s3, clock=clock)
    for i in range(8):
        store.create(f"old{i}", {"status": "completed"})
    clock.now += DEFAULT_TTL_SECONDS - HOUR
    for i in range(4):
        store.create(f"new{i}", {"status": "completed"})
    clock.now += HOUR + 1                   # the old ones are past their time, the new ones are not

    assert store.purge_expired() == 8
    assert s3.keys(BUCKET) == [f"{RUNS}new{i}.json" for i in range(4)]
    assert store.purge_expired() == 0


def test_purge_never_deletes_a_record_that_has_not_expired(store, s3, clock):
    # Updated late in its life: its file is newer than its creation, so it is kept a little
    # longer, never deleted early
    store.create("run1", {"status": "queued"})
    clock.now += DEFAULT_TTL_SECONDS - 60
    store.update("run1", {"status": "completed"})
    clock.now += 30
    assert store.purge_expired() == 0
    assert store.get("run1") is not None


def test_create_cleans_up_at_most_once_per_interval(store, s3, clock):
    store.create("run1", {"status": "queued"})
    store.create("run2", {"status": "queued"})
    assert [call for call, _ in s3.calls].count("list_objects_v2") == 1

    clock.now += PURGE_INTERVAL_SECONDS + 1
    store.create("run3", {"status": "queued"})
    assert [call for call, _ in s3.calls].count("list_objects_v2") == 2


def test_a_role_without_list_bucket_still_runs_backtests(store, s3):
    s3.can_list = False
    store.create("run1", {"status": "queued"})          # the clean-up is refused, the run is saved
    assert store.get("run1")["status"] == "queued"
    assert "AccessDenied" in store.last_purge_error


# ---- Choosing the store --------------------------------------------------------


def test_one_setting_chooses_the_store():
    assert isinstance(build_run_store({}), InMemoryRunStore)
    assert isinstance(build_run_store({RUN_STORE_ENV: "memory"}), InMemoryRunStore)

    chosen = build_run_store({RUN_STORE_ENV: " S3 ", "FACTOR_LAKE_S3_BUCKET": BUCKET, "FACTOR_LAKE_S3_PREFIX": "p/"})
    assert isinstance(chosen, S3RunStore)
    assert (chosen.bucket, chosen.runs_prefix) == (BUCKET, f"p/{RUNS_DIR}/")

    default_prefix = build_run_store({RUN_STORE_ENV: "s3", "FACTOR_LAKE_S3_BUCKET": BUCKET})
    assert default_prefix.runs_prefix == RUNS


def test_other_settings_alone_do_not_choose_a_store():
    env = {"FACTOR_LAKE_S3_BUCKET": BUCKET, "RUNS_TABLE_NAME": "a-table"}
    assert isinstance(build_run_store(env), InMemoryRunStore)


def test_dynamodb_is_still_available(monkeypatch):
    import boto3

    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: object())
    chosen = build_run_store({RUN_STORE_ENV: "dynamodb", "RUNS_TABLE_NAME": "a-table"})
    assert isinstance(chosen, DynamoDBRunStore) and chosen.table_name == "a-table"


@pytest.mark.parametrize("env, needs", [
    ({RUN_STORE_ENV: "s3"}, "FACTOR_LAKE_S3_BUCKET"),
    ({RUN_STORE_ENV: "dynamodb"}, "RUNS_TABLE_NAME"),
    ({RUN_STORE_ENV: "redis"}, "memory, s3, dynamodb"),
])
def test_a_store_that_is_not_fully_configured_is_refused(env, needs):
    with pytest.raises(RunStoreConfigError, match=needs):
        build_run_store(env)


def test_each_store_names_its_setting():
    assert (InMemoryRunStore.name, S3RunStore.name, DynamoDBRunStore.name) == ("memory", "s3", "dynamodb")


# ---- The app on the S3 store -----------------------------------------------------


def _app(store, invoker, self_lambda_name=""):
    return create_app(root_path="", store=store, invoker=invoker, s3_store=ReadOnlyS3Store(bucket=""),
                      self_lambda_name=self_lambda_name, background_launcher=lambda fn: fn())


def test_a_run_through_the_app_is_saved_in_s3_and_opens_in_results(store, s3):
    invoker = FakeBacktestInvoker()
    client = TestClient(_app(store, invoker))
    client.post("/partials/factors/add", data={"name": "ROE"})
    assert client.post("/runs", data={"next_run_name": "On S3"}).status_code == 202

    (key,) = s3.keys(BUCKET)
    run_id = key[len(RUNS):-len(".json")]
    assert client.get("/health").json()["run_store"] == "s3"
    assert client.get(f"/runs/{run_id}", headers={"Accept": "application/json"}).json()["status"] == "completed"
    page = client.get(f"/results?run_id={run_id}")
    assert page.status_code == 200 and "On S3" in page.text


def test_the_worker_in_another_container_finishes_the_run(store, s3, clock):
    invoker = FakeBacktestInvoker()
    web = RunCoordinator(store=store, invoker=invoker, self_lambda_name="ui-function")
    run_id = web.submit_run({"kind": "backtest", "initial_aum": 1000.0})
    (function_name, event), = invoker.event_calls
    assert function_name == "ui-function" and web.get_run(run_id)["status"] == "queued"

    worker = RunCoordinator(store=_other_container(s3, clock), invoker=invoker, self_lambda_name="ui-function")
    worker.execute_worker(event["run_id"], event["job"])

    done = web.get_run(run_id)
    assert done["status"] == "completed" and done["analysis_id"] == "a" * 64
