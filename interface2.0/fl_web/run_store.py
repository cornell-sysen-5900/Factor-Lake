"""
RunStore interface with three implementations, chosen by FACTOR_LAKE_RUN_STORE:
- InMemoryRunStore ("memory", the default): local `uvicorn` development and unit tests.
- S3RunStore ("s3"): AWS Lambda; one JSON object per run under its own S3 prefix, with expiry.
- DynamoDBRunStore ("dynamodb"): AWS Lambda with an on-demand table with TTL (RUNS_TABLE_NAME).
"""

import abc
import json
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional

# What is actually known about a run: it waits for its worker, the backtest Lambda is
# working on it, or its result is back. The Lambda reports no progress while it runs, so
# there are no finer stages.
STAGE_QUEUED, STAGE_RUNNING, STAGE_DONE = "Queued", "Running in AWS Lambda", "Done"
RUN_STAGES = (STAGE_QUEUED, STAGE_RUNNING, STAGE_DONE)
STAGE_FAILED, STAGE_TIMEOUT = "Failed", "Timed out"
DEFAULT_TTL_SECONDS = 24 * 3600
DEFAULT_WORKER_TIMEOUT_SECONDS = 600

# The one setting that chooses the store
RUN_STORE_ENV = "FACTOR_LAKE_RUN_STORE"
RUN_STORES = ("memory", "s3", "dynamodb")
# S3RunStore keeps its records in <prefix>/interface2-runs/, apart from the market data and
# the saved analyses (backtest-results/), which this app never writes
RUNS_DIR = "interface2-runs"
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# S3RunStore deletes expired records at most this often per process
PURGE_INTERVAL_SECONDS = 3600.0
# S3 answers 403 for a missing object when the role may not list the bucket
S3_MISSING_CODES = ("NoSuchKey", "404", "NotFound", "AccessDenied", "403")


class RunStoreConfigError(RuntimeError):
    """Raised when FACTOR_LAKE_RUN_STORE names a store that is unknown or not fully configured."""


class RunStore(abc.ABC):
    """Persistence interface for asynchronous backtest run records."""

    # The FACTOR_LAKE_RUN_STORE value that selects this store
    name = ""

    @abc.abstractmethod
    def create(self, run_id: str, record: Dict[str, Any]) -> None:
        """Persist a new run record."""

    @abc.abstractmethod
    def get(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a run record by ID, or None if not found."""

    @abc.abstractmethod
    def update(self, run_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Merge fields into an existing run record and return the updated record."""

    @abc.abstractmethod
    def list_recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        """List recent run records, newest first."""


class InMemoryRunStore(RunStore):
    """Thread-safe in-memory run store for local development and tests."""

    name = "memory"

    def __init__(self, max_entries: int = 200):
        self._lock = threading.Lock()
        self._records: Dict[str, Dict[str, Any]] = {}
        self._max_entries = max_entries

    def create(self, run_id: str, record: Dict[str, Any]) -> None:
        with self._lock:
            now = time.time()
            entry = {
                **record,
                "run_id": run_id,
                "created_at": record.get("created_at", now),
                "updated_at": now,
                "expires_at": int(now + DEFAULT_TTL_SECONDS),
            }
            self._records[run_id] = entry
            if len(self._records) > self._max_entries:
                oldest = sorted(self._records.values(), key=lambda r: r["created_at"])[0]["run_id"]
                self._records.pop(oldest, None)

    def get(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._records.get(run_id)
            return dict(rec) if rec is not None else None

    def update(self, run_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._records.get(run_id)
            if rec is None:
                return None
            rec.update(patch)
            rec["updated_at"] = time.time()
            return dict(rec)

    def list_recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._records.values(), key=lambda r: r.get("created_at", 0), reverse=True)
            return [dict(r) for r in ordered[:limit]]


class DynamoDBRunStore(RunStore):
    """DynamoDB-backed run store for AWS Lambda (on-demand table with TTL on `expires_at`)."""

    name = "dynamodb"

    def __init__(self, table_name: str, region: Optional[str] = None, client: Optional[Any] = None):
        self.table_name = table_name
        if client is None:
            import boto3
            client = boto3.client("dynamodb", region_name=region or "us-east-1")
        self.client = client

    def create(self, run_id: str, record: Dict[str, Any]) -> None:
        now = time.time()
        entry = {
            **record,
            "run_id": run_id,
            "created_at": record.get("created_at", now),
            "updated_at": now,
            "expires_at": int(now + DEFAULT_TTL_SECONDS),
        }
        self.client.put_item(
            TableName=self.table_name,
            Item={
                "run_id": {"S": run_id},
                "payload": {"S": json.dumps(entry, default=str)},
                "expires_at": {"N": str(entry["expires_at"])},
            },
        )

    def get(self, run_id: str) -> Optional[Dict[str, Any]]:
        resp = self.client.get_item(TableName=self.table_name, Key={"run_id": {"S": run_id}})
        item = resp.get("Item")
        if not item:
            return None
        return json.loads(item["payload"]["S"])

    def update(self, run_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        current = self.get(run_id)
        if current is None:
            return None
        current.update(patch)
        current["updated_at"] = time.time()
        self.create(run_id, current)
        return current

    def list_recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        resp = self.client.scan(TableName=self.table_name, Limit=limit)
        items = [json.loads(it["payload"]["S"]) for it in resp.get("Items", [])]
        items.sort(key=lambda r: r.get("created_at", 0), reverse=True)
        return items[:limit]


class S3RunStore(RunStore):
    """
    Run records as JSON objects in S3, one per run: <prefix>/interface2-runs/<run_id>.json.

    Every Lambda container reads the same records, so the worker's updates reach the page
    that polls. Nothing is written outside the runs folder.

    Records expire. Each holds `expires_at` (created + ttl_seconds, never extended by an
    update). A record read after that time is treated as missing and deleted. Old records
    nobody reads again are deleted by purge_expired(), which create() calls at most once
    per PURGE_INTERVAL_SECONDS. That clean-up needs s3:ListBucket; when the role lacks it,
    create() still works and `last_purge_error` says why the clean-up did not run.
    """

    name = "s3"

    def __init__(
        self,
        bucket: str,
        prefix: str = "factor-lake-data",
        region: Optional[str] = None,
        client: Optional[Any] = None,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        clock: Callable[[], float] = time.time,
    ):
        if not bucket:
            raise RunStoreConfigError("The S3 run store needs a bucket (set FACTOR_LAKE_S3_BUCKET).")
        self.bucket = bucket
        clean = (prefix or "").strip("/")
        self.runs_prefix = f"{clean}/{RUNS_DIR}/" if clean else f"{RUNS_DIR}/"
        self.region = region or os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
        self.ttl_seconds = float(ttl_seconds)
        self._client = client
        self._clock = clock
        self._last_purge: Optional[float] = None
        self.last_purge_error: Optional[str] = None

    @property
    def client(self) -> Any:
        if self._client is None:
            import boto3
            self._client = boto3.client("s3", region_name=self.region)
        return self._client

    def key(self, run_id: str) -> str:
        """The record's S3 key. Run IDs are letters, digits, '-' and '_' only, so a key never leaves the folder."""
        if not RUN_ID_RE.match(run_id or ""):
            raise ValueError(f"Not a run ID: {run_id!r}")
        return f"{self.runs_prefix}{run_id}.json"

    def _put(self, run_id: str, entry: Dict[str, Any]) -> None:
        self.client.put_object(
            Bucket=self.bucket,
            Key=self.key(run_id),
            Body=json.dumps(entry, default=str).encode("utf-8"),
            ContentType="application/json",
        )

    def create(self, run_id: str, record: Dict[str, Any]) -> None:
        now = self._clock()
        created = float(record.get("created_at", now))
        entry = {
            **record,
            "run_id": run_id,
            "created_at": created,
            "updated_at": now,
            "expires_at": int(record.get("expires_at") or created + self.ttl_seconds),
        }
        self._put(run_id, entry)
        self._purge_sometimes()

    def get(self, run_id: str) -> Optional[Dict[str, Any]]:
        if not RUN_ID_RE.match(run_id or ""):
            return None
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=self.key(run_id))
        except Exception as exc:
            if _s3_error_code(exc) in S3_MISSING_CODES:
                return None
            raise
        record = json.loads(response["Body"].read().decode("utf-8"))
        if float(record.get("expires_at") or 0) <= self._clock():
            self._delete_quietly(self.key(run_id))
            return None
        return record

    def update(self, run_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        current = self.get(run_id)
        if current is None:
            return None
        current.update(patch)
        current["updated_at"] = self._clock()
        self._put(run_id, current)
        return current

    def delete(self, run_id: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=self.key(run_id))

    def list_recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        newest = sorted(self._list(), key=lambda obj: obj["LastModified"], reverse=True)[:limit]
        records = [self.get(obj["Key"][len(self.runs_prefix):-len(".json")]) for obj in newest]
        found = [r for r in records if r is not None]
        found.sort(key=lambda r: r.get("created_at", 0), reverse=True)
        return found

    def purge_expired(self) -> int:
        """
        Deletes the records whose time is up and returns how many. It reads the folder's
        listing only: a record written more than ttl_seconds ago is past its expires_at,
        because expires_at is set once, at creation.
        """
        cutoff = self._clock() - self.ttl_seconds
        deleted = 0
        for obj in self._list():
            if obj["LastModified"].timestamp() < cutoff:
                self.client.delete_object(Bucket=self.bucket, Key=obj["Key"])
                deleted += 1
        return deleted

    def _list(self) -> List[Dict[str, Any]]:
        """Every record object in the runs folder (all pages): [{'Key', 'LastModified'}]."""
        found: List[Dict[str, Any]] = []
        token = None
        while True:
            page = self.client.list_objects_v2(
                Bucket=self.bucket, Prefix=self.runs_prefix, **({"ContinuationToken": token} if token else {})
            )
            for obj in page.get("Contents", []):
                name = obj["Key"][len(self.runs_prefix):]
                if name.endswith(".json") and RUN_ID_RE.match(name[:-len(".json")]):
                    found.append(obj)
            token = page.get("NextContinuationToken")
            if not page.get("IsTruncated") or not token:
                return found

    def _purge_sometimes(self) -> None:
        now = self._clock()
        if self._last_purge is not None and now - self._last_purge < PURGE_INTERVAL_SECONDS:
            return
        self._last_purge = now
        try:
            self.purge_expired()
            self.last_purge_error = None
        except Exception as exc:  # the clean-up must never stop a run
            self.last_purge_error = f"{type(exc).__name__}: {exc}"

    def _delete_quietly(self, key: str) -> None:
        try:
            self.client.delete_object(Bucket=self.bucket, Key=key)
        except Exception:  # an expired record that cannot be deleted is still hidden from readers
            pass


def _s3_error_code(exc: Exception) -> str:
    """The AWS error code of a botocore ClientError ('' for anything else)."""
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return ""
    return str(response.get("Error", {}).get("Code", ""))


def build_run_store(environ: Optional[Mapping[str, str]] = None) -> RunStore:
    """
    The store FACTOR_LAKE_RUN_STORE names: "memory" (the default), "s3" or "dynamodb".
    "s3" uses FACTOR_LAKE_S3_BUCKET and FACTOR_LAKE_S3_PREFIX; "dynamodb" uses RUNS_TABLE_NAME.
    Raises RunStoreConfigError for an unknown name or a missing bucket or table.
    """
    env = os.environ if environ is None else environ
    choice = env.get(RUN_STORE_ENV, "").strip().lower() or "memory"
    region = env.get("AWS_DEFAULT_REGION", "us-east-1")
    if choice == "memory":
        return InMemoryRunStore()
    if choice == "s3":
        bucket = env.get("FACTOR_LAKE_S3_BUCKET", "").strip()
        if not bucket:
            raise RunStoreConfigError(f"{RUN_STORE_ENV}=s3 needs FACTOR_LAKE_S3_BUCKET.")
        return S3RunStore(bucket=bucket, prefix=env.get("FACTOR_LAKE_S3_PREFIX", "factor-lake-data"), region=region)
    if choice == "dynamodb":
        table = env.get("RUNS_TABLE_NAME", "").strip()
        if not table:
            raise RunStoreConfigError(f"{RUN_STORE_ENV}=dynamodb needs RUNS_TABLE_NAME.")
        return DynamoDBRunStore(table_name=table, region=region)
    raise RunStoreConfigError(f"{RUN_STORE_ENV} must be one of {', '.join(RUN_STORES)}; got {choice!r}.")


def check_worker_timeout(
    record: Dict[str, Any], timeout_seconds: float = DEFAULT_WORKER_TIMEOUT_SECONDS
) -> Dict[str, Any]:
    """Marks a still-running worker record as `timeout` if it exceeds `timeout_seconds`."""
    if record.get("status") not in ("queued", "running"):
        return record
    elapsed = time.time() - float(record.get("updated_at", record.get("created_at", time.time())))
    if elapsed > timeout_seconds:
        return {
            **record,
            "status": "timeout",
            "error": (
                f"The backtest worker did not finish within {int(timeout_seconds)} seconds. "
                "You can re-run this strategy below."
            ),
        }
    return record
