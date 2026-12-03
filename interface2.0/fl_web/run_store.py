"""
RunStore interface with two implementations:
- InMemoryRunStore: local `uvicorn` development and unit tests.
- DynamoDBRunStore: AWS serverless deployment using a stack-owned on-demand table with TTL.
"""

import abc
import json
import threading
import time
from typing import Any, Dict, List, Optional

# What is actually known about a run: it waits for its worker, the backtest Lambda is
# working on it, or its result is back. The Lambda reports no progress while it runs, so
# there are no finer stages.
STAGE_QUEUED, STAGE_RUNNING, STAGE_DONE = "Queued", "Running in AWS Lambda", "Done"
RUN_STAGES = (STAGE_QUEUED, STAGE_RUNNING, STAGE_DONE)
STAGE_FAILED, STAGE_TIMEOUT = "Failed", "Timed out"
DEFAULT_TTL_SECONDS = 24 * 3600
DEFAULT_WORKER_TIMEOUT_SECONDS = 600


class RunStore(abc.ABC):
    """Persistence interface for asynchronous backtest run records."""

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
