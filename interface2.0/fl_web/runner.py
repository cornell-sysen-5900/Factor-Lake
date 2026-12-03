"""
Asynchronous run orchestration for Interface 2.0.

Supports:
1. Serverless self-invoking worker (AWS Lambda + a shared RunStore, S3 by default):
   POST /runs -> RunStore.create -> self-invoke (InvocationType="Event") -> 202.
   Worker calls existing backtest Lambda with RequestResponse. A run is Queued until its
   worker starts, Running in AWS Lambda while the backtest Lambda works, then Done.
   When the function's role may not invoke the function itself (an existing role the
   deploy cannot change), the run is done inside the POST /runs request instead.
2. Local dev background thread (Uvicorn + InMemoryRunStore).
3. Fallback `event_s3_poll` mode when DynamoDB or self-invocation is unavailable.
"""

import json
import os
import threading
import time
import urllib.request
import uuid
from typing import Any, Callable, Dict, Optional, Tuple

from fl_web.run_store import (
    DEFAULT_WORKER_TIMEOUT_SECONDS,
    RUN_STAGES,
    STAGE_DONE,
    STAGE_FAILED,
    STAGE_QUEUED,
    STAGE_RUNNING,
    STAGE_TIMEOUT,
    RunStore,
    check_worker_timeout,
)


class BacktestInvocationError(RuntimeError):
    """Raised when the existing backtest Lambda fails or returns an error status."""


class BacktestLambdaInvoker:
    """Calls the existing Factor-Lake backtest Lambda without modifying it."""

    def __init__(
        self,
        function_name: Optional[str] = None,
        region: Optional[str] = None,
        client: Optional[Any] = None,
    ):
        self.function_name = (
            function_name
            or os.environ.get("FACTOR_LAKE_BACKTEST_LAMBDA", "").strip()
            or os.environ.get("BACKTEST_LAMBDA_NAME", "").strip()
        )
        self.region = region or os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            import boto3
            from botocore.config import Config

            self._client = boto3.client(
                "lambda",
                region_name=self.region,
                config=Config(read_timeout=900, connect_timeout=10, retries={"total_max_attempts": 1}),
            )
        return self._client

    def invoke_job(self, job: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Synchronously invokes the existing backtest Lambda (`RequestResponse`)."""
        if not self.function_name:
            raise BacktestInvocationError(
                "Backtest Lambda is not configured (set FACTOR_LAKE_BACKTEST_LAMBDA)."
            )
        started = time.perf_counter()
        try:
            response = self.client.invoke(
                FunctionName=self.function_name,
                InvocationType="RequestResponse",
                Payload=json.dumps(job).encode("utf-8"),
            )
        except Exception as exc:
            raise BacktestInvocationError(
                f"Could not invoke backtest Lambda '{self.function_name}': {exc}"
            ) from exc

        raw_payload = response["Payload"].read() if hasattr(response["Payload"], "read") else response["Payload"]
        payload = json.loads(raw_payload or b"{}")

        if response.get("FunctionError"):
            raise BacktestInvocationError(f"Backtest Lambda error: {payload.get('errorMessage', payload)}")
        if payload.get("status") != "ok":
            raise BacktestInvocationError(f"Backtest refused: {payload.get('error', payload)}")

        if "result" in payload:
            result = payload["result"]
            delivery = "inline"
        elif "result_url" in payload:
            result = _download_s3_result(payload["result_url"])
            delivery = "s3_link"
        else:
            raise BacktestInvocationError("Backtest Lambda response contained neither result nor result_url.")

        info = {
            "hash": payload.get("hash"),
            "cached": bool(payload.get("cached", False)),
            "computed_at": payload.get("computed_at"),
            "compute_seconds": payload.get("compute_seconds"),
            "size_bytes": payload.get("size_bytes"),
            "delivery": delivery,
            "function_name": self.function_name,
            "round_trip_seconds": round(time.perf_counter() - started, 3),
        }
        return result, info

    def invoke_preview(self, gics_filter: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Calls the existing backtest Lambda's bounded `wrds_preview` action."""
        if not self.function_name:
            return {"status": "disabled", "message": "Backtest Lambda is not configured."}
        try:
            response = self.client.invoke(
                FunctionName=self.function_name,
                InvocationType="RequestResponse",
                Payload=json.dumps({"action": "wrds_preview", "request": {"gics_filter": gics_filter}}).encode(),
            )
            raw = response["Payload"].read() if hasattr(response["Payload"], "read") else response["Payload"]
            return json.loads(raw or b"{}")
        except Exception as exc:
            return {"status": "error", "message": f"WRDS preview unavailable: {exc}"}

    def ping(self) -> Dict[str, Any]:
        """Asks the backtest Lambda for its `ping` answer (no backtest runs). Raises when it cannot be reached."""
        if not self.function_name:
            raise BacktestInvocationError("Backtest Lambda is not configured (set FACTOR_LAKE_BACKTEST_LAMBDA).")
        response = self.client.invoke(
            FunctionName=self.function_name,
            InvocationType="RequestResponse",
            Payload=json.dumps({"action": "ping"}).encode("utf-8"),
        )
        raw = response["Payload"].read() if hasattr(response["Payload"], "read") else response["Payload"]
        payload = json.loads(raw or b"{}")
        if response.get("FunctionError") or payload.get("status") != "ok":
            raise BacktestInvocationError(f"Backtest Lambda did not answer the ping: {payload}")
        return payload

    def invoke_event(self, function_name: str, payload: Dict[str, Any]) -> None:
        """Asynchronously invokes a Lambda function (`InvocationType='Event'`)."""
        self.client.invoke(
            FunctionName=function_name,
            InvocationType="Event",
            Payload=json.dumps(payload).encode("utf-8"),
        )


def _download_s3_result(url: str) -> Dict[str, Any]:
    """Downloads a large result (> 5 MB) from the Lambda's presigned HTTPS S3 URL."""
    if not url.startswith("https://"):
        raise BacktestInvocationError("Unexpected non-HTTPS result link from backtest Lambda.")
    with urllib.request.urlopen(url, timeout=120) as resp:  # nosec B310
        body = json.loads(resp.read().decode("utf-8"))
    if isinstance(body, dict) and "result" in body:
        return body["result"]
    return body


class RunCoordinator:
    """Manages async backtest submission, worker execution, stage updates, and timeout checks."""

    def __init__(
        self,
        store: RunStore,
        invoker: BacktestLambdaInvoker,
        self_lambda_name: Optional[str] = None,
        worker_timeout_seconds: float = DEFAULT_WORKER_TIMEOUT_SECONDS,
        run_mode: Optional[str] = None,
        background_launcher: Optional[Callable[[Callable[[], None]], None]] = None,
    ):
        self.store = store
        self.invoker = invoker
        self.self_lambda_name = (
            self_lambda_name
            if self_lambda_name is not None
            else os.environ.get("AWS_LAMBDA_FUNCTION_NAME", "").strip()
        )
        self.worker_timeout_seconds = worker_timeout_seconds
        self.run_mode = (run_mode or os.environ.get("RUN_MODE", "worker")).strip().lower()
        self._background_launcher = background_launcher or _default_thread_launcher

    def submit_run(
        self,
        job: Dict[str, Any],
        name: str = "",
        note: str = "",
    ) -> str:
        """Creates a run record and dispatches async execution; returns run_id immediately."""
        run_id = uuid.uuid4().hex[:12]
        record = {
            "run_id": run_id,
            "status": "queued",
            "stage": STAGE_QUEUED,
            "stage_index": RUN_STAGES.index(STAGE_QUEUED),
            "job": job,
            "name": name.strip()[:100],
            "note": note.strip()[:1000],
            "analysis_id": None,
            "result": None,
            "compute": None,
            "error": None,
        }
        self.store.create(run_id, record)

        if self.run_mode == "event_s3_poll" and self.invoker.function_name:
            # The backtest Lambda itself was started (asynchronously)
            self.invoker.invoke_event(self.invoker.function_name, job)
            self.store.update(run_id, {"status": "running", "stage": STAGE_RUNNING,
                                       "stage_index": RUN_STAGES.index(STAGE_RUNNING), "mode": "event_s3_poll"})
        elif self.self_lambda_name:
            try:
                self.invoker.invoke_event(
                    self.self_lambda_name,
                    {"_worker": "run_backtest", "run_id": run_id, "job": job},
                )
                # Still queued: the worker marks it running when it starts (execute_worker)
            except Exception as exc:
                # The role may not invoke this function (a role the deploy could not change).
                # Do the run inside this request: a function URL waits as long as the Lambda
                # runs, and the record says how it was dispatched.
                reason = f"{type(exc).__name__}: {exc}"[:300]
                self.store.update(run_id, {"dispatch": "inline", "dispatch_error": reason})
                self.execute_worker(run_id, job)
        else:
            self._background_launcher(lambda: self.execute_worker(run_id, job))
        return run_id

    def execute_worker(self, run_id: str, job: Dict[str, Any]) -> Dict[str, Any]:
        """Worker entrypoint: calls existing backtest Lambda with RequestResponse and records stages."""
        self.store.update(run_id, {"status": "running", "stage": STAGE_RUNNING,
                                   "stage_index": RUN_STAGES.index(STAGE_RUNNING), "started_at": time.time()})
        try:
            result, info = self.invoker.invoke_job(job)
            updated = self.store.update(
                run_id,
                {
                    "status": "completed",
                    "stage": STAGE_DONE,
                    "stage_index": len(RUN_STAGES),
                    "analysis_id": info.get("hash"),
                    "result": result,
                    "compute": info,
                    "error": None,
                },
            )
            return updated or {}
        except Exception as exc:
            updated = self.store.update(
                run_id,
                {
                    "status": "failed",
                    "stage": STAGE_FAILED,
                    "error": str(exc),
                },
            )
            return updated or {}

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Reads run status and transitions stalled workers to `timeout`."""
        record = self.store.get(run_id)
        if record is None:
            return None
        checked = check_worker_timeout(record, self.worker_timeout_seconds)
        if checked.get("status") == "timeout" and record.get("status") != "timeout":
            self.store.update(run_id, {"status": "timeout", "stage": STAGE_TIMEOUT, "error": checked["error"]})
            checked = {**checked, "stage": STAGE_TIMEOUT}
        return checked


def _default_thread_launcher(fn: Callable[[], None]) -> None:
    t = threading.Thread(target=fn, daemon=True)
    t.start()
