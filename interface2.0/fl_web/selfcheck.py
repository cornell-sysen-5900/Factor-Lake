"""
What the UI Lambda's role may do, checked from inside the Lambda.

The deploy can use an existing role whose permissions the deployer cannot read. After a
deploy, `{"_selfcheck": "run"}` (fl_web/lambda_handler.py) tries each thing the app needs
and reports it, so a missing permission is found before a user meets it.

It leaves nothing behind: the probe run record is deleted (and expires in five minutes if
the role may not delete), the backtest Lambda is only pinged, and the function invokes
itself with an event that does nothing.
"""

import time
import uuid
from typing import Any, Callable, Dict, List

PROBE_TTL_SECONDS = 300


def run_selfcheck(app: Any) -> Dict[str, Any]:
    """
    {'ok': every required check passed, 'run_store': name, 'checks': [{'name', 'ok',
    'required', 'detail'}]}. A check that is not required names a feature that degrades
    without it (the detail says which).
    """
    store = app.state.store
    invoker = app.state.invoker
    saved = app.state.s3_store
    coordinator = app.state.coordinator
    checks: List[Dict[str, Any]] = []

    def check(name: str, required: bool, action: Callable[[], Any], without: str = "") -> bool:
        try:
            action()
            checks.append({"name": name, "ok": True, "required": required, "detail": ""})
            return True
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"[:300]
            checks.append({"name": name, "ok": False, "required": required,
                           "detail": f"{without} ({reason})" if without else reason})
            return False

    probe_id = f"selfcheck-{uuid.uuid4().hex[:8]}"

    def read_probe() -> None:
        if store.get(probe_id) is None:
            raise RuntimeError("the record just written could not be read back")

    wrote = check("run records: write", True,
                  lambda: store.create(probe_id, {"status": "selfcheck",
                                                  "expires_at": int(time.time() + PROBE_TTL_SECONDS)}))
    if wrote:
        check("run records: read", True, read_probe)
        if hasattr(store, "delete"):
            check("run records: delete", False, lambda: store.delete(probe_id),
                  "expired records are hidden but stay in S3 until someone else deletes them")
    if hasattr(store, "purge_expired"):
        check("run records: list", False, store.purge_expired,
              "old records are not cleaned up from inside the app")

    if saved.configured:
        check("saved analyses: list", False, saved._list_result_ids,
              "the Scoreboard cannot list saved analyses; opening one by ID still works")

    check("backtest Lambda: invoke", True, invoker.ping)

    if coordinator.self_lambda_name:
        check("this function: invoke itself", False,
              lambda: invoker.invoke_event(coordinator.self_lambda_name, {"_selfcheck": "noop"}),
              "each run is done inside its own request instead of in the background")

    return {
        "ok": all(c["ok"] for c in checks if c["required"]),
        "run_store": store.name,
        "checks": checks,
    }
