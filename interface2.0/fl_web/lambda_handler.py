"""
AWS Lambda entrypoint for Interface 2.0.

One function serves three kinds of event:
1. HTTP requests, handled by Mangum(app): from the function's URL (pages at the root path)
   or from an API Gateway stage (pages under ROOT_PATH, e.g. "/prod").
2. Self-invoked worker events (`{"_worker": "run_backtest", "run_id": ..., "job": ...}`),
   sent with `InvocationType="Event"` so a backtest never holds a page request open.
3. Self-check events (`{"_selfcheck": "run"}`, optionally with an `analysis_id` to read),
   sent by a deployer with lambda:InvokeFunction to learn what the function's role may do
   (fl_web/selfcheck.py).

Events 2 and 3 cannot come from the internet: a URL request always arrives wrapped as an
HTTP event, so its body never becomes one of these top-level keys.
"""

from typing import Any, Dict

from mangum import Mangum

from fl_web.main import create_app
from fl_web.selfcheck import run_selfcheck

app = create_app()
_mangum = Mangum(app, lifespan="off")


def handler(event: Dict[str, Any], context: Any) -> Any:
    """AWS Lambda handler: worker events, self-check events, and HTTP requests."""
    if isinstance(event, dict) and event.get("_worker") == "run_backtest":
        coordinator = app.state.coordinator
        return coordinator.execute_worker(event["run_id"], event["job"])
    if isinstance(event, dict) and event.get("_selfcheck") == "noop":
        return {"ok": True}
    if isinstance(event, dict) and event.get("_selfcheck") == "run":
        return run_selfcheck(app, str(event.get("analysis_id") or ""))
    return _mangum(event, context)
