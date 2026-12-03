"""
AWS Lambda entrypoint for Interface 2.0.

Dispatches two event types on the same Lambda function:
1. Self-invoked worker events (`{"_worker": "run_backtest", "run_id": ..., "job": ...}`)
   executed asynchronously via `InvocationType="Event"` so API Gateway's 29-second limit
   never interrupts a backtest.
2. API Gateway REST API HTTP events handled by Mangum(app).
"""

from typing import Any, Dict

from mangum import Mangum

from fl_web.main import create_app

app = create_app()
_mangum = Mangum(app, lifespan="off")


def handler(event: Dict[str, Any], context: Any) -> Any:
    """AWS Lambda handler supporting both self-invoking workers and API Gateway HTTP."""
    if isinstance(event, dict) and event.get("_worker") == "run_backtest":
        coordinator = app.state.coordinator
        return coordinator.execute_worker(event["run_id"], event["job"])
    return _mangum(event, context)
