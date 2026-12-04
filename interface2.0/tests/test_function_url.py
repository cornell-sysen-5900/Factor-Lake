"""
The deployed shape: one Lambda behind a function URL, pages at the root path.

A function URL sends the Lambda an HTTP event in payload format 2.0 with the path as the
browser typed it (there is no stage). These tests send such events through Mangum, as the
Lambda handler does, and check that pages, static files, cookies and form posts work at
the root. The same app must keep working under an API Gateway stage.
"""

import base64
import re
import sys
from pathlib import Path
from urllib.parse import urlencode

import pytest
from fake_aws import FakeClientError, FakeS3
from fakes import FakeBacktestInvoker
from mangum import Mangum

from fl_web import lambda_handler, login, main, run_store, storage
from fl_web.main import create_app
from fl_web.run_store import InMemoryRunStore, S3RunStore
from fl_web.runner import RunCoordinator
from fl_web.selfcheck import run_selfcheck
from fl_web.storage import ReadOnlyS3Store

INFRA_DIR = Path(__file__).resolve().parent.parent / "infra"
if str(INFRA_DIR) not in sys.path:
    sys.path.insert(0, str(INFRA_DIR))

import ui_lambda  # noqa: E402

HOST = "abc123.lambda-url.us-east-1.on.aws"
URL_ATTR_RE = re.compile(r'\b(?:href|action|src|hx-get|hx-post)=["\']([^"\']+)["\']')


def _app(root_path="", store=None, invoker=None, self_lambda_name=""):
    return create_app(root_path=root_path, store=store or InMemoryRunStore(), invoker=invoker or FakeBacktestInvoker(),
                      s3_store=ReadOnlyS3Store(bucket=""), self_lambda_name=self_lambda_name,
                      background_launcher=lambda fn: fn())


def _url_event(path, method="GET", query="", body=None, cookies=None, headers=None, stage="$default"):
    """A Lambda function URL event (payload format 2.0). A body arrives base64-encoded."""
    event = {
        "version": "2.0", "routeKey": "$default", "rawPath": path, "rawQueryString": query,
        "headers": {"host": HOST, "x-forwarded-proto": "https", "x-forwarded-port": "443", **(headers or {})},
        "requestContext": {
            "accountId": "anonymous", "apiId": "abc123", "domainName": HOST, "domainPrefix": "abc123",
            "http": {"method": method, "path": path, "protocol": "HTTP/1.1", "sourceIp": "192.0.2.1",
                     "userAgent": "test"},
            "requestId": "test", "routeKey": "$default", "stage": stage, "time": "03/Dec/2026:00:00:00 +0000",
            "timeEpoch": 1796256000000,
        },
        "isBase64Encoded": False,
    }
    if cookies:
        event["cookies"] = [f"{k}={v}" for k, v in cookies.items()]
    if body is not None:
        event["body"] = base64.b64encode(body.encode("utf-8")).decode("ascii")
        event["isBase64Encoded"] = True
    return event


def _form(fields):
    return {"body": urlencode(fields), "headers": {"content-type": "application/x-www-form-urlencoded"}}


def _cookies(response):
    """{name: value} from a payload 2.0 response, which carries Set-Cookie in 'cookies'."""
    return dict(c.split(";")[0].split("=", 1) for c in response.get("cookies", []))


# ---- Pages at the root path ------------------------------------------------------


@pytest.mark.parametrize("path, content_type", [
    ("/", "text/html"),
    ("/results", "text/html"),
    ("/compare", "text/html"),
    ("/scoreboard", "text/html"),
    ("/data-viewer", "text/html"),
    ("/about", "text/html"),
    ("/health", "application/json"),
    ("/static/theme.css", "text/css"),
    ("/static/favicon.svg", "image/svg+xml"),
])
def test_a_function_url_serves_every_page_at_the_root(path, content_type):
    response = Mangum(_app(), lifespan="off")(_url_event(path), None)
    assert response["statusCode"] == 200, path
    assert response["headers"]["content-type"].startswith(content_type)


def test_links_at_the_root_have_no_stage_and_every_local_one_is_served():
    handler = Mangum(_app(), lifespan="off")
    page = handler(_url_event("/"), None)["body"]
    local = [u for u in URL_ATTR_RE.findall(page) if u.startswith("/")]
    assert local and not any(u.startswith("/prod") for u in local)
    for target in sorted({u.split("?")[0] for u in local if u.startswith(("/static/", "/results", "/about"))}):
        assert handler(_url_event(target), None)["statusCode"] == 200, target


def test_health_at_the_root_reports_an_empty_root_path():
    body = Mangum(_app(), lifespan="off")(_url_event("/health"), None)["body"]
    assert '"root_path":""' in body.replace(" ", "")


def test_the_state_cookie_set_at_the_root_comes_back_and_keeps_the_factors():
    handler = Mangum(_app(), lifespan="off")
    cookies = _cookies(handler(_url_event("/"), None))
    assert "fl_skin" in cookies and "fl_state" not in cookies        # nothing chosen yet: nothing to remember

    added = handler(_url_event("/partials/factors/add", "POST", cookies=cookies, **_form({"name": "ROE"})), None)
    assert added["statusCode"] == 200
    (state_cookie,) = [c for c in added["cookies"] if c.startswith("fl_state=")]
    assert "HttpOnly" in state_cookie and "Secure" in state_cookie and "SameSite=lax" in state_cookie
    cookies.update(_cookies(added))

    page = handler(_url_event("/", cookies=cookies), None)["body"]
    assert "1 factor(s) selected" in handler(_url_event("/partials/runbar", cookies=cookies), None)["body"]
    assert "ROE" in page


def test_a_run_submitted_through_the_function_url_redirects_to_results_at_the_root():
    store = InMemoryRunStore()
    handler = Mangum(_app(store=store), lifespan="off")
    cookies = _cookies(handler(_url_event("/"), None))
    added = handler(_url_event("/partials/factors/add", "POST", cookies=cookies, **_form({"name": "ROE"})), None)
    cookies.update(_cookies(added))

    submitted = handler(_url_event("/runs", "POST", cookies=cookies, **_form({"next_run_name": "Root run"})), None)
    assert submitted["statusCode"] == 202
    cookies.update(_cookies(submitted))
    (run_id,) = store._records
    assert f'hx-get="/runs/{run_id}"' in submitted["body"] or "Open Results" in submitted["body"]

    poll = handler(_url_event(f"/runs/{run_id}", cookies=cookies), None)
    assert poll["headers"]["hx-redirect"] == f"/results?run_id={run_id}"
    cookies.update(_cookies(poll))
    results = handler(_url_event("/results", query=f"run_id={run_id}", cookies=cookies), None)
    assert results["statusCode"] == 200 and "Root run" in results["body"]


# ---- The same app under a stage ---------------------------------------------------


def test_an_http_api_stage_in_the_path_still_works():
    # API Gateway HTTP APIs with a named stage send the stage in rawPath
    handler = Mangum(_app("/prod"), lifespan="off")
    for path in ("/prod/", "/prod/static/theme.css", "/prod/health"):
        assert handler(_url_event(path, stage="prod"), None)["statusCode"] == 200, path
    page = handler(_url_event("/prod/", stage="prod"), None)["body"]
    assert 'href="/prod/static/theme.css"' in page


# ---- The Lambda handler's other events ----------------------------------------------


def test_the_handler_sends_url_events_to_the_app(monkeypatch):
    monkeypatch.setattr(lambda_handler, "_mangum", Mangum(_app(), lifespan="off"))
    assert lambda_handler.handler(_url_event("/health"), None)["statusCode"] == 200
    assert lambda_handler.handler({"_selfcheck": "noop"}, None) == {"ok": True}


def test_a_url_request_cannot_pose_as_a_worker_or_selfcheck_event(monkeypatch):
    invoker = FakeBacktestInvoker()
    monkeypatch.setattr(lambda_handler, "_mangum", Mangum(_app(invoker=invoker), lifespan="off"))
    body = '{"_worker": "run_backtest", "run_id": "x", "job": {}, "_selfcheck": "run"}'
    event = _url_event("/health", "POST", body=body, headers={"content-type": "application/json"})
    response = lambda_handler.handler(event, None)
    assert response["statusCode"] == 405 and invoker.calls == []


# ---- A role that may not invoke the function itself --------------------------------


class _NoSelfInvoke(FakeBacktestInvoker):
    def invoke_event(self, function_name, payload):
        raise FakeClientError("AccessDeniedException", "Invoke", "not authorized to perform: lambda:InvokeFunction")


def test_a_run_is_done_inside_the_request_when_the_self_invoke_is_refused():
    invoker, store = _NoSelfInvoke(), InMemoryRunStore()
    coordinator = RunCoordinator(store=store, invoker=invoker, self_lambda_name="ui-function")
    run_id = coordinator.submit_run({"kind": "backtest", "initial_aum": 1000.0})

    record = store.get(run_id)
    assert record["status"] == "completed" and record["analysis_id"] == "a" * 64
    assert record["dispatch"] == "inline" and "AccessDeniedException" in record["dispatch_error"]
    assert len(invoker.calls) == 1


def test_a_failed_backtest_is_still_reported_when_run_inside_the_request():
    invoker, store = _NoSelfInvoke(fail_message="Backtest refused: bad year"), InMemoryRunStore()
    coordinator = RunCoordinator(store=store, invoker=invoker, self_lambda_name="ui-function")
    run_id = coordinator.submit_run({"kind": "backtest"})
    assert store.get(run_id)["status"] == "failed" and "bad year" in store.get(run_id)["error"]


# ---- The self-check a deployer runs ---------------------------------------------------


class _PingInvoker(FakeBacktestInvoker):
    def __init__(self, ping_ok=True, self_invoke_ok=True):
        super().__init__()
        self.ping_ok, self.self_invoke_ok = ping_ok, self_invoke_ok

    def ping(self):
        if not self.ping_ok:
            raise FakeClientError("AccessDeniedException", "Invoke")
        return {"status": "ok", "code_version": "test"}

    def invoke_event(self, function_name, payload):
        if not self.self_invoke_ok:
            raise FakeClientError("AccessDeniedException", "Invoke")
        super().invoke_event(function_name, payload)


def _selfcheck(s3, invoker, bucket="test-bucket", analysis_id=""):
    app = create_app(root_path="", store=S3RunStore(bucket="test-bucket", client=s3), invoker=invoker,
                     s3_store=ReadOnlyS3Store(bucket=bucket, client=s3), self_lambda_name="ui-function",
                     background_launcher=lambda fn: fn())
    report = run_selfcheck(app, analysis_id)
    return report, {c["name"]: c for c in report["checks"]}


def test_selfcheck_passes_with_a_full_role_and_leaves_nothing_behind():
    s3, invoker = FakeS3(), _PingInvoker()
    report, checks = _selfcheck(s3, invoker)
    assert report["ok"] is True and report["run_store"] == "s3"
    assert all(c["ok"] for c in checks.values())
    assert set(checks) == {"run records: write", "run records: read", "run records: delete", "run records: list",
                           "saved analyses: list", "backtest Lambda: invoke", "this function: invoke itself"}
    assert s3.keys("test-bucket") == []
    assert invoker.event_calls == [("ui-function", {"_selfcheck": "noop"})]
    assert invoker.calls == []                       # no backtest was run


def test_selfcheck_names_what_a_limited_role_lacks_without_failing_optional_checks():
    s3 = FakeS3()
    s3.can_list = False
    report, checks = _selfcheck(s3, _PingInvoker(self_invoke_ok=False))
    assert report["ok"] is True                      # everything required still works
    assert checks["run records: list"]["ok"] is False and not checks["run records: list"]["required"]
    assert "Scoreboard" in checks["saved analyses: list"]["detail"]
    assert "inside its own request" in checks["this function: invoke itself"]["detail"]


def test_selfcheck_fails_when_the_role_cannot_invoke_the_backtest_lambda_or_write_records():
    report, checks = _selfcheck(FakeS3(), _PingInvoker(ping_ok=False))
    assert report["ok"] is False and checks["backtest Lambda: invoke"]["required"]

    s3 = FakeS3()
    s3.put_object = lambda **kwargs: (_ for _ in ()).throw(FakeClientError("AccessDenied", "PutObject"))
    report, checks = _selfcheck(s3, _PingInvoker())
    assert report["ok"] is False and "AccessDenied" in checks["run records: write"]["detail"]
    assert "run records: read" not in checks


def test_selfcheck_opens_one_saved_analysis_the_newest_listed_or_the_one_named():
    saved_id, other_id = "a" * 64, "b" * 64
    s3 = FakeS3()
    for analysis_id in (saved_id, other_id):
        s3.put_object(Bucket="test-bucket", Key=f"factor-lake-data/backtest-results/{analysis_id}.json", Body=b"{}")
    before = s3.keys("test-bucket")

    report, checks = _selfcheck(s3, _PingInvoker())
    assert checks["saved analyses: read"]["ok"] is True and not checks["saved analyses: read"]["required"]
    assert s3.keys("test-bucket") == before

    # A role that may not list: nothing to open unless the deployer names an analysis
    s3.can_list = False
    report, checks = _selfcheck(s3, _PingInvoker())
    assert checks["saved analyses: list"]["ok"] is False and "saved analyses: read" not in checks
    report, checks = _selfcheck(s3, _PingInvoker(), analysis_id=other_id)
    assert checks["saved analyses: read"]["ok"] is True
    assert s3.calls[-1] != ("get_object", f"factor-lake-data/backtest-results/{saved_id}.json")

    report, checks = _selfcheck(s3, _PingInvoker(), analysis_id="c" * 64)
    assert checks["saved analyses: read"]["ok"] is False and report["ok"] is True
    assert "saved analyses do not open (FakeClientError" in checks["saved analyses: read"]["detail"]
    report, checks = _selfcheck(s3, _PingInvoker(), analysis_id="../../not-an-id")
    assert "saved analyses: read" not in checks


def test_the_handler_passes_the_named_analysis_to_the_selfcheck(monkeypatch):
    seen = []
    monkeypatch.setattr(lambda_handler, "run_selfcheck", lambda app, analysis_id="": seen.append(analysis_id))
    lambda_handler.handler({"_selfcheck": "run"}, None)
    lambda_handler.handler({"_selfcheck": "run", "analysis_id": "a" * 64}, None)
    assert seen == ["", "a" * 64]


# ---- One description of the Lambda for both deploy paths -------------------------------


def test_the_shared_spec_matches_the_app():
    module, _, function = ui_lambda.HANDLER.rpartition(".")
    assert module == lambda_handler.__name__ and callable(getattr(lambda_handler, function))
    assert ui_lambda.RUNS_DIR == run_store.RUNS_DIR
    assert ui_lambda.RESULTS_DIR == storage.RESULTS_DIR
    assert ui_lambda.RUN_STORE in run_store.RUN_STORES
    assert ui_lambda.PASSWORD_ENV == login.PASSWORD_ENV
    assert ui_lambda.environment("f", "b", app_password="a long password")[login.PASSWORD_ENV] == "a long password"

    env = ui_lambda.environment("backtest-fn", "data-bucket", "factor-lake-data/")
    assert env == {
        "FACTOR_LAKE_BACKTEST_LAMBDA": "backtest-fn",
        "FACTOR_LAKE_S3_BUCKET": "data-bucket",
        "FACTOR_LAKE_S3_PREFIX": "factor-lake-data",
        run_store.RUN_STORE_ENV: "s3",
    }
    # Behind a function URL there is no stage, and the preview gate is off unless asked for
    assert "ROOT_PATH" not in env and main.PREVIEW_APPROVAL_ENV not in env
    assert ui_lambda.environment("f", "b", preview_approved=True)[main.PREVIEW_APPROVAL_ENV] == "true"
    assert ui_lambda.environment("f", "b", root_path="/prod")["ROOT_PATH"] == "/prod"
    with pytest.raises(ValueError):
        ui_lambda.environment("", "b")


def test_the_environment_builds_the_app_the_spec_describes(monkeypatch):
    for name, value in ui_lambda.environment("backtest-fn", "data-bucket").items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("ROOT_PATH", raising=False)
    app = create_app(invoker=FakeBacktestInvoker())
    assert isinstance(app.state.store, S3RunStore)
    assert app.state.store.runs_prefix == "factor-lake-data/interface2-runs/"
    assert app.state.root_path == "" and app.state.s3_store.bucket == "data-bucket"


def test_the_role_policy_can_name_a_production_backtest_lambda_in_a_statement_of_its_own():
    base = ui_lambda.role_policy("us-east-1", "000000000000", "ui-fn", "backtest-dev", "data-bucket")
    both = ui_lambda.role_policy("us-east-1", "000000000000", "ui-fn", "backtest-dev", "data-bucket",
                                 production_backtest_lambda_name="backtest-live")
    assert [s["Sid"] for s in both["Statement"]][:2] == ["InvokeBacktestLambda", "InvokeBacktestLambdaForProduction"]
    assert both["Statement"][1] == {
        "Sid": "InvokeBacktestLambdaForProduction", "Effect": "Allow", "Action": "lambda:InvokeFunction",
        "Resource": "arn:aws:lambda:us-east-1:000000000000:function:backtest-live",
    }
    # Nothing else changes, and naming the same Lambda twice adds nothing
    assert [s for s in both["Statement"] if s["Sid"] != "InvokeBacktestLambdaForProduction"] == base["Statement"]
    assert ui_lambda.role_policy("us-east-1", "000000000000", "ui-fn", "backtest-dev", "data-bucket",
                                 production_backtest_lambda_name="backtest-dev") == base


def test_the_role_policy_is_least_privilege():
    policy = ui_lambda.role_policy("us-east-1", "000000000000", "ui-fn", "backtest-fn", "data-bucket")
    by_sid = {s["Sid"]: s for s in policy["Statement"]}
    functions = "arn:aws:lambda:us-east-1:000000000000:function:"
    assert by_sid["InvokeBacktestLambda"]["Resource"] == f"{functions}backtest-fn"
    assert by_sid["InvokeItselfForBackgroundRuns"]["Resource"] == f"{functions}ui-fn"
    assert by_sid["RunRecords"]["Resource"] == "arn:aws:s3:::data-bucket/factor-lake-data/interface2-runs/*"
    assert by_sid["ReadSavedAnalyses"] == {
        "Sid": "ReadSavedAnalyses", "Effect": "Allow", "Action": "s3:GetObject",
        "Resource": "arn:aws:s3:::data-bucket/factor-lake-data/backtest-results/*",
    }

    assert "InvokeBacktestLambdaForProduction" not in by_sid       # only when a second Lambda is named

    writes = [s for s in policy["Statement"] if {"s3:PutObject", "s3:DeleteObject"} & set(_actions(s))]
    assert [s["Sid"] for s in writes] == ["RunRecords"]            # it writes only its own records
    for statement in policy["Statement"]:
        assert statement["Effect"] == "Allow"
        assert not any("*" in action for action in _actions(statement))
        resources = statement["Resource"] if isinstance(statement["Resource"], list) else [statement["Resource"]]
        # No statement reaches the market data: S3 objects only in the two folders
        for resource in resources:
            if resource.startswith("arn:aws:s3:::data-bucket/"):
                assert resource.split("data-bucket/")[1].startswith(
                    ("factor-lake-data/interface2-runs/", "factor-lake-data/backtest-results/"))
    assert by_sid["ListSavedAnalysesAndRunRecords"]["Condition"]["StringLike"]["s3:prefix"] == [
        "factor-lake-data/backtest-results/*", "factor-lake-data/interface2-runs/*"]


def _actions(statement):
    return statement["Action"] if isinstance(statement["Action"], list) else [statement["Action"]]
