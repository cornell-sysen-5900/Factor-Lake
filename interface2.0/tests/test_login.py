"""
The shared-password login: off when FACTOR_LAKE_APP_PASSWORD is unset, and when it is set
everything but /health, the login page and the static files needs the signed cookie.
"""

import base64
from urllib.parse import urlencode

import pytest
from fakes import FakeBacktestInvoker
from fastapi.testclient import TestClient
from mangum import Mangum

from fl_web import login
from fl_web.login import COOKIE_NAME, PASSWORD_ENV, SESSION_SECONDS, LoginGate, gate_from_env, safe_next
from fl_web.main import create_app
from fl_web.run_store import InMemoryRunStore
from fl_web.storage import ReadOnlyS3Store

PASSWORD = "correct horse battery staple"
# Few key-derivation rounds keep the tests fast; the cookie logic is the same
FAST = 10


class Clock:
    def __init__(self, now: float = 1_800_000_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def _no_delay(monkeypatch):
    monkeypatch.setattr(login, "FAILED_LOGIN_DELAY_SECONDS", 0.0)


def _app(password=PASSWORD, root_path="", clock=None, invoker=None):
    gate = LoginGate(password, clock=clock or Clock(), iterations=FAST) if password else None
    return create_app(root_path=root_path, store=InMemoryRunStore(), invoker=invoker or FakeBacktestInvoker(),
                      s3_store=ReadOnlyS3Store(bucket=""), self_lambda_name="",
                      background_launcher=lambda fn: fn(), login_gate=gate)


def _client(**kwargs):
    return TestClient(_app(**kwargs), follow_redirects=False)


def _sign_in(client, password=PASSWORD, target="", root=""):
    return client.post(f"{root}/login", data={"password": password, "next": target})


# ---- Off when unset ----------------------------------------------------------------


def test_the_login_is_off_when_the_variable_is_unset_or_empty(monkeypatch):
    assert gate_from_env({}) is None and gate_from_env({PASSWORD_ENV: ""}) is None

    monkeypatch.delenv(PASSWORD_ENV, raising=False)
    client = TestClient(create_app(store=InMemoryRunStore(), invoker=FakeBacktestInvoker(),
                                   s3_store=ReadOnlyS3Store(bucket="")), follow_redirects=False)
    page = client.get("/")
    assert page.status_code == 200 and "Sign out" not in page.text
    assert client.get("/health").json()["login"] is False
    assert client.get("/login").status_code == 303 and client.get("/login").headers["location"] == "/"


def test_the_variable_turns_the_login_on(monkeypatch):
    monkeypatch.setenv(PASSWORD_ENV, PASSWORD)
    client = TestClient(create_app(store=InMemoryRunStore(), invoker=FakeBacktestInvoker(),
                                   s3_store=ReadOnlyS3Store(bucket="")), follow_redirects=False)
    assert client.get("/").status_code == 303
    assert client.get("/health").json()["login"] is True
    assert _sign_in(client).status_code == 303 and client.get("/").status_code == 200


# ---- What is open and what is not -----------------------------------------------------


@pytest.mark.parametrize("path", ["/health", "/login", "/static/theme.css", "/static/favicon.svg"])
def test_health_the_login_page_and_static_files_are_open(path):
    assert _client().get(path).status_code == 200


def test_health_says_nothing_about_the_password():
    body = _client().get("/health").text
    assert '"login":true' in body.replace(" ", "") and PASSWORD not in body


def test_every_other_route_needs_the_cookie():
    invoker = FakeBacktestInvoker()
    app = _app(invoker=invoker)
    client = TestClient(app, follow_redirects=False)
    checked = 0
    for route in app.routes:
        methods = getattr(route, "methods", None) or set()
        path = getattr(route, "path", "").replace("{run_id}", "abc123")
        if not path or path in login.OPEN_PATHS or path.startswith(("/static", "/openapi", "/docs", "/redoc")):
            continue
        for method in sorted(methods & {"GET", "POST"}):
            response = client.request(method, path)
            assert response.status_code in (303, 401), f"{method} {path} answered {response.status_code}"
            if response.status_code == 303:
                assert response.headers["location"].startswith("/login?next=")
            checked += 1
    assert checked >= 20 and invoker.calls == [] and invoker.preview_calls == []
    # FastAPI's own pages are behind the login too
    assert client.get("/docs").status_code == 303 and client.get("/openapi.json").status_code == 303


def test_a_page_request_is_sent_to_the_login_page_and_back():
    client = _client()
    refused = client.get("/results?run_id=abc&bench=growth")
    assert refused.status_code == 303
    assert refused.headers["location"] == "/login?next=%2Fresults%3Frun_id%3Dabc%26bench%3Dgrowth"

    form = client.get(refused.headers["location"])
    assert form.status_code == 200 and 'action="/login"' in form.text
    assert 'name="next" value="/results?run_id=abc&amp;bench=growth"' in form.text

    signed_in = _sign_in(client, target="/results?run_id=abc&bench=growth")
    assert signed_in.status_code == 303 and signed_in.headers["location"] == "/results?run_id=abc&bench=growth"
    assert client.get("/results?run_id=abc&bench=growth").status_code == 200


def test_htmx_and_json_requests_get_401_not_a_login_page():
    client = _client()
    fragment = client.post("/partials/sidebar", data={"frequency": "monthly"}, headers={"HX-Request": "true"})
    assert fragment.status_code == 401 and fragment.headers["HX-Redirect"] == "/login"

    api = client.post("/runs", json={"factors": ["ROE"]}, headers={"Accept": "application/json"})
    assert api.status_code == 401 and api.json() == {"detail": "Sign in first."}

    assert client.post("/partials/clear").status_code == 401


# ---- Signing in and out ---------------------------------------------------------------


def test_the_right_password_sets_a_signed_http_only_cookie():
    client = _client()
    response = _sign_in(client)
    assert response.status_code == 303 and response.headers["location"] == "/"
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(f"{COOKIE_NAME}=") and "HttpOnly" in cookie and "SameSite=lax" in cookie
    assert f"Max-Age={SESSION_SECONDS}" in cookie and PASSWORD not in cookie

    page = client.get("/")
    assert page.status_code == 200 and "Sign out" in page.text and 'action="/logout"' in page.text


def test_a_wrong_password_is_refused_without_a_cookie():
    client = _client()
    for attempt in ("wrong", "", PASSWORD + " ", PASSWORD.upper()):
        response = _sign_in(client, attempt)
        assert response.status_code == 401 and login.WRONG_PASSWORD_MESSAGE in response.text
        assert "set-cookie" not in response.headers
        assert attempt not in response.text or attempt == ""
    assert client.get("/").status_code == 303


def test_a_wrong_password_is_answered_slowly(monkeypatch):
    slept = []

    async def record(seconds):
        slept.append(seconds)
    monkeypatch.setattr(login, "FAILED_LOGIN_DELAY_SECONDS", 1.0)
    monkeypatch.setattr("fl_web.main.asyncio.sleep", record)
    client = _client()
    _sign_in(client, "wrong")
    _sign_in(client)
    assert slept == [1.0]


def test_signing_out_ends_the_session():
    client = _client()
    _sign_in(client)
    out = client.post("/logout")
    assert out.status_code == 303 and out.headers["location"] == "/login"
    assert client.get("/").status_code == 303


def test_the_cookie_is_marked_secure_behind_https():
    response = _sign_in(_client(), PASSWORD)
    assert "Secure" not in response.headers["set-cookie"]            # plain http on a developer's machine
    client = _client()
    https = client.post("/login", data={"password": PASSWORD}, headers={"X-Forwarded-Proto": "https"})
    assert "Secure" in https.headers["set-cookie"]


@pytest.mark.parametrize("target", ["https://evil.example/", "//evil.example/", "/\\evil.example", "evil", ""])
def test_sign_in_never_redirects_outside_the_app(target):
    response = _sign_in(_client(), target=target)
    assert response.status_code == 303 and response.headers["location"] == "/"
    assert safe_next(target, "") == "/"


# ---- The cookie ---------------------------------------------------------------------------


def test_a_cookie_works_on_every_container_with_the_same_password():
    first, second = _client(), _client()
    second.cookies.set(COOKIE_NAME, _sign_in(first).cookies[COOKIE_NAME])
    assert second.get("/").status_code == 200


def test_a_changed_password_ends_every_session():
    other = _client(password="a different long password")
    other.cookies.set(COOKIE_NAME, _sign_in(_client()).cookies[COOKIE_NAME])
    assert other.get("/").status_code == 303


def test_a_cookie_expires():
    clock = Clock()
    client = _client(clock=clock)
    _sign_in(client)
    clock.now += SESSION_SECONDS - 1
    assert client.get("/").status_code == 200
    clock.now += 2
    assert client.get("/").status_code == 303


def test_a_forged_or_altered_cookie_is_refused():
    clock = Clock()
    gate = LoginGate(PASSWORD, clock=clock, iterations=FAST)
    good = gate.new_cookie()
    expiry, signature = good.split(".")
    assert gate.cookie_valid(good)
    for bad in (None, "", "x", expiry, f"{expiry}.", f".{signature}", f"{int(expiry) + 86400}.{signature}",
                f"{expiry}.{'0' * 64}", f"{expiry}.{signature[:-1]}", f"-1.{signature}", good + "0",
                f"{expiry}.é", f"١٢٣.{signature}", "é"):
        assert not gate.cookie_valid(bad), bad
    client = _client(clock=clock)
    client.cookies.set(COOKIE_NAME, f"{int(expiry) + 86400}.{signature}")
    assert client.get("/").status_code == 303


def test_the_gate_needs_a_password():
    with pytest.raises(ValueError):
        LoginGate("")


# ---- Under a stage, and behind a function URL ------------------------------------------------


def test_the_login_works_under_a_stage():
    client = _client(root_path="/prod")
    refused = client.get("/prod/results?run_id=abc")
    assert refused.headers["location"] == "/prod/login?next=%2Fprod%2Fresults%3Frun_id%3Dabc"
    # API Gateway sends the path without the stage
    assert client.get("/results").headers["location"] == "/prod/login?next=%2Fprod%2Fresults"
    form = client.get("/prod/login?next=/prod/results")
    assert 'action="/prod/login"' in form.text and 'href="/prod/static/theme.css"' in form.text
    assert client.get("/prod/health").status_code == 200 and client.get("/static/theme.css").status_code == 200

    signed_in = _sign_in(client, target="/prod/results", root="/prod")
    assert signed_in.headers["location"] == "/prod/results"
    assert client.get("/prod/results").status_code == 200
    assert safe_next("/results", "/prod") == "/prod/" and safe_next("/prod/results", "/prod") == "/prod/results"
    assert client.post("/prod/logout").headers["location"] == "/prod/login"


def _url_event(path, method="GET", body=None, cookies=None):
    event = {
        "version": "2.0", "routeKey": "$default", "rawPath": path, "rawQueryString": "",
        "headers": {"host": "abc.lambda-url.us-east-1.on.aws", "x-forwarded-proto": "https"},
        "requestContext": {"http": {"method": method, "path": path, "protocol": "HTTP/1.1", "sourceIp": "192.0.2.1"},
                           "stage": "$default", "domainName": "abc.lambda-url.us-east-1.on.aws"},
        "isBase64Encoded": False,
    }
    if cookies:
        event["cookies"] = [f"{k}={v}" for k, v in cookies.items()]
    if body is not None:
        event["headers"]["content-type"] = "application/x-www-form-urlencoded"
        event["body"] = base64.b64encode(urlencode(body).encode()).decode()
        event["isBase64Encoded"] = True
    return event


def test_the_login_works_through_a_function_url():
    handler = Mangum(_app(), lifespan="off")
    assert handler(_url_event("/health"), None)["statusCode"] == 200
    refused = handler(_url_event("/"), None)
    assert refused["statusCode"] == 303 and refused["headers"]["location"] == "/login?next=%2F"

    signed_in = handler(_url_event("/login", "POST", body={"password": PASSWORD, "next": "/"}), None)
    assert signed_in["statusCode"] == 303
    (cookie,) = [c for c in signed_in["cookies"] if c.startswith(f"{COOKIE_NAME}=")]
    assert "Secure" in cookie and "HttpOnly" in cookie

    value = cookie.split(";")[0].split("=", 1)[1]
    assert handler(_url_event("/", cookies={COOKIE_NAME: value}), None)["statusCode"] == 200
    wrong = handler(_url_event("/login", "POST", body={"password": "wrong", "next": "/"}), None)
    assert wrong["statusCode"] == 401
    assert not [c for c in wrong.get("cookies", []) if c.startswith(f"{COOKIE_NAME}=")]


def test_a_run_needs_the_cookie_end_to_end():
    invoker = FakeBacktestInvoker()
    client = TestClient(_app(invoker=invoker), follow_redirects=False)
    assert client.post("/partials/factors/add", data={"name": "ROE"}).status_code == 401
    assert client.post("/runs", data={"next_run_name": "x"}).status_code == 401
    assert invoker.calls == []

    _sign_in(client)
    client.post("/partials/factors/add", data={"name": "ROE"})
    assert client.post("/runs", data={"next_run_name": "x"}).status_code == 202
    assert len(invoker.calls) == 1
