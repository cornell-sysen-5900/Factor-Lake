"""Proves every link, form action, static asset, and hx-* URL works under root_path='/prod'."""

import re

from fakes import FakeBacktestInvoker
from fastapi.testclient import TestClient

from fl_web.main import create_app
from fl_web.run_store import InMemoryRunStore
from fl_web.storage import ReadOnlyS3Store

URL_ATTR_RE = re.compile(r'\b(?:href|action|src|hx-get|hx-post)=["\']([^"\']+)["\']')


def _assert_all_local_urls_prefixed(html_text: str, prefix: str, context: str) -> None:
    urls = URL_ATTR_RE.findall(html_text)
    assert urls, f"Expected at least one URL attribute in {context}"
    for u in urls:
        if u.startswith(("http://", "https://", "#", "mailto:", "javascript:", "?")):
            continue
        assert u.startswith(f"{prefix}/") or u == prefix, (
            f"Unprefixed URL {u!r} found in {context} (expected prefix {prefix!r})"
        )


def test_all_pages_and_fragments_respect_prod_root_path():
    invoker = FakeBacktestInvoker()
    store = InMemoryRunStore()
    app = create_app(
        root_path="/prod",
        store=store,
        invoker=invoker,
        s3_store=ReadOnlyS3Store(bucket=""),
        self_lambda_name="",
        background_launcher=lambda fn: fn(),
    )
    client = TestClient(app)

    # Create a completed run so Results and Compare render full controls
    client.post("/partials/factors/add", data={"name": "ROE"})
    r_run = client.post("/runs", data={"next_run_name": "Prod Prefix Run"})
    assert r_run.status_code == 202
    _assert_all_local_urls_prefixed(r_run.text, "/prod", "POST /runs status fragment")

    run_id = next(iter(store._records.keys()))
    poll = client.get(f"/runs/{run_id}")
    assert poll.headers.get("HX-Redirect") == f"/prod/results?run_id={run_id}"

    # Check every full page route
    for path in ("/", f"/results?run_id={run_id}", "/compare", "/scoreboard", "/data-viewer", "/about"):
        resp = client.get(path)
        assert resp.status_code == 200, f"Failed {path}"
        _assert_all_local_urls_prefixed(resp.text, "/prod", f"GET {path}")

    # Check HTMX fragments
    bar = client.get("/partials/runbar")
    _assert_all_local_urls_prefixed(bar.text, "/prod", "GET /partials/runbar")

    fac = client.post("/partials/factors/add", data={"name": "12-1m Momentum"})
    _assert_all_local_urls_prefixed(fac.text, "/prod", "POST /partials/factors/add")

    side = client.post("/partials/sidebar", data={"frequency": "monthly"})
    _assert_all_local_urls_prefixed(side.text, "/prod", "POST /partials/sidebar")

    # Health reports active root_path
    health = client.get("/health").json()
    assert health["root_path"] == "/prod"
