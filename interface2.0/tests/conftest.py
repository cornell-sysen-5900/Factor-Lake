"""Pytest configuration and shared fixtures for Interface 2.0 tests (zero real AWS calls)."""

import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
INTERFACE_ROOT = TESTS_DIR.parent
REPO_ROOT = INTERFACE_ROOT.parent

for p in (str(TESTS_DIR), str(INTERFACE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from fakes import FakeBacktestInvoker  # noqa: E402

from fl_web.main import create_app  # noqa: E402
from fl_web.run_store import InMemoryRunStore  # noqa: E402
from fl_web.storage import ReadOnlyS3Store  # noqa: E402


@pytest.fixture(autouse=True)
def _login_off_unless_a_test_turns_it_on(monkeypatch):
    """A password in the developer's shell must not put a login in front of every test."""
    monkeypatch.delenv("FACTOR_LAKE_APP_PASSWORD", raising=False)


@pytest.fixture
def sync_app():
    """Creates a FastAPI app whose background worker runs synchronously for deterministic tests."""
    invoker = FakeBacktestInvoker()
    store = InMemoryRunStore()
    s3 = ReadOnlyS3Store(bucket="", prefix="factor-lake-data")
    app = create_app(
        root_path="",
        store=store,
        invoker=invoker,
        s3_store=s3,
        self_lambda_name="",
        background_launcher=lambda fn: fn(),
    )
    return app, invoker, store
