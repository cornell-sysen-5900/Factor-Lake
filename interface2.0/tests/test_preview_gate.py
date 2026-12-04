"""
The Data Viewer's release gate: sample rows need this app's own
FACTOR_LAKE_WRDS_PREVIEW_APPROVED="true" in addition to the backtest Lambda's flag,
as in the Streamlit app. Off by default.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fl_web.main import PREVIEW_APPROVAL_ENV, PREVIEW_DISABLED_MESSAGE, preview_approved

MESSAGE_HTML = "WRDS sample rows aren&#39;t available yet."


def test_message_and_flag_name_match_the_streamlit_app():
    # Read as text: importing src.wrds_preview needs pyarrow, which this package does not
    source = (Path(__file__).resolve().parents[2] / "src" / "wrds_preview.py").read_text(encoding="utf-8")
    assert f"APPROVAL_ENV = {PREVIEW_APPROVAL_ENV!r}" in source
    assert f'DISABLED_MESSAGE = "{PREVIEW_DISABLED_MESSAGE}"' in source


@pytest.mark.parametrize("value", [None, "", "false", "0", "1", "yes", "on", "approved", "tru"])
def test_gate_is_off_unless_the_flag_is_true(sync_app, monkeypatch, value):
    app, invoker, _ = sync_app
    client = TestClient(app)
    if value is None:
        monkeypatch.delenv(PREVIEW_APPROVAL_ENV, raising=False)
    else:
        monkeypatch.setenv(PREVIEW_APPROVAL_ENV, value)
    assert preview_approved() is False

    page = client.get("/data-viewer")
    assert page.status_code == 200
    assert MESSAGE_HTML in page.text
    assert "Load WRDS Sample Rows" not in page.text

    # Asking directly gives the message and never reaches the Lambda, whose own flag is on
    fragment = client.post("/partials/preview")
    assert fragment.status_code == 200
    assert MESSAGE_HTML in fragment.text
    assert "MSFT" not in fragment.text and "<table" not in fragment.text
    assert invoker.preview_calls == []


@pytest.mark.parametrize("value", ["true", "TRUE", " True "])
def test_gate_on_shows_rows_when_the_lambda_allows(sync_app, monkeypatch, value):
    app, invoker, _ = sync_app
    client = TestClient(app)
    monkeypatch.setenv(PREVIEW_APPROVAL_ENV, value)
    assert preview_approved() is True

    page = client.get("/data-viewer")
    assert "Load WRDS Sample Rows" in page.text
    assert MESSAGE_HTML not in page.text

    fragment = client.post("/partials/preview")
    assert "MSFT" in fragment.text and "AAPL" in fragment.text
    assert invoker.preview_calls == [None]


def test_gate_on_here_but_off_in_the_lambda_shows_the_same_message(sync_app, monkeypatch):
    app, invoker, _ = sync_app
    client = TestClient(app)
    monkeypatch.setenv(PREVIEW_APPROVAL_ENV, "true")
    invoker.preview_status = "disabled"

    fragment = client.post("/partials/preview")
    assert MESSAGE_HTML in fragment.text
    assert "MSFT" not in fragment.text and "<table" not in fragment.text
    assert len(invoker.preview_calls) == 1
