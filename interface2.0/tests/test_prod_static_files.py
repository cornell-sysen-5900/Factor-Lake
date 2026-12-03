"""
Static files under the API Gateway stage.

The pages link "/prod/static/theme.css"; API Gateway forwards that request to the Lambda
with the path "/static/theme.css" and the app's root_path is "/prod". These tests send the
event API Gateway sends, through Mangum, as the Lambda handler does.
"""

import pytest
from fakes import FakeBacktestInvoker
from fastapi.testclient import TestClient
from mangum import Mangum

from fl_web.main import create_app
from fl_web.run_store import InMemoryRunStore
from fl_web.storage import ReadOnlyS3Store


def _app(root_path):
    return create_app(root_path=root_path, store=InMemoryRunStore(), invoker=FakeBacktestInvoker(),
                      s3_store=ReadOnlyS3Store(bucket=""), self_lambda_name="", background_launcher=lambda fn: fn())


def _rest_event(path, stage="prod", method="GET"):
    """An API Gateway REST API proxy event: `path` has no stage; requestContext.path has it."""
    return {
        "resource": "/{proxy+}", "path": path, "httpMethod": method,
        "headers": {"Host": "example.execute-api.us-east-1.amazonaws.com"}, "multiValueHeaders": {},
        "queryStringParameters": None, "multiValueQueryStringParameters": None,
        "pathParameters": {"proxy": path.lstrip("/")}, "stageVariables": None, "body": None,
        "isBase64Encoded": False,
        "requestContext": {"stage": stage, "path": f"/{stage}{path}", "resourcePath": "/{proxy+}",
                           "httpMethod": method, "identity": {"sourceIp": "192.0.2.1"}, "requestId": "test",
                           "accountId": "000000000000", "apiId": "example"},
    }


@pytest.mark.parametrize("path, content_type", [
    ("/static/theme.css", "text/css"),
    ("/static/favicon.svg", "image/svg+xml"),
    ("/health", "application/json"),
    ("/", "text/html"),
    ("/about", "text/html"),
])
def test_lambda_serves_pages_and_static_files_under_the_stage(path, content_type):
    handler = Mangum(_app("/prod"), lifespan="off")
    response = handler(_rest_event(path), None)
    assert response["statusCode"] == 200, path
    assert response["headers"]["content-type"].startswith(content_type)


def test_every_static_url_a_page_links_is_served():
    handler = Mangum(_app("/prod"), lifespan="off")
    page = handler(_rest_event("/"), None)["body"]
    linked = [part.split('"')[0] for part in page.split('="/prod/static/')[1:]]
    assert set(linked) >= {"theme.css", "favicon.svg"}
    for name in linked:
        # API Gateway strips the stage before the Lambda sees the path
        assert handler(_rest_event(f"/static/{name}"), None)["statusCode"] == 200, name


@pytest.mark.parametrize("root_path", ["", "/prod"])
def test_paths_with_and_without_the_prefix_still_work(root_path):
    client = TestClient(_app(root_path))
    assert client.get("/static/theme.css").status_code == 200
    assert client.get(f"{root_path}/static/theme.css").status_code == 200
    assert client.get(f"{root_path}/health").json()["root_path"] == root_path
    assert client.get("/health").status_code == 200
    assert client.get("/static/missing.css").status_code == 404
