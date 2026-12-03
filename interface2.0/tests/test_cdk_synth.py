"""
CDK synthesis: one Lambda with a function URL, and nothing else unless the stack must
create the function's role. No API Gateway, no DynamoDB table, no S3 bucket.
"""

import json
import sys
from pathlib import Path

import pytest

INFRA_DIR = Path(__file__).resolve().parent.parent / "infra"
for path in (INFRA_DIR, INFRA_DIR / "cdk"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import ui_lambda  # noqa: E402

EXISTING_ROLE = "arn:aws:iam::000000000000:role/ExistingLambdaRole"
BASE_CONTEXT = {
    "backtest_lambda_name": "existing-factor-lake-backtest",
    "data_bucket": "existing-factor-lake-bucket",
}


def _template(stack_id="FactorLakeInterface2Test", **context):
    aws_cdk = pytest.importorskip("aws_cdk")
    assertions = pytest.importorskip("aws_cdk.assertions")
    from stack import FactorLakeInterface2Stack

    app = aws_cdk.App(context={**BASE_CONTEXT, **context})
    return assertions.Template.from_stack(FactorLakeInterface2Stack(app, stack_id)), assertions


def _function(template):
    (function,) = template.find_resources("AWS::Lambda::Function").values()
    return function["Properties"]


def _resource_types(template):
    return sorted(r["Type"] for r in template.to_json()["Resources"].values())


def _statements(template):
    statements = []
    for policy in template.find_resources("AWS::IAM::Policy").values():
        statements.extend(policy["Properties"]["PolicyDocument"]["Statement"])
    return statements


def _actions(statement):
    return [statement["Action"]] if isinstance(statement["Action"], str) else statement["Action"]


# ---- With an existing role ---------------------------------------------------------


def test_with_an_existing_role_the_stack_is_the_function_and_its_url_only():
    template, _ = _template(exec_role_arn=EXISTING_ROLE)
    assert _resource_types(template) == [
        "AWS::Lambda::Function", "AWS::Lambda::Permission", "AWS::Lambda::Permission", "AWS::Lambda::Url",
    ]
    assert _function(template)["Role"] == EXISTING_ROLE


def test_with_an_existing_role_no_iam_resource_is_created_or_changed():
    template, _ = _template(exec_role_arn=EXISTING_ROLE)
    created = _resource_types(template)
    assert not [t for t in created if t.startswith("AWS::IAM::")]


# ---- Without one: a least-privilege role ---------------------------------------------


def test_without_an_existing_role_the_stack_creates_one_least_privilege_role():
    template, _ = _template()
    template.resource_count_is("AWS::IAM::Role", 1)
    template.resource_count_is("AWS::IAM::Policy", 1)
    assert "Fn::GetAtt" in _function(template)["Role"]

    statements = _statements(template)
    assert sorted(s["Sid"] for s in statements) == sorted(
        s["Sid"] for s in ui_lambda.role_policy("r", "a", "f", "b", "bucket")["Statement"])
    for statement in statements:
        assert statement["Effect"] == "Allow"
        assert not any("*" in action for action in _actions(statement))

    # It writes only its own run records, and has no access to the market data
    rendered = {s["Sid"]: json.dumps(s["Resource"]) for s in statements}
    writes = [s["Sid"] for s in statements if {"s3:PutObject", "s3:DeleteObject"} & set(_actions(s))]
    assert writes == ["RunRecords"]
    assert "existing-factor-lake-bucket/factor-lake-data/interface2-runs/*" in rendered["RunRecords"]
    assert "existing-factor-lake-bucket/factor-lake-data/backtest-results/*" in rendered["ReadSavedAnalyses"]
    assert ":function:existing-factor-lake-backtest" in rendered["InvokeBacktestLambda"]
    assert ":function:FactorLakeInterface2Test-web" in rendered["InvokeItselfForBackgroundRuns"]


# ---- The architecture, in both modes ----------------------------------------------------


@pytest.mark.parametrize("context", [{}, {"exec_role_arn": EXISTING_ROLE}])
def test_no_api_gateway_dynamodb_or_bucket(context):
    template, _ = _template(**context)
    created = _resource_types(template)
    assert not [t for t in created if t.startswith(("AWS::ApiGateway", "AWS::DynamoDB", "AWS::S3", "AWS::Logs"))]
    template.resource_count_is("AWS::Lambda::Function", 1)        # never a second backtest Lambda


@pytest.mark.parametrize("context", [{}, {"exec_role_arn": EXISTING_ROLE}])
def test_the_function_is_the_one_the_shared_spec_describes(context):
    template, _ = _template(**context)
    function = _function(template)
    assert function["Handler"] == ui_lambda.HANDLER
    assert function["Runtime"] == ui_lambda.RUNTIME
    assert function["Architectures"] == [ui_lambda.ARCHITECTURE]
    assert function["MemorySize"] == ui_lambda.MEMORY_MB
    assert function["Timeout"] == ui_lambda.TIMEOUT_SECONDS
    assert function["Description"] == ui_lambda.DESCRIPTION
    assert function["Environment"]["Variables"] == ui_lambda.environment(
        "existing-factor-lake-backtest", "existing-factor-lake-bucket")
    # Pages at the root path, records in S3
    assert "ROOT_PATH" not in function["Environment"]["Variables"]
    assert function["Environment"]["Variables"]["FACTOR_LAKE_RUN_STORE"] == "s3"


def test_the_function_url_is_public_with_both_permissions_it_needs():
    template, assertions = _template(exec_role_arn=EXISTING_ROLE)
    template.has_resource_properties("AWS::Lambda::Url", {"AuthType": ui_lambda.URL_AUTH_TYPE})
    template.has_resource_properties("AWS::Lambda::Permission", {
        "Action": "lambda:InvokeFunctionUrl", "Principal": "*", "FunctionUrlAuthType": "NONE"})
    template.has_resource_properties("AWS::Lambda::Permission", {
        "Action": "lambda:InvokeFunction", "Principal": "*", "InvokedViaFunctionUrl": True})
    outputs = template.to_json()["Outputs"]
    assert {"AppUrl", "FunctionName"} <= set(outputs)


def test_the_login_is_off_unless_the_context_asks_for_it():
    for context in ({}, {"login": "false"}, {"login": ""}):
        template, _ = _template(exec_role_arn=EXISTING_ROLE, **context)
        assert "AppPassword" not in template.to_json().get("Parameters", {})
        assert ui_lambda.PASSWORD_ENV not in _function(template)["Environment"]["Variables"]


@pytest.mark.parametrize("value", ["true", True])
def test_the_login_password_is_a_noecho_parameter_never_a_value_in_the_template(value):
    template, _ = _template(exec_role_arn=EXISTING_ROLE, login=value)
    (parameter,) = [p for name, p in template.to_json()["Parameters"].items() if name == "AppPassword"]
    assert parameter["NoEcho"] is True and parameter["Type"] == "String"
    assert parameter["MinLength"] == ui_lambda.MIN_PASSWORD_LENGTH       # a deploy without it fails
    assert "Default" not in parameter
    variables = dict(_function(template)["Environment"]["Variables"])
    assert variables.pop(ui_lambda.PASSWORD_ENV) == {"Ref": "AppPassword"}
    # The login changes nothing else about the function
    assert variables == ui_lambda.environment("existing-factor-lake-backtest", "existing-factor-lake-bucket")


@pytest.mark.parametrize("context", [{}, {"login": "true"}])
def test_a_password_in_the_shell_does_not_reach_the_template(monkeypatch, context):
    monkeypatch.setenv(ui_lambda.PASSWORD_ENV, "correct horse battery staple")
    template, _ = _template(exec_role_arn=EXISTING_ROLE, **context)
    assert "correct horse battery staple" not in json.dumps(template.to_json())


def test_names_come_from_the_context():
    template, _ = _template("Named", function_name="my-ui-function", data_prefix="other-prefix")
    function = _function(template)
    assert function["FunctionName"] == "my-ui-function"
    assert function["Environment"]["Variables"]["FACTOR_LAKE_S3_PREFIX"] == "other-prefix"
    assert any(":function:my-ui-function" in json.dumps(s["Resource"]) for s in _statements(template))
    assert _function(_template("Unnamed")[0])["FunctionName"] == "Unnamed-web"


@pytest.mark.parametrize("value, expected", [(None, None), (0, None), ("0", None), (5, 5), ("3", 3)])
def test_reserved_concurrency_is_set_only_above_zero(value, expected):
    # A reservation of 0 would stop the function from running at all
    context = {} if value is None else {"reserved_concurrency": value}
    function = _function(_template("Concurrency", **context)[0])
    assert function.get("ReservedConcurrentExecutions") == expected


@pytest.mark.parametrize("value, expected", [("true", "true"), (True, "true"), ("false", None), ("", None)])
def test_cdk_preview_gate_follows_the_context(value, expected):
    function = _function(_template("FactorLakeInterface2Preview", preview_approved=value)[0])
    assert function["Environment"]["Variables"].get("FACTOR_LAKE_WRDS_PREVIEW_APPROVED") == expected


@pytest.mark.parametrize("context", [
    {"backtest_lambda_name": ""},
    {"data_bucket": ""},
    {"backtest_lambda_name": "REPLACE_WITH_BACKTEST_LAMBDA_NAME"},      # cdk.json's placeholder
    {"data_bucket": "REPLACE_WITH_DATA_BUCKET_NAME"},
])
def test_missing_or_placeholder_names_are_refused(context):
    with pytest.raises(ValueError, match="CDK context must provide"):
        _template("Refused", **context)


def test_cdk_json_has_no_account_values_and_only_known_context():
    context = json.loads((INFRA_DIR / "cdk" / "cdk.json").read_text())["context"]
    assert context["backtest_lambda_name"].startswith("REPLACE_WITH")
    assert context["data_bucket"].startswith("REPLACE_WITH")
    assert set(context) <= {"stack_name", "backtest_lambda_name", "data_bucket", "data_prefix", "function_name",
                            "exec_role_arn", "reserved_concurrency", "lambda_timeout_minutes", "preview_approved",
                            "login"}
    assert "login" not in context                                  # off by default
