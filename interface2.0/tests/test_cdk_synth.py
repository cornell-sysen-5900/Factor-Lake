"""CDK synthesis test verifying least-privilege IAM, DynamoDB TTL, Lambda timeout, and /prod stage."""

import sys
from pathlib import Path

import pytest

INFRA_DIR = Path(__file__).resolve().parent.parent / "infra"
if str(INFRA_DIR) not in sys.path:
    sys.path.insert(0, str(INFRA_DIR))


def test_cdk_synth_stack_resources_and_least_privilege():
    aws_cdk = pytest.importorskip("aws_cdk")
    assertions = pytest.importorskip("aws_cdk.assertions")

    from stack import FactorLakeInterface2Stack

    app = aws_cdk.App(
        context={
            "stack_name": "FactorLakeInterface2Test",
            "backtest_lambda_name": "existing-factor-lake-backtest",
            "data_bucket": "existing-factor-lake-bucket",
            "data_prefix": "factor-lake-data",
            "stage_name": "prod",
            "reserved_concurrency": 5,
            "throttle_rate_limit": 20,
            "throttle_burst_limit": 40,
            "lambda_timeout_minutes": 15,
        }
    )
    stack = FactorLakeInterface2Stack(app, "FactorLakeInterface2Test")
    template = assertions.Template.from_stack(stack)

    # 1. DynamoDB table owned by stack: PAY_PER_REQUEST + TTL enabled
    template.has_resource_properties(
        "AWS::DynamoDB::Table",
        {
            "BillingMode": "PAY_PER_REQUEST",
            "TimeToLiveSpecification": {
                "AttributeName": "expires_at",
                "Enabled": True,
            },
        },
    )

    # 2. Web + worker Lambda: 15-min timeout, reserved concurrency, ROOT_PATH=/prod
    template.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "Handler": "fl_web.lambda_handler.handler",
            "Timeout": 900,
            "ReservedConcurrentExecutions": 5,
            "Environment": {
                "Variables": assertions.Match.object_like(
                    {
                        "ROOT_PATH": "/prod",
                        "FACTOR_LAKE_RUN_STORE": "dynamodb",
                        "FACTOR_LAKE_BACKTEST_LAMBDA": "existing-factor-lake-backtest",
                        "FACTOR_LAKE_S3_BUCKET": "existing-factor-lake-bucket",
                        "RUN_MODE": "worker",
                    }
                )
            },
        },
    )

    # 3. API Gateway: /prod stage, throttling configured, cloud_watch_role=False (no Account resource)
    template.has_resource_properties(
        "AWS::ApiGateway::Stage",
        {
            "StageName": "prod",
            "MethodSettings": assertions.Match.array_with(
                [
                    assertions.Match.object_like(
                        {
                            "ThrottlingRateLimit": 20,
                            "ThrottlingBurstLimit": 40,
                        }
                    )
                ]
            ),
        },
    )
    template.resource_count_is("AWS::ApiGateway::Account", 0)

    # 4. Never creates an S3 bucket or a second backtest Lambda
    template.resource_count_is("AWS::S3::Bucket", 0)
    template.resource_count_is("AWS::Lambda::Function", 1)

    # 5. Least-privilege IAM: no S3 write/delete actions
    policies = template.find_resources("AWS::IAM::Policy")
    assert policies, "Expected IAM policy for WebFunction role"
    all_actions = []
    for pol in policies.values():
        for stmt in pol["Properties"]["PolicyDocument"]["Statement"]:
            actions = stmt.get("Action", [])
            if isinstance(actions, str):
                actions = [actions]
            all_actions.extend(actions)

    assert "lambda:InvokeFunction" in all_actions
    assert any(a.startswith("s3:Get") for a in all_actions)
    assert not any(a in ("s3:PutObject", "s3:DeleteObject", "s3:*") for a in all_actions)

    # 6. The Data Viewer's gate is off unless the context turns it on
    assert "FACTOR_LAKE_WRDS_PREVIEW_APPROVED" not in _web_environment(template)


def _web_environment(template):
    functions = template.find_resources("AWS::Lambda::Function")
    return next(iter(functions.values()))["Properties"]["Environment"]["Variables"]


@pytest.mark.parametrize("value, expected", [("true", "true"), (True, "true"), ("false", None), ("", None)])
def test_cdk_preview_gate_follows_the_context(value, expected):
    aws_cdk = pytest.importorskip("aws_cdk")
    assertions = pytest.importorskip("aws_cdk.assertions")

    from stack import FactorLakeInterface2Stack

    app = aws_cdk.App(
        context={
            "backtest_lambda_name": "existing-factor-lake-backtest",
            "data_bucket": "existing-factor-lake-bucket",
            "preview_approved": value,
        }
    )
    stack = FactorLakeInterface2Stack(app, "FactorLakeInterface2Preview")
    env = _web_environment(assertions.Template.from_stack(stack))
    assert env.get("FACTOR_LAKE_WRDS_PREVIEW_APPROVED") == expected
