"""
AWS CDK stack for Factor-Lake Interface 2.0.

Creates ONLY:
- On-demand DynamoDB table with TTL for async run records (owned by this stack).
- Web + self-invoking worker Lambda (Python 3.12, Mangum, up to 15-min timeout,
  reserved concurrency limit).
- API Gateway REST API (LambdaRestApi, /prod stage, cloud_watch_role=False, stage throttle).

Grants least-privilege access ONLY to:
- This stack's DynamoDB table (read/write)
- Self-invocation (`lambda:InvokeFunction` on itself for async worker events)
- Existing backtest Lambda (`lambda:InvokeFunction` only — never created or modified)
- Existing S3 data bucket (read-only — never created or modified)
"""

from pathlib import Path

from aws_cdk import ArnFormat, CfnOutput, Duration, RemovalPolicy, Stack
from aws_cdk import aws_apigateway as apigateway
from aws_cdk import aws_dynamodb as dynamodb
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_s3 as s3
from constructs import Construct

INTERFACE_ROOT = Path(__file__).resolve().parent.parent


class FactorLakeInterface2Stack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        backtest_lambda_name = self.node.try_get_context("backtest_lambda_name")
        data_bucket_name = self.node.try_get_context("data_bucket")
        data_prefix = self.node.try_get_context("data_prefix") or "factor-lake-data"
        stage_name = self.node.try_get_context("stage_name") or "prod"
        reserved_concurrency = int(self.node.try_get_context("reserved_concurrency") or 5)
        throttle_rate = float(self.node.try_get_context("throttle_rate_limit") or 20)
        throttle_burst = int(self.node.try_get_context("throttle_burst_limit") or 40)
        timeout_minutes = min(15, max(1, int(self.node.try_get_context("lambda_timeout_minutes") or 15)))
        # The Data Viewer's own gate: off unless the context says true (after approval)
        preview_approved = str(self.node.try_get_context("preview_approved") or "").strip().lower() == "true"

        if not backtest_lambda_name or not data_bucket_name:
            raise ValueError("CDK context must provide 'backtest_lambda_name' and 'data_bucket'.")

        # 1. Stack-owned DynamoDB table for async run state (on-demand + TTL)
        runs_table = dynamodb.Table(
            self,
            "RunsTable",
            partition_key=dynamodb.Attribute(name="run_id", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            time_to_live_attribute="expires_at",
            removal_policy=RemovalPolicy.DESTROY,
        )

        # Bundle directory produced by interface2.0/scripts/build_lambda.sh
        build_dir = INTERFACE_ROOT / "build"
        code_asset = lambda_.Code.from_asset(str(build_dir if build_dir.exists() else INTERFACE_ROOT / "fl_web"))

        # Explicit function name allows self-invocation policy without a CloudFormation circular dependency
        web_fn_name = f"{construct_id}-web"

        web_fn = lambda_.Function(
            self,
            "WebFunction",
            function_name=web_fn_name,
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="fl_web.lambda_handler.handler",
            code=code_asset,
            memory_size=512,
            timeout=Duration.minutes(timeout_minutes),
            reserved_concurrent_executions=reserved_concurrency,
            environment={
                "ROOT_PATH": f"/{stage_name}",
                "FACTOR_LAKE_RUN_STORE": "dynamodb",
                "RUNS_TABLE_NAME": runs_table.table_name,
                "FACTOR_LAKE_BACKTEST_LAMBDA": backtest_lambda_name,
                "FACTOR_LAKE_S3_BUCKET": data_bucket_name,
                "FACTOR_LAKE_S3_PREFIX": data_prefix,
                "RUN_MODE": "worker",
                **({"FACTOR_LAKE_WRDS_PREVIEW_APPROVED": "true"} if preview_approved else {}),
            },
        )

        # Least-privilege permissions:
        # a) Read/write on this stack's DynamoDB table
        runs_table.grant_read_write_data(web_fn)

        # b) Self-invocation (`InvocationType="Event"`) for async worker execution
        self_arn = self.format_arn(
            service="lambda",
            resource="function",
            arn_format=ArnFormat.COLON_RESOURCE_NAME,
            resource_name=web_fn_name,
        )
        web_fn.add_to_role_policy(
            iam.PolicyStatement(actions=["lambda:InvokeFunction"], resources=[self_arn])
        )

        # c) Invoke-only on the existing backtest Lambda (unchanged)
        existing_backtest = lambda_.Function.from_function_name(
            self, "ExistingBacktestLambda", backtest_lambda_name
        )
        existing_backtest.grant_invoke(web_fn)

        # d) Read-only on the existing S3 data bucket (unchanged)
        existing_bucket = s3.Bucket.from_bucket_name(self, "ExistingDataBucket", data_bucket_name)
        existing_bucket.grant_read(web_fn)

        # 2. API Gateway REST API (/prod stage, cloud_watch_role=False, stage throttle)
        api = apigateway.LambdaRestApi(
            self,
            "Interface2Api",
            handler=web_fn,
            proxy=True,
            cloud_watch_role=False,
            deploy_options=apigateway.StageOptions(
                stage_name=stage_name,
                throttling_rate_limit=throttle_rate,
                throttling_burst_limit=throttle_burst,
            ),
        )

        CfnOutput(self, "ApiUrl", value=api.url)
        CfnOutput(self, "RunsTableName", value=runs_table.table_name)
