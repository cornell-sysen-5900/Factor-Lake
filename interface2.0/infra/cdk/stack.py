"""
AWS CDK stack for Factor-Lake Interface 2.0.

Creates ONLY:
- The UI Lambda (Python 3.12, Mangum; the same function runs the background worker).
- Its function URL. The URL is public; the app's own login is the gate. The shared password
  is the stack parameter AppPassword (NoEcho, at least 12 characters), so it is not in the
  code, in cdk.json or in the synthesized template. Context `no_login=true` deploys without
  a login and without the parameter.
- A role for the function, with the least-privilege policy of infra/ui_lambda.py. When the
  context gives `exec_role_arn`, the function uses that existing role instead and the stack
  creates no IAM resource at all.

No API Gateway, no DynamoDB table, no S3 bucket. Run records go to the existing data
bucket under <data_prefix>/interface2-runs/ (the S3 run store). The existing backtest
Lambda and the bucket are referred to by name and never created or changed.

infra/direct/deploy.py creates the same function and URL without CloudFormation.
"""

import sys
from pathlib import Path

from aws_cdk import CfnOutput, CfnParameter, Duration, Stack
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from constructs import Construct

INFRA_DIR = Path(__file__).resolve().parent.parent
INTERFACE_ROOT = INFRA_DIR.parent
if str(INFRA_DIR) not in sys.path:
    sys.path.insert(0, str(INFRA_DIR))

import ui_lambda  # noqa: E402


class FactorLakeInterface2Stack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        backtest_lambda_name = self._required("backtest_lambda_name")
        data_bucket_name = self._required("data_bucket")
        data_prefix = self.node.try_get_context("data_prefix") or ui_lambda.DEFAULT_DATA_PREFIX
        function_name = self.node.try_get_context("function_name") or f"{construct_id}-web"
        exec_role_arn = str(self.node.try_get_context("exec_role_arn") or "").strip()
        # 0 or unset: no reservation. (A reservation of 0 would stop the function from running.)
        reserved_concurrency = int(self.node.try_get_context("reserved_concurrency") or 0)
        timeout_minutes = min(15, max(1, int(self.node.try_get_context("lambda_timeout_minutes") or 15)))
        # The Data Viewer's own gate: off unless the context says true (after approval)
        preview_approved = str(self.node.try_get_context("preview_approved") or "").strip().lower() == "true"
        no_login = str(self.node.try_get_context("no_login") or "").strip().lower() == "true"

        environment = ui_lambda.environment(
            backtest_lambda_name=backtest_lambda_name,
            data_bucket=data_bucket_name,
            data_prefix=data_prefix,
            preview_approved=preview_approved,
        )
        if not no_login:
            # Given at deploy time (--parameters AppPassword=...); CloudFormation keeps it for
            # later deploys and never shows it. A deploy without it fails the length check.
            password = CfnParameter(
                self,
                "AppPassword",
                type="String",
                no_echo=True,
                min_length=ui_lambda.MIN_PASSWORD_LENGTH,
                description="Shared password for the app's login page",
                constraint_description=f"Give a password of at least {ui_lambda.MIN_PASSWORD_LENGTH} characters, "
                                       "or deploy with -c no_login=true for a URL anyone can open.",
            )
            environment[ui_lambda.PASSWORD_ENV] = password.value_as_string

        if exec_role_arn:
            # An existing role: nothing is added to it, and the stack creates no IAM resource
            role = iam.Role.from_role_arn(self, "ExecRole", exec_role_arn, mutable=False)
        else:
            role = iam.Role(
                self,
                "WebFunctionRole",
                assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
                managed_policies=[
                    iam.ManagedPolicy.from_aws_managed_policy_name(ui_lambda.BASIC_EXECUTION_POLICY)
                ],
            )
            policy = ui_lambda.role_policy(
                region=self.region,
                account=self.account,
                function_name=function_name,
                backtest_lambda_name=backtest_lambda_name,
                data_bucket=data_bucket_name,
                data_prefix=data_prefix,
                partition=self.partition,
            )
            for statement in policy["Statement"]:
                role.add_to_policy(iam.PolicyStatement.from_json(statement))

        # Bundle directory produced by interface2.0/scripts/build_lambda.sh
        build_dir = INTERFACE_ROOT / "build"
        code_asset = lambda_.Code.from_asset(str(build_dir if build_dir.exists() else INTERFACE_ROOT / "fl_web"))

        web_fn = lambda_.Function(
            self,
            "WebFunction",
            function_name=function_name,
            description=ui_lambda.DESCRIPTION,
            runtime=lambda_.Runtime.PYTHON_3_12,
            architecture=lambda_.Architecture.X86_64,
            handler=ui_lambda.HANDLER,
            code=code_asset,
            memory_size=ui_lambda.MEMORY_MB,
            timeout=Duration.minutes(timeout_minutes),
            role=role,
            environment=environment,
            **({"reserved_concurrent_executions": reserved_concurrency} if reserved_concurrency > 0 else {}),
        )

        function_url = web_fn.add_function_url(auth_type=lambda_.FunctionUrlAuthType.NONE)

        CfnOutput(self, "AppUrl", value=function_url.url)
        CfnOutput(self, "FunctionName", value=web_fn.function_name)

    def _required(self, name: str) -> str:
        value = str(self.node.try_get_context(name) or "").strip()
        if not value or value.startswith("REPLACE_WITH"):
            raise ValueError(f"CDK context must provide '{name}' (pass -c {name}=...).")
        return value
