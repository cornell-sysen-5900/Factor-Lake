"""
The Interface 2.0 UI Lambda, described once for both deploy paths.

infra/cdk (CloudFormation) and infra/direct (a boto3 script) create the same thing from
this file: one Lambda function with a function URL, the S3 run store, and a role that can
be an existing one. No API Gateway and no DynamoDB table.

This file imports nothing outside the standard library, so the CDK app and the deploy
script can load it without the web app's packages.
"""

from typing import Any, Dict

HANDLER = "fl_web.lambda_handler.handler"
RUNTIME = "python3.12"
ARCHITECTURE = "x86_64"
MEMORY_MB = 512
# The same function runs the background worker, which waits for the backtest Lambda
TIMEOUT_SECONDS = 900
# The URL is public; the app's own login (FACTOR_LAKE_APP_PASSWORD), when it is on, is the gate
URL_AUTH_TYPE = "NONE"
# The shared password's variable (fl_web.login.PASSWORD_ENV). The login is off unless a deploy
# gives a password; both deploy paths refuse one shorter than MIN_PASSWORD_LENGTH.
PASSWORD_ENV = "FACTOR_LAKE_APP_PASSWORD"
MIN_PASSWORD_LENGTH = 12
DESCRIPTION = "Factor-Lake Interface 2.0 UI"

DEFAULT_DATA_PREFIX = "factor-lake-data"
RUN_STORE = "s3"
# Folders under the data prefix (fl_web.run_store.RUNS_DIR, fl_web.storage.RESULTS_DIR)
RUNS_DIR = "interface2-runs"
RESULTS_DIR = "backtest-results"

TRUST_POLICY = {
    "Version": "2012-10-17",
    "Statement": [{"Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"},
                   "Action": "sts:AssumeRole"}],
}
# CloudWatch logs for the function
BASIC_EXECUTION_POLICY = "service-role/AWSLambdaBasicExecutionRole"


def environment(
    backtest_lambda_name: str,
    data_bucket: str,
    data_prefix: str = DEFAULT_DATA_PREFIX,
    preview_approved: bool = False,
    root_path: str = "",
    app_password: str = "",
) -> Dict[str, str]:
    """
    The function's environment variables. `root_path` stays empty behind a function URL
    (pages at the root); set it only when the function sits behind an API Gateway stage.
    `app_password` turns the login on; the caller reads it from its own environment.
    """
    if not backtest_lambda_name or not data_bucket:
        raise ValueError("The UI Lambda needs the backtest Lambda's name and the data bucket.")
    env = {
        "FACTOR_LAKE_BACKTEST_LAMBDA": backtest_lambda_name,
        "FACTOR_LAKE_S3_BUCKET": data_bucket,
        "FACTOR_LAKE_S3_PREFIX": (data_prefix or DEFAULT_DATA_PREFIX).strip("/"),
        "FACTOR_LAKE_RUN_STORE": RUN_STORE,
    }
    if root_path:
        env["ROOT_PATH"] = root_path
    if preview_approved:
        env["FACTOR_LAKE_WRDS_PREVIEW_APPROVED"] = "true"
    if app_password:
        env[PASSWORD_ENV] = app_password
    return env


def check_password(password: str) -> None:
    """Raises ValueError when the shared password is too short to stand in front of a public URL."""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"{PASSWORD_ENV} must be at least {MIN_PASSWORD_LENGTH} characters long.")


def role_policy(
    region: str,
    account: str,
    function_name: str,
    backtest_lambda_name: str,
    data_bucket: str,
    data_prefix: str = DEFAULT_DATA_PREFIX,
    partition: str = "aws",
    production_backtest_lambda_name: str = "",
) -> Dict[str, Any]:
    """
    Everything the function's role needs besides CloudWatch logs. The CDK path attaches it
    to the role it creates; with an existing role, an admin compares the role against it
    (`deploy.py --print-role-policy`).

    `production_backtest_lambda_name` adds a statement of its own for a second backtest
    Lambda, for a role that a development and a production deployment share.

    The app reads saved analyses, keeps its run records, and invokes two functions. It has
    no access to the market data.
    """
    prefix = (data_prefix or DEFAULT_DATA_PREFIX).strip("/")
    bucket_arn = f"arn:{partition}:s3:::{data_bucket}"
    function_arn = f"arn:{partition}:lambda:{region}:{account}:function:"
    production = []
    if production_backtest_lambda_name and production_backtest_lambda_name != backtest_lambda_name:
        production = [{"Sid": "InvokeBacktestLambdaForProduction", "Effect": "Allow",
                       "Action": "lambda:InvokeFunction",
                       "Resource": f"{function_arn}{production_backtest_lambda_name}"}]
    return {
        "Version": "2012-10-17",
        "Statement": [
            {"Sid": "InvokeBacktestLambda", "Effect": "Allow", "Action": "lambda:InvokeFunction",
             "Resource": f"{function_arn}{backtest_lambda_name}"},
            *production,
            # Optional: without it each run is done inside its own request
            {"Sid": "InvokeItselfForBackgroundRuns", "Effect": "Allow", "Action": "lambda:InvokeFunction",
             "Resource": f"{function_arn}{function_name}"},
            {"Sid": "ReadSavedAnalyses", "Effect": "Allow", "Action": "s3:GetObject",
             "Resource": f"{bucket_arn}/{prefix}/{RESULTS_DIR}/*"},
            {"Sid": "RunRecords", "Effect": "Allow",
             "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
             "Resource": f"{bucket_arn}/{prefix}/{RUNS_DIR}/*"},
            # Optional: the Scoreboard's listing and the clean-up of old run records
            {"Sid": "ListSavedAnalysesAndRunRecords", "Effect": "Allow", "Action": "s3:ListBucket",
             "Resource": bucket_arn,
             "Condition": {"StringLike": {"s3:prefix": [f"{prefix}/{RESULTS_DIR}/*", f"{prefix}/{RUNS_DIR}/*"]}}},
        ],
    }
