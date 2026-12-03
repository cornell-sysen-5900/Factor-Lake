#!/usr/bin/env python3
"""AWS CDK entrypoint for Factor-Lake Interface 2.0 (Serverless Lambda + API Gateway + DynamoDB)."""

import os

import aws_cdk as cdk
from stack import FactorLakeInterface2Stack

app = cdk.App()
stack_name = app.node.try_get_context("stack_name") or "FactorLakeInterface2Stack"

FactorLakeInterface2Stack(
    app,
    stack_name,
    env=cdk.Environment(
        account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
        region=os.environ.get("CDK_DEFAULT_REGION"),
    ),
)
app.synth()
