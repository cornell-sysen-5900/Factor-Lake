# AWS access request for Interface 2.0

Interface 2.0 is one Lambda function (`sysen5900-factor-lake-interface2*`) behind a function URL. It runs as
`Sysen5900LambdaExecRole` and is deployed with the `Sysen5900Student` keys (see [DEPLOY.md](../DEPLOY.md)).
Two trials on 3 December 2026 showed what is missing. Both test functions were removed afterwards. Replace
`<account-id>` below; the region is `us-east-1`.

## 1. The student user: function URL actions

Creating the function with the class role already works. Creating its URL was refused
(`lambda:CreateFunctionUrlConfig`), and so was `lambda:DeleteFunctionUrlConfig`. Add to `Sysen5900Student`:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "Interface2FunctionUrl",
      "Effect": "Allow",
      "Action": [
        "lambda:CreateFunctionUrlConfig",
        "lambda:UpdateFunctionUrlConfig",
        "lambda:GetFunctionUrlConfig",
        "lambda:DeleteFunctionUrlConfig",
        "lambda:AddPermission",
        "lambda:RemovePermission"
      ],
      "Resource": "arn:aws:lambda:us-east-1:<account-id>:function:sysen5900-factor-lake-interface2*"
    }
  ]
}
```

`AddPermission` is for the two statements that make the URL public (`lambda:InvokeFunctionUrl` and
`lambda:InvokeFunction`, principal `*`). It and the update action could not be tested, because the URL was
never created.

## 2. The role: what the trial found

| The app needs | On | Result |
|---|---|---|
| `s3:PutObject`, `s3:GetObject`, `s3:DeleteObject` | `factor-lake-data/interface2-runs/*` | Allowed |
| `s3:GetObject` | `factor-lake-data/backtest-results/*` | Allowed |
| `lambda:InvokeFunction` | `sysen5900-factor-lake-backtest-dev` | **Denied. No backtest can run** |
| `s3:ListBucket` | Those two folders | Denied. No Scoreboard, no clean-up of old run records |
| `lambda:InvokeFunction` | The UI function itself | Denied. Each run is done inside its own request |

Add to `Sysen5900LambdaExecRole`:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "InvokeBacktestLambda",
      "Effect": "Allow",
      "Action": "lambda:InvokeFunction",
      "Resource": "arn:aws:lambda:us-east-1:<account-id>:function:sysen5900-factor-lake-backtest-dev"
    },
    {
      "Sid": "InvokeItselfForBackgroundRuns",
      "Effect": "Allow",
      "Action": "lambda:InvokeFunction",
      "Resource": "arn:aws:lambda:us-east-1:<account-id>:function:sysen5900-factor-lake-interface2*"
    },
    {
      "Sid": "ListSavedAnalysesAndRunRecords",
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::sysen-5900-factor-lake",
      "Condition": {
        "StringLike": {
          "s3:prefix": [
            "factor-lake-data/backtest-results/*",
            "factor-lake-data/interface2-runs/*"
          ]
        }
      }
    }
  ]
}
```

Only the first statement is required. For production, add the live backtest Lambda's ARN to it.

## Notes

- The backtest Lambda runs as the same role, so these additions apply to it too. A separate role for the UI
  would avoid that: `python infra/direct/deploy.py --print-role-policy --backtest-lambda <name> --bucket <bucket>`
  prints its whole policy, and the student user would then need `iam:PassRole` on it.
- To check the result, deploy and run `python infra/direct/deploy.py --check --function-name <UI function>`.
