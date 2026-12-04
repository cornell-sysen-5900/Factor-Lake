# Deploying Interface 2.0

One Lambda behind a public function URL. Run records go to S3 under `<prefix>/interface2-runs/` and are deleted
after 24 hours. No API Gateway, no DynamoDB. **Turn the login on before production:** it is off by default, and
without it anyone with the URL can open the app.

## Commands

```bash
cd interface2.0 && ./scripts/build_lambda.sh

# Path 1, direct script (boto3, existing role). Add --dry-run to change nothing.
python infra/direct/deploy.py --role-arn arn:aws:iam::<account-id>:role/<role> \
  --backtest-lambda <backtest Lambda> --bucket <data bucket> --function-name <UI function>

# Path 2, CDK (CloudFormation). Run "cdk diff" with the same -c values first.
cd infra/cdk && pip install -r requirements.txt
cdk deploy -c backtest_lambda_name=<backtest Lambda> -c data_bucket=<data bucket> \
  -c exec_role_arn=<role ARN>

# The login: run this before either deploy. 12+ characters, never on a command line.
read -rs FACTOR_LAKE_APP_PASSWORD && export FACTOR_LAKE_APP_PASSWORD
# CDK also needs: -c login=true --parameters AppPassword="$FACTOR_LAKE_APP_PASSWORD"
```

| Script option | What it does |
|---|---|
| `--check` | Reports what the function's role may do. Add `--analysis-id <ID>` to test reading that saved analysis |
| `--destroy` | Removes the URL, its two permissions and the function, nothing else |
| `--print-role-policy` | Prints the role policy below as JSON. `--production-backtest-lambda <name>` adds a second backtest Lambda |
| `--purge-runs expired` or `all` | Deletes run records in S3 |
| `--login on` or `off` | `on` refuses to deploy without a password; `off` removes the login |

The script prints the URL, the role report and the `/health` answer. Exit code 1 means a required permission is
missing or the URL did not answer. If AWS refuses a step of a first deploy, the script removes what it created and
names the refused call.

## Two paths, one deployment

| | Direct script | CDK |
|---|---|---|
| Use it when | Your keys cannot use CloudFormation or IAM | Your keys can deploy stacks |
| Role | Existing (`--role-arn`) | Existing (`exec_role_arn`), else the stack creates one |
| Remove with | `deploy.py --destroy` | `cdk destroy` |

**Only one deployment may be live at a time.** Each has its own public URL and password, and both write the same
run records.

To switch from the direct script to CDK:

1. Deploy with CDK under a different function name.
2. Check it: open `AppUrl`, sign in, run one backtest, and run `deploy.py --check --function-name <FunctionName>`.
3. Run `deploy.py --destroy --function-name <UI function>`.
4. Give users the new URL.

## Access

| The function's role needs | On | Without it |
|---|---|---|
| `lambda:InvokeFunction` | The backtest Lambda | No backtests (required) |
| `s3:GetObject`, `s3:PutObject` | `<prefix>/interface2-runs/*` | No backtests (required) |
| `s3:GetObject` | `<prefix>/backtest-results/*` | Saved analyses do not open |
| `s3:DeleteObject` | `<prefix>/interface2-runs/*` | Expired run records stay in S3 |
| `s3:ListBucket` | Those two folders | No Scoreboard, no clean-up of run records |
| `lambda:InvokeFunction` | The UI function itself | Each run is done inside its own request |

| Deployer | Needs |
|---|---|
| Direct script | `iam:PassRole` on the role. On the UI function: `lambda:GetFunctionConfiguration`, `CreateFunction`, `UpdateFunctionCode`, `UpdateFunctionConfiguration`, `CreateFunctionUrlConfig`, `UpdateFunctionUrlConfig`, `AddPermission`, `InvokeFunction`, `DeleteFunction` |
| CDK | A bootstrapped account and the right to deploy CloudFormation stacks. CloudFormation's role needs the Lambda actions above and `iam:PassRole`, plus IAM role creation when `exec_role_arn` is not given |

In the class account (checked on 3 December 2026) neither path can finish yet: the student keys cannot create the
function URL or use CloudFormation, and the class Lambda role cannot invoke the backtest Lambda or list the bucket.
[docs/AWS_ACCESS_REQUEST.md](docs/AWS_ACCESS_REQUEST.md) has the exact additions for an admin.

## Cost

| Item | Price | At 5,000 page requests and 200 backtests a month |
|---|---|---|
| UI Lambda (512 MB) | $0.0000167 per GB-second, $0.20 per million requests | About $0.03 |
| Function URL | No charge | $0 |
| Run records and logs | $0.023 per GB-month, $0.50 per GB of logs | Under $0.02 |

Under $1 a month, and close to $0 inside Lambda's free tier. The backtest Lambda's cost is separate.

## Notes

- Nothing is deployed. Two trials in the class account were removed again; the rest is tested with fake AWS
  clients and `cdk synth`.
- A redeploy without the password keeps the login. Anyone who can read the function's configuration in AWS can
  read the password. It keeps the public out.
- `--destroy` leaves the log group `/aws/lambda/<function name>`.
