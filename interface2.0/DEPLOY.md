# Deploying Interface 2.0

In AWS, Interface 2.0 is one Lambda function behind a public function URL. Run records are JSON files in the data
bucket under `<prefix>/interface2-runs/` and are deleted after 24 hours. There is no API Gateway and no DynamoDB
table. The function's role can be an existing one.

**Nothing has been deployed yet.** Both paths are tested with fake AWS clients and `cdk synth` only.

## 1. Two paths, one result

Both create the same function from one description, `infra/ui_lambda.py`.

| | Direct script | CDK |
|---|---|---|
| Tool | `infra/direct/deploy.py` (boto3) | `infra/cdk/` (CloudFormation) |
| Use it when | Your keys cannot use CloudFormation or IAM | Your keys can deploy CloudFormation stacks |
| Role | Existing, `--role-arn` | Existing with `-c exec_role_arn=...`, else the stack creates one |
| Remove with | `deploy.py --destroy` | `cdk destroy` |

**Only one deployment may be live at a time.** Each has its own public URL and password, and both write run
records to the same folder. During a switch (section 4) the two overlap only while you check the new one.

## 2. Before either path

1. Build the bundle: `./scripts/build_lambda.sh` (about 12 MB, no Docker).
2. Put the login password, at least 12 characters, in your shell. Never put it on a command line or in a file.

   ```bash
   read -rs FACTOR_LAKE_APP_PASSWORD && export FACTOR_LAKE_APP_PASSWORD
   ```

The URL is public, so both paths refuse to deploy without a password unless you ask for that (`--no-login`, or
`-c no_login=true`). The password keeps the public out. Anyone who can read the function's configuration in AWS
can read it.

## 3. The two paths

**Direct script.** Run it with `--dry-run` first; it then changes nothing.

```bash
cd interface2.0
python infra/direct/deploy.py --role-arn arn:aws:iam::<account>:role/<role> \
  --backtest-lambda <backtest Lambda> --bucket <data bucket> --function-name <UI function name>
```

It creates or updates the function (only one it created), adds the URL, prints `URL: https://...`, reports what
the role may do (`MISSING` marks a required permission), and fetches `/health` through the URL. Exit code 1 means
a required permission is missing or the URL did not answer. A later deploy without the password in your shell
keeps the one the function has.

| Command | What it does |
|---|---|
| `--check` | Repeats the role report on the deployed function |
| `--destroy` | Removes the URL, its two permissions and the function. Nothing else |
| `--print-role-policy` | Prints the policy the role needs, for an AWS admin |
| `--purge-runs expired` or `all` | Deletes run records in S3. Use `all` after `--destroy` |

**CDK.** `cdk bootstrap` is needed once per account and region; ask before running it in a shared account.

```bash
cd interface2.0/infra/cdk && pip install -r requirements.txt
cdk deploy -c backtest_lambda_name=<backtest Lambda> -c data_bucket=<data bucket> -c exec_role_arn=<role ARN> \
  --parameters AppPassword="$FACTOR_LAKE_APP_PASSWORD"
```

Run `cdk diff` with the same `-c` values first. The outputs are `AppUrl` and `FunctionName`. `AppPassword` is a
hidden stack parameter that later deploys keep. Other context: `function_name` (default `<stack name>-web`),
`data_prefix`, `preview_approved`, and `reserved_concurrency` (default 5; 0 means no reservation). Check the result
with `python ../direct/deploy.py --check --function-name <FunctionName>`.

## 4. Switch from the direct script to CDK

1. **Deploy with CDK** under a different function name. The direct deployment keeps running.
2. **Check it:** open `AppUrl`, sign in, run one backtest, and run `deploy.py --check`.
3. **Remove the direct deployment:** `python infra/direct/deploy.py --destroy --function-name <UI function name>`.
4. **Tell users the new URL.** A function URL belongs to its function, so the address changes.

Run records are shared, so nothing has to be moved.

## 5. Access each path needs

**The function's role (both paths).** Trusted by `lambda.amazonaws.com`, with CloudWatch logs
(`AWSLambdaBasicExecutionRole`) and the access below. It needs no access to the market data.

| Access | On | Without it |
|---|---|---|
| `lambda:InvokeFunction` | The backtest Lambda | No backtest runs (required) |
| `s3:GetObject`, `s3:PutObject` | `<prefix>/interface2-runs/*` | No backtest runs (required) |
| `s3:GetObject` | `<prefix>/backtest-results/*` | Saved analyses do not open |
| `s3:DeleteObject` | `<prefix>/interface2-runs/*` | Expired run records stay in S3 |
| `s3:ListBucket` | Those two folders | No Scoreboard, and no clean-up of old run records |
| `lambda:InvokeFunction` | The UI function itself | Each run is done inside its own request |

**Direct script, the deployer's keys.**

- Deploy: `iam:PassRole` on the role, and `lambda:GetFunctionConfiguration`, `CreateFunction`,
  `UpdateFunctionCode`, `UpdateFunctionConfiguration`, `CreateFunctionUrlConfig`, `UpdateFunctionUrlConfig`,
  `AddPermission` and `InvokeFunction` on the UI function.
- Destroy: `lambda:DeleteFunction`.
- Optional: `lambda:PutFunctionConcurrency` (`--reserved-concurrency`); `s3:ListBucket` and `s3:DeleteObject` on
  the run records (`--purge-runs`).
- Not needed: IAM changes, CloudFormation, API Gateway, DynamoDB.

**CDK, the deployer's keys.** A bootstrapped account and region, and permission to deploy CloudFormation stacks
there. The role CloudFormation runs as needs the Lambda actions above and `iam:PassRole` on `exec_role_arn`.
Without `exec_role_arn` it must also create and delete an IAM role.

**Class account, checked with the student keys on 3 December 2026.**

- `Sysen5900Student` is explicitly denied CloudFormation, so the CDK path needs other keys.
- Not known until the first deploy: whether those keys may create a function URL, and what
  `Sysen5900LambdaExecRole` allows (its policy cannot be read with those keys). The script stops with the AWS
  error in the first case; its role report answers the second.

## 6. Cost

Under $1 a month at class usage, and close to $0 inside Lambda's free tier.

| Item | Price | At 5,000 page requests and 200 backtests a month |
|---|---|---|
| UI Lambda (512 MB) | $0.0000167 per GB-second, $0.20 per million requests | About $0.03 |
| Function URL | No charge | $0 |
| Run records in S3, logs | $0.023 per GB-month; $0.50 per GB of logs | Under $0.02 |

The backtest Lambda's cost is separate and unchanged. A reservation (`--reserved-concurrency`, or the CDK default
of 5) caps how many requests run at once, so it also caps what unwanted traffic to the public URL can cost.

## 7. Limits

- **Settings can reset between requests.** Sidebar settings and selected factors live in the memory of one Lambda
  container. When AWS answers from another container, the page shows the defaults again. Runs and results are
  not affected.
- **`--destroy` leaves the log group** `/aws/lambda/<function name>`, which AWS creates on the first request.
