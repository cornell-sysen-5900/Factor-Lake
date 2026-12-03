# Factor Lake New Member Onboarding Guide

This guide walks a new contributor through access, setup, and day-to-day workflow in the order they should do it.

## 1. Confirm access to required tools

Before you start, the professor must add you to the required workspaces:

1. [Factor-Lake GitHub Repo](https://github.com/cornell-sysen-5900/Factor-Lake)
2. [Quant Finance Project Trello](https://trello.com/b/fFJ81SzB/quantfinanceproj)
3. [Slack Workspace](https://join.slack.com/t/sysen5900/shared_invite/zt-3wraoys1t-yQUj9Hwn7pLrFMISAqG1KQ)
4. AWS keys for the class account. Ask the professor or a team admin; they are shared privately, never in a channel or in git.

Do not start work until all four are available.

After access is granted, confirm you can open each tool and read team channels/boards.

## 2. Read the setup docs in order

Use these docs as your first local setup path:

1. Read [Architecture](ARCHITECTURE.md) to see how the app, the backtest Lambda and S3 connect.
2. Read [Documentation Contributor Guide](DOCS_CONTRIBUTOR_GUIDE.md).
3. Read [Contributing](CONTRIBUTING.md).
4. Read [Deployment](DEPLOYMENT.md) if you need to publish or verify the app.
5. Read [Factor Lake User Guide](FACTOR_LAKE_USER_GUIDE.md) to understand the app workflow.

## 3. Set up your local repository

1. Clone the [Factor-Lake GitHub Repo](https://github.com/cornell-sysen-5900/Factor-Lake).
2. Create a branch before making changes.
3. Install the project dependencies: `uv sync --group dev`.
4. Create a file named `.env` in the repo root with the AWS keys and the backtest Lambda's name. It is in `.gitignore`; never commit it.

    ```env
    AWS_ACCESS_KEY_ID="your-access-key-id"
    AWS_SECRET_ACCESS_KEY="your-secret-access-key"
    AWS_DEFAULT_REGION="us-east-1"
    FACTOR_LAKE_BACKTEST_LAMBDA="the-backtest-function-name"
    ```

5. Run the tests (`uv run pytest`; the unit tests need no keys) and the app (`uv run streamlit run app/streamlit_app.py`).
6. Confirm the sidebar names the backtest Lambda, then run one analysis. Without `FACTOR_LAKE_BACKTEST_LAMBDA`, Run Portfolio Analysis is disabled.

The app holds no market data: it sends the inputs to the Lambda, which reads the WRDS data in S3. To try engine changes without touching the live function, [deploy a dev function](AWS_LAMBDA_BACKTESTS.md#deploy-a-dev-function).

If you need the exact branch-and-commit workflow, follow [Contributing](CONTRIBUTING.md).

## 4. Understand the main tools

| Tool | What it is for | What to do first |
|---|---|---|
| [GitHub Repo](https://github.com/cornell-sysen-5900/Factor-Lake) | Source code and docs | Clone it, create a branch, and read the docs before editing code |
| [Factor Lake Streamlit App](https://cornellfactorlake.streamlit.app/) | Live portfolio analysis app | Open it, run an analysis, and verify the results |
| AWS S3 | The WRDS data and the saved results | Read [AWS S3 Data Source](AWS_S3_DATA.md); change data only through the [WRDS Data Update Guide](https://github.com/cornell-sysen-5900/Factor-Lake/blob/main/pipeline/DATA_UPDATE_GUIDE.md) |
| AWS Lambda | Runs every backtest | Read [Backtests in AWS Lambda](AWS_LAMBDA_BACKTESTS.md) |
| GitHub Actions | Tests, the Lambda deploy, the weekly results clean-up and the docs site | Watch the checks on your pull request |
| [Trello board](https://trello.com/b/fFJ81SzB/quantfinanceproj) | Planning and task tracking | Check the Reference list and move cards as work changes |
| [Slack Workspace](https://join.slack.com/t/sysen5900/shared_invite/zt-3wraoys1t-yQUj9Hwn7pLrFMISAqG1KQ) | Team communication | Ask questions there instead of guessing |
| [ScrumPoker](https://www.scrumpoker-online.org/en/) | Estimation tool | Use it during sprint planning to estimate effort |
| [Streamlit Cloud](https://share.streamlit.io/) | App hosting | Use it to deploy and verify the Streamlit app |

## 5. Learn the project workflow

1. Check the [Trello board](https://trello.com/b/fFJ81SzB/quantfinanceproj) for the story you will work on.
2. Clarify the story before starting implementation.
3. Estimate the story with [ScrumPoker](https://www.scrumpoker-online.org/en/) during the team meeting.
4. Move the card to `Doing` when you start.
5. Open a pull request when your branch is ready.
6. Move the card to `Awaiting PR Approval` while it is under review.
7. After merge, the card becomes ready for demo in the professor meeting.

A merge to `main` deploys itself: Streamlit Cloud redeploys the app, and if the merge changed `src/`, `aws_lambda/`, the deploy script or `uv.lock`, the **Deploy Backtest Lambda** workflow runs the tests, redeploys the Lambda and checks it. Check that workflow is green after your merge; a red run means the Lambda may be behind `main`. See [Deployment](DEPLOYMENT.md).

## 6. Use Slack correctly

1. Use the semester [Slack Workspace](https://join.slack.com/t/sysen5900/shared_invite/zt-3wraoys1t-yQUj9Hwn7pLrFMISAqG1KQ) for questions and coordination.
2. Post blockers early.
3. Ask for clarification before editing code or data.
4. Keep discussions in the semester channel so the whole team stays aligned.

## 7. Know where each deeper guide lives

1. [Documentation Contributor Guide](DOCS_CONTRIBUTOR_GUIDE.md) explains how to add or edit docs.
2. [Contributing](CONTRIBUTING.md) explains the branch-and-commit workflow.
3. [Deployment](DEPLOYMENT.md) explains how to publish the app.
4. [AWS S3 Data Source](AWS_S3_DATA.md) and [Backtests in AWS Lambda](AWS_LAMBDA_BACKTESTS.md) explain the data, the keys and the Lambda.
5. [Streamlit Admin Guide](STREAMLIT_ADMIN_GUIDE.md) explains production app operations.

Supabase is only a Legacy fallback in the code; see [Supabase (Legacy)](SUPABASE_LEGACY.md) if you need it.

## 8. Your first-week checklist

1. Confirm you can access all required tools.
2. Read the setup docs.
3. Clone the repo and open the app locally.
4. Check the Trello Reference list for project links.
5. Ask one question in Slack if anything is unclear.

## 9. Quick reference

| Need | Go here |
|---|---|
| Clone and branch correctly | [Contributing](CONTRIBUTING.md) |
| Add or edit docs | [Documentation Contributor Guide](DOCS_CONTRIBUTOR_GUIDE.md) |
| See how the parts connect | [Architecture](ARCHITECTURE.md) |
| Set up AWS keys and the Lambda name | [AWS S3 Data Source](AWS_S3_DATA.md), [Backtests in AWS Lambda](AWS_LAMBDA_BACKTESTS.md) |
| Deploy or verify the app | [Deployment](DEPLOYMENT.md) |
| Understand the app workflow | [Factor Lake User Guide](FACTOR_LAKE_USER_GUIDE.md) |
| Ask questions | [Slack Workspace](https://join.slack.com/t/sysen5900/shared_invite/zt-3wraoys1t-yQUj9Hwn7pLrFMISAqG1KQ) |

## 10. Final rule

If something is already documented, follow the doc instead of improvising. If something is not clear, ask in [Slack](https://join.slack.com/t/sysen5900/shared_invite/zt-3wraoys1t-yQUj9Hwn7pLrFMISAqG1KQ) and update the relevant guide later if the missing step should be documented.
