# Factor Lake New Member Onboarding Guide

For a new contributor: get access, set up your computer, then learn how the team works, in that order.

## 1. Get access

Ask the professor to add you to these, and confirm you can open each one before you start work:

1. [Factor-Lake GitHub Repo](https://github.com/cornell-sysen-5900/Factor-Lake)
2. [Quant Finance Project Trello](https://trello.com/b/fFJ81SzB/quantfinanceproj)
3. [Slack Workspace](https://join.slack.com/t/sysen5900/shared_invite/zt-3wraoys1t-yQUj9Hwn7pLrFMISAqG1KQ)
4. AWS keys for the class account, from the professor or a team admin. They are shared privately, never in a
   channel or in git.

## 2. Set up your computer

1. Follow the README's [Quick Start](https://github.com/cornell-sysen-5900/Factor-Lake#quick-start-local):
   install uv, clone the repo, install the dependencies and run the unit tests (they need no keys).
2. Copy `.env.example` to `.env` and fill in the AWS keys and the backtest Lambda's name. `.env` is in
   `.gitignore`; never commit it.
3. Run the app (`uv run streamlit run app/streamlit_app.py`). Confirm the sidebar names the backtest Lambda,
   then run one analysis. Without `FACTOR_LAKE_BACKTEST_LAMBDA`, Run Portfolio Analysis is disabled.

The app holds no market data: it sends the inputs to the Lambda, which reads the WRDS data in S3. To try
engine changes without touching the live function,
[deploy a dev function](AWS_LAMBDA_BACKTESTS.md#deploy-a-dev-function).

## 3. Read these first

1. [Architecture](ARCHITECTURE.md): how the app, the backtest Lambda and S3 connect.
2. [Contributing](CONTRIBUTING.md): the branch-and-commit workflow.
3. [Factor Lake User Guide](FACTOR_LAKE_USER_GUIDE.md): what the app does.
4. [Documentation Contributor Guide](DOCS_CONTRIBUTOR_GUIDE.md): how to add or edit docs.

Read these when you need them:

- [Deployment](DEPLOYMENT.md) and the [Streamlit Admin Guide](STREAMLIT_ADMIN_GUIDE.md): publishing and running
  the production app.
- [AWS S3 Data Source](AWS_S3_DATA.md) and [Backtests in AWS Lambda](AWS_LAMBDA_BACKTESTS.md): the data, the
  keys and the Lambda.
- [WRDS Data Update Guide](https://github.com/cornell-sysen-5900/Factor-Lake/blob/main/pipeline/DATA_UPDATE_GUIDE.md):
  the only way to change the data.
- [Supabase (Legacy)](SUPABASE_LEGACY.md): the old data source, kept only as a fallback in the code.

## 4. Know the tools

| Tool | What it is for |
|---|---|
| [Factor Lake Streamlit App](https://cornellfactorlake.streamlit.app/) | The live app; hosted on Streamlit Cloud |
| AWS S3 and AWS Lambda | S3 holds the WRDS data and the saved results; Lambda runs every backtest |
| GitHub Actions | Tests, the Lambda deploy, the weekly results clean-up and the docs site |
| Trello | Planning and task tracking. Project links are in its Reference list |
| Slack | Questions and coordination |
| [ScrumPoker](https://www.scrumpoker-online.org/en/) | Estimating stories in sprint planning |

## 5. Follow the team workflow

1. Find your story on the Trello board and clarify it before you start.
2. Estimate it with ScrumPoker in the team meeting.
3. Move the card to `Doing` when you start.
4. Open a pull request when your branch is ready, watch its checks, and move the card to
   `Awaiting PR Approval`.
5. After the merge, the card is ready for demo in the professor meeting.

A merge to `main` deploys itself. If yours changed code the Lambda runs, check that the **Deploy Backtest
Lambda** workflow is green afterwards; see [Deployment](DEPLOYMENT.md#what-a-merge-to-main-does).

In Slack, post blockers early, ask before you edit code or data you are unsure about, and keep discussions in
the semester channel so the whole team sees them.
