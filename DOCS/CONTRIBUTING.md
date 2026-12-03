## How to contribute to Factor Lake

Use this workflow whenever you make a change in the [Factor-Lake GitHub Repo](https://github.com/cornell-sysen-5900/Factor-Lake).

### Step 1: Clone the repository

```bash
git clone https://github.com/cornell-sysen-5900/Factor-Lake.git
```

### Step 2: Move into the project folder

```bash
cd Factor-Lake
```

### Step 3: Check your branch state

```bash
git status
```

### Step 4: Create a feature branch

```bash
git checkout -b <new-branch>
```

### Step 5: Confirm the branch changed

```bash
git branch
```

The active branch will have an asterisk.

### Step 6: Edit the files you need

Once per clone, install the commit hook. It fixes PEP 8 errors in the files you commit (see "Code Style" in the README):

```bash
uv run pre-commit install --allow-missing-config
```

Use VS Code or your preferred editor to make the change. Before committing, check the code style (PEP 8) and run the tests; CI runs both on every pull request:

```bash
uv run ruff check --fix .
uv run pytest
```

`ruff check --fix` fixes whitespace and import order itself and lists anything left to fix by hand, such as lines over 120 characters. See "Code Style" in the README.

### Step 7: Stage the files

```bash
git add <filename>
```

### Step 8: Commit the change

```bash
git commit -m "Describe the change clearly"
```

If the commit hook fixed something, the commit stops with "files were modified by this hook": review the fixes, run `git add` on them and commit again. If it lists a problem it cannot fix (such as a line over 120 characters), fix it by hand, `git add` and commit again.

### Step 9: Push the branch

```bash
git push origin <new-branch>
```

### Step 10: Open a pull request

1. Go to the [Factor-Lake GitHub Repo](https://github.com/cornell-sysen-5900/Factor-Lake).
2. Open the branch comparison view.
3. Create a pull request into `main`.
4. Describe what changed and how you tested it.

### Diagram System Breakdown

The three diagrams show today's setup: new analyses use WRDS data only, the data is in AWS S3 and backtests run in AWS Lambda. [Architecture](ARCHITECTURE.md) has the full picture. Each diagram is a [Mermaid](https://mermaid.js.org/) block in this page (`DOCS/CONTRIBUTING.md`): to change a diagram, edit its text.

<details markdown="1">
<summary>Portfolio Use Case Diagram</summary>

```mermaid
flowchart LR
    pm["Portfolio<br/>manager"]:::actor
    admin["Admin"]:::actor
    dev["Developer"]:::actor

    subgraph app["Factor-Lake app"]
        direction TB
        u1(["Set up an analysis: factors,<br/>filters, rebalancing"])
        u2(["Check the calculation preview"])
        u3(["Run a WRDS backtest"])
        u4(["Review results, holdings<br/>and the cohort comparison"])
        u8(["Preview WRDS sample rows"])
        u5(["Open or share a saved analysis"])
        u6(["Compare 2 to 4 analyses"])
        u7(["Rank analyses on the Scoreboard"])
    end

    subgraph ops["Operations"]
        direction TB
        o2(["Turn the WRDS preview on or off"])
        o1(["Refresh the WRDS data: run<br/>the pipeline, upload to S3"])
        o3(["Manage secrets and access"])
        o4(["Check the weekly clean-up<br/>of old saved analyses"])
    end

    subgraph repo["Repository"]
        direction TB
        g1(["Change code and docs<br/>in a pull request"])
        g2(["Merge to main to redeploy<br/>the app, Lambda and docs"])
    end

    lambda["AWS Lambda<br/>runs backtests"]
    s3[("AWS S3<br/>WRDS data,<br/>saved analyses")]
    gha["GitHub Actions<br/>tests, deploys,<br/>clean-up"]

    pm --- u1 & u2 & u3 & u4 & u8 & u5 & u6 & u7
    admin --- o2 & o1 & o3 & o4
    dev --- g1 & g2

    u3 & u4 & u8 -.-> lambda
    u5 & u6 & u7 -.-> s3
    o2 -.-> lambda
    o1 -.-> s3
    o4 -.-> gha
    g1 & g2 -.-> gha

    classDef actor stroke-width:3px,font-weight:bold
```

<sub><i>This diagram shows who uses Factor-Lake and for what. A portfolio manager sets up, runs, reviews and compares analyses in the app; there is no data to load first. An admin keeps the data, the secrets and the WRDS preview in order. A developer changes the code and docs through pull requests. The dotted arrows show what each task relies on: AWS Lambda runs the backtests and serves the preview rows, AWS S3 holds the WRDS data and every saved analysis, and GitHub Actions runs the tests, the deploys and the weekly clean-up.</i></sub>

</details>

<details markdown="1">
<summary>Class Diagram</summary>

```mermaid
%%{init: {"themeVariables": {"lineColor": "currentColor"}}}%%
%% The line above draws the diamonds and arrowheads in the page's text color, so they show in dark mode too
classDiagram
    direction TB

    namespace `Streamlit app` {
        class streamlit_app {
            <<module>>
            +main()
        }
        class streamlit_utils {
            <<module>>
            +run_wrds_backtest_logic()
            +run_cohort()
            +run_wrds_ranked()
            +load_wrds_holdings()
            +open_saved_analysis()
            +list_all_saved_analyses()
            +list_scored_analyses()
        }
        class BacktestLambdaClient {
            +function_name
            +run(job)
            +preview(request)
        }
        class saved_analyses {
            <<module>>
            +list_saved_analyses()
            +list_scored_analyses()
            +load_saved_analysis()
        }
    }

    class wrds_jobs {
        <<module>>
        +build_wrds_job()
        +validate_wrds_job()
        +engine_arguments()
        +wrds_code_version()
    }
    class S3DataManager {
        +bucket
        +prefix
        +client
        +object_key(filename)
        +read_bytes(filename)
        +read_parquet(filename)
    }

    namespace `AWS Lambda` {
        class backtest_handler {
            <<module>>
            +handler(event, context)
        }
        class BacktestService {
            +manager
            +code_version
            +handle_event(event)
            +run(job)
        }
        class WrdsBacktestService {
            +runner
            +code_version
            +run(job)
        }
        class WrdsPreviewService {
            +preview(request)
        }
        class WrdsBacktestRunner {
            +data_dir
            +data_version()
            +data()
            +dollar_volume()
            +run(job)
        }
        class WrdsData {
            <<dataclass>>
            +panel
            +months
            +permnos
            +returns
            +delisted
            +market
            +dollar_volume
            +build()$
            +month_date(month)
        }
        class wrds_engine {
            <<module>>
            +run_wrds_backtest()
            +rank_stocks()
            +select_positions()
            +eligible_universe()
        }
    }

    streamlit_app ..> streamlit_utils : calls
    streamlit_utils ..> BacktestLambdaClient : sends jobs
    streamlit_utils ..> saved_analyses : opens, lists
    streamlit_utils ..> wrds_jobs : builds jobs
    saved_analyses ..> S3DataManager : reads results
    BacktestLambdaClient ..> backtest_handler : invokes
    backtest_handler ..> BacktestService : one per container
    BacktestService *-- WrdsBacktestService : WRDS jobs
    BacktestService *-- WrdsPreviewService : previews
    BacktestService o-- S3DataManager
    WrdsBacktestService *-- WrdsBacktestRunner
    WrdsBacktestService ..> wrds_jobs : validates
    WrdsBacktestRunner o-- WrdsData : loads from S3
    WrdsBacktestRunner ..> wrds_engine : runs
    wrds_engine ..> WrdsData : reads
```

<sub><i>This diagram shows the classes and modules on the path of a WRDS backtest, grouped by where they run. Boxes marked «module» are Python files of functions (`app/`, `src/` and `aws_lambda/`); the others are classes in `src/`. In the app, `streamlit_utils` builds a job and `BacktestLambdaClient` sends it to the Lambda. There, `BacktestService` passes WRDS jobs to `WrdsBacktestService`, which returns a saved result or has `WrdsBacktestRunner` load `WrdsData` from S3 and run `wrds_engine`. Saved analyses are read back from S3 through `saved_analyses`. Only the main members are listed; the [API Reference](reference/SUMMARY.md) has them all. The Legacy code (`SupabaseManager`, `Portfolio`, `backtest_engine`) is left out.</i></sub>

</details>

<details markdown="1">
<summary>Deployment Diagram</summary>

```mermaid
flowchart TB
    user([User]) -- "1. opens the app" --> ui["Browser<br/>Streamlit UI"]
    ui -- "2. inputs" --> app["Streamlit Community Cloud<br/>app/streamlit_app.py"]
    app -- "3. backtest job" --> lambda["AWS Lambda<br/>aws_lambda/ handler, src/ engines"]
    lambda -- "4. reads the WRDS data,<br/>saves the result" --> s3[("AWS S3<br/>factor-lake-data/")]
    app -- "5. opens saved analyses" --> s3
    dev([Developer]) -- "6. branches and pull requests" --> gh["GitHub<br/>repo and Actions"]
    gh -. "7. a merge to main redeploys" .-> app
    gh -. "8. Deploy Backtest Lambda" .-> lambda
    gh -. "9. publishes" .-> docs["Docs site<br/>GitHub Pages"]
```

<sub><i>This deployment diagram shows the present setup. The browser talks to the Streamlit app on Streamlit Community Cloud. The app holds no market data: it sends each backtest's inputs to AWS Lambda, which reads the WRDS data in AWS S3 and saves the result there, and it opens saved analyses straight from S3. A merge to main on GitHub redeploys the app, and GitHub Actions redeploys the Lambda and publishes the docs.</i></sub>

</details>

### SecDevOps Approach
#### General Approach
The Factor Lake team has agreed to take a SecDevOps approach to our project's development and all contributors are expected to do the same. SecDevOps is a software development approach that prioritizes security.[^1] All contributors must abide by Factor Lake's Secure Coding Standard.

#### Static Analysis Using Bandit

Static analysis techniques are used to evaluate a source code's formatting consistency, adherence to coding standards, documentation conventions, and security vulnerabilities **without** executing it. Per Snyk.io, "static code analysis will enable us to detect code bugs or vulnerabilities that other testing methods and tools, such as manual code reviews and compilers, frequently miss." [^2] 

Static Application Security Testing (SAST) is a subset of static analysis testing that our team has decided to focus on. SAST prioritizes the detection of security vulnerabilities as opposed to things like code style deviations and optimization issues. SAST tools are "designed specifically to find security issues with high accuracy, striving for low false positive and false negative rates, and providing detailed information about root causes and remedies of spotted vulnerabilities."[^3] 

The first tool we've decided to use for SAST is [Bandit](https://bandit.readthedocs.io/en/latest/). Per their documentation, "Bandit is a tool designed to find common security issues in Python code. To do this, Bandit processes each file, builds an Abstract Syntax Tree (AST) from it, and runs appropriate plugins against the AST nodes. Once Bandit has finished scanning all the files, it generates a report."[^4]

The second tool we've decided to use for SAST is Safety CLI. Per their documentation, "Safety CLI is a Python dependency vulnerability scanner designed to enhance software supply chain security and enable the secure use of Python packages."[^5] The project's dependencies are managed in `pyproject.toml` and pinned via `uv.lock`.

[^1]: https://www.pluralsight.com/blog/software-development/secdevops#:~:text=with%20Pluralsight%20Flow-,What%20is%20SecDevOps?,vulnerabilities%20they%20missed%20earlier%20on
[^2]: https://snyk.io/learn/open-source-static-code-analysis/
[^3]: https://snyk.io/learn/open-source-static-code-analysis/
[^4]: https://bandit.readthedocs.io/en/latest/index.html
[^5]: https://safetycli.com
