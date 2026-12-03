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

The deployment diagram shows today's setup: WRDS data in AWS S3 and backtests in AWS Lambda. The use case and class diagrams were drawn before that move; where they show Supabase, it is now only the Legacy fallback. [Architecture](ARCHITECTURE.md) has the full picture.

<details markdown="1">
<summary>Portfolio Use Case Diagram</summary>

  ![Portfolio Use Case Diagram](./GoogleColabDiagrams/UseCaseDiagram.png)
  <sub><i>This diagram explains how the portfolio manager and developer interact with the current Streamlit product. It focuses on the real UI flow in the repository today: configure inputs, load Supabase data, run the backtest, review results, and maintain the code, docs, and test workflow through GitHub.</i></sub>
  


</details>

<details markdown="1">
<summary>Class Diagram</summary>

  ![Class Diagram](./GoogleColabDiagrams/ClassDiagram.png)
  <sub><i>This diagram maps the active module and class relationships in the current codebase. It shows how the Streamlit UI, session-state helpers, Supabase ingestion, backtest engine, benchmark data, performance metrics, visualizations, and the remaining core classes work together during analysis.</i></sub>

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
