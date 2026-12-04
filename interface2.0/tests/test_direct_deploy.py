"""
The direct deploy script (infra/direct/deploy.py), against fake AWS clients.

It must create the same function as the CDK stack, make no IAM call, change only a
function it created, and remove exactly what it created.
"""

import io
import sys
import zipfile
from pathlib import Path

import pytest
from fake_aws import FakeClientError, FakeLambda, FakeS3

from fl_web.run_store import DEFAULT_TTL_SECONDS, S3RunStore

INFRA_DIR = Path(__file__).resolve().parent.parent / "infra"
for path in (INFRA_DIR, INFRA_DIR / "direct", INFRA_DIR / "cdk"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import deploy  # noqa: E402
import ui_lambda  # noqa: E402

ROLE = "arn:aws:iam::000000000000:role/ExistingLambdaRole"
NAME = "test-interface2"
BASE = ["--role-arn", ROLE, "--backtest-lambda", "existing-backtest", "--bucket", "data-bucket",
        "--function-name", NAME]
URL_PARTS = ["create_function_url_config", "add_permission", "add_permission"]
PASSWORD = "correct horse battery staple"


@pytest.fixture
def bundle(tmp_path):
    """A small stand-in for the folder scripts/build_lambda.sh makes."""
    for name in deploy.REQUIRED_IN_BUNDLE:
        target = tmp_path / "build" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"# {name}\n")
    (tmp_path / "build" / "fl_web" / "__pycache__").mkdir()
    (tmp_path / "build" / "fl_web" / "__pycache__" / "main.cpython-312.pyc").write_bytes(b"\x00")
    return tmp_path / "build"


class Session:
    """Runs the script's command line against fake clients and keeps what it printed."""

    def __init__(self, bundle, lam=None, s3=None):
        self.bundle = bundle
        self.lam = lam or FakeLambda()
        self.s3 = s3 or FakeS3()
        self.services = []
        self.lines = []
        self.health_calls = []
        # The deployer's shell. No FACTOR_LAKE_APP_PASSWORD in it: the login is off by default
        self.environ = {}

    def client(self, service):
        self.services.append(service)
        return {"lambda": self.lam, "s3": self.s3}[service]

    def health(self, url):
        self.health_calls.append(url)
        (function,) = [f for name, f in self.lam.functions.items()
                       if self.lam.urls.get(name, {}).get("FunctionUrl") == url]
        login = bool(function["Environment"]["Variables"].get(ui_lambda.PASSWORD_ENV))
        return {"status": "ok", "app": "Factor-Lake Interface 2.0", "run_store": "s3", "login": login}

    def run(self, *argv):
        args = deploy.parse_args([*argv, "--build-dir", str(self.bundle)])
        return deploy.run(args, self.client, log=self.lines.append, sleep=lambda seconds: None, health=self.health,
                          environ=self.environ)

    @property
    def output(self):
        return "\n".join(self.lines)


@pytest.fixture
def session(bundle):
    return Session(bundle)


# ---- Deploy ----------------------------------------------------------------------------


def test_the_first_deploy_creates_the_function_its_url_and_both_permissions(session):
    assert session.run(*BASE) == 0
    lam = session.lam

    assert lam.writes() == ["create_function", *URL_PARTS]
    function = lam.functions[NAME]
    assert function["Role"] == ROLE
    assert function["Environment"]["Variables"] == ui_lambda.environment("existing-backtest", "data-bucket")
    assert lam.urls[NAME]["AuthType"] == "NONE"
    assert lam.permissions[NAME] == {
        "FunctionURLAllowPublicAccess": {"Action": "lambda:InvokeFunctionUrl", "Principal": "*",
                                         "FunctionUrlAuthType": "NONE"},
        "FunctionURLAllowInvokeAction": {"Action": "lambda:InvokeFunction", "Principal": "*",
                                         "InvokedViaFunctionUrl": True},
    }
    assert f"URL: {lam.urls[NAME]['FunctionUrl']}" in session.lines
    assert session.health_calls == [lam.urls[NAME]["FunctionUrl"]]


def test_the_deploy_makes_no_iam_call_and_uses_only_the_lambda_api(session):
    session.run(*BASE)
    assert set(session.services) == {"lambda"}
    source = (INFRA_DIR / "direct" / "deploy.py").read_text()
    assert 'client("iam")' not in source and "create_role" not in source and "put_role_policy" not in source


def test_the_function_is_the_one_the_cdk_stack_creates(session):
    aws_cdk = pytest.importorskip("aws_cdk")
    assertions = pytest.importorskip("aws_cdk.assertions")
    from stack import FactorLakeInterface2Stack

    session.run(*BASE)
    direct = session.lam.functions[NAME]

    app = aws_cdk.App(context={"backtest_lambda_name": "existing-backtest", "data_bucket": "data-bucket",
                               "exec_role_arn": ROLE, "function_name": NAME, "reserved_concurrency": 0})
    template = assertions.Template.from_stack(FactorLakeInterface2Stack(app, "SameFunction"))
    (cdk,) = [r["Properties"] for r in template.find_resources("AWS::Lambda::Function").values()]

    for field in ("Role", "Handler", "Runtime", "MemorySize", "Timeout", "Architectures"):
        assert direct[field] == cdk[field], field
    assert direct["Environment"]["Variables"] == cdk["Environment"]["Variables"]
    # The description differs only by the mark the script uses to know its own function
    assert direct["Description"] == f"{cdk['Description']} ({deploy.CREATED_BY})"
    (url,) = [r["Properties"] for r in template.find_resources("AWS::Lambda::Url").values()]
    assert session.lam.urls[NAME]["AuthType"] == url["AuthType"]
    cdk_permissions = sorted(
        (p["Properties"]["Action"], p["Properties"]["Principal"])
        for p in template.find_resources("AWS::Lambda::Permission").values())
    assert sorted((p["Action"], p["Principal"]) for p in session.lam.permissions[NAME].values()) == cdk_permissions


def test_a_second_deploy_updates_and_keeps_the_same_url(session):
    session.run(*BASE)
    url = session.lam.urls[NAME]["FunctionUrl"]
    session.lam.calls.clear()

    assert session.run(*BASE, "--preview-approved") == 0
    assert session.lam.writes() == ["update_function_code", "update_function_configuration",
                                    "create_function_url_config", "update_function_url_config",
                                    "add_permission", "add_permission"]
    assert len(session.lam.functions) == 1 and session.lam.urls[NAME]["FunctionUrl"] == url
    assert session.lam.functions[NAME]["Environment"]["Variables"]["FACTOR_LAKE_WRDS_PREVIEW_APPROVED"] == "true"
    assert "Updated the function" in session.output


def test_the_deploy_waits_until_the_function_is_ready(bundle):
    session = Session(bundle, lam=FakeLambda(pending_polls=3))
    assert session.run(*BASE) == 0
    operations = session.lam.operations()
    # Nothing is attached to the function while Lambda is still setting it up
    assert operations.index("create_function_url_config") - operations.index("create_function") >= 4


def test_a_function_this_script_did_not_create_is_never_changed(session):
    session.lam.functions[NAME] = {"FunctionName": NAME, "Description": "Somebody else's function"}
    with pytest.raises(deploy.DeployError, match="was not created by this script"):
        session.run(*BASE)
    with pytest.raises(deploy.DeployError, match="was not created by this script"):
        session.run("--destroy", "--function-name", NAME)
    with pytest.raises(deploy.DeployError, match="was not created by this script"):
        session.run(*BASE, "--dry-run")
    assert session.lam.writes() == []
    assert session.lam.functions[NAME]["Description"] == "Somebody else's function"


def test_the_backtest_lambda_cannot_be_the_target(session):
    with pytest.raises(deploy.DeployError, match="backtest Lambda's name"):
        session.run("--role-arn", ROLE, "--backtest-lambda", NAME, "--bucket", "b", "--function-name", NAME)
    assert session.lam.calls == []


@pytest.mark.parametrize("missing", ["--role-arn", "--backtest-lambda", "--bucket"])
def test_a_deploy_needs_the_role_the_backtest_lambda_and_the_bucket(session, missing):
    argv = list(BASE)
    at = argv.index(missing)
    del argv[at:at + 2]
    with pytest.raises(deploy.DeployError, match=missing):
        session.run(*argv)
    assert session.lam.writes() == []


def test_a_dry_run_changes_nothing(session):
    assert session.run(*BASE, "--dry-run") == 0
    assert session.lam.writes() == [] and session.lam.functions == {}
    assert "would create the function" in session.output and "Nothing was changed." in session.output
    # Setting names are shown, never their values
    assert "FACTOR_LAKE_S3_BUCKET" in session.output and "data-bucket" not in session.output
    assert ui_lambda.PASSWORD_ENV not in session.output.split("settings:")[1]

    session.environ = {ui_lambda.PASSWORD_ENV: PASSWORD}
    session.lines.clear()
    assert session.run(*BASE, "--dry-run") == 0
    assert ui_lambda.PASSWORD_ENV in session.output.split("settings:")[1] and PASSWORD not in session.output


def test_reserved_concurrency_is_optional_and_its_refusal_is_a_warning(session):
    session.run(*BASE)
    assert "put_function_concurrency" not in session.lam.operations()

    session.lam.denied.add("put_function_concurrency")
    assert session.run(*BASE, "--reserved-concurrency", "5") == 0
    assert "Warning: Reserved concurrency was not set (AccessDeniedException)" in session.output

    session.lam.denied.clear()
    session.run(*BASE, "--reserved-concurrency", "5")
    assert session.lam.concurrency[NAME] == 5


# ---- Rolling back a first deploy AWS refuses part-way ------------------------------------------


@pytest.mark.parametrize("denied", ["create_function_url_config", "add_permission"])
def test_a_first_deploy_refused_part_way_is_rolled_back_and_names_the_refused_call(session, denied):
    session.lam.functions["other-function"] = {"FunctionName": "other-function", "Description": "not ours"}
    session.lam.denied.add(denied)
    session.environ = {ui_lambda.PASSWORD_ENV: PASSWORD}
    with pytest.raises(deploy.DeployError) as stopped:
        session.run(*BASE)
    message = str(stopped.value)
    assert f"AWS refused {denied}" in message and "AccessDeniedException" in message
    assert "has been removed again; nothing is left behind" in message
    assert list(session.lam.functions) == ["other-function"]
    assert session.lam.urls == {} and session.lam.permissions == {} and session.lam.code == {}
    assert PASSWORD not in message and PASSWORD not in session.output


def test_a_refused_create_function_leaves_nothing_to_roll_back(session):
    session.lam.denied.add("create_function")
    with pytest.raises(Exception, match="AccessDeniedException") as stopped:
        session.run(*BASE)
    assert not isinstance(stopped.value, deploy.DeployError)
    assert session.lam.writes() == ["create_function"] and session.lam.functions == {}
    assert deploy.describe_refusal(stopped.value).startswith("AWS refused create_function: ")


def test_a_function_that_lambda_cannot_set_up_is_rolled_back(session, monkeypatch):
    real = session.lam.get_function_configuration

    def failed(FunctionName):  # noqa: N803
        return {**real(FunctionName=FunctionName), "State": "Failed", "StateReason": "The role cannot be assumed"}
    session.lam.create_function = lambda **kwargs: (
        session.lam.functions.update({kwargs["FunctionName"]: {"Description": kwargs["Description"]}}),
        monkeypatch.setattr(session.lam, "get_function_configuration", failed))
    session.lam.delete_function = lambda FunctionName: (  # noqa: N803
        monkeypatch.setattr(session.lam, "get_function_configuration", real), session.lam.functions.pop(FunctionName))
    with pytest.raises(deploy.DeployError, match="The role cannot be assumed.*has been removed again"):
        session.run(*BASE)
    assert session.lam.functions == {}


def test_a_rollback_that_fails_says_what_is_left(session):
    session.lam.denied.update({"create_function_url_config", "delete_function"})
    with pytest.raises(deploy.DeployError) as stopped:
        session.run(*BASE)
    message = str(stopped.value)
    assert "AWS refused create_function_url_config" in message
    assert "could not be removed again (AWS refused delete_function" in message and "--destroy" in message
    assert NAME in session.lam.functions


def test_an_update_that_fails_is_not_rolled_back(session):
    session.run(*BASE)
    session.lam.denied.add("update_function_configuration")
    with pytest.raises(Exception, match="AccessDeniedException") as stopped:
        session.run(*BASE)
    assert not isinstance(stopped.value, deploy.DeployError)
    assert NAME in session.lam.functions and NAME in session.lam.urls          # the earlier deployment stays


# ---- The login password ---------------------------------------------------------------------


def test_the_login_is_off_by_default_and_the_deploy_says_so(session):
    assert session.run(*BASE) == 0
    assert ui_lambda.PASSWORD_ENV not in session.lam.functions[NAME]["Environment"]["Variables"]
    assert ("Login: off: anyone with the URL can open the app. "
            "Set FACTOR_LAKE_APP_PASSWORD to turn it on") in session.lines
    assert "login: off" in session.output
    assert "--no-login" not in (INFRA_DIR / "direct" / "deploy.py").read_text()


def test_the_password_comes_from_the_deployers_environment_and_is_never_printed(session):
    session.environ = {ui_lambda.PASSWORD_ENV: PASSWORD}
    assert session.run(*BASE) == 0
    assert session.lam.functions[NAME]["Environment"]["Variables"][ui_lambda.PASSWORD_ENV] == PASSWORD
    assert PASSWORD not in session.output
    assert "Login: on, with the password in your FACTOR_LAKE_APP_PASSWORD" in session.lines
    assert "login: on" in session.output
    # It cannot be given on the command line, where the shell would keep it
    assert "--password" not in (INFRA_DIR / "direct" / "deploy.py").read_text()


def test_login_on_refuses_a_deploy_without_a_password(session):
    with pytest.raises(deploy.DeployError, match="--login on needs a password"):
        session.run(*BASE, "--login", "on")
    with pytest.raises(deploy.DeployError, match="--login on needs a password"):
        session.run(*BASE, "--login", "on", "--dry-run")
    assert session.lam.writes() == []

    session.environ = {ui_lambda.PASSWORD_ENV: PASSWORD}
    assert session.run(*BASE, "--login", "on") == 0
    assert session.lam.functions[NAME]["Environment"]["Variables"][ui_lambda.PASSWORD_ENV] == PASSWORD
    # Later, without the variable: the function's own password satisfies --login on
    session.environ = {}
    assert session.run(*BASE, "--login", "on") == 0


def test_a_short_password_is_refused(session):
    session.environ = {ui_lambda.PASSWORD_ENV: "short"}
    with pytest.raises(deploy.DeployError, match="at least 12 characters"):
        session.run(*BASE)
    assert session.lam.writes() == []


def test_login_off_wins_over_a_password_in_the_shell(session):
    session.environ = {ui_lambda.PASSWORD_ENV: PASSWORD}
    assert session.run(*BASE, "--login", "off") == 0
    assert ui_lambda.PASSWORD_ENV not in session.lam.functions[NAME]["Environment"]["Variables"]
    assert "Login: off (--login off): anyone with the URL can open the app" in session.lines
    assert "login: off" in session.output


def test_a_later_deploy_without_the_variable_keeps_the_password(session):
    session.environ = {ui_lambda.PASSWORD_ENV: PASSWORD}
    session.run(*BASE)
    session.environ = {}
    session.lines.clear()

    assert session.run(*BASE) == 0
    assert session.lam.functions[NAME]["Environment"]["Variables"][ui_lambda.PASSWORD_ENV] == PASSWORD
    assert "Login: on, keeping the password the function already has" in session.lines
    assert PASSWORD not in session.output


def test_a_new_password_replaces_the_old_one_and_login_off_removes_it(session):
    session.environ = {ui_lambda.PASSWORD_ENV: PASSWORD}
    session.run(*BASE)
    session.environ = {ui_lambda.PASSWORD_ENV: "another long password"}
    session.run(*BASE)
    assert session.lam.functions[NAME]["Environment"]["Variables"][ui_lambda.PASSWORD_ENV] == "another long password"

    session.environ = {}
    session.run(*BASE, "--login", "off")
    assert ui_lambda.PASSWORD_ENV not in session.lam.functions[NAME]["Environment"]["Variables"]
    # And it stays off on the next plain deploy
    session.run(*BASE)
    assert ui_lambda.PASSWORD_ENV not in session.lam.functions[NAME]["Environment"]["Variables"]


def test_a_deploy_whose_login_is_not_in_the_asked_state_fails(session):
    session.environ = {ui_lambda.PASSWORD_ENV: PASSWORD}
    session.health = lambda url: {"status": "ok", "app": "Factor-Lake Interface 2.0", "run_store": "s3", "login": False}
    assert session.run(*BASE) == 1
    assert "The app's login is not in the state this deploy asked for." in session.lines


# ---- The checks after a deploy ----------------------------------------------------------


def test_the_deploy_reports_what_the_role_may_do(session):
    session.lam.invoke_answer = {"ok": True, "run_store": "s3", "checks": [
        {"name": "run records: write", "ok": True, "required": True, "detail": ""},
        {"name": "saved analyses: list", "ok": False, "required": False, "detail": "the Scoreboard cannot list"},
    ]}
    assert session.run(*BASE) == 0
    assert "  ok       run records: write (required)" in session.lines
    assert "  missing  saved analyses: list (optional): the Scoreboard cannot list" in session.lines
    assert "Everything the app needs is allowed." in session.lines


def test_a_missing_required_permission_fails_the_deploy_command(session):
    session.lam.invoke_answer = {"ok": False, "run_store": "s3", "checks": [
        {"name": "backtest Lambda: invoke", "ok": False, "required": True, "detail": "AccessDeniedException"},
    ]}
    assert session.run(*BASE) == 1
    assert "  MISSING  backtest Lambda: invoke (required): AccessDeniedException" in session.lines
    assert NAME in session.lam.functions                 # it stays deployed, for the admin to fix the role

    session.lines.clear()
    assert session.run("--check", "--function-name", NAME) == 1


def test_check_can_name_a_saved_analysis_for_the_function_to_read(session):
    import json

    session.run(*BASE)
    session.lam.calls.clear()
    session.run("--check", "--function-name", NAME)
    session.run("--check", "--function-name", NAME, "--analysis-id", "a" * 64)
    events = [json.loads(kwargs["Payload"]) for name, kwargs in session.lam.calls if name == "invoke"]
    assert events == [{"_selfcheck": "run"}, {"_selfcheck": "run", "analysis_id": "a" * 64}]


def test_a_url_that_does_not_answer_fails_the_deploy_command(session):
    def no_answer(url):
        raise OSError("HTTP Error 403: Forbidden")
    session.health = no_answer
    assert session.run(*BASE) == 1
    assert "The URL did not answer /health" in session.output


def test_no_check_skips_both_checks(session):
    assert session.run(*BASE, "--no-check") == 0
    assert "invoke" not in session.lam.operations() and session.health_calls == []


# ---- Destroy ------------------------------------------------------------------------------


def test_destroy_removes_exactly_what_the_deploy_created(session):
    session.lam.functions["other-function"] = {"FunctionName": "other-function", "Description": "not ours"}
    session.run(*BASE, "--reserved-concurrency", "2")
    session.lam.calls.clear()

    assert session.run("--destroy", "--function-name", NAME) == 0
    assert session.lam.writes() == ["delete_function_url_config", "remove_permission", "remove_permission",
                                    "delete_function"]
    assert all(kwargs["FunctionName"] == NAME for _, kwargs in session.lam.calls)
    assert list(session.lam.functions) == ["other-function"]
    assert session.lam.urls == {} and session.lam.permissions == {} and session.lam.concurrency == {}
    assert set(session.services) == {"lambda"}           # no IAM, no S3


def test_destroy_twice_is_harmless(session):
    session.run(*BASE)
    session.run("--destroy", "--function-name", NAME)
    session.lam.calls.clear()
    assert session.run("--destroy", "--function-name", NAME) == 0
    assert session.lam.writes() == [] and "nothing to remove" in session.output


def test_destroy_still_deletes_the_function_when_its_url_cannot_be_removed_alone(session):
    session.run(*BASE)
    session.lam.denied.update({"delete_function_url_config", "remove_permission"})
    assert session.run("--destroy", "--function-name", NAME) == 0
    assert session.lam.functions == {} and session.lam.urls == {}
    assert "it goes with the function" in session.output


def test_deploy_after_destroy_starts_clean(session):
    session.run(*BASE)
    session.run("--destroy", "--function-name", NAME)
    session.lam.calls.clear()
    assert session.run(*BASE) == 0
    assert session.lam.writes() == ["create_function", *URL_PARTS]


# ---- The package ------------------------------------------------------------------------------


def test_the_package_is_the_bundle_without_caches_and_is_reproducible(bundle):
    package = deploy.build_package(bundle)
    names = zipfile.ZipFile(io.BytesIO(package)).namelist()
    assert set(deploy.REQUIRED_IN_BUNDLE) <= set(names)
    assert names == sorted(names) and not any("__pycache__" in name for name in names)
    assert deploy.build_package(bundle) == package


def test_a_missing_bundle_is_explained(tmp_path):
    with pytest.raises(deploy.DeployError, match="build_lambda.sh"):
        deploy.build_package(tmp_path / "nothing-here")


def test_a_package_too_large_for_a_direct_upload_is_refused(bundle, monkeypatch):
    monkeypatch.setattr(deploy, "MAX_ZIP_BYTES", 100)
    with pytest.raises(deploy.DeployError, match="at most 50 MB"):
        deploy.build_package(bundle)


def test_the_deployed_package_is_the_built_bundle(session, bundle):
    session.run(*BASE)
    assert session.lam.code[NAME] == deploy.build_package(bundle)


# ---- Other commands ------------------------------------------------------------------------------


def test_print_role_policy_needs_no_aws_call(session):
    assert session.run("--print-role-policy", "--backtest-lambda", "existing-backtest", "--bucket", "data-bucket",
                       "--role-arn", ROLE, "--function-name", NAME) == 0
    assert session.services == []
    assert '"arn:aws:lambda:us-east-1:000000000000:function:existing-backtest"' in session.output
    assert "data-bucket/factor-lake-data/interface2-runs/*" in session.output

    assert "InvokeBacktestLambdaForProduction" not in session.output

    session.lines.clear()
    session.run("--print-role-policy", "--backtest-lambda", "existing-backtest", "--bucket", "data-bucket")
    assert ":<account-id>:function:" in session.output


def test_print_role_policy_can_add_the_production_backtest_lambda(session):
    import json

    assert session.run("--print-role-policy", "--backtest-lambda", "existing-backtest", "--bucket", "data-bucket",
                       "--production-backtest-lambda", "live-backtest", "--role-arn", ROLE) == 0
    by_sid = {s["Sid"]: s for s in json.loads(session.output)["Statement"]}
    functions = "arn:aws:lambda:us-east-1:000000000000:function:"
    assert by_sid["InvokeBacktestLambda"]["Resource"] == f"{functions}existing-backtest"
    assert by_sid["InvokeBacktestLambdaForProduction"]["Resource"] == f"{functions}live-backtest"
    assert by_sid["InvokeBacktestLambdaForProduction"]["Action"] == "lambda:InvokeFunction"
    assert session.services == []


def test_the_access_request_shows_the_role_statements_the_script_prints(session):
    import json
    import re

    text = (INFRA_DIR.parent / "docs" / "AWS_ACCESS_REQUEST.md").read_text()
    blocks = [json.loads(block) for block in re.findall(r"```json\n(.*?)```", text, flags=re.S)]
    user_policy, role_policy = blocks
    # The command the document gives prints every statement it asks the admin to add
    assert session.run("--print-role-policy", "--backtest-lambda", "sysen5900-factor-lake-backtest-dev",
                       "--production-backtest-lambda", "sysen5900-factor-lake-backtest",
                       "--bucket", "sysen-5900-factor-lake",
                       "--function-name", "sysen5900-factor-lake-interface2*") == 0
    for argument in ("--production-backtest-lambda sysen5900-factor-lake-backtest ", "--print-role-policy"):
        assert argument in text
    printed = {s["Sid"]: s for s in json.loads(session.output)["Statement"]}
    assert [s for s in role_policy["Statement"] if printed.get(s["Sid"]) != s] == []
    assert {"InvokeBacktestLambda", "InvokeBacktestLambdaForProduction"} <= {s["Sid"] for s in role_policy["Statement"]}
    # The student user's actions are limited to the UI functions
    (statement,) = user_policy["Statement"]
    assert statement["Resource"].endswith(":function:sysen5900-factor-lake-interface2*")
    assert all(action.startswith("lambda:") for action in statement["Action"])


def _records(s3, clock, old, new):
    store = S3RunStore(bucket="data-bucket", client=s3, clock=lambda: clock[0])
    for i in range(old):
        store.create(f"old{i}", {"status": "completed"})
    clock[0] += DEFAULT_TTL_SECONDS + 10
    for i in range(new):
        store.create(f"new{i}", {"status": "completed"})
    return store


@pytest.mark.parametrize("which, left", [("expired", 2), ("all", 0)])
def test_purge_runs_deletes_run_records_only(bundle, monkeypatch, which, left):
    import time

    clock = [time.time() - DEFAULT_TTL_SECONDS - 20]
    s3 = FakeS3(clock=lambda: clock[0])
    s3.put_object(Bucket="data-bucket", Key="factor-lake-data/backtest-results/keep.json", Body=b"{}")
    # The store's own clean-up is switched off so the records are still there for the command
    monkeypatch.setattr(S3RunStore, "_purge_sometimes", lambda self: None)
    _records(s3, clock, old=3, new=2)

    session = Session(bundle, s3=s3)
    assert session.run("--purge-runs", which, "--bucket", "data-bucket") == 0
    keys = s3.keys("data-bucket")
    assert "factor-lake-data/backtest-results/keep.json" in keys
    assert len([k for k in keys if "/interface2-runs/" in k]) == left
    assert set(session.services) == {"s3"}


def test_an_aws_refusal_ends_the_command_with_a_message_not_a_traceback(monkeypatch, capsys):
    def refused(args, client):
        raise FakeClientError("AccessDeniedException", "CreateFunction",
                              "not authorized to perform: lambda:CreateFunction")
    monkeypatch.setattr(deploy, "run", refused)
    assert deploy.main(BASE) == 3
    message = capsys.readouterr().err
    assert message.startswith("Stopped: AWS refused CreateFunction: ")
    assert "not authorized to perform: lambda:CreateFunction" in message and "Traceback" not in message

    def stopped(args, client):
        raise deploy.DeployError("no bundle")
    monkeypatch.setattr(deploy, "run", stopped)
    assert deploy.main(BASE) == 2 and "Stopped: no bundle" in capsys.readouterr().err
