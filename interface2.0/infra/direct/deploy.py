#!/usr/bin/env python3
"""
Deploys the Interface 2.0 UI Lambda and its function URL with boto3, without CloudFormation.

It creates the same function as the CDK stack (infra/cdk), from the same description
(infra/ui_lambda.py), for accounts where CloudFormation or IAM is not available to the
deployer. The function's role must already exist: pass it with --role-arn. The script makes
no IAM call.

    python infra/direct/deploy.py --role-arn <role ARN> --backtest-lambda <name> --bucket <bucket>
    python infra/direct/deploy.py --destroy

The function URL is public and the app's login is off unless you turn it on: put the shared
password in FACTOR_LAKE_APP_PASSWORD in your shell before you deploy (never on the command
line). A later deploy without the variable keeps the password the function already has.
--login on refuses to deploy without a password; --login off removes the login. Turn the
login on before production.

It is safe to run again: it creates what is missing and updates the rest. When AWS refuses
a step of a first deploy, the script removes the function it had just created and names the
refused call. It only ever
changes or deletes a function whose description says this script created it. --destroy
removes exactly what a deploy creates: the function URL, its two permissions, and the
function. The role, the bucket, the backtest Lambda and the function's log group are never
touched.

Build the bundle first with scripts/build_lambda.sh. See interface2.0/DEPLOY.md.
"""

import argparse
import io
import json
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

INFRA_DIR = Path(__file__).resolve().parent.parent
INTERFACE_ROOT = INFRA_DIR.parent
for _path in (INFRA_DIR, INTERFACE_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import ui_lambda  # noqa: E402

DEFAULT_FUNCTION_NAME = "factor-lake-interface2"
DEFAULT_REGION = "us-east-1"
# How the script knows a function is its own (it never changes or deletes any other)
CREATED_BY = "created by interface2.0/infra/direct/deploy.py"
DESCRIPTION = f"{ui_lambda.DESCRIPTION} ({CREATED_BY})"
# A public function URL needs both statements (new function URLs since October 2025)
URL_PERMISSIONS = (
    {"StatementId": "FunctionURLAllowPublicAccess", "Action": "lambda:InvokeFunctionUrl",
     "Principal": "*", "FunctionUrlAuthType": ui_lambda.URL_AUTH_TYPE},
    {"StatementId": "FunctionURLAllowInvokeAction", "Action": "lambda:InvokeFunction",
     "Principal": "*", "InvokedViaFunctionUrl": True},
)
# Lambda accepts a zip of up to 50 MB in the request itself
MAX_ZIP_BYTES = 50 * 1024 * 1024
REQUIRED_IN_BUNDLE = ("fl_web/lambda_handler.py", "fl_web/main.py", "mangum/__init__.py", "fastapi/__init__.py")
WAIT_SECONDS = 120


class DeployError(RuntimeError):
    """A deploy or destroy that was refused or could not finish. The message says what to do."""


def error_code(exc: Exception) -> str:
    """The AWS error code of a botocore ClientError ('' for anything else)."""
    response = getattr(exc, "response", None)
    return str(response.get("Error", {}).get("Code", "")) if isinstance(response, dict) else ""


# ---- The package -------------------------------------------------------------------


def build_package(build_dir: Path) -> bytes:
    """
    The Lambda zip of the bundle scripts/build_lambda.sh made. The same files always give
    the same bytes (sorted names, fixed dates), so an unchanged bundle is an unchanged zip.
    """
    build_dir = Path(build_dir)
    missing = [name for name in REQUIRED_IN_BUNDLE if not (build_dir / name).is_file()]
    if missing:
        raise DeployError(
            f"The bundle in {build_dir} is missing {', '.join(missing)}. Run scripts/build_lambda.sh first."
        )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(p for p in build_dir.rglob("*") if p.is_file()):
            relative = path.relative_to(build_dir).as_posix()
            if "__pycache__" in relative or relative.endswith(".pyc"):
                continue
            info = zipfile.ZipInfo(relative, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    package = buffer.getvalue()
    if len(package) > MAX_ZIP_BYTES:
        raise DeployError(
            f"The package is {len(package) / 1e6:.1f} MB; Lambda takes at most 50 MB in a direct upload."
        )
    return package


# ---- The function --------------------------------------------------------------------


def get_function(lam: Any, function_name: str) -> Optional[Dict[str, Any]]:
    """The function's configuration, or None when there is no such function."""
    try:
        return lam.get_function_configuration(FunctionName=function_name)
    except Exception as exc:
        if error_code(exc) == "ResourceNotFoundException":
            return None
        raise


def created_here(config: Dict[str, Any]) -> bool:
    return CREATED_BY in (config.get("Description") or "")


def _refuse_foreign(config: Dict[str, Any], function_name: str, verb: str) -> None:
    if not created_here(config):
        raise DeployError(
            f"A function named {function_name} exists and was not created by this script, "
            f"so it will not be {verb}. Choose another --function-name."
        )


def wait_until_ready(lam: Any, function_name: str, sleep: Callable[[float], None] = time.sleep) -> Dict[str, Any]:
    """Waits until the function is Active and its last update is finished."""
    waited = 0.0
    while True:
        config = lam.get_function_configuration(FunctionName=function_name)
        state, update = config.get("State", "Active"), config.get("LastUpdateStatus", "Successful")
        if state == "Failed" or update == "Failed":
            reason = config.get("StateReason") or config.get("LastUpdateStatusReason") or "no reason given"
            raise DeployError(f"Lambda could not set up {function_name}: {reason}")
        if state == "Active" and update == "Successful":
            return config
        if waited >= WAIT_SECONDS:
            raise DeployError(f"{function_name} was not ready after {WAIT_SECONDS} seconds (state {state}, {update}).")
        sleep(2.0)
        waited += 2.0


def deploy(
    lam: Any,
    *,
    function_name: str,
    role_arn: str,
    package: bytes,
    environment: Dict[str, str],
    reserved_concurrency: int = 0,
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """
    Creates or updates the function, its URL and the URL's permissions.
    Returns {'function_name', 'url', 'created', 'warnings'}.
    """
    settings = {
        "Role": role_arn,
        "Handler": ui_lambda.HANDLER,
        "Runtime": ui_lambda.RUNTIME,
        "MemorySize": ui_lambda.MEMORY_MB,
        "Timeout": ui_lambda.TIMEOUT_SECONDS,
        "Description": DESCRIPTION,
        "Environment": {"Variables": dict(environment)},
    }
    existing = get_function(lam, function_name)
    if existing is None:
        lam.create_function(FunctionName=function_name, Code={"ZipFile": package},
                            Architectures=[ui_lambda.ARCHITECTURE], Publish=False, **settings)
        log(f"Created the function {function_name}")
        try:
            return _finish(lam, function_name, True, reserved_concurrency, log, sleep)
        except Exception as exc:
            raise _roll_back(lam, function_name, exc, log) from exc

    _refuse_foreign(existing, function_name, "updated")
    wait_until_ready(lam, function_name, sleep)
    lam.update_function_code(FunctionName=function_name, ZipFile=package, Publish=False)
    wait_until_ready(lam, function_name, sleep)
    lam.update_function_configuration(FunctionName=function_name, **settings)
    log(f"Updated the function {function_name}")
    return _finish(lam, function_name, False, reserved_concurrency, log, sleep)


def describe_refusal(exc: Exception) -> str:
    """The AWS call that failed and AWS's own words, which name the denied action."""
    operation = getattr(exc, "operation_name", "")
    return f"AWS refused {operation}: {exc}" if operation else str(exc)


def _roll_back(lam: Any, function_name: str, cause: Exception, log: Callable[[str], None]) -> "DeployError":
    """Removes the function this run created after a later step failed. Returns the error to raise."""
    log(f"A step failed after {function_name} was created; removing it again.")
    try:
        destroy(lam, function_name, log)
    except Exception as exc:
        return DeployError(
            f"{describe_refusal(cause)} The function {function_name} was created in this run and could not be "
            f"removed again ({describe_refusal(exc)}). Run --destroy, or ask an admin to delete it."
        )
    return DeployError(
        f"{describe_refusal(cause)} The function {function_name} was created in this run and has been removed "
        "again; nothing is left behind."
    )


def _finish(lam: Any, function_name: str, created: bool, reserved_concurrency: int,
            log: Callable[[str], None], sleep: Callable[[float], None]) -> Dict[str, Any]:
    """The steps after the function exists: wait for it, then its URL, permissions and concurrency."""
    wait_until_ready(lam, function_name, sleep)

    url_settings = {"FunctionName": function_name, "AuthType": ui_lambda.URL_AUTH_TYPE}
    try:
        url = lam.create_function_url_config(**url_settings)["FunctionUrl"]
        log("Created the function URL")
    except Exception as exc:
        if error_code(exc) != "ResourceConflictException":       # it has one from an earlier deploy
            raise
        url = lam.update_function_url_config(**url_settings)["FunctionUrl"]

    for permission in URL_PERMISSIONS:
        try:
            lam.add_permission(FunctionName=function_name, **permission)
        except Exception as exc:
            if error_code(exc) != "ResourceConflictException":       # already there from an earlier deploy
                raise

    warnings: List[str] = []
    if reserved_concurrency > 0:
        try:
            lam.put_function_concurrency(FunctionName=function_name,
                                         ReservedConcurrentExecutions=reserved_concurrency)
        except Exception as exc:
            warnings.append(f"Reserved concurrency was not set ({error_code(exc) or type(exc).__name__}); "
                            "the function runs without a reservation.")
    return {"function_name": function_name, "url": url, "created": created, "warnings": warnings}


def destroy(lam: Any, function_name: str, log: Callable[[str], None] = print) -> List[str]:
    """
    Removes what deploy() created, and nothing else: the function URL, its permissions and
    the function. Returns what was removed ([] when there was no such function).
    """
    existing = get_function(lam, function_name)
    if existing is None:
        log(f"There is no function named {function_name}; nothing to remove.")
        return []
    _refuse_foreign(existing, function_name, "deleted")

    removed: List[str] = []

    def remove(what: str, action: Callable[[], Any]) -> None:
        try:
            action()
            removed.append(what)
            log(f"Removed {what}")
        except Exception as exc:
            code = error_code(exc)
            if code == "ResourceNotFoundException":
                return
            if code in ("AccessDeniedException", "AccessDenied"):
                # Deleting the function below removes its URL and permissions with it
                log(f"Could not remove {what} on its own ({code}); it goes with the function.")
                return
            raise

    remove("the function URL", lambda: lam.delete_function_url_config(FunctionName=function_name))
    for permission in URL_PERMISSIONS:
        statement = permission["StatementId"]
        remove(f"the permission {statement}",
               lambda s=statement: lam.remove_permission(FunctionName=function_name, StatementId=s))
    lam.delete_function(FunctionName=function_name)
    removed.append(f"the function {function_name}")
    log(f"Removed the function {function_name}")
    if get_function(lam, function_name) is not None:
        raise DeployError(f"{function_name} still exists after the delete.")
    return removed


def choose_password(environ: Mapping[str, str], existing: Optional[Dict[str, Any]],
                    login: Optional[str] = None) -> Tuple[str, str]:
    """
    (password, what the deploy says about the login) for the function. The login is on when
    the deployer's environment gives a password, or when the deployed function already has
    one (a later deploy keeps it); otherwise it is off and ("", ...) is returned. `login` is
    --login: "on" refuses a deploy that would have no password, "off" removes the login.
    The password is never printed.
    """
    if login == "off":
        return "", "off (--login off): anyone with the URL can open the app"
    given = environ.get(ui_lambda.PASSWORD_ENV, "")
    if given:
        try:
            ui_lambda.check_password(given)
        except ValueError as exc:
            raise DeployError(str(exc)) from exc
        return given, f"on, with the password in your {ui_lambda.PASSWORD_ENV}"
    kept = ((existing or {}).get("Environment") or {}).get("Variables", {}).get(ui_lambda.PASSWORD_ENV, "")
    if kept:
        return kept, "on, keeping the password the function already has"
    if login == "on":
        raise DeployError(
            f"--login on needs a password. Put one in {ui_lambda.PASSWORD_ENV} in your shell "
            "(not on the command line)."
        )
    return "", f"off: anyone with the URL can open the app. Set {ui_lambda.PASSWORD_ENV} to turn it on"


# ---- Checks after a deploy -----------------------------------------------------------


def selfcheck(lam: Any, function_name: str, log: Callable[[str], None] = print, analysis_id: str = "") -> bool:
    """
    Asks the deployed function what its role may do (fl_web/selfcheck.py) and prints it.
    `analysis_id` names a saved analysis for the function to try to read.
    """
    event = {"_selfcheck": "run", **({"analysis_id": analysis_id} if analysis_id else {})}
    response = lam.invoke(FunctionName=function_name, InvocationType="RequestResponse",
                          Payload=json.dumps(event).encode("utf-8"))
    raw = response["Payload"].read() if hasattr(response["Payload"], "read") else response["Payload"]
    report = json.loads(raw or b"{}")
    if response.get("FunctionError") or "checks" not in report:
        log(f"The self-check did not run: {str(report)[:400]}")
        return False
    log(f"What the function's role may do (run store: {report.get('run_store')}):")
    for check in report["checks"]:
        mark = "ok     " if check["ok"] else ("MISSING" if check["required"] else "missing")
        need = "required" if check["required"] else "optional"
        log(f"  {mark}  {check['name']} ({need}){': ' + check['detail'] if check['detail'] else ''}")
    log("Everything the app needs is allowed." if report["ok"] else "A required permission is missing (see above).")
    return bool(report["ok"])


def http_health(url: str, timeout: float = 20.0) -> Dict[str, Any]:
    """GET <url>health over the internet, as a browser would reach the app."""
    if not url.startswith("https://"):
        raise DeployError(f"Unexpected function URL: {url}")
    with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout) as response:  # nosec B310
        return json.loads(response.read().decode("utf-8"))


def purge_runs(s3: Any, bucket: str, prefix: str, which: str, log: Callable[[str], None] = print) -> int:
    """Deletes run records under <prefix>/interface2-runs/: the expired ones, or all of them."""
    from fl_web.run_store import S3RunStore

    store = S3RunStore(bucket=bucket, prefix=prefix, client=s3)
    if which == "expired":
        deleted = store.purge_expired()
    else:
        records = store._list()
        for obj in records:
            s3.delete_object(Bucket=bucket, Key=obj["Key"])
        deleted = len(records)
    log(f"Deleted {deleted} run record(s) under s3://{bucket}/{store.runs_prefix}")
    return deleted


# ---- Command line -----------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deploy the Interface 2.0 UI Lambda and its function URL.")
    parser.add_argument("--role-arn", help="ARN of the existing role the function runs as (needed to deploy)")
    parser.add_argument("--backtest-lambda", help="Name of the existing backtest Lambda the app invokes")
    parser.add_argument("--bucket", help="Name of the existing data bucket")
    parser.add_argument("--prefix", default=ui_lambda.DEFAULT_DATA_PREFIX, help="Data prefix in the bucket")
    parser.add_argument("--function-name", default=DEFAULT_FUNCTION_NAME, help="Name of the UI function")
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--build-dir", default=str(INTERFACE_ROOT / "build"), help="Bundle from build_lambda.sh")
    parser.add_argument("--preview-approved", action="store_true",
                        help="Turn the Data Viewer's own gate on (only after the preview is approved)")
    parser.add_argument("--reserved-concurrency", type=int, default=0,
                        help="Reserve this many concurrent executions (0: no reservation)")
    parser.add_argument("--login", choices=("on", "off"),
                        help="on: refuse to deploy without a login password; off: remove the login. Without "
                             f"this option the login is on when {ui_lambda.PASSWORD_ENV} is set in your shell "
                             "or the function already has a password, and off otherwise")
    parser.add_argument("--no-check", action="store_true", help="Skip the checks after the deploy")
    parser.add_argument("--analysis-id", default="",
                        help="A saved analysis ID for the role check to try to read (it needs one when the "
                             "role may not list the saved analyses)")
    parser.add_argument("--dry-run", action="store_true", help="Say what a deploy would do, and change nothing")
    parser.add_argument("--production-backtest-lambda", default="",
                        help="With --print-role-policy: a second backtest Lambda the role may invoke, "
                             "as a statement marked for production")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--destroy", action="store_true", help="Remove the function, its URL and permissions")
    actions.add_argument("--check", action="store_true", help="Only ask the deployed function what its role may do")
    actions.add_argument("--print-role-policy", action="store_true",
                         help="Print the policy the function's role needs, for an AWS admin")
    actions.add_argument("--purge-runs", choices=("expired", "all"),
                         help="Delete run records in S3: the expired ones, or all (after --destroy)")
    return parser.parse_args(argv)


def _need(args: argparse.Namespace, *names: str) -> None:
    missing = [f"--{name.replace('_', '-')}" for name in names if not getattr(args, name)]
    if missing:
        raise DeployError(f"Missing {', '.join(missing)}.")


def _account_of(role_arn: Optional[str]) -> str:
    parts = (role_arn or "").split(":")
    return parts[4] if len(parts) > 5 and parts[4] else "<account-id>"


def run(
    args: argparse.Namespace,
    client: Callable[[str], Any],
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    health: Callable[[str], Dict[str, Any]] = http_health,
    environ: Optional[Mapping[str, str]] = None,
) -> int:
    """Does what the arguments ask with the boto3 clients `client(service)` gives. Returns the exit code."""
    environ = os.environ if environ is None else environ
    name = args.function_name
    if args.print_role_policy:
        _need(args, "backtest_lambda", "bucket")
        log(json.dumps(ui_lambda.role_policy(
            args.region, _account_of(args.role_arn), name, args.backtest_lambda, args.bucket, args.prefix,
            production_backtest_lambda_name=args.production_backtest_lambda), indent=2))
        return 0
    if args.purge_runs:
        _need(args, "bucket")
        purge_runs(client("s3"), args.bucket, args.prefix, args.purge_runs, log)
        return 0

    lam = client("lambda")
    if args.destroy:
        destroy(lam, name, log)
        return 0
    if args.check:
        return 0 if selfcheck(lam, name, log, args.analysis_id) else 1

    _need(args, "role_arn", "backtest_lambda", "bucket")
    if name == args.backtest_lambda:
        raise DeployError("--function-name is the backtest Lambda's name; the UI needs a function of its own.")
    existing = get_function(lam, name)
    if existing is not None:
        _refuse_foreign(existing, name, "updated")
    password, login_note = choose_password(environ, existing, args.login)
    environment = ui_lambda.environment(args.backtest_lambda, args.bucket, args.prefix,
                                        preview_approved=args.preview_approved, app_password=password)
    package = build_package(Path(args.build_dir))
    log(f"Login: {login_note}")

    if args.dry_run:
        log(f"Dry run: would {'create' if existing is None else 'update'} the function {name} in {args.region}")
        log(f"  package: {len(package) / 1e6:.1f} MB; role: the one given with --role-arn")
        log(f"  settings: {', '.join(sorted(environment))}")
        log("  function URL: public (auth type NONE), with its two permissions")
        log("Nothing was changed.")
        return 0

    result = deploy(lam, function_name=name, role_arn=args.role_arn, package=package, environment=environment,
                    reserved_concurrency=args.reserved_concurrency, log=log, sleep=sleep)
    for warning in result["warnings"]:
        log(f"Warning: {warning}")
    log(f"URL: {result['url']}")

    ok = True
    if not args.no_check:
        ok = selfcheck(lam, name, log, args.analysis_id)
        try:
            answer = health(result["url"])
            log(f"The URL answers: {answer.get('app')} (run store: {answer.get('run_store')}, "
                f"login: {'on' if answer.get('login') else 'off'})")
            if bool(answer.get("login")) != bool(password):
                ok = False
                log("The app's login is not in the state this deploy asked for.")
        except Exception as exc:
            ok = False
            log(f"The URL did not answer /health: {type(exc).__name__}: {exc}")
    return 0 if ok else 1


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    def client(service: str) -> Any:
        import boto3
        return boto3.client(service, region_name=args.region)

    try:
        return run(args, client)
    except DeployError as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        if not error_code(exc):
            raise
        # AWS refused a call before anything was created, or while updating an existing function
        print(f"Stopped: {describe_refusal(exc)}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
