"""
A shared password in front of the app.

On when FACTOR_LAKE_APP_PASSWORD is set; off when it is unset or empty. The password comes
from the environment only: it is never in code, in a template, in a log line or in a
response.

After the right password the browser holds a signed cookie, "<expiry>.<signature>", where
the signature is HMAC-SHA256 of the expiry. The signing key is derived from the password
(PBKDF2), so there is no second secret to manage, changing the password ends every
session, and a stolen cookie does not let anyone test password guesses quickly. Every
Lambda container derives the same key, so the cookie is good on all of them.

/health, /login, /logout and the static files stay open. Everything else answers a
redirect to the login page (or 401 for htmx and JSON requests) until the cookie is there.
"""

import hashlib
import hmac
import os
import time
from typing import Any, Callable, Dict, Mapping, Optional
from urllib.parse import quote

from starlette.responses import JSONResponse, RedirectResponse, Response

PASSWORD_ENV = "FACTOR_LAKE_APP_PASSWORD"
COOKIE_NAME = "fl_auth"
SESSION_SECONDS = 12 * 3600
KEY_ITERATIONS = 200_000
KEY_SALT = b"factor-lake-interface2-login-v1"
OPEN_PATHS = ("/health", "/login", "/logout")
OPEN_PREFIXES = ("/static/",)
# A wrong password is answered slowly, to slow down guessing
FAILED_LOGIN_DELAY_SECONDS = 1.0
WRONG_PASSWORD_MESSAGE = "That password is not right."


class LoginGate:
    """Checks the shared password and issues and checks the signed cookie."""

    def __init__(self, password: str, clock: Callable[[], float] = time.time, iterations: int = KEY_ITERATIONS):
        if not password:
            raise ValueError("The login needs a password.")
        self._password = password.encode("utf-8")
        self._key = hashlib.pbkdf2_hmac("sha256", self._password, KEY_SALT, iterations)
        self._clock = clock

    def derive_key(self, purpose: bytes) -> bytes:
        """A separate key for another signed cookie, tied to the same password."""
        return hmac.new(self._key, purpose, hashlib.sha256).digest()

    def password_matches(self, given: str) -> bool:
        return hmac.compare_digest((given or "").encode("utf-8"), self._password)

    def _signature(self, expiry: int) -> str:
        return hmac.new(self._key, str(expiry).encode("ascii"), hashlib.sha256).hexdigest()

    def new_cookie(self) -> str:
        expiry = int(self._clock() + SESSION_SECONDS)
        return f"{expiry}.{self._signature(expiry)}"

    def cookie_valid(self, value: Optional[str]) -> bool:
        expiry_text, _, signature = (value or "").partition(".")
        if not expiry_text.isascii() or not expiry_text.isdigit() or not signature.isascii() or not signature:
            return False
        expiry = int(expiry_text)
        return hmac.compare_digest(signature, self._signature(expiry)) and expiry > self._clock()


def gate_from_env(environ: Optional[Mapping[str, str]] = None) -> Optional[LoginGate]:
    """The gate for FACTOR_LAKE_APP_PASSWORD, or None (login off) when it is unset or empty."""
    password = (os.environ if environ is None else environ).get(PASSWORD_ENV, "")
    return LoginGate(password) if password else None


def safe_next(target: Optional[str], root_path: str) -> str:
    """Where to go after signing in: `target` when it is a path inside this app, else the home page."""
    home = f"{root_path}/"
    if not target or not target.startswith("/") or target.startswith("//") or "\\" in target:
        return home
    if root_path and target != root_path and not target.startswith(root_path + "/"):
        return home
    return target


def _request_cookies(scope: Dict[str, Any]) -> Dict[str, str]:
    cookies: Dict[str, str] = {}
    for name, value in scope.get("headers", []):
        if name == b"cookie":
            for part in value.decode("latin-1").split(";"):
                key, _, val = part.strip().partition("=")
                if key:
                    cookies[key] = val
    return cookies


def _header(scope: Dict[str, Any], name: bytes) -> str:
    for key, value in scope.get("headers", []):
        if key == name:
            return value.decode("latin-1")
    return ""


class LoginMiddleware:
    """Lets a request through only with a valid login cookie, except for the open paths. Does nothing when off."""

    def __init__(self, app: Any, gate: Optional[LoginGate], root_path: str = ""):
        self.app = app
        self.gate = gate
        self.root_path = root_path

    def _relative(self, path: str) -> str:
        """The path without the stage prefix (it arrives with or without it, depending on the gateway)."""
        root = self.root_path
        if root and (path == root or path.startswith(root + "/")):
            return path[len(root):] or "/"
        return path

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if self.gate is None or scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = self._relative(scope.get("path", "/"))
        if path in OPEN_PATHS or path.startswith(OPEN_PREFIXES):
            await self.app(scope, receive, send)
            return
        if self.gate.cookie_valid(_request_cookies(scope).get(COOKIE_NAME)):
            await self.app(scope, receive, send)
            return
        await self._refuse(scope, path)(scope, receive, send)

    def _refuse(self, scope: Dict[str, Any], path: str) -> Response:
        login_url = f"{self.root_path}/login"
        if _header(scope, b"hx-request"):
            # htmx follows HX-Redirect whatever the status is
            return Response("Sign in first.", status_code=401, headers={"HX-Redirect": login_url})
        accept = _header(scope, b"accept")
        if "application/json" in accept and "text/html" not in accept:
            return JSONResponse({"detail": "Sign in first."}, status_code=401)
        if scope.get("method") in ("GET", "HEAD"):
            query = scope.get("query_string", b"").decode("latin-1")
            target = f"{self.root_path}{path}" + (f"?{query}" if query else "")
            return RedirectResponse(f"{login_url}?next={quote(target, safe='')}", status_code=303)
        return Response("Sign in first.", status_code=401)
