"""
The user's settings, kept in the browser instead of in the server's memory.

A Lambda function runs in several containers that share no memory, so settings held in a
server-side session showed up on one container and not on the next. The settings now
travel with every request in one signed cookie, and any container gives the same page.

The cookie holds the sidebar settings, the selected factors, the next run's name and note,
and the IDs of the user's recent runs, opened analyses and Compare slots. It never holds
results: those are read from S3 by ID.

Format: compact JSON (only the values that differ from the defaults), zlib-compressed,
base64url, then "." and an HMAC-SHA256 signature. With the login on, the signing key is
derived from the password. Without a login there is no secret to derive it from, so a
fixed key is used and the signature then only catches a damaged cookie. That is safe
because sanitize() checks every value on the way in, whatever the signature says, and the
cookie holds nothing but the user's own choices and IDs they could type themselves.
"""

import base64
import hashlib
import hmac
import json
import math
import re
import zlib
from typing import Any, Dict, List, Optional

from fl_web import catalog

COOKIE_NAME = "fl_state"
STATE_VERSION = 1
# Browsers keep at least 4096 bytes per cookie, name and attributes included
MAX_COOKIE_VALUE_BYTES = 3800
OPEN_KEY = b"factor-lake-interface2-ui-state-v1"
KEY_PURPOSE = b"ui-state-cookie"

MAX_NAME_CHARS = 100
MAX_NOTE_CHARS = 1000
MAX_COMPARE_SLOTS = 4
MAX_ID_CHARS = 80
MAX_TOP_N = 1_000_000_000
MAX_AUM = 1_000_000_000
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# When the state cannot fit in one cookie, these are left out, in this order
DROP_ORDER = ("next_run_note", "next_run_name", "compare_ids", "gics_codes", "saved_run_ids")


def default_state() -> Dict[str, Any]:
    return {
        "frequency": catalog.WRDS_DEFAULT_FREQUENCY,
        "start_year": catalog.WRDS_FIRST_YEAR,
        "end_year": catalog.WRDS_LAST_YEAR,
        "initial_aum": 1000.0,
        "use_market_cap_weight": False,
        "use_rank_weight": False,
        "factor_combination": "mixing",
        "restrict_fossil_fuels": False,
        "sector_filter_enabled": False,
        "gics_level": "sector",
        "gics_codes": [],
        "hold_mode": "pct",  # "pct" | "count"
        "top_pct": catalog.DEFAULT_TOP_PCT,
        "top_n": catalog.DEFAULT_TOP_N,
        "liquidity_limit": None,
        # Volatility targeting: off, with main's defaults ready for when it is turned on
        "vol_target_on": False,
        "vol_target_pct": catalog.DEFAULT_VOL_TARGET["target_pct"],
        "vol_window_days": catalog.DEFAULT_VOL_TARGET["window_days"],
        "vol_estimator": catalog.DEFAULT_VOL_TARGET["estimator"],
        "vol_max_leverage": catalog.DEFAULT_VOL_TARGET["max_leverage"],
        "vol_borrow_spread_bps": catalog.DEFAULT_VOL_TARGET["borrow_spread_bps"],
        "trading_cost_bps": 0,
        "selected_factors": {},  # {label: 'top' | 'bottom'}, in the order they were added
        "next_run_name": "",
        "next_run_note": "",
        "saved_run_ids": [],  # run IDs and opened analysis IDs, newest first
        "compare_ids": ["", ""],
    }


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def sanitize(raw: Any) -> Dict[str, Any]:
    """
    A complete, valid state from anything: every value is checked against the catalog and
    the same limits the sidebar applies, and whatever fails keeps its default.
    """
    state = default_state()
    if not isinstance(raw, dict):
        return state

    if raw.get("frequency") in catalog.WRDS_FREQUENCIES:
        state["frequency"] = raw["frequency"]
    for field in ("start_year", "end_year"):
        year = _number(raw.get(field))
        if year is not None:
            state[field] = int(max(catalog.WRDS_FIRST_YEAR, min(catalog.WRDS_LAST_YEAR, year)))
    if state["start_year"] > state["end_year"]:
        state["end_year"] = state["start_year"]
    aum = _number(raw.get("initial_aum"))
    if aum is not None and 0 < aum <= MAX_AUM:
        state["initial_aum"] = aum

    state["use_rank_weight"] = raw.get("use_rank_weight") is True
    state["use_market_cap_weight"] = raw.get("use_market_cap_weight") is True and not state["use_rank_weight"]
    if raw.get("factor_combination") in catalog.FACTOR_COMBINATIONS:
        state["factor_combination"] = raw["factor_combination"]
    state["restrict_fossil_fuels"] = raw.get("restrict_fossil_fuels") is True
    state["sector_filter_enabled"] = raw.get("sector_filter_enabled") is True

    if raw.get("gics_level") in catalog.GICS_LEVEL_ORDER:
        state["gics_level"] = raw["gics_level"]
    allowed = catalog.GICS_TABLES.get(state["gics_level"], {})
    codes: List[int] = []
    for code in raw.get("gics_codes") if isinstance(raw.get("gics_codes"), list) else []:
        if isinstance(code, int) and not isinstance(code, bool) and code in allowed and code not in codes:
            codes.append(code)
    state["gics_codes"] = codes

    if raw.get("hold_mode") in ("pct", "count"):
        state["hold_mode"] = raw["hold_mode"]
    top_pct = _number(raw.get("top_pct"))
    if top_pct is not None and 0 < top_pct <= 100:
        state["top_pct"] = top_pct
    top_n = _number(raw.get("top_n"))
    if top_n is not None and top_n.is_integer() and 1 <= top_n <= MAX_TOP_N:
        state["top_n"] = int(top_n)
    limit = _number(raw.get("liquidity_limit"))
    if limit is not None and limit in catalog.LIQUIDITY_LIMITS:
        state["liquidity_limit"] = limit
    state["vol_target_on"] = raw.get("vol_target_on") is True
    target = _number(raw.get("vol_target_pct"))
    if target is not None and catalog.VOL_TARGET_MIN_PCT <= target <= catalog.VOL_TARGET_MAX_PCT:
        state["vol_target_pct"] = target
    window = _number(raw.get("vol_window_days"))
    if window is not None and window in catalog.VOL_WINDOW_LABELS:
        state["vol_window_days"] = int(window)
    if isinstance(raw.get("vol_estimator"), str) and raw["vol_estimator"] in catalog.VOL_ESTIMATOR_LABELS:
        state["vol_estimator"] = raw["vol_estimator"]
    leverage = _number(raw.get("vol_max_leverage"))
    if leverage is not None and leverage in catalog.VOL_MAX_LEVERAGES:
        state["vol_max_leverage"] = leverage
    spread = _number(raw.get("vol_borrow_spread_bps"))
    if spread is not None and 0 <= spread <= catalog.VOL_MAX_BORROW_SPREAD_BPS:
        state["vol_borrow_spread_bps"] = spread
    bps = _number(raw.get("trading_cost_bps"))
    if bps is not None:
        state["trading_cost_bps"] = int(max(0, min(catalog.MAX_TRADING_COST_BPS, bps)))

    factors = raw.get("selected_factors")
    if isinstance(factors, dict):
        state["selected_factors"] = {
            label: direction for label, direction in factors.items()
            if label in catalog.WRDS_FACTOR_METADATA and direction in ("top", "bottom")
        }

    if isinstance(raw.get("next_run_name"), str):
        state["next_run_name"] = raw["next_run_name"][:MAX_NAME_CHARS]
    if isinstance(raw.get("next_run_note"), str):
        state["next_run_note"] = raw["next_run_note"][:MAX_NOTE_CHARS]

    saved: List[str] = []
    for run_id in raw.get("saved_run_ids") if isinstance(raw.get("saved_run_ids"), list) else []:
        if isinstance(run_id, str) and RUN_ID_RE.match(run_id) and run_id not in saved:
            saved.append(run_id)
    state["saved_run_ids"] = saved[: catalog.MAX_SAVED_RUNS]

    slots = raw.get("compare_ids")
    if isinstance(slots, list):
        slots = [s.strip()[:MAX_ID_CHARS] for s in slots if isinstance(s, str)][:MAX_COMPARE_SLOTS]
        state["compare_ids"] = (slots + ["", ""])[:2] if len(slots) < 2 else slots
    return state


def signing_key(login_gate: Any = None) -> bytes:
    """The cookie's signing key: derived from the login password when there is one, else the fixed key."""
    if login_gate is not None:
        return login_gate.derive_key(KEY_PURPOSE)
    return OPEN_KEY


def _signature(body: str, key: bytes) -> str:
    digest = hmac.new(key, body.encode("ascii"), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _pack(changed: Dict[str, Any], key: bytes) -> str:
    text = json.dumps({"v": STATE_VERSION, **changed}, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    # sort_keys orders the top level; the factors keep their own order as a list of pairs
    body = base64.urlsafe_b64encode(zlib.compress(text.encode("utf-8"), 9)).decode("ascii").rstrip("=")
    return f"{body}.{_signature(body, key)}"


def encode(state: Dict[str, Any], key: bytes) -> str:
    """
    The cookie value for a state. The same state always gives the same value. A state too
    large for one cookie loses the note first, then the other DROP_ORDER fields; the
    settings and the factors are never dropped.
    """
    defaults = default_state()
    changed = {name: value for name, value in sanitize(state).items() if value != defaults[name]}
    if "selected_factors" in changed:
        changed["selected_factors"] = [[label, direction] for label, direction in changed["selected_factors"].items()]
    value = _pack(changed, key)
    for name in DROP_ORDER:
        if len(value) <= MAX_COOKIE_VALUE_BYTES:
            break
        changed.pop(name, None)
        value = _pack(changed, key)
    return value


def decode(value: Optional[str], key: bytes) -> Optional[Dict[str, Any]]:
    """The state a cookie value holds, sanitized; None when it is absent, damaged or not signed with `key`."""
    if not value or not value.isascii():
        return None
    body, _, signature = value.partition(".")
    if not body or not signature or not hmac.compare_digest(signature, _signature(body, key)):
        return None
    try:
        padded = body + "=" * (-len(body) % 4)
        raw = json.loads(zlib.decompress(base64.urlsafe_b64decode(padded)).decode("utf-8"))
    except (ValueError, zlib.error):
        return None
    if not isinstance(raw, dict) or raw.get("v") != STATE_VERSION:
        return None
    factors = raw.get("selected_factors")
    if isinstance(factors, list):
        raw["selected_factors"] = {
            pair[0]: pair[1] for pair in factors
            if isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
        }
    return sanitize(raw)

