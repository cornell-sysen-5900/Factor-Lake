"""
Strategy JSON export and import (schema_version=1, WRDS mode),
compatible with the repository's `app/strategy_config.py`.
"""

import json
from typing import Any, Dict

from fl_web import catalog
from fl_web.validation import ValidationError, validate_and_build_wrds_job

MAX_FILE_BYTES = 64 * 1024


def export_strategy_json(job: Dict[str, Any], name: str = "", note: str = "") -> str:
    """Builds a validated schema_version=1 WRDS strategy JSON document."""
    settings: Dict[str, Any] = {
        "frequency": job["frequency"],
        "start_year": int(job["start_year"]),
        "end_year": int(job["end_year"]),
        "initial_aum": float(job["initial_aum"]),
        "restrict_fossil_fuels": bool(job["restrict_fossil_fuels"]),
        "use_market_cap_weight": bool(job["use_market_cap_weight"]),
        "factor_combination": job["factor_combination"],
        "sector_filter_enabled": bool(job.get("gics_filter") or job.get("selected_sectors")),
        "selected_sectors": (
            [] if job.get("gics_filter")
            else list(job["selected_sectors"]) if job.get("selected_sectors")
            else None
        ),
        "trading_cost_bps": int(job.get("trading_cost_bps", 0)),
    }
    if job.get("gics_filter"):
        settings["gics_filter"] = job["gics_filter"]
    if job.get("top_n") is not None:
        settings["top_n"] = int(job["top_n"])
    elif job.get("top_pct") is not None and float(job["top_pct"]) != catalog.DEFAULT_TOP_PCT:
        settings["top_pct"] = float(job["top_pct"])
    if job.get("liquidity_limit") is not None:
        settings["liquidity_limit"] = float(job["liquidity_limit"])
    if job.get("use_rank_weight"):
        settings["use_rank_weight"] = True
    if job.get("vol_target") is not None:
        # Only when volatility targeting is on; files without it open with it off
        settings["vol_target"] = dict(job["vol_target"])

    doc = {
        "schema_version": 1,
        "data_mode": "wrds",
        "name": (name or "")[:100],
        "note": (note or "")[:1000],
        "settings": settings,
        "factors": [
            {"column": col, "direction": job["factor_directions"].get(col, "top")}
            for col in job["factors"]
        ],
    }
    return json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False)


def import_strategy_json(raw: bytes) -> Dict[str, Any]:
    """Validates an uploaded strategy JSON file and returns normalized UI state."""
    if len(raw) > MAX_FILE_BYTES:
        raise ValidationError("Strategy files must be at most 64 KB.")
    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValidationError("Invalid JSON. Upload a UTF-8 strategy file exported by Factor-Lake.") from exc

    if not isinstance(doc, dict) or doc.get("schema_version") != 1:
        raise ValidationError("Unsupported schema_version (expected 1).")
    if doc.get("data_mode") != "wrds":
        raise ValidationError("Only WRDS strategy files can be imported for new analyses.")

    s = doc.get("settings")
    if not isinstance(s, dict):
        raise ValidationError("Strategy file is missing settings object.")
    raw_factors = doc.get("factors")
    if not isinstance(raw_factors, list):
        raise ValidationError("Strategy file is missing factors list.")

    cols = []
    dirs: Dict[str, str] = {}
    for entry in raw_factors:
        if not isinstance(entry, dict) or "column" not in entry or "direction" not in entry:
            raise ValidationError("Each factor must specify column and direction.")
        cols.append(entry["column"])
        dirs[entry["column"]] = entry["direction"]

    if "use_rank_weight" in s and s["use_rank_weight"] is not True:
        raise ValidationError("use_rank_weight must be true, or left out.")

    if "vol_target" in s and s["vol_target"] is None:
        raise ValidationError("Leave vol_target out when volatility targeting is off.")

    # Validate via the canonical WRDS job validator
    job = validate_and_build_wrds_job(
        kind="backtest",
        factors=cols,
        factor_directions=dirs,
        frequency=s.get("frequency", catalog.WRDS_DEFAULT_FREQUENCY),
        start_year=s.get("start_year", catalog.WRDS_FIRST_YEAR),
        end_year=s.get("end_year", catalog.WRDS_LAST_YEAR),
        initial_aum=s.get("initial_aum", 1000.0),
        use_market_cap_weight=bool(s.get("use_market_cap_weight", False)),
        use_rank_weight=bool(s.get("use_rank_weight", False)),
        factor_combination=s.get("factor_combination", "mixing"),
        restrict_fossil_fuels=bool(s.get("restrict_fossil_fuels", False)),
        selected_sectors=s.get("selected_sectors") if s.get("sector_filter_enabled") else None,
        gics_filter=s.get("gics_filter") if s.get("sector_filter_enabled") else None,
        top_pct=s.get("top_pct", catalog.DEFAULT_TOP_PCT) if s.get("top_n") is None else None,
        top_n=s.get("top_n"),
        trading_cost_bps=s.get("trading_cost_bps", 0),
        liquidity_limit=s.get("liquidity_limit"),
        vol_target=s.get("vol_target"),
    )
    return {
        "name": str(doc.get("name", ""))[:100],
        "note": str(doc.get("note", ""))[:1000],
        "job": job,
    }
