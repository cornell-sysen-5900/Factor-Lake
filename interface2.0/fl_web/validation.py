"""
Strict allowlist validation and WRDS Lambda job construction.

Produces request payloads identical to `src/wrds_jobs.build_wrds_job`
(verified byte-for-byte in `tests/test_parity.py`).
"""

import inspect
import math
import re
from typing import Any, Dict, List, Optional

from fl_web import catalog

_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


class ValidationError(ValueError):
    """Raised when a user request fails allowlist or range validation."""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def holds_whole_filter(top_pct: Optional[float], top_n: Optional[int]) -> bool:
    return top_n is None and top_pct is not None and float(top_pct) >= 100.0


def validate_gics_filter(gics_filter: Any) -> Dict[str, Any]:
    if not isinstance(gics_filter, dict) or set(gics_filter) != {"level", "codes"}:
        raise ValidationError("gics_filter must contain exactly 'level' and 'codes'.")
    level = gics_filter["level"]
    if level not in catalog.GICS_LEVEL_ORDER:
        raise ValidationError(f"Unsupported GICS level: {level!r}.")
    raw_codes = gics_filter["codes"]
    if not isinstance(raw_codes, list) or not raw_codes:
        raise ValidationError("gics_filter.codes must be a non-empty list of valid GICS codes.")
    allowed = catalog.GICS_TABLES[level]
    codes: List[int] = []
    for c in raw_codes:
        if isinstance(c, bool) or not isinstance(c, int) or c not in allowed:
            raise ValidationError(f"Unknown GICS {level} code: {c!r}.")
        codes.append(c)
    return {"level": level, "codes": sorted(set(codes))}


def normalize_vol_target(value: Any) -> Optional[Dict[str, Any]]:
    """
    A job's volatility targeting, normalized (floats, an int window) so equal settings give
    the same job and the same saved-result ID; None when it is off. The rules and the
    messages are src/wrds_vol_target.job_vol_target's.
    """
    if value is None:
        return None
    fields = catalog.VOL_TARGET_FIELDS
    if not isinstance(value, dict):
        raise ValidationError("vol_target must be an object with " + ", ".join(fields) + ".")
    if missing := [k for k in fields if k not in value]:
        raise ValidationError(f"vol_target is missing {missing}.")
    if unknown := [k for k in value if k not in fields]:
        raise ValidationError(f"vol_target has unknown fields {unknown}.")
    target, window, estimator = value["target_pct"], value["window_days"], value["estimator"]
    leverage, spread = value["max_leverage"], value["borrow_spread_bps"]
    low, high = catalog.VOL_TARGET_MIN_PCT, catalog.VOL_TARGET_MAX_PCT
    if not _is_number(target) or not low <= target <= high:
        raise ValidationError(f"The target volatility must be from {low:g}% to {high:g}% a year, not {target!r}.")
    if not _is_number(window) or float(window) not in catalog.VOL_WINDOW_LABELS:
        raise ValidationError(
            f"The estimation window must be one of {list(catalog.VOL_WINDOW_LABELS)} trading days, not {window!r}.")
    if not isinstance(estimator, str) or estimator not in catalog.VOL_ESTIMATOR_LABELS:
        raise ValidationError(
            f"The estimator must be one of {list(catalog.VOL_ESTIMATOR_LABELS)}, not {estimator!r}.")
    if not _is_number(leverage) or float(leverage) not in catalog.VOL_MAX_LEVERAGES:
        raise ValidationError(
            f"The leverage cap must be one of {list(catalog.VOL_MAX_LEVERAGES)}, not {leverage!r}.")
    if not _is_number(spread) or not 0 <= spread <= catalog.VOL_MAX_BORROW_SPREAD_BPS:
        raise ValidationError(
            f"The borrowing spread must be from 0 to {catalog.VOL_MAX_BORROW_SPREAD_BPS:g} bps a year, "
            f"not {spread!r}.")
    return {"target_pct": float(target), "window_days": int(window), "estimator": estimator,
            "max_leverage": float(leverage), "borrow_spread_bps": float(spread)}


def validate_and_build_wrds_job(
    *,
    kind: str = "backtest",
    factors: List[str],
    factor_directions: Dict[str, str],
    frequency: str = catalog.WRDS_DEFAULT_FREQUENCY,
    start_year: int = catalog.WRDS_FIRST_YEAR,
    end_year: int = catalog.WRDS_LAST_YEAR,
    initial_aum: float = 1000.0,
    use_market_cap_weight: bool = False,
    use_rank_weight: bool = False,
    factor_combination: str = "mixing",
    restrict_fossil_fuels: bool = False,
    selected_sectors: Optional[List[str]] = None,
    gics_filter: Optional[Dict[str, Any]] = None,
    top_pct: Optional[float] = catalog.DEFAULT_TOP_PCT,
    top_n: Optional[int] = None,
    trading_cost_bps: float = 0.0,
    liquidity_limit: Optional[float] = None,
    vol_target: Optional[Dict[str, Any]] = None,
    cohort_pct: Optional[float] = None,
    rebalance_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validates every field against strict allowlists and returns the exact WRDS
    Lambda job JSON matching `src/wrds_jobs.build_wrds_job`.
    """
    if kind not in ("backtest", "cohort", "ranked"):
        raise ValidationError(f"Unsupported job kind: {kind!r}.")
    if frequency not in catalog.WRDS_FREQUENCIES:
        raise ValidationError(f"Unsupported frequency: {frequency!r}.")
    if factor_combination not in catalog.FACTOR_COMBINATIONS:
        raise ValidationError(f"Unsupported factor combination: {factor_combination!r}.")

    if isinstance(start_year, bool) or not isinstance(start_year, int):
        raise ValidationError("start_year must be an integer.")
    if isinstance(end_year, bool) or not isinstance(end_year, int):
        raise ValidationError("end_year must be an integer.")
    if not (catalog.WRDS_FIRST_YEAR <= start_year <= catalog.WRDS_LAST_YEAR):
        raise ValidationError(f"start_year must be between {catalog.WRDS_FIRST_YEAR} and {catalog.WRDS_LAST_YEAR}.")
    if not (catalog.WRDS_FIRST_YEAR <= end_year <= catalog.WRDS_LAST_YEAR):
        raise ValidationError(f"end_year must be between {catalog.WRDS_FIRST_YEAR} and {catalog.WRDS_LAST_YEAR}.")
    if start_year > end_year:
        raise ValidationError("start_year must not exceed end_year.")

    if not _is_number(initial_aum) or float(initial_aum) <= 0 or float(initial_aum) > 1_000_000_000.0:
        raise ValidationError("initial_aum must be greater than $0 and at most $1,000,000,000.")

    if not isinstance(use_market_cap_weight, bool) or not isinstance(restrict_fossil_fuels, bool):
        raise ValidationError("Boolean flags must be true or false.")
    if not isinstance(use_rank_weight, bool):
        raise ValidationError("use_rank_weight must be true or false.")
    if use_rank_weight and use_market_cap_weight:
        raise ValidationError("Choose one weighting: market cap or rank, not both.")

    # Hold size rules
    effective_top_n = top_n if kind != "cohort" else None
    effective_top_pct: Optional[float] = catalog.DEFAULT_TOP_PCT if kind == "cohort" else top_pct
    if effective_top_n is not None:
        if isinstance(effective_top_n, bool) or not isinstance(effective_top_n, int) or effective_top_n < 1:
            raise ValidationError("top_n must be a whole number >= 1.")
        effective_top_pct = None
    else:
        if effective_top_pct is None:
            effective_top_pct = catalog.DEFAULT_TOP_PCT
        if not _is_number(effective_top_pct) or not (0.0 < float(effective_top_pct) <= 100.0):
            raise ValidationError("top_pct must be above 0 and at most 100.")
        effective_top_pct = float(effective_top_pct)

    # Factors allowlist (accepts either WRDS column names or UI display labels)
    if not isinstance(factors, list):
        raise ValidationError("factors must be a list.")
    resolved_cols: List[str] = []
    resolved_dirs: Dict[str, str] = {}
    resolved_labels: Dict[str, str] = {}
    for item in factors:
        if item in catalog.WRDS_FACTOR_METADATA:
            col = catalog.WRDS_FACTOR_METADATA[item]["column"]
            label = item
            direction = factor_directions.get(item, factor_directions.get(col, "top"))
        elif item in catalog.COLUMN_TO_LABEL:
            col = item
            label = catalog.COLUMN_TO_LABEL[item]
            direction = factor_directions.get(col, factor_directions.get(label, "top"))
        else:
            raise ValidationError(f"Unsupported WRDS factor: {item!r}.")
        if col in resolved_dirs:
            raise ValidationError(f"Duplicate factor: {label!r}.")
        if direction not in ("top", "bottom"):
            raise ValidationError(f"Invalid direction for {label}: {direction!r}.")
        resolved_cols.append(col)
        resolved_dirs[col] = direction
        resolved_labels[col] = label

    if not resolved_cols and use_rank_weight:
        raise ValidationError("Rank weighting needs at least one factor to rank the stocks by.")
    if not resolved_cols and (kind == "cohort" or not holds_whole_filter(effective_top_pct, effective_top_n)):
        raise ValidationError("Select at least one factor (unless holding 100% of the filter).")

    # Sectors / GICS filter
    norm_sectors: List[str] = []
    if selected_sectors:
        for sec in selected_sectors:
            if sec not in catalog.WRDS_SECTORS:
                raise ValidationError(f"Unsupported WRDS sector: {sec!r}.")
        norm_sectors = sorted(set(selected_sectors))

    norm_gics: Optional[Dict[str, Any]] = None
    if gics_filter is not None:
        norm_gics = validate_gics_filter(gics_filter)
        if norm_sectors:
            raise ValidationError("Specify either gics_filter or selected_sectors, not both.")

    # Trading cost
    if not _is_number(trading_cost_bps) or not (0.0 <= float(trading_cost_bps) <= catalog.MAX_TRADING_COST_BPS):
        raise ValidationError(f"trading_cost_bps must be between 0 and {catalog.MAX_TRADING_COST_BPS}.")

    # Liquidity limit
    norm_liquidity: Optional[float] = None
    if liquidity_limit is not None:
        if not _is_number(liquidity_limit) or float(liquidity_limit) not in catalog.LIQUIDITY_LIMITS:
            raise ValidationError(f"liquidity_limit must be one of {catalog.LIQUIDITY_LIMITS} or omitted.")
        if kind != "backtest":
            raise ValidationError("liquidity_limit is only valid for backtest jobs.")
        norm_liquidity = float(liquidity_limit)

    # Volatility targeting: backtests only, and not with a liquidity limit
    norm_vol_target = normalize_vol_target(vol_target)
    if norm_vol_target is not None:
        if kind != "backtest":
            raise ValidationError("vol_target is only for backtests.")
        if norm_liquidity is not None:
            raise ValidationError("Volatility targeting and a liquidity limit cannot be combined yet: choose one.")

    # Cohort / Ranked specifics
    norm_cohort: Optional[float] = None
    if kind == "cohort":
        if not _is_number(cohort_pct) or not (0.0 < float(cohort_pct) <= 50.0):
            raise ValidationError("cohort_pct must be above 0 and at most 50.")
        norm_cohort = float(cohort_pct)

    norm_rebal: Optional[str] = None
    if kind == "ranked":
        if not isinstance(rebalance_date, str) or not _MONTH_RE.match(rebalance_date):
            raise ValidationError("rebalance_date must be formatted as YYYY-MM.")
        norm_rebal = rebalance_date

    job: Dict[str, Any] = {
        "kind": kind,
        "data_mode": "wrds",
        "wrds_job_version": catalog.WRDS_JOB_VERSION,
        "factors": resolved_cols,
        "factor_directions": resolved_dirs,
        "factor_labels": resolved_labels,
        "frequency": frequency,
        "start_year": start_year,
        "end_year": end_year,
        "initial_aum": float(initial_aum),
        "top_pct": effective_top_pct,
        "use_market_cap_weight": use_market_cap_weight,
        "factor_combination": factor_combination,
        "restrict_fossil_fuels": restrict_fossil_fuels,
        "selected_sectors": norm_sectors,
        "cohort_pct": norm_cohort,
        "rebalance_date": norm_rebal,
    }
    if norm_gics is not None:
        job["gics_filter"] = norm_gics
    if effective_top_n is not None:
        job["top_n"] = effective_top_n
    if norm_liquidity is not None:
        job["liquidity_limit"] = norm_liquidity
    if use_rank_weight:
        # Only rank weighted jobs have the key, so other jobs keep their saved-result IDs
        job["use_rank_weight"] = True
    if norm_vol_target is not None:
        # Only jobs with volatility targeting have the key, so every other job keeps its ID
        job["vol_target"] = norm_vol_target
    if kind != "ranked" and float(trading_cost_bps) > 0:
        job["trading_cost_bps"] = float(trading_cost_bps)
    return job


# Fields a JSON request may have besides the job's own (POST /runs)
REQUEST_ONLY_FIELDS = ("name", "note")


def build_job_from_request(body: Any) -> Dict[str, Any]:
    """
    The WRDS job of a JSON request body (POST /runs). Every problem is a ValidationError
    with a message for the caller: a body that is not an object, unknown or missing fields,
    and fields of the wrong type. 'name' and 'note' are allowed and ignored here.
    """
    if not isinstance(body, dict):
        raise ValidationError("The request body must be a JSON object.")
    parameters = inspect.signature(validate_and_build_wrds_job).parameters
    fields = {k: v for k, v in body.items() if k not in REQUEST_ONLY_FIELDS}
    if unknown := sorted(k for k in fields if k not in parameters):
        raise ValidationError(f"Unknown field(s): {', '.join(unknown)}. Allowed fields: {', '.join(parameters)}.")
    required = [name for name, p in parameters.items() if p.default is inspect.Parameter.empty]
    if missing := [name for name in required if name not in fields]:
        raise ValidationError(f"Missing required field(s): {', '.join(missing)}.")
    if not isinstance(fields["factor_directions"], dict):
        raise ValidationError('factor_directions must be an object, for example {"ROE": "top"}.')
    return validate_and_build_wrds_job(**fields)
