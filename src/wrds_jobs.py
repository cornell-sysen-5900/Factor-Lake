"""
PROJECT: Factor-Lake Portfolio Analysis
MODULE: src/wrds_jobs.py
PURPOSE: Describes a WRDS backtest as plain JSON inputs, validates it, and versions its code.
VERSION: 1.0.0

A WRDS job is built by the app and run by the Lambda (src/wrds_service.py); see
DOCS/WRDS_MODE_DESIGN.md, section 5. It always has data_mode 'wrds', which Legacy
jobs (src/backtest_jobs.py) never have, so the two can never share a cache key.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .backtest_jobs import add_trading_cost, code_version
from .trading_costs import describe_trading_cost, job_trading_cost, validate_trading_cost_bps
from .wrds_calendar import FREQUENCIES, period_boundaries
from .wrds_engine import DEFAULT_TOP_PCT, FACTOR_COMBINATIONS, hold_rule, holds_whole_filter
from .wrds_factors import WRDS_FACTOR_COLUMNS
from .wrds_gics import describe_gics_filter, job_gics_filter, sector_codes, validate_gics_filter
from .wrds_liquidity import describe_liquidity_limit, job_liquidity_limit
from .wrds_vol_target import describe_vol_target, job_vol_target

WRDS_JOB_KINDS = ('backtest', 'cohort', 'ranked')
WRDS_JOB_VERSION = 1
# Every key of a WRDS job (see build_wrds_job)
WRDS_JOB_FIELDS = ('kind', 'data_mode', 'wrds_job_version', 'factors', 'factor_directions', 'factor_labels',
                   'frequency', 'start_year', 'end_year', 'initial_aum', 'top_pct', 'use_market_cap_weight',
                   'factor_combination', 'restrict_fossil_fuels', 'selected_sectors', 'cohort_pct',
                   'rebalance_date')
# Keys a WRDS job has only when they are set: trading_cost_bps, for backtests and cohorts
# above 0 bps (see src/backtest_jobs.OPTIONAL_JOB_FIELDS), and gics_filter, the GICS filter
# {'level', 'codes'} (src/wrds_gics.py). Jobs without them keep the shape and cache key
# they had before. Older jobs filter by sector with selected_sectors (GICS sector names);
# a job has selected_sectors or gics_filter, not both. top_n, the number of stocks each
# selection holds, is there only when it is chosen instead of top_pct; top_pct is then None.
# liquidity_limit (src/wrds_liquidity.LIQUIDITY_LIMITS, percent of daily volume) is there only
# for backtests with a limit: a job with no limit has no such key. use_rank_weight (true) is
# there only for rank weighted jobs, so equal and market cap weighted jobs keep their keys.
# vol_target (src/wrds_vol_target.job_vol_target: target_pct, window_days, estimator,
# max_leverage, borrow_spread_bps) is there only for backtests with volatility targeting.
WRDS_OPTIONAL_JOB_FIELDS = ('trading_cost_bps', 'gics_filter', 'top_n', 'liquidity_limit', 'use_rank_weight',
                            'vol_target')
# The weighting options, as the app and results name them
EQUAL_WEIGHTED, MARKET_CAP_WEIGHTED, RANK_WEIGHTED = 'Equal Weighted', 'Market Cap Weighted', 'Rank Weighted'
# Top % of a WRDS backtest unless another is chosen (settings' top_pct or top_n), and always of
# a cohort comparison's job (it holds cohort_pct, so its key does not depend on the choice)
WRDS_TOP_PCT = DEFAULT_TOP_PCT

# Source files whose code decides a WRDS result: part of its cache key. Legacy's
# ENGINE_SOURCES are kept separate, so changing WRDS code never recomputes Legacy results.
WRDS_ENGINE_SOURCES = (
    'backtest_jobs.py', 'factor_risk.py', 'performance_metrics.py', 's3_client.py', 'trading_costs.py',
    'wrds_calendar.py', 'wrds_data.py', 'wrds_engine.py', 'wrds_factors.py', 'wrds_gics.py', 'wrds_holdings.py',
    'wrds_jobs.py', 'wrds_liquidity.py', 'wrds_service.py', 'wrds_vol_target.py',
)

_MONTH = re.compile(r'^\d{4}-(0[1-9]|1[0-2])$')


def wrds_code_version() -> str:
    """Hash of the WRDS engine's source files (WRDS_ENGINE_SOURCES)."""
    return code_version(sources=WRDS_ENGINE_SOURCES)


def is_wrds_job(job: Dict[str, Any]) -> bool:
    return isinstance(job, dict) and job.get('data_mode') == 'wrds'


def build_wrds_job(kind: str, factors: List[str], factor_directions: Dict[str, str], settings: Dict[str, Any],
                   factor_labels: Optional[Dict[str, str]] = None, cohort_pct: Optional[float] = None,
                   rebalance_date: Optional[str] = None) -> Dict[str, Any]:
    """
    Builds a WRDS job from the app's run inputs (factor columns, their directions and
    display labels, and the WRDS sidebar settings).

    Values are normalized (ints, floats, sorted sectors) so equal inputs always give an
    identical job and therefore the same cache key. Factor order is kept.
    settings['trading_cost_bps'] is added to backtests and cohorts only when it is not 0;
    ranked lists have no returns, so they never have it (and keep their cache keys).
    settings['gics_filter'] ({'level', 'codes'}) is added when it is set.
    How many stocks it holds: settings['top_n'] when set (the job's top_pct is then None),
    else settings['top_pct'] (default 10), so a job at the default 10% is exactly as before.
    A cohort job always has top_pct 10, since it holds cohort_pct instead.
    settings['liquidity_limit'] is added to backtests only, when it is set (cohorts and
    ranked lists do not size positions by the portfolio's value).
    settings['use_rank_weight'] is added (as true) only when it is set.
    settings['vol_target'] is added, normalized, to backtests only, when it is set.
    """
    labels = factor_labels or {}
    factors = list(factors)
    top_n = settings.get('top_n') if kind != 'cohort' else None
    top_pct = settings.get('top_pct', WRDS_TOP_PCT) if kind != 'cohort' else WRDS_TOP_PCT
    job = {
        'kind': kind,
        'data_mode': 'wrds',
        'wrds_job_version': WRDS_JOB_VERSION,
        'factors': factors,
        'factor_directions': {f: factor_directions.get(f, 'top') for f in factors},
        'factor_labels': {f: labels.get(f, f) for f in factors},
        'frequency': settings.get('frequency'),
        'start_year': int(settings['start_year']),
        'end_year': int(settings['end_year']),
        'initial_aum': float(settings['initial_aum']),
        'top_pct': None if top_n is not None else float(top_pct) if _is_number(top_pct) else top_pct,
        'use_market_cap_weight': bool(settings.get('use_market_cap_weight', False)),
        'factor_combination': settings.get('factor_combination', 'mixing'),
        'restrict_fossil_fuels': bool(settings.get('restrict_fossil_fuels', False)),
        'selected_sectors': sorted(settings.get('selected_sectors') or []),
        'cohort_pct': float(cohort_pct) if kind == 'cohort' and cohort_pct is not None else None,
        'rebalance_date': rebalance_date if kind == 'ranked' else None,
    }
    if settings.get('gics_filter'):
        job['gics_filter'] = {'level': settings['gics_filter']['level'],
                              'codes': sorted(settings['gics_filter']['codes'])}
    if top_n is not None:
        whole = _is_number(top_n) and float(top_n).is_integer()
        job['top_n'] = int(top_n) if whole else top_n
    if kind == 'backtest' and settings.get('liquidity_limit') is not None:
        limit = settings['liquidity_limit']
        job['liquidity_limit'] = float(limit) if _is_number(limit) else limit
    if settings.get('use_rank_weight'):
        job['use_rank_weight'] = True
    if kind == 'backtest' and settings.get('vol_target') is not None:
        job['vol_target'] = job_vol_target(settings['vol_target'])
    if kind != 'ranked':
        add_trading_cost(job, settings)
    validate_wrds_job(job)
    return job


def validate_wrds_job(job: Dict[str, Any]) -> None:
    """Raises ValueError with a readable message when a WRDS job cannot be run."""
    if not isinstance(job, dict):
        raise ValueError("A WRDS backtest request must be a JSON object.")
    if missing := [k for k in WRDS_JOB_FIELDS if k not in job]:
        raise ValueError(f"The WRDS backtest request is missing {missing}.")
    if unknown := [k for k in job if k not in WRDS_JOB_FIELDS + WRDS_OPTIONAL_JOB_FIELDS]:
        raise ValueError(f"The WRDS backtest request has unknown fields {unknown}.")
    if job['data_mode'] != 'wrds':
        raise ValueError("A WRDS backtest request needs data_mode 'wrds'.")
    if job['wrds_job_version'] != WRDS_JOB_VERSION:
        raise ValueError(f"wrds_job_version {job['wrds_job_version']} is not supported (expected {WRDS_JOB_VERSION}).")
    if job['kind'] not in WRDS_JOB_KINDS:
        raise ValueError(f"kind must be one of {WRDS_JOB_KINDS}, not '{job['kind']}'.")

    if 'top_n' in job:
        if job['top_pct'] is not None:
            raise ValueError("A job holds either top_pct or top_n of the stocks, not both (top_pct must be null).")
        if not isinstance(job['top_n'], int) or isinstance(job['top_n'], bool) or job['top_n'] < 1:
            raise ValueError("top_n must be a whole number of at least 1.")
    elif not _is_number(job['top_pct']) or not 0 < job['top_pct'] <= 100:
        raise ValueError("top_pct must be above 0 and at most 100.")
    factors = job['factors']
    if not isinstance(factors, list):
        raise ValueError("factors must be a list.")
    if not factors and job.get('use_rank_weight'):
        raise ValueError("Rank weighting needs at least one factor to rank the stocks by.")
    if not factors and (job['kind'] == 'cohort' or not holds_whole_filter(job['top_pct'], job.get('top_n'))):
        raise ValueError("A backtest needs at least one factor, unless it holds every stock in the filter "
                         "(top_pct 100).")
    if len(set(factors)) != len(factors):
        raise ValueError("Each factor can be chosen only once.")
    if bad := [f for f in factors if f not in WRDS_FACTOR_COLUMNS]:
        raise ValueError(f"Not WRDS factors: {bad}.")
    if set(job['factor_directions']) != set(factors) or set(job['factor_labels']) != set(factors):
        raise ValueError("factor_directions and factor_labels must have exactly the job's factors.")
    if bad := [d for d in job['factor_directions'].values() if d not in ('top', 'bottom')]:
        raise ValueError(f"Factor directions must be 'top' or 'bottom', not {bad}.")
    if bad := [v for v in job['factor_labels'].values() if not isinstance(v, str) or not v]:
        raise ValueError(f"Factor labels must be text, not {bad}.")

    if job['frequency'] not in FREQUENCIES:
        raise ValueError(f"frequency must be one of {FREQUENCIES}, not '{job['frequency']}'.")
    for key in ('start_year', 'end_year'):
        if not isinstance(job[key], int) or isinstance(job[key], bool):
            raise ValueError(f"{key} must be a whole number.")
    months = period_boundaries(job['frequency'], job['start_year'], job['end_year'])   # readable ValueError
    if not _is_number(job['initial_aum']) or job['initial_aum'] <= 0:
        raise ValueError("Initial AUM must be greater than $0.")
    for key in ('use_market_cap_weight', 'restrict_fossil_fuels'):
        if not isinstance(job[key], bool):
            raise ValueError(f"{key} must be true or false.")
    if job['factor_combination'] not in FACTOR_COMBINATIONS:
        raise ValueError(f"factor_combination must be one of {FACTOR_COMBINATIONS}, not '{job['factor_combination']}'.")
    sectors = job['selected_sectors']
    if not isinstance(sectors, list) or sectors != sorted(set(sectors)):
        raise ValueError("selected_sectors must be a sorted list without repeats.")
    sector_codes(sectors)                                               # readable ValueError
    if 'gics_filter' in job:
        validate_gics_filter(job['gics_filter'])
        if sectors:
            raise ValueError("A job has either gics_filter or selected_sectors, not both.")

    if job['kind'] == 'cohort':
        if not _is_number(job['cohort_pct']) or not 0 < job['cohort_pct'] <= 50:
            raise ValueError("A cohort comparison needs cohort_pct above 0 and at most 50.")
    elif job['cohort_pct'] is not None:
        raise ValueError("cohort_pct is only for cohort comparisons.")
    if job['kind'] == 'ranked':
        date = job['rebalance_date']
        if not isinstance(date, str) or not _MONTH.match(date):
            raise ValueError("A ranked list needs rebalance_date as 'YYYY-MM'.")
        if date not in months[:-1]:
            raise ValueError(f"{date} is not a rebalance month of this backtest "
                             f"({months[0]} to {months[-2]}, {job['frequency']}).")
    elif job['rebalance_date'] is not None:
        raise ValueError("rebalance_date is only for ranked lists.")
    if 'trading_cost_bps' in job:
        validate_trading_cost_bps(job['trading_cost_bps'])
        if job['kind'] == 'ranked':
            raise ValueError("trading_cost_bps is only for backtests and cohort comparisons.")
    if 'liquidity_limit' in job:
        if job_liquidity_limit(job['liquidity_limit']) is None:          # readable ValueError otherwise
            raise ValueError("A job without a liquidity limit has no liquidity_limit field.")
        if job['kind'] != 'backtest':
            raise ValueError("liquidity_limit is only for backtests.")
    if 'use_rank_weight' in job:
        if job['use_rank_weight'] is not True:
            raise ValueError("use_rank_weight must be true, or left out for equal or market cap weight.")
        if job['use_market_cap_weight']:
            raise ValueError("Choose one weighting: market cap or rank, not both.")
        if not factors:
            raise ValueError("Rank weighting needs at least one factor to rank the stocks by.")
    if 'vol_target' in job:
        if job_vol_target(job['vol_target']) is None:                    # readable ValueError otherwise
            raise ValueError("A job without volatility targeting has no vol_target field.")
        # Compared as JSON, as the cache key hashes it: 63.0 and 63 are equal in Python, not in JSON
        if json.dumps(job['vol_target'], sort_keys=True) != json.dumps(job_vol_target(job['vol_target']),
                                                                         sort_keys=True):
            raise ValueError("vol_target must be normalized (src/wrds_vol_target.job_vol_target).")
        if job['kind'] != 'backtest':
            raise ValueError("vol_target is only for backtests.")
        if 'liquidity_limit' in job:
            raise ValueError("Volatility targeting and a liquidity limit cannot be combined yet: choose one.")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def engine_arguments(job: Dict[str, Any]) -> Tuple[List[str], Dict[str, str], Dict[str, Any]]:
    """(factors, directions, keyword arguments) of run_wrds_backtest for a validated job."""
    options = {k: job[k] for k in ('frequency', 'start_year', 'end_year', 'initial_aum', 'top_pct',
                                   'use_market_cap_weight', 'factor_combination', 'restrict_fossil_fuels',
                                   'selected_sectors', 'factor_labels')}
    options['trading_cost_bps'] = job_trading_cost(job)
    options['gics_filter'] = job.get('gics_filter')
    options['top_n'] = job.get('top_n')
    options['liquidity_limit'] = job.get('liquidity_limit')
    options['use_rank_weight'] = bool(job.get('use_rank_weight', False))
    options['vol_target'] = job.get('vol_target')
    return list(job['factors']), dict(job['factor_directions']), options


def describe_hold(settings: Dict[str, Any]) -> str:
    """
    How many stocks a job or settings hold: 'Top 10%', 'Top 20 stocks', or 'Every stock in
    the filter (100%)'. Without top_pct or top_n (older settings), the top 10%.
    """
    top_pct, top_n = hold_rule(settings.get('top_pct'), settings.get('top_n'))
    if top_n is not None:
        return f"Top {top_n} stock{'s' if top_n != 1 else ''}"
    return "Every stock in the filter (100%)" if top_pct >= 100 else f"Top {top_pct:g}%"


def describe_weighting(settings: Dict[str, Any]) -> str:
    """'Equal Weighted', 'Market Cap Weighted' or 'Rank Weighted', of a job or settings."""
    if settings.get('use_rank_weight'):
        return RANK_WEIGHTED
    return MARKET_CAP_WEIGHTED if settings.get('use_market_cap_weight') else EQUAL_WEIGHTED


def describe_wrds_job(job: Dict[str, Any]) -> str:
    """One-line summary of a WRDS job, for logs."""
    factors = ', '.join(f"{job['factor_labels'].get(f, f)} ({job['factor_directions'][f]})" for f in job['factors'])
    extra = (f", cohort {job['cohort_pct']:g}%" if job['kind'] == 'cohort'
             else f", ranked {job['rebalance_date']}" if job['kind'] == 'ranked' else '')
    if job_trading_cost(job) > 0:
        extra += f", {describe_trading_cost(job_trading_cost(job))}"
    if gics := job_gics_filter(job.get('gics_filter'), job['selected_sectors']):
        extra += f", {describe_gics_filter(gics)}"
    if job['kind'] != 'cohort' and (job.get('top_n') is not None or job['top_pct'] != WRDS_TOP_PCT):
        extra += f", {describe_hold(job).lower()}"
    if job.get('liquidity_limit') is not None:
        extra += f", liquidity: {describe_liquidity_limit(job['liquidity_limit']).lower()}"
    if job.get('use_rank_weight'):
        extra += ", rank weighted"
    if job.get('vol_target') is not None:
        extra += f", vol target {describe_vol_target(job['vol_target'])}"
    return (f"wrds {job['kind']} {job['frequency']} {job['start_year']}-{job['end_year']} "
            f"{job['factor_combination']}: {factors}{extra}")
