"""
PROJECT: Factor-Lake Portfolio Analysis
MODULE: app/streamlit_utils.py
PURPOSE: Utility functions for session management, authentication, and data orchestration.
VERSION: 3.4.0
"""

import hmac
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from app import rank_weight_ui
from app.calculation_preview import build_calculation_preview, build_wrds_calculation_preview, wrds_preview
from app.saved_runs import add_saved_run, build_run_label, trading_cost_suffix
from app.streamlit_config import FACTOR_METADATA, MAX_SAVED_RUNS, WRDS_FACTOR_METADATA
from app.wrds_tables import FREQUENCY_LABELS

# The engine as a module, not its functions: tests replace them (e.g. rebalance_portfolio) in src.backtest_engine
from src import backtest_engine
from src.backtest_jobs import build_job
from src.data_standardization import validate_universe
from src.lambda_client import BacktestLambdaClient
from src.s3_client import S3DataManager
from src.saved_analyses import list_saved_analyses, load_saved_analysis
from src.saved_analyses import list_scored_analyses as list_scored
from src.supabase_client import SupabaseManager
from src.trading_costs import job_trading_cost
from src.universe_selection import select_universe
from src.wrds_engine import holds_whole_filter
from src.wrds_holdings import read_holdings_date
from src.wrds_jobs import build_wrds_job
from src.wrds_service import summarize_wrds_job

# Where market data can come from (see get_data_source)
DATA_SOURCES = ('s3', 'supabase')
# How long the shared copy of the market data is reused before it is downloaded again
DATA_CACHE_TTL = timedelta(hours=6)
# Name of the backtest Lambda; when set, backtests run in AWS Lambda (see lambda_backtests_enabled)
BACKTEST_LAMBDA_ENV = 'FACTOR_LAKE_BACKTEST_LAMBDA'

def initialize_environment() -> None:
    """
    Configures the system path and environment variables.

    Ensures the project root is accessible to the Python interpreter and
    loads local environment variables if a .env file is present.
    """
    current_dir = Path(__file__).resolve().parent
    project_root = current_dir.parent

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    if not os.environ.get("STREAMLIT_RUNTIME_ENV"):
        env_path = project_root / '.env'
        if env_path.exists():
            with open(env_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        key, value = line.split('=', 1)
                        # "KEY = value" too: spaces around = are not part of the name or value
                        os.environ.setdefault(key.strip(), value.strip().strip("'\""))

# PASSWORD AUTHENTICATION (currently disabled for open access)
# To re-enable password protection:
# 1. Uncomment the function below
# 2. Uncomment the check_password call in streamlit_app.py
# 3. Ensure 'password' is set in .streamlit/secrets.toml or ADMIN_PASSWORD env var
#
# def check_password(secrets_map: Dict[str, Any]) -> bool:
#     """
#     Implements an HMAC-based authentication gatekeeper.
#
#     Validates user credentials against configured secrets before
#     allowing access to the application logic.
#     """
#     configured_password = secrets_map.get("password") or os.environ.get("ADMIN_PASSWORD")
#     if not configured_password:
#         st.error("Authentication secret is missing. Please check configuration.")
#         return False
#
#     if st.session_state.get("password_correct"):
#         return True
#
#     def validate_input():
#         if hmac.compare_digest(st.session_state.get("pwd_entry", ""), configured_password):
#             st.session_state["password_correct"] = True
#             del st.session_state["pwd_entry"]
#         else:
#             st.session_state["password_correct"] = False
#
#     st.text_input("Administrator Password", type="password", on_change=validate_input, key="pwd_entry")
#     if st.session_state.get("password_correct") == False:
#         st.error("Invalid credentials.")
#     return False
#
# Placeholder function (always returns True when password is disabled)
def check_password(secrets_map: Dict[str, Any]) -> bool:
    """Placeholder for disabled password check. Always returns True for open access."""
    return True

def initialize_session_state() -> None:
    """
    Initializes the global Streamlit session state object.

    Sets default values for data containers, factor selections, and
    analysis results to ensure cross-component stability.
    """
    default_state = {
        'data_loaded': False,
        'raw_data': None,
        'rdata': None,
        'loaded_filters': None,
        'saved_runs': [],
        'next_run_id': 1,
        # Every analysis run or opened in this session (see add_to_history), oldest first
        'analysis_history': [],
    }
    for key, default_value in default_state.items():
        if key not in st.session_state:
            st.session_state[key] = default_value

def get_data_source() -> str:
    """
    Picks where the market data is loaded from.

    FACTOR_LAKE_DATA_SOURCE ("s3" or "supabase") wins when it is set. Otherwise
    S3 is used whenever AWS credentials are configured, and Supabase is the fallback.
    """
    source = os.environ.get('FACTOR_LAKE_DATA_SOURCE', '').strip().lower()
    if source:
        if source not in DATA_SOURCES:
            raise ValueError(f"FACTOR_LAKE_DATA_SOURCE must be one of {DATA_SOURCES}, not '{source}'.")
        return source
    return 's3' if os.environ.get('AWS_ACCESS_KEY_ID') else 'supabase'

def describe_data_source() -> str:
    """Human-readable name of the configured data source, for the sidebar."""
    labels = {'s3': 'AWS S3 (Parquet files)', 'supabase': 'Supabase (Cloud Relational Database)'}
    try:
        return labels[get_data_source()]
    except ValueError as e:
        return f"Misconfigured ({e})"

@st.cache_resource(ttl=DATA_CACHE_TTL, show_spinner=False)
def load_shared_universe(source: str) -> pd.DataFrame:
    """
    Downloads the full universe once and shares it with every user session.

    Loading per session made each visitor wait for (and hold) a separate copy.
    A failed download raises and is not cached, so the next click retries.
    The returned frame is shared between sessions: copy it before modifying it.
    """
    if source == 's3':
        df = S3DataManager().fetch_all_data()
    else:
        df = SupabaseManager().fetch_all_data()
    validate_universe(df, source)
    return df

def load_and_process_data(user_settings: Dict[str, Any]) -> None:
    """
    Orchestrates data fetching and universe filtering.

    Applies ESG restrictions, sector filters, and date constraints
    to the raw dataset retrieved from the configured data source.

    raw_data is shared by every session (st.cache_resource), so it is never
    modified, and it is not copied whole: all filters form one row mask and only
    the kept rows are copied. When nothing is filtered out, rdata shares
    raw_data's columns, so treat rdata as read-only too.
    """
    try:
        if st.session_state.raw_data is None:
            st.session_state.raw_data = load_shared_universe(get_data_source())

        # Year, sector and ESG fossil fuel filters (the backtest Lambda applies the same ones)
        df = select_universe(
            st.session_state.raw_data,
            int(user_settings['start_year']), int(user_settings['end_year']),
            selected_sectors=user_settings.get('selected_sectors'),
            restrict_fossil_fuels=bool(user_settings.get('restrict_fossil_fuels')),
        )

        st.session_state.rdata = df
        st.session_state.loaded_filters = _universe_filters(user_settings)
        st.session_state.loaded_period = (int(user_settings['start_year']), int(user_settings['end_year']))
        st.session_state.data_loaded = True
        st.success(f"Universe Refined: {len(df):,} records prepared.")
    except Exception as e:
        st.error(f"Data Orchestration Error: {str(e)}")

def _universe_filters(user_settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    The sidebar's universe filters, as shown in the Results tab captions; a WRDS run's
    GICS filter (gics_filter) only when it has one.
    """
    gics = user_settings.get('gics_filter')
    return {
        'restrict_fossil_fuels': bool(user_settings.get('restrict_fossil_fuels')),
        'selected_sectors': list(user_settings.get('selected_sectors') or []),
        **({'gics_filter': gics} if gics else {}),
    }

def get_backtest_lambda_name() -> str:
    """The backtest Lambda's name (FACTOR_LAKE_BACKTEST_LAMBDA), or '' when none is configured."""
    return os.environ.get(BACKTEST_LAMBDA_ENV, '').strip()

def lambda_backtests_enabled(user_settings: Dict[str, Any]) -> bool:
    """
    True when backtests run in AWS Lambda: a Lambda is configured and the sidebar's
    "Run backtests in AWS Lambda" switch is on. The app then never downloads the
    market data for a backtest; Lambda reads it from S3 instead.
    """
    return bool(get_backtest_lambda_name()) and bool(user_settings.get('use_lambda', True))

@st.cache_resource(show_spinner=False)
def get_lambda_client(function_name: str):
    """One Lambda client shared by every session."""
    return BacktestLambdaClient(function_name)

def describe_compute(info: Optional[Dict[str, Any]]) -> str:
    """One line on where a result came from, e.g. "computed in AWS Lambda in 8.2 s"."""
    if not info:
        return "computed in this app"
    if info.get('opened'):
        text = "opened from a saved analysis"
        if info.get('computed_at'):
            text += f" (first computed {info['computed_at'].replace('T', ' ').rstrip('Z')} UTC)"
        return text
    if info.get('cached'):
        text = f"returned from the AWS Lambda result cache in {info['round_trip_seconds']:.1f} s"
        if info.get('computed_at'):
            text += f" (first computed {info['computed_at'].replace('T', ' ').rstrip('Z')} UTC)"
    else:
        text = (f"computed in AWS Lambda in {info['round_trip_seconds']:.1f} s "
                f"(backtest {info.get('compute_seconds') or 0:.1f} s)")
    if info.get('delivery') == 's3_link':
        text += ", downloaded from an S3 link"
    return text

def run_cohort(run: Dict[str, Any], cohort_pct: float):
    """
    Top vs bottom cohort portfolio values for a saved run, computed where the run
    was: in Lambda for Lambda runs (run['data'] is None), else locally on the run's data.

    Returns:
        (top values, bottom values, compute info or None for local runs)
    """
    if run.get('data_mode') == 'wrds':
        result, info = _run_wrds_job(run, 'cohort', cohort_pct=cohort_pct)
        return result['top'], result['bottom'], info
    if run.get('data') is not None:
        top, bottom = backtest_engine.run_cohort_comparison(
            data=run['data'],
            selected_factors=run['factors'],
            factor_directions=run['factor_directions'],
            cohort_pct=cohort_pct,
            user_settings=run['settings'],
        )
        return list(top), list(bottom), None

    function_name = run['compute'].get('function_name') or get_backtest_lambda_name()
    if not function_name:
        raise RuntimeError("Cohort comparisons for an opened analysis run in AWS Lambda, "
                           f"and no Lambda is configured ({BACKTEST_LAMBDA_ENV}).")
    job = build_job('cohort', run['factors'], run['factor_directions'], run['settings'],
                    factor_labels=dict(zip(run['factors'], run['factor_labels'])), cohort_pct=cohort_pct)
    result, info = get_lambda_client(function_name).run(job)
    return result['top'], result['bottom'], info

def run_backtest_logic(user_settings: Dict[str, Any],
                       factor_names: List[str],
                       factor_dirs: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """
    Executes the portfolio backtesting engine and saves the run.

    Translates UI-friendly labels to internal database columns, runs the
    backtest, and saves a snapshot of the run (results plus the factors,
    directions, settings and data it used) as the newest entry in
    st.session_state.saved_runs.

    With Lambda backtests on (lambda_backtests_enabled), the inputs are sent to the
    backtest Lambda instead, which reads the data from S3; the run then keeps no data
    (run['data'] is None) and run['compute'] says how the Lambda produced the result.

    Returns:
        The saved run, or None if the run was rejected or failed (nothing is saved).
    """

    factor_labels = [f for f in factor_names if f in FACTOR_METADATA]
    if not factor_labels:
        st.warning("Select at least one factor before running the analysis.")
        return None
    if float(user_settings['initial_aum']) <= 0:
        st.warning("Initial AUM must be greater than $0.")
        return None

    try:
        # Mapping UI labels to internal SQL columns
        internal_factor_cols = [FACTOR_METADATA[f]['column'] for f in factor_labels]
        internal_directions = {
            FACTOR_METADATA[f]['column']: factor_dirs.get(f, 'top')
            for f in factor_labels
        }
        column_labels = {FACTOR_METADATA[f]['column']: f for f in factor_labels}

        if lambda_backtests_enabled(user_settings):
            # AWS Lambda reads the data from S3, filters it like Load Market Data and runs the same engine
            job = build_job('backtest', internal_factor_cols, internal_directions, user_settings,
                            factor_labels=column_labels)
            results, compute = get_lambda_client(get_backtest_lambda_name()).run(job)
            data, universe = None, _universe_filters(user_settings)
        else:
            # Apply current filters again: the sidebar may have changed since loading.
            raw = st.session_state.get('raw_data')
            period = (int(user_settings['start_year']), int(user_settings['end_year']))
            filters_changed = (st.session_state.get('loaded_filters') != _universe_filters(user_settings)
                               or st.session_state.get('loaded_period') != period)
            if raw is not None and filters_changed:
                data = select_universe(
                    raw, int(user_settings['start_year']), int(user_settings['end_year']),
                    selected_sectors=user_settings.get('selected_sectors'),
                    restrict_fossil_fuels=bool(user_settings.get('restrict_fossil_fuels')))
                st.session_state.rdata = data
                st.session_state.loaded_filters = _universe_filters(user_settings)
                st.session_state.loaded_period = period
            else:
                data = st.session_state.rdata
            compute = None
            universe = dict(st.session_state.get('loaded_filters') or {})
            # Portfolio simulation execution
            results = backtest_engine.rebalance_portfolio(
                data,
                internal_factor_cols,
                factor_directions=internal_directions,
                start_year=int(user_settings['start_year']),
                end_year=int(user_settings['end_year']),
                initial_aum=user_settings['initial_aum'],
                benchmark_index=user_settings.get('benchmark_index', 1),
                top_pct=user_settings.get('top_pct', 10.0),
                use_market_cap_weight=user_settings.get('use_market_cap_weight', False),
                delisting_strategy=user_settings.get('delisting_strategy', 'zero_return'),
                factor_combination=user_settings.get('factor_combination', 'mixing'),
                factor_labels=column_labels,
                trading_cost_bps=job_trading_cost(user_settings)
            )
    except Exception as e:
        st.error(f"Backtest Execution Error: {str(e)}")
        return None

    if not results.get('yearly_returns'):
        st.warning(
            "The backtest produced no yearly returns. "
            "Choose an End Year after the Start Year and check the loaded data covers that period."
        )
        return None


    # Save a snapshot so later sidebar/factor changes never alter this run
    run_id = st.session_state.next_run_id
    run = {
        'id': run_id,
        'label': build_run_label(run_id, factor_labels, job_trading_cost(user_settings)),
        'factor_labels': factor_labels,
        'factors': internal_factor_cols,
        'factor_directions': internal_directions,
        'calculation_preview': build_calculation_preview(
            {**user_settings, **universe}, factor_labels, factor_dirs),
        'settings': dict(user_settings),
        'universe': universe,
        'data': data,
        'results': results,
        'compute': compute,
        'cohort': None,
    }
    # Imported here: components/ resolves only when app/ is on sys.path (the running app), not when
    # tests import app.streamlit_utils; strategy_settings also imports modules that import this one
    from components.strategy_settings import annotate_new_run  # noqa: PLC0415
    annotate_new_run(run)
    st.session_state.next_run_id = run_id + 1
    st.session_state.saved_runs = add_saved_run(
        st.session_state.saved_runs, run, MAX_SAVED_RUNS
    )
    add_to_history(run)
    return run

def _wrds_run_label(run_id: int, factor_labels: List[str], frequency: str, trading_cost_bps: float = 0.0) -> str:
    """
    A WRDS run's tab label, e.g. "Run 2: WRDS, Quarterly" (the factors are in its header),
    or "Run 2: WRDS, Quarterly | 25 bps" with a trading cost.
    """
    return f"Run {run_id}: WRDS, {FREQUENCY_LABELS.get(frequency, frequency)}" + trading_cost_suffix(trading_cost_bps)


def _run_wrds_job(run: Dict[str, Any], kind: str, cohort_pct: Optional[float] = None,
                  rebalance_date: Optional[str] = None):
    """Sends a cohort or ranked job for a WRDS run to the backtest Lambda. Returns (result, compute info)."""
    function_name = (run.get('compute') or {}).get('function_name') or get_backtest_lambda_name()
    if not function_name:
        raise RuntimeError(f"WRDS jobs run in AWS Lambda, and no Lambda is configured ({BACKTEST_LAMBDA_ENV}).")
    job = build_wrds_job(kind, run['factors'], run['factor_directions'], run['settings'],
                         factor_labels=dict(zip(run['factors'], run['factor_labels'])),
                         cohort_pct=cohort_pct, rebalance_date=rebalance_date)
    return get_lambda_client(function_name).run(job)


def run_wrds_ranked(run: Dict[str, Any], rebalance_date: str):
    """Every stock ranked on one rebalance date ('YYYY-MM') of a WRDS run, computed in Lambda. Returns (rows, info)."""
    result, info = _run_wrds_job(run, 'ranked', rebalance_date=rebalance_date)
    return pd.DataFrame(result['rows'], columns=result['columns']), info


@st.cache_data(show_spinner=False, max_entries=64)
def load_wrds_holdings(filename: str, row_group: int, date: str) -> pd.DataFrame:
    """
    One rebalance date of a WRDS run's holdings, read from S3 with the app's own keys
    (two ranged GETs: footer and that date's row group). A saved file never changes, so
    every session shares the cache.
    """
    return read_holdings_date(get_results_store(), filename, row_group, date)


def wrds_job_for_inputs(user_settings: Dict[str, Any], factor_names: List[str],
                        factor_dirs: Dict[str, str]) -> Dict[str, Any]:
    """
    The WRDS backtest job for the sidebar settings and the chosen WRDS factors (display
    names), as the Run button sends it to the Lambda. Raises ValueError like build_wrds_job.
    """
    labels = [f for f in factor_names if f in WRDS_FACTOR_METADATA]
    columns = [WRDS_FACTOR_METADATA[f]['column'] for f in labels]
    return build_wrds_job('backtest', columns, {c: factor_dirs.get(f, 'top') for f, c in zip(labels, columns)},
                          user_settings, factor_labels=dict(zip(columns, labels)))


def wrds_holds_whole_filter(settings: Dict[str, Any]) -> bool:
    """True when WRDS settings hold every stock in the filter (Top 100%), so a run needs no factor."""
    try:
        return holds_whole_filter(settings.get('top_pct'), settings.get('top_n'))
    except ValueError:
        return False


def wrds_needs_factor(settings: Dict[str, Any]) -> bool:
    """True when a WRDS run with these settings needs a factor (app/rank_weight_ui.needs_factor)."""
    return rank_weight_ui.needs_factor(settings)


def wrds_run_job(run: Dict[str, Any]) -> Dict[str, Any]:
    """The backtest job of a saved WRDS run, rebuilt from its saved factors and settings."""
    return build_wrds_job('backtest', run['factors'], run['factor_directions'], run['settings'],
                          factor_labels=dict(zip(run['factors'], run['factor_labels'])))


def run_wrds_backtest_logic(user_settings: Dict[str, Any], factor_names: List[str],
                            factor_dirs: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """
    Sends a WRDS backtest to the backtest Lambda and saves the run like a Legacy Lambda
    run (run['data'] is None), with data_mode 'wrds'.

    Returns:
        The saved run, or None if the run was rejected or failed (nothing is saved).
    """

    factor_labels = [f for f in factor_names if f in WRDS_FACTOR_METADATA]
    if not factor_labels and wrds_needs_factor(user_settings):
        st.warning(rank_weight_ui.NEEDS_FACTOR if user_settings.get('use_rank_weight')
                   else "Select at least one factor before running the analysis.")
        return None
    if float(user_settings['initial_aum']) <= 0:
        st.warning("Initial AUM must be greater than $0.")
        return None

    try:
        job = wrds_job_for_inputs(user_settings, factor_labels, factor_dirs)
        results, compute = get_lambda_client(get_backtest_lambda_name()).run(job)
    except Exception as e:
        st.error(f"Backtest Execution Error: {str(e)}")
        return None

    run_id = st.session_state.next_run_id
    run = {
        'id': run_id,
        'label': _wrds_run_label(run_id, factor_labels, job['frequency'], job.get('trading_cost_bps', 0.0)),
        'data_mode': 'wrds',
        'factor_labels': factor_labels,
        'factors': job['factors'],
        'factor_directions': job['factor_directions'],
        # The WRDS engine's calculation for the job it received (never the Legacy formula)
        'calculation_preview': build_wrds_calculation_preview(job),
        'settings': dict(user_settings),
        'universe': _universe_filters(user_settings),
        'data': None,
        'results': results,
        'compute': compute,
        'cohort': None,
    }
    # Imported here: components/ needs app/ on sys.path (see above)
    from components.strategy_settings import annotate_new_run  # noqa: PLC0415
    annotate_new_run(run)
    st.session_state.next_run_id = run_id + 1
    st.session_state.saved_runs = add_saved_run(st.session_state.saved_runs, run, MAX_SAVED_RUNS)
    add_to_history(run)
    return run


def add_to_history(run: Dict[str, Any]) -> None:
    """
    Records a run in this session's history (st.session_state.analysis_history). It
    lives only in the session, so it lists only this user's own runs, including ones
    no longer shown as Results tabs (only the last MAX_SAVED_RUNS are kept there).
    Entries with an ID are also kept in the browser (app/analysis_history.py). WRDS
    entries also have a summary (data source, frequency, factors), as in the list of
    all saved analyses, because their label only names the frequency.
    """
    compute = run.get('compute') or {}
    now = datetime.now(timezone.utc)
    entry = {
        'label': run['label'],
        'analysis_id': compute.get('hash'),
        'how': 'opened' if compute.get('opened') else 'computed in Lambda' if compute else 'computed in this app',
        'time': now.strftime('%H:%M:%S UTC'),
        'saved_at': now.strftime('%Y-%m-%dT%H:%M:%SZ'),
    }
    if run.get('data_mode') == 'wrds':
        entry['summary'] = summarize_wrds_job(wrds_run_job(run))
    st.session_state.analysis_history = st.session_state.get('analysis_history', []) + [entry]

def open_saved_analysis(text: str) -> Dict[str, Any]:
    """
    Opens a saved analysis by its ID as a new Results tab, with the same results,
    factors and settings as the original run, and adds it to the session history.

    Raises:
        SavedAnalysisError: with a message for the user (not an ID, expired, ...).
    """

    saved = load_saved_analysis(text, get_results_store())
    job = saved['job']
    # Jobs saved before trading costs (or at 0 bps) have none: they open at 0 bps, with settings as before
    costs = {'trading_cost_bps': job['trading_cost_bps']} if job.get('trading_cost_bps') else {}
    # WRDS jobs saved before the GICS filter have selected_sectors only
    gics = {'gics_filter': job['gics_filter']} if job.get('gics_filter') else {}
    # The WRDS Hold choice, in the settings only when it is not the top 10% (as the sidebar gives it)
    hold = ({'top_n': job['top_n']} if job.get('top_n') is not None else
            {'top_pct': job['top_pct']} if job.get('top_pct', 10.0) != 10.0 else {})
    # WRDS jobs with no liquidity limit (and those saved before it) have no liquidity_limit
    limit = {'liquidity_limit': job['liquidity_limit']} if job.get('liquidity_limit') is not None else {}
    # Rank weighted WRDS jobs only (equal and market cap weighted jobs have no use_rank_weight)
    weighting = {'use_rank_weight': True} if job.get('use_rank_weight') else {}
    # WRDS jobs with volatility targeting only
    vol_target = {'vol_target': job['vol_target']} if job.get('vol_target') is not None else {}
    factor_labels = [job['factor_labels'].get(f, f) for f in job['factors']]
    run_id = st.session_state.next_run_id
    compute = {'hash': saved['id'], 'opened': True, 'cached': True,
               'computed_at': saved['computed_at'], 'function_name': get_backtest_lambda_name()}
    if job.get('data_mode') == 'wrds':
        run = {
            'id': run_id,
            'label': (f"{_wrds_run_label(run_id, factor_labels, job['frequency'], job.get('trading_cost_bps'))}"
                      " (opened)"),
            'data_mode': 'wrds',
            'factor_labels': factor_labels,
            'factors': list(job['factors']),
            'factor_directions': dict(job['factor_directions']),
            'settings': {'data_mode': 'wrds', **{k: job[k] for k in (
                'frequency', 'start_year', 'end_year', 'initial_aum', 'use_market_cap_weight',
                'factor_combination', 'restrict_fossil_fuels', 'selected_sectors')}, **gics, **hold, **limit,
                         **weighting, **vol_target, **costs},
            'universe': {'restrict_fossil_fuels': job['restrict_fossil_fuels'],
                         'selected_sectors': list(job['selected_sectors']), **gics},
            'calculation_preview': wrds_preview(job),
            'data': None,
            'results': saved['result'],
            'compute': compute,
            'cohort': None,
        }
        st.session_state.next_run_id = run_id + 1
        st.session_state.saved_runs = add_saved_run(st.session_state.saved_runs, run, MAX_SAVED_RUNS)
        add_to_history(run)
        return run
    run = {
        'id': run_id,
        'label': f"{build_run_label(run_id, factor_labels, job.get('trading_cost_bps'))} (opened)",
        'factor_labels': factor_labels,
        'factors': list(job['factors']),
        'factor_directions': dict(job['factor_directions']),
        'settings': {**{k: job[k] for k in (
            'start_year', 'end_year', 'initial_aum', 'benchmark_index', 'top_pct', 'use_market_cap_weight',
            'delisting_strategy', 'factor_combination', 'restrict_fossil_fuels', 'selected_sectors')}, **costs},
        'universe': {'restrict_fossil_fuels': job['restrict_fossil_fuels'],
                     'selected_sectors': list(job['selected_sectors'])},
        'data': None,
        'results': saved['result'],
        'compute': {'hash': saved['id'], 'opened': True, 'cached': True,
                    'computed_at': saved['computed_at'], 'function_name': get_backtest_lambda_name()},
        'cohort': None,
    }
    st.session_state.next_run_id = run_id + 1
    st.session_state.saved_runs = add_saved_run(st.session_state.saved_runs, run, MAX_SAVED_RUNS)
    add_to_history(run)
    return run

def load_compared_analysis(analysis_id: str) -> Dict[str, Any]:
    """
    A saved analysis for the Compare tab (src/saved_analyses.load_saved_analysis): read from
    S3 only, nothing is run. Raises SavedAnalysisError (with its reason) if it cannot be opened.
    """
    return load_saved_analysis(analysis_id, get_results_store())

@st.cache_resource(show_spinner=False)
def get_results_store():
    """The S3 location saved analyses are read from (the market data's bucket and prefix)."""
    return S3DataManager()

@st.cache_data(ttl=60, show_spinner=False)
def list_scored_analyses() -> Dict[str, Any]:
    """Everyone's saved analyses with their scores (src/saved_analyses.list_scored_analyses), reused for a minute."""
    return list_scored(get_results_store())

@st.cache_data(ttl=60, show_spinner=False)
def list_all_saved_analyses(limit: int) -> Dict[str, Any]:
    """The newest `limit` saved analyses of everyone (src/saved_analyses.list_saved_analyses), reused for a minute."""
    return list_saved_analyses(get_results_store(), limit=limit)
