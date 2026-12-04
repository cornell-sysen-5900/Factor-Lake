"""
PROJECT: Factor-Lake Portfolio Analysis
MODULE: app/components/sidebar.py
PURPOSE: Configuration interface for global backtest parameters and ESG filters.
VERSION: 2.8.0
"""

import calendar
from typing import Any, Callable, Dict, List, Optional

import streamlit as st

import streamlit_config as config
from app import liquidity_ui, rank_weight_ui, vol_target_ui
from src.trading_costs import MAX_TRADING_COST_BPS
from src.wrds_calendar import FIRST_MONTH as WRDS_FIRST_MONTH
from src.wrds_calendar import FIRST_YEAR as WRDS_FIRST_YEAR
from src.wrds_calendar import LAST_MONTH as WRDS_LAST_MONTH
from src.wrds_calendar import LAST_YEAR as WRDS_LAST_YEAR
from src.wrds_calendar import describe_schedule
from src.wrds_gics import GICS_LEVELS, codes_under, level_names, make_gics_filter, names_to_codes

# Session value retained for saved settings and migration of old sessions
DATA_MODE_KEY = "data_mode_input"
WRDS_NEEDS_LAMBDA = "WRDS mode runs in AWS Lambda, which is not configured for this app."
# Widget key of the trading cost input (shared by both data sources)
TRADING_COST_KEY = "trading_cost_bps_input"
TRADING_COST_HELP = ("Charged on every buy and sell. Russell 2000 stocks often cost roughly 20-60 bps "
                     "per side, more for the smallest names.")
# WRDS GICS filter: the level picker's key and options (label -> level), and each level's
# multiselect key and plural name (the sector list keeps its original key)
GICS_LEVEL_KEY = "wrds_gics_level_input"
GICS_LEVEL_OPTIONS = {label: level for level, (label, _, _) in GICS_LEVELS.items()}
GICS_WIDGETS = {
    'sector': ("wrds_sectors_input", "sectors"),
    'industry_group': ("wrds_industry_groups_input", "industry groups"),
    'industry': ("wrds_industries_input", "industries"),
    'sub_industry': ("wrds_sub_industries_input", "sub-industries"),
}
GICS_LEVEL_HELP = ("Filter by GICS sector, industry group, industry or sub-industry. GICS is each company's "
                   "current classification applied to its whole history (gics_source = current_header), "
                   "not the historical one. Sector also places stocks without GICS by their SIC code; "
                   "the finer levels leave those stocks out.")


def _render_data_mode(backtest_lambda: str, on_change: Optional[Callable[[], None]]) -> bool:
    """New analyses always use WRDS; migrate old in-memory inputs once."""
    if st.session_state.get(DATA_MODE_KEY) != 'WRDS':
        if on_change:
            on_change()
        st.session_state[DATA_MODE_KEY] = 'WRDS'
        # Release obsolete locally loaded frames; saved runs own their result references.
        st.session_state.update(raw_data=None, rdata=None, data_loaded=False, loaded_filters=None)
    if not backtest_lambda:
        st.caption(WRDS_NEEDS_LAMBDA)
    return True


# Only analysis inputs are reset; the Lambda execution preference and the data source are kept.
PARAMETER_DEFAULTS = {
    'restrict_fossil_fuels_input': False,
    'weighting_method_input': 'Equal Weight',
    'factor_combination_input': 'Mixing',
    'delisting_strategy_input': 'Zero Return',
    'sector_filter_enabled_input': False,
    'start_year_input': config.LEGACY_FIRST_YEAR,
    'end_year_input': config.LEGACY_LAST_YEAR,
    'initial_aum_input': 1000.0,
    TRADING_COST_KEY: 0,
}
# Portfolio weighting: WRDS mode also has Rank Weight (src/wrds_engine.rank_weights)
RANK_WEIGHT = rank_weight_ui.RANK_WEIGHT
WEIGHTING_OPTIONS = ["Equal Weight", "Market Cap Weight", RANK_WEIGHT]
WEIGHTING_HELP = ("Equal: same dollars per stock. Market Cap: sized by company value. "
                  "Rank: more dollars to the stocks your factors rank higher.")
# WRDS Hold choice: how many of the filtered stocks each selection holds, a percent or a
# number of stocks (src/wrds_engine.hold_rule), with each one's number input and default
HOLD_KEY = "wrds_hold_input"
HOLD_PCT, HOLD_COUNT = "Top X%", "Top N stocks"
TOP_PCT_KEY, TOP_N_KEY = "wrds_top_pct_input", "wrds_top_n_input"
DEFAULT_TOP_PCT, DEFAULT_TOP_N = 10, 50
WHOLE_FILTER_CAPTION = "Holds every stock in the filter, so factors are not used: you can run without any."
# WRDS mode's inputs: the shared ones, with its frequency, years and Hold choice in place of
# Legacy's delisting strategy and years
WRDS_PARAMETER_DEFAULTS = {
    **{k: v for k, v in PARAMETER_DEFAULTS.items()
       if k not in ('delisting_strategy_input', 'start_year_input', 'end_year_input')},
    'wrds_frequency_input': config.WRDS_DEFAULT_FREQUENCY,
    'wrds_start_year_input': WRDS_FIRST_YEAR,
    'wrds_end_year_input': WRDS_LAST_YEAR,
    HOLD_KEY: HOLD_PCT,
    TOP_PCT_KEY: DEFAULT_TOP_PCT,
    TOP_N_KEY: DEFAULT_TOP_N,
    liquidity_ui.LIQUIDITY_KEY: liquidity_ui.LIQUIDITY_DEFAULT,
    **vol_target_ui.DEFAULTS,
}


def clear_sidebar_parameters() -> None:
    """Button callback helper: explicitly send default values to the visible inputs."""
    wrds = st.session_state.get(DATA_MODE_KEY) == 'WRDS'
    shown, hidden = ((WRDS_PARAMETER_DEFAULTS, PARAMETER_DEFAULTS) if wrds
                     else (PARAMETER_DEFAULTS, WRDS_PARAMETER_DEFAULTS))
    # The other data source's own inputs are not on screen: forget them, so they
    # show their defaults when the data source is switched.
    for key in hidden.keys() - shown.keys():
        st.session_state.pop(key, None)
    # Assigning values tells the browser to update its controls. Merely deleting
    # their keys can leave the previous values visible on the frontend.
    st.session_state.update(shown)
    # The sector multiselects disappear when filtering is disabled. When enabled
    # again they use render_sidebar's existing default (all available sectors).
    st.session_state.pop('selected_sectors_input', None)
    clear_gics_inputs()


def clear_gics_inputs() -> None:
    """Forgets the WRDS GICS filter's level and lists, so they show their defaults."""
    st.session_state.pop(GICS_LEVEL_KEY, None)
    for key, _ in GICS_WIDGETS.values():
        st.session_state.pop(key, None)


def render_sidebar(sector_options: List[str], data_source_label: str,
                   backtest_lambda: str = '',
                   on_data_mode_change: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
    """
    Constructs the application sidebar to capture user configuration settings.

    This interface manages global constraints, including date ranges, initial
    capitalization, sector exposures, and weighting methodologies.

    New analyses use WRDS and the configured backtest Lambda. No source switch is
    rendered. on_data_mode_change resets factor selections when an old session is
    migrated to WRDS. Historical Legacy parameter helpers remain for compatibility.

    Returns:
        Dict[str, Any]: Standardized dictionary of user-defined parameters. Legacy
            settings are exactly as before WRDS mode (no data_mode key); WRDS settings
            have data_mode 'wrds' and frequency, and no delisting strategy, and top_pct
            or top_n only when the Hold choice is not the top 10%. Both have
            trading_cost_bps only when it is above 0, so settings at 0 bps are as before.
    """
    with st.sidebar:
        st.header("Configuration")

        # Data Source Information
        st.subheader("Data Source")
        st.caption('WRDS · saved Legacy analyses remain available in Results and Compare.')
        wrds = _render_data_mode(backtest_lambda, on_data_mode_change)

        # Where backtests run
        use_lambda = False
        if wrds:
            use_lambda = True
            st.caption(f"WRDS backtests run in AWS Lambda: `{backtest_lambda}`")
        elif backtest_lambda:
            use_lambda = st.toggle(
                "Run backtests in AWS Lambda",
                value=True,
                key="use_lambda_input",
                help="On: the app sends your settings to AWS Lambda, which reads the market data "
                     "from S3, runs the backtest and caches the result. Off: the app loads the data "
                     "and runs the backtest itself."
            )
            st.caption(f"Lambda function: `{backtest_lambda}`" if use_lambda
                       else "Backtests run in this app (load the market data first).")

        st.divider()

        # ESG & Ethical Filtering
        st.subheader("ESG Filters")
        restrict_fossil_fuels = st.checkbox(
            "Restrict Fossil Fuel Companies",
            value=False,
            key="restrict_fossil_fuels_input",
            help="Exclude coal, oil, gas and petroleum companies."
        )

        st.divider()

        # Allocation Methodology
        st.subheader("Portfolio Weighting")
        weighting_method = st.radio(
            "Select weighting method:",
            options=WEIGHTING_OPTIONS if wrds else WEIGHTING_OPTIONS[:2],
            index=0,
            key="weighting_method_input",
            help=WEIGHTING_HELP if wrds else "Equal: same dollars per stock. Market Cap: sized by company value."
        )
        use_market_cap_weight = (weighting_method == "Market Cap Weight")
        use_rank_weight = wrds and weighting_method == RANK_WEIGHT

        if use_market_cap_weight:
            st.info("Portfolio will be weighted by market capitalization, aligning with the Russell 2000 methodology.")
        # Rank Weight's note depends on Hold and Factor Combination, chosen below: filled once they are
        rank_note = st.empty() if use_rank_weight else None
        hold = _render_wrds_hold(use_rank_weight) if wrds else {}

        st.divider()

        # Factor Combination
        st.subheader("Factor Combination")
        combination_method = st.radio(
            "Combine factors",
            options=["Mixing", "Integrating"],
            index=0,
            help=(
                "Mixing: each factor buys its own top stocks with an equal share of the money; "
                "a stock picked by two factors is held twice. "
                "Integrating: stocks are ranked by their average score across all factors and "
                "the top ones are bought once each; stocks missing any factor are left out."
            ),
            key="factor_combination_input"
        )
        factor_combination = combination_method.lower()
        if rank_note is not None:
            rank_note.info(rank_weight_ui.sidebar_info(factor_combination, hold.get('top_pct', DEFAULT_TOP_PCT),
                                                       hold.get('top_n')))

        st.divider()

        if wrds:
            # Rebalancing (WRDS returns include delisting returns, so there is no delisting option)
            st.subheader("Rebalancing")
            frequency_label = st.radio(
                "Rebalancing frequency",
                options=list(config.WRDS_FREQUENCY_OPTIONS),
                index=list(config.WRDS_FREQUENCY_OPTIONS).index(config.WRDS_DEFAULT_FREQUENCY),
                key="wrds_frequency_input",
                help="How often the portfolio is rebuilt, at month ends: Semi-annual (Jun, Dec), "
                     "Quarterly (Mar, Jun, Sep, Dec) or Monthly. Returns include CRSP delisting "
                     "returns, so there is no delisting option."
            )
            frequency = config.WRDS_FREQUENCY_OPTIONS[frequency_label]
        else:
            # Delisting Strategy
            st.subheader("Delisting Strategy")
            delisting_strategy = st.radio(
                "How to treat delisted positions:",
                options=["Zero Return", "Hold Cash", "Reinvest"],
                index=0,
                key="delisting_strategy_input",
                help="Zero Return: earns 0%. Hold Cash: earns the risk free rate. "
                     "Reinvest: spread across remaining stocks."
            )
            delisting_map = {"Zero Return": "zero_return", "Hold Cash": "hold_cash", "Reinvest": "reinvest"}
            delisting_strategy_key = delisting_map[delisting_strategy]

        st.divider()

        # Trading costs, charged on every buy and sell at each rebalance
        st.subheader("Trading Costs")
        trading_cost_bps = st.number_input(
            "Trading cost (bps per trade)",
            min_value=0,
            max_value=int(MAX_TRADING_COST_BPS),
            value=0,
            step=5,
            key=TRADING_COST_KEY,
            help=TRADING_COST_HELP
        )
        liquidity_limit = _render_wrds_liquidity_limit() if wrds else None
        vol_target = _render_wrds_vol_target(frequency, liquidity_limit) if wrds else None

        st.divider()

        # Sector Exposure Configuration
        st.subheader("Sector Selection")
        sector_filter_enabled = st.checkbox(
            "Enable Sector Filter",
            value=False,
            key="sector_filter_enabled_input",
            help="Limit the portfolio to chosen sectors."
        )
        selected_sectors = []
        gics_filter = None
        if sector_filter_enabled:
            if wrds:
                gics_filter = _render_wrds_gics_filter()
            else:
                selected_sectors = st.multiselect(
                    "Include following sectors:",
                    options=sector_options,
                    default=sector_options,
                    key="selected_sectors_input",
                    help="Only stocks in these sectors can be held."
                )

        st.divider()

        # Analysis Temporal Range
        st.subheader("Analysis Period")
        if wrds:
            start_year, end_year = _render_wrds_period(frequency)
        else:
            start_year, end_year = _render_legacy_period()

        st.divider()

        # Capitalization
        st.subheader("Initial Investment")
        initial_aum = st.number_input(
            "Initial AUM ($)",
            min_value=0.0,
            max_value=1000000000.0,
            value=1000.0,
            step=100.0,
            format="%.0f",
            key="initial_aum_input",
            help="Starting portfolio value."
        )

    costs = {"trading_cost_bps": float(trading_cost_bps)} if trading_cost_bps > 0 else {}
    if wrds:
        return {
            "data_mode": "wrds",
            "frequency": frequency,
            "restrict_fossil_fuels": restrict_fossil_fuels,
            "use_market_cap_weight": use_market_cap_weight,
            "factor_combination": factor_combination,
            "selected_sectors": [] if sector_filter_enabled else None,
            "gics_filter": gics_filter,
            "sector_filter_enabled": sector_filter_enabled,
            "start_year": start_year,
            "end_year": end_year,
            "initial_aum": initial_aum,
            "use_lambda": use_lambda,
            **hold,
            **({'liquidity_limit': liquidity_limit} if liquidity_limit is not None else {}),
            **({'use_rank_weight': True} if use_rank_weight else {}),
            **({'vol_target': vol_target} if vol_target is not None else {}),
            **costs
        }
    return {
        "restrict_fossil_fuels": restrict_fossil_fuels,
        "use_market_cap_weight": use_market_cap_weight,
        "factor_combination": factor_combination,
        "selected_sectors": selected_sectors if sector_filter_enabled else None,
        "sector_filter_enabled": sector_filter_enabled,
        "start_year": start_year,
        "end_year": end_year,
        "initial_aum": initial_aum,
        "delisting_strategy": delisting_strategy_key,
        "use_lambda": use_lambda,
        **costs
    }


def _render_wrds_liquidity_limit() -> Optional[float]:
    """
    The WRDS liquidity limit, under Trading Costs (both are about what can really be
    traded): No limit or the most a position may be as a share of its stock's daily
    volume, and a caption saying what can be held. Returns the limit in percent, or None.
    """
    st.divider()
    st.subheader("Liquidity Limit")
    # Not combined with volatility targeting yet: while that is on, the limit stays at No limit
    vol_target_on = bool(st.session_state.get(vol_target_ui.ON_KEY))
    choice = st.radio(
        "Max position, as a share of daily volume:",
        options=list(liquidity_ui.LIQUIDITY_OPTIONS),
        index=0,
        horizontal=True,
        key=liquidity_ui.LIQUIDITY_KEY,
        help=liquidity_ui.LIQUIDITY_HELP,
        disabled=vol_target_on
    )
    limit = None if vol_target_on else liquidity_ui.option_limit(choice)
    st.caption(vol_target_ui.NO_VOL_TARGET_CAPTION if vol_target_on and choice != liquidity_ui.LIQUIDITY_DEFAULT
               else liquidity_ui.sidebar_caption(limit))
    return limit


def _render_wrds_vol_target(frequency: str, liquidity_limit: Optional[float]) -> Optional[Dict[str, Any]]:
    """
    Volatility targeting, under the Liquidity Limit: off, or the target, the estimation window
    and estimator, the leverage cap and the borrowing spread (src/wrds_vol_target.py), and a
    caption saying when the exposure is reset. Returns the run's vol_target, or None when off.
    Not with a liquidity limit: then the switch is off and disabled.
    """
    st.divider()
    st.subheader("Volatility Targeting")
    blocked = liquidity_limit is not None
    defaults = vol_target_ui.DEFAULTS          # the widgets' starting values (off, 15%, 63 days, ...)
    on = st.checkbox("Target a volatility", value=defaults[vol_target_ui.ON_KEY], key=vol_target_ui.ON_KEY,
                     help=vol_target_ui.ON_HELP, disabled=blocked) and not blocked
    if blocked:
        st.caption(vol_target_ui.NO_LIQUIDITY_CAPTION)
        return None
    if not on:
        st.caption(vol_target_ui.sidebar_caption(None, frequency))
        return None
    def index(options, key):
        return list(options).index(defaults[key])
    target = st.slider("Target volatility (% a year)", min_value=vol_target_ui.TARGET_RANGE[0],
                       max_value=vol_target_ui.TARGET_RANGE[1], value=defaults[vol_target_ui.TARGET_KEY], step=1,
                       key=vol_target_ui.TARGET_KEY, help=vol_target_ui.TARGET_HELP)
    window = st.selectbox("Estimation window", options=list(vol_target_ui.WINDOW_OPTIONS),
                          index=index(vol_target_ui.WINDOW_OPTIONS, vol_target_ui.WINDOW_KEY),
                          key=vol_target_ui.WINDOW_KEY, help=vol_target_ui.WINDOW_HELP)
    leverage = st.radio("Leverage cap", options=list(vol_target_ui.LEVERAGE_OPTIONS),
                        index=index(vol_target_ui.LEVERAGE_OPTIONS, vol_target_ui.LEVERAGE_KEY), horizontal=True,
                        key=vol_target_ui.LEVERAGE_KEY, help=vol_target_ui.LEVERAGE_HELP)
    spread = st.number_input("Borrowing spread over the risk-free rate (bps a year)", min_value=0,
                             max_value=vol_target_ui.MAX_SPREAD_BPS, value=defaults[vol_target_ui.SPREAD_KEY],
                             step=5, key=vol_target_ui.SPREAD_KEY, help=vol_target_ui.SPREAD_HELP,
                             disabled=vol_target_ui.LEVERAGE_OPTIONS[leverage] <= 1.0)
    estimator = st.radio("Estimator", options=list(vol_target_ui.ESTIMATOR_OPTIONS),
                         index=index(vol_target_ui.ESTIMATOR_OPTIONS, vol_target_ui.ESTIMATOR_KEY), horizontal=True,
                         key=vol_target_ui.ESTIMATOR_KEY, help=vol_target_ui.ESTIMATOR_HELP)
    vol_target = vol_target_ui.settings_from_widgets(True, target, window, estimator, leverage, spread)
    st.caption(vol_target_ui.sidebar_caption(vol_target, frequency))
    return vol_target


def _render_wrds_hold(rank_weighted: bool = False) -> Dict[str, Any]:
    """
    WRDS's Hold choice: the top X% (1-100) or the top N stocks of the filter, with one number
    input that changes with it. Returns the settings it adds: {'top_pct': x} unless it is 10%,
    {'top_n': n}, or nothing at the default 10%, so default settings are as before.
    At 100% the caption says no factor is needed, or with Rank Weight that one still is.
    """
    choice = st.radio(
        "Hold",
        options=[HOLD_PCT, HOLD_COUNT],
        index=0,
        horizontal=True,
        key=HOLD_KEY,
        help="How many of the filtered stocks the portfolio holds at each rebalance, best scores first. "
             "In Mixing, Top X% applies to each factor's sleeve, and Top N stocks is N in total."
    )
    if choice == HOLD_COUNT:
        top_n = st.number_input(
            "Number of stocks",
            min_value=1,
            value=DEFAULT_TOP_N,
            step=1,
            format="%d",
            key=TOP_N_KEY,
            help="N different stocks at each rebalance, weighted across all of them. In Mixing the factors take "
                 "turns in order, each adding its next-best stock not yet picked. Only stocks with a score are held: "
                 "if fewer than N have one, all of those. The filter's size changes by date, so a factor is still "
                 "needed."
        )
        return {'top_n': int(top_n)}
    top_pct = st.number_input(
        "Percent of stocks",
        min_value=1,
        max_value=100,
        value=DEFAULT_TOP_PCT,
        step=1,
        format="%d",
        key=TOP_PCT_KEY,
        help="The best-scoring X% of the stocks at each rebalance (at least one). 100% holds every stock "
             "in the filter."
    )
    if top_pct >= 100:
        st.caption(rank_weight_ui.WHOLE_FILTER_CAPTION if rank_weighted else WHOLE_FILTER_CAPTION)
    return {} if top_pct == DEFAULT_TOP_PCT else {'top_pct': float(top_pct)}


def _render_wrds_gics_filter() -> Optional[Dict[str, Any]]:
    """
    The WRDS GICS filter: a level, then one list per level down to it. Each list offers
    only what is inside the choices above it (all of it while nothing is chosen there).
    Returns the filter of the choices at the picked level, or None when there are none.
    """
    chosen = GICS_LEVEL_OPTIONS[st.radio(
        "Filter level",
        options=list(GICS_LEVEL_OPTIONS),
        index=0,
        key=GICS_LEVEL_KEY,
        help=GICS_LEVEL_HELP
    )]
    levels = list(GICS_LEVELS)[:list(GICS_LEVELS).index(chosen) + 1]
    parent, allowed, picked = None, [], []
    for level in levels:
        names = level_names(level)
        codes = sorted(names) if parent is None else codes_under(level, allowed, parent)
        options = sorted(names[c] for c in codes)
        key, plural = GICS_WIDGETS[level]
        # Drop choices a narrower choice above took away (a list's value must be among its options)
        if key in st.session_state and any(v not in options for v in st.session_state[key]):
            st.session_state[key] = [v for v in st.session_state[key] if v in options]
        last = level == chosen
        if level == 'sector':
            help_text = ("Only stocks in these GICS sectors can be held; stocks without a sector are left "
                         "out while this filter is on." if last else "Narrows the lists below to these sectors.")
        else:
            help_text = (f"Only stocks in these GICS {plural} can be held; stocks without GICS are left out."
                         if last else f"Narrows the lists below to these {plural}.")
        choice = st.multiselect(
            f"Include following {plural}:",
            options=options,
            default=options if level == 'sector' else [],
            key=key,
            placeholder=f"Choose {plural}" if last else f"All {plural}",
            help=help_text
        )
        picked = names_to_codes(level, choice)
        parent, allowed = level, picked or codes
    if not picked:
        st.caption(f"No {GICS_WIDGETS[chosen][1]} chosen: the filter is off.")
    return make_gics_filter(chosen, picked)


def _month_name(month: str) -> str:
    """'2002-07' -> 'July 2002'."""
    return f"{calendar.month_name[int(month[5:7])]} {month[:4]}"


def _render_wrds_period(frequency: str):
    """WRDS start and end years, limited to the data, with the rebalances they give."""
    col1, col2 = st.columns(2)
    with col1:
        start_year = st.number_input(
            "Start Year",
            min_value=WRDS_FIRST_YEAR,
            max_value=WRDS_LAST_YEAR,
            value=WRDS_FIRST_YEAR,
            step=1,
            format="%d",
            help=f"First calendar year of the backtest. The WRDS data starts in {_month_name(WRDS_FIRST_MONTH)}.",
            key="wrds_start_year_input"
        )
    with col2:
        end_year = st.number_input(
            "End Year",
            min_value=WRDS_FIRST_YEAR,
            max_value=WRDS_LAST_YEAR,
            value=WRDS_LAST_YEAR,
            step=1,
            format="%d",
            help=f"Last calendar year of the backtest. The WRDS data ends in {_month_name(WRDS_LAST_MONTH)}.",
            key="wrds_end_year_input"
        )

    if start_year > end_year:
        st.warning('Start Year exceeded End Year. Synchronizing dates...')
        end_year = start_year
    try:
        st.caption(describe_schedule(frequency, start_year, end_year).capitalize() + ".")
    except ValueError as e:
        st.warning(str(e))
    return start_year, end_year


def _render_legacy_period():
    """Legacy start and end years, exactly as before WRDS mode."""
    col1, col2 = st.columns(2)
    with col1:
        start_year = st.number_input(
            "Start Year",
            min_value=config.LEGACY_FIRST_YEAR,
            max_value=config.LEGACY_LAST_START_YEAR,
            value=config.LEGACY_FIRST_YEAR,
            step=1,
            format="%d",
            help="First year of the backtest. Earliest is 2008.",
            key="start_year_input"
        )
    with col2:
        end_year = st.number_input(
            "End Year",
            min_value=config.LEGACY_FIRST_YEAR,
            max_value=config.LEGACY_LAST_YEAR,
            value=config.LEGACY_LAST_YEAR,
            step=1,
            format="%d",
            help=f"Last year of the backtest. Latest is {config.LEGACY_LAST_YEAR}.",
            key="end_year_input"
        )

    # Logic to ensure chronological consistency
    if start_year > end_year:
        st.warning('Start Year exceeded End Year. Synchronizing dates...')
        end_year = start_year
    return start_year, end_year
