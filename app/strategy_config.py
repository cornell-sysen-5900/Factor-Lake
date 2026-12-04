"""
Versioned, inputs-only strategy files. Validation never mutates application state.

WRDS settings may also have gics_filter ({'level', 'codes'}, src/wrds_gics.py), the GICS
filter of the sidebar's Filter level; with it, selected_sectors is []. Files without it
(older ones, with selected_sectors) open at the Sector level.

WRDS settings have the sidebar's Hold choice only when it is not the top 10%: top_pct (a
whole percent, 1 to 100) or top_n (a whole number of stocks from 1), never both. Files
without them (older ones too) hold the top 10%. At top_pct 100 a file may have no factors,
unless it is rank weighted.

WRDS settings have liquidity_limit (20, 10 or 5: the most a position may be, in percent of
the stock's daily dollar volume; src/wrds_liquidity.py) only when a limit is set. Files
without it (older ones too) open at No limit.

WRDS settings have use_rank_weight (true) only for rank weighting, with use_market_cap_weight
false; files without it (older ones too) are equal or market cap weighted.

WRDS settings have vol_target (src/wrds_vol_target.job_vol_target: target_pct, window_days,
estimator, max_leverage, borrow_spread_bps) only when volatility targeting is on, never with
liquidity_limit. Files without it (older ones too) open with it off.
"""
import json
import math
from copy import deepcopy

from app import streamlit_config as config
from app import vol_target_ui
from src.trading_costs import MAX_TRADING_COST_BPS
from src.wrds_calendar import FIRST_YEAR, LAST_YEAR
from src.wrds_factors import WRDS_SECTORS
from src.wrds_gics import GICS_LEVELS, level_names, parent_code, validate_gics_filter
from src.wrds_liquidity import job_liquidity_limit, limit_label
from src.wrds_vol_target import job_vol_target

MAX_FILE_BYTES = 64 * 1024
COMMON = {'start_year', 'end_year', 'initial_aum', 'restrict_fossil_fuels',
          'use_market_cap_weight', 'factor_combination', 'selected_sectors',
          'sector_filter_enabled', 'trading_cost_bps'}
# WRDS settings that are there only when set
WRDS_OPTIONAL = {'gics_filter', 'top_pct', 'top_n', 'liquidity_limit', 'use_rank_weight', 'vol_target'}
# Sidebar widget of the WRDS liquidity limit (app/liquidity_ui.LIQUIDITY_KEY)
LIQUIDITY_INPUT = 'wrds_liquidity_limit_input'
# The WRDS Hold choice's sidebar widgets (app/components/sidebar.py): the choice, and the
# number input of each option, with their defaults
HOLD_INPUT, TOP_PCT_INPUT, TOP_N_INPUT = 'wrds_hold_input', 'wrds_top_pct_input', 'wrds_top_n_input'
HOLD_PCT, HOLD_COUNT = 'Top X%', 'Top N stocks'
DEFAULT_TOP_PCT, DEFAULT_TOP_N = 10, 50
# Sidebar widgets of the WRDS GICS filter (app/components/sidebar.py): the level picker and
# each level's list
GICS_LEVEL_INPUT = 'wrds_gics_level_input'
GICS_LEVEL_INPUTS = {'sector': 'wrds_sectors_input', 'industry_group': 'wrds_industry_groups_input',
                     'industry': 'wrds_industries_input', 'sub_industry': 'wrds_sub_industries_input'}


def catalog(mode):
    return config.WRDS_FACTOR_METADATA if mode == 'wrds' else config.FACTOR_METADATA


def validate(document):
    def require(ok, message):
        if not ok:
            raise ValueError(message)
    require(isinstance(document, dict), 'The JSON must contain a strategy object.')
    require(set(document) == {'schema_version', 'data_mode', 'name', 'note', 'settings', 'factors'},
            'Expected schema_version, data_mode, name, note, settings and factors only.')
    require(type(document['schema_version']) is int and document['schema_version'] == 1,
            'Unsupported schema version. Export a new file from this app.')
    mode = document['data_mode']
    require(mode in ('legacy', 'wrds'), 'Data mode must be legacy or wrds.')
    for field, limit in [('name', 100), ('note', 1000)]:
        require(isinstance(document[field], str) and len(document[field]) <= limit,
                f'{field.capitalize()} must be text of at most {limit} characters.')
        try:
            document[field].encode('utf-8')
        except UnicodeError as exc:
            raise ValueError(f'{field.capitalize()} contains invalid Unicode text.') from exc
    s = document['settings']
    fields = COMMON | ({'frequency'} if mode == 'wrds' else {'delisting_strategy'})
    optional = WRDS_OPTIONAL if mode == 'wrds' else set()
    require(isinstance(s, dict) and fields <= set(s) <= fields | optional,
            'Settings contain missing or unsupported fields.')
    for key in ('restrict_fossil_fuels', 'use_market_cap_weight', 'sector_filter_enabled'):
        require(type(s[key]) is bool, f'{key} must be true or false.')
    lo, hi = (FIRST_YEAR, LAST_YEAR) if mode == 'wrds' else (config.LEGACY_FIRST_YEAR, config.LEGACY_LAST_YEAR)
    for key in ('start_year', 'end_year'):
        limit = config.LEGACY_LAST_START_YEAR if mode == 'legacy' and key == 'start_year' else hi
        require(type(s[key]) is int and lo <= s[key] <= limit, f'{key} must be between {lo} and {limit}.')
    require(s['start_year'] <= s['end_year'], 'Start year must not exceed end year.')
    aum = s['initial_aum']
    require(type(aum) in (int, float) and 0 < aum <= 1e9 and math.isfinite(aum),
            'Initial investment must be greater than 0 and at most 1 billion.')
    cost = s['trading_cost_bps']
    require(type(cost) in (int, float) and 0 <= cost <= MAX_TRADING_COST_BPS and math.isfinite(cost)
            and cost == int(cost), 'Trading cost must be a whole number within the supported range.')
    require(s['factor_combination'] in ('mixing', 'integrating'), 'Unsupported factor combination.')
    if mode == 'wrds':
        require(s['frequency'] in config.WRDS_FREQUENCY_OPTIONS.values(), 'Unsupported rebalancing frequency.')
    else:
        require(s['delisting_strategy'] in ('zero_return', 'hold_cash', 'reinvest'), 'Unsupported delisting strategy.')
    sectors = s['selected_sectors']
    allowed_sectors = WRDS_SECTORS if mode == 'wrds' else config.SECTOR_OPTIONS
    if s['sector_filter_enabled']:
        require(isinstance(sectors, list) and all(isinstance(v, str) and v in allowed_sectors for v in sectors),
                'Selected sectors must be a list of supported sectors for this data mode.')
        require(len(set(sectors)) == len(sectors), 'Selected sectors contain duplicates.')
    else:
        require(sectors is None, 'Selected sectors must be null when sector filtering is off.')
    if 'gics_filter' in s:
        try:
            validate_gics_filter(s['gics_filter'])
        except ValueError as exc:
            raise ValueError(f'Invalid GICS filter: {exc}') from exc
        require(s['sector_filter_enabled'] and sectors == [],
                'A GICS filter needs sector filtering on and an empty selected_sectors.')
    whole_number = lambda v: type(v) in (int, float) and math.isfinite(v) and v == int(v)  # noqa: E731
    if 'top_pct' in s:
        require(whole_number(s['top_pct']) and 1 <= s['top_pct'] <= 100,
                'top_pct must be a whole percent from 1 to 100.')
    if 'top_n' in s:
        require(whole_number(s['top_n']) and s['top_n'] >= 1, 'top_n must be a whole number of at least 1.')
        require('top_pct' not in s, 'Settings hold either top_pct or top_n, not both.')
    if 'liquidity_limit' in s:
        try:
            limit = job_liquidity_limit(s['liquidity_limit'])
        except ValueError as exc:
            raise ValueError(f'Invalid liquidity limit: {exc}') from exc
        require(limit is not None, 'Leave liquidity_limit out when there is no liquidity limit.')
    if 'vol_target' in s:
        try:
            vol_target = job_vol_target(s['vol_target'])
        except ValueError as exc:
            raise ValueError(f'Invalid volatility targeting: {exc}') from exc
        require(vol_target is not None, 'Leave vol_target out when volatility targeting is off.')
        require('liquidity_limit' not in s, 'Volatility targeting and a liquidity limit cannot be combined yet.')
    if 'use_rank_weight' in s:
        require(s['use_rank_weight'] is True, 'use_rank_weight must be true, or left out.')
        require(not s['use_market_cap_weight'], 'Choose one weighting: market cap or rank, not both.')
    factors = document['factors']
    columns = {m['column'] for m in catalog(mode).values()}
    # Holding every stock in the filter (WRDS at 100%) needs no factor, unless rank weighted (below)
    least = 0 if mode == 'wrds' and s.get('top_pct') == 100 else 1
    require(isinstance(factors, list) and least <= len(factors) <= len(columns),
            'Select at least one supported factor.')
    require(not (s.get('use_rank_weight') and not factors), 'Rank weighting needs at least one factor.')
    seen = set()
    for f in factors:
        require(isinstance(f, dict) and set(f) == {'column', 'direction'}, 'Each factor needs column and direction.')
        require(isinstance(f['column'], str) and f['column'] in columns, 'Unknown factor for this data mode.')
        require(f['column'] not in seen, 'Duplicate factors are not allowed.')
        require(f['direction'] in ('top', 'bottom'), 'Factor direction must be top or bottom.')
        seen.add(f['column'])
    return deepcopy(document)


def loads(raw):
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError('Strategy files must be at most 64 KB.')
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON field: {key}.')
            result[key] = value
        return result
    try:
        return validate(json.loads(raw, object_pairs_hook=unique_object))
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('Invalid JSON. Upload a UTF-8 strategy file exported by this app.') from exc


def build(settings, factors, directions, name='', note='', mode=None):
    mode = mode or settings.get('data_mode', 'legacy')
    # Refuse to silently discard engine settings that the current controls cannot restore
    # (only WRDS mode has the Hold choice).
    custom_pct = mode != 'wrds' and (settings.get('top_pct', 10.0) != 10.0 or 'top_n' in settings)
    if custom_pct or settings.get('benchmark_index', 1) != 1:
        raise ValueError('This run uses a custom portfolio percentage or benchmark '
                         'not supported by the current controls.')
    fields = COMMON | ({'frequency'} if mode == 'wrds' else {'delisting_strategy'})
    s = {k: deepcopy(settings[k]) for k in fields if k in settings}
    if mode == 'wrds' and settings.get('gics_filter'):
        s['gics_filter'] = deepcopy(settings['gics_filter'])
    if mode == 'wrds' and settings.get('top_n') is not None:
        s['top_n'] = int(settings['top_n'])
    elif mode == 'wrds' and settings.get('top_pct', 10.0) not in (None, 10.0):
        s['top_pct'] = int(settings['top_pct']) if float(settings['top_pct']).is_integer() else settings['top_pct']
    if mode == 'wrds' and settings.get('liquidity_limit') is not None:
        s['liquidity_limit'] = int(settings['liquidity_limit'])
    if mode == 'wrds' and settings.get('use_rank_weight'):
        s['use_rank_weight'] = True
    if mode == 'wrds' and settings.get('vol_target') is not None:
        s['vol_target'] = job_vol_target(settings['vol_target'])
    s.setdefault('trading_cost_bps', 0)
    s.setdefault('sector_filter_enabled', bool(s.get('selected_sectors')))
    if not s['sector_filter_enabled']:
        s['selected_sectors'] = None
    return validate({'schema_version': 1, 'data_mode': mode, 'name': name, 'note': note,
                     'settings': s, 'factors': [{'column': f, 'direction': directions.get(f, 'top')} for f in factors]})


def dumps(document):
    return json.dumps(validate(document), indent=2, ensure_ascii=False, allow_nan=False)


def gics_widget_values(settings):
    """
    The WRDS GICS filter's widgets for these settings: the level, its choices, and above
    them the sectors, groups and industries they are in. Older settings (selected_sectors) are
    the Sector level.
    """
    gics = settings.get('gics_filter')
    if not gics:
        return {GICS_LEVEL_INPUT: GICS_LEVELS['sector'][0], GICS_LEVEL_INPUTS['sector']: settings['selected_sectors']}
    values = {GICS_LEVEL_INPUT: GICS_LEVELS[gics['level']][0]}
    levels = list(GICS_LEVELS)
    for level in levels[:levels.index(gics['level']) + 1]:
        codes = sorted({parent_code(c, level) for c in gics['codes']})
        values[GICS_LEVEL_INPUTS[level]] = sorted(level_names(level)[c] for c in codes)
    return values


def widget_values(document):
    """Create a complete update before touching widgets (including hidden mode controls)."""
    d = validate(document)
    s, mode = d['settings'], d['data_mode']
    values = {'data_mode_input': 'WRDS' if mode == 'wrds' else 'Legacy',
              'restrict_fossil_fuels_input': s['restrict_fossil_fuels'],
              'weighting_method_input': ('Rank Weight' if s.get('use_rank_weight') else
                                         'Market Cap Weight' if s['use_market_cap_weight'] else 'Equal Weight'),
              'factor_combination_input': s['factor_combination'].title(),
              'sector_filter_enabled_input': s['sector_filter_enabled'],
              'initial_aum_input': float(s['initial_aum']),
              'trading_cost_bps_input': int(s['trading_cost_bps'])}
    prefix = 'wrds_' if mode == 'wrds' else ''
    values[prefix + 'start_year_input'] = s['start_year']
    values[prefix + 'end_year_input'] = s['end_year']
    if s['sector_filter_enabled'] and mode == 'wrds':
        values.update(gics_widget_values(s))
    elif s['sector_filter_enabled']:
        values['selected_sectors_input'] = s['selected_sectors']
    if mode == 'wrds':
        values['wrds_frequency_input'] = next(k for k, v in config.WRDS_FREQUENCY_OPTIONS.items()
                                              if v == s['frequency'])
        # The Hold choice: a file without one (older files too) holds the top 10%
        values[HOLD_INPUT] = HOLD_COUNT if 'top_n' in s else HOLD_PCT
        values[TOP_PCT_INPUT] = int(s.get('top_pct', DEFAULT_TOP_PCT))
        values[TOP_N_INPUT] = int(s.get('top_n', DEFAULT_TOP_N))
        # The liquidity limit: a file without one (older files too) has no limit
        values[LIQUIDITY_INPUT] = limit_label(s.get('liquidity_limit'))
        # Volatility targeting: a file without it (older files too) has it off
        values.update(vol_target_ui.widget_values(s.get('vol_target')))
    else:
        values['delisting_strategy_input'] = {
            'zero_return': 'Zero Return', 'hold_cash': 'Hold Cash', 'reinvest': 'Reinvest',
        }[s['delisting_strategy']]
    by_column = {m['column']: (label, m) for label, m in catalog(mode).items()}
    selected = {}
    for f in d['factors']:
        label, meta = by_column[f['column']]
        selected[label] = f['direction']
        values[f"factor_dir_{meta['key']}"] = 'Higher is better' if f['direction'] == 'top' else 'Lower is better'
    values['factor_builder_selected'] = selected
    return values
