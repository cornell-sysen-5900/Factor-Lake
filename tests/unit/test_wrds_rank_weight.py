"""
Rank Weight (src/wrds_engine.rank_weights): of n ranked stocks, rank r gets n - r + 1 points and
each weight is its points over the total. Checked by hand on small universes (one factor, Lower is
better, Mixing sleeves, Mixing with Top N's shared turns, Top 100% with and without factors), on a
backtest's actual returns, and in the app: the job and its key, Compare, the calculation preview,
strategy files, the sidebar, the Run button, the holdings and reopening a saved run.
"""
import json

import numpy as np
import pandas as pd
import pytest

from app import rank_weight_ui, strategy_config
from app.calculation_preview import build_wrds_calculation_preview
from app.compare import ROWS_BY_NAME
from app.wrds_tables import holdings_display_table
from src.backtest_jobs import job_hash
from src.wrds_engine import rank_weights, run_periods, select_positions, weight_ranks
from src.wrds_jobs import build_wrds_job, describe_weighting
from src.wrds_service import summarize_wrds_job
from tests.unit.test_saved_runs import _assert_clean, _click_main_tab, _open_tab
from tests.unit.test_wrds_results import s3  # noqa: F401 (fixture)
from tests.unit.test_wrds_saved import manager, new_session  # noqa: F401 (fixtures)
from tests.unit.wrds_fixtures import month_ends, synthetic_frames

DATE = pd.Timestamp('2010-09-30')
SETTINGS = {'frequency': 'quarterly', 'start_year': 2010, 'end_year': 2012, 'initial_aum': 1000.0}


def _universe(**factors):
    """One date's universe: permno 1, 2, ... with these factor values (NaN = no score)."""
    n = len(next(iter(factors.values())))
    return pd.DataFrame({'date': DATE, 'permno': np.arange(1, n + 1), 'mkt_cap_musd': 100.0,
                         **{f: np.asarray(v, dtype=float) for f, v in factors.items()}})


def _held(positions):
    """Each permno's rank, weight rank and summed weight, best weight first."""
    table = positions.groupby('permno').agg(rank=('rank', 'min'), weight_rank=('weight_rank', 'min'),
                                            weight=('weight', 'sum'))
    return table.sort_values(['weight', 'rank'], ascending=[False, True])


# ---------- The rule, by hand ----------

def test_points_go_from_n_for_the_best_to_1_for_the_last_and_back_to_ranks():
    dates = pd.Series([DATE] * 4 + [DATE + pd.offsets.MonthEnd(1)] * 2)
    rank = pd.Series([1, 2, 3, 4, 1, np.nan])           # an unscored stock gets 1, like the last
    points = rank_weights(rank, dates)
    assert points.tolist() == [4, 3, 2, 1, 1, 1]
    assert weight_ranks(points, dates).tolist() == [1, 2, 3, 4, 1, 1]


@pytest.mark.parametrize('kwargs, n', [({'top_n': 4}, 4), ({'top_pct': 50.0}, 5)])
def test_one_factor_weights_are_linear_in_its_rank(kwargs, n):
    positions = select_positions(_universe(f_roe=range(1, 11)), ['f_roe'], {'f_roe': 'top'}, 'integrating',
                                 use_rank_weight=True, **kwargs)
    held = _held(positions)
    total = n * (n + 1) / 2
    assert held.index.tolist() == list(range(10, 10 - n, -1))         # the highest values, best first
    np.testing.assert_allclose(held['weight'], np.arange(n, 0, -1) / total)
    assert held['rank'].tolist() == held['weight_rank'].tolist() == list(range(1, n + 1))


def test_lower_is_better_gives_the_most_to_the_lowest_value():
    positions = select_positions(_universe(f_debt=range(1, 11)), ['f_debt'], {'f_debt': 'bottom'}, 'integrating',
                                 top_n=4, use_rank_weight=True)
    held = _held(positions)
    assert held.index.tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(held['weight'], [0.4, 0.3, 0.2, 0.1])


def test_mixing_with_top_pct_ranks_each_sleeve_by_its_own_factor_with_half_the_money():
    universe = _universe(f_roe=range(1, 11), f_btp=range(10, 0, -1))
    positions = select_positions(universe, ['f_roe', 'f_btp'], {}, 'mixing', top_pct=30.0, use_rank_weight=True)
    by_sleeve = positions.sort_values(['sleeve', 'rank'])
    np.testing.assert_allclose(by_sleeve.groupby('sleeve')['weight'].sum(), [0.5, 0.5])
    np.testing.assert_allclose(by_sleeve['weight'], np.array([3, 2, 1, 3, 2, 1]) / 6 / 2)
    assert by_sleeve['permno'].tolist() == [10, 9, 8, 1, 2, 3]


def test_mixing_with_top_n_weights_by_turn_so_stocks_picked_in_one_turn_share_a_weight():
    # Two factors ranking the stocks the same way: the sleeves take turns, each skipping the
    # stock the other just picked, so the holdings' ranks read 1, 2, 3, 4 but the turns 1, 1, 2, 2
    universe = _universe(f_roe=range(1, 11), f_roa=range(1, 11))
    positions = select_positions(universe, ['f_roe', 'f_roa'], {}, 'mixing', top_n=4, use_rank_weight=True)
    held = positions.sort_values('rank')
    assert held['permno'].tolist() == [10, 9, 8, 7] and held['rank'].tolist() == [1, 2, 3, 4]
    assert held['weight_rank'].tolist() == [1, 1, 2, 2]
    np.testing.assert_allclose(held['weight'], [1 / 3, 1 / 3, 1 / 6, 1 / 6])


def test_at_top_100_percent_every_stock_is_held_and_the_factor_sets_the_weights():
    values = [1, 2, 3, np.nan, 5, 6]                     # permno 4 has no score
    positions = select_positions(_universe(f_roe=values), ['f_roe'], {'f_roe': 'top'}, 'integrating',
                                 top_pct=100.0, use_rank_weight=True)
    held = _held(positions)
    assert sorted(held.index) == [1, 2, 3, 4, 5, 6]
    # Five scored stocks get 5..1 points; the unscored one gets 1 point and the last weight rank
    points = pd.Series({6: 5, 5: 4, 3: 3, 2: 2, 1: 1, 4: 1}, dtype=float)
    np.testing.assert_allclose(held['weight'].sort_index(), (points / points.sum()).sort_index())
    assert held.loc[4, 'weight_rank'] == 5 and held.loc[6, 'weight_rank'] == 1
    # So Rank and Weight Rank differ for it: its Rank comes after every scored stock
    assert held.loc[4, 'rank'] == 6 and held.loc[1, 'rank'] == held.loc[1, 'weight_rank'] == 5
    note = rank_weight_ui.holdings_note({'use_rank_weight': True, 'top_pct': 100.0}, 'integrating')
    assert 'its Rank comes after every scored stock' in note


def _mixing_holdings(**hold):
    """A one-period rank weighted Mixing backtest's holdings: f_roe ranks by permno, mom_12_1 the reverse."""
    frames = synthetic_frames('2010-09', '2010-10', n_stocks=30, seed=5, membership=1.0)
    t0, t1 = month_ends('2010-09', '2010-10')
    frames.panel = frames.panel[frames.panel['date'] == t0].reset_index(drop=True)
    frames.panel['f_roe'] = frames.panel['permno'].astype(float)
    frames.panel['mom_12_1'] = -frames.panel['permno'].astype(float)
    _, holdings = run_periods(frames.data(), [t0, t1], ['f_roe', 'mom_12_1'], {'f_roe': 'top', 'mom_12_1': 'top'},
                              1000.0, 12, factor_combination='mixing', use_rank_weight=True,
                              factor_labels={'f_roe': 'ROE', 'mom_12_1': 'Momentum'}, **hold)
    return holdings


def test_each_factors_part_of_the_weight_explains_mixing_top_n_turns():
    # 2 factors holding 3 stocks: ROE gets turns 1 and 2, Momentum only turn 1.
    # Turn 1 is worth 2 points and turn 2 is worth 1: ROE gets 3 of 5 points (60%), Momentum 2 of 5 (40%)
    holdings = _mixing_holdings(top_n=3)
    parts = holdings[['sleeve_weight_0', 'sleeve_weight_1']]
    np.testing.assert_allclose(parts.sum(axis=1), holdings['weight'])
    np.testing.assert_allclose(parts.sum(), [0.6, 0.4])
    labels = {'f_roe': 'ROE', 'mom_12_1': 'Momentum'}
    table = rank_weight_ui.factor_contributions(holdings, ['f_roe', 'mom_12_1'], labels)
    assert table.to_dict('records') == [
        {'Factor': 'ROE', 'Stocks Picked': 2, 'Weight %': pytest.approx(60.0)},
        {'Factor': 'Momentum', 'Stocks Picked': 1, 'Weight %': pytest.approx(40.0)}]
    shown = holdings_display_table(holdings, ['f_roe', 'mom_12_1'], {'f_roe': 'ROE', 'mom_12_1': 'Momentum'})
    columns = list(shown.columns)
    assert columns[columns.index('Weight %') + 1:columns.index('Weight %') + 3] == ['From ROE %', 'From Momentum %']
    np.testing.assert_allclose(shown['From ROE %'] + shown['From Momentum %'], shown['Weight %'])


def test_a_stock_both_factors_pick_gets_both_parts_of_its_weight():
    # Top 100%: both sleeves hold every stock, so each stock's weight is its two parts added up
    holdings = _mixing_holdings(top_pct=100.0)
    assert (holdings[['sleeve_weight_0', 'sleeve_weight_1']] > 0).all().all()
    np.testing.assert_allclose(holdings['sleeve_weight_0'] + holdings['sleeve_weight_1'], holdings['weight'])
    np.testing.assert_allclose(holdings[['sleeve_weight_0', 'sleeve_weight_1']].sum(), [0.5, 0.5])
    # Only rank weighted Mixing runs have the parts; others keep their holdings columns
    partial = holdings.drop(columns='sleeve_weight_1')
    assert rank_weight_ui.factor_contributions(partial, ['f_roe', 'mom_12_1'], {}) is None
    assert rank_weight_ui.factor_contributions(holdings, [], {}) is None


def test_rank_weight_without_a_factor_is_refused_at_every_hold_and_layer():
    universe = _universe(f_roe=range(1, 6))
    with pytest.raises(ValueError, match='Rank weighting needs at least one factor'):
        select_positions(universe, [], {}, 'mixing', top_pct=100.0, use_rank_weight=True)
    for hold in ({'top_pct': 100.0}, {'top_n': 5}, {}):
        settings = {**SETTINGS, **hold, 'use_rank_weight': True}
        with pytest.raises(ValueError, match='Rank weighting needs at least one factor'):
            build_wrds_job('backtest', [], {}, settings)
        assert rank_weight_ui.needs_factor(settings)
    # Equal and market cap weight still hold the whole filter without a factor
    assert not rank_weight_ui.needs_factor({**SETTINGS, 'top_pct': 100.0})
    assert not rank_weight_ui.needs_factor({**SETTINGS, 'top_pct': 100.0, 'use_market_cap_weight': True})
    with pytest.raises(ValueError, match='market cap or rank, not both'):
        select_positions(universe, ['f_roe'], {}, 'mixing', use_market_cap_weight=True, use_rank_weight=True)


# ---------- A backtest's actual returns ----------

def test_a_rank_weighted_period_earns_the_rank_weighted_return_of_its_stocks():
    frames = synthetic_frames('2010-09', '2010-10', n_stocks=30, seed=5, membership=1.0)
    t0, t1 = month_ends('2010-09', '2010-10')
    frames.panel = frames.panel[frames.panel['date'] == t0].reset_index(drop=True)
    frames.panel['f_roe'] = frames.panel['permno'].astype(float)          # rank by permno, highest first
    data = frames.data()
    results, holdings = run_periods(data, [t0, t1], ['f_roe'], {'f_roe': 'top'}, 1000.0, 12,
                                    top_n=5, factor_combination='integrating', use_rank_weight=True)
    returns = frames.returns[frames.returns['month_end'] == t1].set_index('permno')['ret_m']
    best = frames.panel['permno'].nlargest(5).tolist()
    assert holdings.sort_values('rank')['permno'].tolist() == best
    weights = np.arange(5, 0, -1) / 15
    np.testing.assert_allclose(holdings.sort_values('rank')['weight'], weights)
    expected = float((weights * returns.reindex(best).fillna(0.0).to_numpy()).sum())
    assert results['yearly_returns'][0] == pytest.approx(expected * 100.0)
    assert holdings['contribution'].sum() == pytest.approx(expected)

    equal, _ = run_periods(data, [t0, t1], ['f_roe'], {'f_roe': 'top'}, 1000.0, 12,
                           top_n=5, factor_combination='integrating')
    assert equal['yearly_returns'][0] == pytest.approx(returns.reindex(best).fillna(0.0).mean() * 100.0)
    assert 'weight_rank' not in _ and holdings['weight_rank'].tolist() == holdings['rank'].tolist()


# ---------- Jobs, Compare, preview and strategy files ----------

def test_the_three_weightings_are_three_analyses_and_equal_and_cap_keep_their_keys():
    jobs = {name: build_wrds_job('backtest', ['f_roe'], {'f_roe': 'top'}, {**SETTINGS, **extra})
            for name, extra in [('Equal Weighted', {}), ('Market Cap Weighted', {'use_market_cap_weight': True}),
                                ('Rank Weighted', {'use_rank_weight': True})]}
    assert len({job_hash(job, 'v') for job in jobs.values()}) == 3
    assert 'use_rank_weight' not in jobs['Equal Weighted'] and 'use_rank_weight' not in jobs['Market Cap Weighted']
    assert jobs['Rank Weighted']['use_rank_weight'] is True
    for name, job in jobs.items():
        assert describe_weighting(job) == ROWS_BY_NAME['Weighting'].value({'job': job}) == name
    assert summarize_wrds_job(jobs['Rank Weighted']).endswith('| Rank Weighted')
    assert 'Rank' not in summarize_wrds_job(jobs['Equal Weighted'])


def test_the_preview_says_which_rank_the_weight_comes_from():
    def preview(**extra):
        job = build_wrds_job('backtest', ['f_roe', 'f_roa'], {}, {**SETTINGS, 'use_rank_weight': True, **extra})
        built = build_wrds_calculation_preview(job)
        return built['formula'], ' '.join(text for _, text in built['steps'])
    formula, steps = preview(top_n=4)
    assert 'the turn that picked i, not its rank by z_k' in formula
    assert 'not by its rank in its factor' in steps
    formula, steps = preview(top_pct=100.0)
    assert 'with Rank Weight they set the weights' in formula and 'they rank them and so set their weights' in steps
    assert 'do not change which stocks are held or their weights' not in steps


def test_a_strategy_file_keeps_rank_weight_and_refuses_what_cannot_run():
    settings = {**SETTINGS, 'data_mode': 'wrds', 'use_market_cap_weight': False, 'restrict_fossil_fuels': False,
                'factor_combination': 'mixing', 'selected_sectors': None, 'use_rank_weight': True}
    document = strategy_config.build(settings, ['f_roe'], {'f_roe': 'bottom'}, mode='wrds')
    assert document['settings']['use_rank_weight'] is True
    restored = strategy_config.loads(strategy_config.dumps(document))
    assert strategy_config.widget_values(restored)['weighting_method_input'] == 'Rank Weight'
    plain = strategy_config.build({**settings, 'use_rank_weight': False}, ['f_roe'], {}, mode='wrds')
    assert 'use_rank_weight' not in plain['settings']
    assert strategy_config.widget_values(plain)['weighting_method_input'] == 'Equal Weight'
    for change, message in [({'use_rank_weight': False}, 'must be true'),
                            ({'use_market_cap_weight': True}, 'not both')]:
        bad = json.loads(json.dumps(document))
        bad['settings'].update(change)
        with pytest.raises(ValueError, match=message):
            strategy_config.validate(bad)
    no_factor = json.loads(json.dumps(document))
    no_factor['settings']['top_pct'], no_factor['factors'] = 100, []
    with pytest.raises(ValueError, match='Rank weighting needs at least one factor'):
        strategy_config.validate(no_factor)


def test_the_holdings_show_weight_rank_only_for_rank_weighted_runs():
    row = {'rank': 2, 'ticker': 'A', 'name': 'A Co', 'sector': 'Energy', 'score': 1.0, 'weight': 0.25,
           'shares': 1.0, 'buy_price': 10.0, 'dollar_value': 10.0, 'period_return': 0.0, 'contribution': 0.0,
           'delisted': False, 'permno': 1, 'missing_return_months': 0}
    plain = holdings_display_table(pd.DataFrame([row]), [], {})
    ranked = holdings_display_table(pd.DataFrame([{**row, 'weight_rank': 1}]), [], {})
    assert rank_weight_ui.WEIGHT_RANK_HEADER not in plain
    columns = list(ranked.columns)
    assert columns.index(rank_weight_ui.WEIGHT_RANK_HEADER) + 1 == columns.index('Weight %')
    assert ranked[rank_weight_ui.WEIGHT_RANK_HEADER].tolist() == [1]
    assert rank_weight_ui.holdings_note({}, 'mixing') is None
    assert 'the turn that picked it' in rank_weight_ui.holdings_note({'use_rank_weight': True, 'top_n': 4}, 'mixing')
    assert 'within its factor' in rank_weight_ui.holdings_note({'use_rank_weight': True}, 'mixing')


def test_the_sidebar_note_matches_the_combination_and_hold():
    assert 'Stocks are ranked by their combined score' in rank_weight_ui.sidebar_info('integrating', 10.0)
    assert 'With 5 stocks the best gets 33.3%' in rank_weight_ui.sidebar_info('integrating', None, 5)
    top_n = rank_weight_ui.sidebar_info('mixing', None, 4)
    assert 'not by each factor' in top_n and '33.3%, 33.3%, 16.7% and 16.7%' in top_n
    assert 'With 50 stocks' not in top_n
    whole = rank_weight_ui.sidebar_info('mixing', 100.0)
    assert 'still set the weights' in whole and 'add at least one factor' in whole


# ---------- The app ----------

def _wrds(at, *factor_keys):
    at.sidebar.number_input(key='wrds_start_year_input').set_value(2010).run()
    at.sidebar.number_input(key='wrds_end_year_input').set_value(2012).run()
    for key in factor_keys:
        at.button(key=f'factor_add_{key}').click().run()
    _click_main_tab(at, 'Analysis')
    _assert_clean(at)


def _jobs(at):
    """Records every job the in-process Lambda receives in at.jobs."""
    at.jobs, invoke = [], at.fake_lambda.invoke

    def record(FunctionName, InvocationType, Payload):
        event = json.loads(Payload)
        at.jobs.append(event.get('job', event))
        return invoke(FunctionName, InvocationType, Payload)
    at.fake_lambda.invoke = record
    return at


def test_rank_weight_at_100_percent_without_a_factor_disables_run_with_a_message(new_session):
    at = new_session()
    _wrds(at)
    at.sidebar.number_input(key='wrds_top_pct_input').set_value(100).run()
    assert not at.button(key='run_wrds_analysis').disabled                 # Equal Weight: no factor needed
    at.sidebar.radio(key='weighting_method_input').set_value('Rank Weight').run()
    assert at.button(key='run_wrds_analysis').disabled
    assert rank_weight_ui.NEEDS_FACTOR in [w.value for w in at.warning]
    assert rank_weight_ui.WHOLE_FILTER_CAPTION in [c.value for c in at.sidebar.caption]
    assert any('still set the weights' in i.value for i in at.sidebar.info)
    _assert_clean(at)


def test_a_rank_weighted_run_is_sent_shown_and_reopened_as_rank_weighted(new_session):
    at = _jobs(new_session())
    _wrds(at, 'w_roe', 'w_mom_12_1')
    radio = at.sidebar.radio(key='weighting_method_input')
    assert radio.options == ['Equal Weight', 'Market Cap Weight', 'Rank Weight']
    radio.set_value('Rank Weight').run()
    at.sidebar.radio(key='wrds_hold_input').set_value('Top N stocks').run()
    at.sidebar.number_input(key='wrds_top_n_input').set_value(6).run()
    assert any('not by each factor' in i.value for i in at.sidebar.info)
    _click_main_tab(at, 'Analysis')
    at.button(key='run_wrds_analysis').click().run()
    _assert_clean(at)
    job = next(j for j in reversed(at.jobs) if j.get('kind') == 'backtest')
    run = at.session_state['saved_runs'][0]
    assert job['use_rank_weight'] is True and run['settings']['use_rank_weight'] is True

    _click_main_tab(at, 'Results')
    assert '**Weighting:** Rank Weighted' in [c.value for c in at.caption]
    assert any(c.value.startswith('**Rank Weight:** Rank is the stock') for c in at.caption)
    holdings = next(df.value for df in at.main.dataframe if rank_weight_ui.WEIGHT_RANK_HEADER in df.value)
    for _, same_turn in holdings.groupby(rank_weight_ui.WEIGHT_RANK_HEADER):
        assert same_turn['Weight %'].nunique() == 1                       # one weight per turn
    assert holdings.groupby(rank_weight_ui.WEIGHT_RANK_HEADER)['Weight %'].first().is_monotonic_decreasing
    # Each factor's weight contribution: 6 stocks, 3 turns each, so half the money each
    assert f'**{rank_weight_ui.CONTRIBUTIONS_TITLE}**' in ' '.join(m.value for m in at.main.markdown)
    factor_weights = next(df.value for df in at.main.dataframe if 'Stocks Picked' in df.value)
    assert factor_weights['Stocks Picked'].tolist() == [3, 3]
    np.testing.assert_allclose(factor_weights['Weight %'], [50.0, 50.0])
    parts = [c for c in holdings.columns if c.startswith('From ')]
    assert len(parts) == 2
    np.testing.assert_allclose(holdings[parts].sum(axis=1), holdings['Weight %'])

    theirs = new_session()
    _click_main_tab(theirs, 'Results')
    theirs.text_input(key='open_analysis_id').set_value(run['compute']['hash']).run()
    theirs.button(key='open_analysis_btn').click().run()
    _assert_clean(theirs)
    opened = theirs.session_state['saved_runs'][0]
    assert opened['settings']['use_rank_weight'] is True and opened['settings']['top_n'] == 6
    _open_tab(theirs, opened['label'])
    assert '**Weighting:** Rank Weighted' in [c.value for c in theirs.caption]
