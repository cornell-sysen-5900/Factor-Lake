"""Compare: green marks the best value in each row, by the Streamlit app's rule (app/compare.py)."""

import random

import pytest
from app import compare as main_compare
from fakes import FakeBacktestInvoker, sample_wrds_result
from fastapi.testclient import TestClient

from fl_web import compare
from fl_web.main import create_app
from fl_web.run_store import InMemoryRunStore
from fl_web.storage import ReadOnlyS3Store


def _record(**result):
    job = {"initial_aum": 1000.0}
    return {"job": job, "result": {**sample_wrds_result(1000.0), **result}}


def _best(rows, name):
    return [cell["best"] for cell in next(r for r in rows if r["name"] == name)["cells"]]


def test_best_is_the_best_of_the_row_not_better_than_the_benchmark():
    # Both Sharpes are below the benchmark's 0.541: the old colours showed both red
    rows = compare.comparison_rows([
        _record(cagr=0.12, sharpe_portfolio=0.50, max_drawdown_portfolio=-0.40, win_rate=0.55, information_ratio=0.1),
        _record(cagr=0.09, sharpe_portfolio=0.40, max_drawdown_portfolio=-0.60, win_rate=0.54, information_ratio=0.2),
    ])
    assert _best(rows, "CAGR") == [True, False]
    assert _best(rows, "Sharpe") == [True, False]
    assert _best(rows, "Max Drawdown") == [True, False]      # the smallest loss
    assert _best(rows, "Win Rate") == [True, False]
    assert _best(rows, "Information Ratio") == [False, True]


def test_ties_are_all_best_and_a_full_tie_or_one_number_has_no_best():
    rows = compare.comparison_rows([
        _record(cagr=0.10001, sharpe_portfolio=0.5, win_rate=None),
        _record(cagr=0.10002, sharpe_portfolio=0.5, win_rate=0.6),
        _record(cagr=0.05, sharpe_portfolio=0.5, win_rate=None),
    ])
    assert _best(rows, "CAGR") == [True, True, False]        # 10.00% and 10.00% look the same
    assert _best(rows, "Sharpe") == [False, False, False]    # every analysis ties
    assert _best(rows, "Win Rate") == [False, False, False]  # one number: nothing to compare
    assert [c["text"] for c in next(r for r in rows if r["name"] == "Win Rate")["cells"]] == ["n/a", "60.0%", "n/a"]


@pytest.mark.parametrize("seed", range(20))
def test_best_positions_match_the_streamlit_app(seed):
    rng = random.Random(seed)
    values = [rng.choice([None, 0.1, 0.25, 0.25004, round(rng.uniform(-1, 1), 5)]) for _ in range(rng.randint(2, 4))]
    for row in compare.ROWS:
        main_row = main_compare.Row("Risk", row.name, lambda a: None, str, row.best, row.decimals)
        assert compare.best_positions(row, values) == main_compare.best_positions(main_row, values)
    lower = compare.Row("Volatility", lambda r: None, str, best="lower")
    main_lower = main_compare.Row("Risk", "Volatility", lambda a: None, str, "lower", 4)
    assert compare.best_positions(lower, values) == main_compare.best_positions(main_lower, values)


def test_the_rows_that_exist_in_both_apps_have_the_same_better_side():
    for row in compare.ROWS:
        if row.name in main_compare.ROWS_BY_NAME:
            assert row.best == main_compare.ROWS_BY_NAME[row.name].best, row.name


def test_compare_page_marks_the_best_cell_only():
    results = {"a" * 64: dict(cagr=0.12, sharpe_portfolio=0.50), "b" * 64: dict(cagr=0.09, sharpe_portfolio=0.40)}

    class Store(ReadOnlyS3Store):
        def load_saved_analysis(self, raw_id):
            job = {"kind": "backtest", "data_mode": "wrds", "frequency": "quarterly", "initial_aum": 1000.0}
            return {"id": raw_id, "job": job, "result": {**sample_wrds_result(1000.0), **results[raw_id]},
                    "summary": f"Saved {raw_id[:2]}"}

    app = create_app(root_path="", store=InMemoryRunStore(), invoker=FakeBacktestInvoker(),
                     s3_store=Store(bucket="mock-bucket"), self_lambda_name="", background_launcher=lambda fn: fn())
    client = TestClient(app)
    client.post("/partials/compare/update", data={"slot_0": "a" * 64, "slot_1": "b" * 64})
    page = client.get("/compare").text

    assert '<td class="best-cell">12.00%</td>' in page and '<td class="">9.00%</td>' in page
    assert '<td class="best-cell">0.500</td>' in page and '<td class="">0.400</td>' in page
    table = page.split("<tbody>")[1]
    assert 'class="pos"' not in table and 'class="neg"' not in table
    assert "Green marks the best value in each row" in page
