"""
Scoreboard: every saved analysis is listed (all pages of the results folder, not the first
objects) and ranked by the same rules as the Streamlit scoreboard (app/scoreboard.py).
"""

import json
import random
from datetime import datetime, timedelta, timezone

import pytest
from app import scoreboard as main_board
from fakes import FakeBacktestInvoker
from fastapi.testclient import TestClient

from fl_web import scoreboard, storage
from fl_web.main import create_app
from fl_web.run_store import InMemoryRunStore
from fl_web.storage import ReadOnlyS3Store, SavedAnalysisListError

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _scores(sharpe, mode="wrds", cagr=0.1, start=2010, end=2020, factors=("ROE",)):
    return {"v": 1, "mode": mode, "frequency": "Quarterly" if mode == "wrds" else "Annual", "combination": "mixing",
            "start_year": start, "end_year": end, "initial_aum": 1000.0, "trading_cost_bps": 0.0,
            "factors": list(factors),
            "metrics": {"final_value": 2000.0, "total_return": 1.0, "cagr": cagr, "outperformance": 0.05,
                        "sharpe": sharpe, "max_drawdown": -0.3, "volatility": 0.2, "win_rate": 0.55}}


def _analysis_id(number: int) -> str:
    return f"{number:064x}"


class FakeS3:
    """A results folder served one small page at a time, counting the calls."""

    def __init__(self, objects, page_size=100, fail_listing=False):
        self.objects = objects                   # {key: (LastModified, metadata)}
        self.page_size = page_size
        self.fail_listing = fail_listing
        self.list_calls = 0
        self.head_calls = 0

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None, **kwargs):  # noqa: N803 (boto3 names)
        if self.fail_listing:
            raise RuntimeError("AccessDenied")
        self.list_calls += 1
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start:start + self.page_size]
        more = start + self.page_size < len(keys)
        return {"Contents": [{"Key": k, "LastModified": self.objects[k][0]} for k in page],
                "IsTruncated": more, **({"NextContinuationToken": str(start + self.page_size)} if more else {})}

    def head_object(self, Bucket, Key):  # noqa: N803
        self.head_calls += 1
        return {"Metadata": self.objects[Key][1]}


def _folder(count=250):
    """`count` scored WRDS analyses whose Sharpe rises with the key, plus files that are not analyses."""
    prefix = "factor-lake-data/backtest-results/"
    objects = {}
    for n in range(count):
        meta = {"kind": "backtest", "summary": f"Strategy {n}",
                "scores": json.dumps(_scores(sharpe=n / 100.0, start=2000 + n % 20, factors=(f"F{n}",)))}
        objects[f"{prefix}{_analysis_id(n)}.json"] = (T0 + timedelta(minutes=n), meta)
        objects[f"{prefix}{_analysis_id(n)}.holdings.parquet"] = (T0, {})
    objects[f"{prefix}{_analysis_id(9001)}.json"] = (T0, {"kind": "cohort", "summary": "A cohort comparison"})
    objects[f"{prefix}{_analysis_id(9002)}.json"] = (T0, {"kind": "ranked", "summary": "A ranked list"})
    objects[f"{prefix}{_analysis_id(9003)}.json"] = (T0, {"kind": "backtest", "summary": "Saved before scores"})
    objects[f"{prefix}{_analysis_id(9004)}.json"] = (T0, {"kind": "backtest", "summary": "A Legacy analysis",
                                                           "scores": json.dumps(_scores(9.9, mode="legacy"))})
    objects[f"{prefix}notes.json"] = (T0, {})
    return objects


def _app(client_s3):
    store = ReadOnlyS3Store(bucket="mock-bucket", prefix="factor-lake-data", client=client_s3)
    app = create_app(root_path="", store=InMemoryRunStore(), invoker=FakeBacktestInvoker(), s3_store=store,
                     self_lambda_name="", background_launcher=lambda fn: fn())
    return app, store


def test_every_page_of_the_results_folder_is_listed():
    s3 = FakeS3(_folder(250), page_size=100)
    _, store = _app(s3)
    listing = store.list_scored_analyses()

    assert s3.list_calls >= 5                      # 504 objects, 100 a page: far past the first page
    ids = {e["analysis_id"] for e in listing["entries"]}
    assert {_analysis_id(n) for n in range(250)} <= ids
    assert _analysis_id(9001) not in ids and _analysis_id(9002) not in ids      # not analyses
    assert listing["total"] == 254                 # every saved result: the .json files with an ID
    assert [e["analysis_id"] for e in listing["entries"]][0] == _analysis_id(249)   # newest first


def test_the_best_analysis_ranks_first_wherever_its_object_is():
    app, _ = _app(FakeS3(_folder(250), page_size=100))
    page = TestClient(app).get("/scoreboard").text
    # The highest Sharpe is the last key of the folder: the old code never read past the first 90
    first_row = page.split("<tbody>")[1].split("</tr>")[0]
    assert "#1" in first_row and "Strategy 249" in first_row and "2.4900" in first_row
    assert "Showing 20 of 250 ranked analyses" in page
    assert "1 Legacy analyses are hidden" in page and "1 older analyses have no saved scores" in page
    assert "A cohort comparison" not in page and "A ranked list" not in page

    everything = TestClient(app).get("/scoreboard?show=all&source=all&rank_by=sharpe").text
    assert "Showing 251 of 251 ranked analyses" in everything
    assert "A Legacy analysis" in everything.split("<tbody>")[1].split("</tr>")[0]   # Sharpe 9.9 leads


def test_scores_are_read_at_most_once_a_minute_unless_refreshed(monkeypatch):
    s3 = FakeS3(_folder(30))
    app, store = _app(s3)
    client = TestClient(app)
    client.get("/scoreboard")
    calls = (s3.list_calls, s3.head_calls)
    client.get("/scoreboard?rank_by=cagr")
    assert (s3.list_calls, s3.head_calls) == calls
    client.get("/scoreboard?refresh=1")
    assert s3.list_calls > calls[0] and s3.head_calls > calls[1]

    calls = (s3.list_calls, s3.head_calls)
    monkeypatch.setattr(storage, "SCORES_CACHE_SECONDS", 0.0)
    client.get("/scoreboard")
    assert s3.list_calls > calls[0]


def test_only_the_newest_results_are_read_when_there_are_very_many(monkeypatch):
    monkeypatch.setattr(storage, "MAX_LISTED", 50)
    s3 = FakeS3(_folder(120))
    _, store = _app(s3)
    listing = store.list_scored_analyses()
    assert s3.head_calls == 50
    assert {e["analysis_id"] for e in listing["entries"]} == {_analysis_id(n) for n in range(70, 120)}


def test_a_listing_error_is_shown():
    app, store = _app(FakeS3({}, fail_listing=True))
    with pytest.raises(SavedAnalysisListError):
        store.list_scored_analyses()
    page = TestClient(app).get("/scoreboard")
    assert page.status_code == 200 and "Could not list saved analyses in S3" in page.text


def test_metrics_match_the_streamlit_scoreboard():
    assert [(m.key, m.name, m.best, m.percent, m.decimals) for m in scoreboard.METRICS] == \
           [(m.key, m.name, m.best, m.percent, m.decimals) for m in main_board.METRICS]
    assert scoreboard.METRICS_BY_KEY[scoreboard.DEFAULT_RANK].name == main_board.DEFAULT_RANK
    assert scoreboard.TOP_ROWS == main_board.TOP_ROWS
    assert storage.MAX_LISTED == 1000 and storage.NOT_ANALYSES == ("cohort", "ranked")


def _random_entries(seed: int, count: int = 60):
    rng = random.Random(seed)
    entries = []
    for n in range(count):
        scores = _scores(sharpe=rng.choice([0.5, 0.75, 1.0, None, round(rng.uniform(-1, 2), 6)]),
                         mode=rng.choice(["wrds", "legacy"]), cagr=rng.choice([0.1, 0.12, None]),
                         start=rng.choice([2005, 2010]), factors=rng.choice([("ROE",), ("ROE", "ROA")]))
        scores["metrics"]["volatility"] = rng.choice([0.2, 0.25, None])
        scores["initial_aum"] = rng.choice([1000.0, 5000.0])
        entries.append({"analysis_id": _analysis_id(n), "summary": f"S{n}", "scores": scores,
                        "saved_at": T0 + timedelta(minutes=rng.randrange(1000))})
    return entries


@pytest.mark.parametrize("seed", range(5))
def test_ranking_and_folding_match_the_streamlit_scoreboard(seed):
    entries = _random_entries(seed)
    kept, folded = scoreboard.distinct_entries(entries)
    main_kept, main_folded = main_board.distinct_entries(entries)
    assert ([e["analysis_id"] for e in kept], folded) == ([e["analysis_id"] for e in main_kept], main_folded)
    assert folded > 0                                  # the sample does contain repeats

    for metric in scoreboard.METRICS:
        mine = scoreboard.rank_entries(kept, metric.key)
        theirs = main_board.rank_entries(main_kept, metric.name)
        assert [(e["analysis_id"], e["rank"]) for e in mine] == [(e["analysis_id"], e["rank"]) for e in theirs]


def test_ties_share_a_rank_and_lower_volatility_ranks_first():
    entries = [
        {"analysis_id": _analysis_id(1), "summary": "a", "saved_at": T0, "scores": _scores(1.0, start=2001)},
        {"analysis_id": _analysis_id(2), "summary": "b", "saved_at": T0, "scores": _scores(1.0, start=2002)},
        {"analysis_id": _analysis_id(3), "summary": "c", "saved_at": T0, "scores": _scores(0.5, start=2003)},
    ]
    entries[2]["scores"]["metrics"]["volatility"] = 0.1
    assert [e["rank"] for e in scoreboard.rank_entries(entries, "sharpe")] == [1, 1, 3]
    assert scoreboard.rank_entries(entries, "volatility")[0]["analysis_id"] == _analysis_id(3)
