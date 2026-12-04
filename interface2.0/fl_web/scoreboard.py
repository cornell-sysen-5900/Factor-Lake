"""
Scoreboard rules, the same as the Streamlit app's (app/scoreboard.py): every saved analysis
ranked by a metric from the scores saved with it (S3 metadata), nothing downloaded or
recomputed. Pure functions; tests/test_scoreboard.py checks them against app/scoreboard.py.
"""

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

# How many rows are shown until "Show all" is chosen
TOP_ROWS = 20
NO_SUMMARY = "Details not recorded"


@dataclass(frozen=True)
class Metric:
    """A metric to rank by: its key in the scores, its name, the better side, and how it is shown."""

    key: str
    name: str
    best: str = "higher"
    percent: bool = True
    decimals: int = 4


METRICS: Tuple[Metric, ...] = (
    Metric("sharpe", "Sharpe", percent=False),
    Metric("cagr", "CAGR"),
    Metric("outperformance", "Outperformance"),
    # Drawdowns are negative: the best is the smallest loss, the highest value
    Metric("max_drawdown", "Max Drawdown"),
    Metric("volatility", "Volatility", best="lower"),
    Metric("win_rate", "Win Rate"),
    Metric("total_return", "Total Return"),
    Metric("final_value", "Final Value", percent=False, decimals=2),
)
METRICS_BY_KEY = {m.key: m for m in METRICS}
DEFAULT_RANK = "sharpe"
SOURCES = ("wrds", "all")


def source_label(scores: Dict[str, Any]) -> str:
    """The data source and frequency, e.g. "Legacy, Annual" or "WRDS, Quarterly"."""
    return f"{'WRDS' if scores.get('mode') == 'wrds' else 'Legacy'}, {scores.get('frequency') or 'Annual'}"


def metric_value(entry: Dict[str, Any], metric: Metric) -> Optional[float]:
    """An entry's value of a metric, rounded as shown; None when it has none."""
    value = ((entry.get("scores") or {}).get("metrics") or {}).get(metric.key)
    if value is None:
        return None
    return round(float(value), metric.decimals)


def strategy_key(entry: Dict[str, Any]) -> str:
    """What makes two scored analyses the same row: the same settings (except the initial amount) and rates."""
    scores = entry["scores"]
    settings = {k: v for k, v in scores.items() if k not in ("initial_aum", "metrics", "factors")}
    rates = {m.key: metric_value(entry, m) for m in METRICS if m.key != "final_value"}
    return json.dumps([settings, sorted(scores.get("factors") or []), rates], sort_keys=True)


def distinct_entries(entries: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Each strategy once, the newest save. Returns (the entries kept, in order, and how many were folded)."""
    newest: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        key = strategy_key(entry)
        if key not in newest or entry["saved_at"] > newest[key]["saved_at"]:
            newest[key] = entry
    kept_ids = {e["analysis_id"] for e in newest.values()}
    kept = [e for e in entries if e["analysis_id"] in kept_ids]
    return kept, len(entries) - len(kept)


def rank_entries(entries: Sequence[Dict[str, Any]], rank_by: str = DEFAULT_RANK) -> List[Dict[str, Any]]:
    """
    The entries ranked by a metric, best first, each a copy with 'rank'. Values that tie as
    shown share a rank (1, 1, 3), newest first. Entries without a value come last, rank None.
    """
    metric = METRICS_BY_KEY[rank_by]
    sign = -1 if metric.best == "higher" else 1

    def order(entry: Dict[str, Any]):
        value = metric_value(entry, metric)
        return (value is None, not entry.get("scores"), sign * value if value is not None else 0.0,
                -entry["saved_at"].timestamp())

    ranked: List[Dict[str, Any]] = []
    previous, rank = None, 0
    for position, entry in enumerate(sorted(entries, key=order), start=1):
        value = metric_value(entry, metric)
        if value is not None and value != previous:
            rank, previous = position, value
        ranked.append({**entry, "rank": rank if value is not None else None})
    return ranked


def build_scoreboard(entries: Sequence[Dict[str, Any]], rank_by: str = DEFAULT_RANK,
                     source: str = "wrds") -> Dict[str, Any]:
    """
    What the Scoreboard page shows: {'rows' (ranked, each with display 'cells'), 'unscored'
    (analyses saved without scores, left out), 'folded' (repeats of the same strategy),
    'other_source' (scored analyses hidden by the source choice)}.
    """
    scored = [e for e in entries if e.get("scores")]
    chosen = [e for e in scored if source == "all" or e["scores"].get("mode") == "wrds"]
    kept, folded = distinct_entries(chosen)
    rows = []
    for entry in rank_entries(kept, rank_by):
        scores = entry["scores"]
        cells = []
        for metric in METRICS:
            value = (scores.get("metrics") or {}).get(metric.key)
            if value is None:
                cells.append("n/a")
            elif metric.percent:
                cells.append(f"{float(value):.2%}")
            elif metric.key == "final_value":
                cells.append(f"${float(value):,.2f}")
            else:
                cells.append(f"{float(value):.4f}")
        rows.append({
            "rank": entry["rank"],
            "analysis_id": entry["analysis_id"],
            "summary": entry.get("summary") or NO_SUMMARY,
            "source": source_label(scores),
            "period": f"{scores.get('start_year')}-{scores.get('end_year')}",
            "cells": cells,
            "saved": entry["saved_at"].strftime("%Y-%m-%d %H:%M"),
        })
    return {"rows": rows, "unscored": len(entries) - len(scored), "folded": folded,
            "other_source": len(scored) - len(chosen)}
