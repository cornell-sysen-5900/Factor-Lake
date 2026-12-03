"""
Compare rules: the metric rows and which value of each row is the best, the same rule as
the Streamlit app (app/compare.py best_positions). tests/test_compare.py checks it against it.
"""

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence


def headline_cagr(job: Dict[str, Any], result: Dict[str, Any]) -> float:
    """The result's CAGR, or final/initial over its years when the result has none (older results)."""
    cagr = result.get("cagr")
    if cagr is not None:
        return float(cagr)
    initial = float(job.get("initial_aum", 1000.0))
    final = float(result.get("final_value", initial))
    periods_per_year = int(result.get("periods_per_year") or 1)
    years = len(result.get("yearly_returns") or []) / periods_per_year if periods_per_year else 0.0
    return (final / initial) ** (1.0 / years) - 1.0 if years > 0 and initial > 0 else 0.0


def _result(key: str) -> Callable[[Dict[str, Any]], Optional[float]]:
    return lambda record: record["result"].get(key)


@dataclass(frozen=True)
class Row:
    """
    A metric row: its value of a run record (None for n/a), how it is shown, which side is
    better ('higher' or 'lower'), and the decimals shown, so values that look the same tie.
    """

    name: str
    value: Callable[[Dict[str, Any]], Optional[float]]
    show: Callable[[float], str]
    best: str = "higher"
    decimals: int = 4


ROWS = (
    Row("CAGR", lambda record: headline_cagr(record["job"], record["result"]), lambda v: f"{v:.2%}"),
    Row("Sharpe", _result("sharpe_portfolio"), lambda v: f"{v:.3f}", decimals=3),
    # Drawdowns are negative: the best is the smallest loss, the highest value
    Row("Max Drawdown", _result("max_drawdown_portfolio"), lambda v: f"{v:.2%}"),
    Row("Win Rate", _result("win_rate"), lambda v: f"{v:.1%}", decimals=3),
    Row("Information Ratio", _result("information_ratio"), lambda v: f"{v:.3f}", decimals=3),
)


def _key(row: Row, value: Any) -> Optional[float]:
    """The value rounded as shown; None for n/a."""
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else round(number, row.decimals)


def best_positions(row: Row, values: Sequence[Any]) -> List[int]:
    """
    The positions of the row's best value: every analysis that ties for best (as shown).
    None are best when fewer than 2 values are numbers (n/a is never best) or when every
    number ties.
    """
    keys = [(i, _key(row, v)) for i, v in enumerate(values)]
    keys = [(i, k) for i, k in keys if k is not None]
    if len(keys) < 2:
        return []
    target = (max if row.best == "higher" else min)(k for _, k in keys)
    winners = [i for i, k in keys if k == target]
    return winners if len(winners) < len(keys) else []


def comparison_rows(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The metric rows of the comparison: [{'name', 'cells': [{'text', 'best'}]}], one cell per record."""
    rows = []
    for row in ROWS:
        values = [row.value(record) for record in records]
        best = set(best_positions(row, values))
        rows.append({
            "name": row.name,
            "cells": [{"text": "n/a" if _key(row, v) is None else row.show(float(v)), "best": i in best}
                      for i, v in enumerate(values)],
        })
    return rows
