"""
PROJECT: Factor-Lake Portfolio Analysis
MODULE: app/rank_weight_ui.py
PURPOSE: What the app says about Rank Weight: the sidebar's note, the factor it needs, and
         the Results tab's note on the holdings' Rank and Weight Rank. Text only, no
         Streamlit calls.

The rule itself is src/wrds_engine.rank_weights: of n ranked stocks, rank r gets n - r + 1
points and each weight is its points over the total. In Mixing with Top N the rank is the
turn that picked the stock (src/wrds_engine._take_turns), not its rank in its factor.
"""

from typing import Any, Dict, Optional

from src.wrds_engine import holds_whole_filter

RANK_WEIGHT = "Rank Weight"
# The holdings column of the rank a weight came from (src/wrds_engine weight_rank)
WEIGHT_RANK_HEADER = "Weight Rank"
NEEDS_FACTOR = ("Rank Weight needs at least one factor to rank the stocks by. Add a factor, or choose "
                "Equal Weight or Market Cap Weight.")
# Under Hold at Top 100%: every stock is held, but the factors still set the weights
WHOLE_FILTER_CAPTION = ("Holds every stock in the filter. With Rank Weight your factors still set each "
                        "stock's weight, so add at least one.")
RULE = ("Higher-ranked stocks get more money: of n ranked stocks, rank 1 gets n points, rank 2 gets n − 1, "
        "and so on down to 1 point for the last; each stock's weight is its points over the total.")


def needs_factor(settings: Dict[str, Any]) -> bool:
    """True when a WRDS run with these settings needs a factor: always with Rank Weight, else unless Top 100%."""
    if settings.get('use_rank_weight'):
        return True
    try:
        return not holds_whole_filter(settings.get('top_pct'), settings.get('top_n'))
    except ValueError:
        return True


def example(n: int) -> str:
    """The best and last weights of n rank weighted stocks, against equal weight."""
    best, last = 2.0 / (n + 1), 2.0 / (n * (n + 1))
    return (f"With {n} stocks the best gets {best:.1%} and the last {last:.2%} "
            f"(equal weight: {1.0 / n:.1%} each).")


def sidebar_info(factor_combination: str, top_pct: Optional[float] = None, top_n: Optional[int] = None) -> str:
    """The note under Rank Weight for the chosen factor combination and Hold (top_pct or top_n)."""
    mixing = factor_combination == 'mixing'
    if top_n is None and top_pct is not None and top_pct >= 100:
        ranked = ("each factor ranks every stock in its own sleeve, and each sleeve keeps an equal share of the "
                  "money" if mixing else "they are ranked by the combined score")
        return (f"{RULE} At Top 100% every stock in the filter is held, but your factors still set the "
                f"weights ({ranked}), so add at least one factor. A stock without a score gets 1 point, "
                "like the last.")
    if mixing and top_n is not None:
        return (f"{RULE} In Mixing with Top N the factors take turns picking, and the points go by turn, "
                "not by each factor's own rank: the stocks picked in the same turn share a weight rank and "
                "the same weight. For example, 2 factors holding 4 stocks give 33.3%, 33.3%, 16.7% and 16.7%. "
                f"The holdings show both the Rank and the {WEIGHT_RANK_HEADER}.")
    if mixing:
        return (f"{RULE} In Mixing each factor ranks the stocks in its own sleeve, and each sleeve keeps an "
                f"equal share of the money. {example(50)}")
    return f"{RULE} Stocks are ranked by their combined score. {example(top_n or 50)}"


def holdings_note(settings: Dict[str, Any], factor_combination: str) -> Optional[str]:
    """
    The caption above a rank weighted run's holdings: how Rank and Weight Rank relate to the
    weights. None for other runs.
    """
    if not settings.get('use_rank_weight'):
        return None
    if factor_combination == 'mixing' and settings.get('top_n') is not None:
        return (f"**Rank Weight:** Rank is the stock's rank in the factor that picked it. Its weight comes "
                f"from **{WEIGHT_RANK_HEADER}**, the turn that picked it: the factors take turns, so the stocks "
                "picked in the same turn share a weight rank and the same weight. Of n turns, turn 1 gets n "
                "points and the last 1; each weight is its points over the total.")
    where = " within its factor's sleeve" if factor_combination == 'mixing' else ""
    unscored = ("; a stock held without a score has the last weight rank"
                if _holds_whole_filter(settings) else "")
    return (f"**Rank Weight:** {WEIGHT_RANK_HEADER} is the rank the weight comes from (1 = best){where}. Of n "
            f"ranked stocks, rank r gets n − r + 1 points, and each weight is its points over the total{unscored}.")


def _holds_whole_filter(settings: Dict[str, Any]) -> bool:
    """True when the settings hold every stock in the filter (Top 100%)."""
    try:
        return holds_whole_filter(settings.get('top_pct'), settings.get('top_n'))
    except ValueError:
        return False
