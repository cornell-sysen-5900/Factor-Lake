"""
Self-contained catalog of WRDS factors, GICS hierarchy, frequencies, presets,
and allowlists for Interface 2.0.

Verified against `app/streamlit_config.py`, `src/wrds_factors.py`,
`src/wrds_calendar.py`, `src/wrds_liquidity.py`, and `src/wrds_gics.py`
by `tests/test_catalog_drift.py`.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

MAX_SAVED_RUNS = 5
WRDS_JOB_VERSION = 1
WRDS_FIRST_YEAR = 2002
WRDS_LAST_YEAR = 2026
WRDS_FIRST_MONTH = "2002-07"
WRDS_LAST_MONTH = "2026-09"
MAX_TRADING_COST_BPS = 500
DEFAULT_TOP_PCT = 10.0
DEFAULT_TOP_N = 50

WRDS_FREQUENCIES: Tuple[str, ...] = ("semiannual", "quarterly", "monthly")
WRDS_FREQUENCY_LABELS: Dict[str, str] = {
    "semiannual": "Semi-annual",
    "quarterly": "Quarterly",
    "monthly": "Monthly",
}
WRDS_DEFAULT_FREQUENCY = "quarterly"
FACTOR_COMBINATIONS: Tuple[str, ...] = ("mixing", "integrating")
FACTOR_COMBINATION_LABELS: Dict[str, str] = {"mixing": "Mixing", "integrating": "Integrating"}
# Portfolio weightings (src/wrds_engine.run_wrds_backtest): the sidebar's key, the job flag
# that selects it (None: neither flag set), the sidebar label and the name results use.
WEIGHTINGS: Tuple[str, ...] = ("equal", "mcap", "rank")
DEFAULT_WEIGHTING = "equal"
WEIGHTING_JOB_FLAGS: Dict[str, Any] = {"equal": None, "mcap": "use_market_cap_weight", "rank": "use_rank_weight"}
WEIGHTING_OPTION_LABELS: Dict[str, str] = {
    "equal": "Equal Weight",
    "mcap": "Market Cap Weight",
    "rank": "Rank Weight",
}
WEIGHTING_RESULT_LABELS: Dict[str, str] = {
    "equal": "Equal Weighted",
    "mcap": "Market Cap Weighted",
    "rank": "Rank Weighted",
}
RANK_WEIGHT_NEEDS_FACTOR = (
    "Rank Weight needs at least one factor to rank the stocks by. Add a factor, or choose "
    "Equal Weight or Market Cap Weight."
)
RANK_WEIGHT_RULE = (
    "Higher-ranked stocks get more money: of n ranked stocks, rank 1 gets n points, rank 2 gets n − 1, "
    "and so on down to 1 point for the last; each stock's weight is its points over the total."
)
# Keys a WRDS job has only when they are set (src/wrds_jobs.WRDS_OPTIONAL_JOB_FIELDS)
WRDS_OPTIONAL_JOB_FIELDS: Tuple[str, ...] = (
    "trading_cost_bps", "gics_filter", "top_n", "liquidity_limit", "use_rank_weight", "vol_target",
)
LIQUIDITY_LIMITS: Tuple[float, ...] = (20.0, 10.0, 5.0)

# Volatility targeting: a job's vol_target (src/wrds_vol_target.py) and the sidebar's words
# (app/vol_target_ui.py). tests/test_vol_target.py checks every value against them.
VOL_TARGET_FIELDS: Tuple[str, ...] = ("target_pct", "window_days", "estimator", "max_leverage", "borrow_spread_bps")
VOL_TARGET_MIN_PCT, VOL_TARGET_MAX_PCT = 1.0, 100.0
# What the sidebar offers (a job may hold any target from MIN to MAX)
VOL_TARGET_SIDEBAR_RANGE: Tuple[int, int] = (5, 40)
VOL_WINDOW_LABELS: Dict[int, str] = {
    21: "21 days (1 month)",
    63: "63 days (3 months)",
    100: "100 days",
    126: "126 days (6 months)",
    252: "252 days (1 year)",
}
VOL_ESTIMATOR_LABELS: Dict[str, str] = {"sample": "Sample", "ewma": "EWMA"}
VOL_MAX_LEVERAGES: Tuple[float, ...] = (1.0, 1.5, 2.0)
VOL_MAX_BORROW_SPREAD_BPS = 1000.0
DEFAULT_VOL_TARGET: Dict[str, Any] = {
    "target_pct": 15.0, "window_days": 63, "estimator": "sample", "max_leverage": 2.0, "borrow_spread_bps": 50.0,
}
VOL_TARGET_ON_HELP = (
    "Scales the whole portfolio up or down at each rebalance so its expected volatility matches your target. "
    "The stocks and their weights stay the strategy's; only how much of the money is in them changes. "
    "The exposure is the target divided by the portfolio's volatility estimated from its stocks' daily "
    "returns before the rebalance, up to the leverage cap. The rest is cash earning the risk-free rate, or "
    "money borrowed at the risk-free rate plus the spread."
)
VOL_TARGET_PCT_HELP = "The annual volatility the portfolio aims for. Russell 2000 stocks usually run at 20-25%."
VOL_WINDOW_HELP = (
    "How many trading days of daily returns, up to the rebalance date, estimate the volatility. "
    "Shorter reacts faster; longer is steadier."
)
VOL_ESTIMATOR_HELP = (
    "Sample: every day of the window counts the same. EWMA: recent days count more (RiskMetrics, decay 0.94)."
)
VOL_LEVERAGE_HELP = (
    "The most the portfolio may hold in stocks, as a multiple of its value. 1.0x never borrows "
    "(it only cuts risk); 2.0x is the usual margin limit."
)
VOL_SPREAD_HELP = "What borrowing costs above the risk-free rate, in basis points a year (used only above 1.0x)."
VOL_NO_LIQUIDITY_CAPTION = (
    "Volatility targeting can't be combined with a liquidity limit yet: set Liquidity Limit to No limit."
)
VOL_NO_VOL_TARGET_CAPTION = "Turn Volatility Targeting off to set a liquidity limit."
VOL_OFF_CAPTION = "The portfolio is always fully invested in its stocks."
GICS_LEVEL_ORDER: Tuple[str, ...] = ("sector", "industry_group", "industry", "sub_industry")
GICS_LEVEL_LABELS: Dict[str, str] = {
    "sector": "Sector",
    "industry_group": "Industry Group",
    "industry": "Industry",
    "sub_industry": "Sub-Industry",
}

WRDS_SECTORS: Tuple[str, ...] = (
    "Communication Services",
    "Consumer Discretionary",
    "Consumer Staples",
    "Energy",
    "Financials",
    "Health Care",
    "Industrials",
    "Information Technology",
    "Materials",
    "Real Estate",
    "Utilities",
)

WRDS_FACTOR_GROUPS: List[str] = [
    "Momentum",
    "Value",
    "Profitability",
    "Quality",
    "Growth",
    "Risk",
    "Analyst",
    "Size",
]

WRDS_FACTOR_METADATA: Dict[str, Dict[str, Any]] = {
    # Momentum
    "12-1 Mo Momentum": {
        "key": "w_mom_12_1", "group": "Momentum", "column": "mom_12_1", "higher_is_better": True,
        "tooltip": "Return over the past 12 months, skipping the most recent month.",
    },
    "12-Mo Momentum": {
        "key": "w_mom_12m", "group": "Momentum", "column": "mom_12m", "higher_is_better": True,
        "tooltip": "Return over the past 252 trading days.",
    },
    "6-Mo Momentum": {
        "key": "w_mom_6m", "group": "Momentum", "column": "mom_6m", "higher_is_better": True,
        "tooltip": "Return over the past 126 trading days.",
    },
    "1-Month Return (Reversal)": {
        "key": "w_mom_1m", "group": "Momentum", "column": "mom_1m", "higher_is_better": False,
        "tooltip": "Return over the past 21 trading days. "
                   "Lower is better: last month's losers tend to rebound the next month.",
    },
    # Value
    "Book/Price": {
        "key": "w_btp", "group": "Value", "column": "f_book_to_price", "higher_is_better": True,
        "tooltip": "Book equity divided by the company's market cap today.",
    },
    "Earnings/Price": {
        "key": "w_ep", "group": "Value", "column": "f_earnings_to_price", "higher_is_better": True,
        "tooltip": "Trailing 12-month earnings divided by market cap.",
    },
    "Sales/Price": {
        "key": "w_sp", "group": "Value", "column": "f_sales_to_price", "higher_is_better": True,
        "tooltip": "Trailing 12-month revenue divided by market cap.",
    },
    "FCF Yield": {
        "key": "w_fcf", "group": "Value", "column": "f_fcf_yield", "higher_is_better": True,
        "tooltip": "Trailing 12-month free cash flow divided by market cap.",
    },
    "Dividend Yield": {
        "key": "w_dy", "group": "Value", "column": "f_dividend_yield", "higher_is_better": True,
        "tooltip": "Trailing 12-month dividends divided by market cap.",
    },
    "EBITDA/EV": {
        "key": "w_ebitda_ev", "group": "Value", "column": "f_ebitda_to_ev", "higher_is_better": True,
        "tooltip": "Trailing 12-month EBITDA divided by enterprise value.",
    },
    "EBIT/EV": {
        "key": "w_ebit_ev", "group": "Value", "column": "f_ebit_to_ev", "higher_is_better": True,
        "tooltip": "Trailing 12-month EBIT divided by enterprise value.",
    },
    "Sales/EV": {
        "key": "w_sales_ev", "group": "Value", "column": "f_sales_to_ev", "higher_is_better": True,
        "tooltip": "Trailing 12-month revenue divided by enterprise value.",
    },
    "Forward E/P (FY1)": {
        "key": "w_fwd_ep", "group": "Value", "column": "f_forward_ep", "higher_is_better": True,
        "tooltip": "Analyst consensus EPS for this fiscal year divided by price.",
    },
    "Forward E/P (FY2)": {
        "key": "w_fwd_ep2", "group": "Value", "column": "f_forward_ep_fy2", "higher_is_better": True,
        "tooltip": "Analyst consensus EPS for next fiscal year divided by price.",
    },
    "Forward Cash Flow/P": {
        "key": "w_fwd_cfp", "group": "Value", "column": "f_forward_cfp", "higher_is_better": True,
        "tooltip": "Analyst consensus cash flow per share divided by price.",
    },
    "Forward Sales/EV": {
        "key": "w_fwd_sales_ev", "group": "Value", "column": "f_forward_sales_to_ev", "higher_is_better": True,
        "tooltip": "Analyst consensus sales divided by enterprise value.",
    },
    "Forward EBITDA/EV": {
        "key": "w_fwd_ebitda_ev", "group": "Value", "column": "f_forward_ebitda_to_ev", "higher_is_better": True,
        "tooltip": "Analyst consensus EBITDA divided by enterprise value.",
    },
    # Profitability
    "ROE": {
        "key": "w_roe", "group": "Profitability", "column": "f_roe", "higher_is_better": True,
        "tooltip": "Trailing 12-month net income divided by book equity.",
    },
    "ROA": {
        "key": "w_roa", "group": "Profitability", "column": "f_roa", "higher_is_better": True,
        "tooltip": "Trailing 12-month net income divided by total assets.",
    },
    "Gross Profitability": {
        "key": "w_gp", "group": "Profitability", "column": "f_gross_profitability", "higher_is_better": True,
        "tooltip": "Revenue minus cost of goods sold (trailing 12 months), divided by total assets.",
    },
    # Quality
    "Accruals/Assets": {
        "key": "w_accruals", "group": "Quality", "column": "f_accruals_to_assets", "higher_is_better": False,
        "tooltip": "Net income minus operating cash flow, over total assets. "
                   "Lower is better: earnings backed by cash tend to last.",
    },
    "Debt/Assets": {
        "key": "w_leverage", "group": "Quality", "column": "f_leverage", "higher_is_better": False,
        "tooltip": "Total debt divided by total assets. "
                   "Lower is better: less debt means less risk of financial distress.",
    },
    "Current Ratio": {
        "key": "w_current", "group": "Quality", "column": "f_current_ratio", "higher_is_better": True,
        "tooltip": "Current assets divided by current liabilities.",
    },
    "Net Share Issuance": {
        "key": "w_issuance", "group": "Quality", "column": "f_net_share_issuance", "higher_is_better": False,
        "tooltip": "Change in split-adjusted shares outstanding over the past year. "
                   "Lower is better: companies that issue shares tend to trail those that buy them back.",
    },
    # Growth
    "1-Yr Asset Growth": {
        "key": "w_asset_growth", "group": "Growth", "column": "f_asset_growth_1yr", "higher_is_better": False,
        "tooltip": "Total assets vs four quarters earlier. "
                   "Lower is better: fast-growing companies tend to underperform.",
    },
    "1-Yr Sales Growth": {
        "key": "w_sales_growth", "group": "Growth", "column": "f_sales_growth_1yr", "higher_is_better": True,
        "tooltip": "Trailing 12-month revenue vs a year earlier.",
    },
    "1-Yr CapEx Growth": {
        "key": "w_capex_growth", "group": "Growth", "column": "f_capex_growth_1yr", "higher_is_better": False,
        "tooltip": "Trailing 12-month capex vs a year earlier. "
                   "Lower is better: companies that ramp up investment tend to underperform.",
    },
    "R&D/Sales": {
        "key": "w_rd", "group": "Growth", "column": "f_rd_to_sales", "higher_is_better": True,
        "tooltip": "Trailing 12-month R&D divided by revenue.",
    },
    # Risk
    "12-Mo Volatility": {
        "key": "w_vol_12m", "group": "Risk", "column": "vol_close_12m", "higher_is_better": False,
        "tooltip": "Annualized volatility of daily returns over the past year. "
                   "Lower is better: calmer stocks have earned as much with less risk.",
    },
    "6-Mo Volatility": {
        "key": "w_vol_6m", "group": "Risk", "column": "vol_close_6m", "higher_is_better": False,
        "tooltip": "Annualized volatility of daily returns over the past 6 months. "
                   "Lower is better: calmer stocks have earned as much with less risk.",
    },
    "3-Mo Volatility": {
        "key": "w_vol_3m", "group": "Risk", "column": "vol_close_3m", "higher_is_better": False,
        "tooltip": "Annualized volatility of daily returns over the past 3 months. "
                   "Lower is better: calmer stocks have earned as much with less risk.",
    },
    "1-Mo Volatility (High-Low)": {
        "key": "w_vol_gk_1m", "group": "Risk", "column": "vol_gk_1m", "higher_is_better": False,
        "tooltip": "Garman-Klass volatility from daily open, high, low and close over the past month, annualized. "
                   "Lower is better: calmer stocks have earned as much with less risk.",
    },
    "Beta (1-Yr Daily)": {
        "key": "w_beta_1y", "group": "Risk", "column": "beta_252d", "higher_is_better": False,
        "tooltip": "Market beta from daily excess returns over the past year. "
                   "Lower is better: low-beta stocks have earned more than their risk suggests.",
    },
    "Beta (5-Yr Monthly)": {
        "key": "w_beta_5y", "group": "Risk", "column": "beta_60m", "higher_is_better": False,
        "tooltip": "Market beta from monthly excess returns over the past 5 years. "
                   "Lower is better: low-beta stocks have earned more than their risk suggests.",
    },
    # Analyst
    "Earnings Surprise (SUE)": {
        "key": "w_sue", "group": "Analyst", "column": "f_sue", "higher_is_better": True,
        "tooltip": "Change in quarterly EPS vs a year earlier, scaled by its past volatility.",
    },
    "Analyst EPS Surprise": {
        "key": "w_surprise", "group": "Analyst", "column": "f_analyst_surprise", "higher_is_better": True,
        "tooltip": "Latest reported EPS minus the consensus before it, over price.",
    },
    "EPS Revisions": {
        "key": "w_revisions", "group": "Analyst", "column": "f_eps_revision", "higher_is_better": True,
        "tooltip": "Analysts revising this year's EPS up minus those revising down, over the number of analysts.",
    },
    "Analyst Disagreement": {
        "key": "w_dispersion", "group": "Analyst", "column": "f_eps_dispersion", "higher_is_better": False,
        "tooltip": "Spread of analysts' EPS estimates relative to their mean. "
                   "Lower is better: stocks analysts disagree on tend to underperform.",
    },
    "Long-Term Growth Forecast": {
        "key": "w_ltg", "group": "Analyst", "column": "f_ltg", "higher_is_better": False,
        "tooltip": "Analysts' long-term EPS growth forecast. "
                   "Lower is better: the most optimistic forecasts tend to disappoint.",
    },
    # Size
    "Market Cap": {
        "key": "w_mcap", "group": "Size", "column": "mkt_cap_musd", "higher_is_better": False,
        "tooltip": "Market value of the listed shares. "
                   "Lower is better: smaller companies have historically earned more.",
    },
}

WRDS_FACTOR_OPTIONS: List[str] = list(WRDS_FACTOR_METADATA.keys())
WRDS_FACTOR_COLUMNS: Tuple[str, ...] = tuple(m["column"] for m in WRDS_FACTOR_METADATA.values())
COLUMN_TO_LABEL: Dict[str, str] = {m["column"]: label for label, m in WRDS_FACTOR_METADATA.items()}

STARTER_PRESETS: Dict[str, Dict[str, Any]] = {
    "quality_momentum": {
        "title": "Quality + Momentum",
        "description": "12-1 Mo Momentum, ROE, Book/Price, and 12-Mo Volatility (Low)",
        "factors": ["12-1 Mo Momentum", "Book/Price", "ROE", "12-Mo Volatility"],
    },
    "deep_value": {
        "title": "Deep Value",
        "description": "Book/Price, FCF Yield, EBITDA/EV, and Sales/EV",
        "factors": ["Book/Price", "FCF Yield", "EBITDA/EV", "Sales/EV"],
    },
    "defensive_quality": {
        "title": "Defensive Quality",
        "description": "Gross Profitability, Low Accruals, Low Debt/Assets, Low Volatility",
        "factors": ["Gross Profitability", "Accruals/Assets", "Debt/Assets", "12-Mo Volatility"],
    },
}

_GICS_PATH = Path(__file__).resolve().parent / "gics_data.json"
GICS_TABLES: Dict[str, Dict[int, str]] = {
    level: {int(code): name for code, name in mapping.items()}
    for level, mapping in json.loads(_GICS_PATH.read_text(encoding="utf-8")).items()
}
