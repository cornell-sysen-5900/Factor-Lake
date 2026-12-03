"""Shared mock invokers and realistic WRDS result fixtures for Interface 2.0 tests (zero real AWS calls)."""

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from fl_web.runner import BacktestInvocationError, BacktestLambdaInvoker


def sample_wrds_result(initial_aum: float = 1000.0) -> Dict[str, Any]:
    """Realistic WRDS backtest result structure matching `src/wrds_engine.run_wrds_backtest`."""
    return {
        "final_value": initial_aum * 2.45,
        "cagr": 0.118,
        "years": ["2018-03-31", "2018-06-30", "2018-09-30", "2018-12-31", "2019-03-31"],
        "rebalance_dates": ["2018-03-31", "2018-06-30", "2018-09-30", "2018-12-31"],
        "period_end_dates": ["2018-06-30", "2018-09-30", "2018-12-31", "2019-03-31"],
        "portfolio_values": [
            initial_aum,
            initial_aum * 1.12,
            initial_aum * 1.35,
            initial_aum * 1.18,
            initial_aum * 2.45,
        ],
        "yearly_returns": [12.0, 20.54, -12.59, 107.63],
        "benchmark_returns": [7.5, 4.1, -18.2, 14.5],
        "growth_benchmark_returns": [9.2, 5.5, -21.0, 17.1],
        "value_benchmark_returns": [6.0, 2.2, -15.4, 11.8],
        "benchmark_labels": {
            "benchmark": "IWM (ETF, total return)",
            "growth": "IWO (ETF, total return)",
            "value": "IWN (ETF, total return)",
        },
        "periods_per_year": 4,
        "frequency": "quarterly",
        "factor_combination": "mixing",
        "sharpe_portfolio": 0.912,
        "sharpe_benchmark": 0.541,
        "max_drawdown_portfolio": -0.1259,
        "max_drawdown_benchmark": -0.1820,
        "win_rate": 0.75,
        "information_ratio": 0.642,
        "factor_risk": {
            "months": 48,
            "newey_west_lag": 3,
            "alpha_monthly": 0.004,
            "alpha_annual": 0.048,
            "alpha_t": 2.35,
            "r_squared": 0.84,
            "factors": [
                {"factor": "mktrf", "exposure": 1.02, "t_stat": 14.1},
                {"factor": "smb", "exposure": 0.65, "t_stat": 6.2},
                {"factor": "hml", "exposure": 0.28, "t_stat": 2.4},
                {"factor": "rmw", "exposure": 0.31, "t_stat": 2.6},
                {"factor": "cma", "exposure": 0.11, "t_stat": 1.0},
                {"factor": "umd", "exposure": 0.42, "t_stat": 3.8},
            ],
        },
        "liquidity_limit": {
            "limit_pct": 10.0,
            "average_cash": 0.032,
            "max_cash": 0.081,
            "max_cash_date": "2018-12-31",
        },
    }


class FakeBacktestInvoker(BacktestLambdaInvoker):
    """Configurable mock for the existing backtest Lambda."""

    def __init__(
        self,
        *,
        delay_seconds: float = 0.0,
        fail_message: Optional[str] = None,
        result_factory: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ):
        super().__init__(function_name="mock-backtest-lambda", region="us-east-1", client=object())
        self.delay_seconds = delay_seconds
        self.fail_message = fail_message
        self.result_factory = result_factory
        self.calls: List[Dict[str, Any]] = []
        self.event_calls: List[Tuple[str, Dict[str, Any]]] = []
        self.preview_calls: List[Optional[Dict[str, Any]]] = []
        # What the Lambda's own gate answers: "ok" (rows) or "disabled"
        self.preview_status = "ok"

    def invoke_job(self, job: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        self.calls.append(job)
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        if self.fail_message:
            raise BacktestInvocationError(self.fail_message)

        kind = job.get("kind", "backtest")
        if kind == "cohort":
            aum = float(job.get("initial_aum", 1000.0))
            return {
                "top": [aum, aum * 1.15, aum * 1.4, aum * 1.25, aum * 2.6],
                "bottom": [aum, aum * 0.98, aum * 1.02, aum * 0.88, aum * 1.1],
                "cohort_pct": job.get("cohort_pct", 10.0),
            }, {"hash": "b" * 64, "cached": False}

        if kind == "ranked":
            return {
                "rebalance_date": f"{job.get('rebalance_date', '2018-12')}-31",
                "columns": ["Rank", "Ticker", "Name", "Score", "Held"],
                "rows": [
                    {"Rank": 1, "Ticker": "AAPL", "Name": "Apple Inc.", "Score": 2.41, "Held": True},
                    {"Rank": 2, "Ticker": "MSFT", "Name": "Microsoft Corp.", "Score": 2.18, "Held": True},
                ],
            }, {"hash": "c" * 64, "cached": False}

        res = self.result_factory(job) if self.result_factory else sample_wrds_result(float(job["initial_aum"]))
        return res, {
            "hash": "a" * 64,
            "cached": len(self.calls) > 1,
            "computed_at": "2026-12-03T16:00:00Z",
            "compute_seconds": 0.42,
            "delivery": "inline",
        }

    def invoke_preview(self, gics_filter: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.preview_calls.append(gics_filter)
        if self.preview_status != "ok":
            return {"status": self.preview_status, "message": "Lambda-side message"}
        return {
            "status": "ok",
            "preview": {
                "columns": ["date", "permno", "ticker", "sector_name", "f_roe"],
                "rows": [
                    {
                        "date": "2026-09-30",
                        "permno": 10107,
                        "ticker": "MSFT",
                        "sector_name": "Information Technology",
                        "f_roe": 0.38,
                    },
                    {
                        "date": "2026-09-30",
                        "permno": 14593,
                        "ticker": "AAPL",
                        "sector_name": "Information Technology",
                        "f_roe": 1.45,
                    },
                ],
                "row_limit": 10,
            },
        }

    def invoke_event(self, function_name: str, payload: Dict[str, Any]) -> None:
        self.event_calls.append((function_name, payload))
