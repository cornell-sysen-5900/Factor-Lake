"""
Factor-Lake Interface 2.0 — FastAPI application (`fl_web.main`).
Server-rendered Jinja2 + HTMX 2.0.4 fragments, server-side SVG charts,
Terminal & Modern CSS variable skins, and `/prod` stage root_path support.
"""

import asyncio
import html
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from fl_web import catalog, compare, labels, login, scoreboard, svg_charts, ui_state, vol_target
from fl_web.run_store import (
    DEFAULT_WORKER_TIMEOUT_SECONDS,
    RUN_STAGES,
    RunStore,
    build_run_store,
)
from fl_web.runner import BacktestLambdaInvoker, RunCoordinator
from fl_web.storage import ANALYSIS_ID_RE, ReadOnlyS3Store, SavedAnalysisListError, SavedAnalysisNotFoundError
from fl_web.strategy_io import export_strategy_json, import_strategy_json
from fl_web.validation import (
    ValidationError,
    build_job_from_request,
    holds_whole_filter,
    validate_and_build_wrds_job,
)

BASE_DIR = Path(__file__).resolve().parent
# The Data Viewer's own release gate, as in the Streamlit app (src/wrds_preview.py): sample
# rows are shown only when this is "true" here AND the backtest Lambda's flag is on.
PREVIEW_APPROVAL_ENV = "FACTOR_LAKE_WRDS_PREVIEW_APPROVED"
PREVIEW_DISABLED_MESSAGE = "WRDS sample rows aren't available yet."


def preview_approved() -> bool:
    """True only when this app's own preview flag is "true". Off by default."""
    return os.environ.get(PREVIEW_APPROVAL_ENV, "").strip().lower() == "true"


class UserSession:
    """
    One request's view of the user's settings: the state read from the cookie (fl_web/ui_state.py)
    and the cookie value it came from, so the response writes the cookie back only when a
    handler changed the state. Nothing about a user is kept in the server's memory.
    """

    __slots__ = ("state", "sent", "secure")

    def __init__(self, state: Dict[str, Any], sent: Optional[str], secure: bool):
        self.state = state
        self.sent = sent
        self.secure = secure


class StagePathMiddleware:
    """
    Makes the request path include the stage prefix before routing.

    API Gateway sends a REST proxy request's path without the stage ("/static/theme.css")
    while the app's root_path is the stage ("/prod"). Routes still match, but a mounted
    app (the static files) then looks for "static/theme.css" inside its own folder and
    answers 404, so the deployed pages had no stylesheet. With the prefix in the path, as
    ASGI expects, routes and mounts both resolve.
    """

    def __init__(self, app: Any, root_path: str):
        self.app = app
        self.root_path = root_path

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http" and self.root_path:
            path = scope.get("path", "")
            if path != self.root_path and not path.startswith(self.root_path + "/"):
                scope = {**scope, "path": self.root_path + path}
                if scope.get("raw_path") is not None:
                    scope["raw_path"] = self.root_path.encode() + scope["raw_path"]
        await self.app(scope, receive, send)


def create_app(
    *,
    root_path: Optional[str] = None,
    store: Optional[RunStore] = None,
    invoker: Optional[BacktestLambdaInvoker] = None,
    s3_store: Optional[ReadOnlyS3Store] = None,
    worker_timeout_seconds: float = DEFAULT_WORKER_TIMEOUT_SECONDS,
    self_lambda_name: Optional[str] = None,
    background_launcher: Optional[Any] = None,
    login_gate: Optional[login.LoginGate] = None,
) -> FastAPI:
    """
    Factory creating the FastAPI app with injectable dependencies for tests and AWS.
    The shared-password login is on when `login_gate` is given or FACTOR_LAKE_APP_PASSWORD is set.
    """
    effective_root = (
        root_path if root_path is not None else os.environ.get("ROOT_PATH", "")
    ).rstrip("/")

    app = FastAPI(
        title="Factor-Lake Interface 2.0",
        version="2.0.0",
        root_path=effective_root,
    )
    app.add_middleware(StagePathMiddleware, root_path=effective_root)
    gate = login_gate or login.gate_from_env()
    app.add_middleware(login.LoginMiddleware, gate=gate, root_path=effective_root)
    app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
    templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

    run_store = store or build_run_store()
    lambda_invoker = invoker or BacktestLambdaInvoker()
    readonly_s3 = s3_store or ReadOnlyS3Store()
    coordinator = RunCoordinator(
        store=run_store,
        invoker=lambda_invoker,
        self_lambda_name=self_lambda_name,
        worker_timeout_seconds=worker_timeout_seconds,
        background_launcher=background_launcher,
    )

    state_key = ui_state.signing_key(gate)

    app.state.root_path = effective_root
    app.state.store = run_store
    app.state.invoker = lambda_invoker
    app.state.s3_store = readonly_s3
    app.state.coordinator = coordinator
    app.state.login_on = gate is not None

    def url(path: str) -> str:
        clean = path if path.startswith("/") else f"/{path}"
        return f"{effective_root}{clean}" if effective_root else clean

    templates.env.globals["url"] = url

    def num(value: Any) -> str:
        """A number as an input's value: 1000 for 1000.0, 12.5 for 12.5 (never 1e+06)."""
        number = float(value)
        return str(int(number)) if number.is_integer() else repr(number)

    templates.env.filters["num"] = num
    templates.env.globals["describe_weighting"] = labels.describe_weighting
    templates.env.globals["labels"] = labels
    templates.env.globals["login_on"] = gate is not None

    def get_skin(request: Request) -> str:
        q = request.query_params.get("skin")
        if q in ("modern", "terminal"):
            return q
        c = request.cookies.get("fl_skin")
        return c if c in ("modern", "terminal") else "terminal"

    def get_session(request: Request) -> Tuple[UserSession, Dict[str, Any]]:
        """The user's settings, read from the state cookie (the defaults when it is absent or not valid)."""
        sent = request.cookies.get(ui_state.COOKIE_NAME)
        state = ui_state.decode(sent, state_key) or ui_state.default_state()
        https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
        return UserSession(state, sent, https), state

    def attach_cookies(response: Response, session: UserSession, skin: str) -> Response:
        """
        Writes the state cookie when the handler changed the state. A response to a request
        that changed nothing (a status poll, a page view) leaves the cookie alone, so it
        cannot overwrite a change another request made in the meantime.
        """
        value = ui_state.encode(session.state, state_key)
        untouched_default = session.sent is None and session.state == ui_state.default_state()
        if value != session.sent and not untouched_default:
            response.set_cookie(ui_state.COOKIE_NAME, value, httponly=True, samesite="lax", secure=session.secure)
        response.set_cookie("fl_skin", skin, samesite="lax")
        return response

    async def parse_form(request: Request) -> Dict[str, List[str]]:
        raw = (await request.body()).decode("utf-8", errors="replace")
        return parse_qs(raw, keep_blank_values=True)

    def build_job_from_state(st: Dict[str, Any], kind: str = "backtest", **overrides: Any) -> Dict[str, Any]:
        selected = st["selected_factors"]
        ordered_labels = [lbl for lbl in catalog.WRDS_FACTOR_OPTIONS if lbl in selected]
        gics_filter = (
            {"level": st["gics_level"], "codes": list(st["gics_codes"])}
            if st["sector_filter_enabled"] and st["gics_codes"]
            else None
        )
        top_n = int(st["top_n"]) if st["hold_mode"] == "count" else None
        top_pct = None if top_n is not None else float(st["top_pct"])
        # While volatility targeting is on, the liquidity limit is not used (they cannot be combined yet)
        targeting = vol_target.settings_from_state(st)
        kwargs: Dict[str, Any] = {
            "kind": kind,
            "factors": ordered_labels,
            "factor_directions": {lbl: selected[lbl] for lbl in ordered_labels},
            "frequency": st["frequency"],
            "start_year": int(st["start_year"]),
            "end_year": int(st["end_year"]),
            "initial_aum": float(st["initial_aum"]),
            "use_market_cap_weight": bool(st["use_market_cap_weight"]),
            "use_rank_weight": bool(st["use_rank_weight"]),
            "factor_combination": st["factor_combination"],
            "restrict_fossil_fuels": bool(st["restrict_fossil_fuels"]),
            "selected_sectors": None,
            "gics_filter": gics_filter,
            "top_pct": top_pct,
            "top_n": top_n,
            "trading_cost_bps": float(st["trading_cost_bps"]),
            "liquidity_limit": None if targeting is not None else st["liquidity_limit"],
            "vol_target": targeting,
        }
        kwargs.update(overrides)
        return validate_and_build_wrds_job(**kwargs)

    def can_submit(st: Dict[str, Any]) -> Tuple[bool, str]:
        has_factors = len(st["selected_factors"]) > 0
        if st["use_rank_weight"] and not has_factors:
            # Rank Weight ranks by the factors, so it needs one even at Top 100%
            return False, catalog.RANK_WEIGHT_NEEDS_FACTOR
        whole = st["hold_mode"] == "pct" and holds_whole_filter(st["top_pct"], None)
        if not has_factors and not whole:
            return False, "Select at least one factor to run (or set Hold to Top 100%)."
        return True, f"{len(st['selected_factors'])} factor(s) selected · Ready to run on WRDS."

    def base_ctx(request: Request, st: Dict[str, Any], active_tab: str, skin: str) -> Dict[str, Any]:
        gics_table = catalog.GICS_TABLES.get(st["gics_level"], {})
        gics_options = sorted(gics_table.items(), key=lambda kv: kv[1])
        tabs = [
            {"name": "Analysis", "href": url("/")},
            {"name": "Results", "href": url("/results")},
            {"name": "Compare", "href": url("/compare")},
            {"name": "Scoreboard", "href": url("/scoreboard")},
            {"name": "Data Viewer", "href": url("/data-viewer")},
            {"name": "About", "href": url("/about")},
        ]
        return {
            "request": request,
            "tabs": tabs,
            "active": active_tab,
            "skin": skin,
            "st": st,
            "lambda_name": lambda_invoker.function_name,
            "frequencies": catalog.WRDS_FREQUENCY_LABELS,
            "weightings": [(key, catalog.WEIGHTING_OPTION_LABELS[key]) for key in catalog.WEIGHTINGS],
            "weighting": labels.weighting_key(st),
            "rank_weight_rule": catalog.RANK_WEIGHT_RULE,
            "liquidity_limits": catalog.LIQUIDITY_LIMITS,
            "vol": vol_target.sidebar_context(st),
            "gics_levels": [(lvl, catalog.GICS_LEVEL_LABELS[lvl]) for lvl in catalog.GICS_LEVEL_ORDER],
            "gics_options": gics_options,
            "first_year": catalog.WRDS_FIRST_YEAR,
            "last_year": catalog.WRDS_LAST_YEAR,
            "max_bps": catalog.MAX_TRADING_COST_BPS,
            "run_count": len(st["saved_run_ids"]),
        }

    def factor_ctx(st: Dict[str, Any]) -> Dict[str, Any]:
        selected = st["selected_factors"]
        grouped = []
        for group in catalog.WRDS_FACTOR_GROUPS:
            factors = []
            for label, meta in catalog.WRDS_FACTOR_METADATA.items():
                if meta["group"] == group:
                    factors.append({
                        "name": label,
                        "key": meta["key"],
                        "column": meta["column"],
                        "tooltip": meta["tooltip"],
                        "added": label in selected,
                    })
            grouped.append({"group": group, "factors": factors})

        rows = []
        for label in catalog.WRDS_FACTOR_OPTIONS:
            if label in selected:
                meta = catalog.WRDS_FACTOR_METADATA[label]
                rows.append({
                    "name": label,
                    "group": meta["group"],
                    "column": meta["column"],
                    "tooltip": meta["tooltip"],
                    "direction": selected[label],
                })
        ready, reason = can_submit(st)
        return {
            "grouped_factors": grouped,
            "selected_rows": rows,
            "presets": catalog.STARTER_PRESETS,
            "can_run": ready,
            "run_reason": reason,
        }

    def record_to_display(rec: Dict[str, Any], bench_key: str = "benchmark") -> Dict[str, Any]:
        """Builds real KPI metrics and server-side SVG charts from a completed backtest record."""
        res = rec["result"]
        job = rec["job"]
        initial = float(job.get("initial_aum", 1000.0))
        final_val = float(res.get("final_value", initial))
        p_rets = res.get("yearly_returns") or []
        cagr = compare.headline_cagr(job, res)
        sharpe = float(res.get("sharpe_portfolio", 0.0))
        mdd = float(res.get("max_drawdown_portfolio", 0.0))
        win_rate = float(res.get("win_rate", 0.0))
        ir = float(res.get("information_ratio", 0.0))

        bench_map = {
            "benchmark": ("benchmark_returns", (res.get("benchmark_labels") or {}).get("benchmark", "IWM")),
            "growth": ("growth_benchmark_returns", (res.get("benchmark_labels") or {}).get("growth", "IWO")),
            "value": ("value_benchmark_returns", (res.get("benchmark_labels") or {}).get("value", "IWN")),
        }
        b_field, b_label = bench_map.get(bench_key, bench_map["benchmark"])
        before_costs = res.get("portfolio_values_before_costs") if (res.get("trading_cost_bps") or 0) > 0 else None

        growth_svg = svg_charts.growth_of_one_svg(
            years=res.get("years", []),
            portfolio_values=res.get("portfolio_values", []),
            benchmark_returns=res.get(b_field, []),
            benchmark_label=b_label,
            before_costs_values=before_costs,
        )
        dd_svg = svg_charts.drawdown_svg(
            years=res.get("years", []),
            portfolio_values=res.get("portfolio_values", []),
        )
        heatmap_svg = svg_charts.yearly_returns_heatmap_svg(
            years=res.get("years", []),
            returns_pct=p_rets,
            period_end_dates=res.get("period_end_dates"),
        )
        cohort_svg = None
        if rec.get("cohort"):
            coh = rec["cohort"]
            cohort_svg = svg_charts.cohorts_svg(
                years=res.get("years", []),
                top_values=coh["top"],
                bottom_values=coh["bottom"],
                cohort_pct=coh["pct"],
                baseline_values=res.get("portfolio_values"),
            )

        kpis = [
            {"label": "CAGR", "value": f"{float(cagr):.2%}", "good": float(cagr) >= 0,
             "note": f"Final: ${final_val:,.2f}"},
            {"label": "Sharpe", "value": f"{sharpe:.3f}",
             "good": sharpe >= float(res.get("sharpe_benchmark", 0.0)),
             "note": f"Bench: {float(res.get('sharpe_benchmark', 0.0)):.3f}"},
            {"label": "Max Drawdown", "value": f"{mdd:.2%}", "good": False,
             "note": f"Bench: {float(res.get('max_drawdown_benchmark', 0.0)):.2%}"},
            {"label": "Win Rate", "value": f"{win_rate:.1%}", "good": win_rate >= 0.5,
             "note": f"vs {b_label}"},
            {"label": "Information Ratio", "value": f"{ir:.3f}", "good": ir >= 0,
             "note": f"{len(p_rets)} periods"},
        ]
        return {
            "record": rec,
            "kpis": kpis,
            "bench_key": bench_key,
            "bench_options": [
                ("benchmark", (res.get("benchmark_labels") or {}).get("benchmark", "IWM")),
                ("growth", (res.get("benchmark_labels") or {}).get("growth", "IWO")),
                ("value", (res.get("benchmark_labels") or {}).get("value", "IWN")),
            ],
            "growth_svg": growth_svg,
            "drawdown_svg": dd_svg,
            "heatmap_svg": heatmap_svg,
            "cohort_svg": cohort_svg,
            "factor_risk": res.get("factor_risk"),
            "liquidity_limit": res.get("liquidity_limit"),
            "vol_target": vol_target.results_display(res),
            "rebalance_dates": res.get("rebalance_dates") or [],
        }

    def resolve_saved_run(st: Dict[str, Any], run_id: str) -> Optional[Dict[str, Any]]:
        """A completed run by its run ID (the run store), or a saved analysis by its analysis ID (S3)."""
        if ANALYSIS_ID_RE.match(run_id or ""):
            try:
                return readonly_s3.load_saved_record(run_id)
            except SavedAnalysisNotFoundError:
                return None
        rec = coordinator.get_run(run_id)
        if rec is not None and rec.get("status") == "completed":
            return rec
        return None

    def status_ctx(request: Request, rec: Dict[str, Any]) -> Dict[str, Any]:
        """The run status fragment's context: the record, the stages, and the seconds since it was submitted."""
        elapsed = max(0, int(time.time() - float(rec.get("created_at") or time.time())))
        return {"request": request, "run": rec, "stages": RUN_STAGES, "elapsed": elapsed}

    def register_saved_run(st: Dict[str, Any], run_id: str) -> None:
        ids = [rid for rid in st["saved_run_ids"] if rid != run_id]
        st["saved_run_ids"] = ([run_id] + ids)[: catalog.MAX_SAVED_RUNS]

    # ---- Health ------------------------------------------------------------

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "app": "Factor-Lake Interface 2.0",
            "version": "2.0.0",
            "root_path": effective_root,
            "backtest_lambda_configured": bool(lambda_invoker.function_name),
            "run_store": run_store.name,
            "login": gate is not None,
        }

    # ---- Login (shared password; off unless FACTOR_LAKE_APP_PASSWORD is set) --

    def login_page(request: Request, target: str, error: Optional[str] = None, status_code: int = 200):
        ctx = {"request": request, "skin": get_skin(request), "next": target, "error": error}
        return templates.TemplateResponse(request=request, name="login.html", context=ctx, status_code=status_code)

    @app.get("/login", response_class=HTMLResponse)
    def login_form(request: Request, next: str = ""):  # noqa: A002 - the query parameter is called "next"
        target = login.safe_next(next, effective_root)
        if gate is None or gate.cookie_valid(request.cookies.get(login.COOKIE_NAME)):
            return RedirectResponse(target, status_code=303)
        return login_page(request, target)

    @app.post("/login", response_class=HTMLResponse)
    async def login_submit(request: Request):
        params = await parse_form(request)
        target = login.safe_next((params.get("next") or [""])[0], effective_root)
        if gate is None:
            return RedirectResponse(target, status_code=303)
        if not gate.password_matches((params.get("password") or [""])[0]):
            await asyncio.sleep(login.FAILED_LOGIN_DELAY_SECONDS)
            return login_page(request, target, error=login.WRONG_PASSWORD_MESSAGE, status_code=401)
        resp = RedirectResponse(target, status_code=303)
        https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
        resp.set_cookie(login.COOKIE_NAME, gate.new_cookie(), max_age=login.SESSION_SECONDS,
                        httponly=True, samesite="lax", secure=https)
        return resp

    @app.post("/logout")
    def logout():
        resp = RedirectResponse(url("/login"), status_code=303)
        resp.delete_cookie(login.COOKIE_NAME)
        return resp

    # ---- Page Routes (6 Tabs) ----------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def analysis_page(request: Request):
        sid, st = get_session(request)
        skin = get_skin(request)
        ctx = {**base_ctx(request, st, "Analysis", skin), **factor_ctx(st)}
        resp = templates.TemplateResponse(request=request, name="analysis.html", context=ctx)
        return attach_cookies(resp, sid, skin)

    @app.get("/results", response_class=HTMLResponse)
    def results_page(request: Request, run_id: Optional[str] = None, bench: str = "benchmark"):
        sid, st = get_session(request)
        skin = get_skin(request)
        runs_meta = []
        for rid in st["saved_run_ids"]:
            r = resolve_saved_run(st, rid)
            if r:
                label = r.get("name") or f"Run {rid[:6]} ({labels.frequency_label(r['job'])})"
                runs_meta.append({"id": rid, "label": label})

        chosen_id = run_id if run_id and resolve_saved_run(st, run_id) else (runs_meta[0]["id"] if runs_meta else None)
        active_display = record_to_display(resolve_saved_run(st, chosen_id), bench) if chosen_id else None
        ctx = {
            **base_ctx(request, st, "Results", skin),
            "runs_meta": runs_meta,
            "active_id": chosen_id,
            "display": active_display,
        }
        resp = templates.TemplateResponse(request=request, name="results.html", context=ctx)
        return attach_cookies(resp, sid, skin)

    @app.get("/compare", response_class=HTMLResponse)
    def compare_page(request: Request):
        sid, st = get_session(request)
        skin = get_skin(request)
        compared = []
        errors = []
        for raw_id in st["compare_ids"]:
            if not raw_id.strip():
                continue
            rec = resolve_saved_run(st, raw_id.strip())
            if rec is None:
                try:
                    rec = readonly_s3.load_saved_record(raw_id.strip())
                except SavedAnalysisNotFoundError as exc:
                    errors.append(f"{raw_id}: {exc}")
                    continue
            compared.append(record_to_display(rec))

        ctx = {
            **base_ctx(request, st, "Compare", skin),
            "compare_ids": st["compare_ids"],
            "compared": compared,
            "metric_rows": compare.comparison_rows([d["record"] for d in compared]),
            "errors": errors,
        }
        resp = templates.TemplateResponse(request=request, name="compare.html", context=ctx)
        return attach_cookies(resp, sid, skin)

    @app.get("/scoreboard", response_class=HTMLResponse)
    def scoreboard_page(request: Request, rank_by: str = scoreboard.DEFAULT_RANK, source: str = "wrds",
                        show: str = "", refresh: str = ""):
        sid, st = get_session(request)
        skin = get_skin(request)
        rank_by = rank_by if rank_by in scoreboard.METRICS_BY_KEY else scoreboard.DEFAULT_RANK
        source = source if source in scoreboard.SOURCES else "wrds"
        error = None
        try:
            listing = readonly_s3.list_scored_analyses(refresh=bool(refresh))
        except SavedAnalysisListError as exc:
            listing, error = {"entries": [], "total": 0}, str(exc)
        board = scoreboard.build_scoreboard(listing["entries"], rank_by=rank_by, source=source)
        show_all = show == "all"
        ctx = {
            **base_ctx(request, st, "Scoreboard", skin),
            "board": board,
            "rows": board["rows"] if show_all else board["rows"][: scoreboard.TOP_ROWS],
            "show_all": show_all,
            "metrics": scoreboard.METRICS,
            "rank_by": rank_by,
            "source": source,
            "error": error,
        }
        resp = templates.TemplateResponse(request=request, name="scoreboard.html", context=ctx)
        return attach_cookies(resp, sid, skin)

    @app.get("/data-viewer", response_class=HTMLResponse)
    def data_viewer_page(request: Request):
        sid, st = get_session(request)
        skin = get_skin(request)
        ctx = {
            **base_ctx(request, st, "Data Viewer", skin),
            "preview": None,
            "preview_on": preview_approved(),
            "preview_disabled_message": PREVIEW_DISABLED_MESSAGE,
        }
        resp = templates.TemplateResponse(request=request, name="data_viewer.html", context=ctx)
        return attach_cookies(resp, sid, skin)

    @app.get("/about", response_class=HTMLResponse)
    def about_page(request: Request):
        sid, st = get_session(request)
        skin = get_skin(request)
        factors = [{"name": n, **m} for n, m in catalog.WRDS_FACTOR_METADATA.items()]
        ctx = {**base_ctx(request, st, "About", skin), "factors": factors}
        resp = templates.TemplateResponse(request=request, name="about.html", context=ctx)
        return attach_cookies(resp, sid, skin)

    # ---- Async Run API: POST /runs & GET /runs/{id} ------------------------

    @app.post("/runs")
    async def create_run(request: Request):
        sid, st = get_session(request)
        skin = get_skin(request)
        ctype = request.headers.get("content-type", "")
        if "application/json" in ctype:
            try:
                body = await request.json()
            except ValueError:
                return JSONResponse({"detail": "The request body is not valid JSON."}, status_code=422)
            try:
                job = build_job_from_request(body)
            except ValidationError as exc:
                return JSONResponse({"detail": str(exc)}, status_code=422)
            name = str(body.get("name", ""))
            note = str(body.get("note", ""))
        else:
            params = await parse_form(request)
            if "next_run_name" in params:
                st["next_run_name"] = params["next_run_name"][0][:100]
            if "next_run_note" in params:
                st["next_run_note"] = params["next_run_note"][0][:1000]
            try:
                job = build_job_from_state(st, kind="backtest")
            except ValidationError as exc:
                resp = HTMLResponse(f'<div class="alert err">{html.escape(str(exc))}</div>', status_code=422)
                return attach_cookies(resp, sid, skin)
            name = st["next_run_name"]
            note = st["next_run_note"]

        run_id = coordinator.submit_run(job, name=name, note=note)
        if "application/json" in request.headers.get("accept", ""):
            payload = {"run_id": run_id, "status": "queued", "poll_url": url(f"/runs/{run_id}")}
            resp = JSONResponse(payload, status_code=202)
            return attach_cookies(resp, sid, skin)

        rec = coordinator.get_run(run_id)
        ctx = status_ctx(request, rec)
        resp = templates.TemplateResponse(
            request=request, name="partials/run_status.html", context=ctx, status_code=202
        )
        return attach_cookies(resp, sid, skin)

    @app.get("/runs/{run_id}")
    def get_run_status(request: Request, run_id: str):
        sid, st = get_session(request)
        skin = get_skin(request)
        rec = coordinator.get_run(run_id)
        if rec is None:
            if "application/json" in request.headers.get("accept", ""):
                return JSONResponse({"detail": "Run not found."}, status_code=404)
            return HTMLResponse('<div class="alert err">Run not found.</div>', status_code=404)

        if rec["status"] == "completed":
            register_saved_run(st, run_id)

        if "application/json" in request.headers.get("accept", ""):
            return attach_cookies(JSONResponse(rec), sid, skin)

        if rec["status"] == "completed":
            target = url(f"/results?run_id={run_id}")
            resp = HTMLResponse(
                f'<div class="alert ok">Run complete. <a href="{target}">Open Results</a></div>'
            )
            resp.headers["HX-Redirect"] = target
            return attach_cookies(resp, sid, skin)

        ctx = status_ctx(request, rec)
        resp = templates.TemplateResponse(request=request, name="partials/run_status.html", context=ctx)
        return attach_cookies(resp, sid, skin)

    @app.post("/runs/{run_id}/rerun", response_class=HTMLResponse)
    def rerun_existing(request: Request, run_id: str):
        sid, st = get_session(request)
        skin = get_skin(request)
        old = coordinator.get_run(run_id)
        if not old:
            return HTMLResponse('<div class="alert err">Original run not found.</div>', status_code=404)
        new_id = coordinator.submit_run(old["job"], name=old.get("name", ""), note=old.get("note", ""))
        rec = coordinator.get_run(new_id)
        ctx = status_ctx(request, rec)
        resp = templates.TemplateResponse(
            request=request, name="partials/run_status.html", context=ctx, status_code=202
        )
        return attach_cookies(resp, sid, skin)

    # ---- HTMX Fragments: Sidebar, Factors, Results, Preview, Strategy IO ---

    @app.post("/partials/sidebar", response_class=HTMLResponse)
    async def update_sidebar(request: Request):
        sid, st = get_session(request)
        skin = get_skin(request)
        params = await parse_form(request)
        vol_was_on, had_limit = bool(st["vol_target_on"]), st["liquidity_limit"] is not None
        if "frequency" in params and params["frequency"][0] in catalog.WRDS_FREQUENCIES:
            st["frequency"] = params["frequency"][0]
        if "weighting" in params and params["weighting"][0] in catalog.WEIGHTINGS:
            st["use_market_cap_weight"] = params["weighting"][0] == "mcap"
            st["use_rank_weight"] = params["weighting"][0] == "rank"
        if "factor_combination" in params and params["factor_combination"][0] in catalog.FACTOR_COMBINATIONS:
            st["factor_combination"] = params["factor_combination"][0]
        if "has_sidebar" in params:
            st["restrict_fossil_fuels"] = "restrict_fossil_fuels" in params
            st["sector_filter_enabled"] = "sector_filter_enabled" in params
        if "hold_mode" in params and params["hold_mode"][0] in ("pct", "count"):
            st["hold_mode"] = params["hold_mode"][0]
        if "top_pct" in params:
            try:
                v = float(params["top_pct"][0])
                if math.isfinite(v) and 0 < v <= 100:
                    st["top_pct"] = v
            except ValueError:
                pass
        if "top_n" in params:
            try:
                v = int(params["top_n"][0])
                if 1 <= v <= ui_state.MAX_TOP_N:
                    st["top_n"] = v
            except ValueError:
                pass
        if "liquidity_limit" in params:
            raw_lim = params["liquidity_limit"][0]
            if raw_lim == "":
                st["liquidity_limit"] = None
            else:
                try:
                    fl = float(raw_lim)
                    if fl in catalog.LIQUIDITY_LIMITS:
                        st["liquidity_limit"] = fl
                except ValueError:
                    pass
        vol_target.update_state_from_form(st, params, vol_was_on, had_limit)
        if "trading_cost_bps" in params:
            try:
                bps = int(float(params["trading_cost_bps"][0]))
                st["trading_cost_bps"] = max(0, min(catalog.MAX_TRADING_COST_BPS, bps))
            except ValueError:
                pass
        if "start_year" in params:
            try:
                yr = int(params["start_year"][0])
                st["start_year"] = max(catalog.WRDS_FIRST_YEAR, min(catalog.WRDS_LAST_YEAR, yr))
            except ValueError:
                pass
        if "end_year" in params:
            try:
                yr = int(params["end_year"][0])
                st["end_year"] = max(catalog.WRDS_FIRST_YEAR, min(catalog.WRDS_LAST_YEAR, yr))
            except ValueError:
                pass
        if st["start_year"] > st["end_year"]:
            st["end_year"] = st["start_year"]
        if "initial_aum" in params:
            try:
                aum = float(params["initial_aum"][0])
                if math.isfinite(aum) and 0 < aum <= 1_000_000_000:
                    st["initial_aum"] = aum
            except ValueError:
                pass
        if "gics_level" in params and params["gics_level"][0] in catalog.GICS_LEVEL_ORDER:
            if params["gics_level"][0] != st["gics_level"]:
                st["gics_level"] = params["gics_level"][0]
                st["gics_codes"] = []
        if "gics_codes" in params:
            allowed = catalog.GICS_TABLES.get(st["gics_level"], {})
            st["gics_codes"] = [int(c) for c in params["gics_codes"] if c.isdigit() and int(c) in allowed]
        elif "has_gics_list" in params:
            st["gics_codes"] = []

        ctx = base_ctx(request, st, "Analysis", skin)
        resp = templates.TemplateResponse(request=request, name="partials/sidebar.html", context=ctx)
        resp.headers["HX-Trigger"] = "runbar-refresh"
        return attach_cookies(resp, sid, skin)

    @app.post("/partials/factors/add", response_class=HTMLResponse)
    async def add_factor(request: Request):
        sid, st = get_session(request)
        params = await parse_form(request)
        name = params.get("name", [""])[0]
        if name in catalog.WRDS_FACTOR_METADATA and name not in st["selected_factors"]:
            st["selected_factors"][name] = "top" if catalog.WRDS_FACTOR_METADATA[name]["higher_is_better"] else "bottom"
        ctx = {"request": request, **factor_ctx(st)}
        resp = templates.TemplateResponse(request=request, name="partials/factors.html", context=ctx)
        resp.headers["HX-Trigger"] = "runbar-refresh"
        return attach_cookies(resp, sid, get_skin(request))

    @app.post("/partials/factors/remove", response_class=HTMLResponse)
    async def remove_factor(request: Request):
        sid, st = get_session(request)
        params = await parse_form(request)
        st["selected_factors"].pop(params.get("name", [""])[0], None)
        ctx = {"request": request, **factor_ctx(st)}
        resp = templates.TemplateResponse(request=request, name="partials/factors.html", context=ctx)
        resp.headers["HX-Trigger"] = "runbar-refresh"
        return attach_cookies(resp, sid, get_skin(request))

    @app.post("/partials/factors/direction", response_class=HTMLResponse)
    async def set_direction(request: Request):
        sid, st = get_session(request)
        params = await parse_form(request)
        name = params.get("name", [""])[0]
        direction = params.get("direction", [""])[0]
        if name in st["selected_factors"] and direction in ("top", "bottom"):
            st["selected_factors"][name] = direction
        ctx = {"request": request, **factor_ctx(st)}
        resp = templates.TemplateResponse(request=request, name="partials/factors.html", context=ctx)
        return attach_cookies(resp, sid, get_skin(request))

    @app.post("/partials/factors/preset", response_class=HTMLResponse)
    async def apply_preset(request: Request):
        sid, st = get_session(request)
        params = await parse_form(request)
        key = params.get("preset", [""])[0]
        preset = catalog.STARTER_PRESETS.get(key)
        if preset:
            st["selected_factors"] = {}
            for name in preset["factors"]:
                meta = catalog.WRDS_FACTOR_METADATA[name]
                st["selected_factors"][name] = "top" if meta["higher_is_better"] else "bottom"
        ctx = {"request": request, **factor_ctx(st)}
        resp = templates.TemplateResponse(request=request, name="partials/factors.html", context=ctx)
        resp.headers["HX-Trigger"] = "runbar-refresh"
        return attach_cookies(resp, sid, get_skin(request))

    @app.post("/partials/clear", response_class=HTMLResponse)
    def clear_params(request: Request):
        sid, st = get_session(request)
        kept = {"saved_run_ids": list(st["saved_run_ids"]), "compare_ids": list(st["compare_ids"])}
        st.clear()
        st.update({**ui_state.default_state(), **kept})
        resp = HTMLResponse('<div class="alert ok">Parameters cleared. Saved runs are kept.</div>')
        resp.headers["HX-Redirect"] = url("/")
        return attach_cookies(resp, sid, get_skin(request))

    @app.get("/partials/runbar", response_class=HTMLResponse)
    def runbar_partial(request: Request):
        sid, st = get_session(request)
        ready, reason = can_submit(st)
        ctx = {"request": request, "can_run": ready, "run_reason": reason}
        resp = templates.TemplateResponse(request=request, name="partials/runbar.html", context=ctx)
        return attach_cookies(resp, sid, get_skin(request))

    @app.get("/partials/results/growth", response_class=HTMLResponse)
    def results_growth_partial(request: Request, run_id: str, bench: str = "benchmark"):
        sid, st = get_session(request)
        rec = resolve_saved_run(st, run_id)
        if not rec:
            return HTMLResponse('<div class="alert err">Run not found.</div>', status_code=404)
        disp = record_to_display(rec, bench)
        return attach_cookies(HTMLResponse(disp["growth_svg"]), sid, get_skin(request))

    @app.post("/partials/results/{run_id}/cohort", response_class=HTMLResponse)
    async def run_cohort_partial(request: Request, run_id: str):
        sid, st = get_session(request)
        rec = resolve_saved_run(st, run_id)
        if not rec:
            return HTMLResponse('<div class="alert err">Run not found.</div>', status_code=404)
        params = await parse_form(request)
        try:
            pct = float(params.get("cohort_pct", ["10"])[0])
            job = validate_and_build_wrds_job(
                kind="cohort",
                factors=rec["job"]["factors"],
                factor_directions=rec["job"]["factor_directions"],
                frequency=rec["job"]["frequency"],
                start_year=rec["job"]["start_year"],
                end_year=rec["job"]["end_year"],
                initial_aum=rec["job"]["initial_aum"],
                use_market_cap_weight=rec["job"]["use_market_cap_weight"],
                factor_combination=rec["job"]["factor_combination"],
                restrict_fossil_fuels=rec["job"]["restrict_fossil_fuels"],
                selected_sectors=rec["job"].get("selected_sectors") or None,
                gics_filter=rec["job"].get("gics_filter"),
                trading_cost_bps=rec["job"].get("trading_cost_bps", 0.0),
                use_rank_weight=bool(rec["job"].get("use_rank_weight", False)),
                cohort_pct=pct,
            )
            result, _ = lambda_invoker.invoke_job(job)
            rec["cohort"] = {"pct": pct, "top": result["top"], "bottom": result["bottom"]}
            svg = svg_charts.cohorts_svg(
                rec["result"].get("years", []),
                result["top"],
                result["bottom"],
                pct,
                baseline_values=rec["result"].get("portfolio_values"),
            )
            return attach_cookies(HTMLResponse(svg), sid, get_skin(request))
        except Exception as exc:
            err = HTMLResponse(f'<div class="alert err">{html.escape(str(exc))}</div>')
            return attach_cookies(err, sid, get_skin(request))

    @app.post("/partials/results/{run_id}/ranked", response_class=HTMLResponse)
    async def run_ranked_partial(request: Request, run_id: str):
        sid, st = get_session(request)
        rec = resolve_saved_run(st, run_id)
        if not rec:
            return HTMLResponse('<div class="alert err">Run not found.</div>', status_code=404)
        params = await parse_form(request)
        rebal_date = params.get("rebalance_date", [""])[0][:7]
        try:
            job = validate_and_build_wrds_job(
                kind="ranked",
                factors=rec["job"]["factors"],
                factor_directions=rec["job"]["factor_directions"],
                frequency=rec["job"]["frequency"],
                start_year=rec["job"]["start_year"],
                end_year=rec["job"]["end_year"],
                initial_aum=rec["job"]["initial_aum"],
                use_market_cap_weight=rec["job"]["use_market_cap_weight"],
                factor_combination=rec["job"]["factor_combination"],
                restrict_fossil_fuels=rec["job"]["restrict_fossil_fuels"],
                selected_sectors=rec["job"].get("selected_sectors") or None,
                gics_filter=rec["job"].get("gics_filter"),
                top_pct=rec["job"].get("top_pct"),
                top_n=rec["job"].get("top_n"),
                use_rank_weight=bool(rec["job"].get("use_rank_weight", False)),
                rebalance_date=rebal_date,
            )
            result, _ = lambda_invoker.invoke_job(job)
            ctx = {"request": request, "columns": result.get("columns", []), "rows": result.get("rows", [])[:100]}
            resp = templates.TemplateResponse(request=request, name="partials/ranked_table.html", context=ctx)
            return attach_cookies(resp, sid, get_skin(request))
        except Exception as exc:
            err = HTMLResponse(f'<div class="alert err">{html.escape(str(exc))}</div>')
            return attach_cookies(err, sid, get_skin(request))

    @app.post("/partials/results/open", response_class=HTMLResponse)
    async def open_saved_partial(request: Request):
        sid, st = get_session(request)
        params = await parse_form(request)
        raw_id = params.get("analysis_id", [""])[0]
        try:
            opened = readonly_s3.load_saved_record(raw_id)
            register_saved_run(st, opened["run_id"])
            resp = HTMLResponse("")
            resp.headers["HX-Redirect"] = url(f"/results?run_id={opened['run_id']}")
            return attach_cookies(resp, sid, get_skin(request))
        except SavedAnalysisNotFoundError as exc:
            err = HTMLResponse(f'<div class="alert err">{html.escape(str(exc))}</div>')
            return attach_cookies(err, sid, get_skin(request))

    @app.post("/partials/compare/update", response_class=HTMLResponse)
    async def compare_update(request: Request):
        sid, st = get_session(request)
        params = await parse_form(request)
        st["compare_ids"] = [params.get(f"slot_{i}", [""])[0].strip() for i in range(4) if f"slot_{i}" in params]
        if len(st["compare_ids"]) < 2:
            st["compare_ids"] = (st["compare_ids"] + ["", ""])[:2]
        resp = HTMLResponse("")
        resp.headers["HX-Redirect"] = url("/compare")
        return attach_cookies(resp, sid, get_skin(request))

    @app.post("/partials/preview", response_class=HTMLResponse)
    async def wrds_preview_partial(request: Request):
        sid, st = get_session(request)
        if not preview_approved():
            # Gate closed here: the Lambda is not asked, whatever its own flag says
            payload = {"status": "disabled", "message": PREVIEW_DISABLED_MESSAGE}
        else:
            gics_filter = (
                {"level": st["gics_level"], "codes": list(st["gics_codes"])}
                if st["sector_filter_enabled"] and st["gics_codes"]
                else None
            )
            payload = lambda_invoker.invoke_preview(gics_filter)
            if payload.get("status") == "disabled":
                payload = {"status": "disabled", "message": PREVIEW_DISABLED_MESSAGE}
        ctx = {"request": request, "preview": payload, "preview_disabled_message": PREVIEW_DISABLED_MESSAGE}
        resp = templates.TemplateResponse(request=request, name="partials/preview_table.html", context=ctx)
        return attach_cookies(resp, sid, get_skin(request))

    @app.get("/strategy/export")
    def export_strategy(request: Request):
        _, st = get_session(request)
        try:
            job = build_job_from_state(st, kind="backtest")
            text = export_strategy_json(job, name=st["next_run_name"], note=st["next_run_note"])
        except ValidationError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=422)
        return Response(
            content=text,
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="factor_lake_strategy.json"'},
        )

    @app.post("/strategy/import", response_class=HTMLResponse)
    async def import_strategy(request: Request):
        sid, st = get_session(request)
        raw = await request.body()
        try:
            imported = import_strategy_json(raw)
        except ValidationError as exc:
            err = HTMLResponse(f'<div class="alert err">{html.escape(str(exc))}</div>', status_code=422)
            return attach_cookies(err, sid, get_skin(request))
        job = imported["job"]
        st["frequency"] = job["frequency"]
        st["start_year"] = job["start_year"]
        st["end_year"] = job["end_year"]
        st["initial_aum"] = job["initial_aum"]
        st["use_market_cap_weight"] = job["use_market_cap_weight"]
        st["use_rank_weight"] = bool(job.get("use_rank_weight", False))
        st["factor_combination"] = job["factor_combination"]
        st["restrict_fossil_fuels"] = job["restrict_fossil_fuels"]
        st["trading_cost_bps"] = int(job.get("trading_cost_bps", 0))
        st["liquidity_limit"] = job.get("liquidity_limit")
        # A file without vol_target (older files too) opens with volatility targeting off
        st.update(vol_target.state_from_settings(job.get("vol_target")))
        if job.get("top_n") is not None:
            st["hold_mode"] = "count"
            st["top_n"] = job["top_n"]
        else:
            st["hold_mode"] = "pct"
            st["top_pct"] = job["top_pct"]
        if job.get("gics_filter"):
            st["sector_filter_enabled"] = True
            st["gics_level"] = job["gics_filter"]["level"]
            st["gics_codes"] = list(job["gics_filter"]["codes"])
        else:
            st["sector_filter_enabled"] = False
            st["gics_codes"] = []
        st["selected_factors"] = {
            catalog.COLUMN_TO_LABEL[c]: job["factor_directions"][c]
            for c in job["factors"]
            if c in catalog.COLUMN_TO_LABEL
        }
        st["next_run_name"] = imported["name"]
        st["next_run_note"] = imported["note"]
        resp = HTMLResponse('<div class="alert ok">Strategy JSON imported.</div>')
        resp.headers["HX-Redirect"] = url("/")
        return attach_cookies(resp, sid, get_skin(request))

    return app


app = create_app()
