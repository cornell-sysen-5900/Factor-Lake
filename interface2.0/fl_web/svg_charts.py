"""
Pure Python server-side SVG chart generators for Interface 2.0.
Zero client-side chart libraries; all colors reference CSS variables so charts
adapt automatically to both Terminal and Modern skins.
"""

import html
import math
from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _year_label(raw: object) -> str:
    text = str(raw)
    return text[:4] if len(text) >= 4 else text


def year_tick_indices(labels: Sequence[object], max_ticks: int = 8) -> List[int]:
    """
    Where the x-axis shows a year: the first point of each calendar year, thinned to at
    most `max_ticks`, so no year is printed twice (the labels are dates within a year for
    quarterly and monthly runs). A first year of only a point or two gives way to the next
    one, so two labels do not overlap at the left edge.
    """
    years = [_year_label(label) for label in labels]
    firsts = [i for i, year in enumerate(years) if i == 0 or year != years[i - 1]]
    min_gap = len(years) / (max_ticks * 2.0)
    if len(firsts) > 1 and firsts[1] - firsts[0] < min_gap:
        firsts = firsts[1:]
    step = max(1, math.ceil(len(firsts) / max_ticks))
    return firsts[::step]


def _normalize_growth_of_one(values: Sequence[float]) -> List[float]:
    if not values or values[0] == 0:
        return []
    base = float(values[0])
    return [float(v) / base for v in values]


def _returns_to_growth_of_one(returns_pct: Sequence[float]) -> List[float]:
    vals = [1.0]
    for r in returns_pct:
        vals.append(vals[-1] * (1.0 + float(r) / 100.0))
    return vals


def _polyline(points: List[Tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def _scale_xy(
    series_list: List[List[float]],
    width: int,
    height: int,
    pad_l: int = 58,
    pad_r: int = 18,
    pad_t: int = 28,
    pad_b: int = 34,
) -> Tuple[float, float, int, int, int, int]:
    flat = [v for s in series_list for v in s]
    if not flat:
        return 0.0, 1.0, pad_l, pad_r, pad_t, pad_b
    lo, hi = min(flat), max(flat)
    if abs(hi - lo) < 1e-9:
        lo -= 0.1
        hi += 0.1
    else:
        margin = (hi - lo) * 0.08
        lo -= margin
        hi += margin
    return lo, hi, pad_l, pad_r, pad_t, pad_b


def _map_points(
    values: Sequence[float],
    lo: float,
    hi: float,
    width: int,
    height: int,
    pad_l: int,
    pad_r: int,
    pad_t: int,
    pad_b: int,
) -> List[Tuple[float, float]]:
    n = len(values)
    plot_w = max(1, width - pad_l - pad_r)
    plot_h = max(1, height - pad_t - pad_b)
    denom = max(1, n - 1)
    pts: List[Tuple[float, float]] = []
    for i, v in enumerate(values):
        x = pad_l + (i / denom) * plot_w
        y = pad_t + (1.0 - (float(v) - lo) / (hi - lo)) * plot_h
        pts.append((x, y))
    return pts


def _axis_grid_svg(
    labels: Sequence[object],
    lo: float,
    hi: float,
    width: int,
    height: int,
    pad_l: int,
    pad_r: int,
    pad_t: int,
    pad_b: int,
    y_fmt: str = "${:.2f}",
) -> str:
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    parts: List[str] = []
    for k in range(5):
        frac = k / 4.0
        y = pad_t + frac * plot_h
        val = hi - frac * (hi - lo)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            f'stroke="var(--line)" stroke-dasharray="3 3" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="var(--muted)" font-size="11">{html.escape(y_fmt.format(val))}</text>'
        )

    n = len(labels)
    if n > 0:
        denom = max(1, n - 1)
        for idx in year_tick_indices(labels):
            x = pad_l + (idx / denom) * plot_w
            parts.append(
                f'<text x="{x:.1f}" y="{height - 10}" text-anchor="middle" '
                f'fill="var(--muted)" font-size="11">{html.escape(_year_label(labels[idx]))}</text>'
            )
    return "".join(parts)


def growth_of_one_svg(
    years: Sequence[object],
    portfolio_values: Sequence[float],
    benchmark_returns: Sequence[float],
    benchmark_label: str = "IWM",
    before_costs_values: Optional[Sequence[float]] = None,
    width: int = 760,
    height: int = 290,
) -> str:
    """Server-rendered SVG of Growth of $1 vs selectable benchmark."""
    port = _normalize_growth_of_one(portfolio_values)
    bench = _returns_to_growth_of_one(benchmark_returns)
    if not port:
        return (
            '<svg class="svg-chart" viewBox="0 0 760 80">'
            '<text x="16" y="42" fill="var(--muted)">No return series available.</text>'
            "</svg>"
        )

    n = min(len(years), len(port), len(bench)) if bench else min(len(years), len(port))
    labels = list(years[:n])
    port = port[:n]
    bench = bench[:n] if bench else []
    series = [port] + ([bench] if bench else [])
    before = _normalize_growth_of_one(before_costs_values)[:n] if before_costs_values else []
    if before:
        series.append(before)

    lo, hi, pad_l, pad_r, pad_t, pad_b = _scale_xy(series, width, height)
    grid = _axis_grid_svg(labels, lo, hi, width, height, pad_l, pad_r, pad_t, pad_b, "${:.2f}")

    lines: List[str] = []
    if bench:
        b_pts = _map_points(bench, lo, hi, width, height, pad_l, pad_r, pad_t, pad_b)
        lines.append(
            f'<polyline fill="none" stroke="var(--muted)" stroke-width="1.8" '
            f'stroke-dasharray="5 4" points="{_polyline(b_pts)}"/>'
        )
    if before:
        bc_pts = _map_points(before, lo, hi, width, height, pad_l, pad_r, pad_t, pad_b)
        lines.append(
            f'<polyline fill="none" stroke="var(--accent)" stroke-width="1.4" '
            f'stroke-dasharray="3 3" opacity="0.65" points="{_polyline(bc_pts)}"/>'
        )
    p_pts = _map_points(port, lo, hi, width, height, pad_l, pad_r, pad_t, pad_b)
    lines.append(
        f'<polyline fill="none" stroke="var(--accent)" stroke-width="2.4" points="{_polyline(p_pts)}"/>'
    )

    legend = (
        f'<g font-size="11">'
        f'<rect x="{pad_l}" y="7" width="12" height="3" fill="var(--accent)"/>'
        f'<text x="{pad_l + 18}" y="12" fill="var(--text)">Portfolio (${port[-1]:.2f})</text>'
        + (
            f'<rect x="{pad_l + 170}" y="7" width="12" height="3" fill="var(--muted)"/>'
            f'<text x="{pad_l + 188}" y="12" fill="var(--muted)">'
            f"{html.escape(benchmark_label)} (${bench[-1]:.2f})</text>"
            if bench
            else ""
        )
        + "</g>"
    )
    return (
        f'<svg class="svg-chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Growth of $1 chart">'
        f"{grid}{''.join(lines)}{legend}</svg>"
    )


def drawdown_svg(
    years: Sequence[object],
    portfolio_values: Sequence[float],
    width: int = 760,
    height: int = 210,
) -> str:
    """Server-rendered SVG of portfolio peak-to-trough drawdown (%)."""
    if not portfolio_values:
        return '<svg class="svg-chart" viewBox="0 0 760 60"></svg>'
    peak = float(portfolio_values[0])
    dd_pct: List[float] = []
    for v in portfolio_values:
        fv = float(v)
        if fv > peak:
            peak = fv
        dd_pct.append(((fv - peak) / peak * 100.0) if peak > 0 else 0.0)

    n = min(len(years), len(dd_pct))
    labels = list(years[:n])
    dd_pct = dd_pct[:n]
    lo = min(min(dd_pct) * 1.1, -5.0)
    hi = 0.0
    pad_l, pad_r, pad_t, pad_b = 58, 18, 24, 30
    grid = _axis_grid_svg(labels, lo, hi, width, height, pad_l, pad_r, pad_t, pad_b, "{:.0f}%")
    pts = _map_points(dd_pct, lo, hi, width, height, pad_l, pad_r, pad_t, pad_b)
    zero_y = pad_t
    area_pts = [(pts[0][0], zero_y)] + pts + [(pts[-1][0], zero_y)]
    min_dd = min(dd_pct)
    title = (
        f'<text x="{pad_l}" y="14" font-size="11" fill="var(--neg)">'
        f"Max Drawdown: {min_dd:.2f}%</text>"
    )
    return (
        f'<svg class="svg-chart" viewBox="0 0 {width} {height}" role="img" aria-label="Drawdown chart">'
        f"{grid}"
        f'<polygon fill="var(--neg)" opacity="0.16" points="{_polyline(area_pts)}"/>'
        f'<polyline fill="none" stroke="var(--neg)" stroke-width="2" points="{_polyline(pts)}"/>'
        f"{title}</svg>"
    )


def yearly_returns_heatmap_svg(
    years: Sequence[object],
    returns_pct: Sequence[float],
    period_end_dates: Optional[Sequence[str]] = None,
    width: int = 760,
) -> str:
    """Server-rendered SVG heatmap of compounded calendar-year returns (%)."""
    if not returns_pct:
        return '<svg class="svg-chart" viewBox="0 0 760 60"></svg>'

    by_year: Dict[str, float] = {}
    if period_end_dates:
        n = min(len(period_end_dates), len(returns_pct))
        for d, r in zip(period_end_dates[:n], returns_pct[:n]):
            yr = _year_label(d)
            by_year[yr] = ((1.0 + by_year.get(yr, 0.0)) * (1.0 + float(r) / 100.0)) - 1.0
    else:
        n = min(len(years), len(returns_pct))
        for y, r in zip(years[:n], returns_pct[:n]):
            yr = _year_label(y)
            by_year[yr] = float(r) / 100.0

    items = [(yr, val * 100.0) for yr, val in sorted(by_year.items())]
    cols = 8
    tile_w, tile_h, gap = 86, 48, 8
    rows = (len(items) + cols - 1) // cols
    height = max(68, rows * (tile_h + gap) + 16)

    cells: List[str] = []
    for idx, (yr, ret) in enumerate(items):
        r_i, c_i = divmod(idx, cols)
        x = 8 + c_i * (tile_w + gap)
        y = 8 + r_i * (tile_h + gap)
        color = "var(--pos)" if ret >= 0 else "var(--neg)"
        alpha = min(0.55, max(0.14, abs(ret) / 45.0))
        cells.append(
            f'<g>'
            f'<rect x="{x}" y="{y}" width="{tile_w}" height="{tile_h}" '
            f'fill="{color}" fill-opacity="{alpha:.2f}" stroke="var(--line)" stroke-width="1"/>'
            f'<text x="{x + tile_w / 2:.1f}" y="{y + 18}" text-anchor="middle" '
            f'fill="var(--text)" font-size="11" font-weight="600">{html.escape(yr)}</text>'
            f'<text x="{x + tile_w / 2:.1f}" y="{y + 36}" text-anchor="middle" '
            f'fill="{color}" font-size="11.5" font-weight="700">{ret:+.1f}%</text>'
            f"</g>"
        )
    return (
        f'<svg class="svg-chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Yearly returns heatmap">{"".join(cells)}</svg>'
    )


def cohorts_svg(
    years: Sequence[object],
    top_values: Sequence[float],
    bottom_values: Sequence[float],
    cohort_pct: float,
    baseline_values: Optional[Sequence[float]] = None,
    width: int = 760,
    height: int = 260,
) -> str:
    """Server-rendered SVG comparing Top vs Bottom cohort Growth of $1."""
    top = _normalize_growth_of_one(top_values)
    bot = _normalize_growth_of_one(bottom_values)
    if not top or not bot:
        return '<svg class="svg-chart" viewBox="0 0 760 60"></svg>'
    n = min(len(years), len(top), len(bot))
    labels = list(years[:n])
    top, bot = top[:n], bot[:n]
    series = [top, bot]
    base = _normalize_growth_of_one(baseline_values)[:n] if baseline_values else []
    if base:
        series.append(base)

    lo, hi, pad_l, pad_r, pad_t, pad_b = _scale_xy(series, width, height)
    grid = _axis_grid_svg(labels, lo, hi, width, height, pad_l, pad_r, pad_t, pad_b, "${:.2f}")
    t_pts = _map_points(top, lo, hi, width, height, pad_l, pad_r, pad_t, pad_b)
    b_pts = _map_points(bot, lo, hi, width, height, pad_l, pad_r, pad_t, pad_b)
    lines = [
        f'<polyline fill="none" stroke="var(--neg)" stroke-width="1.8" points="{_polyline(b_pts)}"/>',
        f'<polyline fill="none" stroke="var(--pos)" stroke-width="2.3" points="{_polyline(t_pts)}"/>',
    ]
    if base:
        a_pts = _map_points(base, lo, hi, width, height, pad_l, pad_r, pad_t, pad_b)
        lines.append(
            f'<polyline fill="none" stroke="var(--accent)" stroke-width="1.6" '
            f'stroke-dasharray="4 3" points="{_polyline(a_pts)}"/>'
        )
    legend = (
        f'<g font-size="11">'
        f'<rect x="{pad_l}" y="7" width="12" height="3" fill="var(--pos)"/>'
        f'<text x="{pad_l + 18}" y="12" fill="var(--pos)">Top {cohort_pct:g}% (${top[-1]:.2f})</text>'
        f'<rect x="{pad_l + 175}" y="7" width="12" height="3" fill="var(--neg)"/>'
        f'<text x="{pad_l + 193}" y="12" fill="var(--neg)">Bottom {cohort_pct:g}% (${bot[-1]:.2f})</text>'
        f"</g>"
    )
    return (
        f'<svg class="svg-chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Top vs Bottom cohort chart">{grid}{"".join(lines)}{legend}</svg>'
    )


# ---- Volatility targeting ----------------------------------------------------------------

VOL_STEPS = (1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0)
EXPOSURE_STEPS = (0.25, 0.5, 1.0, 2.0)
# The second series colour; theme.css sets it for each skin
SERIES2 = "var(--series2, #3f8fe8)"


def _day_number(raw: object) -> Optional[int]:
    try:
        return date.fromisoformat(str(raw)[:10]).toordinal()
    except ValueError:
        return None


def _nice_top(value: float, steps: Sequence[float]) -> Tuple[float, float]:
    """(top, step): the lowest multiple of a round step at or above `value`, with at most 6 gridlines."""
    value = max(float(value), 1e-9)
    step = next((s for s in steps if value <= s * 5), steps[-1] * math.ceil(value / (steps[-1] * 5)))
    return math.ceil(value / step - 1e-9) * step, step


def _segments(points: Sequence[Optional[Tuple[float, float]]]) -> List[List[Tuple[float, float]]]:
    """The runs of consecutive points: a missing value breaks the line instead of joining across it."""
    runs: List[List[Tuple[float, float]]] = [[]]
    for point in points:
        if point is None:
            runs.append([])
        else:
            runs[-1].append(point)
    return [run for run in runs if len(run) > 1]


def _legend_row(items: Sequence[Tuple[str, str, str, str]], x: float, y: float) -> str:
    """One row of (kind, label, stroke, dash): a line or marker sample, then the label in the text colour."""
    parts: List[str] = []
    for kind, label, stroke, dash in items:
        if kind == "marker":
            parts.append(f'<circle cx="{x + 8:.1f}" cy="{y - 4:.1f}" r="4" fill="var(--panel)" '
                         f'stroke="{stroke}" stroke-width="1.5"/>')
        else:
            dashes = f' stroke-dasharray="{dash}"' if dash else ""
            parts.append(f'<line x1="{x:.1f}" y1="{y - 4:.1f}" x2="{x + 16:.1f}" y2="{y - 4:.1f}" stroke="{stroke}" '
                         f'stroke-width="2"{dashes}/>')
        parts.append(f'<text x="{x + 22:.1f}" y="{y:.1f}" fill="var(--text)" font-size="11">'
                     f"{html.escape(label)}</text>")
        x += 22 + len(label) * 6.7 + 16
    return "".join(parts)


def _panel_grid(top: float, bottom: float, left: float, right: float, value_top: float, step: float,
                suffix: str) -> str:
    parts: List[str] = []
    value = 0.0
    while value <= value_top + 1e-9:
        y = bottom - value / value_top * (bottom - top)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="var(--line)" '
                     f'stroke-dasharray="3 3" stroke-width="1"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="var(--muted)" '
                     f'font-size="11">{value:g}{suffix}</text>')
        value += step
    return "".join(parts)


def vol_target_svg(block: Dict[str, Any], width: int = 760, height: int = 456) -> str:
    """
    A result's vol_target block as two panels on one date axis (never two scales on one
    panel): above, the target, the realized volatility of the last 3 months with and
    without targeting, and the volatility estimated at each rebalance; below, the exposure
    each rebalance set, held until the next, with the leverage cap and 1.0x marked.
    The series differ by dash as well as colour, and the tables below the chart hold the
    same numbers.
    """
    months = [_day_number(d) for d in block.get("monthly_dates") or []]
    rebalances = [_day_number(d) for d in block.get("rebalance_dates") or []]
    if not months or not rebalances or None in months or None in rebalances:
        return (
            '<svg class="svg-chart" viewBox="0 0 760 80">'
            '<text x="16" y="42" fill="var(--muted)">No volatility targeting series available.</text>'
            "</svg>"
        )
    first, last = min(months[0], rebalances[0]), max(months[-1], rebalances[-1])
    pad_l, pad_r = 58, 18
    plot_w = width - pad_l - pad_r

    def x_of(day: int) -> float:
        return pad_l + (day - first) / max(1, last - first) * plot_w

    def percent(values: Any) -> List[Optional[float]]:
        return [None if v is None else float(v) * 100.0 for v in values or []]

    target, cap = float(block["target_pct"]), float(block["max_leverage"])
    with_target = percent(block.get("realized_vol_3m"))
    without = percent(block.get("unscaled_realized_vol_3m"))
    estimates = percent(block.get("est_vol"))
    exposure = [float(k) for k in block.get("exposure") or []]

    # Panel 1: volatility
    top1, bottom1 = 48.0, 250.0
    shown = [v for v in with_target + without + estimates if v is not None]
    vol_top, vol_step = _nice_top(max([target] + shown) * 1.05, VOL_STEPS)

    def y_vol(value: float) -> float:
        return bottom1 - value / vol_top * (bottom1 - top1)

    parts: List[str] = [
        f'<text x="{pad_l}" y="16" fill="var(--text)" font-size="12" font-weight="600">'
        "Volatility (annualized, last 3 months)</text>",
        _legend_row([("line", f"Target ({target:g}%)", "var(--muted)", "6 4"),
                     ("line", "With targeting", "var(--accent)", ""),
                     ("line", "Without targeting", SERIES2, "2 3"),
                     ("marker", "Estimated at rebalance", "var(--muted)", "")], pad_l, 36),
        _panel_grid(top1, bottom1, pad_l, width - pad_r, vol_top, vol_step, "%"),
        f'<line x1="{pad_l}" y1="{y_vol(target):.1f}" x2="{width - pad_r}" y2="{y_vol(target):.1f}" '
        f'stroke="var(--muted)" stroke-width="2" stroke-dasharray="6 4"/>',
    ]
    for values, stroke, dash in ((without, SERIES2, ' stroke-dasharray="2 3"'), (with_target, "var(--accent)", "")):
        points = [None if v is None else (x_of(day), y_vol(v)) for day, v in zip(months, values)]
        for run in _segments(points):
            parts.append(f'<polyline fill="none" stroke="{stroke}" stroke-width="2"{dash} '
                         f'points="{_polyline(run)}"/>')
    radius = 4 if len(rebalances) <= 80 else 3
    for label, day, value in zip(block.get("rebalance_dates") or [], rebalances, estimates):
        if value is not None:
            parts.append(f'<circle cx="{x_of(day):.1f}" cy="{y_vol(value):.1f}" r="{radius}" fill="var(--panel)" '
                         f'stroke="var(--muted)" stroke-width="1.5">'
                         f"<title>{html.escape(str(label))}: estimated {value:.1f}%</title></circle>")

    # Panel 2: exposure, held from each rebalance to the next
    top2, bottom2 = 316.0, 426.0
    exp_top, exp_step = _nice_top(max([cap, 1.0] + exposure) * 1.05, EXPOSURE_STEPS)

    def y_exp(value: float) -> float:
        return bottom2 - value / exp_top * (bottom2 - top2)

    references = [("line", "Exposure", "var(--accent)", "")]
    if cap != 1.0:              # a 1.0x cap is the fully invested line
        references.append(("line", f"Cap ({cap:.1f}x)", "var(--muted)", "2 3"))
    references.append(("line", "Fully invested (1.0x)", "var(--muted)", "6 4"))
    parts += [
        f'<text x="{pad_l}" y="284" fill="var(--text)" font-size="12" font-weight="600">'
        "Exposure (share of value in stocks)</text>",
        _legend_row(references, pad_l, 304),
        _panel_grid(top2, bottom2, pad_l, width - pad_r, exp_top, exp_step, "x"),
    ]
    for kind, _, stroke, dash in references[1:]:
        level = 1.0 if dash == "6 4" else cap
        parts.append(f'<line x1="{pad_l}" y1="{y_exp(level):.1f}" x2="{width - pad_r}" y2="{y_exp(level):.1f}" '
                     f'stroke="{stroke}" stroke-width="1.5" stroke-dasharray="{dash}"/>')
    if exposure:
        steps = [f"M{x_of(rebalances[0]):.1f},{y_exp(exposure[0]):.1f}"]
        for day, value in zip(rebalances[1:], exposure[1:]):
            steps.append(f"H{x_of(day):.1f}V{y_exp(value):.1f}")
        steps.append(f"H{x_of(last):.1f}")
        parts.append(f'<path fill="none" stroke="var(--accent)" stroke-width="2" d="{"".join(steps)}"/>')

    # One date axis for both panels: a label at the start of each year, thinned to at most 8
    years = list(range(date.fromordinal(first).year + 1, date.fromordinal(last).year + 1))
    ticks = [(date(year, 1, 1).toordinal(), str(year)) for year in years]
    if not ticks or x_of(ticks[0][0]) - x_of(first) > 60:       # room for the first year at the left edge
        ticks.insert(0, (first, str(date.fromordinal(first).year)))
    for day, label in ticks[::max(1, math.ceil(len(ticks) / 8))]:
        parts.append(f'<text x="{x_of(day):.1f}" y="{height - 10}" text-anchor="middle" fill="var(--muted)" '
                     f'font-size="11">{label}</text>')
    return (
        f'<svg class="svg-chart" viewBox="0 0 {width} {height}" role="img" aria-label="Volatility targeting: '
        f'realized volatility against the {target:g}% target, and the exposure set at each rebalance">'
        f"{''.join(parts)}</svg>"
    )
