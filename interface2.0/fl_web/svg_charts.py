"""
Pure Python server-side SVG chart generators for Interface 2.0.
Zero client-side chart libraries; all colors reference CSS variables so charts
adapt automatically to both Terminal and Modern skins.
"""

import html
import math
from typing import Dict, List, Optional, Sequence, Tuple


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
