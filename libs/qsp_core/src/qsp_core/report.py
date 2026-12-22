"""Tearsheet, KPI JSON and run manifest.

The tearsheet is one self-contained HTML document: inline CSS and inline SVG, no script, no external resource.
It can be archived next to a run, attached to an investment memo or printed, and served under a strict
``Content-Security-Policy`` (``default-src 'none'; style-src 'unsafe-inline'``).

Every number in it comes from :mod:`qsp_core.metrics` and :mod:`qsp_core.validation`; the report only lays them
out. Text from module manifests is escaped.
"""

from __future__ import annotations

import html
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from . import __version__, stats

# palette: strategy = its manifest colour, benchmark = neutral ink; diverging pair for the monthly table
INK = "#1f2328"
MUTED = "#59636e"
GRID = "#d8dee4"
BENCH = "#8c959f"
POS = "#1f6feb"
NEG = "#cf222e"
STATUS = {"green": ("#1a7f37", "✓"), "yellow": ("#9a6700", "!"), "red": ("#cf222e", "✕"), "grey": ("#6e7781", "–")}
CRITERIA_LABELS = {
    "psr": "PSR (Sharpe > 0)",
    "dsr": "Deflated Sharpe",
    "oos_is_sharpe": "OOS / IS Sharpe",
    "breakeven_ratio": "Break-even / assumed cost",
    "pbo": "PBO (CSCV)",
    "mdd_vs_benchmark": "Max drawdown vs benchmark",
}
DECISIONS = {
    "fund": "Fund: every criterion is green.",
    "watch": "Watch: no criterion is red, but not all are green.",
    "reject": "Reject: at least one criterion is red.",
    "insufficient_data": "Insufficient data for a decision.",
}


def esc(v: Any) -> str:
    return html.escape(str(v), quote=True)


def fmt(v: Any, kind: str = "num", digits: int = 2) -> str:
    """Formats a KPI for display; non-finite values become an en dash."""
    if v is None:
        return "–"
    if isinstance(v, str):
        return esc(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return esc(v)
    if math.isinf(f):
        return "∞" if f > 0 else "−∞"
    if not math.isfinite(f):
        return "–"
    if kind == "pct":
        return f"{f * 100:.{digits}f} %".replace("-", "−")
    if kind == "int":
        return f"{round(f):,}".replace(",", " ")
    if kind == "money":
        for unit, div in (("bn", 1e9), ("m", 1e6), ("k", 1e3)):
            if abs(f) >= div:
                return f"${f / div:.{0 if f / div >= 100 else 1}f} {unit}"
        return f"${f:.0f}"
    return f"{f:.{digits}f}".replace("-", "−")


# --------------------------------------------------------------------------------------------------
# SVG primitives
# --------------------------------------------------------------------------------------------------


class Frame:
    """A plot area with linear (or log) scales; maps data to SVG coordinates."""

    def __init__(self, w: int, h: int, x0: float, x1: float, y0: float, y1: float, pad=(46, 12, 24, 10), logy=False):
        self.w, self.h = w, h
        self.left, self.right, self.bottom, self.top = pad
        self.logy = logy
        if logy:
            y0, y1 = math.log(max(y0, 1e-9)), math.log(max(y1, 1e-9))
        if x1 == x0:
            x1 = x0 + 1
        if y1 == y0:
            y0, y1 = y0 - 1, y1 + 1
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1

    def x(self, v: float) -> float:
        return self.left + (v - self.x0) / (self.x1 - self.x0) * (self.w - self.left - self.right)

    def y(self, v: float) -> float:
        if self.logy:
            v = math.log(max(v, 1e-9))
        return self.top + (1 - (v - self.y0) / (self.y1 - self.y0)) * (self.h - self.top - self.bottom)


def _path(fr: Frame, xs: Sequence[float], ys: Sequence[float] | np.ndarray) -> str:
    pts = [(fr.x(a), fr.y(b)) for a, b in zip(xs, ys, strict=True) if math.isfinite(b)]
    return "M" + "L".join(f"{a:.1f},{b:.1f}" for a, b in pts) if pts else ""


def _svg(w: int, h: int, body: str, label: str) -> str:
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{esc(label)}" '
        f'xmlns="http://www.w3.org/2000/svg" font-family="inherit" font-size="11">{body}</svg>'
    )


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return [lo]
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    start = math.ceil(lo / step) * step
    return [start + i * step for i in range(int((hi - start) / step) + 1)]


def _y_axis(fr: Frame, ticks: Sequence[float], kind: str = "num") -> str:
    out = []
    for t in ticks:
        y = fr.y(t)
        out.append(f'<line x1="{fr.left}" x2="{fr.w - fr.right}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
        label = fmt(t, kind, 0 if kind == "pct" else 2) if kind != "x" else f"{t:g}"
        out.append(f'<text x="{fr.left - 6}" y="{y + 3.5:.1f}" text-anchor="end" fill="{MUTED}">{label}</text>')
    return "".join(out)


def _log_ticks(lo: float, hi: float, max_ticks: int = 6) -> list[float]:
    """Generate clean 1-2-5 decade ticks for log-scale equity curves, always preserving 1.0 when in range."""
    lo_c = max(lo, 1e-3)
    hi_c = max(hi, lo_c * 1.001)
    e_min = math.floor(math.log10(lo_c))
    e_max = math.ceil(math.log10(hi_c))
    cands: list[float] = []
    for e in range(e_min, e_max + 1):
        for m in (1.0, 2.0, 5.0):
            v = round(m * (10.0**e), 6)
            if lo_c * 0.999 <= v <= hi_c * 1.001:
                cands.append(v)
    if lo_c <= 1.0 <= hi_c and 1.0 not in cands:
        cands.append(1.0)
    cands = sorted(set(cands))
    if len(cands) <= max_ticks:
        return cands or [lo_c, hi_c]
    # Subsample evenly in log space while keeping 1.0 anchored when in range.
    picked = [cands[0], cands[-1]]
    if lo_c <= 1.0 <= hi_c:
        picked.append(1.0)
    step = max(1, (len(cands) - 1) // max(1, max_ticks - 1))
    for i in range(0, len(cands), step):
        picked.append(cands[i])
    picked = sorted(set(picked))
    if len(picked) > max_ticks:
        # Greedily keep widest log-spaced ticks while protecting 1.0
        keep = [1.0] if (lo_c <= 1.0 <= hi_c and 1.0 in picked) else []
        if picked[0] not in keep:
            keep.append(picked[0])
        if picked[-1] not in keep:
            keep.append(picked[-1])
        while len(keep) < max_ticks:
            best = max(
                (v for v in picked if v not in keep),
                key=lambda v: min(abs(math.log10(v) - math.log10(k)) for k in keep),
                default=None,
            )
            if best is None:
                break
            keep.append(best)
        picked = sorted(keep)
    return picked


def _time_axis(fr: Frame, idx: pd.DatetimeIndex) -> str:
    if len(idx) < 2:
        return ""
    span_days = max(0.0, (idx[-1] - idx[0]).total_seconds() / 86400.0)
    if span_days > 365 * 9:
        cands = list(pd.date_range(idx[0].normalize(), idx[-1], freq="2YS"))
        fmt_lbl = lambda d: str(d.year)  # noqa: E731
    elif span_days > 365 * 2.5:
        cands = list(pd.date_range(idx[0].normalize(), idx[-1], freq="YS"))
        fmt_lbl = lambda d: str(d.year)  # noqa: E731
    elif span_days > 240:
        cands = list(pd.date_range(idx[0].normalize(), idx[-1], freq="QS"))
        fmt_lbl = lambda d: str(d.year) if d.month == 1 else f"Q{(d.month - 1) // 3 + 1}"  # noqa: E731
    elif span_days > 60:
        cands = list(pd.date_range(idx[0].normalize(), idx[-1], freq="MS"))
        fmt_lbl = lambda d: d.strftime("%Y-%m")  # noqa: E731
    else:
        t0, t1 = idx[0].timestamp(), idx[-1].timestamp()
        cands = [pd.Timestamp(t0 + (t1 - t0) * i / 5, unit="s", tz=idx.tz) for i in range(6)]
        fmt_lbl = lambda d: d.strftime("%m-%d")  # noqa: E731
    out = []
    last_x = -1e9
    for i, d in enumerate(cands):
        x = fr.x(d.timestamp())
        if x < fr.left + 16 or x > fr.w - fr.right - 16 or x - last_x < 54.0:
            continue
        last_x = x
        label = d.strftime("%Y-%m-%d") if (span_days <= 60 and i == 0) else fmt_lbl(d)
        out.append(f'<text x="{x:.1f}" y="{fr.h - 6}" text-anchor="middle" fill="{MUTED}">{label}</text>')
        out.append(
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{fr.top}" y2="{fr.h - fr.bottom}" stroke="{GRID}" '
            'stroke-dasharray="2 3"/>'
        )
    return "".join(out)


def _right_pad_for(series: list[tuple[str, np.ndarray, str]]) -> int:
    max_chars = max((len(name) for name, _, _ in series), default=10)
    return max(116, min(192, int(max_chars * 6.8 + 20)))


def line_chart(
    idx: pd.DatetimeIndex,
    series: list[tuple[str, np.ndarray, str]],
    label: str,
    logy: bool = False,
    kind="num",
    w: int = 780,
    h: int = 240,
    right_pad: int | None = None,
) -> str:
    xs = [t.timestamp() for t in idx]
    vals = np.concatenate([s[1][np.isfinite(s[1])] for s in series]) if series else np.array([1.0])
    lo, hi = float(vals.min()), float(vals.max())
    rp = _right_pad_for(series) if right_pad is None else right_pad
    fr = Frame(w, h, xs[0], xs[-1], lo, hi, pad=(52, rp, 24, 10), logy=logy)
    if logy:
        raw_ticks = _log_ticks(lo, hi)
        ticks: list[float] = []
        last_y = -1e9
        for t in sorted(raw_ticks, reverse=True):
            yy = fr.y(t)
            if abs(yy - last_y) >= 22.0 or t == 1.0:
                if ticks and abs(yy - last_y) < 16.0 and t == 1.0:
                    ticks.pop()
                ticks.append(t)
                last_y = yy
        ticks = sorted(ticks)
    else:
        ticks = _nice_ticks(lo, hi)
    body = [_y_axis(fr, ticks, kind), _time_axis(fr, idx)]
    if logy and lo < 1.0 < hi:
        y1 = fr.y(1.0)
        body.append(
            f'<line x1="{fr.left}" x2="{fr.w - fr.right}" y1="{y1:.1f}" y2="{y1:.1f}" '
            f'stroke="{BENCH}" stroke-dasharray="4 3" stroke-opacity="0.6"/>'
        )
    end_labels: list[tuple[float, str, str]] = []
    for name, ys, color in series:
        body.append(
            f'<path d="{_path(fr, xs, ys)}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>'
        )
        last = ys[np.isfinite(ys)]
        if last.size:
            end_labels.append((fr.y(float(last[-1])), name, color))
    # Vertically de-collide right-edge direct labels and attach anchor dots + leader ticks.
    end_labels.sort(key=lambda item: item[0])
    min_gap = 13.0
    placed_y: list[float] = []
    lo_y = fr.top + 8.0
    hi_y = fr.h - fr.bottom - 3.0
    for y_raw, _name, _color in end_labels:
        y_p = max(lo_y, min(hi_y, y_raw))
        if placed_y and y_p - placed_y[-1] < min_gap:
            y_p = placed_y[-1] + min_gap
        placed_y.append(y_p)
    if placed_y and placed_y[-1] > hi_y:
        shift = placed_y[-1] - hi_y
        placed_y = [max(lo_y, yp - shift) for yp in placed_y]
    for (y_raw, name, color), y_p in zip(end_labels, placed_y, strict=True):
        xr = fr.w - fr.right
        body.append(f'<circle cx="{xr}" cy="{y_raw:.1f}" r="2.8" fill="{color}"/>')
        if abs(y_p - y_raw) > 2.0:
            body.append(
                f'<line x1="{xr + 2}" y1="{y_raw:.1f}" x2="{xr + 5}" y2="{y_p:.1f}" '
                f'stroke="{color}" stroke-opacity="0.65" stroke-width="1"/>'
            )
        body.append(f'<text x="{xr + 7}" y="{y_p + 3.5:.1f}" fill="{INK}">{esc(name)}</text>')
    return _svg(w, h, "".join(body), label)


def area_chart(
    idx: pd.DatetimeIndex,
    ys: np.ndarray,
    label: str,
    color: str = NEG,
    w: int = 780,
    h: int = 150,
    right_pad: int | None = None,
) -> str:
    xs = [t.timestamp() for t in idx]
    lo = float(np.nanmin(ys)) if ys.size else -1.0
    lo_bound = -1.0 if lo <= -0.82 else min(lo, -0.01)
    rp = 116 if right_pad is None else right_pad
    fr = Frame(w, h, xs[0], xs[-1], lo_bound, 0.0, pad=(52, rp, 24, 10))
    line = _path(fr, xs, ys)
    area = f"{line}L{fr.x(xs[-1]):.1f},{fr.y(0):.1f}L{fr.x(xs[0]):.1f},{fr.y(0):.1f}Z" if line else ""
    dd_ticks = _nice_ticks(lo_bound, 0.0, 4)
    if lo_bound == -1.0 and -1.0 not in dd_ticks:
        dd_ticks = [-1.0, *dd_ticks]
    body = [
        _y_axis(fr, dd_ticks, "pct"),
        _time_axis(fr, idx),
        f'<path d="{area}" fill="{color}" fill-opacity=".18" stroke="{color}" stroke-width="1.5"/>',
    ]
    return _svg(w, h, "".join(body), label)


def bar_pairs(labels: list[str], a: list[float], b: list[float], names=("IS", "OOS"), w=760, h=200, label="") -> str:
    n = len(labels)
    if not n:
        return ""
    vals = [v for v in a + b if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)] or [0.0]
    lo, hi = min(min(vals), 0.0), max(max(vals), 0.0)
    fr = Frame(w, h, 0, n, lo, hi, pad=(52, 12, 34, 22))
    slot = (fr.w - fr.left - fr.right) / n
    bw = max(min(slot * 0.36, 18), 2)
    body = [_y_axis(fr, _nice_ticks(lo, hi, 4))]
    for i, (x_lab, va, vb) in enumerate(zip(labels, a, b, strict=True)):
        cx = fr.left + slot * (i + 0.5)
        for j, (v, color) in enumerate(((va, BENCH), (vb, POS))):
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
                continue
            x = cx - bw - 1 + j * (bw + 2)
            y0, y1 = sorted((fr.y(0), fr.y(v)))
            body.append(
                f'<rect x="{x:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{max(y1 - y0, 1):.1f}" rx="2" '
                f'fill="{color}"><title>{esc(x_lab)} {names[j]}: {fmt(v)}</title></rect>'
            )
        if n <= 16 or i % max(n // 12, 1) == 0:
            body.append(f'<text x="{cx:.1f}" y="{fr.h - 18}" text-anchor="middle" fill="{MUTED}">{esc(x_lab)}</text>')
    legend = (
        f'<rect x="{fr.left}" y="4" width="10" height="10" rx="2" fill="{BENCH}"/>'
        f'<text x="{fr.left + 14}" y="13" fill="{INK}">{names[0]} Sharpe of the chosen configuration</text>'
        f'<rect x="{fr.left + 250}" y="4" width="10" height="10" rx="2" fill="{POS}"/>'
        f'<text x="{fr.left + 264}" y="13" fill="{INK}">{names[1]} Sharpe</text>'
    )
    return _svg(w, h, legend + "".join(body), label)


def histogram(counts: list[int], edges: list[float], label: str, w=360, h=180, mark: float = 0.0) -> str:
    if not counts:
        return ""
    fr = Frame(w, h, edges[0], edges[-1], 0, max(counts) or 1, pad=(48, 10, 30, 10))
    body = [_y_axis(fr, [t for t in _nice_ticks(0, max(counts) or 1, 3) if t == int(t)], "x")]
    for c, a, b in zip(counts, edges[:-1], edges[1:], strict=True):
        x0, x1 = fr.x(a), fr.x(b)
        color = NEG if b <= mark else POS
        body.append(
            f'<rect x="{x0 + 1:.1f}" y="{fr.y(c):.1f}" width="{max(x1 - x0 - 2, 1):.1f}" '
            f'height="{fr.y(0) - fr.y(c):.1f}" rx="2" fill="{color}" fill-opacity=".8"/>'
        )
    if edges[0] <= mark <= edges[-1]:
        x = fr.x(mark)
        body.append(
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{fr.top}" y2="{fr.h - fr.bottom}" stroke="{INK}" '
            'stroke-dasharray="3 3"/>'
        )
    body.append(
        f'<text x="{fr.left}" y="{fr.h - 8}" fill="{MUTED}">{fmt(edges[0])}</text>'
        f'<text x="{fr.w - fr.right}" y="{fr.h - 8}" text-anchor="end" fill="{MUTED}">{fmt(edges[-1])}</text>'
        f'<text x="{(fr.left + fr.w) / 2:.0f}" y="{fr.h - 8}" text-anchor="middle" fill="{MUTED}">'
        "logit of the OOS rank (≤ 0: overfit)</text>"
    )
    return _svg(w, h, "".join(body), label)


def capacity_chart(points: list[dict[str, float]], label: str, color: str, w=360, h=180) -> str:
    pts = [(math.log10(p["aum"]), p["sharpe"]) for p in points if p["aum"] > 0 and math.isfinite(p["sharpe"])]
    if len(pts) < 2:
        return ""
    top = max(y for _, y in pts)
    # stop one point after the curve falls below -top: beyond that the AUM is absurd and the scale is lost
    cut = next((i for i, (_, y) in enumerate(pts) if y < -abs(top)), len(pts) - 1)
    pts = pts[: max(cut + 1, 2)]
    xs, ys = zip(*pts, strict=True)
    lo, hi = min(min(ys), 0.0), max(max(ys), 0.0)
    fr = Frame(w, h, xs[0], xs[-1], lo, hi, pad=(40, 26, 30, 10))
    body = [
        _y_axis(fr, _nice_ticks(lo, hi, 4)),
        f'<path d="{_path(fr, list(xs), list(ys))}" fill="none" stroke="{color}" stroke-width="2"/>',
    ]
    for e in range(math.ceil(xs[0]), math.floor(xs[-1]) + 1, 2):
        body.append(
            f'<text x="{fr.x(e):.1f}" y="{fr.h - 8}" text-anchor="middle" fill="{MUTED}">{fmt(10.0**e, "money")}</text>'
        )
    return _svg(w, h, "".join(body), label)


# --------------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------------


def monthly_table(idx: pd.DatetimeIndex, r: np.ndarray) -> str:
    s = pd.Series(r, index=idx).dropna()
    if s.empty:
        return ""
    m = (1 + s).groupby([s.index.year, s.index.month]).prod() - 1
    years = sorted({y for y, _ in m.index})
    cap = max(float(np.nanpercentile(np.abs(m.to_numpy()), 95)), 1e-6)
    rows = []
    for y in years:
        cells = []
        for mo in range(1, 13):
            v = m.get((y, mo))
            if v is None or not math.isfinite(v):
                cells.append("<td></td>")
                continue
            a = min(abs(v) / cap, 1.0) * 0.55
            color = POS if v >= 0 else NEG
            cells.append(f'<td style="background:{color}{int(a * 255):02x}">{fmt(v, "pct", 1)}</td>')
        year_r = float((1 + s[s.index.year == y]).prod() - 1)
        rows.append(f"<tr><th>{y}</th>{''.join(cells)}<td class=b>{fmt(year_r, 'pct', 1)}</td></tr>")
    head = "".join(
        f"<th>{m}</th>" for m in ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    )
    return f'<table class="monthly"><tr><th></th>{head}<th>Year</th></tr>{"".join(rows)}</table>'


def kv_table(rows: list[tuple[str, str]]) -> str:
    return "<table class=kv>" + "".join(f"<tr><th>{esc(k)}</th><td>{v}</td></tr>" for k, v in rows) + "</table>"


def criteria_table(criteria: dict[str, str], values: dict[str, Any]) -> str:
    rows = []
    for key, lab in CRITERIA_LABELS.items():
        state = criteria.get(key, "grey")
        color, icon = STATUS[state]
        v = values.get(key)
        rows.append(
            f'<tr><th>{lab}</th><td>{fmt(v)}</td><td><span class="pill" style="color:{color};'
            f'border-color:{color}">{icon} {state if state != "grey" else "n/a"}</span></td></tr>'
        )
    return "<table class=kv><tr><th>Criterion</th><th>Value</th><th>Light</th></tr>" + "".join(rows) + "</table>"


# --------------------------------------------------------------------------------------------------
# Document
# --------------------------------------------------------------------------------------------------

CSS = f"""
:root{{color-scheme:light}}
body{{margin:0;font:13px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:{INK};background:#fff}}
main{{max-width:820px;margin:0 auto;padding:28px 24px 48px}}
h1{{font-size:22px;margin:0 0 2px}} h2{{font-size:15px;margin:28px 0 8px;border-bottom:1px solid {GRID};
padding-bottom:4px}}
.sub{{color:{MUTED};margin:0 0 14px}} .grid2{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
.tiles{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:14px 0}}
.tile{{border:1px solid {GRID};border-radius:8px;padding:8px 10px}} .tile b{{display:block;font-size:18px}}
.tile span{{color:{MUTED};font-size:11px}}
table{{border-collapse:collapse;width:100%}} th,td{{padding:3px 6px;text-align:right;
font-variant-numeric:tabular-nums}}
table.kv th{{text-align:left;font-weight:500;color:{MUTED}}} table.kv tr+tr{{border-top:1px solid #eef1f4}}
table.monthly td,table.monthly th{{font-size:11px;padding:2px 4px}} td.b{{font-weight:600}}
.pill{{border:1px solid;border-radius:10px;padding:0 7px;font-size:11px;white-space:nowrap}}
.decision{{border-left:4px solid;padding:8px 12px;margin:10px 0;background:#f6f8fa}}
.note{{color:{MUTED};font-size:11px}} code{{font-size:11px}}
table.records .t{{text-align:left}} table.records tr+tr{{border-top:1px solid #eef1f4}}
table.records th{{font-weight:500;color:{MUTED}}} table.kv tr:first-child th+th{{text-align:right}}
@media print{{main{{padding:0}} h2{{break-after:avoid}} svg{{break-inside:avoid}}}}
"""


def tearsheet_html(doc: dict[str, Any]) -> str:
    """Render the tearsheet from a report document (see :func:`build_report`)."""
    idx = pd.DatetimeIndex(doc["series"]["t"])
    net = np.asarray(doc["series"]["net"], float)
    bench = doc["series"].get("benchmark")
    color = doc.get("color") or POS
    k = doc["kpis"]
    perf, risk, rob = k["performance"], k["risk"], k["robustness"]
    impl = k.get("implementability", {})
    rel = k.get("relative", {})
    v = doc["verdict"]
    unit = {"1h": "hours", "1d": "days", "1w": "weeks", "1mo": "months"}.get(doc["period"]["bucket"], "periods")
    dec_color = STATUS[{"fund": "green", "watch": "yellow", "reject": "red"}.get(v["decision"], "grey")][0]

    eq = stats.equity_curve(net)
    series = [(doc["label"], eq, color)]
    if bench is not None:
        series.append(("Benchmark", stats.equity_curve(np.asarray(bench, float)), BENCH))
    shared_rp = _right_pad_for(series)
    parts = [
        f"<h1>{esc(doc['label'])}</h1>",
        f"<p class=sub><code>{esc(doc['module_id'])}</code> · {esc(doc['period']['start'][:10])} → "
        f"{esc(doc['period']['end'][:10])} · {fmt(doc['period']['n'], 'int')} {esc(doc['period']['bucket'])} "
        f"periods · costs {fmt(doc['cost_bps'], digits=1)} bps per unit turnover · "
        f"data {esc(doc['provenance'].get('data_origin', doc['provenance'].get('data_mode')))} · "
        f"{esc(doc.get('calendar', 'own'))} calendar</p>",
        f'<div class=decision style="border-color:{dec_color}"><b>{esc(DECISIONS[v["decision"]])}</b> '
        f"Headline: Deflated Sharpe {fmt(rob['dsr'])} with N = {rob['n_trials']} trials.</div>",
        "<div class=tiles>"
        + "".join(
            f"<div class=tile><b>{val}</b><span>{lab}</span></div>"
            for lab, val in (
                ("Sharpe (excess)", fmt(perf["sharpe"])),
                ("CAGR", fmt(perf["cagr"], "pct", 1)),
                ("Max drawdown", fmt(perf["max_drawdown"], "pct", 1)),
                ("PBO", fmt(doc.get("pbo", {}).get("pbo"))),
                ("Break-even", f"{fmt(impl.get('breakeven_cost_bps'), digits=1)} bps"),
            )
        )
        + "</div>",
        "<h2>Equity (log scale) and drawdown</h2>",
        line_chart(idx, series, "equity curve", logy=True, right_pad=shared_rp),
        area_chart(idx, stats.drawdown(net), "underwater curve", right_pad=shared_rp),
        "<h2>Investment-committee criteria</h2>",
        criteria_table(v["criteria"], doc["criteria_values"]),
        "<h2>Scorecard</h2><div class=grid2>",
        kv_table(
            [
                ("CAGR", fmt(perf["cagr"], "pct")),
                ("Annualised volatility", fmt(perf["ann_vol"], "pct")),
                ("Sharpe (excess)", fmt(perf["sharpe"])),
                ("Sortino", fmt(perf["sortino"])),
                ("Calmar", fmt(perf["calmar"])),
                ("Max drawdown", fmt(perf["max_drawdown"], "pct")),
                ("Longest drawdown", f"{fmt(perf['longest_drawdown_periods'], 'int')} {unit}"),
                ("Hit rate", fmt(perf["hit_rate"], "pct", 1)),
                ("VaR / CVaR 95 %", f"{fmt(risk['var_95'], 'pct')} / {fmt(risk['cvar_95'], 'pct')}"),
                ("VaR / CVaR 99 %", f"{fmt(risk['var_99'], 'pct')} / {fmt(risk['cvar_99'], 'pct')}"),
                ("Skew / kurtosis", f"{fmt(risk['skew'])} / {fmt(risk['kurtosis'])}"),
                ("Tail ratio", fmt(risk["tail_ratio"])),
                ("Downside deviation", fmt(risk["downside_deviation"], "pct")),
            ]
        ),
        kv_table(
            [
                ("PSR", fmt(rob["psr"], digits=3)),
                ("Deflated Sharpe", fmt(rob["dsr"], digits=3)),
                ("Trials N / var(SR)", f"{rob['n_trials']} / {fmt(rob.get('var_sr_trials'), digits=5)}"),
                ("Sharpe t-value", fmt(rob["sharpe_t"])),
                (
                    "Sharpe 95 % CI (stationary bootstrap)",
                    f"[{fmt(rob['sharpe_ci95']['lo'])}, {fmt(rob['sharpe_ci95']['hi'])}]",
                ),
                ("Sharpe s.e. (Lo, autocorrelation)", fmt(rob["sharpe_se_lo"])),
                ("OOS / IS Sharpe (walk-forward)", fmt(doc.get("walk_forward", {}).get("oos_is_sharpe"))),
                (
                    "PBO / P(OOS loss)",
                    f"{fmt(doc.get('pbo', {}).get('pbo'))} / {fmt(doc.get('pbo', {}).get('prob_oos_loss'))}",
                ),
                ("Annual turnover", f"{fmt(impl.get('ann_turnover'), digits=1)}×"),
                ("Holding period", f"{fmt(impl.get('holding_period_bars'), digits=1)} {unit}"),
                ("Cost drag p.a.", fmt(impl.get("cost_drag_ann"), "pct")),
                (
                    "Avg gross / net exposure",
                    f"{fmt(impl.get('avg_gross_exposure'))} / {fmt(impl.get('avg_net_exposure'))}",
                ),
                ("Capacity (Sharpe halves)", capacity_text(doc.get("capacity") or {})),
            ]
        ),
        "</div>",
    ]
    if rel:
        parts += [
            "<h2>Relative to the benchmark</h2>",
            kv_table(
                [
                    (
                        "Benchmark",
                        esc(
                            doc.get("benchmark_label")
                            or "the strategy's own benchmark (equal-weight universe in the demos)"
                        ),
                    ),
                    ("Alpha p.a. (Newey-West t)", f"{fmt(rel['alpha_ann'], 'pct')} ({fmt(rel['alpha_t_nw'])})"),
                    ("Beta (Newey-West t)", f"{fmt(rel['beta'])} ({fmt(rel['beta_t_nw'])})"),
                    ("Correlation / R²", f"{fmt(rel['correlation'])} / {fmt(rel['r2'])}"),
                    (
                        "Information ratio / tracking error",
                        f"{fmt(rel['information_ratio'])} / {fmt(rel['tracking_error'], 'pct')}",
                    ),
                    ("Up / down capture", f"{fmt(rel['up_capture'])} / {fmt(rel['down_capture'])}"),
                    ("Benchmark max drawdown", fmt(rel["benchmark_max_drawdown"], "pct")),
                ]
            ),
        ]
    fa = doc.get("factor_attribution") or {}
    if fa.get("coef"):
        parts += ["<h2>Factor attribution: is it only a disguised factor?</h2>", factor_table(fa)]
    diag = (doc.get("params") or {}).get("diagnostics") or {}
    if diag:
        parts += ["<h2>Model diagnostics (published by the strategy)</h2>", diagnostics_html(diag)]
    wf = doc.get("walk_forward") or {}
    if wf.get("windows"):
        w = wf["windows"]
        parts += [
            "<h2>Walk-forward: choose the best in-sample configuration, trade it out-of-sample</h2>",
            bar_pairs(
                [s["oos_from"][:7] for s in w],
                [s["is_sharpe"] for s in w],
                [s["oos_sharpe"] for s in w],
                label="walk-forward Sharpe per window",
            ),
            f"<p class=note>{len(w)} windows · IS {w[0]['is_end'] - w[0]['is_start']} / OOS "
            f"{w[0]['oos_end'] - w[0]['oos_start']} periods, purge {w[0]['oos_start'] - w[0]['is_end']} · "
            f"mean IS Sharpe {fmt(wf['is_sharpe'])} → OOS path Sharpe {fmt(wf['oos_sharpe'])} · "
            f"{wf.get('n_switches', 0)} switches of the chosen configuration.</p>",
        ]
    pbo = doc.get("pbo") or {}
    cap = doc.get("capacity") or {}
    if pbo.get("logit_hist") or cap.get("points"):
        parts.append("<h2>Overfitting and capacity</h2><div class=grid2><div>")
        if pbo.get("logit_hist"):
            parts += [
                histogram(pbo["logit_hist"]["counts"], pbo["logit_hist"]["edges"], "CSCV logit distribution"),
                f"<p class=note>CSCV over {pbo['n_configs']} configurations, {pbo['n_splits']} blocks, "
                f"{fmt(pbo['n_combinations'], 'int')} splits: PBO {fmt(pbo['pbo'])}, degradation slope "
                f"{fmt(pbo['degradation_slope'])}.</p>",
            ]
        parts.append("</div><div>")
        if cap.get("points"):
            parts += [
                capacity_chart(cap["points"], "net Sharpe against capital", color),
                "<p class=note>Net Sharpe against capital under square-root impact "
                "(Y = 1, trailing volatility and dollar volume).</p>",
            ]
        parts.append("</div></div>")
    parts += ["<h2>Monthly returns</h2>", monthly_table(idx, net)]
    scen = doc.get("cost_scenarios") or []
    if scen:
        parts += [
            "<h2>Cost scenarios</h2>",
            kv_table(
                [
                    (
                        f"{s['name']} ({fmt(s['cost_bps'], digits=1)} bps)",
                        f"Sharpe {fmt(s['sharpe'])} · CAGR {fmt(s['cagr'], 'pct', 1)}",
                    )
                    for s in scen
                ]
            ),
        ]
    prov = doc["provenance"]
    tr = doc.get("trials", {})
    parts += [
        "<h2>Provenance</h2>",
        kv_table(
            [
                (key, f"<code>{esc(prov[key])}</code>" if prov.get(key) is not None else "–")
                for key in (
                    "run_id",
                    "module_version",
                    "data_mode",
                    "data_origin",
                    "snapshot_hash",
                    "rng_seed",
                    "as_of",
                    "created_at",
                )
            ]
            + [
                ("trial ledger head", f"<code>{esc(tr.get('head', '–'))}</code>"),
                ("generated", f"{esc(doc['generated_at'])} by qsp_core {esc(__version__)}"),
            ]
        ),
        "<p class=note>Model calculations on the data shown, not investment advice. Thresholds: "
        "docs/methodology.md.</p>",
    ]
    title = f"Tearsheet · {doc['label']}"
    return (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{esc(title)}</title>'
        f'<meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS}</style></head>'
        f"<body><main>{''.join(parts)}</main></body></html>"
    )


def factor_table(fa: dict[str, Any]) -> str:
    names = [n for n in fa["coef"] if n != "alpha"]
    rows = "".join(
        f"<tr><th>{esc(n)}</th><td>{fmt(fa['coef'][n], digits=3)}</td><td>{fmt(fa['t_nw'].get(n))}</td>"
        f"<td>{'✓' if n in fa.get('significant', []) else ''}</td></tr>"
        for n in names
    )
    sig = ", ".join(fa.get("significant") or []) or "none"
    return (
        "<table class=kv><tr><th>Factor</th><th>Loading</th><th>Newey-West t</th><th>|t| &gt; 2</th></tr>"
        f"{rows}<tr><th>Alpha p.a.</th><td>{fmt(fa.get('alpha_ann'), 'pct')}</td><td>{fmt(fa.get('alpha_t'))}</td>"
        "<td></td></tr></table>"
        f"<p class=note>{esc(fa.get('model', ''))} · {esc(str(fa.get('start', ''))[:10])} → "
        f"{esc(str(fa.get('end', ''))[:10])} · n = {fmt(fa.get('n'), 'int')} · R² {fmt(fa.get('r2'))} · "
        f"significant loadings: {esc(sig)}. The alpha is what the factors leave unexplained.</p>"
    )


_PCT_KEYS = ("coverage_ratio", "ic_hit_rate")
_PCT_SUFFIXES = ("_cagr", "_share", "_spread_annual")


def _pct_key(key: str) -> bool:
    """Diagnostics keys shown as percentages: growth rates, shares and annualised spreads."""
    return key == "cagr" or key.startswith("cagr_") or key.endswith(_PCT_SUFFIXES) or key in _PCT_KEYS


def _cell(v: Any, key: str = "") -> str:
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return fmt(v) if v is not None else "–"
    if isinstance(v, int | np.integer):
        return fmt(v, "int")
    if isinstance(v, float | np.floating):
        if key.endswith("_return"):
            return fmt(v, "pct", 2)
        return fmt(v, "pct", 1) if _pct_key(key) else fmt(v, digits=3)
    if isinstance(v, dict):
        return esc(", ".join(f"{k}: {x}" for k, x in v.items()))
    if isinstance(v, list | tuple) and len(v) <= 12 and all(not isinstance(x, dict | list) for x in v):
        return esc(", ".join(str(x) for x in v))
    return "…"


def diagnostics_html(diag: dict[str, Any]) -> str:
    """Generic rendering of a strategy's diagnostics: scalars as a key/value table, lists of records (e.g. a
    hardening waterfall) as tables. Strategy-provided text is escaped."""
    scalars = [(str(k).replace("_", " "), _cell(v, str(k))) for k, v in diag.items() if not _is_records(v)]
    out = [kv_table(scalars)] if scalars else []
    for k, v in diag.items():
        if not _is_records(v):
            continue
        cols = list(dict.fromkeys(c for row in v for c in row))
        text = {c for c in cols if any(isinstance(row.get(c), str) for row in v)}
        cols = [c for c in cols if c in text] + [c for c in cols if c not in text]  # labels first, then numbers
        cls = {c: ' class="t"' if c in text else "" for c in cols}
        head = "".join(f"<th{cls[c]}>{esc(str(c).replace('_', ' '))}</th>" for c in cols)
        body = "".join(
            "<tr>" + "".join(f"<td{cls[c]}>{_cell(row.get(c), str(c))}</td>" for c in cols) + "</tr>" for row in v[:30]
        )
        out.append(f"<p class=note><b>{esc(str(k).replace('_', ' '))}</b></p>")
        out.append(f'<table class="records"><tr>{head}</tr>{body}</table>')
    return "".join(out)


def _is_records(v: Any) -> bool:
    return isinstance(v, list) and bool(v) and all(isinstance(x, dict) for x in v)


def capacity_text(cap: dict[str, Any]) -> str:
    if not cap:
        return "–"
    value = fmt(cap.get("capacity_half_sharpe"), "money")
    if cap.get("below_grid"):
        return f"≤ {value} (below the grid)"
    if cap.get("capacity_half_sharpe") is None:
        return "beyond the grid" if (cap.get("sharpe_no_impact") or 0) > 0 else "no edge to halve"
    return value


def run_manifest(doc: dict[str, Any]) -> dict[str, Any]:
    """What a reviewer needs to reproduce the numbers: provenance, parameters, library version, ledger head."""
    return {
        "module_id": doc["module_id"],
        "provenance": doc["provenance"],
        "params": doc.get("params", {}),
        "cost_bps": doc["cost_bps"],
        "period": doc["period"],
        "trials": doc.get("trials", {}),
        "qsp_core": __version__,
        "generated_at": doc["generated_at"],
    }


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# --------------------------------------------------------------------------------------------------
# M11.8 (Gate G18, E35): Static Single-File HTML Investment Committee Dossier
# --------------------------------------------------------------------------------------------------


def _dossier_bar_svg(strategies: list[dict[str, Any]]) -> str:
    """Inline horizontal bar chart of strategy Sharpe ratios (zero scripts, zero external assets)."""
    if not strategies:
        return (
            '<svg viewBox="0 0 640 60" width="100%" xmlns="http://www.w3.org/2000/svg">'
            '<text x="12" y="34" fill="#59636e" font-size="12">'
            "No strategies available for this snapshot.</text></svg>"
        )
    w = 640
    row_h = 28
    pad_top = 18
    pad_left = 200
    pad_right = 70
    h = pad_top + len(strategies) * row_h + 24
    vals = [float(s.get("sharpe") or 0.0) for s in strategies if s.get("sharpe") is not None]
    lo = min(0.0, *(vals or [0.0])) - 0.2
    hi = max(0.5, *(vals or [0.5])) + 0.2
    span = max(hi - lo, 1e-6)
    x_map = lambda v: pad_left + (v - lo) / span * (w - pad_left - pad_right)  # noqa: E731
    x0 = x_map(0.0)
    parts = [f'<line x1="{x0:.1f}" y1="{pad_top - 4}" x2="{x0:.1f}" y2="{h - 20}" stroke="{GRID}" stroke-width="1"/>']
    for i, s in enumerate(strategies):
        y = pad_top + i * row_h
        lbl = esc(str(s.get("label") or s.get("module_id") or "?"))[:28]
        sr = s.get("sharpe")
        sr_f = float(sr) if sr is not None and math.isfinite(float(sr)) else 0.0
        bx = x_map(min(0.0, sr_f))
        bw = max(1.5, abs(x_map(sr_f) - x0))
        color = POS if sr_f >= 0 else NEG
        parts.append(
            f'<text x="{pad_left - 8}" y="{y + 15}" text-anchor="end" fill="{INK}" font-size="11">{lbl}</text>'
        )
        parts.append(f'<rect x="{bx:.1f}" y="{y + 4}" width="{bw:.1f}" height="15" rx="3" fill="{color}"/>')
        txt = f"{sr_f:+.2f}" if sr is not None else "–"
        parts.append(f'<text x="{w - pad_right + 8}" y="{y + 15}" fill="{MUTED}" font-size="11">{txt}</text>')
    return _svg(w, h, "".join(parts), "Strategy Sharpe comparison")


def dossier_html(doc: dict[str, Any]) -> str:
    """Render a self-contained static HTML Investment Committee Dossier.

    Zero ``<script>`` tags, inline CSS and inline SVG only, safe under ``CSP: default-src 'none'``.
    Strictly scoped to public ``demo_portfolio.toml`` (Privacy Invariant 13).
    """
    gen_at = esc(doc.get("generated_at") or datetime.now(UTC).isoformat())
    mode = esc(doc.get("mode") or "simulated")
    snap = esc(str(doc.get("snapshot_hash") or "–")[:12])
    as_of = esc(doc.get("as_of") or "–")
    strategies: list[dict[str, Any]] = list(doc.get("strategies") or [])
    gate: dict[str, Any] = dict(doc.get("gatekeeper") or {})
    ledger_info: dict[str, Any] = dict(doc.get("trial_ledger") or {})
    bench: dict[str, Any] = dict(doc.get("benchmarks") or {})
    portfolio: dict[str, Any] = dict(doc.get("portfolio") or {})
    pid_esc = esc(portfolio.get("portfolio_id") or "demo_main")
    led_ok = "✓ Intact" if ledger_info.get("intact", True) else "✕ Broken"
    led_n = fmt(ledger_info.get("n_trials", 0), "int")
    led_head = esc(str(ledger_info.get("head_hash") or "genesis")[:12])

    strat_rows = []
    for s in strategies:
        verdict = str(s.get("verdict") or "grey")
        col, icon = STATUS.get(verdict, STATUS["grey"])
        strat_rows.append(
            "<tr>"
            f"<td><b>{esc(s.get('label') or s.get('module_id'))}</b>"
            f"<div class='sub'>{esc(s.get('module_id'))}</div></td>"
            f"<td class='n'>{fmt(s.get('cagr'), 'pct')}</td>"
            f"<td class='n'>{fmt(s.get('ann_vol'), 'pct')}</td>"
            f"<td class='n'>{fmt(s.get('sharpe'), 'num')}</td>"
            f"<td class='n'>{fmt(s.get('max_drawdown'), 'pct')}</td>"
            f"<td class='n'>{fmt(s.get('dsr'), 'num', 3)}</td>"
            f"<td class='n'>{fmt(s.get('n_trials'), 'int')}</td>"
            f"<td style='color:{col};font-weight:600'>{icon} {esc(verdict)}</td>"
            "</tr>"
        )
    if not strat_rows:
        strat_rows.append("<tr><td colspan='8' class='sub'>No strategy evaluations available.</td></tr>")

    gate_dec = str(gate.get("decision") or "pending")
    gate_col = "#1a7f37" if gate_dec == "approved" else ("#9a6700" if gate_dec == "throttled" else "#cf222e")
    gate_checks_html = (
        "".join(
            f"<tr><td>{esc(c.get('rule'))}</td><td class='n'>{esc(c.get('value'))}</td>"
            f"<td class='n'>{esc(c.get('limit'))}</td>"
            f"<td style='color:{'#1a7f37' if c.get('ok') else '#cf222e'}'>"
            f"{'✓ pass' if c.get('ok') else '✕ breach'}</td></tr>"
            for c in (gate.get("checks") or [])
        )
        or "<tr><td colspan='4' class='sub'>Run risk-gatekeeper /v1/check to populate live check results.</td></tr>"
    )

    b_rows = (
        "".join(f"<tr><td>{esc(k)}</td><td class='n'>{esc(v)}</td></tr>" for k, v in (bench.items()))
        or "<tr><td colspan='2' class='sub'>No [MEAS] benchmark report loaded.</td></tr>"
    )

    chart_svg = _dossier_bar_svg(strategies)
    css = (
        f"body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:{INK};"
        "background:#fff;max-width:980px;margin:0 auto;padding:28px 20px;line-height:1.45}"
        "h1{font-size:22px;margin:0 0 6px}"
        f"h2{{font-size:15px;margin:22px 0 8px;border-bottom:1px solid {GRID};padding-bottom:4px}}"
        f".sub{{color:{MUTED};font-size:12px}}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin:12px 0}"
        f".kpi{{border:1px solid {GRID};border-radius:8px;padding:10px 12px}}"
        ".kpi b{font-size:16px;display:block;margin-top:2px}"
        "table{width:100%;border-collapse:collapse;font-size:12px}"
        f"th,td{{padding:6px 8px;border-bottom:1px solid {GRID};text-align:left}}"
        ".n{text-align:right;font-variant-numeric:tabular-nums}"
        f".seal{{display:inline-block;padding:3px 9px;border-radius:99px;border:1px solid {gate_col};"
        f"color:{gate_col};font-weight:600;font-size:12px}}"
        f".disc{{margin-top:24px;padding:10px 12px;background:#f6f8fa;border:1px solid {GRID};"
        f"border-radius:6px;font-size:12px;color:{MUTED}}}"
    )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'/>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'/>"
        "<title>QSP Investment Committee Dossier</title>"
        f"<style>{css}</style></head><body>"
        "<h1>QSP Investment Committee Dossier</h1>"
        f"<div class='sub'>Generated {gen_at} · Mode: <b>[{mode}]</b> · Snapshot: <code>{snap}</code> · "
        f"as_of: <code>{as_of}</code> · Portfolio: <code>{pid_esc}</code> "
        "(public demo only, Privacy Invariant 13)</div>"
        "<div class='grid'>"
        f"<div class='kpi'><span class='sub'>Risk Gatekeeper Seal</span>"
        f"<b class='seal'>{esc(gate_dec.upper())}</b></div>"
        f"<div class='kpi'><span class='sub'>Trial Ledger Integrity</span>"
        f"<b>{led_ok} · N={led_n}</b></div>"
        f"<div class='kpi'><span class='sub'>Ledger Chain Head</span><b><code>{led_head}</code></b></div>"
        f"<div class='kpi'><span class='sub'>QSP Core Version</span><b>{esc(__version__)}</b></div>"
        "</div>"
        "<h2>1. Multi-Strategy Scorecard &amp; Sharpe Profile</h2>"
        f"{chart_svg}"
        "<table><thead><tr><th>Strategy</th><th class='n'>CAGR</th><th class='n'>Ann. Vol</th><th class='n'>Sharpe</th>"
        "<th class='n'>Max DD</th><th class='n'>DSR</th><th class='n'>Trials N</th><th>Verdict</th></tr></thead>"
        f"<tbody>{''.join(strat_rows)}</tbody></table>"
        "<h2>2. Risk Gatekeeper Verification</h2>"
        "<table><thead><tr><th>Rule</th><th class='n'>Measured</th><th class='n'>Limit</th><th>Status</th></tr></thead>"
        f"<tbody>{gate_checks_html}</tbody></table>"
        "<h2>3. [MEAS] System Benchmark Summary</h2>"
        f"<table><thead><tr><th>Metric</th><th class='n'>Value</th></tr></thead><tbody>{b_rows}</tbody></table>"
        "<div class='disc'><b>Disclaimer:</b> Model calculation, not investment advice. "
        "Static self-contained HTML artifact — zero scripts, zero external resources, "
        "CSP: <code>default-src 'none'</code>. Public <code>demo_portfolio.toml</code> only "
        "(Privacy Invariant 13).</div>"
        "</body></html>"
    )
