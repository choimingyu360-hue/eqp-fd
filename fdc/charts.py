"""서버에서 그리는 작은 SVG 차트 (외부 JS 라이브러리 없이)."""
from __future__ import annotations

from html import escape


def line_chart(series: list[dict], w: int = 900, h: int = 240, limits: list[dict] | None = None,
               bands: list[dict] | None = None, marks: list[dict] | None = None, ylog: bool = False,
               title: str = "", xlabels: tuple[str, str] | None = None) -> str:
    """series: [{"y": [...], "color": "#..", "name": ".."}], limits: [{"y": v, "color", "label"}],
    bands: [{"x0": i, "x1": j, "color"}] 가로 구간 음영, marks: [{"x": i, "label", "color"}] 세로선."""
    import math
    pad_l, pad_r, pad_t, pad_b = 52, 16, 22 if title else 10, 22
    n = max((len(s["y"]) for s in series), default=1)
    ys = [v for s in series for v in s["y"] if v is not None] + [l["y"] for l in (limits or [])]
    f = (lambda v: math.log10(max(v, 1e-6))) if ylog else (lambda v: v)
    lo, hi = (min(map(f, ys)), max(map(f, ys))) if ys else (0, 1)
    if hi - lo < 1e-9:
        hi = lo + 1
    span = hi - lo
    lo, hi = lo - span * 0.05, hi + span * 0.08
    X = lambda i: pad_l + (w - pad_l - pad_r) * (i / max(n - 1, 1))
    Y = lambda v: pad_t + (h - pad_t - pad_b) * (1 - (f(v) - lo) / (hi - lo))
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{escape(title)}">']
    if title:
        out.append(f'<text x="{pad_l}" y="14" class="ct">{escape(title)}</text>')
    for b in bands or []:
        out.append(f'<rect x="{X(b["x0"]):.1f}" y="{pad_t}" width="{max(1.0, X(b["x1"]) - X(b["x0"])):.1f}" '
                   f'height="{h - pad_t - pad_b}" fill="{b.get("color", "#fff4e6")}"/>')
    ticks = 5 if h > 120 else 3
    for k in range(ticks):
        v = lo + (hi - lo) * k / (ticks - 1)
        val = 10 ** v if ylog else v
        y = Y(val)
        out.append(f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{y:.1f}" y2="{y:.1f}" class="gl"/>'
                   f'<text x="{pad_l - 6}" y="{y + 3:.1f}" class="yl">{_fmt(val)}</text>')
    for mk in marks or []:
        x = X(mk["x"])
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{pad_t}" y2="{h - pad_b}" stroke="{mk.get("color", "#adb5bd")}" '
                   f'stroke-dasharray="3 3"/><text x="{x + 3:.1f}" y="{pad_t + 10}" class="ml">{escape(mk.get("label", ""))}</text>')
    for l in limits or []:
        y = Y(l["y"])
        out.append(f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{y:.1f}" y2="{y:.1f}" stroke="{l.get("color", "#e03131")}" '
                   f'stroke-dasharray="{l.get("dash", "6 4")}"/><text x="{w - pad_r - 4}" y="{y - 3:.1f}" '
                   f'class="ll" fill="{l.get("color", "#e03131")}">{escape(l.get("label", ""))}</text>')
    for s in series:
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(s["y"]) if v is not None)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{s.get("color", "#1f6feb")}" '
                   f'stroke-width="{s.get("width", 1.4)}" opacity="{s.get("opacity", 1)}"/>')
        for i, v in s.get("dots", []):
            out.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="3" fill="{s.get("dot_color", "#e03131")}"/>')
    if xlabels:
        out.append(f'<text x="{pad_l}" y="{h - 6}" class="xl">{escape(xlabels[0])}</text>'
                   f'<text x="{w - pad_r}" y="{h - 6}" class="xl" text-anchor="end">{escape(xlabels[1])}</text>')
    out.append("</svg>")
    return "".join(out)


def bar_chart(items: list[tuple[str, float]], w: int = 420, color: str = "#1f6feb", highlight: str | None = None) -> str:
    h = 24 * len(items) + 10
    mx = max((v for _, v in items), default=1) or 1
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart bars" role="img" aria-label="기여도">']
    for i, (name, v) in enumerate(items):
        y = 6 + i * 24
        bw = (w - 160) * v / mx
        c = "#e03131" if name == highlight else color
        out.append(f'<text x="112" y="{y + 13}" class="bl" text-anchor="end">{escape(name)}</text>'
                   f'<rect x="118" y="{y}" width="{bw:.1f}" height="16" rx="2" fill="{c}"/>'
                   f'<text x="{122 + bw:.1f}" y="{y + 13}" class="bv">{v * 100:.0f}%</text>')
    out.append("</svg>")
    return "".join(out)


def _fmt(v: float) -> str:
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.0f}"
    if a >= 1:
        return f"{v:.1f}"
    return f"{v:.2f}"
