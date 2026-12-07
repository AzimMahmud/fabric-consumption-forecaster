"""Charts for the app, drawn as inline SVG.

SVG keeps the charts sharp at any size, lets them follow the light or dark theme through
CSS variables (see assets/style.css), and gives every mark a hover tooltip through <title>.
Nothing here knows about Gradio; each function returns an SVG string.
"""
from __future__ import annotations

import math
from html import escape

CHAR_W = 6.4          # rough width of one character at 12px, used to keep labels apart
LEGEND_CHAR_W = 7.0   # a little wider: legend text is 13.5px, so a legend line never runs off
ROW_CHAR_W = 7.4      # method names are 14px (semibold when used); sizes their label column


def nice_ticks(lo: float, hi: float, target: int = 6) -> list[float]:
    """Round tick values covering [lo, hi], about `target` of them."""
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / target
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step) * step
    ticks, v = [], start
    while v < hi - 1e-9 * step:
        ticks.append(round(v, 10))
        v += step
    ticks.append(round(v, 10))
    return ticks


def fmt_yd(v: float, scale_max: float | None = None) -> str:
    """1,234 for tick labels; 12k once the scale runs past 20,000."""
    if scale_max is not None and scale_max >= 20_000:
        return f"{v / 1000:g}k"
    return f"{v:,.0f}"


def _text(x, y, s, cls="", anchor="start", extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}" {extra}>'
            f"{escape(str(s))}</text>")


def _spread(centres: list[float], widths: list[float], lo: float, hi: float, gap=10.0):
    """Move label centres apart so labels of the given widths do not overlap."""
    order = sorted(range(len(centres)), key=lambda i: centres[i])
    pos = [centres[i] for i in order]
    w = [widths[i] for i in order]
    for _ in range(20):
        moved = False
        for k in range(1, len(pos)):
            need = (w[k - 1] + w[k]) / 2 + gap
            if pos[k] - pos[k - 1] < need:
                push = (need - (pos[k] - pos[k - 1])) / 2
                pos[k - 1] -= push
                pos[k] += push
                moved = True
        for k in range(len(pos)):
            pos[k] = min(max(pos[k], lo + w[k] / 2), hi - w[k] / 2)
        if not moved:
            break
    out = [0.0] * len(pos)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


# ---- the tape measure ----------------------------------------------------------------------
def tape(forecast: float, low: float | None, buy: float, conventional: float,
         method_cls: str = "ff-c-model") -> str:
    """The order's forecast laid on a tailor's tape, with its 90% range and the BOM.
    method_cls is the colour class of the method that made the forecast."""
    W, H, L, R = 660, 164, 14, 14
    top, th = 64, 36                                  # the tape strip
    ticks = nice_ticks(0, max(buy, conventional, forecast) * 1.04, 8)
    end = ticks[-1]
    x = lambda v: L + (v / end) * (W - L - R)

    parts = [f'<rect x="{L}" y="{top}" width="{W - L - R}" height="{th}" rx="3" class="ff-tape-strip"/>']
    step = ticks[1] - ticks[0]
    minor = step / 5
    n_minor = int(round(end / minor))
    for i in range(n_minor + 1):
        v = i * minor
        major = i % 5 == 0
        length = 13 if major else 6
        parts.append(f'<line x1="{x(v):.1f}" y1="{top}" x2="{x(v):.1f}" y2="{top + length}" '
                     f'class="ff-tape-tick{" major" if major else ""}"/>')
        if major and 0 < i < n_minor:
            parts.append(_text(x(v), top + th - 7, fmt_yd(v, end), "ff-tape-num", "middle"))
    parts.append(_text(L + 6, top + th - 7, "yd", "ff-tape-num ff-tape-unit"))

    # pins above the tape: expected use and the conventional BOM
    pins = [(forecast, "Expected use", f"{forecast:,.0f} yd", method_cls),
            (conventional, "Conventional BOM", f"{conventional:,.0f} yd", "ff-c-conv")]
    widths = [max(len(a), len(b)) * CHAR_W + 6 for _, a, b, _ in pins]
    centres = _spread([x(v) for v, *_ in pins], widths, L, W - R)
    for (v, label, value, cls), cx in zip(pins, centres):
        px = x(v)
        parts.append(f'<g class="ff-pin {cls}"><title>{escape(label)}: {escape(value)}</title>'
                     f'<path d="M{px - 6:.1f},{top - 13} L{px + 6:.1f},{top - 13} L{px:.1f},{top - 2} Z" class="ff-pin-head"/>'
                     f'<line x1="{px:.1f}" y1="{top - 2}" x2="{px:.1f}" y2="{top + 14}" class="ff-pin-line"/>')
        if abs(cx - px) > 2:
            parts.append(f'<line x1="{cx:.1f}" y1="{top - 25}" x2="{px:.1f}" y2="{top - 14}" class="ff-leader"/>')
        parts.append(_text(cx, top - 44, label, "ff-pin-label", "middle"))
        parts.append(_text(cx, top - 29, value, "ff-pin-value", "middle"))
        parts.append("</g>")

    # the 90% range as a bracket under the tape; its top is the quantity to buy
    if low is not None:
        y = top + th + 12
        x0, x1 = x(low), x(buy)
        parts.append(f'<g class="ff-range {method_cls}"><title>90% range: {low:,.0f} to {buy:,.0f} yd</title>'
                     f'<path d="M{x0:.1f},{y - 8} V{y} H{x1:.1f} V{y - 8}" class="ff-bracket"/>'
                     f'<circle cx="{x1:.1f}" cy="{y}" r="5" class="ff-buy-dot"/></g>')
        lo_txt, hi_txt = f"{low:,.0f}", f"Buy {buy:,.0f} yd"
        inside = (x1 - x0) > (len(lo_txt) + len(hi_txt)) * CHAR_W + 16
        if inside:
            parts.append(_text(x0, y + 18, lo_txt, "ff-range-num", "start"))
            parts.append(_text(x1, y + 18, hi_txt, "ff-range-num strong", "end"))
        else:
            parts.append(_text(x0 - 4, y + 18, lo_txt, "ff-range-num", "end"))
            parts.append(_text(x1 + 4, y + 18, hi_txt, "ff-range-num strong", "start"))
        mid = min(max((x0 + x1) / 2, L + 60), W - R - 60)
        parts.append(_text(mid, y + 36, "90% range", "ff-range-cap", "middle"))

    label = (f"Tape measure: expected use {forecast:,.0f} yards, buy {buy:,.0f} yards, "
             f"conventional BOM {conventional:,.0f} yards")
    return (f'<svg class="ff-svg ff-tape" viewBox="0 0 {W} {H}" role="img" '
            f'aria-label="{escape(label)}">' + "".join(parts) + "</svg>")


# ---- every method, side by side ------------------------------------------------------------
def _hbar(x0: float, x1: float, y: float, h: float, r: float = 4.0) -> str:
    """A horizontal bar, square at the zero line and rounded at the data end."""
    w = x1 - x0
    if abs(w) < 2 * r:
        r = abs(w) / 2
    if w >= 0:
        return (f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} A{r},{r} 0 0 1 {x1:.1f},{y + r:.1f} "
                f"V{y + h - r:.1f} A{r},{r} 0 0 1 {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z")
    return (f"M{x0:.1f},{y:.1f} H{x1 + r:.1f} A{r},{r} 0 0 0 {x1:.1f},{y + r:.1f} "
            f"V{y + h - r:.1f} A{r},{r} 0 0 0 {x1 + r:.1f},{y + h:.1f} H{x0:.1f} Z")


def method_bars(rows: list[dict]) -> str:
    """Each method's forecast with its 90% range. rows: method, forecast, low, high,
    error (average % error at this order size, or None), cls (colour class), used (bool)."""
    W, R, rh = 660, 64, 44
    names = [r["method"] + (" (used)" if r["used"] else "") for r in rows]
    L = max(168, round(20 + max(len(n) for n in names) * ROW_CHAR_W))   # room for the longest name

    # the legend runs across the full width and wraps onto a new line when it is full
    order = ["ff-c-model", "ff-c-recal", "ff-c-conv", "ff-c-other"]
    legend = sorted({(r["cls"], r["method"] if r["cls"] != "ff-c-other" else "Comparison models (yards)")
                     for r in rows}, key=lambda c: order.index(c[0]))
    placed, lx, ly = [], 8.0, 12.0
    for cls, text in legend:
        width = 18 + len(text) * LEGEND_CHAR_W
        if lx > 8 and lx + width > W - 8:
            lx, ly = 8.0, ly + 22
        placed.append((lx, ly, cls, text))
        lx += width + 22
    top = ly + 32                                     # the rows start below the last legend line
    H = top + rh * len(rows) + 30
    vals = [r["forecast"] for r in rows] + [r["high"] for r in rows if r["high"] is not None]
    lows = [r["forecast"] for r in rows] + [r["low"] for r in rows if r["low"] is not None]
    ticks = nice_ticks(min(0.0, min(lows)), max(vals) * 1.02, 6)
    lo_d, hi_d = ticks[0], ticks[-1]
    x = lambda v: L + (v - lo_d) / (hi_d - lo_d) * (W - L - R)

    parts = []
    for t in ticks:                                   # recessive grid and tick labels
        parts.append(f'<line x1="{x(t):.1f}" y1="{top - 6}" x2="{x(t):.1f}" '
                     f'y2="{top + rh * len(rows)}" class="ff-grid{" zero" if t == 0 else ""}"/>')
        parts.append(_text(x(t), top + rh * len(rows) + 18, fmt_yd(t, hi_d), "ff-axis", "middle"))

    for lx, ly, cls, text in placed:
        parts.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="12" height="12" rx="2" '
                     f'class="ff-swatch {cls}"/>')
        parts.append(_text(lx + 18, ly + 10, text, "ff-legend"))

    for i, r in enumerate(rows):
        y = top + i * rh
        cy = y + rh / 2
        bar_y = cy - 8
        tip = f"{r['method']}: {r['forecast']:,.0f} yd"
        if r["low"] is not None:
            tip += f" (90% range {r['low']:,.0f} to {r['high']:,.0f} yd)"
        if r["error"] is not None:
            tip += f"; average error at this order size {r['error']:.1f}%"
        parts.append(f'<g class="ff-row {r["cls"]}{" used" if r["used"] else ""}"><title>{escape(tip)}</title>')
        parts.append(f'<rect x="0" y="{y:.1f}" width="{W}" height="{rh}" class="ff-row-hit"/>')
        parts.append(_text(L - 12, cy - 2, names[i], "ff-row-name", "end"))
        if r["error"] is not None:
            parts.append(_text(L - 12, cy + 13, f"{r['error']:.1f}% avg. error", "ff-row-sub", "end"))
        parts.append(f'<path d="{_hbar(x(0), x(r["forecast"]), bar_y, 16)}" class="ff-bar"/>')
        end_x = x(r["forecast"])
        if r["low"] is not None:
            a, b = x(r["low"]), x(r["high"])
            parts.append(f'<path d="M{a:.1f},{cy - 5} V{cy + 5} M{a:.1f},{cy} H{b:.1f} '
                         f'M{b:.1f},{cy - 5} V{cy + 5}" class="ff-whisker"/>')
            end_x = max(end_x, b)
        parts.append(_text(end_x + 7, cy + 4, f"{r['forecast']:,.0f}", "ff-row-value"))
        parts.append("</g>")

    return (f'<svg class="ff-svg ff-bars" viewBox="0 0 {W} {H}" role="img" '
            f'aria-label="Forecast of every method for this order, in yards">'
            + "".join(parts) + "</svg>")


# ---- scatter plots for a file of orders ----------------------------------------------------
def scatter(points: list[dict], groups: dict[str, str], x_title: str, y_title: str,
            diagonal: bool = False, zero_line: bool = False, vline: float | None = None,
            vline_label: str = "", title: str = "") -> str:
    """points: x, y, group, tip. groups: group name -> fill class (in legend order)."""
    W, H, L, R, T, B = 440, 350, 64, 14, 64, 48
    xs = [p["x"] for p in points]
    ys = [p["y"] for p in points]
    if diagonal:
        hi = max(max(xs), max(ys)) * 1.04
        xt = yt = nice_ticks(0, hi, 5)
    else:
        xt = nice_ticks(min(0.0, min(xs)), max(xs) * 1.02, 5)
        ylo, yhi = min(ys), max(ys)
        pad = (yhi - ylo) * 0.08 or abs(yhi) * 0.1 or 1.0
        yt = nice_ticks(min(ylo - pad, 0.0) if zero_line else ylo - pad,
                        max(yhi + pad, 0.0) if zero_line else yhi + pad, 5)
    x = lambda v: L + (v - xt[0]) / (xt[-1] - xt[0]) * (W - L - R)
    y = lambda v: H - B - (v - yt[0]) / (yt[-1] - yt[0]) * (H - T - B)

    parts = []
    for t in xt:
        parts.append(f'<line x1="{x(t):.1f}" y1="{T}" x2="{x(t):.1f}" y2="{H - B}" class="ff-grid"/>')
        parts.append(_text(x(t), H - B + 18, fmt_yd(t, xt[-1]), "ff-axis", "middle"))
    for t in yt:
        parts.append(f'<line x1="{L}" y1="{y(t):.1f}" x2="{W - R}" y2="{y(t):.1f}" '
                     f'class="ff-grid{" zero" if zero_line and t == 0 else ""}"/>')
        parts.append(_text(L - 8, y(t) + 4, fmt_yd(t, max(abs(yt[0]), abs(yt[-1]))), "ff-axis", "end"))
    parts.append(_text((L + W - R) / 2, H - 12, x_title, "ff-axis-title", "middle"))
    parts.append(_text(16, (T + H - B) / 2, y_title, "ff-axis-title", "middle",
                       f'transform="rotate(-90 16 {(T + H - B) / 2:.1f})"'))
    if diagonal:
        parts.append(f'<line x1="{x(xt[0]):.1f}" y1="{y(xt[0]):.1f}" x2="{x(xt[-1]):.1f}" '
                     f'y2="{y(xt[-1]):.1f}" class="ff-ref"/>')
    if zero_line and yt[0] < 0 < yt[-1]:
        parts.append(f'<line x1="{L}" y1="{y(0):.1f}" x2="{W - R}" y2="{y(0):.1f}" class="ff-zero"/>')
    if vline is not None and xt[0] < vline < xt[-1]:
        parts.append(f'<line x1="{x(vline):.1f}" y1="{T}" x2="{x(vline):.1f}" y2="{H - B}" class="ff-ref"/>')
        parts.append(_text(x(vline) + 5, T + 12, vline_label, "ff-ref-label"))

    for p in points:
        parts.append(f'<circle cx="{x(p["x"]):.1f}" cy="{y(p["y"]):.1f}" r="5" '
                     f'class="ff-dot {groups[p["group"]]}"><title>{escape(p["tip"])}</title></circle>')

    lx = L
    for name, cls in groups.items():
        if not any(p["group"] == name for p in points):
            continue
        parts.append(f'<circle cx="{lx + 6}" cy="{T - 22}" r="5" class="ff-dot {cls}"/>')
        parts.append(_text(lx + 16, T - 18, name, "ff-legend"))
        lx += 16 + len(name) * CHAR_W + 22
    if diagonal:                                      # the reference line gets a legend entry
        parts.append(f'<line x1="{lx}" y1="{T - 22}" x2="{lx + 18}" y2="{T - 22}" class="ff-ref"/>')
        parts.append(_text(lx + 24, T - 18, "perfect forecast", "ff-legend"))
    if title:
        parts.append(_text(8, 16, title, "ff-chart-title", "start"))
    return (f'<svg class="ff-svg ff-scatter" viewBox="0 0 {W} {H}" role="img" '
            f'aria-label="{escape(title or y_title)}">' + "".join(parts) + "</svg>")
