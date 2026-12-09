#!/usr/bin/env python3
"""Draw the README performance charts as static SVG (light and dark), no dependencies.

    python3 kit/charts/make_charts.py            # writes docs/img/*.svg

Every number below is copied from docs/RESULTS.md; edit the numbers there and here together.
Machine: Apple M1 Max (32 GPU cores, 64 GB). Model: Qwen4-35B-A3B Q4_K_M. Tokens per second, higher is better.
"""
import os

READING = {
    "title": "Reading a prompt",
    "subtitle": "Tokens per second read with this much conversation already in place (higher is better)",
    "groups": [
        # label, upstream b12973, b12973 + changes (6144 more tokens read at that depth, one run each, 2026-12-09)
        ("4K", 609.6, 577.1),
        ("262K", 425.1, 487.2),
        ("768K", 232.6, 366.8),
        ("1M", 191.1, 332.0),
    ],
    "note": "M1 Max, Qwen4-35B-A3B Q4_K_M, llama.cpp b12973. One run each; the 4K result is being re-checked.",
}

GENERATING = {
    "title": "Generating a reply",
    "subtitle": "Tokens per second written by llama-server (higher is better)",
    "groups": [
        # label, upstream b12973, b12973 + changes (mean of 3 requests x 400 tokens, temperature 0, 2026-12-09)
        ("4K", 45.01, 52.26),
        ("4K + head", 48.91, 58.29),
        ("262K", 30.05, 47.46),
        ("262K + head", 35.63, 51.65),
        ("768K", 17.59, 42.14),
        ("768K + head", 22.51, 41.21),
        ("1M", 15.41, 40.30),
    ],
    "note": "M1 Max, Qwen4-35B-A3B Q4_K_M, llama.cpp b12973; identical text in every request. The head does not fit at 1M.",
}

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  base="#8a8a8a", fork="#257de0"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 base="#757575", fork="#338ced"),
}

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def nice_max(v):
    for step in (10, 20, 25, 50, 100, 200, 250):
        top = step * (int(v / step) + 1)
        if top / step <= 6:
            return top, step
    return v, v / 5


def bar(x, y, w, h, color):
    # 4px rounded data end at the top, square at the baseline
    r = min(4, w / 2, h)
    return (f'<path d="M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} '
            f'H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z" fill="{color}"/>')


def chart(spec, theme):
    t = THEMES[theme]
    W, H = 820, 400
    left, right, top, bottom = 56, 20, 104, 64
    pw, ph = W - left - right, H - top - bottom
    vmax = max(max(u, f) for _, u, f in spec["groups"])
    ymax, step = nice_max(vmax * 1.12)
    sy = lambda v: top + ph - v / ymax * ph
    n = len(spec["groups"])
    gw = pw / n
    bw = min(56, gw * 0.36)
    gap = 2

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'role="img" aria-labelledby="t d" font-family="{FONT}">',
         f'<title id="t">{spec["title"]}: upstream llama.cpp vs llama-qwen-metal-moe</title>',
         '<desc id="d">' + "; ".join(f'{g}: upstream {u}, this fork {f} tokens per second' for g, u, f in spec["groups"]) + '</desc>',
         f'<rect width="{W}" height="{H}" rx="8" fill="{t["surface"]}"/>',
         f'<text x="{left - 36}" y="34" font-size="20" font-weight="600" fill="{t["ink"]}">{spec["title"]}</text>',
         f'<text x="{left - 36}" y="58" font-size="13" fill="{t["ink2"]}">{spec["subtitle"]}</text>']
    # legend
    lx, ly = left - 36, 80
    for label, color in (("upstream llama.cpp", t["base"]), ("llama-qwen-metal-moe", t["fork"])):
        o.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="2" fill="{color}"/>')
        o.append(f'<text x="{lx + 18}" y="{ly}" font-size="13" fill="{t["ink2"]}">{label}</text>')
        lx += 18 + len(label) * 7.2 + 24
    # grid and y ticks
    v = 0
    while v <= ymax + 1e-9:
        y = sy(v)
        o.append(f'<line x1="{left}" x2="{W - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="{t["grid"] if v else t["axis"]}" stroke-width="1"/>')
        o.append(f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="{t["ink2"]}">{v:g}</text>')
        v += step
    # bars
    for i, (label, u, f) in enumerate(spec["groups"]):
        cx = left + gw * (i + 0.5)
        xu, xf = cx - bw - gap / 2, cx + gap / 2
        for x, val, color in ((xu, u, t["base"]), (xf, f, t["fork"])):
            o.append(bar(x, sy(val), bw, ph + top - sy(val), color))
            o.append(f'<text x="{x + bw / 2:.1f}" y="{sy(val) - 6:.1f}" font-size="{11 if bw >= 34 else 10}" text-anchor="middle" fill="{t["ink2"]}">{val:.1f}</text>')
        pct = (f / u - 1) * 100
        sign = "+" if pct >= 0.5 else ("" if pct > -0.5 else "")
        txt = "same" if abs(pct) < 0.5 else f"{sign}{pct:.0f}%"
        o.append(f'<text x="{xf + bw / 2:.1f}" y="{sy(f) - 22:.1f}" font-size="13" font-weight="600" text-anchor="middle" fill="{t["ink"]}">{txt}</text>')
        o.append(f'<text x="{cx:.1f}" y="{top + ph + 20}" font-size="12" text-anchor="middle" fill="{t["ink"]}">{label}</text>')
    o.append(f'<text x="{left - 36}" y="{H - 16}" font-size="11" fill="{t["ink2"]}">{spec["note"]}</text>')
    o.append('</svg>')
    return "\n".join(o) + "\n"


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = os.path.join(root, "docs", "img")
    os.makedirs(out, exist_ok=True)
    for name, spec in (("reading", READING), ("generating", GENERATING)):
        for theme in THEMES:
            p = os.path.join(out, f"{name}-{theme}.svg")
            with open(p, "w") as fh:
                fh.write(chart(spec, theme))
            print(p)


if __name__ == "__main__":
    main()
