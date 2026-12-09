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
        ("262K", 425.1, 487.2),
        ("768K", 232.6, 366.8),
        ("1M", 191.1, 332.0),
    ],
    "contexts": [
        ("262K context", [("", 425.1, 487.2)]),
        ("768K context", [("", 232.6, 366.8)]),
        ("1M context", [("", 191.1, 332.0)]),
    ],
    "note": "M1 Max, Qwen4-35B-A3B Q4_K_M, llama.cpp b12973, one run each. At short context reading is unchanged (see README).",
}

GENERATING = {
    "title": "Generating a reply",
    "subtitle": "Tokens per second written by llama-server (higher is better)",
    # context, then (run, upstream b12973, b12973 + changes): mean of 3 requests x 400 tokens, temperature 0, 2026-12-09
    "contexts": [
        ("4K context", [("plain", 45.01, 52.26), ("+ MTP head", 48.91, 58.29)]),
        ("262K context", [("plain", 30.05, 47.46), ("+ MTP head", 35.63, 51.65)]),
        ("768K context", [("plain", 17.59, 42.14), ("+ MTP head", 22.51, 41.21)]),
        ("1M context", [("plain", 15.41, 40.30)]),
    ],
    "note": "M1 Max 64 GB, Qwen4-35B-A3B Q4_K_M, llama.cpp b12973; identical text. 1M + head needs 58 GB with an f16 context cache: no fit.",
}

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  base="#8a8a8a", fork="#257de0", card="#f4f4f4", good="#008a17"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 base="#757575", fork="#338ced", card="#242424", good="#0aac23"),
}

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"



TILES = {
    "title": "Qwen 4 35B-A3B on an M1 Max: unmodified llama.cpp b12973 → this fork",
    "rows": [
        ("Writing a reply, no MTP head", [
            ("4K context", 45.01, 52.26),
            ("262K context", 30.05, 47.46),
            ("768K context", 17.59, 42.14),
            ("1M context", 15.41, 40.30),
        ], "ms"),
        ("Writing a reply, with the MTP head (1M + head does not fit: 58 GB with an f16 context cache on 64 GB)", [
            ("4K context", 48.91, 58.29),
            ("262K context", 35.63, 51.65),
            ("768K context", 22.51, 41.21),
        ], "ms"),
        ("Reading a prompt (6,144 tokens with this much context already in place)", [
            ("262K context", 425.1, 487.2),
            ("768K context", 232.6, 366.8),
            ("1M context", 191.1, 332.0),
        ], ""),
    ],
    "note": "Q4_K_M, same model file, identical text in every request. Tokens per second; one run each (generation: mean of 3 requests x 400 tokens).",
}


def tiles(spec, theme):
    t = THEMES[theme]
    W, pad, gap, th = 820, 20, 12, 92
    y = 56
    o = []
    for title, cards, unit in spec["rows"]:
        o.append(f'<text x="{pad}" y="{y + 14}" font-size="14" font-weight="600" fill="{t["ink"]}">{title}</text>')
        y += 26
        n = len(cards); cw = (W - 2 * pad - gap * 3) / 4
        for i, (label, u, f) in enumerate(cards):
            x = pad + i * (cw + gap)
            o.append(f'<rect x="{x:.1f}" y="{y}" width="{cw:.1f}" height="{th}" rx="8" fill="{t["card"]}"/>')
            o.append(f'<text x="{x + 14:.1f}" y="{y + 22}" font-size="12" fill="{t["ink2"]}">{label}</text>')
            o.append(f'<text x="{x + 14:.1f}" y="{y + 48}" font-size="20" font-weight="600" fill="{t["ink"]}">{u:.1f} → {f:.1f} t/s</text>')
            o.append(f'<text x="{x + 14:.1f}" y="{y + 67}" font-size="13" font-weight="600" fill="{t["good"]}">{100 * (f / u - 1):.0f}% faster</text>')
            if unit == "ms":
                o.append(f'<text x="{x + 14:.1f}" y="{y + 84}" font-size="11" fill="{t["ink2"]}">{1000 / u:.1f} ms → {1000 / f:.1f} ms per token</text>')
        y += th + 22
    H = y + 14
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d" font-family="{FONT}">',
            f'<title id="t">{spec["title"]}</title>',
            '<desc id="d">' + "; ".join(f'{r[0]}: ' + ", ".join(f'{c[0]} {c[1]} to {c[2]} tokens per second' for c in r[1]) for r in spec["rows"]) + '</desc>',
            f'<rect width="{W}" height="{H}" rx="8" fill="{t["surface"]}"/>',
            f'<text x="{pad}" y="32" font-size="18" font-weight="600" fill="{t["ink"]}">{spec["title"]}</text>']
    return "\n".join(head + o + [f'<text x="{pad}" y="{H - 12}" font-size="11" fill="{t["ink2"]}">{spec["note"]}</text>', '</svg>']) + "\n"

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



def chart_grouped(spec, theme):
    """Bars grouped by context: each context is a shaded band holding one pair (upstream, changed) per run."""
    t = THEMES[theme]
    W, H = 820, 430
    left, right, top, bottom = 56, 20, 104, 92
    pw, ph = W - left - right, H - top - bottom
    vmax = max(max(u, f) for _, runs in spec["contexts"] for _, u, f in runs)
    ymax, step = nice_max(vmax * 1.12)
    sy = lambda v: top + ph - v / ymax * ph
    pad, inner, band_gap, gap = 14, 18, 14, 2
    npairs = sum(len(r) for _, r in spec["contexts"]); nb = len(spec["contexts"])
    fixed = nb * 2 * pad + sum(len(r) - 1 for _, r in spec["contexts"]) * inner + (nb - 1) * band_gap + npairs * gap
    bw = (pw - fixed) / (2 * npairs)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'role="img" aria-labelledby="t d" font-family="{FONT}">',
         f'<title id="t">{spec["title"]}: upstream llama.cpp vs llama-qwen-metal-moe</title>',
         '<desc id="d">' + "; ".join(f'{c} {r}: upstream {u}, this fork {f} tokens per second' for c, runs in spec["contexts"] for r, u, f in runs) + '</desc>',
         f'<rect width="{W}" height="{H}" rx="8" fill="{t["surface"]}"/>',
         f'<text x="{left - 36}" y="34" font-size="20" font-weight="600" fill="{t["ink"]}">{spec["title"]}</text>',
         f'<text x="{left - 36}" y="58" font-size="13" fill="{t["ink2"]}">{spec["subtitle"]}</text>']
    lx, ly = left - 36, 80
    for label, color in (("upstream llama.cpp", t["base"]), ("llama-qwen-metal-moe", t["fork"])):
        o.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="2" fill="{color}"/>')
        o.append(f'<text x="{lx + 18}" y="{ly}" font-size="13" fill="{t["ink2"]}">{label}</text>')
        lx += 18 + len(label) * 7.2 + 24
    # context bands first, so grid lines and bars sit on top of them
    x = left; bands = []
    for ctx, runs in spec["contexts"]:
        bwid = 2 * pad + len(runs) * (2 * bw + gap) + (len(runs) - 1) * inner
        bands.append((x, bwid, ctx, runs)); x += bwid + band_gap
    for bx, bwid, ctx, runs in bands:
        o.append(f'<rect x="{bx:.1f}" y="{top - 6}" width="{bwid:.1f}" height="{ph + 6 + 62}" rx="6" fill="{t["card"]}"/>')
    v = 0
    while v <= ymax + 1e-9:
        y = sy(v)
        o.append(f'<line x1="{left}" x2="{W - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="{t["grid"] if v else t["axis"]}" stroke-width="1"/>')
        o.append(f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="{t["ink2"]}">{v:g}</text>')
        v += step
    for bx, bwid, ctx, runs in bands:
        px = bx + pad
        for run, u, f in runs:
            xu, xf = px, px + bw + gap
            for xx, val, color in ((xu, u, t["base"]), (xf, f, t["fork"])):
                o.append(bar(xx, sy(val), bw, ph + top - sy(val), color))
                o.append(f'<text x="{xx + bw / 2:.1f}" y="{sy(val) - 6:.1f}" font-size="11" text-anchor="middle" fill="{t["ink2"]}">{val:.1f}</text>')
            o.append(f'<text x="{xf + bw / 2:.1f}" y="{sy(f) - 22:.1f}" font-size="13" font-weight="600" text-anchor="middle" fill="{t["ink"]}">+{(f / u - 1) * 100:.0f}%</text>')
            o.append(f'<text x="{px + bw + gap / 2:.1f}" y="{top + ph + 18}" font-size="11" text-anchor="middle" fill="{t["ink2"]}">{run}</text>')
            px += 2 * bw + gap + inner
        o.append(f'<text x="{bx + bwid / 2:.1f}" y="{top + ph + 44}" font-size="13" font-weight="600" text-anchor="middle" fill="{t["ink"]}">{ctx}</text>')
    o.append(f'<text x="{left - 36}" y="{H - 14}" font-size="11" fill="{t["ink2"]}">{spec["note"]}</text>')
    o.append('</svg>')
    return "\n".join(o) + "\n"


MODELS = {
    "title": "Every tested model: writing speed, unmodified llama.cpp b12973 → this fork",
    "subtitle": "Tokens per second at short context, from the identity runs (identical text on every model)",
    # family, then (label, upstream, changed): total tokens / total writing time over 31 requests (10 with the head)
    "families": [
        ("Qwen 4 35B-A3B (mixture of experts with sparse attention)", [
            ("Q4_K_M (bartowski)", 45.10, 54.01),
            ("Q4_K_M + MTP head", 49.14, 58.26),
            ("UD-Q4_K_M (Unsloth)", 43.18, 50.70),
            ("UD-Q4_K_M + MTP head", 44.19, 48.98),
            ("Q5_K_M (bartowski)", 42.13, 48.56),
            ("Q5_K_M + MTP head", 41.34, 45.26),
            ("Q4_0 (bartowski)", 54.64, 59.33),
            ("Q4_0 + MTP head", 56.03, 61.61),
        ]),
        ("Other mixture-of-experts models", [
            ("Qwen3-30B-A3B Q4_K_M", 72.94, 76.66),
            ("Inkling-2-Mini UD-Q4_K_M", 17.53, 17.71),
            ("gemma-4-26B-A4B UD-Q4_K_M", 57.83, 58.41),
            ("gpt-oss-20b MXFP4", 72.90, 73.20),
        ]),
        ("Dense and small models", [
            ("Qwen3.5-0.8B Q8_0", 161.92, 175.58),
            ("Qwen3.8-27B Q8_0", 11.96, 12.33),
            ("Qwen3.8-27B UD-Q4_K_M", 13.45, 13.64),
            ("gemma-3-1b Q8_0", 146.36, 147.81),
            ("Llama-3.1-8B Q8_0", 40.08, 40.24),
            ("Llama-3.1-8B Q4_K_M", 45.45, 45.48),
        ]),
    ],
    "note": "M1 Max 64 GB. Single runs at short context: changes under about 2% are within run-to-run noise. Long context: see the charts above.",
}


def chart_models(spec, theme):
    t = THEMES[theme]
    W, rh, fh = 820, 24, 30
    lab_w, bar_x0, bar_w = 230, 250, 300
    rows = sum(len(r) for _, r in spec["families"])
    H = 96 + rows * rh + len(spec["families"]) * fh + 40
    vmax = 25.0
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d" font-family="{FONT}">',
         f'<title id="t">{spec["title"]}</title>',
         '<desc id="d">' + "; ".join(f'{m}: {u} to {f} tokens per second' for _, r in spec["families"] for m, u, f in r) + '</desc>',
         f'<rect width="{W}" height="{H}" rx="8" fill="{t["surface"]}"/>',
         f'<text x="20" y="34" font-size="18" font-weight="600" fill="{t["ink"]}">{spec["title"]}</text>',
         f'<text x="20" y="56" font-size="13" fill="{t["ink2"]}">{spec["subtitle"]}</text>']
    y = 84
    # scale ticks
    for v in (0, 5, 10, 15, 20, 25):
        x = bar_x0 + v / vmax * bar_w
        o.append(f'<text x="{x:.1f}" y="{y - 4}" font-size="10" text-anchor="middle" fill="{t["ink2"]}">+{v}%</text>')
    y0 = y
    for fam, rows_ in spec["families"]:
        o.append(f'<text x="20" y="{y + 20}" font-size="13" font-weight="600" fill="{t["ink"]}">{fam}</text>')
        y += fh
        for m, u, f in rows_:
            pct = 100 * (f / u - 1)
            head = "head" in m
            o.append(f'<text x="{20 + (14 if head else 0)}" y="{y + 16}" font-size="12" fill="{t["ink2"] if head else t["ink"]}">{m}</text>')
            w = max(2, min(pct, vmax) / vmax * bar_w)
            o.append(f'<rect x="{bar_x0}" y="{y + 5}" width="{w:.1f}" height="{rh - 10}" rx="3" fill="{t["fork"]}" opacity="{0.6 if head else 1}"/>')
            o.append(f'<text x="{bar_x0 + w + 8:.1f}" y="{y + 16}" font-size="12" font-weight="600" fill="{t["ink"]}">+{pct:.1f}%</text>')
            o.append(f'<text x="{W - 20}" y="{y + 16}" font-size="11" text-anchor="end" fill="{t["ink2"]}">{u:.1f} → {f:.1f} t/s</text>')
            y += rh
    for v in (0, 5, 10, 15, 20, 25):
        x = bar_x0 + v / vmax * bar_w
        o.insert(6, f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y0}" y2="{y}" stroke="{t["grid"] if v else t["axis"]}" stroke-width="1"/>')
    o.append(f'<text x="20" y="{H - 16}" font-size="11" fill="{t["ink2"]}">{spec["note"]}</text>')
    o.append('</svg>')
    return "\n".join(o) + "\n"

def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = os.path.join(root, "docs", "img")
    os.makedirs(out, exist_ok=True)
    for name, spec, draw in (("reading", READING, chart_grouped), ("generating", GENERATING, chart_grouped)):
        for theme in THEMES:
            p = os.path.join(out, f"{name}-{theme}.svg")
            with open(p, "w") as fh:
                fh.write(draw(spec, theme))
            print(p)
    for theme in THEMES:
        p = os.path.join(out, f"models-{theme}.svg")
        with open(p, "w") as fh:
            fh.write(chart_models(MODELS, theme))
        print(p)
    for theme in THEMES:
        p = os.path.join(out, f"summary-{theme}.svg")
        with open(p, "w") as fh:
            fh.write(tiles(TILES, theme))
        print(p)


if __name__ == "__main__":
    main()
