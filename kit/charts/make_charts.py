#!/usr/bin/env python3
"""Draw the README performance charts as static SVG (light and dark), no dependencies.

    python3 kit/charts/make_charts.py            # writes docs/img/*.svg

Every number below is copied from docs/RESULTS.md; edit the numbers there and here together.
Machine: Apple M1 Max (32 GPU cores, 64 GB). Model: Qwen4-35B-A3B Q4_K_M. Tokens per second, higher is better.
"""
import os

READING = {
    "title": "Reading a prompt: Q4_K_M (bartowski)",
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
    "title": "Generating a reply: Q4_K_M (bartowski)",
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
    "title": "Qwen 4 35B-A3B Q4_K_M (bartowski), M1 Max: unmodified b12973 → this fork",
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


QWEN4 = {
    "title": "Qwen 4 35B-A3B quants: unmodified llama.cpp b12973 vs this fork",
    "subtitle": "Writing speed at short context, tokens per second, each quant's setups from slowest to fastest",
    # quant, (stock, stock + head, fork, fork + head): identity runs, 31 requests plain / 10 with the head
    "quants": [
        ("Q4_K_M (bartowski)", 45.10, 49.14, 54.01, 58.26),
        ("UD-Q4_K_M (Unsloth)", 43.18, 44.19, 50.70, 48.98),
        ("Q5_K_M (bartowski)", 42.13, 41.34, 48.56, 45.26),
        ("Q4_0 (bartowski)", 54.64, 56.03, 59.33, 61.61),
    ],
    "note": "M1 Max 64 GB, identical text in every setup. Single runs: differences under about 2% are noise.",
}

OTHERS = {
    "title": "Other tested models: writing speed, unmodified llama.cpp b12973 → this fork",
    "subtitle": "Change in tokens per second at short context, from the identity runs (identical text on every model)",
    "families": [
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
    "note": "M1 Max 64 GB. Single runs at short context: changes under about 2% are within run-to-run noise.",
}

LADDER = {   # setup colors, as in the earlier step chart: gray stock, purple MTP head, light/strong blue for this fork
    "light": {"stock": "#8a8a8a", "stock + MTP head": "#6a4ce2", "this fork": "#84b9f3", "this fork + MTP head": "#257de0"},
    "dark": {"stock": "#757575", "stock + MTP head": "#9887ef", "this fork": "#1b64be", "this fork + MTP head": "#338ced"},
}


def svg_head(W, H, t, spec, desc):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d" font-family="{FONT}">',
            f'<title id="t">{spec["title"]}</title>', f'<desc id="d">{desc}</desc>',
            f'<rect width="{W}" height="{H}" rx="8" fill="{t["surface"]}"/>',
            f'<text x="20" y="34" font-size="18" font-weight="600" fill="{t["ink"]}">{spec["title"]}</text>',
            f'<text x="20" y="56" font-size="13" fill="{t["ink2"]}">{spec["subtitle"]}</text>']


def chart_qwen4(spec, theme):
    t = THEMES[theme]; col = LADDER[theme]
    W, rh, gh, gg = 820, 30, 40, 22
    lab_x, bar_x0, bar_w, vmax = 36, 230, 420, 70.0
    H = 112 + len(spec["quants"]) * (gh + 4 * rh + gg) + 24
    desc = "; ".join(f'{q}: stock {a}, stock with MTP head {b}, this fork {c}, this fork with MTP head {d} tokens per second' for q, a, b, c, d in spec["quants"])
    o = svg_head(W, H, t, spec, desc)
    lx = 20
    for name in col:
        o.append(f'<rect x="{lx}" y="{72}" width="12" height="12" rx="2" fill="{col[name]}"/>')
        o.append(f'<text x="{lx + 18}" y="{82}" font-size="12" fill="{t["ink2"]}">{name}</text>')
        lx += 18 + len(name) * 6.8 + 22
    y = 104
    for q, a, b, c, d in spec["quants"]:
        top = y
        o.append(f'<rect x="12" y="{top}" width="{W - 24}" height="{gh + 4 * rh + 6}" rx="8" fill="{t["card"]}"/>')
        o.append(f'<text x="24" y="{top + 26}" font-size="14" font-weight="600" fill="{t["ink"]}">{q}</text>')
        y = top + gh
        for v in (0, 10, 20, 30, 40, 50, 60, 70):
            x = bar_x0 + v / vmax * bar_w
            o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y}" y2="{y + 4 * rh}" stroke="{t["grid"] if v else t["axis"]}" stroke-width="1"/>')
            o.append(f'<text x="{x:.1f}" y="{top + 26}" font-size="10" text-anchor="middle" fill="{t["ink2"]}">{v}</text>')
        rows = sorted([("stock", a), ("stock + MTP head", b), ("this fork", c), ("this fork + MTP head", d)], key=lambda r: r[1])
        for name, v in rows:
            w = v / vmax * bar_w
            o.append(f'<text x="{lab_x}" y="{y + 19}" font-size="12" fill="{t["ink"]}">{name}</text>')
            o.append(f'<rect x="{bar_x0}" y="{y + 6}" width="{w:.1f}" height="{rh - 12}" rx="3" fill="{col[name]}"/>')
            extra = '' if name == 'stock' else f'   {100 * (v / a - 1):+.0f}% vs stock'
            o.append(f'<text x="{bar_x0 + w + 8:.1f}" y="{y + 19}" font-size="12" fill="{t["ink"]}"><tspan font-weight="600">{v:.1f} t/s</tspan><tspan fill="{t["ink2"]}">{extra}</tspan></text>')
            y += rh
        y = top + gh + 4 * rh + 6 + gg
    o.append(f'<text x="20" y="{H - 16}" font-size="11" fill="{t["ink2"]}">{spec["note"]}</text>')
    o.append('</svg>')
    return "\n".join(o) + "\n"


def chart_others(spec, theme):
    t = THEMES[theme]
    W, rh, fh, fg = 820, 32, 44, 22
    bar_x0, bar_w, vmax = 270, 300, 10.0
    rows = sum(len(r) for _, r in spec["families"])
    H = 96 + rows * rh + len(spec["families"]) * (fh + fg + 6) + 20
    desc = "; ".join(f'{m}: {u} to {f} tokens per second' for _, r in spec["families"] for m, u, f in r)
    o = svg_head(W, H, t, spec, desc)
    y = 84
    for fam, rws in spec["families"]:
        top = y
        o.append(f'<rect x="12" y="{top}" width="{W - 24}" height="{fh + len(rws) * rh + 6}" rx="8" fill="{t["card"]}"/>')
        o.append(f'<text x="24" y="{top + 27}" font-size="14" font-weight="600" fill="{t["ink"]}">{fam}</text>')
        y = top + fh
        for v in (0, 2, 4, 6, 8, 10):
            x = bar_x0 + v / vmax * bar_w
            o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y}" y2="{y + len(rws) * rh}" stroke="{t["grid"] if v else t["axis"]}" stroke-width="1"/>')
            o.append(f'<text x="{x:.1f}" y="{top + 27}" font-size="10" text-anchor="middle" fill="{t["ink2"]}">+{v}%</text>')
        for m, u, f in rws:
            pct = 100 * (f / u - 1)
            w = max(2, min(pct, vmax) / vmax * bar_w)
            o.append(f'<text x="36" y="{y + 21}" font-size="12" fill="{t["ink"]}">{m}</text>')
            o.append(f'<rect x="{bar_x0}" y="{y + 8}" width="{w:.1f}" height="{rh - 16}" rx="3" fill="{t["fork"]}"/>')
            o.append(f'<text x="{bar_x0 + w + 8:.1f}" y="{y + 21}" font-size="12" font-weight="600" fill="{t["ink"]}">+{pct:.1f}%</text>')
            o.append(f'<text x="{W - 28}" y="{y + 21}" font-size="11" text-anchor="end" fill="{t["ink2"]}">{u:.1f} → {f:.1f} t/s</text>')
            y += rh
        y = top + fh + len(rws) * rh + 6 + fg
    o.append(f'<text x="20" y="{H - 16}" font-size="11" fill="{t["ink2"]}">{spec["note"]}</text>')
    o.append('</svg>')
    return "\n".join(o) + "\n"


# Unsloth UD-Q4_K_M: same method as Q4_K_M, run 2026-12-09 (RECORD.md "b12973 depth run, Unsloth")
UD_GENERATING = dict(GENERATING)
UD_GENERATING.update({
    "title": "Generating a reply: UD-Q4_K_M (Unsloth)",
    "contexts": [
        ("4K context", [("plain", 42.30, 49.09), ("+ MTP head", 47.06, 50.36)]),
        ("262K context", [("plain", 28.72, 44.92), ("+ MTP head", 35.75, 46.42)]),
        ("768K context", [("plain", 17.32, 39.73), ("+ MTP head", 22.30, 38.28)]),
        ("1M context", [("plain", 15.19, 38.00)]),
    ],
    "note": "M1 Max 64 GB, Qwen4-35B-A3B UD-Q4_K_M, llama.cpp b12973; identical text. 1M + head needs about 56 GB with an f16 context cache: no fit.",
})
UD_READING = dict(READING)
UD_READING.update({
    "title": "Reading a prompt: UD-Q4_K_M (Unsloth)",
    "contexts": [
        ("262K context", [("", 414.8, 496.7)]),
        ("768K context", [("", 230.2, 364.0)]),
        ("1M context", [("", 189.3, 327.0)]),
    ],
    "note": "M1 Max, Qwen4-35B-A3B UD-Q4_K_M, llama.cpp b12973, one run each. At short context reading is unchanged (see README).",
})
UD_TILES = {
    "title": "Qwen 4 35B-A3B UD-Q4_K_M (Unsloth), M1 Max: unmodified b12973 → this fork",
    "rows": [
        ("Writing a reply, no MTP head", [
            ("4K context", 42.30, 49.09),
            ("262K context", 28.72, 44.92),
            ("768K context", 17.32, 39.73),
            ("1M context", 15.19, 38.00),
        ], "ms"),
        ("Writing a reply, with the MTP head (1M + head does not fit: about 56 GB with an f16 context cache on 64 GB)", [
            ("4K context", 47.06, 50.36),
            ("262K context", 35.75, 46.42),
            ("768K context", 22.30, 38.28),
        ], "ms"),
        ("Reading a prompt (6,144 tokens with this much context already in place)", [
            ("262K context", 414.8, 496.7),
            ("768K context", 230.2, 364.0),
            ("1M context", 189.3, 327.0),
        ], ""),
    ],
    "note": "UD-Q4_K_M, same model file, identical text in every request. Tokens per second; one run each (generation: mean of 3 requests x 400 tokens).",
}

def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = os.path.join(root, "docs", "img")
    os.makedirs(out, exist_ok=True)
    for name, spec, draw in (("reading", READING, chart_grouped), ("generating", GENERATING, chart_grouped),
                             ("reading-ud", UD_READING, chart_grouped), ("generating-ud", UD_GENERATING, chart_grouped)):
        for theme in THEMES:
            p = os.path.join(out, f"{name}-{theme}.svg")
            with open(p, "w") as fh:
                fh.write(draw(spec, theme))
            print(p)
    for name, spec, draw in (("models-qwen4", QWEN4, chart_qwen4), ("models-others", OTHERS, chart_others)):
        for theme in THEMES:
            p = os.path.join(out, f"{name}-{theme}.svg")
            with open(p, "w") as fh:
                fh.write(draw(spec, theme))
            print(p)
    for name, spec in (("summary", TILES), ("summary-ud", UD_TILES)):
        for theme in THEMES:
            p = os.path.join(out, f"{name}-{theme}.svg")
            with open(p, "w") as fh:
                fh.write(tiles(spec, theme))
            print(p)


if __name__ == "__main__":
    main()
