"""SVG and HTML visuals for the app. Pure functions returning markup, so they are easy to test."""

from __future__ import annotations

from html import escape

from .criteria import Assessment

INK, MUTED, ROSE, ROSE_SOFT, SAGE, SAND, LINE = "#1f1b24", "#6b6370", "#b8457f", "#efd3e2", "#5b8f74", "#f1ece6", "#ddd4c9"

CSS = f"""
<style>
@keyframes pop {{ from {{ transform: scale(.6); opacity: 0 }} to {{ transform: scale(1); opacity: 1 }} }}
@keyframes rise {{ from {{ transform: translateY(8px); opacity: 0 }} to {{ transform: none; opacity: 1 }} }}
@keyframes grow {{ from {{ transform: scaleX(0) }} to {{ transform: scaleX(1) }} }}
.viz {{ font-family: "Source Sans 3", system-ui, sans-serif; color: {INK}; }}
.viz .bubble {{ transform-origin: center; transform-box: fill-box; animation: pop .55s cubic-bezier(.2,.9,.3,1.2) both; }}
.viz .fadein {{ animation: rise .5s ease both; }}
.viz .bar {{ transform-origin: left center; transform-box: fill-box; animation: grow .6s cubic-bezier(.2,.8,.2,1) both; }}
.people {{ display: grid; grid-template-columns: repeat(20, 1fr); gap: 5px; max-width: 360px; }}
.people i {{ aspect-ratio: 1; border-radius: 50%; background: {SAND}; display: block; animation: pop .4s ease both; }}
.people i.on {{ background: {ROSE}; }} .people i.maybe {{ background: {ROSE_SOFT}; }}
@media (prefers-reduced-motion: reduce) {{ .viz *, .people i {{ animation: none !important; }} }}
</style>
"""

_STYLE = {
    "met": dict(fill=ROSE, op=".55", stroke=ROSE, dash="none", tag="met"),
    "not_met": dict(fill=SAND, op=".9", stroke=LINE, dash="none", tag="not met"),
    "unknown": dict(fill="#ffffff", op=".6", stroke="#b9a98f", dash="6 6", tag="not settled"),
}


def venn(a: Assessment) -> str:
    """Three overlapping circles, one per criterion; filled when met. PCOS needs two."""
    spots = [(150, 140, "Irregular", "cycles", 108, 118), (270, 140, "Androgen", "signs", 312, 118),
             (210, 244, "Polycystic ovaries", "or raised AMH", 210, 300)]
    parts = []
    for i, (c, (cx, cy, l1, l2, tx, ty)) in enumerate(zip(a.criteria, spots)):
        s = _STYLE[c.status]
        parts.append(f'<circle class="bubble" style="animation-delay:{i * 0.12:.2f}s" cx="{cx}" cy="{cy}" r="104" '
                     f'fill="{s["fill"]}" fill-opacity="{s["op"]}" stroke="{s["stroke"]}" stroke-width="2.5" '
                     f'stroke-dasharray="{s["dash"]}"/>')
        parts.append(f'<text class="fadein" x="{tx}" y="{ty}" text-anchor="middle" font-size="15" font-weight="700" fill="{INK}">{l1}</text>'
                     f'<text class="fadein" x="{tx}" y="{ty + 18}" text-anchor="middle" font-size="13" fill="{MUTED}">{l2}</text>'
                     f'<text class="fadein" x="{tx}" y="{ty + 38}" text-anchor="middle" font-size="11.5" font-weight="700" '
                     f'letter-spacing=".06em" fill="{ROSE if c.status == "met" else MUTED}">{s["tag"].upper()}</text>')
    need = 2 - a.met
    centre = "2 of 3 met" if a.met >= 2 else (f"{a.met} of 3 met" if a.met else "0 of 3")
    sub = "criteria fit PCOS" if a.met >= 2 else ("2 are needed" if need > 0 else "")
    parts.append(f'<circle class="bubble" style="animation-delay:.45s" cx="210" cy="176" r="40" fill="#fff" '
                 f'stroke="{ROSE if a.met >= 2 else LINE}" stroke-width="2"/>'
                 f'<text x="210" y="174" text-anchor="middle" font-size="17" font-weight="800" fill="{INK}">{centre}</text>'
                 f'<text x="210" y="193" text-anchor="middle" font-size="11" fill="{MUTED}">{sub}</text>')
    return (CSS + '<div class="viz"><svg viewBox="0 0 420 360" width="100%" role="img" aria-label="'
            + escape(f"{a.met} of 3 guideline criteria met") + '">' + "".join(parts) + "</svg></div>")


def cycle_strip(length: int | None, years_since_menarche: float | None = None) -> str:
    """Ninety days drawn as a strip: your periods every `length` days against the guideline's normal window."""
    upper = 45 if years_since_menarche is not None and years_since_menarche <= 3 else 35
    w, x0, scale = 380, 12, 4.0  # 90 days at 4 px per day; small viewBox so text renders large
    days = "".join(f'<line x1="{x0 + d * scale:.1f}" y1="70" x2="{x0 + d * scale:.1f}" y2="{76 if d % 7 else 80}" stroke="{LINE}"/>'
                   for d in range(0, 91, 1) if d % 7 == 0)
    labels = "".join(f'<text x="{x0 + d * scale:.1f}" y="96" font-size="10" text-anchor="middle" fill="{MUTED}">day {d}</text>'
                     for d in (0, 30, 60, 90))
    window = (f'<rect class="bar" x="{x0 + 21 * scale:.1f}" y="18" width="{(upper - 21) * scale:.1f}" height="44" rx="8" '
              f'fill="{SAGE}" fill-opacity=".16" stroke="{SAGE}" stroke-dasharray="4 4"/>'
              f'<text x="{x0 + (21 + upper) / 2 * scale:.1f}" y="13" font-size="10" text-anchor="middle" fill="{SAGE}">'
              f"normal: next period 21-{upper} days later</text>")
    if not length:
        window = ""  # nothing to compare against yet
        body = f'<text x="{w / 2}" y="45" text-anchor="middle" font-size="11" fill="{MUTED}">Turn on "I know my usual cycle length" to see it drawn</text>'
        verdict = ""
    else:
        ok = 21 <= length <= upper
        colour = SAGE if ok else ROSE
        body = "".join(
            f'<rect class="bar" style="animation-delay:{k * 0.15:.2f}s" x="{x0 + start * scale:.1f}" y="28" width="{5 * scale:.1f}" '
            f'height="24" rx="6" fill="{colour}"/>'
            for k, start in enumerate(range(0, 91, int(length))) if start + 5 <= 92)
        verdict = (f'<text x="{w + 8}" y="68" text-anchor="end" font-size="10" font-weight="700" fill="{colour}">'
                   f'{"within range" if ok else "outside the normal range"}</text>')
    return (CSS + f'<div class="viz"><svg viewBox="0 0 {w + 20} 104" width="100%" role="img" aria-label="Cycle drawn over 90 days">'
            + window + days + labels + body + verdict + "</svg></div>")


def people(risk: float, lo: float, hi: float) -> str:
    """100 people: solid = the estimate, light = the uncertainty range above it."""
    on, top = int(round(risk * 100)), int(round(hi * 100))
    dots = "".join(f'<i class="{"on" if i < on else "maybe" if i < top else ""}" style="animation-delay:{i * 6}ms"></i>'
                   for i in range(100))
    return CSS + f'<div class="people" role="img" aria-label="{on} of 100 people">{dots}</div>'
