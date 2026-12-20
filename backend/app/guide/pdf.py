"""HTML (escaped, base64 images) -> A4 PDF via WeasyPrint. Without Pango/WeasyPrint the PDF is just None.

Layout: slim brand bar, title + chips, "Your photo | AI simulation" pair, summary, tools/parts/safety in a 2-column
grid, then step cards in a 2-column grid (image on top, 4:3-ish crop; a numbered marigold panel when there is none),
the test/expert notes and a "Still stuck?" callout. Bullets are CSS only (no literal bullet characters).
"""

from __future__ import annotations

import asyncio
import base64
import logging
from html import escape as e

from app.guide.planner import LABEL_DEFAULTS, Plan, _unbullet

log = logging.getLogger(__name__)

FONTS = ('"Noto Sans", "Noto Sans Devanagari", "Noto Sans Tamil", "Noto Sans Telugu", "Noto Sans Bengali", '
         '"Noto Sans Gujarati", "Noto Sans Kannada", "Noto Sans Malayalam", "Noto Sans Gurmukhi", '
         '"Noto Sans Oriya", sans-serif')
CSS = """
@page { size: A4; margin: 12mm 12mm 18mm;
  @bottom-left { content: string(foot); width: 150mm; font-size: 8pt; color: #777; vertical-align: top; padding-top: 3mm; }
  @bottom-right { content: counter(page) " / " counter(pages); width: 30mm; font-size: 8pt; color: #777; text-align: right; vertical-align: top; padding-top: 3mm; } }
html { font-family: FONTS; font-size: 10pt; color: #1f2933; line-height: 1.45; }
.foot { string-set: foot content(); height: 0; font-size: 0; line-height: 0; margin: 0; }
.bar { background: #e8590c; color: #fff; padding: 3mm 5mm; border-radius: 3mm; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; font-size: 9.5pt; }
h1 { font-size: 21pt; margin: 4mm 0 1mm; line-height: 1.2; }
h2 { font-size: 11.5pt; margin: 0 0 1.5mm; color: #e8590c; }
.item { color: #52606d; margin: 0 0 2mm; }
.chips span { display: inline-block; padding: 1mm 3mm; margin: 0 2mm 2mm 0; border-radius: 4mm; background: #f1f3f5; font-size: 9pt; }
.chips .badge { color: #fff; font-weight: 700; }
.badge.diy { background: #2f9e44 !important; } .badge.diy_careful { background: #f08c00 !important; }
.chips .manuals { background: #e7f5ff; color: #1864ab; }
.photos { margin: 2mm 0 3mm; }
.photos figure { display: inline-block; vertical-align: top; width: 49%; margin: 0 .8% 0 0; }
.photos.single figure { width: 60%; }
.photos img { display: block; width: 100%; height: 58mm; object-fit: cover; border-radius: 2.5mm; }
figcaption { font-size: 8pt; color: #777; text-align: center; margin-top: 1mm; }
.summary { margin: 0 0 3mm; }
ul { list-style: disc; margin: 0 0 0 4.5mm; padding: 0; }
li { margin: 0 0 .8mm; }
.box { display: inline-block; vertical-align: top; width: 49%; box-sizing: border-box; margin: 0 .8% 2.5mm 0; padding: 2.5mm 3.5mm;
  border: 1px solid #dee2e6; border-radius: 2.5mm; break-inside: avoid; font-size: 9.5pt; }
.box.safety { background: #fff4e6; border-color: #ffc078; }
.box.safety h2 { color: #d9480f; }
.box a { word-break: break-all; font-size: 8.5pt; }
.steps { margin-top: 2mm; }
.card { display: inline-block; vertical-align: top; width: 48.6%; box-sizing: border-box; margin: 0 1.2% 4mm 0;
  border: 1px solid #dee2e6; border-radius: 3mm; padding: 2.5mm; break-inside: avoid; }
.card .shot { width: 100%; height: 63mm; border-radius: 2mm; }
.card img { display: block; width: 100%; height: 63mm; object-fit: cover; border-radius: 2mm; }
.ph { width: 100%; height: 34mm; border-radius: 2mm; background: linear-gradient(135deg, #ffe8cc, #ffc078); text-align: center; }
.ph .big { display: block; font-size: 34pt; font-weight: 700; color: #d9480f; line-height: 22mm; padding-top: 3mm; }
.ph .cap { display: block; font-size: 9pt; color: #9c4a0a; line-height: 1.2; padding: 0 3mm; }
.head { display: flex; align-items: center; margin: 2.5mm 0 1.5mm; }
.num { background: #e8590c; color: #fff; font-size: 12pt; font-weight: 700; width: 8mm; height: 8mm; border-radius: 4mm; text-align: center; line-height: 8mm; flex: none; margin-right: 2.5mm; }
.card h3 { margin: 0; font-size: 11pt; line-height: 1.25; }
.card p { margin: 0; font-size: 9.5pt; }
.caution { background: #fff5f5; border-left: 1.2mm solid #e03131; padding: 1.5mm 2.5mm; border-radius: 1mm; margin-top: 2mm; font-size: 9pt; }
.final { margin-top: 3mm; }
.final p { margin: 0 0 2mm; }
.expert { break-inside: avoid; background: #fff5f5; border-left: 1.5mm solid #e03131; padding: 2.5mm 4mm; border-radius: 2mm; margin-top: 3mm; }
.expert h2 { color: #c92a2a; }
.stuck { break-inside: avoid; margin-top: 4mm; padding: 4mm 5mm; border-radius: 3mm; text-align: center; font-weight: 700; font-size: 12pt;
  color: #7a2e00; background: linear-gradient(135deg, #ffe8cc, #ffc078); }
.sources { break-inside: avoid; font-size: 8.5pt; color: #52606d; margin-top: 4mm; }
.sources h2 { font-size: 10pt; }
a { color: #1c7ed6; }
""".replace("FONTS", FONTS)


def _img(data: bytes | None) -> str:
    if not data:
        return ""
    mime = "image/jpeg" if data[:3] == b"\xff\xd8\xff" else "image/png"
    return f'<img alt="" src="data:{mime};base64,{base64.b64encode(data).decode()}">'


def _placeholder(n: int, title: str) -> str:
    """Panel for a step without an AI image: the step number big on a soft marigold gradient plus a short title."""
    return f'<div class="ph"><span class="big">{n}</span><span class="cap">{e(title[:60])}</span></div>'


def _ul(items: list[str]) -> str:
    items = [t for t in (_unbullet(i) for i in items) if t]
    return "<ul>" + "".join(f"<li>{e(i)}</li>" for i in items) + "</ul>" if items else ""


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for i in items:
        k = " ".join(i.lower().split())
        if k and k not in seen:
            seen.add(k)
            out.append(i)
    return out


_SOURCE_NAMES = {"ifixit": "iFixit", "manual": "Manufacturer manual", "playbook": "Jugaad Fixer playbook"}


def _sources(plan: Plan) -> str:
    if not plan.sources:
        return ""
    items = []
    for s in plan.sources:
        url = s.get("url")
        title = f'<a href="{e(url, quote=True)}">{e(s.get("title") or url)}</a>' if url else e(s.get("title") or "")
        meta = " · ".join(e(x) for x in (_SOURCE_NAMES.get(s.get("source"), s.get("source")), s.get("license")) if x)
        items.append(f"<li>{title}" + (f" - {meta}" if meta else "") + (f"<br>{e(url)}" if url else "") + "</li>")
    return f'<div class="sources"><h2>{e(plan.labels["sources"])}</h2><ul>{"".join(items)}</ul></div>'


def build_html(plan: Plan, *, lang: str, item: str, verdict: dict | None, photo: tuple[bytes, str] | None,
               cover: bytes | None, step_images: list[bytes | None]) -> str:
    """Every model/user string goes through html.escape; images are data URIs (no network at render)."""
    v, L = verdict or {}, plan.labels
    tier = v.get("tier") if v.get("tier") in ("diy", "diy_careful") else "diy"
    tier_txt = {"diy": "DIY", "diy_careful": "DIY with care"}[tier]
    chips = [f'<span class="badge {tier}">{tier_txt}</span>']
    if v.get("risk_score") is not None:
        chips.append(f"<span>Risk {e(str(v['risk_score']))}/10</span>")
    if plan.difficulty:
        chips.append(f"<span>{e(plan.difficulty)}</span>")
    if plan.time_minutes:
        chips.append(f"<span>~{plan.time_minutes} min</span>")
    if plan.sources:
        chips.append(f'<span class="manuals">{e(L["based_on_manuals"])}</span>')
    photos = ""
    pairs = [(d, c) for d, c in ((photo[0] if photo else None, L["your_photo"]), (cover, L["simulated"])) if d]
    if pairs:
        photos = '<div class="photos' + (" single" if len(pairs) == 1 else "") + '">' + "".join(
            f"<figure>{_img(d)}<figcaption>{e(c)}</figcaption></figure>" for d, c in pairs) + "</div>"
    link = v.get("part_search_url")
    part_link = f'<a href="{e(link, quote=True)}">{e(link)}</a>' if link else ""
    safety = _dedupe(plan.safety + list(v.get("safety_notes") or []))
    boxes = []
    if plan.tools:
        boxes.append(f'<div class="box"><h2>{e(L["tools"])}</h2>{_ul(plan.tools)}</div>')
    if plan.parts or part_link:
        boxes.append(f'<div class="box"><h2>{e(L["parts"])}</h2>{_ul(plan.parts)}{part_link}</div>')
    if safety:
        boxes.append(f'<div class="box safety"><h2>{e(L["safety"])}</h2>{_ul(safety)}</div>')
    cards = []
    for i, st in enumerate(plan.steps):
        img = step_images[i] if i < len(step_images) else None
        cards.append(
            '<div class="card">' + (f'<div class="shot">{_img(img)}</div>' if img else _placeholder(i + 1, st.title))
            + f'<div class="head"><div class="num">{i + 1}</div><h3>{e(st.title)}</h3></div>'
            + f"<p>{e(st.instruction)}</p>"
            + (f'<div class="caution">{e(st.caution)}</div>' if st.caution else "") + "</div>")
    final = ""
    if plan.test:
        final += f"<h2>{e(L['test'])}</h2><p>{e(plan.test)}</p>"
    if plan.call_expert_if:
        final += f'<div class="expert"><h2>{e(L["call_expert_if"])}</h2>{_ul(plan.call_expert_if)}</div>'
    stuck = L.get("still_stuck") or LABEL_DEFAULTS["still_stuck"]
    summary = f'<p class="summary">{e(plan.summary)}</p>' if plan.summary else ""
    return f"""<!doctype html><html lang="{e(lang, quote=True)}"><head><meta charset="utf-8"><title>{e(plan.title)}</title>
<style>{CSS}</style></head><body>
<div class="foot">{e(L["footer"])}</div>
<div class="bar">Jugaad Fixer</div><h1>{e(plan.title)}</h1><p class="item">{e(item)}</p>
<div class="chips">{''.join(chips)}</div>
{summary}{photos}<div class="info">{''.join(boxes)}</div>
<div class="steps grid2">{''.join(cards)}</div>
<div class="final">{final}</div>
<div class="stuck">{e(stuck)}</div>
{_sources(plan)}
</body></html>"""


def _render_sync(html: str) -> bytes:
    from weasyprint import HTML  # lazy: needs Pango, absent on plain Windows
    return HTML(string=html).write_pdf()


async def render_pdf(html: str) -> bytes | None:
    try:
        return await asyncio.to_thread(_render_sync, html)
    except (ImportError, OSError) as ex:
        log.warning("PDF rendering unavailable: %s", ex)
    except Exception as ex:
        log.warning("PDF rendering failed: %s", ex)
    return None
