"""HTML (escaped, base64 images) -> A4 PDF via WeasyPrint. Without Pango/WeasyPrint the PDF is just None."""

from __future__ import annotations

import asyncio
import base64
import logging
from html import escape as e

from app.guide.planner import Plan

log = logging.getLogger(__name__)

FONTS = ('"Noto Sans", "Noto Sans Devanagari", "Noto Sans Tamil", "Noto Sans Telugu", "Noto Sans Bengali", '
         '"Noto Sans Gujarati", "Noto Sans Kannada", "Noto Sans Malayalam", "Noto Sans Gurmukhi", '
         '"Noto Sans Oriya", sans-serif')
CSS = """
@page { size: A4; margin: 16mm 14mm 20mm; @bottom-center { content: string(foot); font-size: 8pt; color: #777; } }
html { font-family: FONTS; font-size: 11pt; color: #1f2933; line-height: 1.5; }
.foot { string-set: foot content(); height: 0; overflow: hidden; font-size: 0; }
.brand { color: #e8590c; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; font-size: 10pt; }
h1 { font-size: 24pt; margin: 4px 0 2px; line-height: 1.2; }
h2 { font-size: 14pt; margin: 18px 0 6px; color: #e8590c; }
.item { color: #52606d; margin: 0 0 10px; }
.chips span { display: inline-block; padding: 3px 10px; margin: 0 6px 6px 0; border-radius: 12px; background: #f1f3f5; font-size: 9.5pt; }
.chips .badge { color: #fff; font-weight: 700; }
.badge.diy { background: #2f9e44 !important; } .badge.diy_careful { background: #f08c00 !important; }
.photos { display: flex; gap: 10px; margin: 10px 0; }
.photos figure { flex: 1; margin: 0; } .photos img { width: 100%; border-radius: 8px; max-height: 70mm; object-fit: cover; }
figcaption { font-size: 8.5pt; color: #777; text-align: center; }
ul { margin: 4px 0 4px 18px; padding: 0; }
.safety { background: #fff4e6; border-left: 5px solid #f08c00; padding: 8px 14px; border-radius: 6px; margin: 14px 0; }
.safety h2 { margin-top: 0; color: #d9480f; }
.card { break-inside: avoid; border: 1px solid #dee2e6; border-radius: 10px; padding: 12px 14px; margin: 12px 0; }
.card .head { display: flex; align-items: center; gap: 10px; }
.num { background: #e8590c; color: #fff; font-size: 18pt; font-weight: 700; width: 38px; height: 38px; border-radius: 19px; text-align: center; line-height: 38px; flex: none; }
.card h3 { margin: 0; font-size: 13pt; }
.card img { width: 100%; max-height: 80mm; object-fit: cover; border-radius: 8px; margin: 10px 0 2px; }
.ph { display: flex; align-items: center; justify-content: center; gap: 18px; height: 26mm; margin: 10px 0 8px; border-radius: 8px; background: #fff4e6; border: 1px dashed #ffc078; }
.ph .big { font-size: 30pt; font-weight: 700; color: #f08c00; }
.ph .icon { position: relative; width: 38px; height: 38px; }
.ph .icon i { position: absolute; left: 4px; top: 16px; width: 30px; height: 7px; background: #f08c00; border-radius: 4px; transform: rotate(-45deg); }
.ph .icon b { position: absolute; left: 0; top: 0; width: 15px; height: 15px; border: 5px solid #f08c00; border-radius: 50%; box-sizing: border-box; }
.photos.single figure { flex: none; width: 60%; }
.sim { font-size: 8pt; color: #868e96; margin: 0 0 6px; }
.caution { background: #fff5f5; border-left: 4px solid #e03131; padding: 5px 10px; border-radius: 4px; margin-top: 8px; font-size: 10pt; }
.final { break-inside: avoid; }
.expert { background: #fff5f5; border-left: 5px solid #e03131; padding: 8px 14px; border-radius: 6px; margin-top: 12px; }
.sources { break-inside: avoid; font-size: 9.5pt; color: #52606d; margin-top: 16px; }
.sources h2 { font-size: 11pt; }
.chips .manuals { background: #e7f5ff; color: #1864ab; }
a { color: #1c7ed6; }
""".replace("FONTS", FONTS)


def _img(data: bytes | None) -> str:
    if not data:
        return ""
    mime = "image/jpeg" if data[:3] == b"\xff\xd8\xff" else "image/png"
    return f'<img alt="" src="data:{mime};base64,{base64.b64encode(data).decode()}">'


def _placeholder(n: int) -> str:
    """Panel for a step without an AI image: big step number + a simple CSS tool icon."""
    return f'<div class="ph"><span class="icon"><b></b><i></i></span><span class="big">{n}</span></div>'


def _ul(items: list[str]) -> str:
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
    part_link = f'<p><a href="{e(link, quote=True)}">{e(link)}</a></p>' if link else ""
    safety = _dedupe(plan.safety + list(v.get("safety_notes") or []))
    cards = []
    for i, s in enumerate(plan.steps):
        img = step_images[i] if i < len(step_images) else None
        cards.append(
            f'<div class="card"><div class="head"><div class="num">{i + 1}</div><h3>{e(s.title)}</h3></div>'
            + (f'{_img(img)}<p class="sim">{e(L["simulated"])}</p>' if img else _placeholder(i + 1))
            + f"<p>{e(s.instruction)}</p>"
            + (f'<div class="caution">{e(s.caution)}</div>' if s.caution else "") + "</div>")
    final = ""
    if plan.test:
        final += f"<h2>{e(L['test'])}</h2><p>{e(plan.test)}</p>"
    if plan.call_expert_if:
        final += (f'<div class="expert"><h2 style="margin-top:0;color:#c92a2a">{e(L["call_expert_if"])}</h2>'
                  f"{_ul(plan.call_expert_if)}</div>")
    tools = f'<h2>{e(L["tools"])}</h2>{_ul(plan.tools)}' if plan.tools else ""
    parts = f'<h2>{e(L["parts"])}</h2>{_ul(plan.parts)}{part_link}' if plan.parts or part_link else ""
    safety_box = f'<div class="safety"><h2>{e(L["safety"])}</h2>{_ul(safety)}</div>' if safety else ""
    summary = f"<p>{e(plan.summary)}</p>" if plan.summary else ""
    return f"""<!doctype html><html lang="{e(lang, quote=True)}"><head><meta charset="utf-8"><title>{e(plan.title)}</title>
<style>{CSS}</style></head><body>
<div class="foot">{e(L["footer"])}</div>
<div class="brand">Jugaad Fixer</div><h1>{e(plan.title)}</h1><p class="item">{e(item)}</p>
<div class="chips">{''.join(chips)}</div>
{summary}{photos}{tools}{parts}{safety_box}
{''.join(cards)}
<div class="final">{final}</div>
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
