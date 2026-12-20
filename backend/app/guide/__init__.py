"""Illustrated step-by-step PDF repair guide (LLM plan + Nova Canvas/Pollinations images + WeasyPrint).

Flow (~90 s budget): plan (1 LLM call) -> images (<=75 s, 2 at a time, each optional) -> HTML -> PDF.
Every stage degrades instead of failing: no LLM -> curated steps, no image -> text-only card,
no WeasyPrint -> Guide.pdf is None (caller falls back to chat steps).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field

from app.agent.case import Case
from app.guide.illustrate import illustrate
from app.guide.pdf import build_html, render_pdf
from app.guide.planner import make_plan
from app.config import get_settings

log = logging.getLogger(__name__)


@dataclass
class Guide:
    title: str
    steps: list[str]          # plain step texts, same as in the PDF (used for chat step-by-step mode)
    pdf: bytes | None         # None when PDF rendering is unavailable
    filename: str             # e.g. "jugaad-fixer-keyboard.pdf"
    caption: str              # short WhatsApp caption, in the user's language
    sources: list[dict] = field(default_factory=list)  # cited manuals (title, url, source, license)


def _slug(text: str) -> str:
    """ASCII filename slug (WhatsApp/S3 friendly); non-Latin item names fall back to 'repair'."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "repair"


def _caption(plan) -> str:
    cap = plan.caption or f"Jugaad Fixer: {plan.title}"
    if plan.sources:
        cap += "\n📚 " + plan.labels["based_on_manuals"]
    return cap


async def build_guide(case: Case, photo: tuple[bytes, str] | None = None) -> Guide:
    t0 = time.monotonic()
    s = get_settings()
    item = case.device.item or (case.verdict or {}).get("item") or "item"
    plan = await make_plan(case, item, photo)

    cover, images = None, []
    if s.guide_images:
        fault = (case.verdict or {}).get("fault_label") or case.fault_description or "damaged"
        budget = max(5.0, 75.0 - (time.monotonic() - t0))
        cover, images = await illustrate(plan, item, fault, photo, budget)

    html = build_html(plan, lang=case.language or "en-IN", item=item, verdict=case.verdict,
                      photo=photo, cover=cover, step_images=images)
    pdf = await render_pdf(html)
    log.info("guide built in %.1fs (%d steps, %d images, pdf=%s)", time.monotonic() - t0,
             len(plan.steps), sum(1 for i in images if i), pdf is not None)
    return Guide(
        title=plan.title,
        steps=[f"{st.title}: {st.instruction}" if st.title != st.instruction else st.instruction
               for st in plan.steps],
        pdf=pdf, filename=f"jugaad-fixer-{_slug(item)}.pdf",
        caption=_caption(plan), sources=plan.sources,
    )
