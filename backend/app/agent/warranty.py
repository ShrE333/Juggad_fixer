"""Background warranty / service-centre lookup, started as soon as a brand is known."""

from __future__ import annotations

import logging

from app.agent.case import Case
from app.ai import gemini, groq
from app.config import get_settings

log = logging.getLogger(__name__)


def can_lookup(case: Case) -> bool:
    return bool(case.device.brand) and not case.warranty_lookup_started


async def lookup(case: Case) -> str | None:
    d = case.device
    prompt = (
        f"Product: {d.brand} {d.item or ''} {('model ' + d.model) if d.model else ''}"
        f"{(' part/serial ' + ', '.join(d.part_numbers)) if d.part_numbers else ''}. Country: India.\n"
        "In at most 5 short lines give: the standard manufacturer warranty period (and any longer motor/"
        "compressor/panel warranty), how to check warranty status (official page), the official customer care "
        "number, and how to book an authorised service visit. Only state facts you found; say 'not found' otherwise."
    )
    s = get_settings()
    lookups = [("gemini", gemini.grounded_answer)] if s.gemini_api_key else []
    if s.groq_api_key and s.groq_search_model and not groq.model_disabled(s.groq_search_model):
        lookups.append(("groq", groq.web_answer))
    for name, fn in lookups:
        try:
            text = (await fn(prompt)).strip()
            if text:
                return text
        except Exception as e:
            log.info("warranty lookup via %s failed: %s", name, e)
    return None
