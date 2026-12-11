"""Latency-aware model routing.

Text-only turns -> Groq (fastest), falling back to Gemini.
Turns with images -> Gemini (vision).
"""

from __future__ import annotations

import logging

from app.ai import gemini, groq
from app.config import get_settings

log = logging.getLogger(__name__)


async def generate_json(system: str, prompt: str, images: list[tuple[bytes, str]] | None = None) -> dict:
    if not images and get_settings().groq_api_key:
        try:
            return await groq.generate_json(system, prompt)
        except Exception as e:  # rate limit / outage -> Gemini
            log.warning("groq failed, falling back to gemini: %s", e)
    return await gemini.generate_json(system, prompt, images)


async def generate_text(system: str, prompt: str) -> str:
    if get_settings().groq_api_key:
        try:
            return await groq.generate_text(system, prompt)
        except Exception as e:
            log.warning("groq failed, falling back to gemini: %s", e)
    out = await gemini.generate_json(system + '\nReturn JSON: {"text": "..."}', prompt)
    return out.get("text", "")
