"""Model routing.

Amazon Bedrock first (Converse API: vision + text). If Bedrock is unavailable or errors, fall back
to Groq (text-only, fast) and then Gemini (supports images). The last error is re-raised if all fail.
"""

from __future__ import annotations

import logging

from app.ai import bedrock, gemini, groq
from app.config import get_settings

log = logging.getLogger(__name__)


async def generate_json(system: str, prompt: str, images: list[tuple[bytes, str]] | None = None) -> dict:
    s = get_settings()
    last: Exception | None = None
    if bedrock.available():
        try:
            return await bedrock.converse_json(system, prompt, images)
        except Exception as e:
            log.warning("bedrock failed, falling back: %s", e)
            last = e
    if not images and s.groq_api_key:
        try:
            return await groq.generate_json(system, prompt)
        except Exception as e:
            log.warning("groq failed, falling back to gemini: %s", e)
            last = e
    if s.gemini_api_key:
        return await gemini.generate_json(system, prompt, images)
    raise last or RuntimeError("no LLM provider available")


async def generate_text(system: str, prompt: str) -> str:
    s = get_settings()
    last: Exception | None = None
    if bedrock.available():
        try:
            return await bedrock.converse_text(system, prompt, fast=True)
        except Exception as e:
            log.warning("bedrock failed, falling back: %s", e)
            last = e
    if s.groq_api_key:
        try:
            return await groq.generate_text(system, prompt)
        except Exception as e:
            log.warning("groq failed, falling back to gemini: %s", e)
            last = e
    if s.gemini_api_key:
        out = await gemini.generate_json(system + '\nReturn JSON: {"text": "..."}', prompt)
        return out.get("text", "")
    raise last or RuntimeError("no LLM provider available")
