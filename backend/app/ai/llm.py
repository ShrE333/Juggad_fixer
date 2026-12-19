"""Model routing.

settings.llm_primary picks the first provider: "bedrock" (default) = Bedrock -> Groq -> Gemini,
"gemini" = Gemini -> Bedrock -> Groq. Groq is text-only, so it is skipped for images and video.
Providers that aren't configured are skipped; the last error is re-raised if all fail.
"""

from __future__ import annotations

import logging

from app.ai import bedrock, gemini, groq
from app.config import get_settings

log = logging.getLogger(__name__)


def _order(multimodal: bool) -> list[str]:
    s = get_settings()
    names = ["gemini", "bedrock", "groq"] if s.llm_primary == "gemini" else ["bedrock", "groq", "gemini"]
    ok = {
        "bedrock": bedrock.available(),
        "gemini": bool(s.gemini_api_key),
        "groq": bool(s.groq_api_key) and not multimodal,
    }
    return [n for n in names if ok[n]]


async def _first(calls: dict, order: list[str]):
    last: Exception | None = None
    for i, name in enumerate(order):
        try:
            out = await calls[name]()
            log.debug("llm served by %s", name)
            return out
        except Exception as e:
            nxt = order[i + 1] if i + 1 < len(order) else "nothing"
            log.warning("%s failed, falling back to %s: %s", name, nxt, e)
            last = e
    raise last or RuntimeError("no LLM provider available")


async def generate_json(
    system: str, prompt: str, images: list[tuple[bytes, str]] | None = None,
    video: tuple[bytes, str] | None = None,
) -> dict:
    calls = {
        "bedrock": lambda: bedrock.converse_json(system, prompt, images, video=video) if video
        else bedrock.converse_json(system, prompt, images),
        "groq": lambda: groq.generate_json(system, prompt),
        "gemini": lambda: gemini.generate_json(system, prompt, images, video=video) if video
        else gemini.generate_json(system, prompt, images),
    }
    return await _first(calls, _order(bool(images or video)))


async def generate_text(system: str, prompt: str) -> str:
    async def gem() -> str:
        out = await gemini.generate_json(system + '\nReturn JSON: {"text": "..."}', prompt)
        return out.get("text", "")

    calls = {
        "bedrock": lambda: bedrock.converse_text(system, prompt, fast=True),
        "groq": lambda: groq.generate_text(system, prompt),
        "gemini": gem,
    }
    return await _first(calls, _order(False))
