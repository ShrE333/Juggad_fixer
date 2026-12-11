"""Gemini: vision diagnosis, JSON generation and grounded web search."""

from __future__ import annotations

from functools import lru_cache

from google import genai
from google.genai import types

from app.ai.jsonutil import parse_json
from app.config import get_settings


@lru_cache
def client() -> genai.Client:
    return genai.Client(api_key=get_settings().gemini_api_key)


async def generate_json(
    system: str, prompt: str, images: list[tuple[bytes, str]] | None = None, temperature: float = 0.2
) -> dict:
    parts: list = [types.Part.from_bytes(data=b, mime_type=m) for b, m in (images or [])]
    parts.append(prompt)
    resp = await client().aio.models.generate_content(
        model=get_settings().gemini_model,
        contents=parts,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            response_mime_type="application/json",
        ),
    )
    return parse_json(resp.text or "{}")


async def grounded_answer(prompt: str) -> str:
    """Answer using Google Search grounding (may not be available on the free tier)."""
    resp = await client().aio.models.generate_content(
        model=get_settings().gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.1,
        ),
    )
    return (resp.text or "").strip()
