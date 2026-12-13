"""Gemini: vision diagnosis, JSON generation and grounded web search."""

from __future__ import annotations

import logging
from functools import lru_cache

from google import genai
from google.genai import types

from app.ai.jsonutil import parse_json
from app.config import get_settings


log = logging.getLogger(__name__)
_resolved: dict[str, str] = {}


@lru_cache
def client() -> genai.Client:
    # Pin the API version: newer google-genai releases default to "v1", where the Live
    # (video/voice) models don't exist - the call then fails with a 404 on the websocket.
    return genai.Client(api_key=get_settings().gemini_api_key, http_options={"api_version": "v1beta"})


async def _models_supporting(action: str) -> list[str]:
    names: list[str] = []
    async for m in await client().aio.models.list(config={"page_size": 200}):
        if action in (m.supported_actions or []):
            names.append((m.name or "").removeprefix("models/"))
    return names


async def _resolve(kind: str, configured: str, action: str, prefer: tuple[str, ...], exclude: tuple[str, ...] = ()) -> str:
    """Use the configured model if this API key can use it, else the best available one.

    A wrong/retired model name used to make every call fail silently (the video call just
    hung up). Now we check the key's model list once and fall back with a clear log line.
    """
    if kind in _resolved:
        return _resolved[kind]
    try:
        supported = await _models_supporting(action)
    except Exception as e:  # listing failed (bad key / network): keep the configured name
        log.warning("Could not list Gemini models (%s); using %s=%s as configured", e, kind, configured)
        return configured
    available = sorted((n for n in supported if not any(x in n for x in exclude)), reverse=True)  # newest first
    if configured in supported:
        choice = configured
    else:
        ranked = [n for p in prefer for n in available if p in n] + available
        if not ranked:
            log.error("This GEMINI_API_KEY has no model supporting %s; keeping %s", action, configured)
            return configured
        choice = ranked[0]
        log.warning("Gemini %s model %r is not available for this key; using %r. Available: %s",
                    kind, configured, choice, ", ".join(available))
    _resolved[kind] = choice
    return choice


async def live_model() -> str:
    return await _resolve("live", get_settings().gemini_live_model, "bidiGenerateContent",
                          ("native-audio", "live", "flash"))


async def text_model() -> str:
    return await _resolve("text", get_settings().gemini_model, "generateContent",
                          ("flash-latest", "flash", "pro"),
                          exclude=("tts", "image", "audio", "embedding", "live", "robotics", "computer-use", "lite"))


async def watch_models() -> list[str]:
    """Candidate models for the live camera check, fastest first (configured one wins)."""
    if "watch" in _resolved:
        return _resolved["watch"].split(",")
    configured = get_settings().gemini_watch_model
    try:
        supported = await _models_supporting("generateContent")
    except Exception as e:
        log.warning("Could not list Gemini models for the camera watcher (%s)", e)
        return [m for m in (configured, get_settings().gemini_model) if m]
    skip = ("tts", "image", "audio", "embedding", "live", "robotics", "computer-use", "pro", "preview-tts")
    usable = sorted((n for n in supported if not any(x in n for x in skip)), reverse=True)
    ranked = [n for n in usable if "flash-lite" in n] + [n for n in usable if "flash" in n and "lite" not in n]
    out = list(dict.fromkeys(([configured] if configured in supported else []) + ranked))[:4] or [await text_model()]
    log.info("camera watcher models: %s", ", ".join(out))
    _resolved["watch"] = ",".join(out)
    return out


async def quick_json(system: str, prompt: str, images: list[tuple[bytes, str]], model: str, timeout_s: float) -> dict:
    """One fast JSON call: hard timeout, no hidden retries (the default backoff made checks take ~12 s)."""
    parts: list = [types.Part.from_bytes(data=b, mime_type=m) for b, m in images]
    parts.append(prompt)

    def cfg(no_thinking: bool) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
            response_mime_type="application/json",
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000), retry_options=types.HttpRetryOptions(attempts=1)),
            **({"thinking_config": types.ThinkingConfig(thinking_budget=0)} if no_thinking else {}),
        )

    try:
        resp = await client().aio.models.generate_content(model=model, contents=parts, config=cfg(True))
    except Exception as e:
        if "thinking" not in str(e).lower():
            raise
        resp = await client().aio.models.generate_content(model=model, contents=parts, config=cfg(False))
    return parse_json(resp.text or "{}")


async def generate_json(
    system: str, prompt: str, images: list[tuple[bytes, str]] | None = None, temperature: float = 0.2
) -> dict:
    parts: list = [types.Part.from_bytes(data=b, mime_type=m) for b, m in (images or [])]
    parts.append(prompt)
    resp = await client().aio.models.generate_content(
        model=await text_model(),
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
        model=await text_model(),
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.1,
        ),
    )
    return (resp.text or "").strip()
