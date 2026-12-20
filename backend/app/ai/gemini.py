"""Gemini: vision diagnosis, JSON generation and grounded web search.

The free tier's quota is per MODEL per day (tiny), so every model has its own cooldown and text calls walk a
ladder: main model -> lite model. A quota error on one model never blocks the others.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from functools import lru_cache

from google import genai
from google.genai import types

from app.ai.jsonutil import parse_json
from app.config import get_settings


log = logging.getLogger(__name__)
_resolved: dict[str, str] = {}

_cooldowns: dict[str, tuple[float, str]] = {}    # model -> (monotonic until, reason)
_RETRY_RE = re.compile(r"retry(?:delay|[ _-]?in|[ _-]?after)\D{0,8}(\d+(?:\.\d+)?)\s*s", re.I)
RATE_LIMIT_COOLDOWN_S = 30.0
RATE_LIMIT_MAX_S = 60.0
DAILY_QUOTA_MAX_S = 24 * 3600.0
OUTAGE_COOLDOWN_S = 10.0
MODEL_MISSING_COOLDOWN_S = 600.0
_NOT_TEXT = ("tts", "image", "audio", "embedding", "live", "robotics", "computer-use")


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
                          exclude=(*_NOT_TEXT, "lite"))


async def lite_model() -> str:
    """A cheap "flash-lite" model (its own free quota), or "" when disabled / none exists for this key."""
    configured = get_settings().gemini_lite_model.strip()
    if configured.lower() == "off":
        return ""
    if "lite" in _resolved:
        return _resolved["lite"]
    try:
        supported = await _models_supporting("generateContent")
    except Exception as e:
        log.warning("Could not list Gemini models (%s); using lite model %r as configured", e, configured)
        return configured
    if configured and configured in supported:
        choice = configured
    else:
        available = sorted((n for n in supported if not any(x in n for x in _NOT_TEXT)), reverse=True)
        choice = next((n for n in available if "flash-lite" in n), "")   # lite is wanted here, so not excluded
        if configured:
            log.warning("Gemini lite model %r is not available for this key; using %r", configured, choice or "none")
    _resolved["lite"] = choice
    return choice


async def ladder() -> list[str]:
    """Text models in order of preference: the main model, then the lite one (separate quota)."""
    return list(dict.fromkeys(m for m in (await text_model(), await lite_model()) if m))


async def watch_models() -> list[str]:
    """Camera-watcher ladder, cheapest first: watch/lite model, then the main text model."""
    configured = get_settings().gemini_watch_model.strip()
    first = "" if configured.lower() == "off" else (configured or await lite_model())
    return list(dict.fromkeys(m for m in (first, await text_model()) if m))


# ------------------------------------------------------------------ per-model cooldowns
def cooldown_for(e: BaseException) -> tuple[float, str] | None:
    """(seconds to skip THIS model, reason) for quota / outage errors; None for other errors."""
    text = str(e)
    low = text.lower()
    code = getattr(e, "code", None)
    if code == 429 or "resource_exhausted" in low or "quota" in low or "429" in low:
        m = _RETRY_RE.search(text)
        delay = float(m.group(1)) if m else None
        if "perday" in low or "per day" in low:     # quotaId ...PerDay...: it won't come back within the minute
            return min(delay or RATE_LIMIT_COOLDOWN_S, DAILY_QUOTA_MAX_S), "daily quota exhausted"
        return min(delay or RATE_LIMIT_COOLDOWN_S, RATE_LIMIT_MAX_S), "rate limited"
    if code == 404:     # unknown / retired model: it won't appear within the minute
        return MODEL_MISSING_COOLDOWN_S, "model not found"
    if (isinstance(code, int) and code >= 500) or isinstance(e, (TimeoutError, asyncio.TimeoutError)) or any(
        w in low for w in ("timeout", "timed out", "unavailable", "overloaded", "deadline", "connect")
    ):
        return OUTAGE_COOLDOWN_S, "server error / timeout"
    return None


def note_failure(model: str, e: BaseException) -> None:
    cd = cooldown_for(e)
    if cd:
        _cooldowns[model] = (time.monotonic() + cd[0], f"{type(e).__name__}: {cd[1]}")
        log.warning("gemini %s cooling down for %.0fs (%s)", model, cd[0], cd[1])


def model_cooling(model: str) -> float:
    return max(_cooldowns.get(model, (0.0, ""))[0] - time.monotonic(), 0.0)


def _known_ladder() -> list[str]:
    """The text ladder as far as it is known without a network call (resolved names, else configured ones)."""
    s = get_settings()
    lite = "" if s.gemini_lite_model.strip().lower() == "off" else _resolved.get("lite", s.gemini_lite_model.strip())
    return [m for m in (_resolved.get("text", s.gemini_model), lite) if m]


def cooling_left(models: list[str] | None = None) -> float:
    """Seconds until ANY of `models` (default: the text ladder) is usable; 0 = at least one is ready."""
    return min((model_cooling(m) for m in (models or _known_ladder())), default=0.0)


def cooldown_state() -> dict:
    out: dict = {}
    for model in dict.fromkeys([*_known_ladder(), *_cooldowns]):
        left = model_cooling(model)
        out[model] = {"cooling": left > 0}
        if left > 0:
            out[model].update(seconds_left=round(left), reason=_cooldowns[model][1])
    return out


def reset_cooldowns() -> None:
    _cooldowns.clear()


async def _call(models: list[str], make):
    """Run make(model) on the first model that works. Cooling models are skipped (when ALL are cooling the one
    that recovers first is tried anyway). Raises the last error only when every model failed."""
    ready = [m for m in models if model_cooling(m) <= 0]
    if not ready and models:
        ready = [min(models, key=model_cooling)]
        log.warning("all Gemini models are cooling down; trying %s anyway", ready[0])
    last: BaseException | None = None
    for m in ready:
        try:
            return await make(m)
        except Exception as e:
            log.warning("gemini %s failed: %s: %s", m, type(e).__name__, str(e)[:200])
            note_failure(m, e)
            last = e
    if last:
        raise last
    raise RuntimeError("no Gemini text model available")


def is_gemma(model: str) -> bool:
    """Gemma models on the Gemini API reject system_instruction and JSON mode."""
    return model.lower().startswith("gemma")


async def tier_models(tier: str) -> list[str]:
    """The single model behind a ladder entry: "main" (gemini), "lite" (gemini-lite) or "gemma". [] = none."""
    if tier == "main":
        m = await text_model()
    elif tier == "lite":
        m = await lite_model()
    elif tier == "gemma":
        m = get_settings().gemma_model.strip()
    else:
        raise ValueError(f"unknown Gemini tier {tier!r}")
    return [m] if m else []


async def ping(model: str, image: tuple[bytes, str] | None = None) -> str:
    """Tiny real call for the self-test (optionally with an image). Never starts a cooldown."""
    prompt = 'Return {"ok": true}' if image is None else "Reply with the word: ok"
    contents: list = ([types.Part.from_bytes(data=image[0], mime_type=image[1])] if image else []) + [prompt]
    cfg = types.GenerateContentConfig(temperature=0.0) if is_gemma(model) or image else types.GenerateContentConfig(
        temperature=0.0, response_mime_type="application/json")
    resp = await client().aio.models.generate_content(model=model, contents=contents, config=cfg)
    return resp.text or ""


async def generate_json(
    system: str, prompt: str, images: list[tuple[bytes, str]] | None = None, temperature: float = 0.2,
    video: tuple[bytes, str] | None = None, models: list[str] | None = None, tier: str | None = None,
) -> dict:
    """`tier` ("main" / "lite" / "gemma") pins the call to that one ladder entry's model."""
    parts: list = [types.Part.from_bytes(data=b, mime_type=m) for b, m in (images or [])]
    if video:  # inline video works up to ~20 MB; media.normalize_video keeps clips under that
        parts.append(types.Part.from_bytes(data=video[0], mime_type=video[1]))
    config = types.GenerateContentConfig(
        system_instruction=system, temperature=temperature, response_mime_type="application/json",
    )
    gemma_config = types.GenerateContentConfig(temperature=temperature)
    gemma_text = "\n\n".join([system, prompt, "Return ONLY valid JSON, no prose, no code fences."])

    async def make(model: str) -> dict:
        if is_gemma(model):
            contents, cfg = [*parts, gemma_text], gemma_config      # system text rides in the user turn
        else:
            contents, cfg = [*parts, prompt], config
        resp = await client().aio.models.generate_content(model=model, contents=contents, config=cfg)
        return parse_json(resp.text or "{}")

    if models is None:
        models = await tier_models(tier) if tier else await ladder()
        if tier and not models:
            raise RuntimeError(f"no Gemini {tier} model available for this key")
    return await _call(models, make)


async def grounded_answer(prompt: str) -> str:
    """Answer using Google Search grounding (may not be available on the free tier)."""
    config = types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())], temperature=0.1)

    async def make(model: str) -> str:
        resp = await client().aio.models.generate_content(model=model, contents=prompt, config=config)
        return (resp.text or "").strip()

    return await _call(await ladder(), make)
