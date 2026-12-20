"""Model routing.

settings.llm_primary picks the first provider: "bedrock" (default) = Bedrock -> Groq -> Gemini,
"gemini" = Gemini -> Bedrock -> Groq. Groq is text-only, so it is skipped for images and video.
Providers that aren't configured are skipped.

Reliability rules (why this file is more than a for-loop):
  * a provider that just failed with a rate limit / outage is "cooling down" and is skipped for a while
    (Gemini/Groq here, Bedrock in bedrock.py) so every call doesn't wait on a provider known to be failing;
  * every call has a per-provider timeout, so one hung call can't eat the whole budget;
  * when EVERY provider is cooling down we still try the one that recovers first, rather than fail instantly;
  * only when all providers fail do we raise AllProvidersFailed (the WhatsApp layer shows "overloaded").
"""

from __future__ import annotations

import asyncio
import logging
import re
import time

from app import diagnostics
from app.ai import bedrock, gemini, groq
from app.config import get_settings

log = logging.getLogger(__name__)

TIMEOUTS = {"bedrock": 25.0, "gemini": 25.0, "groq": 15.0}
VIDEO_TIMEOUT_S = 60.0           # video analysis legitimately takes longer
RATE_LIMIT_COOLDOWN_S = 30.0
RATE_LIMIT_MAX_S = 60.0
OUTAGE_COOLDOWN_S = 10.0
_cooldowns: dict[str, tuple[float, str]] = {}    # provider -> (monotonic until, reason)
_RETRY_RE = re.compile(r"retry(?:delay|[ _-]?in|[ _-]?after)\D{0,8}(\d+(?:\.\d+)?)\s*s", re.I)


class AllProvidersFailed(RuntimeError):
    """Every configured AI provider failed (or none is configured). Chained to the last error."""


# ------------------------------------------------------------------ cooldowns (Gemini / Groq)
def _status(e: BaseException) -> int | None:
    code = getattr(e, "code", None)
    if not isinstance(code, int):
        code = getattr(getattr(e, "response", None), "status_code", None)
    return code if isinstance(code, int) else None


def _retry_delay(e: BaseException) -> float | None:
    m = _RETRY_RE.search(str(e))
    if m:
        return float(m.group(1))
    try:
        return float(getattr(getattr(e, "response", None), "headers", {}).get("retry-after"))
    except (TypeError, ValueError, AttributeError):
        return None


def cooldown_for(e: BaseException) -> tuple[float, str] | None:
    """(seconds to skip the provider, reason) for rate-limit / outage errors; None for other errors."""
    code, text = _status(e), str(e).lower()
    if code == 429 or "resource_exhausted" in text or "quota" in text or "rate limit" in text or "429" in text:
        delay = _retry_delay(e)
        return (min(delay, RATE_LIMIT_MAX_S) if delay else RATE_LIMIT_COOLDOWN_S), "rate limited / quota"
    if (code or 0) >= 500 or isinstance(e, (TimeoutError, asyncio.TimeoutError)) or any(
        w in text for w in ("timeout", "timed out", "unavailable", "overloaded", "deadline", "connect")
    ):
        return OUTAGE_COOLDOWN_S, "server error / timeout"
    return None


def note_failure(name: str, e: BaseException) -> None:
    """Start a cooldown for `name` if `e` looks like a rate limit or an outage."""
    if name == "bedrock":
        return    # bedrock.py keeps its own per-model breakers
    cd = cooldown_for(e)
    if cd:
        _cooldowns[name] = (time.monotonic() + cd[0], f"{type(e).__name__}: {cd[1]}")
        log.warning("%s cooling down for %.0fs (%s)", name, cd[0], cd[1])


def cooling(name: str, bedrock_model: str | None = None) -> float:
    """Seconds until `name` may be tried again (0 = ready)."""
    if name == "bedrock":
        return bedrock._remaining(bedrock_model or get_settings().bedrock_model)
    return max(_cooldowns.get(name, (0.0, ""))[0] - time.monotonic(), 0.0)


def cooldown_state() -> dict:
    out: dict = {}
    for name in ("gemini", "groq"):
        left = cooling(name)
        out[name] = {"cooling": left > 0}
        if left > 0:
            out[name].update(seconds_left=round(left), reason=_cooldowns[name][1])
    return out


def reset_cooldowns() -> None:
    _cooldowns.clear()


# ------------------------------------------------------------------ routing
def _order(multimodal: bool) -> list[str]:
    """Configured providers in preference order (cooldowns are handled by _first)."""
    s = get_settings()
    names = ["gemini", "bedrock", "groq"] if s.llm_primary == "gemini" else ["bedrock", "groq", "gemini"]
    ok = {
        "bedrock": True,
        "gemini": bool(s.gemini_api_key),
        "groq": bool(s.groq_api_key) and not multimodal,
    }
    return [n for n in names if ok[n]]


async def _first(calls: dict, order: list[str], bedrock_model: str | None = None, video: bool = False):
    """Try the ready providers in order; if all are cooling down try the one that recovers first."""
    ready = [n for n in order if cooling(n, bedrock_model) <= 0]
    if not ready and order:
        ready = [min(order, key=lambda n: cooling(n, bedrock_model))]
        log.warning("all AI providers are cooling down; trying %s anyway", ready[0])
    last: BaseException | None = None
    for i, name in enumerate(ready):
        timeout = VIDEO_TIMEOUT_S if video and name != "groq" else TIMEOUTS.get(name, 25.0)
        try:
            out = await asyncio.wait_for(calls[name](), timeout)
            log.debug("llm served by %s", name)
            return out
        except Exception as e:
            nxt = ready[i + 1] if i + 1 < len(ready) else "nothing"
            log.warning("%s failed, falling back to %s: %s: %s", name, nxt, type(e).__name__, e)
            diagnostics.record(f"llm:{name}", e)
            note_failure(name, e)
            last = e
    raise AllProvidersFailed(f"all AI providers failed ({', '.join(ready) or 'none configured'})") from last


async def generate_json(
    system: str, prompt: str, images: list[tuple[bytes, str]] | None = None,
    video: tuple[bytes, str] | None = None,
) -> dict:
    s = get_settings()
    calls = {
        "bedrock": lambda: bedrock.converse_json(system, prompt, images, video=video) if video
        else bedrock.converse_json(system, prompt, images),
        "groq": lambda: groq.generate_json(system, prompt),
        "gemini": lambda: gemini.generate_json(system, prompt, images, video=video) if video
        else gemini.generate_json(system, prompt, images),
    }
    model = (s.bedrock_video_model or s.bedrock_model) if video else s.bedrock_model
    return await _first(calls, _order(bool(images or video)), model, video=bool(video))


async def generate_text(system: str, prompt: str) -> str:
    async def gem() -> str:
        out = await gemini.generate_json(system + '\nReturn JSON: {"text": "..."}', prompt)
        return out.get("text", "")

    calls = {
        "bedrock": lambda: bedrock.converse_text(system, prompt, fast=True),
        "groq": lambda: groq.generate_text(system, prompt),
        "gemini": gem,
    }
    return await _first(calls, _order(False), get_settings().bedrock_fast_model)


# ------------------------------------------------------------------ self-test (/api/diag/ai)
async def selftest(timeout: float = 20.0) -> list[dict]:
    """One tiny real call per configured provider/model, in parallel. Never trips a breaker or cooldown."""
    s = get_settings()

    async def gemini_ping() -> str:
        await gemini.generate_json("Reply in JSON.", 'Return {"ok": true}')
        return ""

    async def one(provider: str, model: str, call) -> dict:
        t0 = time.perf_counter()
        row: dict = {"provider": provider, "model": model, "ok": False, "ms": 0, "error": ""}
        try:
            if provider == "gemini":
                row["model"] = await asyncio.wait_for(gemini.text_model(), timeout)
            await asyncio.wait_for(call(), timeout)
            row["ok"] = True
        except Exception as e:
            row["error"] = diagnostics.scrub(f"{type(e).__name__}: {e}")[:300]
        row["ms"] = round((time.perf_counter() - t0) * 1000)
        return row

    jobs = [
        one("bedrock", s.bedrock_model, lambda: bedrock.ping(s.bedrock_model)),
        one("bedrock-fast", s.bedrock_fast_model, lambda: bedrock.ping(s.bedrock_fast_model)),
    ]
    if s.bedrock_video_model:
        jobs.append(one("bedrock-video", s.bedrock_video_model, lambda: bedrock.ping(s.bedrock_video_model)))
    if s.gemini_api_key:
        jobs.append(one("gemini", s.gemini_model, gemini_ping))
    if s.groq_api_key:
        jobs.append(one("groq", s.groq_model, lambda: groq.generate_text("Be brief.", "Reply with the word: ok")))
    return list(await asyncio.gather(*jobs))
