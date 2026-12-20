"""Model routing: provider LADDERS (free-plan friendly).

Settings hold a comma list per kind of turn - text_ladder (text only), vision_ladder (photos), video_ladder
(video clips) and watch_ladder (the live-call camera watcher). Entries are tried in order:

  groq         Groq text model (settings.groq_model)               text
  groq-vision  Groq vision model (settings.groq_vision_model)      photos (OpenAI-style image_url)
  gemma        Gemma on the Gemini API key (settings.gemma_model)  text + photos, no system prompt / JSON mode
  gemini-lite  the "flash-lite" Gemini model                       text + photos + video
  gemini       the main Gemini model                               text + photos + video
  bedrock      Amazon Bedrock Converse (skipped if bedrock_enabled is false or its breaker is open)

If every video provider fails, 3-4 frames are sampled from the clip and the turn goes through the vision ladder.
settings.llm_primary="gemini" (legacy) moves the Gemini entries to the front of the text and vision ladders.

Reliability rules (why this file is more than a for-loop):
  * a provider that just failed with a rate limit / outage is "cooling down" and is skipped for a while
    (Groq here, Bedrock in bedrock.py, Gemini/Gemma PER MODEL in gemini.py) so every call doesn't wait on a
    provider known to be failing - a free-tier daily quota keeps it out for hours, not seconds;
  * unconfigured providers (no key / empty model) are skipped;
  * every call has a per-provider timeout, so one hung call can't eat the whole budget;
  * when EVERY provider is cooling down we still try the one that recovers first, rather than fail instantly;
  * only when all providers fail do we raise AllProvidersFailed (the WhatsApp layer shows "overloaded").
"""

from __future__ import annotations

import asyncio
import io
import logging
import re
import time

from PIL import Image

from app import diagnostics
from app.ai import bedrock, gemini, groq, media
from app.config import get_settings

log = logging.getLogger(__name__)

NAMES = ("groq", "groq-vision", "gemma", "gemini-lite", "gemini", "bedrock")
TIMEOUTS = {"bedrock": 25.0, "gemini": 25.0, "gemini-lite": 25.0, "gemma": 25.0, "groq": 15.0, "groq-vision": 20.0}
VIDEO_TIMEOUT_S = 60.0           # video analysis legitimately takes longer
RATE_LIMIT_COOLDOWN_S = 30.0
RATE_LIMIT_MAX_S = 60.0
OUTAGE_COOLDOWN_S = 10.0
VIDEO_FRAMES = 4
FRAMES_NOTE = ("\n\n(These images are frames sampled from a video the user sent, in time order. "
               "Judge the motion, sound and behaviour as far as stills allow.)")
_cooldowns: dict[str, tuple[float, str]] = {}    # groq / groq-vision -> (monotonic until, reason)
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
    if name in ("groq", "groq-vision"):
        cd = groq.cooldown_for(e)
        if cd:
            _cooldowns[name] = (time.monotonic() + cd[0], f"{type(e).__name__}: {cd[1]}")
            log.warning("%s cooling down for %.0fs (%s)", name, cd[0], cd[1])
    elif name in ("gemma", "gemini-lite", "gemini") and isinstance(e, (TimeoutError, asyncio.TimeoutError)):
        model = _model_for(name)     # gemini.py notes its own errors; only OUR timeout cancels it before it can
        if model:
            gemini.note_failure(model, e)
    # bedrock.py keeps its own per-model breakers


def cooling(name: str, bedrock_model: str | None = None) -> float:
    """Seconds until `name` may be tried again (0 = ready). "gemini" = 0 while ANY Gemini text model is usable."""
    if name == "bedrock":
        return bedrock._remaining(bedrock_model or get_settings().bedrock_model)
    if name == "gemini":
        return gemini.cooling_left()
    return max(_cooldowns.get(name, (0.0, ""))[0] - time.monotonic(), 0.0)


def _entry_cooling(name: str, bedrock_model: str | None = None) -> float:
    """Like cooling(), but "gemini" / "gemini-lite" / "gemma" mean exactly that one model."""
    if name in ("gemma", "gemini-lite", "gemini"):
        return gemini.model_cooling(_model_for(name))
    return cooling(name, bedrock_model)


def cooldown_state() -> dict:
    out: dict = {}
    for name in ("groq", "groq-vision"):
        left = cooling(name)
        out[name] = {"cooling": left > 0}
        if left > 0:
            out[name].update(seconds_left=round(left), reason=_cooldowns[name][1])
    left = gemini.cooling_left()
    out["gemini"] = {"cooling": left > 0, "models": gemini.cooldown_state()}
    if left > 0:
        out["gemini"]["seconds_left"] = round(left)
    return out


def reset_cooldowns() -> None:
    _cooldowns.clear()
    gemini.reset_cooldowns()


# ------------------------------------------------------------------ ladders
def parse_ladder(raw: str) -> list[str]:
    """'groq, gemma' -> ['groq', 'gemma'] (lower-cased, de-duplicated, unknown names dropped)."""
    out: list[str] = []
    for n in (raw or "").split(","):
        n = n.strip().lower()
        if not n:
            continue
        if n not in NAMES:
            log.warning("unknown AI provider %r in a ladder setting is ignored (known: %s)", n, ", ".join(NAMES))
        elif n not in out:
            out.append(n)
    return out


def ladder(kind: str) -> list[str]:
    """The configured ladder for kind in text / vision / video / watch (before skipping unusable entries)."""
    s = get_settings()
    names = parse_ladder({"text": s.text_ladder, "vision": s.vision_ladder, "video": s.video_ladder,
                          "watch": s.watch_ladder}[kind])
    if s.llm_primary.strip().lower() == "gemini" and kind in ("text", "vision"):
        names = [n for n in names if n.startswith("gemini")] + [n for n in names if not n.startswith("gemini")]
    return names


def _model_for(name: str) -> str:
    s = get_settings()
    if name == "groq":
        return s.groq_model.strip()
    if name == "groq-vision":
        return s.groq_vision_model.strip()
    if name == "gemma":
        return s.gemma_model.strip()
    if name == "gemini":
        return _resolved("text", s.gemini_model.strip())
    if name == "gemini-lite":
        return _resolved("lite", s.gemini_lite_model.strip())
    return ""


def _resolved(kind: str, configured: str) -> str:
    return gemini._resolved.get(kind, configured)


def _capable(name: str, kind: str) -> bool:
    """Can this provider take this kind of turn (text / vision / video)?"""
    if name == "groq":
        return kind == "text"
    if name == "groq-vision":
        return kind in ("text", "vision")
    if name == "gemma":
        return kind != "video"
    return True


def _configured(name: str) -> bool:
    s = get_settings()
    if name in ("groq", "groq-vision"):
        model = _model_for(name)
        return bool(s.groq_api_key and model and not groq.model_disabled(model))
    if name == "gemma":
        return bool(s.gemini_api_key and s.gemma_model.strip())
    if name == "gemini-lite":     # "off" = disabled; "" after resolving = this key has no flash-lite model
        return bool(s.gemini_api_key) and s.gemini_lite_model.strip().lower() != "off"             and gemini._resolved.get("lite", "?") != ""
    if name == "gemini":
        return bool(s.gemini_api_key)
    if name == "bedrock":
        return bool(s.bedrock_enabled)
    return False


def usable(kind: str, names: list[str] | None = None) -> list[str]:
    """The ladder entries that can serve this kind of turn and are configured (cooldowns aside)."""
    base = "vision" if kind == "watch" else kind
    return [n for n in (names if names is not None else ladder(kind)) if _capable(n, base) and _configured(n)]


def ladders_state() -> dict:
    """For /api/diag: the parsed ladders and which entries are usable / ready right now."""
    out: dict = {}
    for kind in ("text", "vision", "video", "watch"):
        use = usable(kind)
        out[kind] = {"ladder": ladder(kind), "usable": use,
                     "ready": [n for n in use if _entry_cooling(n, _bedrock_model(kind)) <= 0]}
    out["bedrock_enabled"] = get_settings().bedrock_enabled
    return out


def _bedrock_model(kind: str, fast: bool = False) -> str:
    s = get_settings()
    if kind == "video":
        return s.bedrock_video_model or s.bedrock_model
    return s.bedrock_fast_model if fast or kind == "watch" else s.bedrock_model


# ------------------------------------------------------------------ routing
async def _try(kind: str, names: list[str], make, bedrock_model: str, timeout: float | None = None,
               force: bool = True):
    """Try the usable, ready entries in order. If all are cooling down, try the one that recovers first
    (unless force=False). Raises AllProvidersFailed only when every attempt failed."""
    avail = usable(kind, names)
    ready = [n for n in avail if _entry_cooling(n, bedrock_model) <= 0]
    if not ready and avail and force:
        ready = [min(avail, key=lambda n: _entry_cooling(n, bedrock_model))]
        log.warning("all %s AI providers are cooling down; trying %s anyway", kind, ready[0])
    last: BaseException | None = None
    for i, name in enumerate(ready):
        t = timeout or (VIDEO_TIMEOUT_S if kind == "video" and not name.startswith("groq") else TIMEOUTS.get(name, 25.0))
        try:
            out = await asyncio.wait_for(make(name), t)
            log.info("llm %s served by %s", kind, name)
            return out
        except Exception as e:
            nxt = ready[i + 1] if i + 1 < len(ready) else "nothing"
            log.warning("%s failed, falling back to %s: %s: %s", name, nxt, type(e).__name__, str(e)[:200])
            diagnostics.record(f"llm:{name}", e)
            note_failure(name, e)
            last = e
    raise AllProvidersFailed(f"all AI providers failed ({', '.join(ready) or 'none configured'})") from last


def _json_call(system, prompt, images, video, temperature, fast):
    extra = {} if temperature is None else {"temperature": temperature}

    def make(name: str):
        if name == "groq":
            return groq.generate_json(system, prompt, **extra)
        if name == "groq-vision":
            return groq.generate_vision_json(system, prompt, images or [], **extra)
        if name in ("gemma", "gemini-lite", "gemini"):
            tier = {"gemma": "gemma", "gemini-lite": "lite", "gemini": "main"}[name]
            kw = {"video": video} if video else {}
            return gemini.generate_json(system, prompt, images, tier=tier, **extra, **kw)
        kw = {"video": video} if video else {}
        if fast:
            kw["fast"] = True
        return bedrock.converse_json(system, prompt, images, **extra, **kw)

    return make


async def _dispatch(kind: str, names: list[str], system: str, prompt: str, images, video=None,
                    temperature: float | None = None, fast: bool = False, timeout: float | None = None,
                    force: bool = True) -> dict:
    return await _try(kind, names, _json_call(system, prompt, images, video, temperature, fast),
                      _bedrock_model(kind, fast), timeout=timeout, force=force)


async def generate_json(
    system: str, prompt: str, images: list[tuple[bytes, str]] | None = None,
    video: tuple[bytes, str] | None = None,
) -> dict:
    if video:
        try:
            return await _dispatch("video", ladder("video"), system, prompt, images, video, force=False)
        except AllProvidersFailed as e:
            log.warning("no provider could take the video (%s); using %d sampled frames instead",
                        e.__cause__ or e, VIDEO_FRAMES)
            try:
                frames = await media.extract_frames(video[0], VIDEO_FRAMES)
            except Exception as fe:
                diagnostics.record("llm:frames", fe)
                raise e
            images = [*(images or []), *[(f, "image/jpeg") for f in frames]]
            prompt += FRAMES_NOTE
    kind = "vision" if images else "text"
    return await _dispatch(kind, ladder(kind), system, prompt, images)


async def watch_json(system: str, prompt: str, images: list[tuple[bytes, str]]) -> dict:
    """The camera watcher's vision check: watch_ladder, fast/cheap, deterministic. Never retries a cooling
    provider (the watcher itself retries on its own schedule)."""
    return await _dispatch("watch", ladder("watch"), system, prompt, images, temperature=0.0, fast=True,
                           timeout=12.0, force=False)


async def generate_text(system: str, prompt: str) -> str:
    def make(name: str):
        if name == "groq":
            return groq.generate_text(system, prompt)
        if name == "groq-vision":
            return groq.generate_text(system, prompt, model=get_settings().groq_vision_model)
        if name == "bedrock":
            return bedrock.converse_text(system, prompt, fast=True)
        tier = {"gemma": "gemma", "gemini-lite": "lite", "gemini": "main"}[name]

        async def gem() -> str:
            out = await gemini.generate_json(system + '\nReturn JSON: {"text": "..."}', prompt, tier=tier)
            return out.get("text", "")
        return gem()

    return await _try("text", ladder("text"), make, get_settings().bedrock_fast_model)


# ------------------------------------------------------------------ self-test (/api/diag/ai)
def _tiny_jpeg() -> tuple[bytes, str]:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 40, 40)).save(buf, "JPEG")
    return buf.getvalue(), "image/jpeg"


async def selftest(timeout: float = 20.0) -> list[dict]:
    """One tiny real call per configured ladder entry, in parallel (identical pings are shared between roles).
    Vision entries are pinged with a 32x32 JPEG. Never trips a breaker or cooldown."""
    image = _tiny_jpeg()
    pings: dict[tuple, asyncio.Future] = {}

    async def timed(call) -> dict:
        t0 = time.perf_counter()
        row: dict = {"ok": False, "ms": 0, "error": ""}
        try:
            await asyncio.wait_for(call(), timeout)
            row["ok"] = True
        except Exception as e:
            row["error"] = diagnostics.scrub(f"{type(e).__name__}: {e}")[:300]
        row["ms"] = round((time.perf_counter() - t0) * 1000)
        return row

    def ping_call(name: str, model: str, img: bool):
        if name in ("groq", "groq-vision"):
            if img:
                return lambda: groq.ping_vision(image)
            return lambda: groq.generate_text("Be brief.", "Reply with the word: ok", model=model, probe=True)
        if name == "bedrock":
            return lambda: bedrock.ping(model)
        return lambda: gemini.ping(model, image) if img else gemini.ping(model)

    async def row_for(role: str, name: str) -> dict | None:
        img = role in ("vision", "watch") and name != "bedrock"
        label = {"provider": name, "role": f"{role}:{name}", "model": "", "ok": False, "ms": 0, "error": ""}
        try:
            if name == "gemini":
                model = await asyncio.wait_for(gemini.text_model(), timeout)
            elif name == "gemini-lite":
                model = await asyncio.wait_for(gemini.lite_model(), timeout)
            elif name == "bedrock":
                model = _bedrock_model(role)
            else:
                model = _model_for(name)
        except Exception as e:
            return {**label, "error": diagnostics.scrub(f"{type(e).__name__}: {e}")[:300]}
        if not model:
            return None     # no such model (lite disabled / not available for this key)
        label["model"] = model
        key = (name, model, img)
        if key not in pings:
            pings[key] = asyncio.ensure_future(timed(ping_call(name, model, img)))
        return {**label, **(await pings[key])}

    jobs = [row_for(role, name) for role in ("text", "vision", "video", "watch") for name in usable(role)]
    return [r for r in await asyncio.gather(*jobs) if r]
