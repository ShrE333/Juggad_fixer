"""Groq (OpenAI-compatible, free tier): text LLM, vision LLM (image_url content) and Whisper speech-to-text."""

from __future__ import annotations

import base64
import io
import logging
import re

import httpx
from PIL import Image

from app.ai.jsonutil import parse_json
from app.config import get_settings

log = logging.getLogger(__name__)
_disabled: set[str] = set()      # models that answered 404 (they don't exist): skipped for the process lifetime
_http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0))

MAX_IMAGES = 4                   # the vision models take a handful of images per request
RATE_LIMIT_COOLDOWN_S = 30.0
RATE_LIMIT_MAX_S = 3600.0        # a free-tier daily token cap can ask for much longer than a minute
OUTAGE_COOLDOWN_S = 10.0
_JSON_HINT = "\nReturn ONLY valid JSON, no prose, no code fences."
_TRY_AGAIN = re.compile(r"try again in\s*(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:(\d+(?:\.\d+)?)s)?", re.I)

# Whisper reports language NAMES ("hindi"); Transcribe/Sarvam and the rest of the app use BCP-47.
_LANG_NAMES = {
    "english": "en-IN", "hindi": "hi-IN", "tamil": "ta-IN", "telugu": "te-IN", "marathi": "mr-IN",
    "bengali": "bn-IN", "gujarati": "gu-IN", "kannada": "kn-IN", "malayalam": "ml-IN", "punjabi": "pa-IN",
    "urdu": "ur-IN", "odia": "od-IN", "oriya": "od-IN", "assamese": "as-IN",
}
_LANG_CODES = {"en", "hi", "ta", "te", "mr", "bn", "gu", "kn", "ml", "pa", "ur", "od", "or", "as"}


def model_disabled(model: str) -> bool:
    return model in _disabled


def to_bcp47(language: str | None) -> str | None:
    """Whisper language ('hindi', 'hi', 'hi-IN') -> 'hi-IN'; None for anything unknown."""
    lang = (language or "").strip().lower().replace("_", "-")
    if not lang:
        return None
    if lang in _LANG_NAMES:
        return _LANG_NAMES[lang]
    base = lang.split("-")[0]
    if base in _LANG_CODES:
        return "od-IN" if base == "or" else f"{base}-IN"
    return None


def cooldown_for(e: BaseException) -> tuple[float, str] | None:
    """(seconds to skip Groq, reason) for a 429 (honours retry-after / 'try again in 1m2s') or an outage."""
    resp = getattr(e, "response", None)
    code = getattr(resp, "status_code", None)
    text = str(e).lower()
    if code == 429 or "rate limit" in text or "429" in text:
        delay = None
        try:
            delay = float(resp.headers.get("retry-after"))
        except (TypeError, ValueError, AttributeError):
            m = _TRY_AGAIN.search(getattr(resp, "text", "") or str(e))
            if m and any(m.groups()):
                h, mi, sec = (float(x or 0) for x in m.groups())
                delay = h * 3600 + mi * 60 + sec
        return min(delay or RATE_LIMIT_COOLDOWN_S, RATE_LIMIT_MAX_S), "rate limited"
    if (isinstance(code, int) and code >= 500) or isinstance(e, (TimeoutError, httpx.TimeoutException, httpx.ConnectError)):
        return OUTAGE_COOLDOWN_S, "server error / timeout"
    return None


def _data_url(data: bytes, mime: str) -> str:
    """base64 data URL; large photos are shrunk to a JPEG (Groq caps request size)."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        if len(data) > 1_500_000 or max(img.size) > 1600:
            img = img.convert("RGB")
            img.thumbnail((1600, 1600))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=85)
            data, mime = buf.getvalue(), "image/jpeg"
    except Exception:
        pass
    return f"data:{(mime or 'image/jpeg').split(';')[0]};base64,{base64.b64encode(data).decode()}"


def sample_images(images: list[tuple[bytes, str]], n: int = MAX_IMAGES) -> list[tuple[bytes, str]]:
    """At most n images, evenly spread (keeps the first and the last)."""
    if len(images) <= n:
        return list(images)
    step = (len(images) - 1) / (n - 1)
    return [images[round(i * step)] for i in range(n)]


async def _chat(model: str, messages: list[dict], json_mode: bool, temperature: float, probe: bool = False) -> str:
    """One chat completion. `probe=True` (self-test) never disables a model."""
    s = get_settings()
    if model in _disabled and not probe:
        raise RuntimeError(f"groq model {model!r} is disabled (it returned 404)")
    body: dict = {"model": model, "messages": messages, "temperature": temperature}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {s.groq_api_key}"}
    r = await _http.post(f"{s.groq_base_url}/chat/completions", headers=headers, json=body)
    if r.status_code == 400 and json_mode and "response_format" in r.text:
        body.pop("response_format")     # e.g. a vision model without JSON mode: ask in the prompt, parse the text
        r = await _http.post(f"{s.groq_base_url}/chat/completions", headers=headers, json=body)
    if r.status_code == 404 and not probe:    # the model name is gone - retrying can't help
        _disabled.add(model)
        log.warning("Groq model %r returned 404 (does not exist) and is disabled until restart: "
                    "set GROQ_SEARCH_MODEL to a valid model or leave it empty", model)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


async def generate_json(system: str, prompt: str, temperature: float = 0.2) -> dict:
    text = await _chat(
        get_settings().groq_model,
        [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        json_mode=True,
        temperature=temperature,
    )
    return parse_json(text)


async def generate_vision_json(
    system: str, prompt: str, images: list[tuple[bytes, str]], temperature: float = 0.2,
) -> dict:
    """JSON answer from Groq's vision model (images as base64 data URLs)."""
    content: list[dict] = [{"type": "image_url", "image_url": {"url": _data_url(b, m)}}
                           for b, m in sample_images(images)]
    content.append({"type": "text", "text": prompt})
    text = await _chat(
        get_settings().groq_vision_model,
        [{"role": "system", "content": system + _JSON_HINT}, {"role": "user", "content": content}],
        json_mode=True, temperature=temperature,
    )
    return parse_json(text)


async def generate_text(system: str, prompt: str, temperature: float = 0.3, model: str | None = None,
                        probe: bool = False) -> str:
    return await _chat(
        model or get_settings().groq_model,
        [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        json_mode=False,
        temperature=temperature,
        probe=probe,
    )


async def ping_vision(image: tuple[bytes, str]) -> str:
    """Self-test: the vision model looks at one tiny image. Never disables a model."""
    content = [{"type": "image_url", "image_url": {"url": _data_url(*image)}},
               {"type": "text", "text": "Reply with the word: ok"}]
    return await _chat(get_settings().groq_vision_model, [{"role": "user", "content": content}],
                       json_mode=False, temperature=0.0, probe=True)


async def web_answer(prompt: str) -> str:
    """Groq compound model has built-in web search - used as a warranty-lookup fallback."""
    return await _chat(
        get_settings().groq_search_model, [{"role": "user", "content": prompt}], json_mode=False, temperature=0.1
    )


async def speech_to_text(audio: bytes, mime: str = "audio/ogg") -> tuple[str, str | None]:
    """Whisper on Groq. Returns (transcript, BCP-47 language such as 'hi-IN', or None when unknown)."""
    s = get_settings()
    mime = (mime or "audio/ogg").split(";")[0].strip()
    ext = mime.split("/")[-1].replace("mpeg", "mp3").replace("x-", "") or "ogg"
    r = await _http.post(
        f"{s.groq_base_url}/audio/transcriptions",
        headers={"Authorization": f"Bearer {s.groq_api_key}"},
        files={"file": (f"voice.{ext}", audio, mime)},
        data={"model": s.groq_stt_model, "response_format": "verbose_json", "temperature": "0"},
    )
    r.raise_for_status()
    j = r.json()
    return (j.get("text") or "").strip(), to_bcp47(j.get("language"))


async def list_models() -> list[str]:
    """Model ids this key can use (a cheap, free self-test of the key and of groq_stt_model)."""
    s = get_settings()
    r = await _http.get(f"{s.groq_base_url}/models", headers={"Authorization": f"Bearer {s.groq_api_key}"})
    r.raise_for_status()
    return [m.get("id", "") for m in r.json().get("data", [])]
