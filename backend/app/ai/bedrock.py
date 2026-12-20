"""Amazon Bedrock: Converse API (vision + text) and Nova Canvas image generation.

boto3 is synchronous, so every call runs in a worker thread. Circuit breakers are keyed by MODEL id, so
a broken video model can't disable the text model:
  * configuration errors (bad/unknown model id, no access, bad credentials) open a 10-minute breaker -
    they never fix themselves, and retrying only adds latency before the fallback provider;
  * throttling / quota errors open a 30-second breaker, so a burst doesn't make every call wait on Bedrock.
Credential-level errors (no/expired/unrecognised credentials) and an account-level block ("Operation not
allowed") apply to every model, so they use the "*" key.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
from PIL import Image

from app.ai.jsonutil import parse_json
from app.config import get_settings

log = logging.getLogger(__name__)

CONFIG_BREAKER_S = 600
THROTTLE_BREAKER_S = 30
_CONFIG_CODES = {
    "ValidationException", "ResourceNotFoundException", "AccessDeniedException", "UnrecognizedClientException",
    "ExpiredTokenException", "ModelNotReadyException",
}
_GLOBAL_CODES = {"UnrecognizedClientException", "ExpiredTokenException"}   # credentials: every model is affected
_THROTTLE_CODES = {"ThrottlingException", "ServiceQuotaExceededException", "TooManyRequestsException"}
# A ValidationException is usually a bad *request* (oversized photo, odd video) - one user's input must not
# switch the model off for everyone. Only these phrasings mean the model itself is misconfigured.
_MODEL_CONFIG_HINTS = ("model identifier", "on-demand throughput", "inference profile", "access to the model",
                       "don't have access", "not authorized", "model is not", "end of its life", "legacy")
_MAX_BYTES = 3_500_000
_MAX_SIDE = 4096
_FORMATS = {"image/jpeg": "jpeg", "image/jpg": "jpeg", "image/png": "png", "image/webp": "webp", "image/gif": "gif"}
_VIDEO_FORMATS = {"video/mp4": "mp4", "video/quicktime": "mov", "video/webm": "webm",
                  "video/x-matroska": "mkv", "video/3gpp": "three_gp", "video/x-flv": "flv", "video/mpeg": "mpeg"}
_NEGATIVE = "text, letters, watermark, blurry, distorted hands, gore"
_breakers: dict[str, tuple[float, str]] = {}   # model id (or '*') -> (monotonic until, reason)


@lru_cache
def client(service: str, region: str):
    cfg = Config(retries={"mode": "adaptive", "max_attempts": 3}, read_timeout=90, connect_timeout=5)
    return boto3.client(service, region_name=region, config=cfg)


def _remaining(model: str) -> float:
    now = time.monotonic()
    return max((_breakers.get(k, (0.0, ""))[0] - now for k in ("*", model)), default=0.0)


def available(model: str | None = None) -> bool:
    """True when `model` (default: the main model) isn't behind an open breaker."""
    return _remaining(model or get_settings().bedrock_model) <= 0


def reset_breakers() -> None:
    _breakers.clear()


def _trip(model: str, e: Exception) -> None:
    """Open a breaker for errors that won't fix themselves (config) or need a short breather (throttling)."""
    code = ""
    if isinstance(e, NoCredentialsError):
        code = "NoCredentialsError"
    elif isinstance(e, ClientError):
        code = e.response.get("Error", {}).get("Code", "")
    account_blocked = code == "ValidationException" and "operation not allowed" in str(e).lower()
    if code == "ValidationException" and not account_blocked and not any(h in str(e).lower() for h in _MODEL_CONFIG_HINTS):
        return  # a bad request, not a broken model: fall through to the next provider, no breaker
    if code == "NoCredentialsError" or code in _CONFIG_CODES:
        seconds = CONFIG_BREAKER_S
    elif code in _THROTTLE_CODES:
        seconds = THROTTLE_BREAKER_S
    else:
        return
    key = "*" if code == "NoCredentialsError" or code in _GLOBAL_CODES or account_blocked else model
    _breakers[key] = (time.monotonic() + seconds, f"{code}: {str(e)[:160]}")
    log.warning("bedrock %s unavailable for %ss: %s", key if key != "*" else "(all models)", seconds, e)


def breaker_state() -> dict:
    """Diagnostics: every configured model's breaker, plus any tripped one (and the global '*')."""
    s = get_settings()
    roles = {s.bedrock_model: "main", s.bedrock_fast_model: "fast"}
    if s.bedrock_video_model:
        roles[s.bedrock_video_model] = "video"
    now, wall = time.monotonic(), datetime.now(timezone.utc)
    out: dict = {}
    for model in dict.fromkeys([*roles, *_breakers]):
        left = max(_breakers.get(model, (0.0, ""))[0] - now, 0.0)
        info: dict = {"open": left > 0, "role": roles.get(model, "-")}
        if left > 0:
            info.update(reason=_breakers[model][1], seconds_left=round(left),
                        until=(wall + timedelta(seconds=left)).isoformat(timespec="seconds"))
        out[model] = info
    return out


def _prepare_image(data: bytes, mime: str) -> tuple[bytes, str]:
    """(bytes, bedrock format). Re-encode to JPEG <= 2048 px when too big or an unsupported format."""
    fmt = _FORMATS.get((mime or "").split(";")[0].strip().lower())
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        if fmt:
            return data, fmt
        raise
    if fmt and len(data) <= _MAX_BYTES and max(img.size) <= _MAX_SIDE:
        return data, fmt
    img = img.convert("RGB")
    img.thumbnail((2048, 2048))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue(), "jpeg"


def _request(system: str, prompt: str, images, temperature: float, fast: bool, suffix: str, video=None) -> dict:
    s = get_settings()
    content: list[dict] = []
    for data, mime in images or []:
        b, f = _prepare_image(data, mime)
        content.append({"image": {"format": f, "source": {"bytes": b}}})
    if video:
        data, mime = video
        fmt = _VIDEO_FORMATS.get((mime or "").split(";")[0].strip().lower(), "mp4")
        content.append({"video": {"format": fmt, "source": {"bytes": data}}})
    content.append({"text": prompt})
    # Claude models on Bedrock reject video blocks; Amazon Nova accepts them.
    model = (s.bedrock_video_model or s.bedrock_model) if video else (s.bedrock_fast_model if fast else s.bedrock_model)
    return {
        "modelId": model,
        "messages": [{"role": "user", "content": content}],
        "system": [{"text": system + suffix}],
        "inferenceConfig": {"temperature": temperature, "maxTokens": 4096},
    }


async def _converse(req: dict, probe: bool = False) -> str:
    """One Converse call. `probe=True` (the /api/diag/ai self-test) ignores and never trips breakers."""
    model = req["modelId"]
    if not probe and _remaining(model) > 0:
        raise RuntimeError(f"bedrock circuit breaker open for {model}: {(_breakers.get(model) or _breakers['*'])[1]}")
    try:
        c = client("bedrock-runtime", get_settings().bedrock_region_name)
        resp = await asyncio.to_thread(lambda: c.converse(**req))
    except (BotoCoreError, ClientError) as e:
        if not probe:
            _trip(model, e)
        raise
    for block in resp["output"]["message"]["content"]:
        if "text" in block:
            return block["text"]
    raise RuntimeError("bedrock returned no text")


async def ping(model: str) -> str:
    """Tiny real call to `model` for the self-test (text-only, so it works for video models too)."""
    req = {"modelId": model, "messages": [{"role": "user", "content": [{"text": "Reply with the word: ok"}]}],
           "inferenceConfig": {"temperature": 0.0, "maxTokens": 16}}
    return await _converse(req, probe=True)


async def converse_json(
    system: str, prompt: str, images: list[tuple[bytes, str]] | None = None,
    temperature: float = 0.2, fast: bool = False, video: tuple[bytes, str] | None = None,
) -> dict:
    req = _request(system, prompt, images, temperature, fast,
                   "\nReturn ONLY valid JSON, no prose, no code fences.", video)
    return parse_json(await _converse(req))


async def converse_text(system: str, prompt: str, temperature: float = 0.3, fast: bool = True) -> str:
    return (await _converse(_request(system, prompt, None, temperature, fast, ""))).strip()


def _normalize_reference(data: bytes) -> bytes:
    """Nova Canvas wants RGB, 320-2048 px per side, aspect <= 4:1; sides are rounded to x16."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    if w > 4 * h:
        nw = 4 * h
        img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    elif h > 4 * w:
        nh = 4 * w
        img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    w, h = img.size
    scale = 1.0
    if max(w, h) > 2048:
        scale = 2048 / max(w, h)
    elif min(w, h) < 320:
        scale = 320 / min(w, h)
    w, h = round(w * scale), round(h * scale)
    w = min(2048, max(320, w // 16 * 16))
    h = min(2048, max(320, h // 16 * 16))
    img = img.resize((w, h), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _canvas_body(prompt: str, ref_b64: str | None, seed: int) -> dict:
    text = prompt[:1024]
    body: dict = {
        "imageGenerationConfig": {
            "numberOfImages": 1, "width": 768, "height": 768, "cfgScale": 7.0, "seed": seed, "quality": "standard",
        }
    }
    if ref_b64:
        body["taskType"] = "IMAGE_VARIATION"
        body["imageVariationParams"] = {
            "text": text, "images": [ref_b64], "similarityStrength": 0.7, "negativeText": _NEGATIVE,
        }
    else:
        body["taskType"] = "TEXT_IMAGE"
        body["textToImageParams"] = {"text": text, "negativeText": _NEGATIVE}
    return body


def _invoke_canvas(body: dict) -> bytes:
    s = get_settings()
    c = client("bedrock-runtime", s.bedrock_image_region)
    resp = c.invoke_model(
        modelId=s.bedrock_image_model, body=json.dumps(body), accept="application/json", contentType="application/json"
    )
    payload = json.loads(resp["body"].read())
    if payload.get("error") or not payload.get("images"):
        raise RuntimeError(payload.get("error") or "no image returned")
    return base64.b64decode(payload["images"][0])


async def generate_image(prompt: str, reference: tuple[bytes, str] | None = None, seed: int = 7) -> bytes | None:
    """PNG bytes, or None on any failure (never raises) - Canvas may refuse prompts via moderation."""
    bodies: list[dict] = []
    try:
        if reference:
            ref = await asyncio.to_thread(_normalize_reference, reference[0])
            bodies.append(_canvas_body(prompt, base64.b64encode(ref).decode(), seed))
    except Exception as e:
        log.warning("reference image unusable, text-only illustration: %s", e)
    bodies.append(_canvas_body(prompt, None, seed))
    for body in bodies:
        try:
            return await asyncio.to_thread(_invoke_canvas, body)
        except Exception as e:
            log.warning("nova canvas %s failed: %s", body["taskType"], e)
    return None
