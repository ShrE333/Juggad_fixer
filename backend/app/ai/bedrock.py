"""Amazon Bedrock: Converse API (vision + text) and Nova Canvas image generation.

boto3 is synchronous, so every call runs in a worker thread. A credentials/access failure opens a
5-minute circuit breaker so callers fall back to other providers instantly (locally there are no AWS
credentials and boto's IMDS probing is slow).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import time
from functools import lru_cache

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
from PIL import Image

from app.ai.jsonutil import parse_json
from app.config import get_settings

log = logging.getLogger(__name__)

BREAKER_SECONDS = 300
_MAX_BYTES = 3_500_000
_MAX_SIDE = 4096
_FORMATS = {"image/jpeg": "jpeg", "image/jpg": "jpeg", "image/png": "png", "image/webp": "webp", "image/gif": "gif"}
_VIDEO_FORMATS = {"video/mp4": "mp4", "video/quicktime": "mov", "video/webm": "webm",
                  "video/x-matroska": "mkv", "video/3gpp": "three_gp", "video/x-flv": "flv", "video/mpeg": "mpeg"}
_NEGATIVE = "text, letters, watermark, blurry, distorted hands, gore"
_breaker_until = 0.0


@lru_cache
def client(service: str, region: str):
    cfg = Config(retries={"mode": "adaptive", "max_attempts": 3}, read_timeout=90, connect_timeout=5)
    return boto3.client(service, region_name=region, config=cfg)


def available() -> bool:
    return time.monotonic() >= _breaker_until


def _trip(e: Exception) -> None:
    """Open the breaker for errors that won't fix themselves (no creds, no model access)."""
    global _breaker_until
    fatal = isinstance(e, NoCredentialsError)
    if isinstance(e, ClientError):
        err = e.response.get("Error", {})
        code, msg = err.get("Code", ""), err.get("Message", "").lower()
        fatal = code in ("AccessDeniedException", "UnrecognizedClientException", "ExpiredTokenException") or (
            code == "ValidationException" and ("access" in msg or "not authorized" in msg)
        )
    if fatal:
        _breaker_until = time.monotonic() + BREAKER_SECONDS
        log.warning("bedrock unavailable for %ss: %s", BREAKER_SECONDS, e)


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


async def _converse(req: dict) -> str:
    if not available():
        raise RuntimeError("bedrock circuit breaker open")
    try:
        c = client("bedrock-runtime", get_settings().bedrock_region_name)
        resp = await asyncio.to_thread(lambda: c.converse(**req))
    except (BotoCoreError, ClientError) as e:
        _trip(e)
        raise
    for block in resp["output"]["message"]["content"]:
        if "text" in block:
            return block["text"]
    raise RuntimeError("bedrock returned no text")


async def converse_json(
    system: str, prompt: str, images: list[tuple[bytes, str]] | None = None,
    temperature: float = 0.2, fast: bool = False,
) -> dict:
    req = _request(system, prompt, images, temperature, fast, "\nReturn ONLY valid JSON, no prose, no code fences.")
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
