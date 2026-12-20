"""Illustration images: walks `settings.image_ladder`; unconfigured providers are skipped.

  bedrock       Nova Canvas (paid AWS plan only); edits the user's photo
  gemini-image  Nano Banana via the Gemini API (needs a PAID key and GEMINI_IMAGE_MODEL); edits the user's photo
  cloudflare    Workers AI FLUX (free daily allowance; CF_ACCOUNT_ID + CF_API_TOKEN); text prompt only
  pollinations  keyless free tier; text prompt only

Pollinations' keyless free tier allows ONE image every ~45 s per network (HTTP 402 "FREE_LIMIT"), so when it is
all that is left a guide gets only its cover illustrated (see `budget()`); POLLINATIONS_API_KEY lifts the limit.

Never raises; returns PNG bytes or None. Cloudflare and Pollinations are text-to-image only, so the user's photo
and any personal data are never sent to them - the reference photo goes to Bedrock / Gemini alone.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import re
import time
from urllib.parse import quote

import httpx
from PIL import Image

from app.ai import bedrock
from app.config import get_settings

log = logging.getLogger(__name__)

POLLINATIONS_URL = "https://image.pollinations.ai/prompt/"
POLLINATIONS_TIMEOUT_S = 45.0
PROMPT_MAX_CHARS = 600
COOLDOWN_S = 60.0
QUOTA_COOLDOWN_S = 3600.0
CF_URL = "https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{model}"
CF_TIMEOUT_S = 60.0
_cooldown: dict[str, float] = {}   # provider -> monotonic time it may be tried again


def reset_cooldowns() -> None:
    _cooldown.clear()


def _cooling(name: str) -> bool:
    return _cooldown.get(name, 0.0) > time.monotonic()


def _cool(name: str, why: str, seconds: float = COOLDOWN_S) -> None:
    _cooldown[name] = time.monotonic() + seconds
    log.warning("image provider %s cooling down for %.0fs: %s", name, seconds, why)


FREE_LIMIT_S = 46.0  # keyless Pollinations: 1 image / 45 s per network


def budget() -> int | None:
    """How many images a guide may ask for: None = no limit. Keyless Pollinations alone -> 1 (the cover)."""
    s = get_settings()
    ladder = [n.strip().lower() for n in s.image_ladder.split(",") if n.strip()]
    if "bedrock" in ladder and s.bedrock_enabled and bedrock.available(s.bedrock_image_model):
        return None
    if "gemini-image" in ladder and _gemini_image_ready(s) or "cloudflare" in ladder and _cloudflare_ready(s):
        return None
    if "pollinations" in ladder and not s.pollinations_api_key:
        return 1
    return None


def _gemini_image_ready(s) -> bool:
    return bool(s.gemini_image_model)


def _cloudflare_ready(s) -> bool:
    return bool(s.cf_account_id and s.cf_api_token)


def _to_png(data: bytes) -> bytes | None:
    """Validate that `data` is a real image and re-encode it as PNG."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            out = io.BytesIO()
            im.convert("RGB").save(out, "PNG")
            return out.getvalue()
    except Exception:
        return None


async def _pollinations(prompt: str, seed: int) -> bytes | None:
    url = (f"{POLLINATIONS_URL}{quote(prompt[:PROMPT_MAX_CHARS], safe='')}"
           f"?width=768&height=768&seed={int(seed)}&nologo=true&model=flux")
    key = get_settings().pollinations_api_key
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        async with httpx.AsyncClient(timeout=POLLINATIONS_TIMEOUT_S, follow_redirects=True) as c:
            r = await c.get(url, headers=headers)
    except (httpx.TimeoutException, httpx.TransportError) as e:
        _cool("pollinations", type(e).__name__)
        return None
    if r.status_code == 402:  # keyless free tier: "Free limit reached ... Retry after 7s"
        m = re.search(r"retry after (\d+)\s*s", r.text, re.IGNORECASE)
        _cool("pollinations", "free limit", float(m.group(1)) + 1 if m else FREE_LIMIT_S)
        return None
    if r.status_code == 429 or r.status_code >= 500:
        _cool("pollinations", f"HTTP {r.status_code}")
        return None
    if r.status_code != 200:
        log.warning("pollinations HTTP %s", r.status_code)
        return None
    png = await asyncio.to_thread(_to_png, r.content)
    if png is None:
        log.warning("pollinations returned a non-image response")
    return png


async def _gemini_image(prompt: str, reference: tuple[bytes, str] | None) -> bytes | None:
    """Nano Banana: EDIT the user's real item (reference photo) into the step scene."""
    from google.genai import types

    from app.ai import gemini

    s = get_settings()
    parts = [types.Part.from_bytes(data=reference[0], mime_type=reference[1])] if reference else []
    parts.append(prompt)
    try:
        resp = await gemini.client().aio.models.generate_content(
            model=s.gemini_image_model, contents=parts,
            config=types.GenerateContentConfig(response_modalities=["IMAGE"]))
    except Exception as e:
        text = str(e).lower()
        if "429" in text or "resource_exhausted" in text or "quota" in text or "free tier" in text                 or "not supported" in text or "billing" in text:
            _cool("gemini-image", "quota / not available on the free tier", QUOTA_COOLDOWN_S)
        else:
            _cool("gemini-image", type(e).__name__)
        return None
    for cand in getattr(resp, "candidates", None) or []:
        for part in getattr(getattr(cand, "content", None), "parts", None) or []:
            data = getattr(getattr(part, "inline_data", None), "data", None)
            if isinstance(data, str):
                data = base64.b64decode(data)
            if data:
                png = await asyncio.to_thread(_to_png, bytes(data))
                if png:
                    return png
    log.warning("gemini-image returned no image")
    return None


async def _cloudflare(prompt: str, seed: int) -> bytes | None:
    """Workers AI text-to-image (FLUX schnell). Text prompt only."""
    s = get_settings()
    url = CF_URL.format(acct=s.cf_account_id, model=s.cf_image_model.lstrip("/"))
    try:
        async with httpx.AsyncClient(timeout=CF_TIMEOUT_S) as c:
            r = await c.post(url, headers={"Authorization": f"Bearer {s.cf_api_token}"},
                             json={"prompt": prompt[:2048], "steps": 4, "seed": int(seed)})
    except (httpx.TimeoutException, httpx.TransportError) as e:
        _cool("cloudflare", type(e).__name__)
        return None
    if r.status_code == 429 or r.status_code == 402 or (r.status_code in (400, 403) and "quota" in r.text.lower()):
        _cool("cloudflare", f"HTTP {r.status_code} (daily allowance)", QUOTA_COOLDOWN_S)
        return None
    if r.status_code >= 500:
        _cool("cloudflare", f"HTTP {r.status_code}")
        return None
    if r.status_code != 200:
        log.warning("cloudflare HTTP %s", r.status_code)
        return None
    raw = r.content
    if "json" in r.headers.get("content-type", "") or raw[:1] == b"{":
        try:
            b64 = (r.json().get("result") or {}).get("image")
            raw = base64.b64decode(b64) if b64 else b""
        except Exception:
            raw = b""
    png = await asyncio.to_thread(_to_png, raw)
    if png is None:
        log.warning("cloudflare returned a non-image response")
    return png


async def generate(prompt: str, reference: tuple[bytes, str] | None = None, seed: int = 7) -> bytes | None:
    s = get_settings()
    for name in (n.strip().lower() for n in s.image_ladder.split(",")):
        if not name or _cooling(name):
            continue
        try:
            if name == "bedrock":
                if not s.bedrock_enabled or not bedrock.available(s.bedrock_image_model):
                    continue
                out = await bedrock.generate_image(prompt, reference=reference, seed=seed)
            elif name == "gemini-image":
                if not _gemini_image_ready(s):
                    continue
                out = await _gemini_image(prompt, reference)
            elif name == "cloudflare":
                if not _cloudflare_ready(s):
                    continue
                out = await _cloudflare(prompt, seed)   # text prompt only: no reference photo
            elif name == "pollinations":
                out = await _pollinations(prompt, seed)   # text prompt only: no reference photo
            else:
                log.warning("unknown image provider %r in IMAGE_LADDER", name)
                continue
        except Exception as e:
            log.warning("image provider %s failed: %s", name, e)
            continue
        if out:
            return out
    return None
