"""Illustration images: walks `settings.image_ladder` (bedrock = Nova Canvas, pollinations = free tier or keyed).

Pollinations' keyless free tier allows ONE image every ~45 s per network (HTTP 402 "FREE_LIMIT"), so without
a key a guide gets only its cover illustrated (see `budget()`); POLLINATIONS_API_KEY lifts the limit.

Never raises; returns PNG bytes or None. Pollinations is text-to-image only, so the user's photo and any
personal data are never sent to it - the reference photo is used by Bedrock alone.
"""

from __future__ import annotations

import asyncio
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
    if "pollinations" in ladder and not s.pollinations_api_key:
        return 1
    return None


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
