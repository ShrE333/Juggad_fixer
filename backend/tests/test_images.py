"""Free image ladder: Bedrock (when enabled) then Pollinations (text prompt only), with cooldowns."""

import asyncio
import io
from urllib.parse import quote

import httpx
import pytest
from PIL import Image

from app.ai import bedrock, images
from app.config import get_settings


def _png(color=(200, 30, 30)) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(b, "PNG")
    return b.getvalue()


def _jpeg() -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 200, 10)).save(b, "JPEG")
    return b.getvalue()


@pytest.fixture(autouse=True)
def cfg(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "image_ladder", "bedrock,pollinations")
    monkeypatch.setattr(s, "bedrock_enabled", True)
    monkeypatch.setattr(bedrock, "available", lambda model=None: True)
    images.reset_cooldowns()
    yield
    images.reset_cooldowns()


def _http(monkeypatch, handler):
    real = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(images.httpx, "AsyncClient", lambda **kw: real(transport=transport, **kw))


def test_ladder_order_bedrock_first(monkeypatch):
    calls = []

    async def gi(prompt, reference=None, seed=7):
        calls.append("bedrock")
        return b"BEDROCK"
    monkeypatch.setattr(bedrock, "generate_image", gi)
    _http(monkeypatch, lambda r: pytest.fail("pollinations must not be reached"))
    assert asyncio.run(images.generate("a mixer")) == b"BEDROCK" and calls == ["bedrock"]


def test_falls_through_to_pollinations_when_bedrock_fails(monkeypatch):
    async def gi(prompt, reference=None, seed=7):
        return None
    monkeypatch.setattr(bedrock, "generate_image", gi)
    _http(monkeypatch, lambda r: httpx.Response(200, content=_jpeg()))
    out = asyncio.run(images.generate("a mixer"))
    assert out and out[:8] == b"\x89PNG\r\n\x1a\n"   # re-encoded to PNG


def test_bedrock_skipped_when_disabled_or_unavailable(monkeypatch):
    async def gi(*a, **k):
        pytest.fail("bedrock must be skipped")
    monkeypatch.setattr(bedrock, "generate_image", gi)
    _http(monkeypatch, lambda r: httpx.Response(200, content=_png()))
    monkeypatch.setattr(get_settings(), "bedrock_enabled", False)
    assert asyncio.run(images.generate("x"))
    monkeypatch.setattr(get_settings(), "bedrock_enabled", True)
    monkeypatch.setattr(bedrock, "available", lambda model=None: False)
    assert asyncio.run(images.generate("x"))


def test_pollinations_url_has_prompt_and_seed_and_no_reference(monkeypatch):
    monkeypatch.setattr(get_settings(), "image_ladder", "pollinations")
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, content=_png())
    _http(monkeypatch, handler)
    secret = b"PRIVATE-PHOTO-BYTES"
    asyncio.run(images.generate("red mixer & jar", reference=(secret, "image/jpeg"), seed=42))
    r = seen[0]
    assert str(r.url).startswith(images.POLLINATIONS_URL + quote("red mixer & jar", safe=""))
    assert "seed=42" in str(r.url) and "nologo=true" in str(r.url) and "model=flux" in str(r.url)
    assert r.method == "GET" and not r.content and secret not in str(r.url).encode()


def test_prompt_truncated(monkeypatch):
    monkeypatch.setattr(get_settings(), "image_ladder", "pollinations")
    seen = []
    _http(monkeypatch, lambda r: seen.append(r) or httpx.Response(200, content=_png()))
    asyncio.run(images.generate("x" * 5000))
    assert seen[0].url.path.count("x") == images.PROMPT_MAX_CHARS


def test_non_image_response_is_none(monkeypatch):
    monkeypatch.setattr(get_settings(), "image_ladder", "pollinations")
    _http(monkeypatch, lambda r: httpx.Response(200, content=b"<html>rate limited</html>"))
    assert asyncio.run(images.generate("x")) is None


def test_cooldown_after_429(monkeypatch):
    monkeypatch.setattr(get_settings(), "image_ladder", "pollinations")
    n = {"calls": 0}

    def handler(req):
        n["calls"] += 1
        return httpx.Response(429)
    _http(monkeypatch, handler)
    assert asyncio.run(images.generate("x")) is None
    assert asyncio.run(images.generate("x")) is None
    assert n["calls"] == 1   # second call skipped during the cooldown
    images._cooldown["pollinations"] = 0.0
    asyncio.run(images.generate("x"))
    assert n["calls"] == 2


def test_timeout_never_raises_and_cools(monkeypatch):
    monkeypatch.setattr(get_settings(), "image_ladder", "pollinations")

    def handler(req):
        raise httpx.ReadTimeout("slow")
    _http(monkeypatch, handler)
    assert asyncio.run(images.generate("x")) is None
    assert images._cooling("pollinations")


def test_unknown_provider_and_empty_ladder(monkeypatch):
    monkeypatch.setattr(get_settings(), "image_ladder", "nope, ")
    assert asyncio.run(images.generate("x")) is None


def test_free_limit_402_cools_for_the_retry_after_seconds(monkeypatch):
    """Keyless Pollinations answers 402 FREE_LIMIT ("1 image every 45 seconds per network")."""
    monkeypatch.setattr(get_settings(), "image_ladder", "pollinations")
    body = {"status": 402, "error": {"code": "FREE_LIMIT", "message": "Free limit reached: 1 image every 45 seconds "
                                     "per network. Retry after 7s, or get unlimited images with a Pollinations API key"}}
    _http(monkeypatch, lambda req: httpx.Response(402, json=body))
    assert asyncio.run(images.generate("x")) is None
    left = images._cooldown["pollinations"] - images.time.monotonic()
    assert 6 < left <= 8


def test_budget_is_cover_only_for_keyless_pollinations(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "pollinations_api_key", "")
    monkeypatch.setattr(s, "bedrock_enabled", False)
    assert images.budget() == 1
    monkeypatch.setattr(s, "pollinations_api_key", "k")
    assert images.budget() is None
    monkeypatch.setattr(s, "pollinations_api_key", "")
    monkeypatch.setattr(s, "bedrock_enabled", True)       # a working Bedrock means no cap
    assert images.budget() is None


def test_api_key_sent_as_bearer(monkeypatch):
    monkeypatch.setattr(get_settings(), "image_ladder", "pollinations")
    monkeypatch.setattr(get_settings(), "pollinations_api_key", "secret-k")
    seen = {}

    def handler(req):
        seen["auth"] = req.headers.get("authorization")
        return httpx.Response(200, content=_png())
    _http(monkeypatch, handler)
    assert asyncio.run(images.generate("x"))
    assert seen["auth"] == "Bearer secret-k"
