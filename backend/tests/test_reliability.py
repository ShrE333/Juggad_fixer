"""Reliability: smart breakers/cooldowns, provider fallback + timeouts, error ring buffer, watcher resilience."""

import asyncio
import time
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError

from app import diagnostics
from app.ai import bedrock, gemini, groq, llm
from app.channels import waha as w
from app.config import get_settings
from app.live import watcher as wt
from app.live.watcher import CameraWatcher


def run(coro):
    return asyncio.run(coro)


def cerr(code, msg="x"):
    return ClientError({"Error": {"Code": code, "Message": msg}}, "op")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    s = get_settings()
    for k, v in dict(llm_primary="bedrock", groq_api_key="", gemini_api_key="", bedrock_model="m-main",
                     bedrock_fast_model="m-fast", bedrock_video_model="", webhook_secret="sek").items():
        monkeypatch.setattr(s, k, v, raising=False)
    bedrock.reset_breakers()
    llm.reset_cooldowns()
    diagnostics.clear()
    yield
    bedrock.reset_breakers()
    llm.reset_cooldowns()


class FakeRuntime:
    """Bedrock runtime: raises per-model errors, else answers 'ok'."""

    def __init__(self, errors=None):
        self.errors, self.calls = errors or {}, []

    def converse(self, **kw):
        self.calls.append(kw["modelId"])
        if kw["modelId"] in self.errors:
            raise self.errors[kw["modelId"]]
        return {"output": {"message": {"content": [{"text": "ok"}]}}}


def _fake_bedrock(monkeypatch, **errors):
    fake = FakeRuntime(errors)
    monkeypatch.setattr(bedrock, "client", lambda service, region: fake)
    return fake


# ------------------------------------------------------------------ Bedrock breakers
def test_config_error_opens_10_min_breaker_per_model(monkeypatch):
    fake = _fake_bedrock(monkeypatch, **{"m-main": cerr("ValidationException", "invalid model identifier")})
    with pytest.raises(ClientError):
        run(bedrock.converse_json("s", "p"))          # main model
    assert not bedrock.available() and bedrock.available("m-fast")
    left = bedrock._breakers["m-main"][0] - time.monotonic()
    assert 590 < left <= 600
    assert run(bedrock.converse_text("s", "p", fast=True)) == "ok"   # the fast model still works
    with pytest.raises(RuntimeError, match="circuit breaker"):
        run(bedrock.converse_json("s", "p"))
    assert fake.calls == ["m-main", "m-fast"]          # the 2nd main call never reached boto
    st = bedrock.breaker_state()
    assert st["m-main"]["open"] and "ValidationException" in st["m-main"]["reason"]
    assert not st["m-fast"]["open"]


def test_bad_request_validation_error_does_not_open_breaker(monkeypatch):
    """One user's oversized photo must not switch the model off for everyone."""
    _fake_bedrock(monkeypatch, **{"m-main": cerr("ValidationException", "The image exceeds the maximum size")})
    with pytest.raises(ClientError):
        run(bedrock.converse_json("s", "p"))
    assert bedrock.available() and "m-main" not in bedrock._breakers


def test_throttling_opens_30s_breaker(monkeypatch):
    _fake_bedrock(monkeypatch, **{"m-fast": cerr("ThrottlingException")})
    with pytest.raises(ClientError):
        run(bedrock.converse_text("s", "p"))
    assert not bedrock.available("m-fast") and bedrock.available()
    assert 25 < bedrock._breakers["m-fast"][0] - time.monotonic() <= 30


def test_credential_errors_are_global(monkeypatch):
    _fake_bedrock(monkeypatch, **{"m-fast": cerr("ExpiredTokenException")})
    with pytest.raises(ClientError):
        run(bedrock.converse_text("s", "p"))
    assert not bedrock.available() and not bedrock.available("m-fast")


# ------------------------------------------------------------------ Gemini / Groq cooldowns + routing
def _stub_providers(monkeypatch, bedrock_fn=None, gemini_fn=None, groq_fn=None):
    calls = []

    def wrap(name, fn):
        async def f(*a, **k):
            calls.append(name)
            return await fn(*a, **k)
        return f

    async def ok(name):
        return {"by": name}

    monkeypatch.setattr(bedrock, "converse_json", wrap("bedrock", bedrock_fn or (lambda *a, **k: ok("bedrock"))))
    monkeypatch.setattr(gemini, "generate_json", wrap("gemini", gemini_fn or (lambda *a, **k: ok("gemini"))))
    monkeypatch.setattr(groq, "generate_json", wrap("groq", groq_fn or (lambda *a, **k: ok("groq"))))
    return calls


def test_gemini_429_cooldown_skips_then_retries(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "llm_primary", "gemini")
    monkeypatch.setattr(s, "gemini_api_key", "k")

    async def g429(*a, **k):
        raise RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 34.5s")

    calls = _stub_providers(monkeypatch, gemini_fn=g429)
    assert run(llm.generate_json("s", "p")) == {"by": "bedrock"}
    assert calls == ["gemini", "bedrock"]
    assert 30 < llm.cooling("gemini") <= 35                  # honours the server's retry delay
    calls.clear()
    assert run(llm.generate_json("s", "p")) == {"by": "bedrock"}
    assert calls == ["bedrock"]                              # gemini skipped while cooling
    assert llm.cooldown_state()["gemini"]["cooling"]
    llm._cooldowns["gemini"] = (time.monotonic() - 1, "expired")
    calls.clear()
    run(llm.generate_json("s", "p"))
    assert calls[0] == "gemini"                              # retried once the cooldown ended


def test_retry_delay_is_capped_and_5xx_is_short():
    assert llm.cooldown_for(RuntimeError("429 retryDelay: 600s"))[0] == 60
    assert llm.cooldown_for(RuntimeError("quota exceeded"))[0] == 30
    assert llm.cooldown_for(TimeoutError())[0] == 10
    assert llm.cooldown_for(ValueError("bad json")) is None


def test_all_providers_failing_raises_all_providers_failed(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "gemini_api_key", "k")
    monkeypatch.setattr(s, "groq_api_key", "g")

    async def boom(*a, **k):
        raise ValueError("kaput")

    calls = _stub_providers(monkeypatch, boom, boom, boom)
    with pytest.raises(llm.AllProvidersFailed) as ei:
        run(llm.generate_json("s", "p"))
    assert calls == ["bedrock", "groq", "gemini"]
    assert isinstance(ei.value.__cause__, ValueError)
    assert isinstance(ei.value, RuntimeError)
    assert {e["where"] for e in diagnostics.recent()} == {"llm:bedrock", "llm:groq", "llm:gemini"}


def test_provider_timeout_falls_through(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "groq_api_key", "g")
    monkeypatch.setitem(llm.TIMEOUTS, "bedrock", 0.05)

    async def hang(*a, **k):
        await asyncio.sleep(5)

    _stub_providers(monkeypatch, bedrock_fn=hang)
    t0 = time.monotonic()
    assert run(llm.generate_json("s", "p")) == {"by": "groq"}
    assert time.monotonic() - t0 < 2


def test_when_everything_cools_down_the_soonest_is_still_tried(monkeypatch):
    monkeypatch.setattr(get_settings(), "gemini_api_key", "k")
    now = time.monotonic()
    bedrock._breakers["*"] = (now + 500, "down")
    llm._cooldowns["gemini"] = (now + 5, "429")
    calls = _stub_providers(monkeypatch)
    assert run(llm.generate_json("s", "p")) == {"by": "gemini"}
    assert calls == ["gemini"]


# ------------------------------------------------------------------ diagnostics ring buffer
def test_ring_buffer_strips_digit_runs_and_caps():
    diagnostics.record("x", RuntimeError("chat 919876543210@c.us said hi, code 1234"))
    e = diagnostics.recent()[0]
    assert "919876543210" not in e["message"] and "1234" in e["message"]
    assert e["where"] == "x" and e["type"] == "RuntimeError" and e["at"]
    for i in range(50):
        diagnostics.record("w", RuntimeError("e" * 500))
    assert len(diagnostics.recent()) == 30 and len(diagnostics.recent()[0]["message"]) == 300


# ------------------------------------------------------------------ /api/diag/ai
def test_diag_ai_one_row_per_provider_without_tripping_breakers(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main

    s = get_settings()
    monkeypatch.setattr(s, "gemini_api_key", "k")
    monkeypatch.setattr(s, "groq_api_key", "g")
    monkeypatch.setattr(s, "bedrock_video_model", "m-video")
    _fake_bedrock(monkeypatch, **{"m-main": cerr("AccessDeniedException", "no access"),
                                  "m-video": cerr("ValidationException", "bad model")})

    async def g_text():
        return "gem-model"

    async def g_json(*a, **k):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    async def gr(*a, **k):
        return "ok"

    monkeypatch.setattr(gemini, "text_model", g_text)
    monkeypatch.setattr(gemini, "generate_json", g_json)
    monkeypatch.setattr(groq, "generate_text", gr)
    c = TestClient(main.app)
    assert c.get("/api/diag/ai").status_code == 401
    body = c.get("/api/diag/ai", params={"secret": "sek"}).json()
    rows = {r["provider"]: r for r in body["results"]}
    assert set(rows) == {"bedrock", "bedrock-fast", "bedrock-video", "gemini", "groq"}
    assert rows["bedrock"]["ok"] is False and "AccessDenied" in rows["bedrock"]["error"]
    assert rows["bedrock-fast"]["ok"] and rows["bedrock-fast"]["model"] == "m-fast"
    assert rows["gemini"]["model"] == "gem-model" and "RESOURCE_EXHAUSTED" in rows["gemini"]["error"]
    assert rows["groq"]["ok"] and all("ms" in r for r in rows.values()) and body["ok"] is False
    assert bedrock._breakers == {} and not llm.cooldown_state()["gemini"]["cooling"]   # the test trips nothing
    d = c.get("/api/diag", params={"secret": "sek"}).json()
    assert "recent_errors" in d and "breakers" in d and "bedrock" in d["breakers"] and "gemini" in d["breakers"]


# ------------------------------------------------------------------ WhatsApp message
def _sent_by_handle(monkeypatch, exc):
    import app.runtime as rt

    sent = []

    class Agent:
        def lock(self, k):
            raise AssertionError

        async def handle_message(self, *a, **k):
            raise exc

    async def req(self, method, path, **kw):
        sent.append((path, kw.get("json") or {}))
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(w.Waha, "_req", req)
    monkeypatch.setattr(rt, "agent", Agent())
    run(w._handle_message("default", {"id": "i", "from": "9198@c.us", "body": "hello", "type": "chat"}))
    return [b["text"] for p, b in sent if p == "/api/sendText"]


def test_waha_says_overloaded_when_all_providers_failed(monkeypatch):
    assert _sent_by_handle(monkeypatch, llm.AllProvidersFailed("x")) == [w.OVERLOADED]
    assert "overloaded" in w.OVERLOADED
    assert diagnostics.recent()[0]["where"] == "waha:handle_message"


def test_waha_generic_apology_for_other_errors(monkeypatch):
    assert _sent_by_handle(monkeypatch, ValueError("bug")) == [w.SORRY]


# ------------------------------------------------------------------ camera watcher
def _watcher(check, nudges, states, max_s=2.0):
    async def nudge(seen):
        nudges.append(seen)

    async def on_state(st):
        states.append(st)

    return CameraWatcher(get_frame=lambda: b"f", nudge=nudge, check=check, interval_s=0.01, max_s=max_s,
                         on_state=on_state)


def test_watcher_survives_failed_checks_and_still_nudges():
    async def scenario():
        answers = [RuntimeError("429"), TimeoutError(), {"waiting_for_camera": True, "done": True, "seen": "label"}]
        nudges, states = [], []

        async def check(*_):
            a = answers.pop(0)
            if isinstance(a, Exception):
                raise a
            return a

        w_ = _watcher(check, nudges, states)
        w_.on_agent_turn_complete("Bring it closer.")
        await asyncio.sleep(0.5)
        assert nudges == ["label"] and states == ["watching", "done"]
        assert [e["where"] for e in diagnostics.recent()] == ["watcher:check", "watcher:check"]
    run(scenario())


def test_watcher_states_idle_on_timeout_and_on_user_speech_and_not_camera():
    async def scenario():
        async def never(*_):
            return {"waiting_for_camera": True, "done": False}

        async def spoken(*_):
            return {"waiting_for_camera": False, "done": False}

        for check, act in ((never, None), (spoken, None), (never, "speak")):
            nudges, states = [], []
            w_ = _watcher(check, nudges, states, max_s=0.15)
            w_.on_agent_turn_complete("Show me.")
            if act == "speak":
                await asyncio.sleep(0.05)
                w_.on_user_speech()
            await asyncio.sleep(0.4)
            assert states == ["watching", "idle"] and nudges == []
    run(scenario())


def test_new_watch_is_not_clobbered_by_old_watch_idle():
    async def scenario():
        async def never(*_):
            return {"waiting_for_camera": True, "done": False}

        nudges, states = [], []
        w_ = _watcher(never, nudges, states, max_s=0.3)
        w_.on_agent_turn_complete("one")
        await asyncio.sleep(0.05)
        w_.on_agent_turn_complete("two")
        await asyncio.sleep(0.1)
        assert states == ["watching", "watching"]            # no stray "idle" between the two
        w_.cancel()
    run(scenario())


def test_vision_check_falls_back_to_bedrock_when_gemini_raises(monkeypatch):
    monkeypatch.setattr(get_settings(), "gemini_api_key", "k")
    seen = {}

    async def g(*a, **k):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    async def b(system, prompt, images, temperature=0.2, fast=False):
        seen.update(system=system, n=len(images), fast=fast, t=temperature)
        return {"waiting_for_camera": True, "done": True}

    monkeypatch.setattr(gemini, "generate_json", g)
    monkeypatch.setattr(bedrock, "converse_json", b)
    out = run(wt.vision_check("closer", b"A", b"B"))
    assert out["done"] and seen == {"system": wt.WATCH_SYSTEM, "n": 2, "fast": True, "t": 0.0}
    assert llm.cooling("gemini") > 0                         # the 429 started a cooldown


def test_vision_check_skips_gemini_while_cooling(monkeypatch):
    monkeypatch.setattr(get_settings(), "gemini_api_key", "k")
    llm._cooldowns["gemini"] = (time.monotonic() + 30, "429")

    async def g(*a, **k):
        raise AssertionError("gemini must not be called while cooling down")

    async def b(*a, **k):
        return {"waiting_for_camera": False}

    monkeypatch.setattr(gemini, "generate_json", g)
    monkeypatch.setattr(bedrock, "converse_json", b)
    assert run(wt.vision_check("x", None, b"B")) == {"waiting_for_camera": False}
