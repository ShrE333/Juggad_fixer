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
                     bedrock_fast_model="m-fast", bedrock_video_model="", webhook_secret="sek",
                     gemini_model="g-main", gemini_lite_model="g-lite", gemini_watch_model="",
                     groq_search_model="groq/search", bedrock_enabled=True,
                     text_ladder="bedrock,groq,gemini", vision_ladder="bedrock,gemini", video_ladder="bedrock,gemini",
                     watch_ladder="gemini-lite,gemini,bedrock").items():
        monkeypatch.setattr(s, k, v, raising=False)
    monkeypatch.setitem(gemini._resolved, "text", "g-main")      # no model listing over the network
    monkeypatch.setitem(gemini._resolved, "lite", "g-lite")
    groq._disabled.clear()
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


def test_operation_not_allowed_opens_global_breaker(monkeypatch):
    fake = _fake_bedrock(monkeypatch, **{"m-main": cerr("ValidationException", "Operation not allowed")})
    with pytest.raises(ClientError):
        run(bedrock.converse_json("s", "p"))
    assert "*" in bedrock._breakers and "m-main" not in bedrock._breakers
    assert 590 < bedrock._breakers["*"][0] - time.monotonic() <= 600
    assert not bedrock.available() and not bedrock.available("m-fast")
    with pytest.raises(RuntimeError, match="circuit breaker"):
        run(bedrock.converse_text("s", "p", fast=True))      # the fast model is skipped too
    assert fake.calls == ["m-main"]
    st = bedrock.breaker_state()
    assert st["*"]["open"] and "Operation not allowed" in st["*"]["reason"]


# ------------------------------------------------------------------ Gemini / Groq cooldowns + routing
class FakeGemini:
    """google-genai client stand-in: raises per-model errors, else answers {"by": <model>}."""

    def __init__(self, errors=None):
        self.errors, self.calls = errors or {}, []
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._gen))

    async def _gen(self, model, contents, config):
        self.calls.append(model)
        if model in self.errors:
            raise self.errors[model]
        return SimpleNamespace(text=f'{{"by": "{model}"}}')


def _fake_gemini(monkeypatch, **errors):
    fake = FakeGemini({k.replace("_", "-"): v for k, v in errors.items()})
    monkeypatch.setattr(gemini, "client", lambda: fake)
    return fake


DAILY_429 = ("429 RESOURCE_EXHAUSTED. Quota exceeded for metric: generate_content_free_tier_requests, limit: 20, "
             "quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier. RetryInfo retryDelay: '2681s'")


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
    if gemini_fn is not False:
        monkeypatch.setattr(gemini, "generate_json", wrap("gemini", gemini_fn or (lambda *a, **k: ok("gemini"))))
    monkeypatch.setattr(groq, "generate_json", wrap("groq", groq_fn or (lambda *a, **k: ok("groq"))))
    return calls


def test_gemini_429_cooldown_skips_then_retries(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "llm_primary", "gemini")
    monkeypatch.setattr(s, "gemini_api_key", "k")
    monkeypatch.setattr(s, "text_ladder", "bedrock,gemini,gemini-lite")
    fake = _fake_gemini(monkeypatch, g_main=RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 34.5s"),
                        g_lite=RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 34.5s"))
    _stub_providers(monkeypatch, gemini_fn=False)            # False = keep the real Gemini ladder
    assert run(llm.generate_json("s", "p")) == {"by": "bedrock"}
    assert fake.calls == ["g-main", "g-lite"]
    assert 30 < llm.cooling("gemini") <= 35                  # honours the server's retry delay
    fake.calls.clear()
    assert run(llm.generate_json("s", "p")) == {"by": "bedrock"}
    assert fake.calls == []                                  # gemini skipped while every model cools
    assert llm.cooldown_state()["gemini"]["cooling"]
    gemini._cooldowns.clear()                                # cooldowns ended
    run(llm.generate_json("s", "p"))
    assert fake.calls[0] == "g-main"                         # retried once the cooldown ended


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
    gemini._cooldowns.update({"g-main": (now + 5, "429"), "g-lite": (now + 9, "429")})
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
def test_diag_ai_one_row_per_ladder_entry_without_tripping_breakers(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main
    from app.ai import voice

    s = get_settings()
    for k, v in dict(gemini_api_key="k", groq_api_key="g", bedrock_video_model="m-video", s3_bucket="",
                     sarvam_api_key="", text_ladder="groq,gemini,bedrock",
                     vision_ladder="groq-vision,gemma,gemini-lite,bedrock", video_ladder="bedrock",
                     watch_ladder="gemma", stt_ladder="groq,aws", tts_ladder="aws").items():
        monkeypatch.setattr(s, k, v)
    _fake_bedrock(monkeypatch, **{"m-main": cerr("AccessDeniedException", "no access"),
                                  "m-video": cerr("ValidationException", "bad model")})

    async def g_text():
        return "gem-model"

    async def g_lite():
        return "gem-lite"

    pinged = []

    async def g_ping(model, image=None):
        pinged.append((model, image is not None))
        if model == "gem-model":
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return "ok"

    async def gr(*a, **k):
        return "ok"

    async def gr_vision(image):
        assert image[0][:2] == bytes([0xFF, 0xD8])                # a tiny generated JPEG
        return "ok"

    async def gr_models():
        return ["whisper-large-v3-turbo"]

    monkeypatch.setattr(gemini, "text_model", g_text)
    monkeypatch.setattr(gemini, "lite_model", g_lite)
    monkeypatch.setattr(gemini, "ping", g_ping)
    monkeypatch.setattr(groq, "generate_text", gr)
    monkeypatch.setattr(groq, "ping_vision", gr_vision)
    monkeypatch.setattr(groq, "list_models", gr_models)
    monkeypatch.setattr(voice.aws_voice, "_client", lambda service, region: SimpleNamespace(
        describe_voices=lambda **kw: {}, list_transcription_jobs=lambda **kw: {}))
    c = TestClient(main.app)
    assert c.get("/api/diag/ai").status_code == 401
    body = c.get("/api/diag/ai", params={"secret": "sek"}).json()
    rows = {r["role"]: r for r in body["results"]}
    assert set(rows) == {"text:groq", "text:gemini", "text:bedrock", "vision:groq-vision", "vision:gemma",
                         "vision:gemini-lite", "vision:bedrock", "video:bedrock", "watch:gemma", "stt:groq", "tts:aws"}
    assert rows["text:bedrock"]["ok"] is False and "AccessDenied" in rows["text:bedrock"]["error"]
    assert rows["video:bedrock"]["model"] == "m-video" and not rows["video:bedrock"]["ok"]
    assert rows["text:gemini"]["model"] == "gem-model" and "RESOURCE_EXHAUSTED" in rows["text:gemini"]["error"]
    assert rows["vision:gemini-lite"]["model"] == "gem-lite" and rows["vision:gemini-lite"]["ok"]
    assert rows["vision:gemma"]["ok"] and rows["watch:gemma"]["ok"] and rows["vision:groq-vision"]["ok"]
    assert rows["text:groq"]["ok"] and rows["stt:groq"]["ok"] and rows["tts:aws"]["ok"]
    assert all("ms" in r for r in rows.values()) and body["ok"] is False
    assert pinged.count(("gemma-3-27b-it", True)) == 1                      # vision + watch share one image ping
    assert bedrock._breakers == {} and not gemini._cooldowns and not llm.cooldown_state()["gemini"]["cooling"]
    assert voice.aws_cooling() == 0
    d = c.get("/api/diag", params={"secret": "sek"}).json()
    assert d["ladders"]["vision"]["ladder"] == ["groq-vision", "gemma", "gemini-lite", "bedrock"]
    assert d["ladders"]["vision"]["usable"] == ["groq-vision", "gemma", "gemini-lite", "bedrock"]
    assert d["ladders"]["stt"]["usable"] == ["groq"]                        # aws needs an S3 bucket
    assert "recent_errors" in d and "breakers" in d and "bedrock" in d["breakers"] and "gemini" in d["breakers"] and "models" in d["breakers"]["gemini"]


# ------------------------------------------------------------------ WhatsApp message
def _sent_by_handle(monkeypatch, exc):
    import app.runtime as rt

    sent = []

    class Agent:
        def lock(self, k):
            raise AssertionError

        async def accepts(self, *a):
            return True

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
    assert llm.cooling("gemini") == 0                        # (the stub bypassed the per-model cooldown)


def test_vision_check_skips_gemini_while_cooling(monkeypatch):
    monkeypatch.setattr(get_settings(), "gemini_api_key", "k")
    gemini._cooldowns.update({m: (time.monotonic() + 30, "429") for m in ("g-main", "g-lite")})

    async def g(*a, **k):
        raise AssertionError("gemini must not be called while cooling down")

    async def b(*a, **k):
        return {"waiting_for_camera": False}

    monkeypatch.setattr(gemini, "generate_json", g)
    monkeypatch.setattr(bedrock, "converse_json", b)
    assert run(wt.vision_check("x", None, b"B")) == {"waiting_for_camera": False}


def test_vision_check_tries_lite_first_then_main_then_bedrock(monkeypatch):
    monkeypatch.setattr(get_settings(), "gemini_api_key", "k")
    fake = _fake_gemini(monkeypatch)
    out = run(wt.vision_check("closer", b"A", b"B"))
    assert out == {"by": "g-lite"} and fake.calls == ["g-lite"]          # cheapest model first

    fake = _fake_gemini(monkeypatch, g_lite=RuntimeError(DAILY_429))
    assert run(wt.vision_check("closer", b"A", b"B")) == {"by": "g-main"}
    assert fake.calls == ["g-lite", "g-main"]
    fake.calls.clear()
    run(wt.vision_check("closer", b"A", b"B"))
    assert fake.calls == ["g-main"]                                      # lite is cooling for the day

    fake = _fake_gemini(monkeypatch, g_lite=RuntimeError(DAILY_429), g_main=RuntimeError(DAILY_429))
    gemini.reset_cooldowns()
    seen = {}

    async def b(system, prompt, images, temperature=0.2, fast=False):
        seen["fast"] = fast
        return {"waiting_for_camera": True, "done": False}

    monkeypatch.setattr(bedrock, "converse_json", b)
    run(wt.vision_check("x", None, b"B"))
    assert fake.calls == ["g-lite", "g-main"] and seen == {"fast": True}


def test_watch_model_setting_overrides_lite(monkeypatch):
    monkeypatch.setattr(get_settings(), "gemini_watch_model", "g-watch")
    assert run(gemini.watch_models()) == ["g-watch", "g-main"]
    monkeypatch.setattr(get_settings(), "gemini_watch_model", "off")
    assert run(gemini.watch_models()) == ["g-main"]


def test_watcher_respects_max_checks():
    async def scenario():
        n = {"checks": 0}

        async def never(*_):
            n["checks"] += 1
            return {"waiting_for_camera": True, "done": False}

        nudges, states = [], []

        async def nudge(seen):
            nudges.append(seen)

        async def on_state(st):
            states.append(st)

        w_ = CameraWatcher(get_frame=lambda: b"f", nudge=nudge, check=never, interval_s=0.01, max_s=5.0,
                           max_checks=3, on_state=on_state)
        w_.on_agent_turn_complete("Show me.")
        await asyncio.sleep(0.4)
        assert n["checks"] == 3 and states == ["watching", "idle"] and nudges == []
    run(scenario())


# ------------------------------------------------------------------ per-model Gemini quota
def test_daily_quota_cools_only_that_model_for_the_parsed_delay(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "gemini_api_key", "k")
    fake = _fake_gemini(monkeypatch, g_main=RuntimeError(DAILY_429))
    assert run(gemini.generate_json("s", "p")) == {"by": "g-lite"}      # same call falls to the lite model
    assert fake.calls == ["g-main", "g-lite"]
    assert 2670 < gemini.model_cooling("g-main") <= 2681 + 1e-6  # float slack on monotonic maths
    assert gemini.model_cooling("g-lite") == 0
    fake.calls.clear()
    assert run(gemini.generate_json("s", "p")) == {"by": "g-lite"}
    assert fake.calls == ["g-lite"]                                      # main skipped while cooling
    assert llm.cooling("gemini") == 0                                    # one usable model = still routable
    st = llm.cooldown_state()["gemini"]
    assert not st["cooling"] and st["models"]["g-main"]["seconds_left"] > 2600
    assert not st["models"]["g-lite"]["cooling"]


def test_short_429_is_capped_and_daily_is_capped_at_24h():
    assert gemini.cooldown_for(RuntimeError("429 RESOURCE_EXHAUSTED retryDelay: '600s'"))[0] == 60
    assert gemini.cooldown_for(RuntimeError("429 RESOURCE_EXHAUSTED"))[0] == 30
    assert gemini.cooldown_for(RuntimeError("quota PerDay retryDelay: '999999s'"))[0] == 24 * 3600
    assert gemini.cooldown_for(RuntimeError("503 UNAVAILABLE"))[0] == 10
    assert gemini.cooldown_for(ValueError("bad json")) is None


def test_all_gemini_models_cooling_text_goes_to_groq_and_images_fail(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "llm_primary", "gemini")
    monkeypatch.setattr(s, "gemini_api_key", "k")
    monkeypatch.setattr(s, "groq_api_key", "g")
    now = time.monotonic()
    gemini._cooldowns.update({"g-main": (now + 900, "daily"), "g-lite": (now + 900, "daily")})
    bedrock._breakers["*"] = (now + 500, "down")
    fake = _fake_gemini(monkeypatch)
    calls = _stub_providers(monkeypatch, gemini_fn=False, bedrock_fn=None)
    assert llm.cooling("gemini") > 800
    assert run(llm.generate_json("s", "p")) == {"by": "groq"}            # text: skips gemini and bedrock
    assert calls == ["groq"] and fake.calls == []

    async def boom(*a, **k):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    fake.aio.models.generate_content = boom
    _stub_providers(monkeypatch, gemini_fn=False, bedrock_fn=boom)
    with pytest.raises(llm.AllProvidersFailed):
        run(llm.generate_json("s", "p", images=[(b"x", "image/jpeg")]))


# ------------------------------------------------------------------ Groq
def test_groq_404_disables_only_that_model(monkeypatch):
    import httpx

    s = get_settings()
    monkeypatch.setattr(s, "groq_api_key", "g")
    monkeypatch.setattr(s, "groq_model", "chat-model")
    sent = []

    async def post(url, headers=None, json=None):
        sent.append(json["model"])
        code = 404 if json["model"] == "groq/search" else 200
        body = {"choices": [{"message": {"content": "hi"}}]}
        return httpx.Response(code, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(groq._http, "post", post)
    with pytest.raises(httpx.HTTPStatusError):
        run(groq.web_answer("q"))
    assert groq.model_disabled("groq/search") and not groq.model_disabled("chat-model")
    with pytest.raises(RuntimeError, match="disabled"):
        run(groq.web_answer("q"))
    assert sent == ["groq/search"]                                       # second call never hit the network
    assert run(groq.generate_text("s", "p")) == "hi" and sent[-1] == "chat-model"


def test_warranty_skips_groq_without_a_search_model(monkeypatch):
    from app.agent import warranty
    from app.agent.case import Case

    s = get_settings()
    monkeypatch.setattr(s, "groq_api_key", "g")
    monkeypatch.setattr(s, "groq_search_model", "")

    async def boom(*a, **k):
        raise AssertionError("groq search must be skipped")

    monkeypatch.setattr(groq, "web_answer", boom)
    case = Case(chat_id="c")
    case.device.brand = "Acme"
    assert run(warranty.lookup(case)) is None
