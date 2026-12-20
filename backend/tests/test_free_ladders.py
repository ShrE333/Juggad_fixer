"""Free-plan provider ladders: text/vision/video/watch routing, Groq vision + Whisper, voice ladders. No network."""

import asyncio
import copy
import time
from types import SimpleNamespace

import httpx
import pytest
from botocore.exceptions import ClientError

from app import diagnostics
from app.ai import bedrock, gemini, groq, llm, media, voice
from app.config import get_settings
from app.live import watcher as wt

IMG = (b"\xff\xd8photo", "image/jpeg")


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _free_plan(monkeypatch):
    s = get_settings()
    defaults = dict(
        llm_primary="bedrock", groq_api_key="g", gemini_api_key="k", sarvam_api_key="", s3_bucket="",
        voice_provider="aws", bedrock_enabled=True, bedrock_model="m-main", bedrock_fast_model="m-fast",
        bedrock_video_model="", gemini_model="g-main", gemini_lite_model="g-lite", gemma_model="gemma-x",
        groq_model="groq-text", groq_vision_model="groq-vis", groq_stt_model="whisper-x",
        text_ladder="groq,gemini-lite,gemma,gemini,bedrock",
        vision_ladder="groq-vision,gemma,gemini-lite,gemini,bedrock",
        video_ladder="gemini-lite,gemini,bedrock", watch_ladder="gemma,groq-vision,gemini-lite,gemini,bedrock",
        stt_ladder="aws,groq,sarvam", tts_ladder="aws,sarvam",
    )
    for k, v in defaults.items():
        monkeypatch.setattr(s, k, v, raising=False)
    monkeypatch.setitem(gemini._resolved, "text", "g-main")
    monkeypatch.setitem(gemini._resolved, "lite", "g-lite")
    groq._disabled.clear()
    bedrock.reset_breakers()
    llm.reset_cooldowns()
    voice.reset_cooldowns()
    diagnostics.clear()
    yield
    bedrock.reset_breakers()
    llm.reset_cooldowns()
    voice.reset_cooldowns()


def _stubs(monkeypatch, fail=()):
    """Stub every provider entry point; returns the call log [(name, kwargs-ish)]."""
    calls = []

    def make(name, key):
        async def fn(*a, **kw):
            calls.append((name, a, kw))
            if name in fail:
                raise RuntimeError(f"{name} down")
            return {"by": name}
        return key, fn

    monkeypatch.setattr(groq, "generate_json", make("groq", 0)[1])
    monkeypatch.setattr(groq, "generate_vision_json", make("groq-vision", 0)[1])
    monkeypatch.setattr(bedrock, "converse_json", make("bedrock", 0)[1])

    async def gem(system, prompt, images=None, tier=None, **kw):
        name = {"main": "gemini", "lite": "gemini-lite", "gemma": "gemma"}[tier]
        calls.append((name, (system, prompt, images), kw))
        if name in fail:
            raise RuntimeError(f"{name} down")
        return {"by": name}

    monkeypatch.setattr(gemini, "generate_json", gem)
    return calls


def names(calls):
    return [c[0] for c in calls]


# ------------------------------------------------------------------ routing
def test_text_goes_groq_first_then_down_the_ladder(monkeypatch):
    calls = _stubs(monkeypatch)
    assert run(llm.generate_json("s", "p")) == {"by": "groq"}
    assert names(calls) == ["groq"]
    calls = _stubs(monkeypatch, fail=("groq", "gemini-lite"))
    assert run(llm.generate_json("s", "p")) == {"by": "gemma"}
    assert names(calls) == ["groq", "gemini-lite", "gemma"]


def test_photo_order_on_the_owners_setup(monkeypatch):
    """Bedrock blocked (breaker), Gemini + lite exhausted (daily cooldown), Groq fine."""
    now = time.monotonic()
    bedrock._breakers["*"] = (now + 600, "Operation not allowed")
    gemini._cooldowns.update({"g-main": (now + 9000, "daily"), "g-lite": (now + 9000, "daily")})
    calls = _stubs(monkeypatch)
    assert run(llm.generate_json("s", "p", images=[IMG])) == {"by": "groq-vision"}
    assert names(calls) == ["groq-vision"]
    calls = _stubs(monkeypatch, fail=("groq-vision",))
    assert run(llm.generate_json("s", "p", images=[IMG])) == {"by": "gemma"}     # gemma has its own quota
    assert names(calls) == ["groq-vision", "gemma"]


def test_vision_ladder_groq_vision_then_gemma_then_lite(monkeypatch):
    calls = _stubs(monkeypatch, fail=("groq-vision", "gemma"))
    assert run(llm.generate_json("s", "p", images=[IMG])) == {"by": "gemini-lite"}
    assert names(calls) == ["groq-vision", "gemma", "gemini-lite"]
    assert calls[0][1][2] == [IMG]                              # groq-vision got the image


class FakeGeminiClient:
    def __init__(self, errors=None):
        self.errors, self.calls = errors or {}, []
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._gen))

    async def _gen(self, model, contents, config):
        self.calls.append((model, contents, config))
        if model in self.errors:
            raise self.errors[model]
        return SimpleNamespace(text='```json\n{"by": "%s"}\n```' % model)


def test_gemma_gets_no_system_instruction_or_json_mode(monkeypatch):
    fake = FakeGeminiClient()
    monkeypatch.setattr(gemini, "client", lambda: fake)
    monkeypatch.setattr(get_settings(), "vision_ladder", "gemma,gemini-lite")
    out = run(llm.generate_json("SYSTEM RULES", "what is it?", images=[IMG]))
    assert out == {"by": "gemma-x"}                               # fenced text parsed with jsonutil
    model, contents, cfg = fake.calls[0]
    assert model == "gemma-x"
    assert not cfg.system_instruction and not cfg.response_mime_type
    assert len(contents) == 2 and contents[-1].startswith("SYSTEM RULES") and "what is it?" in contents[-1]

    fake.errors = {"gemma-x": RuntimeError("500 INTERNAL")}
    assert run(llm.generate_json("SYSTEM RULES", "q", images=[IMG])) == {"by": "g-lite"}
    model, contents, cfg = fake.calls[-1]
    assert model == "g-lite" and cfg.system_instruction == "SYSTEM RULES" and cfg.response_mime_type == "application/json"


def test_bedrock_disabled_is_never_called(monkeypatch):
    monkeypatch.setattr(get_settings(), "bedrock_enabled", False)
    calls = _stubs(monkeypatch, fail=("groq", "groq-vision", "gemini-lite", "gemini", "gemma"))
    with pytest.raises(llm.AllProvidersFailed):
        run(llm.generate_json("s", "p"))
    with pytest.raises(llm.AllProvidersFailed):
        run(llm.generate_json("s", "p", images=[IMG]))
    assert "bedrock" not in names(calls) and "bedrock" not in llm.ladders_state()["text"]["usable"]

    async def no_bedrock(*a, **k):
        raise AssertionError("bedrock must not be called")

    monkeypatch.setattr(bedrock, "converse_text", no_bedrock)
    monkeypatch.setattr(groq, "generate_text", lambda *a, **k: asyncio.sleep(0, "hi"))
    assert run(llm.generate_text("s", "p")) == "hi"


def test_video_falls_back_to_sampled_frames_through_vision_ladder(monkeypatch):
    calls = _stubs(monkeypatch, fail=("gemini-lite", "gemini", "bedrock"))
    seen = {}

    async def frames(data, n=4):
        seen["args"] = (data, n)
        return [b"f1", b"f2", b"f3", b"f4"]

    monkeypatch.setattr(media, "extract_frames", frames)
    out = run(llm.generate_json("s", "describe", images=[IMG], video=(b"vid", "video/mp4")))
    assert out == {"by": "groq-vision"} and seen["args"] == (b"vid", 4)
    assert names(calls) == ["gemini-lite", "gemini", "bedrock", "groq-vision"]    # video providers first
    _, (system, prompt, imgs), _ = calls[-1]
    assert imgs == [IMG, (b"f1", "image/jpeg"), (b"f2", "image/jpeg"), (b"f3", "image/jpeg"), (b"f4", "image/jpeg")]
    assert "frames sampled from a video" in prompt and prompt.startswith("describe")


def test_video_frame_failure_raises_all_providers_failed(monkeypatch):
    _stubs(monkeypatch, fail=("gemini-lite", "gemini", "bedrock"))

    async def no_frames(data, n=4):
        raise RuntimeError("ffmpeg missing")

    monkeypatch.setattr(media, "extract_frames", no_frames)
    with pytest.raises(llm.AllProvidersFailed):
        run(llm.generate_json("s", "p", video=(b"v", "video/mp4")))


def test_video_goes_to_gemini_first_when_it_works(monkeypatch):
    calls = _stubs(monkeypatch)
    assert run(llm.generate_json("s", "p", video=(b"v", "video/mp4"))) == {"by": "gemini-lite"}
    assert calls[0][2]["video"] == (b"v", "video/mp4") and names(calls) == ["gemini-lite"]


def test_llm_primary_gemini_reorders_text_and_vision(monkeypatch):
    s = get_settings()
    assert llm.ladder("text") == ["groq", "gemini-lite", "gemma", "gemini", "bedrock"]     # default = as configured
    monkeypatch.setattr(s, "llm_primary", "gemini")
    assert llm.ladder("text") == ["gemini-lite", "gemini", "groq", "gemma", "bedrock"]
    assert llm.ladder("vision") == ["gemini-lite", "gemini", "groq-vision", "gemma", "bedrock"]
    assert llm.ladder("video") == ["gemini-lite", "gemini", "bedrock"]
    calls = _stubs(monkeypatch)
    run(llm.generate_json("s", "p"))
    assert names(calls) == ["gemini-lite"]


def test_unconfigured_and_unknown_entries_are_skipped(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "gemini_api_key", "")
    monkeypatch.setattr(s, "groq_vision_model", "")
    monkeypatch.setattr(s, "vision_ladder", "groq-vision, GEMMA,nonsense,gemini-lite,bedrock")
    assert llm.ladder("vision") == ["groq-vision", "gemma", "gemini-lite", "bedrock"]
    assert llm.usable("vision") == ["bedrock"]
    calls = _stubs(monkeypatch)
    assert run(llm.generate_json("s", "p", images=[IMG])) == {"by": "bedrock"}
    assert names(calls) == ["bedrock"]


# ------------------------------------------------------------------ Groq
def _groq_post(monkeypatch, responder):
    sent = []

    async def post(url, headers=None, json=None, **kw):
        sent.append((url, copy.deepcopy(json), kw))
        code, body, headers_ = responder(len(sent), json)
        return httpx.Response(code, json=body, headers=headers_, request=httpx.Request("POST", url))

    monkeypatch.setattr(groq._http, "post", post)
    return sent


OK_CHAT = {"choices": [{"message": {"content": '{"by": "groq-raw"}'}}]}


def test_groq_429_with_retry_after_cools_groq_and_is_skipped(monkeypatch):
    sent = _groq_post(monkeypatch, lambda n, j: (429, {"error": {"message": "rate limit"}}, {"retry-after": "120"}))

    async def gem(system, prompt, images=None, tier=None, **kw):
        return {"by": tier}

    monkeypatch.setattr(gemini, "generate_json", gem)
    assert run(llm.generate_json("s", "p")) == {"by": "lite"}
    assert 115 < llm.cooling("groq") <= 120 and len(sent) == 1
    assert run(llm.generate_json("s", "p")) == {"by": "lite"}
    assert len(sent) == 1                                         # groq skipped while cooling
    assert llm.cooldown_state()["groq"]["cooling"] and llm.cooling("groq-vision") == 0


def test_groq_cooldown_parses_message_and_defaults():
    def err(code, text, headers=None):
        r = httpx.Response(code, text=text, headers=headers or {}, request=httpx.Request("POST", "http://x"))
        return httpx.HTTPStatusError("boom", request=r.request, response=r)

    assert groq.cooldown_for(err(429, "Please try again in 7m12.5s."))[0] == pytest.approx(432.5)
    assert groq.cooldown_for(err(429, "slow down", {"retry-after": "9"}))[0] == 9
    assert groq.cooldown_for(err(429, "slow down"))[0] == 30
    assert groq.cooldown_for(err(429, "try again in 99h"))[0] == 3600
    assert groq.cooldown_for(err(503, "x"))[0] == 10
    assert groq.cooldown_for(err(400, "bad")) is None


def test_groq_vision_sends_data_urls_and_retries_without_response_format(monkeypatch):
    sent = _groq_post(monkeypatch, lambda n, j: (400, {"error": {"message": "response_format not supported"}}, {})
                      if n == 1 else (200, OK_CHAT, {}))
    imgs = [(bytes([0xFF, 0xD8, i]), "image/jpeg") for i in range(6)]
    out = run(groq.generate_vision_json("sys", "look", imgs))
    assert out == {"by": "groq-raw"} and len(sent) == 2
    first, second = sent[0][1], sent[1][1]
    assert first["model"] == "groq-vis" and first["response_format"] == {"type": "json_object"}
    assert "response_format" not in second
    content = first["messages"][1]["content"]
    urls = [c for c in content if c["type"] == "image_url"]
    assert len(urls) == 4 and urls[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[-1] == {"type": "text", "text": "look"} and "JSON" in first["messages"][0]["content"]


def test_groq_whisper_maps_language_names_to_bcp47(monkeypatch):
    for raw, want in (("hindi", "hi-IN"), ("hi", "hi-IN"), ("Tamil", "ta-IN"), ("english", "en-IN"),
                      ("hi-IN", "hi-IN"), ("klingon", None), (None, None)):
        assert groq.to_bcp47(raw) == want
    sent = _groq_post(monkeypatch, lambda n, j: (200, {"text": " namaste ", "language": "hindi"}, {}))
    assert run(groq.speech_to_text(b"audio", "audio/ogg; codecs=opus")) == ("namaste", "hi-IN")
    assert sent[0][0].endswith("/audio/transcriptions")


# ------------------------------------------------------------------ watcher
def test_watcher_uses_watch_ladder_order(monkeypatch):
    monkeypatch.setattr(get_settings(), "watch_ladder", "gemma,groq-vision,bedrock")
    calls = _stubs(monkeypatch, fail=("gemma",))
    out = run(wt.vision_check("closer", b"A", b"B"))
    assert out == {"by": "groq-vision"} and names(calls) == ["gemma", "groq-vision"]
    assert calls[1][1][2] == [(b"A", "image/jpeg"), (b"B", "image/jpeg")] and calls[1][2] == {"temperature": 0.0}


def test_watcher_skips_cooling_and_never_forces(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "watch_ladder", "gemma")
    gemini._cooldowns["gemma-x"] = (time.monotonic() + 300, "daily")
    calls = _stubs(monkeypatch)
    with pytest.raises(llm.AllProvidersFailed):
        run(wt.vision_check("closer", None, b"B"))
    assert calls == []


def test_watcher_bedrock_only_when_enabled(monkeypatch):
    monkeypatch.setattr(get_settings(), "watch_ladder", "bedrock")
    monkeypatch.setattr(get_settings(), "bedrock_enabled", False)
    calls = _stubs(monkeypatch)
    with pytest.raises(llm.AllProvidersFailed):
        run(wt.vision_check("closer", None, b"B"))
    monkeypatch.setattr(get_settings(), "bedrock_enabled", True)
    assert run(wt.vision_check("closer", None, b"B")) == {"by": "bedrock"}
    assert calls[0][2] == {"temperature": 0.0, "fast": True}


# ------------------------------------------------------------------ voice
def test_stt_ladder_aws_then_groq_with_language_mapping(monkeypatch):
    monkeypatch.setattr(get_settings(), "s3_bucket", "bucket")
    order = []

    async def aws_boom(audio, mime):
        order.append("aws")
        raise RuntimeError("transcribe broke")

    monkeypatch.setattr(voice.aws_voice, "speech_to_text", aws_boom)
    _groq_post(monkeypatch, lambda n, j: (200, {"text": "paani nahi aa raha", "language": "hindi"}, {}))
    assert run(voice.transcribe(b"a", "audio/ogg")) == ("paani nahi aa raha", "hi-IN")
    assert order == ["aws"]
    assert voice.aws_cooling() == 0                               # an ordinary error does not switch AWS off


def test_stt_skips_aws_without_s3_bucket(monkeypatch):
    async def aws_boom(audio, mime):
        raise AssertionError("aws must be skipped without S3_BUCKET")

    monkeypatch.setattr(voice.aws_voice, "speech_to_text", aws_boom)
    _groq_post(monkeypatch, lambda n, j: (200, {"text": "hello", "language": "english"}, {}))
    assert voice.ladders_state()["stt"]["usable"] == ["groq"]
    assert run(voice.transcribe(b"a", "audio/ogg")) == ("hello", "en-IN")


def test_tts_aws_access_denied_cools_aws(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "sarvam_api_key", "k")
    n = {"aws": 0}

    async def aws_denied(text, lang):
        n["aws"] += 1
        raise ClientError({"Error": {"Code": "AccessDeniedException", "Message": "not subscribed"}}, "SynthesizeSpeech")

    async def sarvam_ok(text, lang):
        return b"ogg"

    monkeypatch.setattr(voice.aws_voice, "text_to_speech", aws_denied)
    monkeypatch.setattr(voice.sarvam, "text_to_speech", sarvam_ok)
    assert run(voice.synthesize("hi", "hi-IN")) == b"ogg"
    assert 590 < voice.aws_cooling() <= 600
    assert run(voice.synthesize("hi", "hi-IN")) == b"ogg" and n["aws"] == 1       # aws skipped for 10 minutes
    assert voice.ladders_state()["aws_voice_cooling"] and voice.ladders_state()["tts"]["usable"] == ["sarvam"]


def test_aws_operation_not_allowed_also_cools_stt(monkeypatch):
    monkeypatch.setattr(get_settings(), "s3_bucket", "b")

    async def denied(audio, mime):
        raise RuntimeError("An error occurred (ValidationException): Operation not allowed")

    monkeypatch.setattr(voice.aws_voice, "speech_to_text", denied)
    _groq_post(monkeypatch, lambda n, j: (200, {"text": "x", "language": "hi"}, {}))
    assert run(voice.transcribe(b"a", "audio/ogg")) == ("x", "hi-IN")
    assert voice.aws_cooling() > 590 and voice._order(stt=False) == []             # polly is off too (no sarvam key)


def test_voice_ladder_unconfigured_raises_for_stt_and_none_for_tts(monkeypatch):
    monkeypatch.setattr(get_settings(), "groq_api_key", "")
    with pytest.raises(RuntimeError):
        run(voice.transcribe(b"a", "audio/ogg"))
