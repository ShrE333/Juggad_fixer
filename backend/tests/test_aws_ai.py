"""AWS AI layer with boto3 faked out: no network, no credentials."""

import asyncio
import base64
import io
import json

import pytest
from botocore.exceptions import ClientError, NoCredentialsError
from PIL import Image

from app.ai import aws_voice, bedrock, llm, voice
from app.config import get_settings


def run(coro):
    return asyncio.run(coro)


def png(w, h, color="red") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "PNG")
    return buf.getvalue()


def client_error(code, msg="x"):
    return ClientError({"Error": {"Code": code, "Message": msg}}, "op")


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    bedrock.reset_breakers()
    s = get_settings()
    for k, v in dict(groq_api_key="", gemini_api_key="", sarvam_api_key="", s3_bucket="", voice_provider="aws",
                     bedrock_enabled=True, text_ladder="bedrock,groq,gemini", vision_ladder="bedrock,gemini").items():
        monkeypatch.setattr(s, k, v, raising=False)
    yield
    bedrock.reset_breakers()


class FakeRuntime:
    def __init__(self, text="", canvas=None, error=None):
        self.text, self.canvas, self.error = text, list(canvas or []), error
        self.converse_calls, self.invoke_bodies = [], []

    def converse(self, **kw):
        self.converse_calls.append(kw)
        if self.error:
            raise self.error
        return {"output": {"message": {"content": [{"text": self.text}]}}}

    def invoke_model(self, **kw):
        body = json.loads(kw["body"])
        self.invoke_bodies.append(body)
        r = self.canvas.pop(0)
        if isinstance(r, Exception):
            raise r
        return {"body": io.BytesIO(json.dumps(r).encode())}


def patch_client(monkeypatch, fake):
    monkeypatch.setattr(bedrock, "client", lambda service, region: fake)


def test_converse_json_request_and_fenced_parse(monkeypatch):
    fake = FakeRuntime('```json\n{"a": 1}\n```')
    patch_client(monkeypatch, fake)
    out = run(bedrock.converse_json("sys", "hello", [(png(50, 50), "image/png")]))
    assert out == {"a": 1}
    req = fake.converse_calls[0]
    content = req["messages"][0]["content"]
    assert content[0]["image"]["format"] == "png" and isinstance(content[0]["image"]["source"]["bytes"], bytes)
    assert content[-1] == {"text": "hello"}
    assert req["system"][0]["text"].startswith("sys") and "ONLY valid JSON" in req["system"][0]["text"]
    assert req["inferenceConfig"] == {"temperature": 0.2, "maxTokens": 4096}
    assert req["modelId"] == get_settings().bedrock_model


def test_converse_text_uses_fast_model(monkeypatch):
    fake = FakeRuntime("  hi  ")
    patch_client(monkeypatch, fake)
    assert run(bedrock.converse_text("s", "p")) == "hi"
    assert fake.converse_calls[0]["modelId"] == get_settings().bedrock_fast_model


def test_prepare_image_reencodes_oversize_and_unsupported():
    big = png(5000, 100)
    data, fmt = bedrock._prepare_image(big, "image/png")
    assert fmt == "jpeg" and max(Image.open(io.BytesIO(data)).size) <= 2048
    data, fmt = bedrock._prepare_image(png(20, 20), "image/heic")
    assert fmt == "jpeg"
    small = png(20, 20)
    assert bedrock._prepare_image(small, "image/png") == (small, "png")


def test_breaker_opens_on_credentials_error(monkeypatch):
    fake = FakeRuntime(error=NoCredentialsError())
    patch_client(monkeypatch, fake)
    with pytest.raises(NoCredentialsError):
        run(bedrock.converse_text("s", "p"))
    assert not bedrock.available()
    with pytest.raises(RuntimeError):
        run(bedrock.converse_text("s", "p"))
    assert len(fake.converse_calls) == 1  # second call never reached boto


def test_throttling_opens_only_a_short_breaker(monkeypatch):
    patch_client(monkeypatch, FakeRuntime(error=client_error("ThrottlingException")))
    with pytest.raises(ClientError):
        run(bedrock.converse_text("s", "p"))
    assert not bedrock.available(get_settings().bedrock_fast_model)
    assert bedrock._breakers[get_settings().bedrock_fast_model][0] - __import__("time").monotonic() <= 30


def test_normalize_reference_sizes():
    for w, h in [(100, 100), (4000, 3000), (5000, 300), (300, 3000), (333, 777)]:
        out = Image.open(io.BytesIO(bedrock._normalize_reference(png(w, h))))
        assert out.mode == "RGB"
        for side in out.size:
            assert 320 <= side <= 2048 and side % 16 == 0
        assert max(out.size) / min(out.size) <= 4


def test_canvas_variation_falls_back_to_text(monkeypatch):
    img = base64.b64encode(b"PNGDATA").decode()
    fake = FakeRuntime(canvas=[client_error("ValidationException"), {"images": [img]}])
    patch_client(monkeypatch, fake)
    out = run(bedrock.generate_image("x" * 2000, reference=(png(400, 400), "image/png")))
    assert out == b"PNGDATA"
    first, second = fake.invoke_bodies
    assert first["taskType"] == "IMAGE_VARIATION" and first["imageVariationParams"]["similarityStrength"] == 0.7
    assert len(first["imageVariationParams"]["text"]) == 1024
    assert second["taskType"] == "TEXT_IMAGE" and second["imageGenerationConfig"]["width"] == 768


def test_generate_image_never_raises(monkeypatch):
    fake = FakeRuntime(canvas=[{"error": "blocked by content filters"}])
    patch_client(monkeypatch, fake)
    assert run(bedrock.generate_image("p")) is None
    patch_client(monkeypatch, FakeRuntime(canvas=[RuntimeError("boom")]))
    assert run(bedrock.generate_image("p", reference=(b"not an image", "image/png"))) is None


# ---- llm routing ----------------------------------------------------------------------------

def stub(monkeypatch, name, mod, fn):
    monkeypatch.setattr(mod, name, fn)


def test_llm_prefers_bedrock(monkeypatch):
    async def ok(system, prompt, images=None, **kw):
        return {"via": "bedrock"}
    stub(monkeypatch, "converse_json", bedrock, ok)
    assert run(llm.generate_json("s", "p")) == {"via": "bedrock"}


def test_llm_falls_back_to_groq_then_gemini(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "groq_api_key", "k")
    monkeypatch.setattr(s, "gemini_api_key", "k")

    async def boom(*a, **k):
        raise RuntimeError("down")

    async def groq_ok(system, prompt, *a, **k):
        return {"via": "groq"}

    async def gem_ok(system, prompt, images=None, **kw):
        return {"via": "gemini", "text": "g"}
    stub(monkeypatch, "converse_json", bedrock, boom)
    stub(monkeypatch, "converse_text", bedrock, boom)
    stub(monkeypatch, "generate_json", llm.groq, groq_ok)
    stub(monkeypatch, "generate_json", llm.gemini, gem_ok)
    assert run(llm.generate_json("s", "p")) == {"via": "groq"}
    # images -> groq can't see them -> gemini
    assert run(llm.generate_json("s", "p", [(b"x", "image/png")])) == {"via": "gemini", "text": "g"}

    async def groq_text(system, prompt, *a, **k):
        raise RuntimeError("rate")
    stub(monkeypatch, "generate_text", llm.groq, groq_text)
    assert run(llm.generate_text("s", "p")) == "g"


def test_llm_skips_bedrock_when_breaker_open(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "groq_api_key", "k")
    called = []

    async def bd(*a, **k):
        called.append(1)
        return {}

    async def groq_ok(system, prompt, *a, **k):
        return {"via": "groq"}
    stub(monkeypatch, "converse_json", bedrock, bd)
    stub(monkeypatch, "generate_json", llm.groq, groq_ok)
    bedrock._breakers["*"] = (__import__("time").monotonic() + 600, "test")
    assert run(llm.generate_json("s", "p")) == {"via": "groq"}
    assert not called


def test_llm_reraises_last_error_when_all_fail(monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("bedrock down")
    stub(monkeypatch, "converse_json", bedrock, boom)
    with pytest.raises(llm.AllProvidersFailed) as ei:
        run(llm.generate_json("s", "p"))
    assert "bedrock down" in str(ei.value.__cause__)


# ---- voice ----------------------------------------------------------------------------------

def test_transcribe_falls_back_to_sarvam(monkeypatch):
    monkeypatch.setattr(get_settings(), "sarvam_api_key", "k")
    monkeypatch.setattr(get_settings(), "s3_bucket", "b")

    async def aws_boom(audio, mime):
        raise RuntimeError("transcribe down")

    async def sarvam_ok(audio, mime="audio/ogg"):
        return "namaste", "hi-IN"
    monkeypatch.setattr(voice.aws_voice, "speech_to_text", aws_boom)
    monkeypatch.setattr(voice.sarvam, "speech_to_text", sarvam_ok)
    assert run(voice.transcribe(b"a", "audio/ogg")) == ("namaste", "hi-IN")


def test_transcribe_raises_when_nothing_configured():
    with pytest.raises(RuntimeError):
        run(voice.transcribe(b"a", "audio/ogg"))  # no s3 bucket


def test_transcribe_sarvam_primary_does_not_use_aws_without_bucket(monkeypatch):
    monkeypatch.setattr(get_settings(), "voice_provider", "sarvam")
    monkeypatch.setattr(get_settings(), "sarvam_api_key", "k")
    assert voice._order(stt=True) == ["sarvam"]
    monkeypatch.setattr(get_settings(), "s3_bucket", "b")
    assert voice._order(stt=True) == ["sarvam", "aws"]


def test_synthesize_falls_back_on_none_and_never_raises(monkeypatch):
    monkeypatch.setattr(get_settings(), "sarvam_api_key", "k")

    async def aws_none(text, lang):
        return None

    async def sarvam_ok(text, lang):
        return b"ogg"
    monkeypatch.setattr(voice.aws_voice, "text_to_speech", aws_none)
    monkeypatch.setattr(voice.sarvam, "text_to_speech", sarvam_ok)
    assert run(voice.synthesize("vanakkam", "ta-IN")) == b"ogg"

    async def boom(text, lang):
        raise RuntimeError("x")
    monkeypatch.setattr(voice.aws_voice, "text_to_speech", boom)
    monkeypatch.setattr(voice.sarvam, "text_to_speech", boom)
    assert run(voice.synthesize("hi", "hi-IN")) is None


def test_synthesize_without_sarvam_returns_none_for_tamil():
    assert run(voice.synthesize("vanakkam", "ta-IN")) is None


def test_polly_unsupported_language_is_none():
    assert run(aws_voice.text_to_speech("vanakkam", "ta-IN")) is None


def test_polly_cleans_text_and_converts(monkeypatch):
    seen = {}

    def polly(text, language):
        seen["text"], seen["lang"] = text, language
        return b"mp3"

    async def to_ogg(audio):
        return b"ogg:" + audio
    monkeypatch.setattr(aws_voice, "_polly_sync", polly)
    monkeypatch.setattr(aws_voice, "_to_ogg_opus", to_ogg)
    out = run(aws_voice.text_to_speech("*Hello* _there_ ~you~ \U0001F600", "en-IN"))
    assert out == b"ogg:mp3" and seen == {"text": "Hello there you", "lang": "en-IN"}


def test_transcribe_job_flow_and_cleanup(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "s3_bucket", "bkt")
    deleted, started = [], []

    class S3:
        store = {}

        def put_object(self, Bucket, Key, Body):
            self.store[Key] = Body

        def get_object(self, Bucket, Key):
            doc = {"results": {"transcripts": [{"transcript": " fan not spinning "}]}}
            return {"Body": io.BytesIO(json.dumps(doc).encode())}

        def delete_object(self, Bucket, Key):
            deleted.append(Key)

    class Tr:
        def start_transcription_job(self, **kw):
            started.append(kw)
            if len(started) == 1:
                raise client_error("BadRequestException", "LanguageOptions must have at most 5 entries")

        def get_transcription_job(self, TranscriptionJobName):
            return {"TranscriptionJob": {"TranscriptionJobStatus": "COMPLETED", "LanguageCode": "hi-IN"}}

        def delete_transcription_job(self, TranscriptionJobName):
            deleted.append("job")

    monkeypatch.setattr(aws_voice, "_client", lambda service, region: S3() if service == "s3" else Tr())
    out = run(aws_voice.speech_to_text(b"audio", "audio/ogg; codecs=opus"))
    assert out == ("fan not spinning", "hi-IN")
    assert started[0]["MediaFormat"] == "ogg" and len(started[0]["LanguageOptions"]) == 10
    assert len(started[1]["LanguageOptions"]) == 5
    assert len(deleted) == 3
