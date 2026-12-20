"""Video diagnosis: WhatsApp video flow, LLM routing, Bedrock video block, brain wiring. No network."""

import asyncio
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from app.agent import brain
from app.ai import bedrock, gemini, groq, llm, media
from app.channels import waha as w
from app.config import get_settings
from app.store import MemoryStore


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    s = get_settings()
    for k, v in dict(llm_primary="bedrock", groq_api_key="g", gemini_api_key="k",
                     bedrock_video_model="", bedrock_model="m-main", bedrock_enabled=True,
                     text_ladder="bedrock,groq,gemini", vision_ladder="bedrock,gemini",
                     video_ladder="bedrock,gemini").items():
        monkeypatch.setattr(s, k, v, raising=False)
    bedrock.reset_breakers()
    from app import runtime
    from app.sessions import Sessions

    monkeypatch.setattr(runtime.agent, "sessions", Sessions())   # fresh de-dup / flood state
    yield
    bedrock.reset_breakers()


# ------------------------------------------------------------------ WhatsApp
class _Lock:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *a):
        return None


class FakeAgent:
    def __init__(self):
        self.got = []
        self.case = SimpleNamespace(reply_in_voice=False, language="en-IN")
        self.store = SimpleNamespace(get_case=None, save_case=None)

    def lock(self, key):
        return _Lock()

    async def accepts(self, key, text, has_media=False):
        return True

    async def handle_message(self, key, text, image=None, video=None):
        self.got.append((text, image, video))
        return ["ok"], self.case


def _handle(monkeypatch, agent, **media_stubs):
    import app.runtime as rt

    sent = []

    async def req(self, method, path, **kw):
        sent.append((path, kw.get("json") or {}))
        return SimpleNamespace(status_code=200)

    async def dl(url):
        return b"raw-video"

    monkeypatch.setattr(w.Waha, "_req", req)
    monkeypatch.setattr(w.waha, "download", dl)
    monkeypatch.setattr(rt, "agent", agent)
    for k, v in media_stubs.items():
        monkeypatch.setattr(w.media_tools, k, v)
    payload = {"id": "v", "from": "9198@c.us", "body": "drum nahi ghoom raha", "hasMedia": True, "type": "video",
               "media": {"url": "http://x/api/files/v", "mimetype": "video/mp4"}}
    run(w._handle_message("default", payload))
    return [b["text"] for p, b in sent if p == "/api/sendText"]


def test_video_reaches_agent_with_frame_and_transcript(monkeypatch):
    async def norm(data, mime):
        return b"mp4", "video/mp4"

    async def frame(data):
        return b"jpg"

    async def audio(data):
        return b"ogg"

    async def transcribe(a, mime):
        return "it shakes a lot", "en-IN"

    monkeypatch.setattr(w, "voice", SimpleNamespace(transcribe=transcribe))
    agent = FakeAgent()
    sent = _handle(monkeypatch, agent, normalize_video=norm, extract_frame=frame, extract_audio=audio)
    text, image, video = agent.got[0]
    assert video == (b"mp4", "video/mp4") and image == (b"jpg", "image/jpeg")
    assert "drum nahi ghoom raha" in text and "[spoken in video] it shakes a lot" in text
    assert sent == ["ok"]


def test_silent_video_and_failed_transcript_still_work(monkeypatch):
    async def norm(data, mime):
        return b"mp4", "video/mp4"

    async def frame(data):
        return b"jpg"

    async def audio(data):
        raise RuntimeError("no stream")

    agent = FakeAgent()
    _handle(monkeypatch, agent, normalize_video=norm, extract_frame=frame, extract_audio=audio)
    text, image, video = agent.got[0]
    assert text == "drum nahi ghoom raha" and video and image


def test_unusable_video_gets_a_hint(monkeypatch):
    async def norm(data, mime):
        raise RuntimeError("ffmpeg failed")

    agent = FakeAgent()
    sent = _handle(monkeypatch, agent, normalize_video=norm)
    assert agent.got == [] and sent == [w.HINT_VIDEO_FAIL]


# ------------------------------------------------------------------ llm routing
def _providers(monkeypatch, fail=()):
    calls = []

    def make(name):
        async def fn(*a, **kw):
            calls.append((name, kw.get("video")))
            if name in fail:
                raise RuntimeError(name)
            return {"by": name}
        return fn

    monkeypatch.setattr(bedrock, "converse_json", make("bedrock"))
    monkeypatch.setattr(gemini, "generate_json", make("gemini"))
    monkeypatch.setattr(groq, "generate_json", make("groq"))
    return calls


def test_video_goes_bedrock_then_gemini_never_groq(monkeypatch):
    calls = _providers(monkeypatch, fail=("bedrock",))
    out = run(llm.generate_json("s", "p", None, video=(b"v", "video/mp4")))
    assert out == {"by": "gemini"}
    assert [c[0] for c in calls] == ["bedrock", "gemini"] and calls[1][1] == (b"v", "video/mp4")


def test_gemini_primary_order(monkeypatch):
    monkeypatch.setattr(get_settings(), "llm_primary", "gemini")
    calls = _providers(monkeypatch, fail=("gemini", "bedrock"))
    assert run(llm.generate_json("s", "p")) == {"by": "groq"}
    assert [c[0] for c in calls] == ["gemini", "bedrock", "groq"]
    calls.clear()
    with pytest.raises(RuntimeError):
        run(llm.generate_json("s", "p", [(b"i", "image/jpeg")]))   # image: groq skipped
    assert [c[0] for c in calls] == ["gemini", "bedrock"]


def test_default_order_and_unconfigured_skipped(monkeypatch):
    calls = _providers(monkeypatch, fail=("bedrock", "groq"))
    assert run(llm.generate_json("s", "p")) == {"by": "gemini"}
    assert [c[0] for c in calls] == ["bedrock", "groq", "gemini"]
    calls = _providers(monkeypatch)
    monkeypatch.setattr(get_settings(), "gemini_api_key", "")
    bedrock._breakers["*"] = (__import__("time").monotonic() + 600, "test")
    assert run(llm.generate_json("s", "p")) == {"by": "groq"}
    assert [c[0] for c in calls] == ["groq"]


def test_generate_text_honours_primary(monkeypatch):
    monkeypatch.setattr(get_settings(), "llm_primary", "gemini")
    seen = []

    async def gem(system, prompt, *a, **kw):
        seen.append("gemini")
        return {"text": "hi"}

    monkeypatch.setattr(gemini, "generate_json", gem)
    assert run(llm.generate_text("s", "p")) == "hi" and seen == ["gemini"]


# ------------------------------------------------------------------ bedrock request
def test_converse_video_block_and_model(monkeypatch):
    req = bedrock._request("sys", "look", None, 0.2, False, "", (b"VID", "video/quicktime"))
    assert req["modelId"] == "m-main"
    blocks = req["messages"][0]["content"]
    assert blocks[0] == {"video": {"format": "mov", "source": {"bytes": b"VID"}}} and blocks[-1] == {"text": "look"}
    monkeypatch.setattr(get_settings(), "bedrock_video_model", "nova-video")
    req = bedrock._request("sys", "look", None, 0.2, False, "", (b"VID", "video/mp4"))
    assert req["modelId"] == "nova-video"
    assert req["messages"][0]["content"][0]["video"]["format"] == "mp4"
    assert bedrock._request("sys", "t", None, 0.2, False, "")["modelId"] == "m-main"


# ------------------------------------------------------------------ brain
def _agent():
    async def notify(c, t):
        pass

    store = MemoryStore()
    agent = brain.Agent(store, notify)
    for chat in ("c1", "c2", "c3"):  # sessions already woken: the gate is tested in test_sessions.py
        run(agent.sessions.start(chat))
    return agent, store


def test_brain_passes_video_only_when_present(monkeypatch):
    seen = []

    async def fake(system, prompt, images=None, video=None):
        seen.append((images, video, prompt))
        return {"language": "en-IN", "item": "washing machine", "confidence": 0.1, "next_question": "Any noise?"}

    monkeypatch.setattr(brain.llm, "generate_json", fake)
    agent, store = _agent()
    clip, frame = (b"mp4", "video/mp4"), (b"\xff\xd8jpg", "image/jpeg")
    _, case = run(agent.handle_message("c1", "drum not spinning", frame, video=clip))
    assert seen[0][1] == clip and seen[0][0] == [frame] and "video attached" in seen[0][2]
    assert len(case.image_keys) == 1
    assert run(store.get_media(case.image_keys[0])) == frame[0]

    run(agent.handle_message("c1", "it is loud", None))
    assert seen[1][1] is None


def test_brain_placeholder_is_video(monkeypatch):
    async def fake(system, prompt, images=None, video=None):
        return {"confidence": 0.1, "next_question": "?"}

    monkeypatch.setattr(brain.llm, "generate_json", fake)
    agent, _ = _agent()
    _, case = run(agent.handle_message("c2", "", (b"j", "image/jpeg"), video=(b"m", "video/mp4")))
    assert "[video]" in [t.text for t in case.history]


def test_brain_legacy_three_arg_llm_still_works(monkeypatch):
    async def fake(system, prompt, images=None):
        return {"confidence": 0.1, "next_question": "?"}

    monkeypatch.setattr(brain.llm, "generate_json", fake)
    agent, _ = _agent()
    run(agent.handle_message("c3", "hello there broken", (b"j", "image/jpeg")))


# ------------------------------------------------------------------ real ffmpeg (optional)
@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not installed")
def test_real_ffmpeg_frame_and_normalize(tmp_path, monkeypatch):
    clip = tmp_path / "t.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=10",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-shortest", "-pix_fmt", "yuv420p",
                    str(clip)], check=True)
    data = clip.read_bytes()
    assert run(media.extract_frame(data))[:2] == b"\xff\xd8"
    assert run(media.normalize_video(data, "video/mp4")) == (data, "video/mp4")   # short + mp4: untouched
    monkeypatch.setattr(get_settings(), "video_max_seconds", 1)
    out, mime = run(media.normalize_video(data, "video/mp4"))                      # too long: trimmed
    assert mime == "video/mp4" and out != data
    assert run(media.extract_audio(data))[:4] == b"OggS"
    assert run(media.extract_audio(out)) is None                                   # re-encoded copy is silent
