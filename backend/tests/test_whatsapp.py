"""Business-number WhatsApp channel: webhook filtering, keys, flood guard, send_file, voice, media hints."""

import asyncio
import base64
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.channels import waha as w
from app.config import get_settings


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "webhook_secret", "")
    monkeypatch.setattr(s, "waha_session", "default")
    from app import runtime
    from app.sessions import Sessions

    monkeypatch.setattr(runtime.agent, "sessions", Sessions())   # fresh de-dup / flood state


def _event(frm="919811111111@c.us", mid="m1", session="default", from_me=False, event="message", **extra):
    return {"event": event, "session": session,
            "payload": {"id": mid, "from": frm, "fromMe": from_me, "body": "hello", **extra}}


def _post(monkeypatch, ev):
    from app.main import app

    seen = []

    async def fake(session, payload):
        seen.append((session, payload["from"]))

    monkeypatch.setattr(w, "_handle_message", fake)
    r = TestClient(app).post("/webhook/waha", json=ev)
    assert r.status_code == 200
    return seen


def test_accepts_1to1_message(monkeypatch):
    assert _post(monkeypatch, _event()) == [("default", "919811111111@c.us")]
    assert _post(monkeypatch, _event(frm="1234567@lid", mid="m2")) == [("default", "1234567@lid")]


@pytest.mark.parametrize("ev", [
    _event(frm="1203@g.us", mid="g"),
    _event(frm="1203@newsletter", mid="n"),
    _event(frm="status@broadcast", mid="b"),
    _event(from_me=True, mid="f"),
    _event(session="other", mid="o"),
    _event(event="session.status", mid="s"),
])
def test_drops_unwanted_events(monkeypatch, ev):
    assert _post(monkeypatch, ev) == []


def test_duplicate_delivery_is_dropped(monkeypatch):
    assert len(_post(monkeypatch, _event(mid="dup"))) == 1
    assert _post(monkeypatch, _event(mid="dup")) == []


def test_secret_is_enforced(monkeypatch):
    from app.main import app

    monkeypatch.setattr(get_settings(), "webhook_secret", "s3")
    assert TestClient(app).post("/webhook/waha", json=_event()).status_code == 401
    assert TestClient(app).post("/webhook/waha?secret=s3", json=_event()).status_code == 200


def test_flood_guard(monkeypatch):
    got = [len(_post(monkeypatch, _event(mid=f"x{i}"))) for i in range(w.FLOOD_LIMIT + 5)]
    assert sum(got) == w.FLOOD_LIMIT
    assert _post(monkeypatch, _event(frm="919822222222@c.us", mid="other")) != []   # other chats unaffected


def test_conv_key_roundtrip():
    for chat in ("919811111111@c.us", "1234567@lid"):
        key = w.conv_key("default", chat)
        assert key == f"wa:default:{chat}"
        assert w.parse_key(key) == ("default", chat) and w.is_whatsapp(key)
    assert w.parse_key("web:abc") is None and w.parse_key("dev:local") is None
    assert not w.is_whatsapp("wa:") and not w.is_whatsapp("dev:local")


def _mock(monkeypatch, status=200):
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        calls.append((req.method, req.url.path, body))
        return httpx.Response(status, json={})
    monkeypatch.setattr(w, "_http", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    return calls


def test_send_file_posts_base64(monkeypatch):
    calls = _mock(monkeypatch)
    ok = asyncio.run(w.send_file(w.conv_key("default", "9198@c.us"), b"%PDF-1", "guide.pdf", "application/pdf", "Your guide"))
    assert ok
    _m, path, body = calls[0]
    assert path == "/api/sendFile" and body["session"] == "default" and body["chatId"] == "9198@c.us"
    assert body["caption"] == "Your guide"
    assert body["file"] == {"mimetype": "application/pdf", "filename": "guide.pdf", "data": base64.b64encode(b"%PDF-1").decode()}


def test_send_file_false_on_error_and_non_whatsapp(monkeypatch):
    calls = _mock(monkeypatch, status=400)
    assert asyncio.run(w.send_file(w.conv_key("default", "9198@c.us"), b"x", "g.pdf", "application/pdf", "")) is False
    calls.clear()
    assert asyncio.run(w.send_file("web:abc", b"x", "g.pdf", "application/pdf", "")) is False
    assert calls == []


def test_notify_ignores_non_whatsapp(monkeypatch):
    calls = _mock(monkeypatch)
    asyncio.run(w.notify("dev:local", "hi"))
    assert calls == []
    asyncio.run(w.notify(w.conv_key("default", "9198@c.us"), "hi"))
    assert calls[0][1] == "/api/sendText" and calls[0][2]["text"] == "hi"


class _Lock:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *a):
        return None


class FakeAgent:
    def __init__(self):
        self.got = []
        self.fresh = SimpleNamespace(reply_in_voice=False)
        self.case = SimpleNamespace(reply_in_voice=False, language="hi-IN")

        async def get_case(key):
            return self.fresh

        async def save_case(c):
            pass
        self.store = SimpleNamespace(get_case=get_case, save_case=save_case)

    def lock(self, key):
        return _Lock()

    async def accepts(self, key, text, has_media=False):
        return True

    async def handle_message(self, key, text, image=None, video=None):
        self.got.append((key, text, image))
        return ["ok reply"], self.case


def _run_handler(monkeypatch, payload, agent, voice_stub=None):
    import app.runtime as rt

    calls = _mock(monkeypatch)
    monkeypatch.setattr(rt, "agent", agent)
    if voice_stub:
        monkeypatch.setattr(w, "voice", voice_stub)

    async def dl(url):
        return b"bytes"
    monkeypatch.setattr(w.waha, "download", dl)

    async def go():
        await w._handle_message("default", payload)
        await asyncio.sleep(0)
    asyncio.run(go())
    return calls


def test_voice_note_is_transcribed_for_the_agent(monkeypatch):
    agent = FakeAgent()

    async def transcribe(audio, mime):
        return "mera mixer nahi chal raha", "hi-IN"

    async def synthesize(text, language):
        return None
    stub = SimpleNamespace(transcribe=transcribe, synthesize=synthesize)
    payload = {"id": "v1", "from": "9198@c.us", "body": "", "hasMedia": True, "type": "ptt",
               "media": {"url": "http://localhost:3000/api/files/x.oga", "mimetype": "audio/ogg; codecs=opus"}}
    calls = _run_handler(monkeypatch, payload, agent, stub)
    assert agent.got == [("wa:default:9198@c.us", "mera mixer nahi chal raha", None)]
    assert agent.fresh.reply_in_voice is True
    paths = [c[1] for c in calls]
    assert "/api/sendSeen" in paths and "/api/startTyping" in paths and "/api/sendText" in paths


def test_failed_transcription_asks_to_retry(monkeypatch):
    agent = FakeAgent()

    async def transcribe(audio, mime):
        return "", None
    stub = SimpleNamespace(transcribe=transcribe, synthesize=None)
    payload = {"id": "v2", "from": "9198@c.us", "hasMedia": True, "type": "ptt",
               "media": {"url": "http://x/api/files/a", "mimetype": "audio/ogg"}}
    calls = _run_handler(monkeypatch, payload, agent, stub)
    assert agent.got == []
    sent = [c[2]["text"] for c in calls if c[1] == "/api/sendText"]
    assert len(sent) == 1 and "type it" in sent[0]


def test_unsupported_media_gets_a_hint(monkeypatch):
    agent = FakeAgent()
    payload = {"id": "vid", "from": "9198@c.us", "hasMedia": True, "type": "document",
               "media": {"url": "http://x/api/files/v", "mimetype": "application/pdf"}}
    calls = _run_handler(monkeypatch, payload, agent)
    assert agent.got == []
    sent = [c[2]["text"] for c in calls if c[1] == "/api/sendText"]
    assert sent == [w.HINT_MEDIA]


def test_image_goes_to_agent(monkeypatch):
    agent = FakeAgent()
    payload = {"id": "img", "from": "9198@c.us", "body": "broken", "hasMedia": True, "type": "image",
               "media": {"url": "http://x/api/files/i", "mimetype": "image/jpeg"}}
    _run_handler(monkeypatch, payload, agent)
    assert agent.got == [("wa:default:9198@c.us", "broken", (b"bytes", "image/jpeg"))]


def test_handler_sends_a_choice_reply_as_a_poll(monkeypatch):
    from app import runtime
    from app.agent.choices import Choice, Option
    from app.sessions import Sessions

    class ChoiceAgent(FakeAgent):
        async def handle_message(self, key, text, image=None, video=None, **kw):
            return ["ok", Choice("Next?", [Option("Yes", "yes"), Option("No", "no")])], self.case

    agent = ChoiceAgent()
    agent.sessions = Sessions()
    monkeypatch.setattr(get_settings(), "use_polls", True)
    calls = _run_handler(monkeypatch, {"id": "c1", "from": "9198@c.us", "body": "jugaad", "type": "chat"}, agent)
    assert [c[1] for c in calls if c[1] in ("/api/sendText", "/api/sendPoll")] == ["/api/sendText", "/api/sendPoll"]
