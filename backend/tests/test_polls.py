"""WhatsApp polls as tap-to-choose menus: sendPoll out, poll.vote in, text fallback."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent.choices import Choice, Option
from app.channels import waha as w
from app.config import get_settings

CHAT = "919811111111@c.us"
KEY = w.conv_key("default", CHAT)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "webhook_secret", "")
    monkeypatch.setattr(s, "waha_session", "default")
    monkeypatch.setattr(s, "use_polls", True)
    from app import runtime
    from app.sessions import Sessions

    monkeypatch.setattr(runtime.agent, "sessions", Sessions())


def _choice() -> Choice:
    return Choice("What next?", [Option("Start the repair", "start"), Option("Send me a video", "video"),
                                 Option("Something else", "new")])


def _mock(monkeypatch, poll_status=200, poll_body=None):
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        calls.append((req.url.path, body))
        if req.url.path == "/api/sendPoll":
            return httpx.Response(poll_status, json=poll_body if poll_body is not None else {"id": "true_9198@c.us_ABC"})
        return httpx.Response(200, json={})
    monkeypatch.setattr(w, "_http", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    return calls


def _store():
    from app import runtime
    return runtime.agent.sessions


def test_choice_sends_poll_and_remembers_it(monkeypatch):
    calls = _mock(monkeypatch)
    asyncio.run(w.notify(KEY, _choice()))
    assert [c[0] for c in calls] == ["/api/sendPoll"]
    assert calls[0][1] == {"session": "default", "chatId": CHAT, "poll": {
        "name": "What next?", "options": ["Start the repair", "Send me a video", "Something else"],
        "multipleAnswers": False}}
    stored = asyncio.run(_store().get_json("jf:poll:true_9198@c.us_ABC"))
    assert stored == {"chat": CHAT, "options": {"Start the repair": "start", "Send me a video": "video",
                                                "Something else": "new"}}
    assert asyncio.run(_store().get_json("jf:poll:ABC")) == stored   # bare id form too


def test_poll_limits(monkeypatch):
    calls = _mock(monkeypatch)
    big = Choice("q" * 400, [Option(f"{'x' * 150}{i}", f"c{i}") for i in range(20)])
    asyncio.run(w.notify(KEY, big))
    poll = calls[0][1]["poll"]
    assert len(poll["name"]) == 255 and len(poll["options"]) == 12 and all(len(o) <= 100 for o in poll["options"])


def test_non_2xx_falls_back_to_text(monkeypatch):
    calls = _mock(monkeypatch, poll_status=400)
    asyncio.run(w.notify(KEY, _choice()))
    assert [c[0] for c in calls] == ["/api/sendPoll", "/api/sendText"]
    assert calls[1][1]["text"] == _choice().as_text()
    assert asyncio.run(_store().get_json("jf:poll:ABC")) is None


def test_polls_off_sends_text(monkeypatch):
    monkeypatch.setattr(get_settings(), "use_polls", False)
    calls = _mock(monkeypatch)
    asyncio.run(w.notify(KEY, _choice()))
    assert [c[0] for c in calls] == ["/api/sendText"] and "1️⃣ Start the repair" in calls[0][1]["text"]


def test_plain_text_unchanged(monkeypatch):
    calls = _mock(monkeypatch)
    asyncio.run(w.notify(KEY, "hello"))
    assert [c[0] for c in calls] == ["/api/sendText"]


# ---------------------------------------------------------------- votes
class _Lock:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *a):
        return None


class _Agent:
    def __init__(self, accept=True):
        self.got, self.accept = [], accept
        self.case = SimpleNamespace(reply_in_voice=False, language="en-IN")
        self.store = SimpleNamespace(get_case=lambda k: None, save_case=lambda c: None)

    def lock(self, key):
        return _Lock()

    async def accepts(self, key, text, has_media=False):
        self.got.append(("accepts", key, text))
        return self.accept

    async def handle_message(self, key, text, image=None, video=None, **kw):
        self.got.append(("handle", key, text))
        return ["done"], self.case


def _vote(poll_id="true_9198@c.us_ABC", labels=("Send me a video",), from_me=False, event="poll.vote",
          session="default", voter=CHAT):
    return {"event": event, "session": session, "payload": {
        "vote": {"id": "v1", "from": voter, "to": "bot@c.us", "fromMe": from_me,
                 "selectedOptions": list(labels), "timestamp": 1},
        "poll": {"id": poll_id, "from": "bot@c.us", "to": CHAT, "fromMe": True}}}


def _setup(monkeypatch, agent):
    """Send a poll for real (stores the mapping), then swap in the fake agent that shares the same sessions."""
    import app.runtime as rt

    _mock(monkeypatch)
    asyncio.run(w.notify(KEY, _choice()))
    agent.sessions = rt.agent.sessions
    monkeypatch.setattr(rt, "agent", agent)


def _deliver(ev):
    from app.main import app

    r = TestClient(app).post("/webhook/waha", json=ev)
    assert r.status_code == 200


def test_vote_runs_the_command_through_the_gate(monkeypatch):
    agent = _Agent()
    _setup(monkeypatch, agent)
    _deliver(_vote())
    assert agent.got == [("accepts", KEY, "video"), ("handle", KEY, "video")]


def test_vote_with_bare_poll_id_and_case_difference(monkeypatch):
    agent = _Agent()
    _setup(monkeypatch, agent)
    _deliver(_vote(poll_id="ABC", labels=("start THE repair",)))
    assert agent.got[-1] == ("handle", KEY, "start")


def test_vote_gate_closed_does_not_reply(monkeypatch):
    agent = _Agent(accept=False)
    _setup(monkeypatch, agent)
    _deliver(_vote())
    assert agent.got == [("accepts", KEY, "video")]


def test_duplicate_vote_processed_once(monkeypatch):
    agent = _Agent()
    _setup(monkeypatch, agent)
    _deliver(_vote())
    _deliver(_vote())
    assert [g for g in agent.got if g[0] == "handle"] == [("handle", KEY, "video")]
    _deliver(_vote(labels=("Something else",)))   # a different choice is a new vote
    assert [g[2] for g in agent.got if g[0] == "handle"] == ["video", "new"]


@pytest.mark.parametrize("ev", [
    _vote(poll_id="unknown_poll"),
    _vote(from_me=True),
    _vote(labels=()),
    _vote(labels=("not an option",)),
    _vote(event="poll.vote.failed"),
    _vote(session="other"),
])
def test_ignored_votes(monkeypatch, ev):
    agent = _Agent()
    _setup(monkeypatch, agent)
    _deliver(ev)
    assert agent.got == []


def test_webhook_subscribes_to_poll_votes():
    assert "poll.vote" in w.WEBHOOK_EVENTS and "poll.vote" in w.our_webhook()["events"]
