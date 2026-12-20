"""Strict wake-word gate: sessions, stop, inactivity sweeper, resume, Redis-backed guards, translation cache."""

import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from app import runtime, sessions
from app.agent import brain
from app.channels import waha as w
from app.config import get_settings
from app.sessions import MemoryRedis, Sessions
from test_conversation import ASK, CONFIDENT, KEY, make, run
from test_followups import idle, send_followup

IMG = (b"img", "image/jpeg")


def sleeper(monkeypatch, outputs=()):
    """An agent whose chat has NOT said the wake word yet."""
    agent = make(monkeypatch, outputs)
    run(agent.sessions.end(KEY, "test"))
    return agent


def no_llm(monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("the LLM must not be called for a chat without a session")

    monkeypatch.setattr(brain.llm, "generate_json", boom)
    monkeypatch.setattr(brain.llm, "generate_text", boom)


# ---------------------------------------------------------------- the gate
def test_no_session_means_ignored_completely(monkeypatch):
    agent = sleeper(monkeypatch)
    no_llm(monkeypatch)

    async def flow():
        for text in ("hello", "my fan is broken", "hi", "1", "stop", "stop reminders", "start reminders", "new"):
            assert not await agent.accepts(KEY, text, False), text
            r, c = await agent.handle_message(KEY, text, name="Stranger")
            assert r == [] and not c.history
        assert not await agent.accepts(KEY, "jugaad", True)                    # media never wakes the bot
        r, _ = await agent.handle_message(KEY, "my fan", IMG)
        assert r == []
        prof = await agent.store.get_profile(KEY)
        assert prof.first_seen == 0 and prof.name == "" and prof.last_seen == 0   # nothing stored about them
        assert not await agent.sessions.is_active(KEY) and agent.notes == []

    run(flow())


def test_jugaad_starts_session_and_welcomes(monkeypatch):
    agent = sleeper(monkeypatch)

    async def flow():
        assert await agent.accepts(KEY, "Jugaad!", False)
        r, c = await agent.handle_message(KEY, "Jugaad!")
        assert "I'm Jugaad Fixer" in r[0] and "Type *stop* anytime to end the session." in r[0]
        assert await agent.sessions.is_active(KEY) and c.active
        assert await agent.accepts(KEY, "my fan is broken", False) and await agent.accepts(KEY, "x", True)

    run(flow())


def test_wake_word_with_problem_goes_straight_to_diagnosis(monkeypatch):
    agent = sleeper(monkeypatch, [ASK])

    async def flow():
        r, c = await agent.handle_message(KEY, "jugaad my chair wobbles")
        assert r == ["Can you send a photo of the joint?"] and "I'm Jugaad Fixer" not in r[0]
        assert c.history[0].text == "my chair wobbles" and await agent.sessions.is_active(KEY)

    run(flow())


# ---------------------------------------------------------------- waha handler: zero WAHA traffic
def _strict_waha(monkeypatch, agent):
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path))
        raise AssertionError(f"WAHA must not be called: {req.method} {req.url.path}")

    monkeypatch.setattr(w, "_http", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(runtime, "agent", agent)
    return calls


@pytest.mark.parametrize("payload", [
    {"id": "t1", "from": "9198@c.us", "body": "hello there", "type": "chat"},
    {"id": "t2", "from": "9198@c.us", "body": "my mixer is broken", "type": "chat"},
    {"id": "v1", "from": "9198@c.us", "body": "", "hasMedia": True, "type": "ptt",
     "media": {"url": "http://localhost:3000/api/files/x.oga", "mimetype": "audio/ogg"}},
    {"id": "i1", "from": "9198@c.us", "body": "jugaad", "hasMedia": True, "type": "image",
     "media": {"url": "http://localhost:3000/api/files/x.jpg", "mimetype": "image/jpeg"}},
    {"id": "d1", "from": "9198@c.us", "body": "", "hasMedia": True, "type": "document",
     "media": {"url": "http://localhost:3000/api/files/x.pdf", "mimetype": "application/pdf"}},
])
def test_waha_handler_makes_no_calls_without_session(monkeypatch, payload):
    agent = sleeper(monkeypatch)
    no_llm(monkeypatch)
    calls = _strict_waha(monkeypatch, agent)
    downloads = []

    async def dl(url):
        downloads.append(url)
        return b"x"

    monkeypatch.setattr(w.waha, "download", dl)
    run(w._handle_message("default", {**payload, "from": "9198@c.us"}))
    assert calls == [] and downloads == [] and agent.notes == []


def test_waha_handler_works_inside_a_session(monkeypatch):
    agent = make(monkeypatch, [ASK])
    key = w.conv_key("default", "9198@c.us")
    run(agent.sessions.start(key))
    sent = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append((req.url.path, json.loads(req.content) if req.content else None))
        return httpx.Response(200, json={})

    monkeypatch.setattr(w, "_http", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(runtime, "agent", agent)
    run(w._handle_message("default", {"id": "a", "from": "9198@c.us", "body": "chair wobbles", "type": "chat"}))
    paths = [p for p, _ in sent]
    assert "/api/sendSeen" in paths and "/api/sendText" in paths


# ---------------------------------------------------------------- stop
def test_stop_ends_session_and_next_message_is_ignored(monkeypatch):
    agent = make(monkeypatch, [ASK])

    async def flow():
        await agent.handle_message(KEY, "chair wobbles")
        r, c = await agent.handle_message(KEY, "Stop")
        assert r == ["👋 Session ended. I'll remember your *wooden dining chair* - type *jugaad* anytime to continue."]
        assert not await agent.sessions.is_active(KEY) and c.history      # the case is kept
        assert not await agent.accepts(KEY, "are you there?", False)
        r, _ = await agent.handle_message(KEY, "are you there?")
        assert r == []
        assert (await agent.store.get_case(KEY)).device.item == "wooden dining chair"

    run(flow())


@pytest.mark.parametrize("word", ["stop", "bye", "exit", "end", "bas", "bas karo", "band karo", "khatam",
                                  "ruk jao", "stop jugaad", "bye jugaad"])
def test_every_end_word(monkeypatch, word):
    agent = make(monkeypatch)

    async def flow():
        r, _ = await agent.handle_message(KEY, word)
        assert r[0].startswith("👋 Session ended. Type *jugaad* anytime") and not await agent.sessions.is_active(KEY)

    run(flow())


def test_stop_is_localised(monkeypatch):
    agent = make(monkeypatch, [{**ASK, "language": "hi-IN"}])

    async def flow():
        await agent.handle_message(KEY, "chair wobbles")
        r, _ = await agent.handle_message(KEY, "bas")
        assert r[0].startswith("TRANSLATED 👋 Session ended")

    run(flow())


def test_reminder_opt_out_needs_a_session(monkeypatch):
    agent = sleeper(monkeypatch)

    async def flow():
        r, _ = await agent.handle_message(KEY, "stop reminders")
        assert r == [] and not (await agent.store.get_profile(KEY)).followups_opt_out
        await agent.handle_message(KEY, "jugaad")
        r, _ = await agent.handle_message(KEY, "stop reminders")
        assert "no more reminders" in r[0] and (await agent.store.get_profile(KEY)).followups_opt_out
        assert await agent.sessions.is_active(KEY)                       # opting out does not end the session
        r, _ = await agent.handle_message(KEY, "reminders on")
        assert "back on" in r[0]

    run(flow())


# ---------------------------------------------------------------- inactivity sweeper
def test_sweeper_ends_session_and_sends_one_notice(monkeypatch):
    agent = make(monkeypatch, [ASK])

    async def flow():
        await agent.handle_message(KEY, "chair wobbles")
        assert await agent.sweep_sessions() == 0 and agent.notes == []       # still fresh
        later = time.time() + 16 * 60
        assert await agent.sweep_sessions(later) == 1
        assert agent.notes == [(KEY, "⏸️ Session ended after 15 minutes of quiet. "
                                     "Type *jugaad* to continue - I'll remember your *wooden dining chair*.")]
        assert not await agent.sessions.is_active(KEY)
        assert await agent.sweep_sessions(later + 60) == 0 and len(agent.notes) == 1   # never twice
        assert not await agent.accepts(KEY, "hello", False)

    run(flow())


def test_sweeper_sends_nothing_after_stop_or_when_notice_is_off(monkeypatch):
    agent = make(monkeypatch)

    async def flow():
        await agent.handle_message(KEY, "stop")
        assert await agent.sweep_sessions(time.time() + 3600) == 0 and agent.notes == []
        await agent.handle_message(KEY, "jugaad")
        monkeypatch.setattr(get_settings(), "session_end_notice", False)
        assert await agent.sweep_sessions(time.time() + 3600) == 1 and agent.notes == []

    run(flow())


def test_sweeper_extends_session_while_guide_is_building(monkeypatch):
    agent = make(monkeypatch, [ASK])

    async def flow():
        await agent.handle_message(KEY, "chair wobbles")
        case = await agent.store.get_case(KEY)
        case.guide_status = "building"
        await agent.store.save_case(case)
        await agent.sessions.start(KEY, now=time.time() - 20 * 60)
        assert await agent.sweep_sessions() == 0 and agent.notes == []
        assert await agent.sessions.is_active(KEY) and not await agent.sessions.expired()

    run(flow())


def test_guide_delivery_counts_as_activity_but_never_revives(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        await agent.handle_message(KEY, "chair wobbles")
        await asyncio.gather(*agent._tasks)
        old = time.time() - 14 * 60
        await agent.sessions.start(KEY, now=old)
        case = await agent.store.get_case(KEY)
        case.guide_status = ""
        await agent.store.save_case(case)
        await agent._deliver_guide(KEY)
        assert await agent.sessions._mem.zscore("jf:sess:z", KEY) > old + 600
        await agent.sessions.end(KEY, "stop")
        await agent.sessions.touch(KEY)
        assert not await agent.sessions.is_active(KEY)

    run(flow())


# ---------------------------------------------------------------- memory across sessions
def test_resume_within_window_and_fresh_after(monkeypatch):
    agent = sleeper(monkeypatch, [ASK])

    async def flow():
        _, c1 = await agent.handle_message(KEY, "jugaad my chair wobbles", name="Asha")
        await agent.handle_message(KEY, "stop")
        r, c2 = await agent.handle_message(KEY, "jugaad")
        assert len(r) == 1 and r[0].startswith("👋 Welcome back, Asha! Let's continue with your *wooden dining chair*.")
        assert "We were checking _loose joint_" in r[0] and "Can you send a photo of the joint?" in r[0]  # where we were
        assert "new*" in r[0]
        assert c2.case_id == c1.case_id and len(c2.history) == len(c1.history)
        await agent.handle_message(KEY, "bye")
        case = await agent.store.get_case(KEY)
        case.last_active_at = time.time() - 73 * 3600
        await agent.store.save_case(case)
        r, c3 = await agent.handle_message(KEY, "jugaad")
        assert c3.case_id != c1.case_id and "I'm Jugaad Fixer" in r[0] and "Let's continue" not in r[0]

    run(flow())


def test_done_case_is_not_resumed_and_welcome_back_uses_past_repair(monkeypatch):
    agent = sleeper(monkeypatch, [CONFIDENT])

    async def flow():
        _, c1 = await agent.handle_message(KEY, "jugaad chair wobbles", name="Asha")
        await asyncio.gather(*agent._tasks)
        case = await agent.store.get_case(KEY)
        case.stage = brain.Stage.DONE
        await agent.store.save_case(case)
        await agent.handle_message(KEY, "stop")
        r, c2 = await agent.handle_message(KEY, "jugaad")
        assert c2.case_id != c1.case_id
        assert "Welcome back, Asha! Last time we worked on your *wooden dining chair*" in r[0]
        assert "Let's continue" not in r[0] and "Type *stop* anytime" in r[0]

    run(flow())


# ---------------------------------------------------------------- follow-up replies
def test_followup_reply_needs_no_wake_word_and_does_not_start_session_when_sent(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        _, case = await agent.handle_message(KEY, "chair wobbles", IMG)
        await asyncio.gather(*agent._tasks)
        await agent.handle_message(KEY, "bye")
        await send_followup(agent, case)
        assert agent.notes and "Checking in about your" in agent.notes[-2][1]  # the text, then the tap-to-answer menu
        assert agent.notes[-1][1].question == "How did the repair go?"
        assert not await agent.sessions.is_active(KEY)                       # sending it starts nothing
        assert await agent.accepts(KEY, "1", False) and not await agent.accepts(KEY, "thanks", False)
        assert await agent.accepts(KEY, "fixed it", False) and await agent.accepts(KEY, "need help", False)  # poll taps
        assert not await agent.accepts(KEY, "1", True)
        r, _ = await agent.handle_message(KEY, "1")
        assert "Wonderful" in r[0] and await agent.sessions.is_active(KEY)

    run(flow())


def test_number_without_pending_followup_is_ignored(monkeypatch):
    agent = sleeper(monkeypatch)

    async def flow():
        assert not await agent.accepts(KEY, "1", False)
        r, _ = await agent.handle_message(KEY, "1")
        assert r == [] and not await agent.sessions.is_active(KEY)
        prof = await agent.store.get_profile(KEY)
        prof.pending_followup = {"repair_id": "r", "day": 1, "sent_at": time.time() - 4 * 86400}   # expired
        await agent.store.save_profile(prof)
        assert not await agent.accepts(KEY, "1", False)

    run(flow())


def test_followup_opt_out_answer_is_accepted_without_a_session(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        _, case = await agent.handle_message(KEY, "chair wobbles", IMG)
        await asyncio.gather(*agent._tasks)
        await agent.handle_message(KEY, "stop")
        await send_followup(agent, case)
        r, _ = await agent.handle_message(KEY, "stop reminders")
        assert "no more reminders" in r[0] and not await agent.sessions.is_active(KEY)

    run(flow())


# ---------------------------------------------------------------- Sessions store (in-memory) + Redis keys
class SpyRedis(MemoryRedis):
    """A hand-written fake of the redis client that records which commands we send."""

    def __init__(self):
        super().__init__()
        self.log = []

    async def set(self, key, value, ex=None, nx=False):
        self.log.append(("set", key, ex, nx))
        return await super().set(key, value, ex=ex, nx=nx)

    async def expire(self, key, seconds):
        self.log.append(("expire", key, seconds))
        return await super().expire(key, seconds)

    async def incr(self, key):
        self.log.append(("incr", key))
        return await super().incr(key)


def test_session_lifecycle_and_redis_keys():
    r = SpyRedis()
    s = Sessions(client=r)

    async def flow():
        await s.start("wa:x:1@c.us", now=1000)
        assert await s.is_active("wa:x:1@c.us") and not await s.is_active("wa:x:2@c.us")
        assert ("set", "jf:sess:wa:x:1@c.us", 900, False) in r.log
        assert await r.zscore("jf:sess:z", "wa:x:1@c.us") == 1000
        assert await s.expired(1000 + 899) == [] and await s.expired(1000 + 901) == ["wa:x:1@c.us"]
        assert await s.touch("wa:x:1@c.us", now=2000) and await r.zscore("jf:sess:z", "wa:x:1@c.us") == 2000
        assert not await s.touch("wa:x:2@c.us")
        assert await s.end("wa:x:1@c.us", "stop") is True and await s.end("wa:x:1@c.us", "stop") is False
        assert not await s.is_active("wa:x:1@c.us") and await r.zscore("jf:sess:z", "wa:x:1@c.us") is None

    run(flow())


def test_session_key_expires_by_ttl(monkeypatch):
    t = [1000.0]
    monkeypatch.setattr(sessions, "_now", lambda: t[0])
    s = Sessions()

    async def flow():
        await s.start("c")
        t[0] += 899
        assert await s.is_active("c")
        t[0] += 2
        assert not await s.is_active("c")

    run(flow())


def test_redis_dedup_and_flood_guard():
    r = SpyRedis()
    s = Sessions(client=r)

    async def flow():
        assert await s.first_time("ABC") is True and await s.first_time("ABC") is False
        assert ("set", "jf:seen:ABC", 86400, True) in r.log
        hits = [await s.flooding("chat", 3) for _ in range(5)]
        assert hits == [False, False, False, True, True]
        assert sum(1 for e in r.log if e[0] == "expire") == 1 and any(e[1].startswith("jf:flood:chat:") for e in r.log if e[0] == "incr")
        assert not await s.flooding("other", 3)

    run(flow())


def test_webhook_dedup_and_flood_use_the_sessions_store(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app

    r = SpyRedis()
    monkeypatch.setattr(runtime.agent, "sessions", Sessions(client=r))
    monkeypatch.setattr(get_settings(), "webhook_secret", "")
    seen = []

    async def fake(session, payload):
        seen.append(payload["id"])

    monkeypatch.setattr(w, "_handle_message", fake)
    c = TestClient(app)
    ev = {"event": "message", "session": get_settings().waha_session,
          "payload": {"id": "dup", "from": "9198@c.us", "fromMe": False, "body": "x"}}
    c.post("/webhook/waha", json=ev)
    c.post("/webhook/waha", json=ev)
    assert seen == ["dup"] and "jf:seen:dup" in r.keys()


def test_unreachable_redis_falls_back_to_memory_and_retries_later():
    s = Sessions(redis_url="redis://127.0.0.1:1/0")

    async def flow():
        await s.start("c")
        assert await s.is_active("c") and not s.connected
        d = await s.diag()
        assert d == {"configured": True, "connected": False, "active_sessions": 1}
        assert s._retry_at > time.time() + 30                             # next attempt in ~60 s, not per message

    run(flow())


def test_diag_without_redis():
    d = run(Sessions(redis_url="").diag())
    assert d == {"configured": False, "connected": False, "active_sessions": 0}


# ---------------------------------------------------------------- translation cache
def test_localize_cache_saves_the_second_llm_call(monkeypatch):
    agent = make(monkeypatch)
    calls = []

    async def counting(system, prompt, *a, **k):
        calls.append(prompt)
        return "NAMASTE"

    monkeypatch.setattr(brain.llm, "generate_text", counting)
    from app.agent.case import Case

    async def flow():
        hi, ta = Case(chat_id="c", language="hi-IN"), Case(chat_id="c", language="ta-IN")
        assert await agent.localize("Hello there", hi) == "NAMASTE"
        assert await agent.localize("Hello there", hi) == "NAMASTE" and len(calls) == 1
        await agent.localize("Hello there", ta)                                  # other language: its own entry
        assert len(calls) == 2
        assert await agent.localize("Hello there", Case(chat_id="c", language="en-IN")) == "Hello there"
        assert any(k.startswith("jf:l10n:hi-IN:") for k in agent.sessions._mem.keys())

    run(flow())


def test_localize_failure_is_not_cached(monkeypatch):
    agent = make(monkeypatch)
    n = []

    async def flaky(system, prompt, *a, **k):
        n.append(1)
        if len(n) == 1:
            raise RuntimeError("quota")
        return "OK"

    monkeypatch.setattr(brain.llm, "generate_text", flaky)
    from app.agent.case import Case

    async def flow():
        c = Case(chat_id="c", language="hi-IN")
        assert await agent.localize("Hi", c) == "Hi"
        assert await agent.localize("Hi", c) == "OK"

    run(flow())


def test_agent_default_sessions_are_independent():
    a, b = brain.Agent(SimpleNamespace(), None), brain.Agent(SimpleNamespace(), None)
    run(a.sessions.start("x"))
    assert not run(b.sessions.is_active("x"))
