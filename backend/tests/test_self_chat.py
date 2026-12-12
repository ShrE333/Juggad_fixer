"""Self-chat mode: privacy filter, bot-echo loop guard, wake word gating."""

import asyncio

from fastapi.testclient import TestClient

from app.agent import brain
from app.channels import waha as wa
from app.store import MemoryStore

ME = {"id": "919876543210@c.us", "pushName": "Asha"}


def msg(**kw):
    base = {"id": "true_x_1", "fromMe": True, "source": "app", "from": "1111@lid", "to": "1111@lid", "body": "hi"}
    return {**base, **kw}


# --- privacy filter / loop guard ------------------------------------------------
def test_only_users_own_typing_in_self_chat_passes():
    ok = wa._is_user_self_chat_message
    assert ok(msg(), ME)                                                        # typed in "Message yourself"
    assert ok(msg(**{"from": "919876543210@c.us", "to": "919876543210@c.us"}), ME)
    assert ok(msg(**{"from": "1111@lid", "to": "919876543210@c.us"}), ME)       # mixed id forms
    assert not ok(msg(fromMe=False, **{"from": "9190000@c.us", "to": "919876543210@c.us"}), ME)  # a friend
    assert not ok(msg(**{"to": "9190000@c.us"}), ME)                            # user texting a friend
    assert not ok(msg(source="api"), ME)                                        # our own reply
    assert not ok(msg(body=wa.BOT_MARK + "🟢 You can fix this"), ME)            # our reply, no source field
    wa._sent_ids.append("true_sent_9")
    assert not ok(msg(id="true_sent_9", source=None), ME)                       # our voice note


def test_webhook_drops_other_chats_before_any_processing(monkeypatch):
    handled = []

    async def fake_handle(session, payload):
        handled.append(payload["id"])

    monkeypatch.setattr(wa, "_handle_message", fake_handle)
    # This test is about the privacy filter, not auth: ignore any WEBHOOK_SECRET in a local .env.
    monkeypatch.setattr(wa.get_settings(), "webhook_secret", "")
    from app.main import app

    c = TestClient(app)
    friend = {"event": "message.any", "session": "jf_a", "me": ME,
              "payload": msg(id="f1", fromMe=False, **{"from": "9190000@c.us", "to": "919876543210@c.us"})}
    group = {"event": "message.any", "session": "jf_a", "me": ME,
             "payload": msg(id="g1", fromMe=False, **{"from": "123@g.us", "to": "123@g.us"})}
    mine = {"event": "message.any", "session": "jf_a", "me": ME, "payload": msg(id="m1")}
    for e in (friend, group, mine, mine):  # duplicate delivery of "mine" too
        assert c.post("/webhook/waha", json=e).status_code == 200
    assert handled == ["m1"]


# --- wake word gating ----------------------------------------------------------
def test_sleeps_until_wake_word_and_goes_quiet_on_bye(monkeypatch):
    async def fake_json(system, prompt, images=None):
        return {"language": "en-IN", "item": "table fan", "confidence": 0.3,
                "next_question": "Does the fan hum when switched on?"}

    monkeypatch.setattr(brain.llm, "generate_json", fake_json)

    async def notify(k, t):
        pass

    agent = brain.Agent(MemoryStore(), notify)
    key = "wa:jf_a"

    async def flow():
        r, c = await agent.handle_self_chat(key, "buy milk")          # just a note to self
        assert r == [] and c is None
        r, c = await agent.handle_self_chat(key, "Jugaad")
        assert "Jugaad Fixer" in r[0] and c.active
        r, c = await agent.handle_self_chat(key, "my fan is slow")
        assert r == ["Does the fan hum when switched on?"]
        r, c = await agent.handle_self_chat(key, "bye")
        assert "quiet" in r[0] and not c.active
        r, c = await agent.handle_self_chat(key, "remember to call mom")
        assert r == []
        r, c = await agent.handle_self_chat(key, "jugad, it hums")    # wake + message, continues the case
        assert r == ["Does the fan hum when switched on?"]

    asyncio.run(flow())


def test_self_chat_addressed_by_lid():
    """WhatsApp's newer self-chat form: sent from the phone number to the account's hidden LID."""
    ok = wa._is_user_self_chat_message
    me_no_lid = {"id": "919876543210@c.us", "pushName": "Asha"}
    payload = msg(**{"from": "919876543210@c.us", "to": "55512345@lid"})
    assert not ok(payload, me_no_lid)                                   # without knowing the LID...
    assert ok(payload, me_no_lid, {"919876543210", "55512345"})         # ...looked up from WAHA: accepted
    assert not ok(msg(**{"from": "919876543210@c.us", "to": "777@lid"}), me_no_lid, {"919876543210", "55512345"})
    raw = msg(**{"from": "919876543210@c.us", "to": "x@lid", "_data": {"Info": {"Chat": "55512345@lid", "Sender": "55512345:7@lid"}}})
    assert ok(raw, me_no_lid)                                           # GOWS raw info: Chat == Sender
