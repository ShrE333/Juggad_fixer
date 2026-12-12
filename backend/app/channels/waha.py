"""WhatsApp via WAHA - "bot in your own chat" mode.

There is no bot phone number. Each user links THEIR WhatsApp to WAHA by scanning
a QR on our website (one WAHA session per user). The bot then lives only in the
user's own "Message yourself" chat:

  * every event from any other chat is dropped on arrival - not read, stored or logged;
  * the bot sleeps until the user types the wake word ("jugaad");
  * the bot's own replies also appear as "fromMe" messages in that chat, so we drop
    anything sent via the API (payload.source == "api"), anything carrying our
    invisible marker, and any id we sent - otherwise the bot would talk to itself.

Conversation key for a WhatsApp user = "wa:<waha session name>".
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from collections import deque
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request

from app.ai import sarvam
from app.config import get_settings

log = logging.getLogger(__name__)
router = APIRouter()

_http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0))
_seen_ids: deque[str] = deque(maxlen=5000)   # WAHA may redeliver webhooks
_sent_ids: deque[str] = deque(maxlen=5000)   # ids of messages the bot sent (loop guard)
BOT_MARK = "⁣"                          # invisible separator prefixed to bot texts (loop guard)
WEBHOOK_EVENTS = ["message.any", "session.status"]


def conv_key(session: str) -> str:
    return f"wa:{session}"


def session_of(key: str) -> str | None:
    return key[3:] if key.startswith("wa:") else None


def _user(jid: str | None) -> str:
    """'9198xxxx:12@c.us' / '1234@lid' -> '9198xxxx' / '1234'."""
    return (jid or "").split("@")[0].split(":")[0]


class Waha:
    def __init__(self) -> None:
        s = get_settings()
        self.base = s.waha_url.rstrip("/")
        self.headers = {"X-Api-Key": s.waha_api_key} if s.waha_api_key else {}

        self.unreachable: str | None = None   # last network error, None once WAHA answers again
        self._last_unreachable_log = 0.0

    async def _req(self, method: str, path: str, **kw) -> httpx.Response:
        headers = {**self.headers, **kw.pop("headers", {})}
        try:
            r = await _http.request(method, f"{self.base}{path}", headers=headers, **kw)
        except httpx.RequestError as e:
            # WAHA down / wrong WAHA_URL (e.g. running locally, where http://waha:3000 doesn't exist).
            # Answer like a 503 so every caller degrades gracefully instead of a 500 crash.
            self.unreachable = f"{type(e).__name__}: {e}"
            if time.time() - self._last_unreachable_log > 600:  # don't flood the log every minute
                self._last_unreachable_log = time.time()
                log.warning("WAHA unreachable at %s (%s) - check WAHA_URL and that WAHA is running", self.base, self.unreachable)
            return httpx.Response(503, json={"error": "waha_unreachable", "detail": self.unreachable},
                                  request=httpx.Request(method, f"{self.base}{path}"))
        if self.unreachable:
            log.info("WAHA reachable again at %s", self.base)
            self.unreachable = None
        if r.status_code >= 400:
            log.warning("WAHA %s %s -> %s %s", method, path, r.status_code, r.text[:300])
        return r

    # ------------------------------------------------------------ messages
    async def send_text(self, session: str, chat_id: str, text: str) -> None:
        r = await self._req("POST", "/api/sendText", json={
            "session": session, "chatId": chat_id, "text": BOT_MARK + text, "linkPreview": False,
        })
        _remember_sent(r)

    async def send_voice(self, session: str, chat_id: str, ogg_opus: bytes) -> None:
        r = await self._req("POST", "/api/sendVoice", json={
            "session": session, "chatId": chat_id,
            "file": {"mimetype": "audio/ogg; codecs=opus", "data": base64.b64encode(ogg_opus).decode()},
        })
        _remember_sent(r)

    async def react(self, session: str, message_id: str, emoji: str) -> None:
        await self._req("PUT", "/api/reaction", json={"session": session, "messageId": message_id, "reaction": emoji})

    async def download(self, url: str) -> bytes:
        # WAHA builds media URLs from its own base URL (often localhost) - re-point them at WAHA_URL.
        u = urlparse(url)
        r = await self._req("GET", f"{u.path}{'?' + u.query if u.query else ''}")
        r.raise_for_status()
        return r.content

    # ------------------------------------------------------------ sessions
    async def upsert_session(self, name: str) -> bool:
        config = {
            "webhooks": [our_webhook()],
            "metadata": {"app": "jugaad-fixer"},
            # Don't even emit events for groups/status/channels/broadcasts.
            "ignore": {"status": True, "groups": True, "channels": True, "broadcast": True},
        }
        for cfg in (config, {k: v for k, v in config.items() if k != "ignore"}):  # older WAHA: no "ignore"
            r = await self._req("POST", "/api/sessions", json={"name": name, "start": True, "config": cfg})
            if r.status_code < 300:
                return True
            if r.status_code in (409, 422) or "exist" in r.text.lower():  # already exists -> update + start
                r = await self._req("PUT", f"/api/sessions/{name}", json={"name": name, "config": cfg})
                if r.status_code < 300:
                    await self._req("POST", f"/api/sessions/{name}/start")
                    return True
        return False

    async def get_session(self, name: str) -> dict | None:
        r = await self._req("GET", f"/api/sessions/{name}")
        return r.json() if r.status_code == 200 else None

    async def count_sessions(self) -> int:
        r = await self._req("GET", "/api/sessions", params={"all": "true"})
        return len(r.json()) if r.status_code == 200 else 0

    async def qr_png_b64(self, name: str) -> str | None:
        r = await self._req("GET", f"/api/{name}/auth/qr", params={"format": "image"}, headers={"Accept": "application/json"})
        return r.json().get("data") if r.status_code == 200 else None

    async def wait_for_status(self, name: str, wanted: set[str], timeout_s: float = 20) -> str | None:
        """Poll until the session reaches one of `wanted` (a fresh session is STARTING for a few seconds)."""
        deadline = time.time() + timeout_s
        st = None
        while time.time() < deadline:
            st = ((await self.get_session(name)) or {}).get("status")
            if st in wanted:
                return st
            await asyncio.sleep(1)
        return st

    async def request_code(self, name: str, phone: str) -> str | None:
        # WAHA only issues a pairing code while the session is waiting for a scan.
        await self.wait_for_status(name, {"SCAN_QR_CODE"})
        r = await self._req("POST", f"/api/{name}/auth/request-code", json={"phoneNumber": phone})
        return r.json().get("code") if r.status_code < 300 else None

    async def list_sessions(self) -> list[dict]:
        r = await self._req("GET", "/api/sessions", params={"all": "true"})
        return r.json() if r.status_code == 200 else []

    async def version(self) -> dict | None:
        r = await self._req("GET", "/api/server/version")
        return r.json() if r.status_code == 200 else None

    async def ensure_webhook(self, info: dict) -> bool:
        """Attach our webhook to a session that doesn't have it (e.g. one linked from the WAHA dashboard).

        Returns True if the session was changed. Existing config (other webhooks etc.) is kept.
        """
        name = info.get("name")
        config = dict(info.get("config") or {})
        hooks = list(config.get("webhooks") or [])
        target = our_webhook()
        if any(h.get("url") == target["url"] for h in hooks):
            return False
        # Drop stale copies of our hook (old secret / old domain path), keep everyone else's.
        hooks = [h for h in hooks if "/webhook/waha" not in (h.get("url") or "")] + [target]
        config["webhooks"] = hooks
        r = await self._req("PUT", f"/api/sessions/{name}", json={"name": name, "config": config})
        if r.status_code >= 300:
            return False
        log.info("attached Jugaad Fixer webhook to WAHA session %s (status %s)", name, info.get("status"))
        return True

    async def delete_session(self, name: str) -> None:
        await self._req("POST", f"/api/sessions/{name}/logout")
        await self._req("DELETE", f"/api/sessions/{name}")


waha = Waha()


def our_webhook() -> dict:
    s = get_settings()
    return {
        "url": f"{s.public_base_url.rstrip('/')}/webhook/waha?secret={s.webhook_secret}",
        "events": WEBHOOK_EVENTS,
        "retries": {"policy": "constant", "delaySeconds": 2, "attempts": 5},
    }


async def sync_sessions() -> dict:
    """Make every WAHA session talk to us - sessions created on our website AND ones
    the team links by hand in the WAHA dashboard. Already-WORKING sessions get the
    welcome message once their webhook is in place."""
    changed, sessions = [], await waha.list_sessions()
    for info in sessions:
        try:
            if await waha.ensure_webhook(info):
                changed.append(info.get("name"))
            if info.get("status") == "WORKING":
                await _on_status(info.get("name"), {"status": "WORKING"}, info.get("me"))
        except Exception:
            log.exception("sync failed for session %s", info.get("name"))
    return {"sessions": [{"name": i.get("name"), "status": i.get("status")} for i in sessions], "webhook_added": changed}


async def sync_loop(every_s: int = 60) -> None:
    while True:
        try:
            await sync_sessions()
        except Exception:
            log.exception("WAHA session sync failed")
        await asyncio.sleep(every_s)


def _remember_sent(r: httpx.Response) -> None:
    try:
        j = r.json()
        mid = j.get("id") if isinstance(j, dict) else None
        if isinstance(mid, dict):
            mid = mid.get("_serialized") or mid.get("id")
        if mid:
            _sent_ids.append(str(mid))
    except Exception:
        pass


async def _self_chat_id(session: str) -> str | None:
    """Where to send replies: the self-chat id we last saw, else the account's own id."""
    from app.runtime import agent

    cached = await agent.store.kv_get(f"selfchat:{session}")
    if cached:
        return cached
    info = await waha.get_session(session)
    me = (info or {}).get("me") or {}
    return me.get("id")


async def notify(key: str, text: str) -> None:
    """Send a message into a conversation. Non-WhatsApp keys (web demo, dev) are ignored."""
    session = session_of(key)
    if not session:
        return
    chat_id = await _self_chat_id(session)
    if chat_id:
        await waha.send_text(session, chat_id, text)


# ---------------------------------------------------------------- webhook
def _is_user_self_chat_message(payload: dict, me: dict | None, extra_ids: set[str] | None = None) -> bool:
    if not payload.get("fromMe"):
        return False                                          # someone else wrote to the user
    if payload.get("source") == "api":
        return False                                          # sent by us (or another API client)
    if (payload.get("body") or "").startswith(BOT_MARK) or payload.get("id") in _sent_ids:
        return False                                          # our own reply echoed back
    frm, to = payload.get("from"), payload.get("to")
    if frm and to and _user(frm) == _user(to):
        return True
    # WhatsApp now often addresses "Message yourself" by the account's hidden LID (…@lid)
    # instead of its phone number (…@c.us), so compare against every id form we know.
    my_ids = ({_user((me or {}).get(k)) for k in ("id", "lid")} | (extra_ids or set())) - {""}
    if _user(to) in my_ids:
        return True
    # GOWS also passes whatsmeow's raw info: in the self chat, Chat == the sender's own JID.
    info = ((payload.get("_data") or {}).get("Info") or {})
    chat, sender = _user(info.get("Chat")), _user(info.get("Sender"))
    return bool(chat) and (chat == sender or chat in my_ids)


_my_ids_cache: dict[str, set[str]] = {}


async def my_ids(session: str, me: dict | None) -> set[str]:
    """Every id form of the linked account (phone number and LID), looked up once per session."""
    if session in _my_ids_cache:
        return _my_ids_cache[session]
    ids = {_user((me or {}).get(k)) for k in ("id", "lid")}
    info = await waha.get_session(session) or {}
    sme = info.get("me") or {}
    ids |= {_user(sme.get("id")), _user(sme.get("lid"))}
    phone = _user(sme.get("id") or (me or {}).get("id"))
    if phone:
        r = await waha._req("GET", f"/api/{session}/lids/pn/{phone}")   # WAHA: phone number -> LID
        if r.status_code == 200:
            try:
                ids.add(_user((r.json() or {}).get("lid")))
            except Exception:
                pass
    ids -= {""}
    if ids:
        _my_ids_cache[session] = ids
    return ids


def _drop_shape(payload: dict, me: dict | None, ids: set[str]) -> str:
    """Why a user-typed message was dropped - ids reduced to their kind, never numbers or text."""
    def kind(j):
        return (j or "-").split("@")[-1] if j else "-"
    info = ((payload.get("_data") or {}).get("Info") or {})
    return (f"from={kind(payload.get('from'))} to={kind(payload.get('to'))} source={payload.get('source')} "
            f"to_is_mine={_user(payload.get('to')) in ids} me_has_lid={bool((me or {}).get('lid'))} "
            f"known_ids={len(ids)} raw_chat={kind(info.get('Chat'))}")


@router.post("/webhook/waha")
async def waha_webhook(request: Request, background: BackgroundTasks, secret: str = "") -> dict:
    s = get_settings()
    if s.webhook_secret and secret != s.webhook_secret:
        raise HTTPException(status_code=401)
    event = await request.json()
    kind = event.get("event")
    session = event.get("session") or s.waha_session
    payload = event.get("payload") or {}

    if kind == "session.status":
        background.add_task(_on_status, session, payload, event.get("me"))
    elif kind in ("message.any", "message"):
        # Privacy gate: everything that isn't the user typing in their own chat stops here.
        if not payload.get("fromMe") or payload.get("source") == "api":
            return {"ok": True}                                   # cheap early exit, no lookups
        ids = await my_ids(session, event.get("me"))
        if not _is_user_self_chat_message(payload, event.get("me"), ids):
            log.info("self-chat filter dropped a message in %s (%s)", session, _drop_shape(payload, event.get("me"), ids))
            return {"ok": True}
        msg_id = payload.get("id")
        if msg_id in _seen_ids:
            return {"ok": True}
        _seen_ids.append(msg_id)
        background.add_task(_handle_message, session, payload)  # ack instantly; WAHA must not wait on the LLM
    return {"ok": True}


async def _on_status(session: str, payload: dict, me: dict | None) -> None:
    from app.runtime import agent

    if payload.get("status") != "WORKING":
        return
    if await agent.store.kv_get(f"welcomed:{session}"):
        return
    me = me or ((await waha.get_session(session)) or {}).get("me") or {}
    if not me.get("id"):
        return
    await agent.store.kv_put(f"welcomed:{session}", str(time.time()))
    await waha.send_text(
        session,
        me["id"],
        "✅ *Jugaad Fixer is connected!*\n\n"
        "I live only in this chat (your *Message yourself* chat) and never read your other chats.\n\n"
        "Type *jugaad* here whenever something breaks - phone, fan, mixer, chair, bike, anything. "
        "Send a photo, a voice note, or just describe it.\n"
        "Type *bye* and I'll go quiet.",
    )


async def _handle_message(session: str, payload: dict) -> None:
    from app.runtime import agent

    key = conv_key(session)
    chat_id: str = payload.get("to") or payload["from"]
    await agent.store.kv_put(f"selfchat:{session}", chat_id)

    text: str = payload.get("body") or ""
    media = payload.get("media") or {}
    mime: str = media.get("mimetype") or ""
    has_media = bool(payload.get("hasMedia") and media.get("url"))
    image, was_voice, reacted = None, False, False

    try:
        # Asleep and no wake word -> it's just the user's notes. Don't touch media at all.
        case = await agent.store.get_case(key)
        timeout = get_settings().active_timeout_minutes * 60
        awake = case.active and time.time() - case.last_active_at < timeout
        if not awake and not text.strip().lower().startswith(("jug", "jud")):
            await agent.handle_self_chat(key, text)  # lets the brain mark the case asleep
            return

        await waha.react(session, payload["id"], "👀")  # instant feedback while we think
        reacted = True

        if has_media:
            data = await waha.download(media["url"])
            if mime.startswith("image/"):
                image = (data, mime)
            elif mime.startswith("audio/"):
                transcript, _lang = await sarvam.speech_to_text(data, mime)
                text = f"{text}\n{transcript}".strip()
                was_voice = True
            elif mime.startswith("video/"):
                await notify(key, "🎥 I can't watch recorded videos yet - send a photo, or type *video* to show me live.")

        if not text and not image:
            return

        replies, case = await agent.handle_self_chat(key, text, image)
        if not case:
            return

        if was_voice != case.reply_in_voice:  # mirror the user's medium
            async with agent.lock(key):
                fresh = await agent.store.get_case(key)
                fresh.reply_in_voice = was_voice
                await agent.store.save_case(fresh)
            case.reply_in_voice = was_voice

        for i, reply in enumerate(replies):
            await waha.send_text(session, chat_id, reply)
            # Speak short conversational replies (not long cards with links) when the user spoke to us.
            if case.reply_in_voice and i == 0 and len(reply) < 600 and "http" not in reply:
                asyncio.create_task(_send_voice(session, chat_id, reply, case.language))
    except Exception:
        log.exception("failed handling self-chat message in session %s", session)
        await waha.send_text(session, chat_id, "😅 Sorry, something went wrong on my side. Please send that again.")
    finally:
        if reacted:
            await waha.react(session, payload["id"], "")


async def _send_voice(session: str, chat_id: str, text: str, language: str) -> None:
    try:
        clean = text.replace("*", "").replace("_", "")
        audio = await sarvam.text_to_speech(clean, language)
        if audio:
            await waha.send_voice(session, chat_id, audio)
    except Exception as e:
        log.warning("TTS failed: %s", e)
