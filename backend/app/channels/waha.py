"""WhatsApp via WAHA - business-number mode.

One WAHA session (settings.waha_session) is the Jugaad Fixer number. Anyone who messages it
talks to the bot; every sender gets their own conversation, keyed "wa:<session>:<chat id>".

Strict gate: a chat without an active session (started by the wake word) is ignored completely - no reply,
no blue ticks, no typing indicator, no media download, nothing stored. See Agent.accepts.

Privacy: groups, channels, status and broadcasts are dropped on arrival (logged without numbers
or message text). Webhook events: "message" (incoming only), "poll.vote" and "session.status".

Polls: a Choice from the brain goes out as a WAHA poll (sendPoll) and is remembered in Redis/memory
(jf:poll:<poll id> -> chat + label->command). A tap arrives as poll.vote and is run exactly like a typed message
holding that command. If polls are off or sendPoll fails, the Choice is sent as numbered text.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import time
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request

from app import diagnostics
from app.agent.choices import Choice, Reply
from app.ai import llm
from app.ai import media as media_tools
from app.ai import voice
from app.config import get_settings

log = logging.getLogger(__name__)
router = APIRouter()

_http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0))
_voice_tasks: set[asyncio.Task] = set()       # keep refs so voice replies aren't garbage-collected
FLOOD_LIMIT = 15   # messages per chat per minute
WEBHOOK_EVENTS = ["message", "poll.vote", "session.status"]
POLL_TTL_S = 7 * 86400
POLL_MAX_OPTIONS = 12
USER_SUFFIXES = ("@c.us", "@lid", "@s.whatsapp.net")
MEDIA_KINDS = ("image", "video", "ptt", "audio", "sticker", "document")

HINT_MEDIA = "📸 Please send a *photo* or a short *video* of the problem, or describe it in a message or voice note."
HINT_VIDEO_FAIL = "🎥 I couldn't open that video. Please send a shorter clip (under a minute), or a *photo* instead."
MAX_VIDEO_DOWNLOAD = 64 * 1024 * 1024
HINT_AUDIO_FAIL = "🎧 Sorry, I couldn't hear that clearly. Please type it, or try the voice note again."
SORRY = "😅 Sorry, something went wrong on my side. Please send that again."
OVERLOADED = "⏳ I'm a bit overloaded right now — please send that again in a minute."


# ---------------------------------------------------------------- keys
def conv_key(session: str, chat_id: str) -> str:
    return f"wa:{session}:{chat_id}"


def parse_key(key: str) -> tuple[str, str] | None:
    if not key.startswith("wa:"):
        return None
    parts = key[3:].split(":", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    return parts[0], parts[1]


def is_whatsapp(key: str) -> bool:
    return parse_key(key) is not None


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
            # WAHA down / wrong WAHA_URL: answer like a 503 so callers degrade gracefully.
            self.unreachable = f"{type(e).__name__}: {e}"
            if time.time() - self._last_unreachable_log > 600:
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
        await self._req("POST", "/api/sendText", json={
            "session": session, "chatId": chat_id, "text": text, "linkPreview": False})

    async def send_poll(self, session: str, chat_id: str, choice: Choice) -> str | None:
        """Send a Choice as a poll. Returns the poll's message id, or None when WAHA refused (caller falls back to text)."""
        opts = [o for o in choice.options if o.label.strip()][:POLL_MAX_OPTIONS]
        if len(opts) < 2:
            return None
        r = await self._req("POST", "/api/sendPoll", json={
            "session": session, "chatId": chat_id,
            "poll": {"name": choice.question[:255], "options": [o.label[:100] for o in opts], "multipleAnswers": False}})
        if not 200 <= r.status_code < 300:
            return None
        try:
            data = r.json()
        except ValueError:
            data = {}
        return _message_id(data) or "?"

    async def send_voice(self, session: str, chat_id: str, ogg_opus: bytes) -> None:
        await self._req("POST", "/api/sendVoice", json={
            "session": session, "chatId": chat_id,
            "file": {"mimetype": "audio/ogg; codecs=opus", "data": base64.b64encode(ogg_opus).decode()},
            "convert": False,
        })

    async def send_seen(self, session: str, chat_id: str) -> None:
        await self._req("POST", "/api/sendSeen", json={"session": session, "chatId": chat_id})

    async def typing(self, session: str, chat_id: str, on: bool) -> None:
        await self._req("POST", "/api/startTyping" if on else "/api/stopTyping",
                        json={"session": session, "chatId": chat_id})

    async def download(self, url: str) -> bytes:
        # WAHA builds media URLs from its own base URL (often localhost) - re-point them at WAHA_URL.
        u = urlparse(url)
        r = await self._req("GET", f"{u.path}{'?' + u.query if u.query else ''}")
        r.raise_for_status()
        return r.content

    # ------------------------------------------------------------ session
    async def get_session(self, name: str) -> dict | None:
        r = await self._req("GET", f"/api/sessions/{name}")
        return r.json() if r.status_code == 200 else None

    async def version(self) -> dict | None:
        r = await self._req("GET", "/api/server/version")
        return r.json() if r.status_code == 200 else None

    async def ensure_webhook(self, info: dict) -> bool:
        """Attach our webhook to the session (or fix it if its events/url differ). Other webhooks are kept.

        Returns True if the session was changed.
        """
        name = info.get("name")
        config = dict(info.get("config") or {})
        hooks = list(config.get("webhooks") or [])
        target = our_webhook()
        if any(h.get("url") == target["url"] and sorted(h.get("events") or []) == sorted(target["events"]) for h in hooks):
            return False
        # Replace every copy of our hook (old secret / domain / events), keep everyone else's.
        hooks = [h for h in hooks if "/webhook/waha" not in (h.get("url") or "")] + [target]
        config["webhooks"] = hooks
        r = await self._req("PUT", f"/api/sessions/{name}", json={"name": name, "config": config})
        if r.status_code >= 300:
            return False
        log.info("attached Jugaad Fixer webhook to WAHA session %s (status %s)", name, info.get("status"))
        return True


waha = Waha()


def our_webhook() -> dict:
    s = get_settings()
    return {
        "url": f"{s.public_base_url.rstrip('/')}/webhook/waha?secret={s.webhook_secret}",
        "events": list(WEBHOOK_EVENTS),
        "retries": {"policy": "constant", "delaySeconds": 2, "attempts": 5},
    }


async def bot_number() -> str | None:
    """Digits of the bot's WhatsApp number: BOT_NUMBER, else the WAHA session's own id."""
    s = get_settings()
    digits = "".join(c for c in s.bot_number if c.isdigit())
    if digits:
        return digits
    info = await waha.get_session(s.waha_session)
    me = ((info or {}).get("me") or {}).get("id") or ""
    digits = "".join(c for c in me.split("@")[0].split(":")[0] if c.isdigit())
    return digits or None


async def sync_sessions() -> dict:
    """Make the configured WAHA session talk to us."""
    name = get_settings().waha_session
    info = await waha.get_session(name)
    if not info:
        return {"session": name, "status": None, "webhook_added": False}
    added = False
    try:
        added = await waha.ensure_webhook(info)
    except Exception:
        log.exception("webhook sync failed for session %s", name)
    return {"session": name, "status": info.get("status"), "webhook_added": added}


async def sync_loop(every_s: int = 60) -> None:
    while True:
        try:
            await sync_sessions()
        except Exception:
            log.exception("WAHA session sync failed")
        await asyncio.sleep(every_s)


# ---------------------------------------------------------------- outgoing (used by brain + live call)
async def notify(key: str, message: Reply) -> None:
    """Send a text (or a Choice menu) into a conversation. Non-WhatsApp keys (web demo, dev) are ignored."""
    parsed = parse_key(key)
    if parsed:
        await send_reply(*parsed, message)


def _message_id(data) -> str:
    """The id of a sent message from WAHA's response (string, or {_serialized|id})."""
    if not isinstance(data, dict):
        return ""
    mid = data.get("id")
    if isinstance(mid, dict):
        mid = mid.get("_serialized") or mid.get("id")
    return mid if isinstance(mid, str) else ""


def _poll_keys(poll_id: str) -> list[str]:
    """Engines differ in id shape ("true_<chat>_<ID>" vs bare "<ID>"): remember and look up both forms."""
    short = poll_id.rsplit("_", 1)[-1]
    return [f"jf:poll:{x}" for x in dict.fromkeys((poll_id, short)) if x]


async def send_reply(session: str, chat_id: str, reply: Reply) -> None:
    """str -> text. Choice -> poll (remembered so the tap maps back to a command), else numbered text."""
    if not isinstance(reply, Choice):
        await waha.send_text(session, chat_id, reply)
        return
    poll_id = None
    if get_settings().use_polls:
        try:
            poll_id = await waha.send_poll(session, chat_id, reply)
        except Exception:
            log.warning("sendPoll failed, sending text instead")
    if not poll_id:
        await waha.send_text(session, chat_id, reply.as_text())
        return
    opts = [o for o in reply.options if o.label.strip()][:POLL_MAX_OPTIONS]
    value = {"chat": chat_id, "options": {o.label[:100]: o.command for o in opts}}
    if poll_id != "?":
        for k in _poll_keys(poll_id):
            await _sessions().put_json(k, value, POLL_TTL_S)


async def send_file(key: str, data: bytes, filename: str, mime: str, caption: str) -> bool:
    """Send a document (e.g. the PDF guide). True on success; never raises."""
    parsed = parse_key(key)
    if not parsed:
        return False
    session, chat_id = parsed
    try:
        r = await waha._req("POST", "/api/sendFile", json={
            "session": session, "chatId": chat_id, "caption": caption,
            "file": {"mimetype": mime, "filename": filename, "data": base64.b64encode(data).decode()},
        }, timeout=httpx.Timeout(90.0, connect=5.0))
        return 200 <= r.status_code < 300
    except Exception:
        log.exception("send_file failed")
        return False


# ---------------------------------------------------------------- webhook
def _is_user_chat(jid: str) -> bool:
    return jid.endswith(USER_SUFFIXES)


def _sessions():
    from app.runtime import agent  # lazy: runtime imports this module

    return agent.sessions


async def _flooding(chat_id: str) -> bool:
    return await _sessions().flooding(chat_id, FLOOD_LIMIT)


@router.post("/webhook/waha")
async def waha_webhook(request: Request, background: BackgroundTasks, secret: str = "") -> dict:
    s = get_settings()
    if s.webhook_secret and secret != s.webhook_secret:
        raise HTTPException(status_code=401)
    event = await request.json()
    kind = event.get("event")
    session = event.get("session") or s.waha_session
    payload = event.get("payload") or {}

    if session != s.waha_session:
        log.info("dropped event for another session")
        return {"ok": True}
    if kind == "session.status":
        log.info("WAHA session %s is %s", session, payload.get("status"))
        return {"ok": True}
    if kind == "poll.vote":
        await _poll_vote(payload, session, background)
        return {"ok": True}
    if kind not in ("message", "message.any") or payload.get("fromMe"):
        return {"ok": True}

    chat_id = payload.get("from") or ""
    if not _is_user_chat(chat_id):
        log.info("dropped non-1:1 message (%s)", chat_id.split("@")[-1] or "?")
        return {"ok": True}
    msg_id = payload.get("id")
    if msg_id and not await _sessions().first_time(msg_id):   # WAHA may redeliver webhooks
        return {"ok": True}
    if await _flooding(chat_id):
        log.info("flood guard: ignoring a message")
        return {"ok": True}
    background.add_task(_handle_message, session, payload)  # ack instantly; WAHA must not wait on the LLM
    return {"ok": True}


async def _poll_vote(payload: dict, session: str, background: BackgroundTasks) -> None:
    """A tap on one of our polls = the user typing that option's command."""
    vote, poll = payload.get("vote") or {}, payload.get("poll") or {}
    poll_id = poll.get("id") if isinstance(poll.get("id"), str) else ""
    labels = [x for x in (vote.get("selectedOptions") or []) if isinstance(x, str)]
    if not poll_id or not labels or vote.get("fromMe"):
        return
    entry = None
    for k in _poll_keys(poll_id):
        entry = await _sessions().get_json(k)
        if entry:
            break
    if not isinstance(entry, dict):
        return   # not one of ours (or expired)
    chat_id = entry.get("chat") or ""
    options = {k.strip().lower(): v for k, v in (entry.get("options") or {}).items()}
    label = next((x.strip().lower() for x in labels if x.strip().lower() in options), None)
    if not label or not _is_user_chat(chat_id):
        return
    voter = str(vote.get("from") or chat_id)
    digest = hashlib.sha1(f"{poll_id}|{label}|{voter}".encode()).hexdigest()
    if not await _sessions().once(f"jf:vote:{digest}"):
        return
    if await _flooding(chat_id):
        log.info("flood guard: ignoring a vote")
        return
    fake = {"id": f"vote-{digest}", "from": chat_id, "fromMe": False, "body": options[label], "type": "chat"}
    background.add_task(_handle_message, session, fake)


async def _say(session: str, chat_id: str, reply: Reply) -> None:
    await waha.typing(session, chat_id, False)
    await send_reply(session, chat_id, reply)


async def _keep_typing(session: str, chat_id: str) -> None:
    """Video analysis takes a while; WhatsApp's typing indicator expires after ~10 s."""
    while True:
        await asyncio.sleep(8)
        await waha.typing(session, chat_id, True)


async def _prepare_video(data: bytes, mime: str) -> tuple[tuple[bytes, str], tuple[bytes, str], str]:
    """(video, keyframe as a photo, spoken transcript). Raises RuntimeError when the clip is unusable."""
    video = await media_tools.normalize_video(data, mime)
    frame_task = asyncio.create_task(media_tools.extract_frame(video[0]))

    async def spoken() -> str:
        try:
            audio = await media_tools.extract_audio(data)  # soundtrack comes from the original (the copy is silent)
            if not audio:
                return ""
            return ((await voice.transcribe(audio, "audio/ogg"))[0] or "").strip()
        except Exception as e:
            log.warning("video soundtrack not transcribed: %s", e)
            return ""

    try:
        transcript = await spoken()
        frame = (await frame_task, "image/jpeg")
    except BaseException:
        frame_task.cancel()
        raise
    return video, frame, transcript


def sender_name(payload: dict) -> str:
    """Display name from the webhook; the field differs per WAHA engine (NOWEB / WEBJS / GOWS)."""
    data = payload.get("_data") or {}
    info = data.get("Info") or {}
    name = payload.get("notifyName") or data.get("notifyName") or info.get("PushName") or ""
    return name.strip() if isinstance(name, str) else ""


async def _handle_message(session: str, payload: dict) -> None:
    from app.runtime import agent

    chat_id: str = payload["from"]
    key = conv_key(session, chat_id)
    text: str = payload.get("body") or ""
    media = payload.get("media") or {}
    mime: str = (media.get("mimetype") or "").split(";")[0].strip().lower()
    has_media = bool(payload.get("hasMedia") and media.get("url"))
    kind = payload.get("type") or ""
    image, video, was_voice = None, None, False
    typing_task: asyncio.Task | None = None

    # The gate runs BEFORE anything visible or costly: no sendSeen, typing, download or transcription for a chat
    # that has no session (voice notes, photos and videos never wake the bot).
    if not await agent.accepts(key, text, bool(payload.get("hasMedia")) or kind in MEDIA_KINDS):
        log.info("ignored message (no session)")
        return

    try:
        await waha.send_seen(session, chat_id)
        await waha.typing(session, chat_id, True)

        if has_media:
            if mime.startswith("image/") and "webp" not in mime and kind != "sticker":
                image = (await waha.download(media["url"]), mime)
            elif mime.startswith("audio/") or kind in ("ptt", "audio"):
                data = await waha.download(media["url"])
                try:
                    transcript, _lang = await voice.transcribe(data, mime or "audio/ogg")
                except Exception:
                    log.exception("transcription failed")
                    transcript = ""
                if not (transcript or "").strip():
                    await _say(session, chat_id, HINT_AUDIO_FAIL)
                    return
                text = f"{text}\n{transcript}".strip()
                was_voice = True
            elif mime.startswith("video/") or kind == "video":
                typing_task = asyncio.create_task(_keep_typing(session, chat_id))
                try:
                    data = await waha.download(media["url"])
                    if len(data) > MAX_VIDEO_DOWNLOAD:
                        raise RuntimeError("video too large")
                    video, image, transcript = await _prepare_video(data, mime or "video/mp4")
                except Exception as e:
                    log.warning("video unusable: %s", e)
                    await _say(session, chat_id, HINT_VIDEO_FAIL)
                    return
                if transcript:
                    text = f"{text}\n[spoken in video] {transcript}".strip()
            else:  # sticker, document, ...
                await _say(session, chat_id, HINT_MEDIA)
                return
        elif not text.strip():
            if kind in ("location", "vcard", "multi_vcard", "document", "video", "sticker", "image"):
                await _say(session, chat_id, HINT_MEDIA)
            return

        kw = {"name": sender} if (sender := sender_name(payload)) else {}  # only when known: keeps 4-arg stand-ins working
        replies, case = await agent.handle_message(key, text, image, video=video, **kw)
        if not case or not replies:
            return

        if was_voice != case.reply_in_voice:  # mirror the user's medium
            async with agent.lock(key):
                fresh = await agent.store.get_case(key)
                fresh.reply_in_voice = was_voice
                await agent.store.save_case(fresh)
            case.reply_in_voice = was_voice

        for i, reply in enumerate(replies):
            await _say(session, chat_id, reply)
            # Speak the first short conversational reply (not long cards with links) when the user spoke to us.
            if case.reply_in_voice and i == 0 and isinstance(reply, str) and len(reply) < 600 and "http" not in reply:
                task = asyncio.create_task(_send_voice(session, chat_id, reply, case.language))
                _voice_tasks.add(task)
                task.add_done_callback(_voice_tasks.discard)
    except Exception as e:
        log.exception("failed handling a WhatsApp message in session %s", session)
        diagnostics.record("waha:handle_message", e)
        try:
            await _say(session, chat_id, OVERLOADED if isinstance(e, llm.AllProvidersFailed) else SORRY)
        except Exception:
            pass
    finally:
        if typing_task:
            typing_task.cancel()
        try:
            await waha.typing(session, chat_id, False)
        except Exception:
            pass


async def _send_voice(session: str, chat_id: str, text: str, language: str) -> None:
    try:
        clean = text.replace("*", "").replace("_", "")
        audio = await voice.synthesize(clean, language)
        if audio:
            await waha.send_voice(session, chat_id, audio)
    except Exception as e:
        log.warning("TTS failed: %s", e)
