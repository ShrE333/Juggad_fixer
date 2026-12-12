"""Website API: link a user's WhatsApp to WAHA (QR or pairing code), check status, unlink.

The browser keeps {session, owner_key} in localStorage. owner_key is a secret
returned once at creation, required for every other call on that session.
"""

from __future__ import annotations

import hmac
import re
import secrets

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

from app.channels.waha import _user, conv_key, waha
from app.config import get_settings

router = APIRouter(prefix="/api/connect")


async def _store():
    from app.runtime import agent

    return agent.store


async def _auth(session: str, owner_key: str) -> None:
    store = await _store()
    expected = await store.kv_get(f"owner:{session}")
    if not expected or not hmac.compare_digest(expected, owner_key or ""):
        raise HTTPException(status_code=403, detail="Not your session")


@router.post("")
async def create() -> dict:
    s = get_settings()
    n_sessions = await waha.count_sessions()
    if waha.unreachable:
        raise HTTPException(status_code=503, detail="WhatsApp service is unreachable right now - please try again in a minute.")
    if s.waha_multi_session:
        if n_sessions >= s.max_sessions:
            raise HTTPException(status_code=503, detail="We're at capacity right now - please try again later.")
        session = f"jf_{secrets.token_hex(6)}"
    else:
        session = s.waha_session  # single-session WAHA: whoever links last owns the bot
    if not await waha.upsert_session(session):
        raise HTTPException(status_code=502, detail="Could not start a WhatsApp session")
    owner_key = secrets.token_urlsafe(24)
    store = await _store()
    await store.kv_put(f"owner:{session}", owner_key)
    await store.kv_delete(f"welcomed:{session}")
    return {"session": session, "owner_key": owner_key}


@router.get("/status")
async def status(x_session: str = Header(...), x_owner_key: str = Header(...)) -> dict:
    await _auth(x_session, x_owner_key)
    info = await waha.get_session(x_session)
    if not info:
        return {"status": "GONE"}
    st = info.get("status")
    out: dict = {"status": st}
    if st == "SCAN_QR_CODE":
        out["qr"] = await waha.qr_png_b64(x_session)
    me = info.get("me") or {}
    if st == "WORKING" and me.get("id"):
        number = _user(me["id"])
        out["me"] = {"name": me.get("pushName"), "number": number}
        out["chat_url"] = f"https://wa.me/{number}?text=jugaad"
    return out


class CodeReq(BaseModel):
    phone: str


@router.post("/code")
async def pairing_code(req: CodeReq, x_session: str = Header(...), x_owner_key: str = Header(...)) -> dict:
    await _auth(x_session, x_owner_key)
    phone = re.sub(r"\D", "", req.phone)
    if len(phone) == 10:
        phone = "91" + phone  # Indian number without country code
    if not 11 <= len(phone) <= 15:
        raise HTTPException(status_code=400, detail="Enter your number with country code, e.g. 9198xxxxxxxx")
    code = await waha.request_code(x_session, phone)
    if not code:
        raise HTTPException(status_code=502, detail="Couldn't get a code - please use the QR code instead.")
    return {"code": code}


@router.post("/live")
async def live_link(x_session: str = Header(...), x_owner_key: str = Header(...)) -> dict:
    """Start a video call tied to this user's WhatsApp case (summary lands in their chat)."""
    await _auth(x_session, x_owner_key)
    store = await _store()
    token = await store.create_live_token(conv_key(x_session), get_settings().live_link_ttl_minutes * 60)
    return {"url": f"/live/{token}"}


@router.post("/logout")
async def logout(x_session: str = Header(...), x_owner_key: str = Header(...)) -> dict:
    await _auth(x_session, x_owner_key)
    await waha.delete_session(x_session)
    store = await _store()
    for k in ("owner", "welcomed", "selfchat"):
        await store.kv_delete(f"{k}:{x_session}")
    await store.delete_case(conv_key(x_session))
    return {"ok": True}
