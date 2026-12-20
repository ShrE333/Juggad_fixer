"""Website API: where to reach the WhatsApp bot."""

from __future__ import annotations

from fastapi import APIRouter

from app.channels.waha import bot_number, waha
from app.config import get_settings

router = APIRouter(prefix="/api")


@router.get("/bot")
async def bot() -> dict:
    info = await waha.get_session(get_settings().waha_session)
    status = "UNREACHABLE" if waha.unreachable else ((info or {}).get("status") or "NOT_FOUND")
    number = await bot_number()
    return {
        "number": number,
        "wa_link": f"https://wa.me/{number}?text=jugaad" if number else None,
        "status": status,
    }
