import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.channels import connect, waha
from app.config import get_settings
from app.live import session as live
from app.runtime import agent

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

@asynccontextmanager
async def lifespan(_: FastAPI):
    # Keep every WAHA session (website- or dashboard-linked) wired to our webhook.
    task = asyncio.create_task(waha.sync_loop())
    yield
    task.cancel()


app = FastAPI(title="Jugaad Fixer", version="0.2.0", lifespan=lifespan)
app.include_router(waha.router)
app.include_router(connect.router)
app.include_router(live.router)


@app.get("/health")
async def health() -> dict:
    return {"ok": True}


def _admin(secret: str) -> None:
    s = get_settings()
    if not s.webhook_secret or secret != s.webhook_secret:
        raise HTTPException(status_code=401, detail="pass ?secret=<WEBHOOK_SECRET>")


@app.get("/api/diag")
async def diag(secret: str = "") -> dict:
    """One-glance health check of everything the app depends on. Needs ?secret=WEBHOOK_SECRET."""
    from app.ai import gemini

    _admin(secret)
    s = get_settings()
    out: dict = {
        "public_base_url": s.public_base_url,
        "public_base_url_ok": s.public_base_url.startswith("https://") and "yourdomain" not in s.public_base_url,
        "keys": {"gemini": bool(s.gemini_api_key), "groq": bool(s.groq_api_key), "sarvam": bool(s.sarvam_api_key)},
        "storage": "dynamodb" if s.dynamodb_table else "in-memory",
    }
    try:
        out["gemini"] = {
            "live_model_configured": s.gemini_live_model, "live_model_used": await gemini.live_model(),
            "text_model_configured": s.gemini_model, "text_model_used": await gemini.text_model(),
        }
    except Exception as e:
        out["gemini"] = {"error": str(e)[:300]}
    try:
        out["waha"] = {"url": s.waha_url, "version": await waha.waha.version()}
        sessions = await waha.waha.list_sessions()
        hook = waha.our_webhook()["url"]
        out["waha"]["sessions"] = [{
            "name": i.get("name"), "status": i.get("status"), "engine": (i.get("engine") or {}).get("engine"),
            "me": (i.get("me") or {}).get("id"),
            "webhook_ok": any(h.get("url") == hook for h in ((i.get("config") or {}).get("webhooks") or [])),
        } for i in sessions]
    except Exception as e:
        out["waha"] = {"url": s.waha_url, "error": str(e)[:300]}
    return out


@app.post("/api/admin/sync")
async def admin_sync(secret: str = "") -> dict:
    """Attach our webhook to every WAHA session right now (normally runs every minute)."""
    _admin(secret)
    return await waha.sync_sessions()


@app.get("/", response_class=HTMLResponse)
async def website() -> HTMLResponse:
    """Landing page: link WhatsApp via QR / pairing code, or start a video call."""
    return HTMLResponse((Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8"))


class DevMessage(BaseModel):
    chat_id: str = "dev:local"
    text: str = ""
    image_b64: str | None = None
    image_mime: str = "image/jpeg"


@app.post("/dev/chat")
async def dev_chat(m: DevMessage) -> dict:
    """Talk to the agent without WhatsApp (for local testing / demos)."""
    import base64

    image = (base64.b64decode(m.image_b64), m.image_mime) if m.image_b64 else None
    replies, case = await agent.handle(m.chat_id, m.text, image)
    return {"replies": replies, "case": case.model_dump(mode="json", exclude={"history"})}


@app.post("/dev/live-link")
async def dev_live_link(chat_id: str = "dev:local") -> dict:
    case = await agent.store.get_case(chat_id)
    return {"message": await agent.live_link_message(case)}
