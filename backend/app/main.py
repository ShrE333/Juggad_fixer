import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.channels import connect, waha
from app.live import session as live
from app.runtime import agent

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Jugaad Fixer", version="0.1.0")
app.include_router(waha.router)
app.include_router(connect.router)
app.include_router(live.router)


@app.get("/health")
async def health() -> dict:
    return {"ok": True}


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
