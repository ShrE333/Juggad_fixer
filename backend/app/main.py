import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from app import diagnostics
from app.agent import choices, policy
from app.ai import llm, voice
from app.channels import site, waha
from app.config import get_settings
from app.live import session as live
from app.runtime import agent

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

@asynccontextmanager
async def lifespan(_: FastAPI):
    # Keep the WAHA session wired to our webhook.
    tasks = [asyncio.create_task(waha.sync_loop()), asyncio.create_task(agent.followups.run()),
             asyncio.create_task(agent.run_sessions())]
    yield
    for t in tasks:
        t.cancel()


app = FastAPI(title="Jugaad Fixer", version="0.2.0", lifespan=lifespan)
app.include_router(waha.router)
app.include_router(site.router)
app.include_router(live.router)


@app.get("/health")
async def health() -> dict:
    return {"ok": True}


def _admin(secret: str) -> None:
    s = get_settings()
    if not s.webhook_secret or secret != s.webhook_secret:
        raise HTTPException(status_code=401, detail="pass ?secret=<WEBHOOK_SECRET>")


_impact_cache: tuple[float, dict] = (0.0, {})


@app.get("/api/impact")
async def impact() -> dict:
    """Public aggregate numbers for the website (no personal data). Cached for 30 s."""
    global _impact_cache
    if time.time() - _impact_cache[0] > 30:
        _impact_cache = (time.time(), await agent.impact.snapshot())
    return _impact_cache[1]


@app.get("/api/policies")
async def policies() -> dict:
    """The Cedar safety policies that can veto a home-repair verdict. Public and read-only, for transparency."""
    return {"status": policy.status(), "policies": policy.policy_summary()}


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
        "s3_bucket": bool(s.s3_bucket),
        "voice_provider": s.voice_provider,
        "ladders": {**llm.ladders_state(), **voice.ladders_state()},
        "redis": await agent.sessions.diag(),
        "policies": policy.status(),
    }
    bedrock_info: dict = {
        "region": s.bedrock_region_name, "model": s.bedrock_model, "fast_model": s.bedrock_fast_model,
        "image_region": s.bedrock_image_region, "image_model": s.bedrock_image_model,
    }
    try:
        from app.ai import bedrock

        bedrock_info["available"] = bool(bedrock.available())
    except Exception as e:
        bedrock_info["available"] = False
        bedrock_info["error"] = str(e)[:200]
    try:
        bedrock_info["breaker"] = bedrock.breaker_state()
    except Exception as e:
        bedrock_info["breaker_error"] = str(e)[:200]
    out["bedrock"] = bedrock_info
    out["breakers"] = {"bedrock": bedrock_info.get("breaker", {}), **llm.cooldown_state()}
    out["recent_errors"] = diagnostics.recent()
    out["extras"] = diagnostics.collect_status()   # e.g. Strands Agents: enabled, providers, last error
    try:
        out["gemini"] = {
            "live_model_configured": s.gemini_live_model, "live_model_used": await gemini.live_model(),
            "text_model_configured": s.gemini_model, "text_model_used": await gemini.text_model(),
        }
    except Exception as e:
        out["gemini"] = {"error": str(e)[:300]}
    try:
        out["waha"] = {"url": s.waha_url, "version": await waha.waha.version(), "session": s.waha_session}
        info = await waha.waha.get_session(s.waha_session)
        if info:
            hook = waha.our_webhook()
            out["waha"].update({
                "status": info.get("status"), "engine": (info.get("engine") or {}).get("engine"),
                "me": (info.get("me") or {}).get("id"),
                "webhook_ok": any(h.get("url") == hook["url"] and sorted(h.get("events") or []) == sorted(hook["events"])
                                  for h in ((info.get("config") or {}).get("webhooks") or [])),
            })
        else:
            out["waha"]["status"] = "UNREACHABLE" if waha.waha.unreachable else "NOT_FOUND"
    except Exception as e:
        out["waha"] = {"url": s.waha_url, "error": str(e)[:300]}
    return out


@app.get("/api/diag/ai")
async def diag_ai(secret: str = "") -> dict:
    """One tiny real call to every configured ladder entry, labelled by role (text:groq, vision:gemma, stt:groq...).

    Shows the real failure reason in one click. Never trips the circuit breakers or cooldowns.
    """
    _admin(secret)
    results = [*await llm.selftest(), *await voice.selftest()]
    return {"ok": all(r["ok"] for r in results), "results": results}


@app.post("/api/admin/sync")
async def admin_sync(secret: str = "") -> dict:
    """Attach our webhook to the WAHA session right now (normally runs every minute)."""
    _admin(secret)
    return await waha.sync_sessions()


@app.get("/", response_class=HTMLResponse)
async def website() -> HTMLResponse:
    """Landing page: chat on WhatsApp or start a video call."""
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
    replies, case = await agent.handle_message(m.chat_id, m.text, image)
    return {"replies": [r if isinstance(r, str) else r.as_text() for r in replies],
            "choices": [choices.to_dict(c) for c in replies if not isinstance(c, str)],
            "case": case.model_dump(mode="json", exclude={"history"})}


@app.get("/dev/guide")
async def dev_guide(chat_id: str = "dev:local") -> Response:
    """The case's illustrated PDF guide (for local testing)."""
    case = await agent.store.get_case(chat_id)
    data = await agent.store.get_media(case.guide_key) if case.guide_key else None
    if not data:
        raise HTTPException(status_code=404, detail="no guide for this chat yet")
    return Response(content=data, media_type="application/pdf")


@app.post("/dev/live-link")
async def dev_live_link(chat_id: str = "dev:local") -> dict:
    case = await agent.store.get_case(chat_id)
    return {"message": await agent.live_link_message(case)}
