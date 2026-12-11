"""Live video repair call: browser <-> this server <-> Gemini Live.

Why proxy instead of letting the browser talk to Gemini directly?
  * Tool calls (triage, warranty, WhatsApp) run here, next to the case data.
  * The API key never reaches the browser.
  * The call shares the WhatsApp case: context in, summary back out.

Browser protocol
  client -> server : binary = PCM16 mono 16 kHz mic audio
                     text   = {"type":"frame","data":<b64 jpeg>} | {"type":"text","text":...} | {"type":"end"}
  server -> client : binary = PCM16 mono 24 kHz agent speech
                     text   = {"type":"transcript","role":"user"|"agent","text":...}
                              {"type":"interrupted"} | {"type":"verdict",...} | {"type":"status",...}
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import secrets
from pathlib import Path

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, RedirectResponse
from google.genai import types

from app.agent import prompts, triage
from app.agent.brain import triage_input
from app.agent.case import Case, Stage
from app.agent.triage import ACCESS, ENERGY_DANGER_DEPTH, HAZARDS, SKILL
from app.ai import gemini, llm
from app.config import get_settings
from app.knowledge import get_device, get_fault, load_kb

log = logging.getLogger(__name__)
router = APIRouter()
STATIC = Path(__file__).with_name("static")


def _str(desc: str, enum: list[str] | None = None) -> dict:
    d: dict = {"type": "STRING", "description": desc}
    if enum:
        d["enum"] = enum
    return d


def _arr(desc: str, enum: list[str] | None = None) -> dict:
    return {"type": "ARRAY", "description": desc, "items": _str("item", enum)}


TOOLS = [
    {
        "function_declarations": [
            {
                "name": "record_item_info",
                "description": "Save what you identified on camera: the item, brand, model, part/serial numbers, "
                "age and warranty. Call it whenever you read a label. Starts a background warranty lookup.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "item": _str("What the object is, free text"),
                        "brand": _str("Brand"),
                        "model": _str("Model name/number"),
                        "part_numbers": _arr("Part / serial numbers read from labels"),
                        "age_years": {"type": "NUMBER", "description": "Age in years if the user said"},
                        "under_warranty": {"type": "BOOLEAN", "description": "If known"},
                    },
                },
            },
            {
                "name": "assess_repair",
                "description": "Decide whether the fault is a safe home fix or needs an expert. MUST be called "
                "before telling the user. Returns the final verdict, reasons, safety notes and links.",
                "behavior": "BLOCKING",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "fault_description": _str("The most likely fault, plain language"),
                        "kb_device": _str("Playbook item key if one matches, else empty"),
                        "kb_fault": _str("Playbook fault key if one clearly fits, else empty"),
                        "access": _str("How deep the repair must go", list(ACCESS)),
                        "skill": _str("Skill the repair needs", list(SKILL)),
                        "energy_sources": _arr("Energy present in the item", list(ENERGY_DANGER_DEPTH)),
                        "special_tools": _arr("Non-household tools needed"),
                        "safety_critical": {"type": "BOOLEAN", "description": "Would a bad repair injure someone?"},
                        "hazards": _arr("Hazards SEEN or reported right now", list(HAZARDS)),
                        "user_skill": _str("User's comfort with tools", ["novice", "some", "experienced"]),
                        "part_needed": _str("Short shopping query for a replacement part"),
                    },
                    "required": ["fault_description", "access", "skill"],
                },
            },
            {
                "name": "get_warranty_info",
                "description": "Get warranty / service-centre info found by the background lookup.",
                "parameters": {"type": "OBJECT", "properties": {}},
            },
            {
                "name": "send_to_whatsapp",
                "description": "Send a text message (links, part names, step list) to the user's WhatsApp chat.",
                "parameters": {"type": "OBJECT", "properties": {"text": _str("Message text")}, "required": ["text"]},
            },
        ]
    }
]


@router.get("/live/{token}", response_class=HTMLResponse)
async def live_page(token: str) -> HTMLResponse:
    return HTMLResponse((STATIC / "live.html").read_text(encoding="utf-8"))


@router.get("/call")
async def instant_call() -> RedirectResponse:
    """Video call straight from the website, no WhatsApp needed (demo / first-time users)."""
    from app.runtime import agent

    key = f"web:{secrets.token_hex(8)}"
    token = await agent.store.create_live_token(key, get_settings().live_link_ttl_minutes * 60)
    return RedirectResponse(f"/live/{token}", status_code=303)


@router.websocket("/ws/live/{token}")
async def live_ws(ws: WebSocket, token: str) -> None:
    from app.runtime import agent

    chat_id = await agent.store.resolve_live_token(token)
    await ws.accept()
    if not chat_id:
        await ws.send_json({"type": "status", "state": "expired"})
        await ws.close(code=4401)
        return

    case = await agent.store.get_case(chat_id)
    call = LiveCall(ws, case)
    try:
        await call.run()
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("live call failed for %s", chat_id)
    finally:
        await call.finish()


class LiveCall:
    def __init__(self, ws: WebSocket, case: Case) -> None:
        self.ws = ws
        self.case = case
        self.transcript: list[tuple[str, str]] = []
        self._partial = {"user": "", "agent": ""}

    def _config(self) -> dict:
        s = get_settings()
        system = (
            f"{prompts.LIVE_SYSTEM}\n\nWHAT YOU ALREADY KNOW FROM THE WHATSAPP CHAT:\n{self.case.summary()}\n\n"
            f"Playbook item keys (for assess_repair.kb_device): {', '.join(load_kb())}"
        )
        speech: dict = {"voice_config": {"prebuilt_voice_config": {"voice_name": s.gemini_live_voice}}}
        if self.case.language:
            speech["language_code"] = self.case.language
        return {
            "response_modalities": ["AUDIO"],
            "system_instruction": system,
            "tools": TOOLS,
            "speech_config": speech,
            "input_audio_transcription": {},
            "output_audio_transcription": {},
            # video sessions are short without compression
            "context_window_compression": {"sliding_window": {}},
        }

    async def run(self) -> None:
        async with gemini.client().aio.live.connect(model=get_settings().gemini_live_model, config=self._config()) as session:
            from app.channels.waha import session_of

            await self.ws.send_json({
                "type": "status", "state": "connected", "item": self.case.device.item,
                "whatsapp": bool(session_of(self.case.chat_id)),
            })
            opener = (
                "The user just joined the video call. Greet them in one short sentence, "
                + ("then ask them to show you the item." if not self.case.device.item else f"mention the {self.case.device.item}, and ask them to show it to the camera.")
            )
            await session.send_realtime_input(text=opener)
            up = asyncio.create_task(self._upstream(session))
            down = asyncio.create_task(self._downstream(session))
            done, pending = await asyncio.wait({up, down}, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            for t in done:
                if t.exception() and not isinstance(t.exception(), WebSocketDisconnect):
                    raise t.exception()

    async def _upstream(self, session) -> None:
        while True:
            msg = await self.ws.receive()
            if msg.get("type") == "websocket.disconnect":
                return
            if msg.get("bytes"):
                await session.send_realtime_input(audio=types.Blob(data=msg["bytes"], mime_type="audio/pcm;rate=16000"))
                continue
            data = json.loads(msg.get("text") or "{}")
            if data.get("type") == "frame":
                await session.send_realtime_input(video=types.Blob(data=base64.b64decode(data["data"]), mime_type="image/jpeg"))
            elif data.get("type") == "text":
                await session.send_realtime_input(text=data["text"])
            elif data.get("type") == "end":
                return

    async def _downstream(self, session) -> None:
        while True:
            async for resp in session.receive():
                if resp.data:
                    await self.ws.send_bytes(resp.data)
                sc = resp.server_content
                if sc:
                    if sc.interrupted:
                        await self.ws.send_json({"type": "interrupted"})
                    if sc.input_transcription and sc.input_transcription.text:
                        await self._caption("user", sc.input_transcription.text)
                    if sc.output_transcription and sc.output_transcription.text:
                        await self._caption("agent", sc.output_transcription.text)
                    if sc.turn_complete:
                        self._flush()
                if resp.tool_call:
                    responses = [
                        types.FunctionResponse(id=fc.id, name=fc.name, response=await self._tool(fc.name, dict(fc.args or {})))
                        for fc in resp.tool_call.function_calls
                    ]
                    await session.send_tool_response(function_responses=responses)

    async def _caption(self, role: str, text: str) -> None:
        other = "agent" if role == "user" else "user"
        if self._partial[other]:
            self.transcript.append((other, self._partial[other].strip()))
            self._partial[other] = ""
        self._partial[role] += text
        await self.ws.send_json({"type": "transcript", "role": role, "text": text})

    def _flush(self) -> None:
        for role in ("user", "agent"):
            if self._partial[role].strip():
                self.transcript.append((role, self._partial[role].strip()))
                self._partial[role] = ""

    # ---------------------------------------------------------------- tools
    async def _tool(self, name: str, args: dict) -> dict:
        from app.channels.waha import notify, session_of
        from app.runtime import agent

        log.info("live tool %s %s", name, args)
        c, d = self.case, self.case.device
        try:
            if name == "record_item_info":
                for f in ("item", "brand", "model"):
                    if args.get(f):
                        setattr(d, f, str(args[f]))
                if args.get("part_numbers"):
                    d.part_numbers = list(dict.fromkeys(d.part_numbers + list(args["part_numbers"])))
                if args.get("age_years") is not None:
                    d.age_years = float(args["age_years"])
                if args.get("under_warranty") is not None:
                    d.under_warranty = bool(args["under_warranty"])
                await self._save()
                agent._maybe_start_warranty_lookup(c)
                return {"result": "saved", "warranty_info": c.warranty_info or "lookup started in background"}

            if name == "assess_repair":
                if args.get("kb_device") and get_device(args["kb_device"]):
                    d.kb_device = args["kb_device"]
                c.kb_fault = args.get("kb_fault") if get_fault(d.kb_device, args.get("kb_fault")) else None
                c.fault_description = args.get("fault_description") or c.fault_description
                c.fault_attrs = {k: args[k] for k in ("access", "skill", "energy_sources", "special_tools", "safety_critical", "part_needed") if k in args}
                c.hazards = list(dict.fromkeys(c.hazards + [h for h in args.get("hazards", []) if h in HAZARDS]))
                if args.get("user_skill") in ("novice", "some", "experienced"):
                    c.user_skill = args["user_skill"]
                v = triage.evaluate(triage_input(c))
                c.verdict = v.to_dict()
                c.stage = Stage.VERDICT
                if v.curated_steps:
                    c.steps, c.step_idx = v.curated_steps, 0
                await self._save()
                await self.ws.send_json({"type": "verdict", **c.verdict})
                result = {**c.verdict, "instruction": "Explain this verdict simply. It is final."}
                if v.curated_steps:
                    result["safety_reviewed_steps"] = v.curated_steps
                return result

            if name == "get_warranty_info":
                fresh = await agent.store.get_case(c.chat_id)
                return {"warranty_info": fresh.warranty_info or "not found yet"}

            if name == "send_to_whatsapp":
                if not session_of(c.chat_id):
                    return {"result": "not sent - this call isn't linked to WhatsApp; read it out instead"}
                await notify(c.chat_id, args.get("text", ""))
                return {"result": "sent"}
        except Exception as e:
            log.exception("tool %s failed", name)
            return {"error": str(e)}
        return {"error": f"unknown tool {name}"}

    async def _save(self) -> None:
        from app.runtime import agent

        async with agent.lock(self.case.chat_id):
            fresh = await agent.store.get_case(self.case.chat_id)
            self.case.warranty_info = fresh.warranty_info or self.case.warranty_info
            self.case.warranty_lookup_started = fresh.warranty_lookup_started or self.case.warranty_lookup_started
            await agent.store.save_case(self.case)

    async def finish(self) -> None:
        """Persist the call into the case and send a summary to WhatsApp."""
        from app.channels.waha import notify, session_of

        self._flush()
        if not self.transcript:
            return
        convo = "\n".join(f"{r}: {t}" for r, t in self.transcript[-60:])
        for role, text in self.transcript[-20:]:
            self.case.add_turn(role, f"[video call] {text}")
        await self._save()
        if not session_of(self.case.chat_id):
            return
        try:
            summary = await llm.generate_text(prompts.SUMMARY_SYSTEM, f"Case:\n{self.case.summary()}\n\nCall transcript:\n{convo}")
            msg = f"📹 *Video call summary*\n{summary.strip()}"
            if self.case.verdict:
                v = triage.evaluate(triage_input(self.case))
                if v.part_search_url or v.service_search_url:
                    msg += f"\n\n{v.part_search_url or v.service_search_url}"
            await notify(self.case.chat_id, msg)
        except Exception:
            log.exception("call summary failed")
