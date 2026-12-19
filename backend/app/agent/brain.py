"""Conversation brain: diagnose -> verdict -> guided repair. Channel-agnostic.

WhatsApp (channels/whatsapp) and the live video call (live/session.py) both use
this module, so a case started on chat continues seamlessly on video and back.
Every sender is a separate conversation; `chat_id` is just an opaque key here.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import defaultdict
from typing import Awaitable, Callable

from app import guide
from app.agent import prompts, triage, warranty
from app.agent.case import Case, DeviceInfo, Hypothesis, Stage
from app.agent.triage import HAZARDS, Tier, TriageInput, Verdict
from app.ai import llm
from app.config import get_settings
from app.knowledge import get_device, get_fault, rag
from app.store import MemoryStore

log = logging.getLogger(__name__)

Notify = Callable[[str, str], Awaitable[None]]  # (chat_id, text)
SendFile = Callable[[str, bytes, str, str, str], Awaitable[bool]]  # (chat_id, data, filename, mime, caption) -> delivered?

RESET = {"reset", "new", "restart", "naya", "new problem", "/new", "/reset"}
LIVE = {"video", "call", "live", "video call", "vc", "/video", "/call"}
START = {"start", "shuru", "haan", "yes", "ok", "okay", "chalo", "go", "start karo"}
NEXT = {"next", "done", "ho gaya", "hogaya", "ho gya", "aage", "agla", "✅", "👍", "kar diya", "kiya"}
GUIDE = {"guide", "pdf", "/guide", "/pdf", "guide bhejo", "pdf bhejo", "send guide", "send pdf"}
GREET = {"hi", "hii", "hello", "hey", "hola", "namaste", "namaskar", "vanakkam", "start", "help", "/help", "/start", "hi jugaad"}

_DIGITS = {"1️⃣": "1", "2️⃣": "2", "3️⃣": "3", "1.": "1", "2.": "2", "3.": "3", "1)": "1", "2)": "2", "3)": "3"}

HEAD = {
    Tier.DIY: "🟢 *You can fix this at home*",
    Tier.DIY_CAREFUL: "🟡 *You can fix this at home - carefully*",
    Tier.WARRANTY: "🔵 *Use your warranty - don't open it*",
    Tier.EXPERT: "🔴 *This needs an expert*",
    Tier.STOP: "⛔ *STOP - this is unsafe right now*",
}

WELCOME = (
    "👋 *Hi, I'm Jugaad Fixer!*\n"
    "I help you fix things at home - gadgets, appliances, furniture, bikes, taps...\n\n"
    "📸 Send a *photo* of the broken thing and tell me what's wrong (text or voice note, any language).\n\n"
    "I'll tell you if it's a *safe home fix* or needs an expert - and send a step-by-step "
    "*PDF guide* with pictures of your own item.\n\n"
    "_Type *new* anytime to start over._"
)
NEW_MSG = "🔄 *New problem!* Send a photo of the broken item and tell me what's wrong."
DONE_OPTIONS = "1️⃣ Yes, fixed 🎉\n2️⃣ Still broken\n3️⃣ New problem"
APOLOGY = "😕 Sorry, I couldn't make the PDF guide this time.\nReply *1* and I'll guide you step by step right here."


GUIDE_TIMEOUT_S = 180


class Agent:
    def __init__(self, store: MemoryStore, notify: Notify, send_file: SendFile | None = None) -> None:
        self.store = store
        self.notify = notify
        self.send_file = send_file
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._tasks: set[asyncio.Task] = set()
        self._guide_wanted: set[str] = set()

    def lock(self, chat_id: str) -> asyncio.Lock:
        return self._locks[chat_id]

    # ------------------------------------------------------------------ entry
    async def handle_message(
        self, chat_id: str, text: str, image: tuple[bytes, str] | None = None,
        video: tuple[bytes, str] | None = None,
    ) -> tuple[list[str], Case]:
        """One inbound message from anyone. Each chat_id is its own conversation.

        A video arrives with `image` = one keyframe, so the frame is stored like a photo (the PDF guide uses it).
        """
        timeout = get_settings().active_timeout_minutes * 60
        now = time.time()
        async with self.lock(chat_id):
            case = await self.store.get_case(chat_id)
            t = _norm(text)
            t = _DIGITS.get(t, t)
            media = bool(image or video)
            cmd = None if media else self._number_command(case, t)
            is_reset = (t in RESET or cmd == "new") and not media
            stale = bool(case.last_active_at) and now - case.last_active_at > timeout
            fresh = (not case.history) or stale or is_reset or (case.stage == Stage.DONE and media)
            if fresh:
                case = Case(chat_id=chat_id, language=case.language, reply_in_voice=case.reply_in_voice)
            case.active, case.last_active_at = True, now

            if is_reset:
                replies = [await self.localize(NEW_MSG, case)]
            else:
                if image:
                    case.image_keys.append(await self.store.put_media(chat_id, image[0], image[1]))
                if video:
                    await self.store.put_media(chat_id, video[0], video[1], ".mp4")
                replies = await self._route(case, text or "", image, t, cmd, video)
            await self.store.save_case(case)
            start_guide = chat_id in self._guide_wanted
            self._guide_wanted.discard(chat_id)
        self._maybe_start_warranty_lookup(case)
        if start_guide:
            self._spawn(self._deliver_guide(chat_id))
        return replies, case

    async def handle(
        self, chat_id: str, text: str, image: tuple[bytes, str] | None = None, video: tuple[bytes, str] | None = None
    ) -> tuple[list[str], Case]:
        return await self.handle_message(chat_id, text, image, video)

    @staticmethod
    def _number_command(case: Case, t: str) -> str | None:
        """Map a numbered quick reply to a command, based on which options we showed last."""
        if t not in ("1", "2", "3"):
            return None
        tier = (case.verdict or {}).get("tier")
        if case.stage == Stage.VERDICT:
            table = ["start", "live", "new"] if tier in ("diy", "diy_careful") else ["live", "new"]
        elif case.stage == Stage.GUIDING:
            table = ["next", "live", "new"]
        elif case.stage == Stage.DONE and tier != "stop" and case.verdict:
            table = ["fixed", "broken", "new"]
        else:
            return None
        i = int(t) - 1
        return table[i] if i < len(table) else None

    async def _route(
        self, case: Case, text: str, image: tuple[bytes, str] | None, t: str, cmd: str | None,
        video: tuple[bytes, str] | None = None,
    ) -> list[str]:
        media = bool(image or video)
        is_diy = bool(case.verdict) and case.verdict["tier"] in ("diy", "diy_careful")
        if not media and t in GREET and not any(x.role == "user" for x in case.history):
            case.add_turn("agent", WELCOME)
            return [await self.localize(WELCOME, case)]
        if cmd is None and not media:
            if t in LIVE:
                cmd = "live"
            elif t in GUIDE:
                cmd = "guide"
            elif case.stage == Stage.VERDICT and is_diy and t in START:
                cmd = "start"
            elif case.stage == Stage.GUIDING and t in NEXT:
                cmd = "next"
        if cmd == "live":
            return [await self.live_link_message(case)]
        if cmd == "guide":
            return await self.guide_command(case)
        if cmd == "start":
            return await self.start_guiding(case)
        if cmd == "next":
            return await self.advance(case)
        if cmd == "fixed":
            return [await self.localize("🎉 *Wonderful, glad it's fixed!*\nSend a photo anytime you have something else to repair.", case)]
        if cmd == "broken":
            return await self.still_broken(case)
        if case.stage == Stage.GUIDING:
            return await self.guide_assist(case, text, image, video)
        return await self.diagnose(case, text, image, video)

    # -------------------------------------------------------------- diagnose
    async def diagnose(
        self, case: Case, text: str, image: tuple[bytes, str] | None, video: tuple[bytes, str] | None = None
    ) -> list[str]:
        out = await llm.generate_json(
            prompts.diagnose_system(case.device.kb_device),
            prompts.diagnose_prompt(case.summary(), self._history(case), text, bool(image), bool(video)),
            [image] if image else None,
            **_video_kw(video),
        )
        merge_diagnosis(case, out)
        case.add_turn("user", text or ("[video]" if video else "[photo]"))

        s = get_settings()
        danger_now = any(HAZARDS[h][0] == Tier.STOP for h in case.hazards if h in HAZARDS)
        confident = case.confidence >= s.diagnosis_confidence_threshold
        out_of_questions = case.questions_asked >= s.max_diagnostic_questions and bool(case.fault_description)
        question = out.get("next_question")

        if danger_now or confident or out_of_questions or not question:
            return await self.deliver_verdict(case)

        case.questions_asked += 1
        case.stage = Stage.DIAGNOSING
        case.add_turn("agent", question)
        replies = [question]
        if out.get("wants_live_video"):
            replies.append(await self.live_link_message(case))
        return replies

    async def deliver_verdict(self, case: Case) -> list[str]:
        v = run_triage(case)
        case.verdict = v.to_dict()
        case.stage = Stage.DONE if v.tier == Tier.STOP else Stage.VERDICT
        if v.is_diy and get_settings().guide_enabled:
            case.guide_status, case.guide_key = "", None
            self._guide_wanted.add(case.chat_id)
        card = format_verdict(v, case)
        case.add_turn("agent", card)
        return [await self.localize(card, case)]

    async def still_broken(self, case: Case) -> list[str]:
        """Repair didn't work: back to diagnosing, keeping everything we learned."""
        case.stage = Stage.DIAGNOSING
        case.steps, case.step_idx = [], 0
        case.verdict = None
        case.confidence = 0.0
        case.questions_asked = 0
        case.guide_status, case.guide_key = "", None
        case.symptoms = list(dict.fromkeys(case.symptoms + ["tried the repair steps - still not working"]))[-15:]
        msg = "😕 *Sorry, still broken.* Let's dig deeper.\nWhat happens now? Describe it or send a fresh photo."
        case.add_turn("agent", msg)
        return [await self.localize(msg, case)]

    # ---------------------------------------------------------------- guide
    async def start_guiding(self, case: Case) -> list[str]:
        if not case.steps:  # steps may already exist from the PDF guide or the live call
            case.steps = await self.plan_steps(case)
        case.step_idx = 0
        case.stage = Stage.GUIDING
        intro = (
            f"🛠️ *Let's fix it - {len(case.steps)} steps.*\n"
            "Reply *1* (or *done*) after each step. Not sure? Send a photo. *2* = video call."
        )
        return [await self.localize(intro, case), self._step_message(case)]

    async def plan_steps(self, case: Case) -> list[str]:
        fault = get_fault(case.device.kb_device, case.kb_fault)
        if fault and fault.steps and case.language.startswith("en"):
            return list(fault.steps)
        v = case.verdict or {}
        passages = await rag.retrieve(rag.query_for(case))  # [] when no Knowledge Base is configured
        manuals = (
            "\nRepair manual excerpts (follow them where they match THIS item and fault, but never go deeper "
            f"than access depth '{case.fault_attrs.get('access') or 'external'}' - skip deeper steps):\n"
            f"{rag.context_block(passages)}\n" if passages else ""
        )
        out = await llm.generate_json(
            prompts.STEPS_SYSTEM,
            f"User language: {case.language}\nItem: {case.device.item}\nFault: {v.get('fault_label')}\n"
            f"Triage verdict: {v.get('tier')}; safety notes: {v.get('safety_notes')}\n"
            f"Curated steps (translate/adapt faithfully if present): {list(fault.steps) if fault else 'none'}\n"
            f"{manuals}\nCase:\n{case.summary()}",
        )
        return [s for s in out.get("steps", []) if isinstance(s, str)] or ["Unplug / switch it off and make it safe before starting."]

    def _step_message(self, case: Case) -> str:
        n = len(case.steps)
        return f"*Step {case.step_idx + 1}/{n}:* {case.steps[case.step_idx]}"

    async def advance(self, case: Case) -> list[str]:
        case.step_idx += 1
        if case.step_idx >= len(case.steps):
            case.stage = Stage.DONE
            msg = f"🎉 *All steps done!* Test it carefully.\n\n*Did it work?*\n{DONE_OPTIONS}"
            return [await self.localize(msg, case)]
        return [self._step_message(case)]

    async def guide_assist(
        self, case: Case, text: str, image: tuple[bytes, str] | None, video: tuple[bytes, str] | None = None
    ) -> list[str]:
        out = await llm.generate_json(
            prompts.GUIDE_SYSTEM,
            f"Case:\n{case.summary()}\n\nCurrent step: {self._step_message(case)}\n\n"
            f"User says{' (video attached)' if video else ' (photo attached)' if image else ''}: {text or '(no text)'}",
            [image] if image else None,
            **_video_kw(video),
        )
        case.add_turn("user", text or ("[video]" if video else "[photo]"))
        new_hazards = [h for h in out.get("hazards", []) if h in HAZARDS and h not in case.hazards]
        if new_hazards:  # something dangerous appeared mid-repair -> re-triage
            case.hazards += new_hazards
            v = run_triage(case)
            if not v.is_diy:
                case.stage = Stage.VERDICT
                case.verdict = v.to_dict()
                return [await self.localize("✋ *Pause the repair* - I spotted something important.\n\n" + format_verdict(v, case), case)]
        replies = [out.get("reply") or "👍"]
        case.add_turn("agent", replies[0])
        if out.get("repair_finished"):
            case.stage = Stage.DONE
        elif out.get("step_done"):
            replies += await self.advance(case)
        return replies

    # ------------------------------------------------------------- PDF guide
    async def guide_command(self, case: Case) -> list[str]:
        v = case.verdict or {}
        if v.get("tier") not in ("diy", "diy_careful"):
            return [await self.localize("📄 I'll make a repair guide once we know it's a safe home fix - tell me about the problem first.", case)]
        if case.guide_status == "building":
            return [await self.localize("📄 Your guide is still being made - it'll arrive in a minute.", case)]
        if case.guide_key and await self.store.get_media(case.guide_key):
            self._spawn(self._resend_guide(case.chat_id))
            return [await self.localize("📄 Sending your repair guide again...", case)]
        case.guide_status = ""
        self._guide_wanted.add(case.chat_id)
        return [await self.localize("📄 Making your illustrated repair guide - about a minute...", case)]

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _deliver_guide(self, chat_id: str) -> None:
        async with self.lock(chat_id):
            case = await self.store.get_case(chat_id)
            if case.guide_status in ("building", "sent") or not _is_diy(case):
                return
            case.guide_status = "building"
            await self.store.save_case(case)
        try:
            photo = None
            if case.image_keys:
                data = await self.store.get_media(case.image_keys[-1])
                if data:
                    photo = (data, _sniff_mime(data))
            # Hard cap: a stuck Bedrock call (90 s timeout x retries) must not leave the guide 'building' forever.
            g = await asyncio.wait_for(guide.build_guide(case, photo), GUIDE_TIMEOUT_S)
            async with self.lock(chat_id):
                case = await self.store.get_case(chat_id)
                if case.guide_status != "building" or not _is_diy(case):
                    return  # user moved on (new problem) while we were building
                if g.steps and case.stage != Stage.GUIDING:
                    case.steps, case.step_idx = list(g.steps), 0  # chat steps == PDF steps
                if g.pdf:
                    case.guide_key = await self.store.put_media(chat_id, g.pdf, "application/pdf", ".pdf")
                case.guide_status = "sent"
                await self.store.save_case(case)
        except Exception:
            log.exception("guide build failed for %s", chat_id)
            async with self.lock(chat_id):
                case = await self.store.get_case(chat_id)
                if case.guide_status == "building":
                    case.guide_status = "failed"
                    await self.store.save_case(case)
            await self.notify(chat_id, await self.localize(APOLOGY, case))
            return

        if not g.pdf:
            await self.notify(chat_id, await self._steps_text(g.steps, case))
            return
        if self.send_file is None:
            return
        await self._send_pdf(case, g.pdf, g.filename, g.caption, g.steps)

    async def _send_pdf(self, case: Case, pdf: bytes, filename: str, caption: str, steps: list[str] | None = None) -> None:
        chat_id = case.chat_id
        delivered = False
        try:
            delivered = bool(await self.send_file(chat_id, pdf, filename, "application/pdf", caption))
        except Exception:
            log.exception("send_file failed for %s", chat_id)
        if delivered:
            return
        url = await self.store.media_url(case.guide_key) if case.guide_key else None
        if url:
            await self.notify(chat_id, await self.localize(f"📄 *Your repair guide is ready:*\n{url}", case))
        elif steps or case.steps:
            await self.notify(chat_id, await self._steps_text(steps or case.steps, case))

    async def _resend_guide(self, chat_id: str) -> None:
        case = await self.store.get_case(chat_id)
        data = await self.store.get_media(case.guide_key) if case.guide_key else None
        if not data or self.send_file is None:
            return
        slug = re.sub(r"[^a-z0-9]+", "-", (case.device.item or "repair").lower()).strip("-") or "repair"
        await self._send_pdf(case, data, f"jugaad-fixer-{slug}.pdf", await self.localize("📄 Your repair guide", case))

    async def _steps_text(self, steps: list[str], case: Case) -> str:
        head = await self.localize(f"📋 *Repair steps for your {case.device.item or 'item'}*", case)
        body = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
        return f"{head}\n\n{body}"

    # ---------------------------------------------------------------- utils
    async def live_link_message(self, case: Case) -> str:
        s = get_settings()
        token = await self.store.create_live_token(case.chat_id, s.live_link_ttl_minutes * 60)
        url = f"{s.public_base_url.rstrip('/')}/live/{token}"
        msg = (
            f"📹 *Live video repair*\nTap to start the call: {url}\n\n"
            "Point your camera at the item - I'll see it and guide you. I remember everything from this chat."
        )
        return await self.localize(msg, case)

    async def localize(self, text: str, case: Case) -> str:
        if case.language.startswith("en"):
            return text
        try:
            out = await llm.generate_text(prompts.LOCALIZE_SYSTEM, f"Target language: {case.language}\n\n{text}")
            return out.strip() or text
        except Exception as e:
            log.warning("localize failed: %s", e)
            return text

    @staticmethod
    def _history(case: Case, n: int = 12) -> str:
        return "\n".join(f"{t.role}: {t.text[:400]}" for t in case.history[-n:]) or "(start of chat)"

    def _maybe_start_warranty_lookup(self, case: Case) -> None:
        if not warranty.can_lookup(case):
            return
        self._spawn(self._warranty_task(case.chat_id))

    async def _warranty_task(self, chat_id: str) -> None:
        async with self.lock(chat_id):
            case = await self.store.get_case(chat_id)
            if not warranty.can_lookup(case):
                return
            case.warranty_lookup_started = True
            await self.store.save_case(case)
        info = await warranty.lookup(case)
        if not info:
            return
        async with self.lock(chat_id):
            case = await self.store.get_case(chat_id)
            case.warranty_info = info
            await self.store.save_case(case)
        msg = f"🧾 *Warranty & service info for your {case.device.brand} {case.device.item or ''}*\n{info}"
        await self.notify(chat_id, await self.localize(msg, case))


# ----------------------------------------------------------------- helpers
def _video_kw(video: tuple[bytes, str] | None) -> dict:
    """Only pass video= when there is one, so 3-arg llm.generate_json stand-ins keep working."""
    return {"video": video} if video else {}


def _norm(text: str | None) -> str:
    return (text or "").strip().lower().rstrip("!.")


def _is_diy(case: Case) -> bool:
    return bool(case.verdict) and case.verdict.get("tier") in ("diy", "diy_careful")


def _sniff_mime(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _num(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def merge_diagnosis(case: Case, out: dict) -> None:
    """Fold one LLM perception result into the case (never forgets hazards)."""
    d: DeviceInfo = case.device
    if out.get("language"):
        case.language = out["language"]
    for f in ("item", "brand", "model"):
        if out.get(f):
            setattr(d, f, str(out[f]))
    if _num(out.get("age_years")) is not None:
        d.age_years = _num(out["age_years"])
    if isinstance(out.get("under_warranty"), bool):
        d.under_warranty = out["under_warranty"]
    if out.get("kb_device") and get_device(out["kb_device"]):
        d.kb_device = out["kb_device"]
    d.part_numbers = list(dict.fromkeys(d.part_numbers + [p for p in out.get("part_numbers", []) if p]))
    if out.get("user_skill") in ("novice", "some", "experienced"):
        case.user_skill = out["user_skill"]
    case.symptoms = list(dict.fromkeys(case.symptoms + out.get("new_symptoms", [])))[-15:]
    case.observations = list(dict.fromkeys(case.observations + out.get("new_observations", [])))[-15:]
    case.hazards = list(dict.fromkeys(case.hazards + [h for h in out.get("hazards", []) if h in HAZARDS]))
    hyps = out.get("hypotheses") or []
    if hyps:
        case.hypotheses = [Hypothesis(fault_key=str(h.get("fault", "?")), probability=_num(h.get("probability")) or 0.0) for h in hyps[:4]]
    case.confidence = _num(out.get("confidence")) or 0.0
    bg = out.get("best_guess") or {}
    if bg:
        case.fault_description = bg.get("fault_description") or case.fault_description
        kb_fault = bg.get("kb_fault")
        case.kb_fault = kb_fault if get_fault(d.kb_device, kb_fault) else None
        case.fault_attrs = {
            k: bg[k] for k in ("access", "skill", "energy_sources", "special_tools", "safety_critical", "part_needed") if k in bg
        }


def triage_input(case: Case) -> TriageInput:
    a = case.fault_attrs
    return TriageInput(
        item=case.device.item or "item",
        fault_description=case.fault_description,
        access=a.get("access") or "open_casing",          # unknown depth -> assume it must be opened
        skill=a.get("skill") or "basic",
        energy_sources=list(a.get("energy_sources") or []),
        special_tools=list(a.get("special_tools") or []),
        safety_critical=bool(a.get("safety_critical")),
        hazards=case.hazards,
        user_skill=case.user_skill,
        under_warranty=case.device.under_warranty,
        age_years=case.device.age_years,
        brand=case.device.brand,
        part_needed=a.get("part_needed"),
        kb_device=case.device.kb_device,
        kb_fault=case.kb_fault,
    )


def run_triage(case: Case) -> Verdict:
    return triage.evaluate(triage_input(case))


def format_verdict(v: Verdict, case: Case) -> str:
    """Compact WhatsApp verdict card ending with numbered quick replies."""
    lines = [HEAD[v.tier], f"_{v.item}_ · Risk {v.risk_score}/10", "", f"*Problem:* {v.fault_label}"]
    if v.reasons:
        lines += ["", "*Why*"] + [f"• {r}" for r in v.reasons[:3]]
    if v.safety_notes:
        lines += ["", "⚠️ *Safety*"] + [f"• {s}" for s in v.safety_notes[:3]]
    extras = []
    if v.est_cost_inr:
        lo, hi = v.est_cost_inr
        extras.append(f"💰 ₹{lo}-{hi}")
    if v.tools and v.is_diy:
        extras.append(f"🧰 {', '.join(v.tools[:4])}")
    if extras:
        lines += [""] + [" · ".join(extras)]
    if v.part_search_url:
        lines.append(f"🛒 Part: {v.part_search_url}")
    if v.service_search_url:
        lines.append(f"📍 Repair shops near you: {v.service_search_url}")
    if case.warranty_info and v.tier in (Tier.WARRANTY, Tier.EXPERT):
        lines.append(f"🧾 {case.warranty_info}")
    lines.append("")
    if v.is_diy:
        if get_settings().guide_enabled:
            lines += ["📄 Sending you an illustrated repair guide (PDF)...", ""]
        lines += ["*What next?*", "1️⃣ Step-by-step here in chat", "2️⃣ Live video call", "3️⃣ New problem"]
    elif v.tier == Tier.STOP:
        lines.append("Switch it off at the wall/MCB, keep people away, and don't use it until a professional checks it.")
    else:
        lines += [f"Tell the technician: _{v.fault_label}_", "", "*What next?*",
                  "1️⃣ Live video call for a closer look", "2️⃣ New problem"]
    return "\n".join(lines)
