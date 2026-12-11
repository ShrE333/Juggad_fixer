"""Conversation brain: diagnose -> verdict -> guided repair. Channel-agnostic.

WhatsApp (channels/waha.py) and the live video call (live/session.py) both use
this module, so a case started on chat continues seamlessly on video and back.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import defaultdict
from typing import Awaitable, Callable

from app.agent import prompts, triage, warranty
from app.agent.case import Case, DeviceInfo, Hypothesis, Stage
from app.agent.triage import HAZARDS, Tier, TriageInput, Verdict
from app.ai import llm
from app.config import get_settings
from app.knowledge import get_device, get_fault
from app.store import MemoryStore

log = logging.getLogger(__name__)

Notify = Callable[[str, str], Awaitable[None]]  # (chat_id, text)

RESET = {"reset", "new", "restart", "naya", "new problem", "/new", "/reset"}
LIVE = {"video", "call", "live", "video call", "vc", "/video", "/call"}
START = {"start", "shuru", "haan", "yes", "ok", "okay", "chalo", "go", "start karo"}
NEXT = {"next", "done", "ho gaya", "hogaya", "ho gya", "aage", "agla", "✅", "👍", "kar diya", "kiya"}
HELP = {"help", "/help", "/start", "hi", "hello", "hey", "namaste"}
# Self-chat mode: the user's "Message yourself" chat is also their notes, so the bot
# stays silent until woken. Tolerates common spellings ("jugad", "juggad", "jughar"...).
WAKE = re.compile(r"^\s*(?:jug+a+d\s*fixer|jug+h?a+r\s*fixer|jug+a+d|jug+h?a+r|jud+a+g)\b[\s,:!.\-]*", re.IGNORECASE)
SLEEP = {"bye", "stop", "exit", "bye jugaad", "stop jugaad", "band karo", "bas", "bas karo", "/stop"}

HEAD = {
    Tier.DIY: "🟢 *You can fix this at home*",
    Tier.DIY_CAREFUL: "🟡 *You can fix this at home - carefully*",
    Tier.WARRANTY: "🔵 *Use your warranty - don't open it*",
    Tier.EXPERT: "🔴 *This needs an expert*",
    Tier.STOP: "⛔ *STOP - this is unsafe right now*",
}

WELCOME = (
    "👋 *Jugaad Fixer* here - I help you fix anything broken: gadgets, appliances, furniture, bikes, taps...\n\n"
    "📸 Send a *photo* of the broken thing and tell me what's wrong (text or voice note, any language).\n"
    "I'll tell you if it's a safe home fix or needs an expert - and guide you step by step.\n\n"
    "📹 Type *video* anytime to fix it together on a live video call.\n"
    "🔄 *new* = new problem · 👋 *bye* = I go quiet (type *jugaad* to wake me)."
)
SLEEP_MSG = "👋 Jugaad Fixer is going quiet. Type *jugaad* anytime to wake me up."


class Agent:
    def __init__(self, store: MemoryStore, notify: Notify) -> None:
        self.store = store
        self.notify = notify
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._tasks: set[asyncio.Task] = set()

    def lock(self, chat_id: str) -> asyncio.Lock:
        return self._locks[chat_id]

    # ------------------------------------------------------------------ entry
    async def handle(self, chat_id: str, text: str, image: tuple[bytes, str] | None = None) -> tuple[list[str], Case]:
        async with self.lock(chat_id):
            case = await self.store.get_case(chat_id)
            if _norm(text) in RESET and not image:
                case = Case(chat_id=chat_id, language=case.language, reply_in_voice=case.reply_in_voice)
                replies = [await self.localize("🔄 New problem! Send a photo of the broken item and tell me what happened.", case)]
            else:
                if image:
                    case.image_keys.append(await self.store.put_media(chat_id, image[0], image[1]))
                replies = await self._route(case, text or "", image)
            await self.store.save_case(case)
        self._maybe_start_warranty_lookup(case)
        return replies, case

    async def handle_self_chat(
        self, chat_id: str, text: str, image: tuple[bytes, str] | None = None
    ) -> tuple[list[str], Case | None]:
        """Wake-word gated entry for the user's own "Message yourself" chat.

        Asleep: everything is ignored (it's the user's notes) except the wake word.
        Awake: messages go to the agent until "bye" or `active_timeout_minutes` of silence.
        """
        timeout = get_settings().active_timeout_minutes * 60
        wake = WAKE.match(text or "")
        now = time.time()
        async with self.lock(chat_id):
            case = await self.store.get_case(chat_id)
            awake = case.active and now - case.last_active_at < timeout
            if wake:
                text = text[wake.end():].strip()
                if case.stage == Stage.DONE or not awake or not case.history:
                    case = Case(chat_id=chat_id, language=case.language, reply_in_voice=case.reply_in_voice)
                    greeting = WELCOME
                else:
                    greeting = f"👋 I'm here - let's continue with your {case.device.item or 'repair'}."
                case.active, case.last_active_at = True, now
                await self.store.save_case(case)
                if not text and not image:
                    case.add_turn("agent", greeting)
                    await self.store.save_case(case)
                    return [await self.localize(greeting, case)], case
            elif not awake:
                if case.active:
                    case.active = False
                    await self.store.save_case(case)
                return [], None
            elif _norm(text) in SLEEP and not image:
                case.active = False
                await self.store.save_case(case)
                return [await self.localize(SLEEP_MSG, case)], case
            else:
                case.last_active_at = now
                await self.store.save_case(case)
        return await self.handle(chat_id, text, image)

    async def _route(self, case: Case, text: str, image: tuple[bytes, str] | None) -> list[str]:
        t = _norm(text)
        if t in HELP and not image and not case.history:
            case.add_turn("agent", WELCOME)
            return [await self.localize(WELCOME, case)]
        if t in LIVE and not image:
            return [await self.live_link_message(case)]
        if case.stage == Stage.VERDICT and t in START and not image and case.verdict and case.verdict["tier"] in ("diy", "diy_careful"):
            return await self.start_guiding(case)
        if case.stage == Stage.GUIDING:
            if t in NEXT and not image:
                return await self.advance(case)
            return await self.guide_assist(case, text, image)
        return await self.diagnose(case, text, image)

    # -------------------------------------------------------------- diagnose
    async def diagnose(self, case: Case, text: str, image: tuple[bytes, str] | None) -> list[str]:
        out = await llm.generate_json(
            prompts.diagnose_system(case.device.kb_device),
            prompts.diagnose_prompt(case.summary(), self._history(case), text, bool(image)),
            [image] if image else None,
        )
        merge_diagnosis(case, out)
        case.add_turn("user", text or "[photo]")

        s = get_settings()
        danger_now = any(HAZARDS[h][0] == Tier.STOP for h in case.hazards if h in HAZARDS)
        confident = case.confidence >= s.diagnosis_confidence_threshold
        out_of_questions = case.questions_asked >= s.max_diagnostic_questions and bool(case.fault_description)
        question = out.get("next_question")

        if danger_now or confident or out_of_questions or not question:
            return await self.deliver_verdict(case)

        case.questions_asked += 1
        case.add_turn("agent", question)
        replies = [question]
        if out.get("wants_live_video"):
            replies.append(await self.live_link_message(case))
        return replies

    async def deliver_verdict(self, case: Case) -> list[str]:
        v = run_triage(case)
        case.verdict = v.to_dict()
        case.stage = Stage.DONE if v.tier == Tier.STOP else Stage.VERDICT
        card = format_verdict(v, case)
        case.add_turn("agent", card)
        return [await self.localize(card, case)]

    # ---------------------------------------------------------------- guide
    async def start_guiding(self, case: Case) -> list[str]:
        case.steps = await self.plan_steps(case)
        case.step_idx = 0
        case.stage = Stage.GUIDING
        intro = f"🛠️ Let's fix it - {len(case.steps)} steps. Reply *done* after each step, or send a photo if unsure."
        return [await self.localize(intro, case), self._step_message(case)]

    async def plan_steps(self, case: Case) -> list[str]:
        fault = get_fault(case.device.kb_device, case.kb_fault)
        if fault and fault.steps and case.language.startswith("en"):
            return list(fault.steps)
        v = case.verdict or {}
        out = await llm.generate_json(
            prompts.STEPS_SYSTEM,
            f"User language: {case.language}\nItem: {case.device.item}\nFault: {v.get('fault_label')}\n"
            f"Triage verdict: {v.get('tier')}; safety notes: {v.get('safety_notes')}\n"
            f"Curated steps (translate/adapt faithfully if present): {list(fault.steps) if fault else 'none'}\n\n"
            f"Case:\n{case.summary()}",
        )
        return [s for s in out.get("steps", []) if isinstance(s, str)] or ["Unplug / switch it off and make it safe before starting."]

    def _step_message(self, case: Case) -> str:
        n = len(case.steps)
        return f"*Step {case.step_idx + 1}/{n}:* {case.steps[case.step_idx]}"

    async def advance(self, case: Case) -> list[str]:
        case.step_idx += 1
        if case.step_idx >= len(case.steps):
            case.stage = Stage.DONE
            msg = "🎉 All steps done! Test it carefully. Did it work? Tell me if anything is still wrong - or reply *new* for another problem."
            return [await self.localize(msg, case)]
        return [self._step_message(case)]

    async def guide_assist(self, case: Case, text: str, image: tuple[bytes, str] | None) -> list[str]:
        out = await llm.generate_json(
            prompts.GUIDE_SYSTEM,
            f"Case:\n{case.summary()}\n\nCurrent step: {self._step_message(case)}\n\n"
            f"User says{' (photo attached)' if image else ''}: {text or '(no text)'}",
            [image] if image else None,
        )
        case.add_turn("user", text or "[photo]")
        new_hazards = [h for h in out.get("hazards", []) if h in HAZARDS and h not in case.hazards]
        if new_hazards:  # something dangerous appeared mid-repair -> re-triage
            case.hazards += new_hazards
            v = run_triage(case)
            if not v.is_diy:
                case.stage = Stage.VERDICT
                case.verdict = v.to_dict()
                return [await self.localize("✋ Pause the repair - I spotted something important.\n\n" + format_verdict(v, case), case)]
        replies = [out.get("reply") or "👍"]
        case.add_turn("agent", replies[0])
        if out.get("repair_finished"):
            case.stage = Stage.DONE
        elif out.get("step_done"):
            replies += await self.advance(case)
        return replies

    # ---------------------------------------------------------------- utils
    async def live_link_message(self, case: Case) -> str:
        s = get_settings()
        token = await self.store.create_live_token(case.chat_id, s.live_link_ttl_minutes * 60)
        url = f"{s.public_base_url.rstrip('/')}/live/{token}"
        msg = (
            f"📹 *Live video repair*\nTap to start a video call with me: {url}\n\n"
            "Point your camera at the item - I'll see it, talk you through it, and remember everything we've discussed here."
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
        task = asyncio.create_task(self._warranty_task(case.chat_id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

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
def _norm(text: str | None) -> str:
    return (text or "").strip().lower().rstrip("!.")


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
    lines = [HEAD[v.tier], f"_{v.item}_ · Risk {v.risk_score}/10", "", f"*Problem:* {v.fault_label}", "*Why:*"]
    lines += [f"• {r}" for r in v.reasons]
    if v.safety_notes:
        lines += ["", "⚠️ *Safety:*"] + [f"• {s}" for s in v.safety_notes]
    if v.est_cost_inr:
        lo, hi = v.est_cost_inr
        lines.append(f"💰 Typical cost: ₹{lo}-{hi}")
    if v.tools and v.is_diy:
        lines.append(f"🧰 Tools: {', '.join(v.tools)}")
    if v.part_search_url:
        lines.append(f"🛒 Part on Amazon: {v.part_search_url}")
    if v.service_search_url:
        lines.append(f"📍 Repair shops near you: {v.service_search_url}")
    if case.warranty_info and v.tier in (Tier.WARRANTY, Tier.EXPERT):
        lines.append(f"🧾 {case.warranty_info}")
    lines.append("")
    if v.is_diy:
        lines.append("Reply *start* for step-by-step help, or *video* to fix it together on a live video call.")
    elif v.tier == Tier.STOP:
        lines.append("Switch it off at the wall/MCB, keep people away, and don't use it again until a professional checks it.")
    else:
        lines.append(f"Tell the technician: _{v.fault_label}_. Reply *video* if you'd like me to take a closer look first.")
    return "\n".join(lines)
