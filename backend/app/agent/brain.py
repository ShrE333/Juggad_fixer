"""Conversation brain: diagnose -> verdict -> guided repair. Channel-agnostic.

WhatsApp (channels/whatsapp) and the live video call (live/session.py) both use
this module, so a case started on chat continues seamlessly on video and back.
Every sender is a separate conversation; `chat_id` is just an opaque key here.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from collections import defaultdict
from typing import Awaitable, Callable

from app import diagnostics, guide
from app.agent import choices, prompts, triage, warranty
from app.agent.case import Case, DeviceInfo, Hypothesis, Stage
from app.agent.choices import Choice, Option, Reply
from app.agent.followups import Followups, followup_answer
from app.agent.graph import (  # noqa: F401  (the vocabulary lives with the graph; re-exported here)
    COMMAND_ALIASES, FIXED, GREET, GUIDE, LIVE, NEXT, RESET, START, STILL_BROKEN, ConversationGraph, item_or, one_question, real_item,
    resumable, same_verdict, verdict_signature, where_we_were,
)
from app.agent.impact import Impact
from app.agent.memory import DIY_TIERS, RepairRecord, UserProfile, profile_context, welcome_back_line
from app.agent.triage import HAZARDS, Tier, TriageInput, Verdict
from app.ai import llm
from app.config import get_settings
from app.knowledge import get_device, get_fault, rag
from app.sessions import L10N_TTL_S, Sessions
from app.store import MemoryStore

log = logging.getLogger(__name__)

Notify = Callable[[str, Reply], Awaitable[None]]  # (chat_id, text or a tap-to-choose Choice)
SendFile = Callable[[str, bytes, str, str, str], Awaitable[bool]]  # (chat_id, data, filename, mime, caption) -> delivered?


# The wake word: the ONLY thing that opens a session. The problem may follow it ("jugaad my fan is not working").
WAKE_RE = re.compile(
    r"^(?:(?:hi|hello|hey|namaste)[ ,]+)?(?:jugaad|jugad|juggad|jugaadu|judaad)(?: fixer)?(?:[ ,:\-]+(?P<rest>\S.*))?$",
    re.I | re.S,
)
END = {"stop", "bye", "exit", "end", "bas", "bas karo", "band karo", "khatam", "ruk jao", "stop jugaad", "bye jugaad"}
OPT_OUT = {"stop reminders", "reminders off", "unsubscribe"}
OPT_IN = {"start reminders", "reminders on"}
FOLLOWUP_REPLY_TTL_S = 3 * 86400

_DIGITS = {f"{i}{m}": str(i) for i in range(1, 10) for m in (".", ")")}
_DIGITS.update({e: str(i) for i, e in enumerate(choices.NUMBERS, 1)})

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
    "_Type *new* anytime to start over. Type *stop* anytime to end the session._"
)
WELCOME_SHORT = (
    "📸 Send a *photo* of what's broken and tell me what's wrong (text or voice note, any language).\n\n"
    "_Type *new* anytime to start over. Type *stop* anytime to end the session._"
)
NEW_MSG = "🔄 *New problem!* Send a photo of the broken item and tell me what's wrong."
APOLOGY = "😕 Sorry, I couldn't make the PDF guide this time."
APOLOGY_CHOICE = Choice("Want me to guide you step by step right here?", [Option("Yes, step by step here", "start")])


GUIDE_TIMEOUT_S = 180


class Agent(ConversationGraph):
    def __init__(self, store: MemoryStore, notify: Notify, send_file: SendFile | None = None,
                 sessions: Sessions | None = None) -> None:
        self.store = store
        self.sessions = sessions or Sessions()
        self.notify = notify
        self.send_file = send_file
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._tasks: set[asyncio.Task] = set()
        self._guide_wanted: set[str] = set()
        self.impact = Impact(store)
        self.followups = Followups(self)

    def lock(self, chat_id: str) -> asyncio.Lock:
        return self._locks[chat_id]

    # ------------------------------------------------------------------ entry
    async def accepts(self, chat_id: str, text: str, has_media: bool = False) -> bool:
        """Cheap gate, called BEFORE seen/typing/download: should this message get any attention at all?"""
        if await self.sessions.is_active(chat_id):
            return True
        if has_media:  # media never wakes the bot: a stranger's voice note or photo is not downloaded or transcribed
            return False
        if _wake(text)[0]:
            return True
        t = _DIGITS.get(_norm(text), _norm(text))
        if t in OPT_OUT or followup_answer(t):
            return _followup_open((await self.store.get_profile(chat_id)).pending_followup, time.time())
        return False

    async def handle_message(
        self, chat_id: str, text: str, image: tuple[bytes, str] | None = None,
        video: tuple[bytes, str] | None = None, name: str | None = None,
    ) -> tuple[list[Reply], Case]:
        """One inbound message from anyone. Each chat_id is its own conversation.

        Nothing happens without an active session: a chat that has not said the wake word (or answered
        a follow-up) gets `([], case)` and no state changes. A video arrives with `image` = one keyframe,
        so the frame is stored like a photo (the PDF guide uses it).
        `name` is the sender's display name when the channel knows it.
        """
        s = get_settings()
        now = time.time()
        async with self.lock(chat_id):
            profile = await self.store.get_profile(chat_id)
            case = await self.store.get_case(chat_id)
            media = bool(image or video)
            t = _norm(text)
            t = _DIGITS.get(t, t)
            active = await self.sessions.is_active(chat_id)
            wake, rest = (False, "") if media else _wake(text)
            followup = not media and _followup_open(profile.pending_followup, now)
            answer = followup_answer(t) if followup and not media else None
            if answer and t not in ("1", "2", "3") and active and case.case_id == profile.pending_followup.get("repair_id"):
                answer = None  # "still broken" about the repair we are in the middle of is a normal message, not a check-in answer
            if not (active or wake or (followup and (t in OPT_OUT or answer))):
                return [], case  # no session, no wake word, no follow-up answer: change nothing
            profile.first_seen = profile.first_seen or now
            profile.last_seen = now
            if name and name.strip():
                profile.name = name.strip()[:40]
            pending, profile.pending_followup = profile.pending_followup, None  # any message answers or drops it

            if active and not media and t in END:
                await self.sessions.end(chat_id, "stop")
                replies = [await self.localize(self._farewell(case), case)]
                await self.store.save_profile(profile)
                return replies, case
            if active:
                await self.sessions.touch(chat_id)

            if not media and (t in OPT_OUT or t in OPT_IN):  # inside a session, or answering a follow-up
                replies = await self._set_reminders(profile, case, t in OPT_IN)
                await self.store.save_profile(profile)
                return replies, case

            force_fresh = False
            if answer:
                if answer == "3":  # "need help" -> a fresh conversation, welcome-back style
                    force_fresh, t, wake, rest = True, "jugaad", True, ""
                elif handled := await self._followup_reply(profile, pending, answer, case, now):
                    replies, case = handled
                    if not active:
                        await self.sessions.start(chat_id)
                    await self.store.save_case(case)
                    await self.store.save_profile(profile)
                    return replies, case
                elif not active:  # the repair is gone and nobody woke us: stay silent
                    await self.store.save_profile(profile)
                    return [], case
            if not active:
                await self.sessions.start(chat_id)  # wake word, or a "1/2/3" reply to a follow-up

            if wake and rest:  # "jugaad my fan is not working": a new problem, answered right away
                text, t = rest, _norm(rest)
            cmd = None if media or (wake and rest) else self._number_command(case, t)
            is_reset = (t in RESET or cmd == "new") and not media
            if wake and not rest and not force_fresh and resumable(case, now, s.case_resume_hours):
                # a real, recent, unfinished repair: pick it up and say where we were (never an empty/"unknown" one)
                item, where = real_item(case.device.item), where_we_were(case)
                what = f"your *{item}*" if item else "where we left off"
                if active:  # "jugaad" mid-repair: keep the case
                    msg = f"👋 I'm here - let's continue with {what}."
                else:
                    who = f", {profile.name}" if profile.name else ""
                    msg = f"👋 Welcome back{who}! Let's continue with {what}."
                msg += (f"\n{where}" if where else "") + ("" if active else "\n_Type *new* for a different problem._")
                case.active, case.last_active_at = True, now
                replies = [await self.localize(msg, case)]
                await self._finish(case, profile, replies)
                return replies, case
            fresh = (not case.history) or is_reset or force_fresh or wake or (case.stage == Stage.DONE and media)
            if fresh:
                case = Case(chat_id=chat_id, language=case.language if case.history else (profile.language or case.language),
                            reply_in_voice=case.reply_in_voice)
            case.active, case.last_active_at = True, now

            if is_reset:
                replies = [await self.localize(NEW_MSG, case)]
            else:
                if image:
                    case.image_keys.append(await self.store.put_media(chat_id, image[0], image[1]))
                if video:
                    await self.store.put_media(chat_id, video[0], video[1], ".mp4")
                replies = await self._route(case, text or "", image, t, cmd, video, profile, wake and not rest)
            await self._sync_repair(profile, case)
            profile.language = case.language
            await self._finish(case, profile, replies)
            start_guide = chat_id in self._guide_wanted
            self._guide_wanted.discard(chat_id)
        self._maybe_start_warranty_lookup(case)
        if start_guide:
            self._spawn(self._deliver_guide(chat_id))
        return replies, case

    async def _finish(self, case: Case, profile: UserProfile, replies: list[Reply]) -> None:
        """respond: remember the last menu we showed (a typed "2" means ITS option 2), then save."""
        menu = next((r for r in reversed(replies) if isinstance(r, Choice)), None)
        if menu:
            case.last_choice = choices.to_dict(menu)
        elif case.stage == Stage.DIAGNOSING:  # a plain question: a stray number is an answer, not a menu pick
            case.last_choice = None
        await self.store.save_case(case)
        await self.store.save_profile(profile)

    @staticmethod
    def _farewell(case: Case) -> str:
        item = real_item(case.device.item) if any(x.role == "user" for x in case.history) else ""
        if item:
            return f"👋 Session ended. I'll remember your *{item}* - type *jugaad* anytime to continue."
        return "👋 Session ended. Type *jugaad* anytime to continue."

    # ------------------------------------------------------------ session sweeper
    async def sweep_sessions(self, now: float | None = None) -> int:
        """End sessions idle past the timeout and tell each user once. Returns how many ended."""
        s, ended = get_settings(), 0
        for chat_id in await self.sessions.expired(now):
            async with self.lock(chat_id):
                if not await self.sessions.is_expired(chat_id, now):
                    continue  # the user wrote in the meantime
                case = await self.store.get_case(chat_id)
                if case.guide_status == "building":  # we're still working for them: that is activity
                    await self.sessions.touch(chat_id, now)
                    continue
                if not await self.sessions.end(chat_id, "timeout"):
                    continue  # someone else (stop, another worker) ended it first
                profile = await self.store.get_profile(chat_id)
            ended += 1
            if s.session_end_notice:
                item = real_item(case.device.item) if any(x.role == "user" for x in case.history) else ""
                msg = (f"⏸️ Session ended after {s.session_timeout_minutes} minutes of quiet. "
                       "Type *jugaad* to continue" + (f" - I'll remember your *{item}*." if item else "."))
                lang = Case(chat_id=chat_id, language=profile.language or case.language)
                try:
                    await self.notify(chat_id, await self.localize(msg, lang))
                except Exception:
                    log.exception("session-end notice failed")
        return ended

    async def run_sessions(self, interval: float = 45) -> None:
        while True:
            try:
                await self.sweep_sessions()
            except Exception:
                log.exception("session sweeper error")
            await asyncio.sleep(interval)

    async def handle(
        self, chat_id: str, text: str, image: tuple[bytes, str] | None = None, video: tuple[bytes, str] | None = None
    ) -> tuple[list[str], Case]:
        return await self.handle_message(chat_id, text, image, video)

    # ------------------------------------------------- memory, outcomes, follow-ups
    async def _sync_repair(self, profile: UserProfile, case: Case) -> None:
        """Create/update the RepairRecord when a (new) verdict was delivered during this message."""
        v = case.verdict
        rec = profile.find(case.case_id)
        if not v or not case.verdict_at or (rec and rec.verdict_at == case.verdict_at):
            return
        before = rec.model_copy() if rec else None
        d = case.device
        rec = rec or RepairRecord(id=case.case_id, started_at=case.started_at)
        est = v.get("est_cost_inr")
        rec.item, rec.brand, rec.model = real_item(v.get("item")) or real_item(d.item), d.brand or "", d.model or ""
        rec.fault, rec.tier, rec.verdict_at = v.get("fault_label") or "", v["tier"], case.verdict_at
        rec.weight_kg, rec.est_cost_lo = d.weight_kg, (est[0] if est else None)
        rec.outcome, rec.outcome_at, rec.saved_inr, rec.guide_key = "", 0.0, 0, ""  # a new verdict reopens the repair
        profile.upsert(rec)
        await self._optional("impact.update", self.impact.update(before, rec, new_user=not profile.counted_user))
        profile.counted_user = True
        await self._optional("followups.on_verdict", self.followups.on_verdict(profile, rec))

    @staticmethod
    def _saved_inr(rec: RepairRecord) -> int:
        """What a DIY fix saved: a technician visit minus our estimated cost of parts."""
        visit = get_settings().technician_visit_inr
        return max(visit - rec.est_cost_lo, 0) if rec.est_cost_lo is not None else visit

    async def _set_outcome(self, profile: UserProfile, repair_id: str, outcome: str) -> RepairRecord | None:
        rec = profile.find(repair_id)
        if rec is None:
            return None
        before = rec.model_copy()
        rec.outcome, rec.outcome_at = outcome, time.time()
        rec.saved_inr = self._saved_inr(rec) if outcome == "fixed" and rec.tier in DIY_TIERS else 0
        await self._optional("impact.update", self.impact.update(before, rec))
        if outcome == "still_broken":
            await self._optional("followups.cancel", self.followups.cancel(profile.chat_id, rec.id))  # the new verdict schedules fresh ones
        return rec

    @staticmethod
    def _impact_line(rec: RepairRecord | None) -> str:
        if rec is None or rec.outcome not in ("fixed", "technician"):
            return ""
        bits = ([f"saved about ₹{rec.saved_inr}"] if rec.saved_inr else []) + [
            f"kept about {rec.weight_kg or 1.0:g} kg out of the landfill"]
        return "You just " + " and ".join(bits) + "!"

    async def _set_reminders(self, profile: UserProfile, case: Case, on: bool) -> list[str]:
        profile.followups_opt_out = not on
        lang = Case(chat_id=case.chat_id, language=profile.language or case.language)
        if on:
            msg = "👍 Reminders are back on. I'll check in after your next repair."
        else:
            msg = "Okay, no more reminders. Type *jugaad* anytime if you need me."
            for r in profile.repairs:
                await self._optional("followups.cancel", self.followups.cancel(profile.chat_id, r.id))
        return [await self.localize(msg, lang)]

    async def _followup_reply(
        self, profile: UserProfile, pending: dict, t: str, case: Case, now: float
    ) -> tuple[list[str], Case] | None:
        """Answer "1"/"2" to a follow-up check-in. None = the repair is gone; treat it as a normal message."""
        rec = profile.find(pending.get("repair_id", ""))
        if rec is None:
            return None
        diy = rec.tier in DIY_TIERS
        lang = profile.language or case.language
        lang_case = Case(chat_id=case.chat_id, language=lang)
        if t == "1":
            rec = await self._set_outcome(profile, rec.id, "fixed" if diy else "technician")
            head = "🎉 *Wonderful, glad it's working!*" if diy else "🎉 *Great, glad it's sorted!*"
            msg = f"{head} {self._impact_line(rec)}\nSend a photo anytime something else breaks."
            return [await self.localize(msg, lang_case)], case
        if not diy:  # "not yet": nothing broke, just remind them what to tell the technician
            msg = (f"No problem - when you go, tell them: _{rec.fault or 'what we found'}_.\n"
                   "Type *jugaad* anytime if you need me.")
            return [await self.localize(msg, lang_case)], case
        await self._set_outcome(profile, rec.id, "still_broken")
        msg = "😕 *Sorry to hear that.* What's happening now? Send a photo or video."
        reopened = Case(
            chat_id=case.chat_id, case_id=rec.id, language=lang, reply_in_voice=case.reply_in_voice,
            device=DeviceInfo(item=rec.item, brand=rec.brand or None, model=rec.model or None, weight_kg=rec.weight_kg),
            symptoms=[f"earlier fault: {rec.fault}", "tried the repair - still not working"],
            fault_description=rec.fault, active=True, last_active_at=now,
            verdict_at=rec.verdict_at,  # the next verdict must be strictly newer, or _sync_repair skips it
        )
        reply = await self.localize(msg, reopened)
        reopened.add_turn("user", "[follow-up] it's still broken")
        reopened.add_turn("agent", msg)
        return [reply], reopened

    @staticmethod
    def _number_command(case: Case, t: str) -> str | None:
        """A typed number picks that option of the LAST menu we showed this user (never a guessed one)."""
        if not t.isdigit():
            return None
        menu = choices.from_dict(case.last_choice)
        cmd = menu.command_for(t) if menu else None
        return COMMAND_ALIASES.get(cmd, cmd)

    async def _route(
        self, case: Case, text: str, image: tuple[bytes, str] | None, t: str, cmd: str | None,
        video: tuple[bytes, str] | None = None, profile: UserProfile | None = None, wake: bool = False,
    ) -> list[Reply]:
        """understand (the free shortcuts here, the LLM in graph.converse) -> route -> an action."""
        media = bool(image or video)
        if not media and (t in GREET or wake) and not any(x.role == "user" for x in case.history):
            card = WELCOME
            if profile and any(real_item(r.item) for r in profile.repairs):  # returning user: short version
                card = f"{welcome_back_line(profile)}\n\n{WELCOME_SHORT}"
            case.add_turn("agent", card)
            return [await self.localize(card, case)]
        if cmd is None and not media:  # typed words are the same commands a poll tap sends
            is_diy = _is_diy(case)
            if t in LIVE:
                cmd = "live"
            elif t in GUIDE:
                cmd = "guide"
            elif t in STILL_BROKEN and (case.verdict is not None or case.stage == Stage.GUIDING):
                cmd = "broken"
            elif t in FIXED and case.stage in (Stage.DONE, Stage.GUIDING) and case.verdict:
                cmd = "fixed"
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
            rec = await self._set_outcome(profile, case.case_id, "fixed") if profile else None
            msg = ("🎉 *Wonderful, glad it's fixed!*\n" + (self._impact_line(rec) + "\n" if rec else "")
                   + "Send a photo anytime you have something else to repair.")
            return [await self.localize(msg, case)]
        if cmd == "broken":
            return await self.troubleshoot_next(case, "", profile)
        if media:
            if case.stage == Stage.GUIDING:
                return await self.guide_assist(case, text, image, video, profile)
            return await self.diagnose(case, text, image, video, profile)
        return await self.converse(case, text, t, profile)

    # -------------------------------------------------------------- diagnose
    async def diagnose(
        self, case: Case, text: str, image: tuple[bytes, str] | None, video: tuple[bytes, str] | None = None,
        profile: UserProfile | None = None,
    ) -> list[Reply]:
        memory = _memory_context(profile)
        out, degraded = await self.perceive(
            prompts.diagnose_system(case.device.kb_device),
            prompts.diagnose_prompt(case.summary(), self._history(case), text, bool(image), bool(video), memory),
            image, video,
        )
        merge_diagnosis(case, out)
        case.add_turn("user", text or ("[video]" if video else "[photo]"))

        s = get_settings()
        danger_now = any(HAZARDS[h][0] == Tier.STOP for h in case.hazards if h in HAZARDS)
        confident = case.confidence >= s.diagnosis_confidence_threshold
        out_of_questions = case.questions_asked >= s.max_diagnostic_questions and bool(case.fault_description)
        question = one_question(out.get("next_question"))

        if danger_now or confident or out_of_questions or not question:
            replies = await self.deliver_verdict(case)
            if degraded:
                note = await self.photo_note(case, video)
                replies.insert(0, f"{note} " + await self.localize("here's what I can tell from what you've described.", case))
            return replies

        case.questions_asked += 1  # only an informative answer gets here: "hello" never reaches diagnose
        case.stage = Stage.DIAGNOSING
        if degraded:
            question = await self.with_photo_note(case, question, video)
        case.add_turn("agent", question)
        replies: list[Reply] = [question]
        if out.get("wants_live_video"):
            replies.append(await self.live_link_message(case))
        return replies

    async def deliver_verdict(self, case: Case, note: str = "") -> list[Reply]:
        """triage -> card. The card (and the PDF) go out only when the verdict signature changes; the same
        tier + the same fault again gets a one-line "that fits what I found" instead."""
        v = run_triage(case)
        if note:
            v.reasons = v.reasons[:1] + [note] + v.reasons[1:]
        sig = verdict_signature(v, case)
        unchanged = bool(case.verdict_at) and same_verdict(sig, case.verdict_signature)
        case.verdict = v.to_dict()
        case.stage = Stage.DONE if v.tier == Tier.STOP else Stage.VERDICT
        if unchanged:
            msg = f"That fits what I found: _{v.fault_label}_."
            if v.tier == Tier.STOP:
                msg += " Please keep it switched off until a professional checks it."
            elif v.is_diy:
                msg += " Say *start* when you want the steps, or *pdf* for the guide."
            case.add_turn("agent", msg)
            return [await self.localize(msg, case)]
        case.verdict_at = max(time.time(), case.verdict_at + 1e-3)  # strictly newer: it marks "a new verdict happened"
        case.verdict_signature = sig
        send_pdf = v.is_diy and get_settings().guide_enabled and not same_verdict(sig, case.guide_signature)
        if send_pdf:  # a PDF is built once per verdict signature; only an explicit "pdf" rebuilds it
            case.guide_status, case.guide_key, case.guide_signature = "", None, sig
            self._guide_wanted.add(case.chat_id)
        card = format_verdict(v, case, pdf=send_pdf)
        case.add_turn("agent", card)
        replies: list[Reply] = [await self.localize(card, case)]
        if v.tier != Tier.STOP:
            replies.append(await self.localize_choice(choices.verdict_choice(v.is_diy), case))
        return replies

    # ---------------------------------------------------------------- guide
    async def start_guiding(self, case: Case) -> list[str]:
        if not case.steps:  # steps may already exist from the PDF guide or the live call
            case.steps = await self.plan_steps(case)
        case.step_idx = 0
        case.stage = Stage.GUIDING
        intro = (
            f"🛠️ *Let's fix it - {len(case.steps)} steps.*\n"
            "Tap *Done* (or type *done*) after each step. Not sure? Send a photo."
        )
        return [await self.localize(intro, case), *await self._step_replies(case)]

    async def _step_replies(self, case: Case) -> list[Reply]:
        return [self._step_message(case), await self.localize_choice(choices.step_choice(), case)]

    async def plan_steps(self, case: Case) -> list[str]:
        fault = get_fault(case.device.kb_device, case.kb_fault)
        if fault and fault.steps and case.language.startswith("en"):
            return list(fault.steps)
        v = case.verdict or {}
        passages = await self._optional("rag.retrieve", rag.retrieve(rag.query_for(case)), [])  # [] when no Knowledge Base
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
            msg = "🎉 *All steps done!* Test it carefully."
            return [await self.localize(msg, case), await self.localize_choice(choices.done_choice(), case)]
        return await self._step_replies(case)

    async def guide_assist(
        self, case: Case, text: str, image: tuple[bytes, str] | None, video: tuple[bytes, str] | None = None,
        profile: UserProfile | None = None,
    ) -> list[str]:
        memory = _memory_context(profile)
        out, degraded = await self.perceive(
            prompts.GUIDE_SYSTEM,
            (f"What you remember about this user: {memory}\n\n" if memory else "")
            + f"Case:\n{case.summary()}\n\nCurrent step: {self._step_message(case)}\n\n"
            f"User says{' (video attached)' if video else ' (photo attached)' if image else ''}: {text or '(no text)'}",
            image, video,
        )
        case.add_turn("user", text or ("[video]" if video else "[photo]"))
        new_hazards = [h for h in out.get("hazards", []) if h in HAZARDS and h not in case.hazards]
        if new_hazards:  # something dangerous appeared mid-repair -> re-triage
            case.hazards += new_hazards
            v = run_triage(case)
            if not v.is_diy:
                case.stage = Stage.VERDICT
                case.verdict = v.to_dict()
                case.verdict_at = max(time.time(), case.verdict_at + 1e-3)
                case.verdict_signature = verdict_signature(v, case)
                replies = [await self.localize("✋ *Pause the repair* - I spotted something important.\n\n" + format_verdict(v, case), case)]
                if v.tier != Tier.STOP:
                    replies.append(await self.localize_choice(choices.verdict_choice(False), case))
                return replies
        reply = out.get("reply") or "👍"
        if degraded:
            reply = await self.with_photo_note(case, reply, video)
        replies = [reply]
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
        case.guide_status, case.guide_signature = "", case.verdict_signature  # an explicit ask: rebuild it
        self._guide_wanted.add(case.chat_id)
        return [await self.localize("📄 Making your illustrated repair guide - about a minute...", case)]

    @staticmethod
    async def _optional(what: str, coro, default=None):
        """Optional work (memory, RAG, warranty, impact, follow-ups) must never fail the reply."""
        try:
            return await coro
        except Exception as e:
            log.exception("optional step %s failed", what)
            diagnostics.record(f"brain:{what}", e)
            return default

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
                profile = await self.store.get_profile(chat_id)
                if (rec := profile.find(case.case_id)) and case.guide_key:
                    rec.guide_key = case.guide_key
                    await self.store.save_profile(profile)
        except Exception as e:
            log.exception("guide build failed for %s", chat_id)
            diagnostics.record("guide:build", e)
            async with self.lock(chat_id):
                case = await self.store.get_case(chat_id)
                if case.guide_status == "building":
                    case.guide_status = "failed"
                    await self.store.save_case(case)
            await self.notify(chat_id, await self.localize(APOLOGY, case))
            await self.notify(chat_id, await self.localize_choice(APOLOGY_CHOICE, case))
            await self.sessions.touch(chat_id)
            return

        try:
            if not g.pdf:
                await self.notify(chat_id, await self._steps_text(g.steps, case))
            elif self.send_file is not None:
                await self._send_pdf(case, g.pdf, g.filename, g.caption, g.steps)
        finally:
            await self.sessions.touch(chat_id)  # delivering the guide counts as activity (never revives an ended session)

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
        slug = re.sub(r"[^a-z0-9]+", "-", (real_item(case.device.item) or "repair").lower()).strip("-") or "repair"
        await self._send_pdf(case, data, f"jugaad-fixer-{slug}.pdf", await self.localize("📄 Your repair guide", case))

    async def _steps_text(self, steps: list[str], case: Case) -> str:
        head = await self.localize(f"📋 *Repair steps for your {item_or(case.device.item)}*", case)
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
        key = f"jf:l10n:{case.language}:{hashlib.sha1(text.encode()).hexdigest()}"  # fixed messages: save free-tier quota
        if cached := await self.sessions.cache_get(key):
            return cached
        try:
            out = (await llm.generate_text(prompts.LOCALIZE_SYSTEM, f"Target language: {case.language}\n\n{text}")).strip()
            if out:
                await self.sessions.cache_set(key, out, L10N_TTL_S)
            return out or text
        except Exception as e:
            log.warning("localize failed: %s", e)
            return text

    async def localize_choice(self, choice: Choice, case: Case) -> Choice:
        """Translate a menu in ONE cached call (question, then one option per line)."""
        if case.language.startswith("en"):
            return choice
        parts = [choice.question] + [o.label for o in choice.options]
        lines = (await self.localize("\n".join(parts), case)).split("\n")
        if len(lines) != len(parts):
            return choice
        return Choice(lines[0].strip().strip("*"), [Option(ln.strip(), o.command) for ln, o in zip(lines[1:], choice.options)])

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
        info = await self._optional("warranty.lookup", warranty.lookup(case))
        if not info:
            return
        async with self.lock(chat_id):
            case = await self.store.get_case(chat_id)
            case.warranty_info = info
            await self.store.save_case(case)
        msg = f"🧾 *Warranty & service info for your {case.device.brand} {real_item(case.device.item)}*\n{info}"
        await self.notify(chat_id, await self.localize(msg, case))


# ----------------------------------------------------------------- helpers
def _memory_context(profile: UserProfile | None) -> str:
    """The "what I remember about this user" prompt line; empty on any failure."""
    if not profile:
        return ""
    try:
        return profile_context(profile)
    except Exception as e:
        log.exception("profile_context failed")
        diagnostics.record("brain:profile_context", e)
        return ""


def _video_kw(video: tuple[bytes, str] | None) -> dict:
    """Only pass video= when there is one, so 3-arg llm.generate_json stand-ins keep working."""
    return {"video": video} if video else {}


def _norm(text: str | None) -> str:
    return (text or "").strip().lower().rstrip("!.")


def _wake(text: str | None) -> tuple[bool, str]:
    """(is the wake word, the problem that follows it - original casing, "" when none)."""
    m = WAKE_RE.match((text or "").strip().rstrip("!."))
    if not m:
        return False, ""
    return True, (m.group("rest") or "").strip()


def _followup_open(pending: dict | None, now: float) -> bool:
    """A follow-up we sent is still waiting for its 1/2/3 answer."""
    return bool(pending) and now - pending.get("sent_at", 0) < FOLLOWUP_REPLY_TTL_S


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
    if (w := _num(out.get("approx_weight_kg"))) and 0 < w < 2000:
        d.weight_kg = w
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


def format_verdict(v: Verdict, case: Case, pdf: bool | None = None) -> str:
    """Compact WhatsApp verdict card. The quick replies are a separate trailing Choice (choices.verdict_choice).

    `pdf`: whether a PDF is on its way with this card (default: whenever the guide is enabled and the fix is DIY)."""
    lines = [HEAD[v.tier], f"_{item_or(v.item, 'your item')}_ · Risk {v.risk_score}/10", "", f"*Problem:* {v.fault_label}"]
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
    if v.is_diy:
        if get_settings().guide_enabled if pdf is None else pdf:
            lines += ["", "📄 Sending you an illustrated repair guide (PDF)..."]
    elif v.tier == Tier.STOP:
        lines += ["", "Switch it off at the wall/MCB, keep people away, and don't use it until a professional checks it."]
    else:
        lines += ["", f"Tell the technician: _{v.fault_label}_"]
    return "\n".join(lines)
