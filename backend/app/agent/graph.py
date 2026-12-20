"""The conversation graph: how one inbound message becomes replies. Explicit stages, no framework.

    WhatsApp / poll tap / dev chat
              |
        [ gate ]        brain.accepts + handle_message: wake word, session, follow-up answers, STOP, reminders
              |
        [ understand ]  commands, numbers and keywords first (free); else ONE LLM call:
              |           intent, a natural reply, new symptoms/hazards, is_informative
        [ route ]       by stage x intent  (see ConversationGraph.route)
              |
     +--------+---------+------------+-----------------+
     |        |         |            |                 |
 [diagnose] [converse] [guide]  [troubleshoot_next]  [triage]
 ask ONE    answer in  step-by-  next hypothesis,    verdict card + PDF, sent only
 question   chat only  step      one question; after when the verdict signature changes
                                 2 failed rounds ->
                                 re-triage
     +--------+---------+------------+-----------------+
              |
        [ respond ]     localise, remember the last menu (Choice) so "2" means its option 2, save, spawn the PDF

Media turns skip `understand` (a photo is always new information) and go to diagnose / guide-assist.
Nothing here ever forces a verdict because the user said "hello": only answers with information count
toward `max_diagnostic_questions`.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field

from app.agent import prompts
from app.agent.case import Case, Hypothesis, Stage
from app.agent.choices import Reply
from app.agent.triage import ACCESS, HAZARDS, Tier, Verdict
from app.ai import llm
from app.config import get_settings

log = logging.getLogger(__name__)

# ----------------------------------------------------------------- vocabulary (typed words == poll commands)
RESET = {"reset", "new", "restart", "naya", "new problem", "/new", "/reset"}
LIVE = {"video", "call", "live", "video call", "vc", "/video", "/call"}
START = {"start", "shuru", "haan", "yes", "ok", "okay", "chalo", "go", "start karo"}
NEXT = {"next", "done", "ho gaya", "hogaya", "ho gya", "aage", "agla", "✅", "👍", "kar diya", "kiya"}
GUIDE = {"guide", "pdf", "/guide", "/pdf", "guide bhejo", "pdf bhejo", "send guide", "send pdf"}
GREET = {"hi", "hii", "hello", "hey", "hola", "namaste", "namaskar", "vanakkam", "start", "help", "/help", "/start", "hi jugaad"}
# What a menu option's command means inside _route (typed "video" and a tap on "Video call" are the same thing).
COMMAND_ALIASES = {"video": "live", "pdf": "guide", "still broken": "broken"}
STILL_BROKEN = {"still broken", "still not working", "broken", "not fixed", "didn't work", "didnt work"}
FIXED = {"fixed", "it's fixed", "its fixed", "it works", "working now"}
# Mid-diagnosis messages this long are treated as answers without the extra "understand" LLM call;
# short ones ("Hello", "Listen to me", "Yes I did") still get it.
LONG_ANSWER_WORDS = 6
YES_NO = {"yes", "no", "yeah", "yep", "nope", "haan", "han", "ha", "nahi", "nahin", "nahi ji", "ya", "y", "n"}

# "I tried it and it still fails": checked without an LLM call so a retry costs no extra quota.
STILL_RE = re.compile(
    r"\bstill\s+(?:not|broken|same|dead|faulty|no\b|doesn'?t|isn'?t|won'?t|nothing)|"
    r"\b(?:didn'?t|did\s+not|doesn'?t|does\s+not)\s+(?:work|help|fix)|\bnot\s+(?:fixed|working\s+yet)|"
    r"\bsame\s+problem|\babhi\s+bhi\b|\bab\s+bhi\b|\bnahi\s+(?:chala|hua|chal)|\bfix\s+nahi",
    re.I,
)

MAX_FIX_ROUNDS = 2          # after this many "still not working" answers: re-triage instead of another home fix
PLACEHOLDER_ITEMS = {"", "unknown", "item", "?", "none", "n/a", "na", "null", "unknown item", "your item"}
INTENTS = prompts.CONVO_INTENTS

_STOP_WORDS = {"the", "a", "an", "of", "is", "in", "to", "and", "or", "your", "not", "with", "it", "on", "for", "at", "by"}
_PHOTO_ASK = re.compile(
    r"\b(?:send|share|upload|take|click|show|attach|bhej\w*|dikha\w*)\b[^.?!]*\b(?:photo|pic|picture|image|video|snap|selfie)\b", re.I)


# ----------------------------------------------------------------- pure helpers
def real_item(item: str | None) -> str:
    """The item name, or "" when it is empty / a placeholder like "unknown" (never show those to a user)."""
    s = (item or "").strip()
    return "" if s.lower() in PLACEHOLDER_ITEMS else s


def item_or(item: str | None, default: str = "item") -> str:
    return real_item(item) or default


def lower_first(s: str) -> str:
    """"Can you..." -> "can you..." (but keep "USB", "LED" and "I")."""
    return s[:1].lower() + s[1:] if len(s) > 1 and s[0].isupper() and s[1].islower() and s[:2] != "I " else s


def norm_fault(label: str | None) -> str:
    toks = [w for w in re.findall(r"[a-z0-9]+", (label or "").lower()) if w not in _STOP_WORDS]
    return " ".join(toks)


def verdict_signature(v: Verdict, case: Case) -> str:
    """tier | playbook fault | normalised fault label: what makes a verdict "materially different"."""
    return f"{v.tier.value}|{case.kb_fault or ''}|{norm_fault(v.fault_label)}"


def same_verdict(a: str, b: str) -> bool:
    """Same tier AND essentially the same fault (same playbook fault, or labels that overlap >= 75%)."""
    if not a or not b:
        return False
    ta, ka, na = (a.split("|", 2) + ["", ""])[:3]
    tb, kb, nb = (b.split("|", 2) + ["", ""])[:3]
    if ta != tb:
        return False
    if ka and ka == kb:
        return True
    wa, wb = set(na.split()), set(nb.split())
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= 0.75


def one_question(q: str | None) -> str:
    """Safety net for "ONE question or ONE photo request per message": keep only the first ask."""
    q = (q or "").strip()
    if not q:
        return q
    sentences = re.split(r"(?<=[.?!])\s+", q)
    asks = [i for i, s in enumerate(sentences) if "?" in s or _PHOTO_ASK.search(s)]
    if len(asks) < 2:
        return q
    return " ".join(sentences[: asks[0] + 1]).strip()


def pending_question(case: Case) -> str:
    """The question we asked last and the user has not answered (only while diagnosing)."""
    if case.stage != Stage.DIAGNOSING or not case.history or case.history[-1].role != "agent":
        return ""
    last = case.history[-1].text.strip()
    return last if "?" in last or _PHOTO_ASK.search(last) else ""


def where_we_were(case: Case) -> str:
    """One line on where the repair stood, for a resume."""
    if case.stage == Stage.GUIDING and case.steps:
        return f"We're on step {case.step_idx + 1}/{len(case.steps)}."
    if case.stage == Stage.VERDICT and case.verdict:
        return f"We'd found: _{case.verdict.get('fault_label')}_."
    top = case.top_hypothesis()
    focus = case.fault_description or (top.fault_key if top else "")
    bits = []
    if focus:
        bits.append(f"We were checking _{lower_first(focus)}_.")
    if q := pending_question(case):
        bits.append(f"I'd asked: {q}")
    return " ".join(bits)


def resumable(case: Case, now: float, resume_hours: float) -> bool:
    """Worth resuming on a wake word: unfinished, the user said something, recent, and a real item or hypothesis."""
    return (
        case.stage != Stage.DONE
        and any(t.role == "user" for t in case.history)
        and bool(case.last_active_at) and now - case.last_active_at <= resume_hours * 3600
        and bool(real_item(case.device.item) or case.hypotheses)
    )


@dataclass
class Understanding:
    intent: str = "new_info"
    reply: str = ""
    new_symptoms: list[str] = field(default_factory=list)
    hazards: list[str] = field(default_factory=list)
    is_informative: bool = True


def parse_understanding(out: dict) -> Understanding:
    informative = bool(out.get("is_informative", True))
    intent = out.get("intent")
    if intent not in INTENTS:
        intent = "new_info" if informative else "smalltalk"
    syms = [str(x) for x in (out.get("new_symptoms") or []) if x]
    return Understanding(intent, str(out.get("reply") or "").strip(), syms,
                         [h for h in (out.get("hazards") or []) if h in HAZARDS], informative)


# ----------------------------------------------------------------- the graph (mixed into brain.Agent)
class ConversationGraph:
    """understand -> route -> {diagnose | converse | guide | troubleshoot_next | triage}.

    A mixin: it uses the Agent's store, sessions, localize(), diagnose(), deliver_verdict(), start_guiding(),
    guide_command(), guide_assist(), live_link_message() and _set_outcome().
    """

    # -------------------------------------------------------------- understand
    def _needs_understanding(self, case: Case, t: str) -> bool:
        if not any(x.role == "user" for x in case.history):
            return False                       # the very first message is always a problem description
        if case.stage == Stage.DIAGNOSING and (t.isdigit() or t in YES_NO):
            return False                       # a bare number / yes / no is an answer: skip the extra LLM call
        if case.stage == Stage.DIAGNOSING and len(t.split()) >= LONG_ANSWER_WORDS:
            return False                       # a real sentence mid-diagnosis is information: save a free-tier call
        return True

    async def understand(self, case: Case, text: str, profile=None) -> Understanding:
        from app.agent.brain import _memory_context  # lazy: brain imports this module

        if get_settings().strands_enabled:  # optional AWS Strands tool-calling agent; None = use the JSON call below
            from app.agent import strands_agent  # lazy: Strands is never imported when disabled

            if u := await strands_agent.understand(case, text, profile, self._history(case), pending_question(case)):
                return u
        out = await llm.generate_json(
            prompts.UNDERSTAND_SYSTEM,
            prompts.understand_prompt(case.summary(), self._history(case), case.stage.value, pending_question(case), text,
                                      _memory_context(profile)),
        )
        return parse_understanding(out)

    async def converse(self, case: Case, text: str, t: str, profile=None) -> list[Reply]:
        """A free-text message (no command, no media)."""
        if case.stage == Stage.GUIDING:
            if STILL_RE.search(text):
                return await self.troubleshoot_next(case, text, profile)
            return await self.guide_assist(case, text, None, None, profile)
        if STILL_RE.search(text) and (case.stage in (Stage.VERDICT, Stage.DONE) or case.tried_fixes):
            return await self.troubleshoot_next(case, text, profile)  # (mid-troubleshooting too: the next check failed as well)
        if not self._needs_understanding(case, t):
            return await self.diagnose(case, text, None, None, profile)
        return await self.route(case, await self.understand(case, text, profile), text, profile)

    # -------------------------------------------------------------- route
    async def route(self, case: Case, u: Understanding, text: str, profile=None) -> list[Reply]:
        """stage x intent -> action.

        DIAGNOSING: informative new_info/question/still_broken -> diagnose; everything else -> chat reply (no
                    questions_asked, no verdict). VERDICT/DONE: question/smalltalk -> reply only; want_steps ->
                    start_guiding; want_pdf -> resend; new_info -> re-diagnose (deduped); still_broken ->
                    troubleshoot_next. Any stage: want_video -> live link, new_problem -> fresh case, end -> farewell.
        """
        stage = case.stage
        new_hazards = [h for h in u.hazards if h not in case.hazards]
        if new_hazards:  # always re-triaged; a STOP still overrides everything
            case.hazards += new_hazards
            case.symptoms = list(dict.fromkeys(case.symptoms + u.new_symptoms))[-15:]
            if stage in (Stage.VERDICT, Stage.DONE):
                case.add_turn("user", text)
                return await self.deliver_verdict(case)
            return await self.diagnose(case, text, None, None, profile)

        intent = u.intent
        if intent == "end":
            await self.sessions.end(case.chat_id, "stop")
            return [await self.localize(self._farewell(case), case)]
        if intent == "new_problem":
            self._reset_in_place(case)
            return await self.diagnose(case, text, None, None, profile)
        if intent == "want_video":
            return [await self.live_link_message(case)]

        if stage == Stage.DIAGNOSING:
            if intent == "still_broken" and case.tried_fixes:
                return await self.troubleshoot_next(case, text, profile)
            if u.is_informative and intent in ("new_info", "question", "still_broken"):
                return await self.diagnose(case, text, None, None, profile)
            return await self.chat_reply(case, text, u)

        # VERDICT / DONE
        if intent == "want_pdf":
            return await self.guide_command(case)
        if intent == "want_steps" and case.verdict and case.verdict.get("tier") in ("diy", "diy_careful"):
            return await self.start_guiding(case)
        if intent == "still_broken":
            return await self.troubleshoot_next(case, text, profile)
        if intent == "new_info" and u.is_informative:
            return await self.diagnose(case, text, None, None, profile)
        return await self.chat_reply(case, text, u)

    async def chat_reply(self, case: Case, text: str, u: Understanding) -> list[Reply]:
        """Just talk: the understand reply. No card, no PDF, no question counted, the stage is unchanged."""
        if u.is_informative and u.new_symptoms:
            case.symptoms = list(dict.fromkeys(case.symptoms + u.new_symptoms))[-15:]
        reply = u.reply
        if not reply:
            q = pending_question(case)
            reply = f"I'm here 🙂 {q}" if q else "I'm here 🙂 Tell me more about the problem, or send a photo."
        reply = one_question(reply) if case.stage == Stage.DIAGNOSING else reply
        case.add_turn("user", text)
        case.add_turn("agent", reply)
        return [reply]

    def _reset_in_place(self, case: Case) -> None:
        fresh = Case(chat_id=case.chat_id, language=case.language, reply_in_voice=case.reply_in_voice)
        for name in type(case).model_fields:
            setattr(case, name, getattr(fresh, name))
        case.active, case.last_active_at = True, time.time()

    # -------------------------------------------------------------- troubleshoot_next
    async def troubleshoot_next(self, case: Case, text: str = "", profile=None) -> list[Reply]:
        """The fix did not work: mark this hypothesis tried, move to the next-most-likely one, ask ONE thing.

        After MAX_FIX_ROUNDS failed rounds, or when what is left needs the casing opened, re-triage instead:
        that usually ends in an expert / warranty verdict, with the reasons.
        """
        from app.agent.brain import _memory_context  # lazy: brain imports this module

        if profile:
            await self._set_outcome(profile, case.case_id, "still_broken")
        top = case.top_hypothesis()
        current = (case.fault_description or (top.fault_key if top else "")).strip()
        if current and current.lower() not in {x.lower() for x in case.tried_fixes}:
            case.tried_fixes = (case.tried_fixes + [current])[-10:]
        case.fix_rounds += 1
        if case.guide_status == "building":  # the PDF being built is for a fix that failed: drop it, rebuild if needed
            case.guide_status, case.guide_signature = "", ""

        out = await llm.generate_json(
            prompts.TROUBLESHOOT_SYSTEM,
            prompts.troubleshoot_prompt(case.summary(), self._history(case), case.tried_fixes, text, case.fix_rounds,
                                        _memory_context(profile)),
        )
        case.add_turn("user", text or "[still not working]")
        note = f"tried '{current}' - still not working" if current else "the first fix did not work"
        case.symptoms = list(dict.fromkeys(case.symptoms + [str(s) for s in out.get("new_symptoms") or [] if s] + [note]))[-15:]
        case.hazards = list(dict.fromkeys(case.hazards + [h for h in out.get("hazards") or [] if h in HAZARDS]))
        danger = any(HAZARDS[h][0] == Tier.STOP for h in case.hazards)
        hyp = str(out.get("next_hypothesis") or "").strip()
        needs_opening = bool(out.get("needs_opening"))

        if case.fix_rounds >= MAX_FIX_ROUNDS or needs_opening or danger:
            bg = out.get("best_guess") or {}
            attrs = dict(case.fault_attrs)
            attrs.update({k: bg[k] for k in ("access", "skill", "energy_sources", "special_tools", "safety_critical", "part_needed") if k in bg})
            if ACCESS.get(attrs.get("access"), -1) < ACCESS["open_casing"]:
                attrs["access"] = "open_casing"  # what is left means opening it up
            case.fault_attrs, case.kb_fault = attrs, None
            case.fault_description = str(bg.get("fault_description") or hyp or f"{current} (home fixes did not work)")
            why = f"Home checks didn't solve it ({'; '.join(case.tried_fixes)}), so what's left means opening it up."
            return await self.deliver_verdict(case, note=why)

        if hyp:
            others = [h for h in case.hypotheses if h.fault_key.lower() != hyp.lower() and h.fault_key not in case.tried_fixes]
            case.hypotheses = [Hypothesis(fault_key=hyp, probability=0.5)] + others[:3]
            case.fault_description, case.kb_fault = hyp, None
        case.stage = Stage.DIAGNOSING
        case.verdict, case.steps, case.step_idx = None, [], 0
        case.confidence, case.questions_asked = 0.0, 0  # a fresh round of questions for the new hypothesis
        reply = one_question(str(out.get("reply") or "").strip()) or (
            "😕 Sorry it's still not working. Let's try another angle - what exactly happens now?")
        case.add_turn("agent", reply)
        return [reply]

    # -------------------------------------------------------------- vision fallback
    async def perceive(self, system: str, prompt: str, image, video=None) -> tuple[dict, bool]:
        """llm.generate_json with the photo/video; if every vision provider fails, retry on the text alone.

        Returns (result, degraded). Only raises when the text-only retry also fails (-> the "overloaded" message).
        """
        kw = {"video": video} if video else {}
        try:
            return await llm.generate_json(system, prompt, [image] if image else None, **kw), False
        except llm.AllProvidersFailed:
            if not (image or video):
                raise
            log.warning("vision providers failed; retrying the turn on text only")
            note = "\n\n(the user sent a photo you could not see; ask them to describe it or try again)"
            return await llm.generate_json(system, prompt + note), True

    async def photo_note(self, case: Case, video=None) -> str:
        what = "video" if video else "photo"
        return await self.localize(f"📷 I couldn't open that {what} just now, but", case)

    async def with_photo_note(self, case: Case, text: str, video=None) -> str:
        """"📷 I couldn't open that photo just now, but can you describe ...?" """
        note = await self.photo_note(case, video)
        return f"{note} {lower_first(text) if case.language.startswith('en') else text}"
