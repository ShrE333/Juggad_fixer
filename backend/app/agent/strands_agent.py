"""AWS Strands Agents version of `graph.understand`: a tool-calling agent that decides WHAT the user wants.

Used only when settings.strands_enabled. It returns the same `Understanding` the JSON path returns, or None on
ANY problem (no provider, timeout, error, empty reply) so `graph.understand` falls back to the JSON LLM call.

The agent never decides safety and never performs side effects. Its action tools only RECORD the chosen intent
(and symptoms / hazards); the graph then executes the action through its existing code paths (diagnose ->
triage, start_guiding, PDF, live link ...). The verdict always comes from triage.py.

`strands` is imported lazily, so a deployment with strands_enabled=False never loads it.
NB: no `from __future__ import annotations` here - Strands reads the tools' type hints at runtime.
"""

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field

from app import diagnostics
from app.agent import prompts
from app.agent.case import Case
from app.agent.graph import Understanding
from app.agent.triage import HAZARDS
from app.ai import gemini, llm
from app.config import get_settings

log = logging.getLogger(__name__)

PROVIDERS = ("groq", "gemini")      # the only ladder entries that can call tools (Gemma can't)
GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
WARN_EVERY_S = 60.0
LIMIT_MSG = "limit reached - answer the user now"
ACTIONS = {"report_new_info": "new_info", "user_still_broken": "still_broken", "give_steps": "want_steps",
           "send_pdf": "want_pdf", "video_call": "want_video", "new_problem": "new_problem", "end_session": "end"}

# Words that always mean a hazard, whatever the agent said (the deterministic net, like triage's vocabulary).
HAZARD_WORDS: dict[str, re.Pattern] = {k: re.compile(p, re.I) for k, p in {
    "smoke_or_fire": r"\b(?:smoke|smoking|fire|flames?|dhuan|dhuaan|aag)\b",
    "sparks": r"\b(?:sparks?|sparking|sparked|chingari)\b",
    "electric_shock": r"\b(?:shock(?:ed|s)?|electrocut\w*|current\s+(?:lag|maar)\w*)\b",
    "exposed_live_wire": r"\b(?:bare|exposed|open|naked)\s+(?:live\s+)?wires?\b",
    "gas_smell": r"\bgas\s+(?:smell|leak\w*)|\bsmell\w*\s+(?:of\s+)?gas\b|\bgas\s+ki\s+(?:smell|badbu)",
    "swollen_battery": r"\b(?:swollen|swelling|bulging|puffed)\s+(?:\w+\s+)?batter\w+|\bbatter\w+\s+(?:is\s+)?(?:swollen|bulging|puffed)",
    "burning_smell": r"\b(?:burning|burnt|burned)\s+(?:smell|odou?r)|\bsmells?\s+(?:like\s+)?(?:burnt|burning)|\bjalne\s+ki\s+smell",
}.items()}


# ----------------------------------------------------------------- once-a-minute warnings + status
_last_warn = 0.0
_state: dict = {"last_error": "", "last_error_at": 0.0, "last_served_by": ""}


def _warn(msg: str, *args) -> None:
    global _last_warn
    if time.monotonic() - _last_warn >= WARN_EVERY_S:
        _last_warn = time.monotonic()
        log.warning(msg, *args)


def _fail(where: str, e: BaseException) -> None:
    _state["last_error"] = diagnostics.scrub(f"{where}: {type(e).__name__}: {e}")[:300]
    _state["last_error_at"] = time.time()
    diagnostics.record(f"strands:{where}", e)


def status() -> dict:
    """For /api/diag."""
    s = get_settings()
    return {"enabled": s.strands_enabled, "ladder": _ladder_names(),
            "providers_usable": usable_providers(), "providers_ready": ready_providers(),
            "last_error": _state["last_error"], "last_served_by": _state["last_served_by"]}


# ----------------------------------------------------------------- provider ladder
def _ladder_names() -> list[str]:
    out: list[str] = []
    for n in (get_settings().strands_ladder or "").split(","):
        n = n.strip().lower()
        if n in PROVIDERS and n not in out:
            out.append(n)
        elif n and n not in PROVIDERS:
            _warn("strands_ladder entry %r ignored (only %s can call tools)", n, ", ".join(PROVIDERS))
    return out


def usable_providers() -> list[str]:
    """Configured ladder entries (cooldowns aside)."""
    s = get_settings()
    have = {"groq": bool(s.groq_api_key and s.groq_model.strip() and not llm.groq.model_disabled(s.groq_model.strip())),
            "gemini": bool(s.gemini_api_key and s.gemini_model.strip())}
    return [n for n in _ladder_names() if have[n]]


def _cooling(name: str) -> float:
    if name == "gemini":
        return gemini.model_cooling(get_settings().gemini_model.strip())
    return llm.cooling(name)


def ready_providers() -> list[str]:
    return [n for n in usable_providers() if _cooling(n) <= 0]


def _note_failure(name: str, e: BaseException) -> None:
    """Start the shared cooldown (so the JSON ladder and the next turn skip it too)."""
    if name == "gemini":
        gemini.note_failure(get_settings().gemini_model.strip(), e)
    else:
        llm.note_failure(name, e)
        if llm.cooling(name) <= 0 and (cd := llm.cooldown_for(e)):   # e.g. OUR timeout, which groq.py doesn't see
            llm._cooldowns[name] = (time.monotonic() + cd[0], f"{type(e).__name__}: {cd[1]}")


def _build_model(name: str):
    """A Strands OpenAIModel pointed at Groq or at Gemini's OpenAI-compatible endpoint."""
    from strands.models.openai import OpenAIModel

    s = get_settings()
    params = {"temperature": 0.3, "max_tokens": 400}
    if name == "groq":
        return OpenAIModel(client_args={"api_key": s.groq_api_key, "base_url": s.groq_base_url},
                           model_id=s.groq_model.strip(), params=params)
    return OpenAIModel(client_args={"api_key": s.gemini_api_key, "base_url": GEMINI_OPENAI_URL},
                       model_id=s.gemini_model.strip(), params=params)


# ----------------------------------------------------------------- per-turn context + tools
@dataclass
class TurnContext:
    case: Case
    text: str
    max_calls: int
    calls: int = 0
    intent: str = ""
    symptoms: list[str] = field(default_factory=list)
    hazards: list[str] = field(default_factory=list)
    informative: bool = False
    tool_log: list[str] = field(default_factory=list)

    def gate(self, name: str, action: bool = False) -> str | None:
        """A refusal message when the tool may not run, else None (and the call is counted)."""
        self.calls += 1
        self.tool_log.append(name)
        if self.calls > self.max_calls:
            return LIMIT_MSG
        if action and self.intent:
            return f"already chosen ({self.intent}) - answer the user now"
        return None

    def act(self, intent: str, ok: str) -> str:
        self.intent = intent
        return ok


def vocab_hazards(items) -> list[str]:
    return [h for h in dict.fromkeys(str(x).strip() for x in (items or [])) if h in HAZARDS]


def scan_hazards(text: str) -> list[str]:
    """Keyword safety net over the user's own words."""
    return [k for k, rx in HAZARD_WORDS.items() if rx.search(text or "")]


def make_tools(ctx: TurnContext) -> list:
    from strands import tool

    @tool
    def get_case() -> str:
        """Get the repair case so far as JSON: item, symptoms, hazards, verdict, steps, stage."""
        if (r := ctx.gate("get_case")):
            return r
        c = ctx.case
        return json.dumps({"stage": c.stage.value, "summary": c.summary(), "verdict": c.verdict,
                           "step": c.step_idx + 1 if c.steps else None, "steps": len(c.steps)})

    @tool
    async def lookup_manuals(query: str) -> str:
        """Search repair manuals and guides. Returns titles and short snippets.

        Args:
            query: item, brand and fault, e.g. "Philips steam iron no steam"
        """
        if (r := ctx.gate("lookup_manuals")):
            return r
        from app.knowledge import rag

        try:
            found = await rag.retrieve(query, 3)
        except Exception as e:
            diagnostics.record("strands:lookup_manuals", e)
            return "no manuals available"
        return "\n".join(f"- {p.title}: {p.text[:300]}" for p in found) or "nothing found"

    @tool
    def check_step(n: int) -> str:
        """Get the text of repair step number n (1-based) of the current guide.

        Args:
            n: step number, starting at 1
        """
        if (r := ctx.gate("check_step")):
            return r
        steps = ctx.case.steps
        return steps[n - 1] if 1 <= n <= len(steps) else f"no step {n} (there are {len(steps)} steps)"

    @tool
    def mark_informative() -> str:
        """Call when the user's message tells us something new about the fault, but no action tool fits."""
        if (r := ctx.gate("mark_informative")):
            return r
        ctx.informative = True
        return "noted"

    @tool
    def report_new_info(symptoms: list[str], hazards: list[str]) -> str:
        """The user answered our question or reported new facts about the fault.

        Args:
            symptoms: short symptom phrases newly reported in this message
            hazards: only dangers the user reported or showed; from: smoke_or_fire, sparks, electric_shock, exposed_live_wire, gas_smell, swollen_battery, liquid_ingress, refrigerant_leak, burnt_pcb, burning_smell, structural_crack, cracked_glass, sharp_edges, mould_or_pests
        """
        if (r := ctx.gate("report_new_info", True)):
            return r
        ctx.symptoms += [str(x) for x in (symptoms or []) if x]
        ctx.hazards += vocab_hazards(hazards)
        ctx.informative = True
        return ctx.act("new_info", "recorded - now answer in 1-3 short lines")

    @tool
    def user_still_broken() -> str:
        """The user tried a fix and it still does not work."""
        if (r := ctx.gate("user_still_broken", True)):
            return r
        ctx.informative = True
        return ctx.act("still_broken", "recorded - acknowledge briefly")

    @tool
    def give_steps() -> str:
        """The user wants the step-by-step repair to start."""
        if (r := ctx.gate("give_steps", True)):
            return r
        return ctx.act("want_steps", "the guide will start - say so in one line")

    @tool
    def send_pdf() -> str:
        """The user wants the PDF repair guide."""
        if (r := ctx.gate("send_pdf", True)):
            return r
        return ctx.act("want_pdf", "the PDF will be sent - say so in one line")

    @tool
    def video_call() -> str:
        """The user wants a live video call."""
        if (r := ctx.gate("video_call", True)):
            return r
        return ctx.act("want_video", "the call link will be sent - say so in one line")

    @tool
    def new_problem() -> str:
        """The user is talking about a different item or a different fault."""
        if (r := ctx.gate("new_problem", True)):
            return r
        return ctx.act("new_problem", "starting a fresh case - say so in one line")

    @tool
    def end_session() -> str:
        """The user wants to stop."""
        if (r := ctx.gate("end_session", True)):
            return r
        return ctx.act("end", "ending the chat - say goodbye in one line")

    return [get_case, lookup_manuals, check_step, mark_informative, report_new_info, user_still_broken, give_steps,
            send_pdf, video_call, new_problem, end_session]


# ----------------------------------------------------------------- the agent
SYSTEM_RULES = """YOUR JOB NOW: understand what the user's LATEST message wants, using the tools.
- You NEVER decide whether something is safe, a home fix or an expert job: our triage engine decides that.
- Pick AT MOST ONE action tool, and only when it clearly fits: report_new_info (answers us / new facts / hazards they
  reported), user_still_broken, give_steps, send_pdf, video_call, new_problem, end_session.
- For a plain question or small talk call no action tool (use lookup_manuals only if a manual would help).
- Then reply in 1-3 short lines in the user's language, with at most ONE question. After an action tool, just
  acknowledge it - do not do the work yourself or invent a diagnosis."""


def system_prompt(case: Case, history: str, stage: str, pending: str, memory: str) -> str:
    mem = f"\nWHAT YOU REMEMBER ABOUT THIS USER: {memory}\n" if memory else ""
    return f"""{prompts.PERSONA}

{SYSTEM_RULES}
{mem}
CASE SO FAR:
{case.summary()}

STAGE: {stage}
PENDING QUESTION WE ASKED (unanswered): {pending or '(none)'}

RECENT CHAT (last 12 turns):
{history}"""


def _reply_text(result) -> str:
    try:
        return str(result).strip()
    except Exception:
        return ""


async def _run(model, ctx: TurnContext, system: str) -> str:
    from strands import Agent

    agent = Agent(model=model, tools=make_tools(ctx), system_prompt=system, callback_handler=None)
    return _reply_text(await agent.invoke_async(ctx.text))


def _build_understanding(ctx: TurnContext, reply: str) -> Understanding | None:
    if not ctx.intent and not reply:
        return None                                  # nothing said and nothing chosen
    hazards = list(dict.fromkeys(ctx.hazards + scan_hazards(ctx.text)))
    if ctx.intent:
        return Understanding(ctx.intent, reply, list(dict.fromkeys(ctx.symptoms)), hazards,
                             ctx.intent in ("new_info", "still_broken") or ctx.informative)
    text = ctx.text.strip().lower()
    intent = "question" if ("?" in text or text.split(" ")[0] in _WH) else "smalltalk"
    return Understanding(intent, reply, [], hazards, ctx.informative)


_WH = {"what", "why", "how", "when", "where", "which", "who", "can", "could", "is", "are", "do", "does", "kya", "kaise", "kyun", "kab"}


async def understand(case: Case, text: str, profile=None, history: str = "", pending: str = "") -> Understanding | None:
    """The Strands path. None = "use the JSON LLM path instead" (never raises)."""
    try:
        from app.agent.brain import _memory_context  # lazy: brain imports graph

        s = get_settings()
        names = ready_providers()
        if not names:
            _warn("strands: no ready provider (ladder=%s, usable=%s)", s.strands_ladder, usable_providers())
            return None
        system = system_prompt(case, history or "(start of chat)", case.stage.value, pending, _memory_context(profile))
        for name in names:
            ctx = TurnContext(case, text, s.strands_max_tool_calls)
            try:
                reply = await asyncio.wait_for(_run(_build_model(name), ctx, system), s.strands_timeout_s)
            except Exception as e:                    # timeout, 429, bad tool call, import error ...
                _fail(name, e)
                _warn("strands via %s failed (%s: %s); trying the next provider / JSON path", name, type(e).__name__, str(e)[:200])
                _note_failure(name, e)
                continue
            u = _build_understanding(ctx, reply)
            if u is None:
                _fail(name, RuntimeError("empty reply"))
                _warn("strands via %s returned an empty reply", name)
                continue
            _state["last_served_by"] = name
            log.info("strands served by %s (tools: %s)", name, ",".join(ctx.tool_log) or "none")
            return u
    except Exception as e:                            # never break the conversation
        _fail("understand", e)
        _warn("strands understand failed: %s: %s", type(e).__name__, e)
    return None
