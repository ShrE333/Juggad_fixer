"""Guide plan: one LLM call that turns the (already made) triage verdict into illustrated steps.

Triage decides *whether* it is a DIY job; the planner only decides *how to explain it*, so the
prompt pins the tier and the curated steps, and the cleaner below never trusts the JSON shape.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.agent.case import Case
from app.agent.prompts import PERSONA
from app.ai import llm
from app.config import get_settings
from app.knowledge import get_fault, rag

log = logging.getLogger(__name__)

LABEL_DEFAULTS = {
    "tools": "Tools you need",
    "parts": "Parts",
    "safety": "Safety first",
    "step": "Step",
    "test": "Test the repair",
    "call_expert_if": "Stop and call an expert if",
    "simulated": "AI-generated simulation",
    "your_photo": "Your photo",
    "sources": "Sources",
    "based_on_manuals": "Based on real repair manuals",
    "footer": "Jugaad Fixer · AI pictures are simulations",
    "still_stuck": "Still stuck? Reply on WhatsApp and type jugaad",
}


@dataclass
class Step:
    title: str
    instruction: str
    caution: str | None = None
    image_prompt: str = ""


@dataclass
class Plan:
    title: str
    appearance: str = ""      # one sentence: the item's visible look; prefixed to every image prompt
    summary: str = ""
    difficulty: str = ""
    time_minutes: int | None = None
    tools: list[str] = field(default_factory=list)
    parts: list[str] = field(default_factory=list)
    safety: list[str] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    test: str = ""
    call_expert_if: list[str] = field(default_factory=list)
    caption: str = ""
    sources: list[dict] = field(default_factory=list)   # title, url, source, license (cited passages only)
    labels: dict[str, str] = field(default_factory=lambda: dict(LABEL_DEFAULTS))


def _s(v, limit: int = 600) -> str:
    return v.strip()[:limit] if isinstance(v, str) else ""


_BULLETS = "•●▪◦‣∙·*-–—➤➢▶►✓✔ 	"


def _unbullet(t: str) -> str:
    """LLMs love to prefix list items with their own bullet; the PDF draws bullets in CSS."""
    return t.lstrip(_BULLETS)


def _strs(v, n: int = 12) -> list[str]:
    if isinstance(v, str):
        v = [v]
    return [t for t in (_unbullet(_s(x, 300)) for x in v[:n]) if t] if isinstance(v, list) else []


def cited_sources(raw: object, passages: list[rag.Passage]) -> list[dict]:
    """Only passages the model actually cited (1-based numbers); never invent or pad citations."""
    if not isinstance(raw, list):
        return []
    out, seen = [], set()
    for n in raw:
        if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= len(passages) and n not in seen:
            seen.add(n)
            p = passages[n - 1]
            out.append({"title": p.title, "url": p.source_url, "source": p.source, "license": p.license})
    return out


def clean_plan(raw: object, item: str, max_steps: int, passages: list[rag.Passage] | None = None) -> Plan | None:
    """Coerce LLM JSON into a Plan; None when there is no usable step list."""
    if not isinstance(raw, dict):
        return None
    steps: list[Step] = []
    for st in raw.get("steps") if isinstance(raw.get("steps"), list) else []:
        if not isinstance(st, dict):
            continue
        title, instr = _unbullet(_s(st.get("title"), 120)), _unbullet(_s(st.get("instruction")))
        if not (title or instr):
            continue
        steps.append(Step(title or instr[:60], instr or title, _unbullet(_s(st.get("caution"))) or None,
                          _s(st.get("image_prompt"), 500)))
    if not steps:
        return None
    labels = dict(LABEL_DEFAULTS)
    if isinstance(raw.get("labels"), dict):
        labels.update({k: _s(v, 80) for k, v in raw["labels"].items() if k in labels and _s(v, 80)})
    try:
        minutes = int(raw.get("time_minutes"))
        minutes = minutes if 0 < minutes < 1000 else None
    except (TypeError, ValueError):
        minutes = None
    appearance = _s(raw.get("appearance"), 300)
    if appearance:   # every picture starts with the same description so the item looks the same throughout
        for st in steps:
            st.image_prompt = f"{appearance} {st.image_prompt}".strip()
    return Plan(
        title=_s(raw.get("title"), 120) or item, appearance=appearance, summary=_s(raw.get("summary")),
        difficulty=_s(raw.get("difficulty"), 40), time_minutes=minutes,
        tools=_strs(raw.get("tools")), parts=_strs(raw.get("parts")), safety=_strs(raw.get("safety")),
        steps=steps[:max_steps], test=_s(raw.get("test")), call_expert_if=_strs(raw.get("call_expert_if")),
        caption=_s(raw.get("caption"), 200), labels=labels,
        sources=cited_sources(raw.get("sources_used"), passages or []),
    )


def fallback_plan(case: Case, item: str, max_steps: int) -> Plan:
    """No LLM: curated playbook steps, else the verdict's own notes, so the user still gets a guide."""
    v = case.verdict or {}
    fault = get_fault(case.device.kb_device, case.kb_fault)
    texts = list(fault.steps) if fault else []
    steps = [Step(f"{i}", t) for i, t in enumerate(texts[:max_steps], 1)]
    if not steps:
        steps = [Step("1", t) for t in (v.get("reasons") or [])[:max_steps]] or [
            Step("1", f"Switch off and unplug the {item}, then check it carefully before touching anything.")]
    look = "; ".join(case.observations[-3:])[:300]
    return Plan(title=f"{item}: {v.get('fault_label') or case.fault_description or 'repair'}"[:120],
                appearance=f"The {item}: {look}." if look else "",
                tools=list(v.get("tools") or [])[:12], safety=list(v.get("safety_notes") or []),
                steps=steps, caption=f"Jugaad Fixer repair guide: {item}")


def _prompt(case: Case, item: str, max_steps: int, has_photo: bool,
            passages: list[rag.Passage] | None = None) -> tuple[str, str]:
    v = case.verdict or {}
    fault = get_fault(case.device.kb_device, case.kb_fault)
    curated = "\n".join(f"{i}. {s}" for i, s in enumerate(fault.steps if fault else (), 1)) or "(none - write your own)"
    access = case.fault_attrs.get("access") or "external"
    manual_rules = f"""
REAL REPAIR MANUAL EXCERPTS are given below as [1], [2], ... Rules for using them:
- Prefer their steps when they match THIS item and THIS fault; ignore passages about other products or faults.
- Adapt to the user's tools and language.
- The triage access depth is "{access}". NEVER include a step that goes deeper than that (opening casings, touching
  mains wiring, removing or handling batteries when the depth is external/user_serviceable). Put such manual steps
  under "call_expert_if" instead.
- Never contradict the curated steps or the triage safety notes.
- Set "sources_used" to the numbers of the passages you actually used; [] if none. Do not cite what you did not use.""" if passages else ""
    careful = "This is DIY-with-care: add precautions to the steps." if v.get("tier") == "diy_careful" \
        else "This is a simple DIY fix."
    system = f"""{PERSONA}

YOUR JOB NOW: write an illustrated PDF repair guide. The safety decision is ALREADY MADE by the triage engine
(tier: {v.get('tier')}); stay inside it. Never add risky steps (opening mains-powered sealed parts, gas, live wiring,
anything not in the curated steps/safety notes). {careful}
If curated steps exist, adapt them faithfully (clearer wording, split/merge at most) - do not invent new risky ones.{manual_rules}

Return ONLY JSON:
{{"title": "...", "appearance": "ONE English sentence describing how THIS item looks: colour, shape, material, brand marks",
 "summary": "1-2 sentences", "difficulty": "Easy|Medium", "time_minutes": 15,
 "tools": [], "parts": [], "safety": [],
 "steps": [{{"title": "short", "instruction": "1-3 clear sentences", "caution": "string or null",
            "image_prompt": "ENGLISH, concrete and visual"}}],
 "test": "how to safely test the repair", "call_expert_if": ["..."], "caption": "one-line WhatsApp caption",
 "labels": {{"tools": "..", "parts": "..", "safety": "..", "step": "..", "test": "..", "call_expert_if": "..",
            "simulated": "AI-generated simulation", "your_photo": "Your photo",
            "sources": "Sources", "based_on_manuals": "Based on real repair manuals",
            "footer": "Jugaad Fixer · AI pictures are simulations", "still_stuck": "Still stuck? Reply on WhatsApp and type jugaad"}}}}
 plus "sources_used": [numbers of the manual passages you actually used, [] if none]

Rules:
- 3 to {max_steps} steps. Step 1 makes it safe (unplug / switch off / close the valve). The last step is a safe test.
- ALL user-facing text (and every value in "labels") in the user's language ({case.language}), natural everyday style,
  matching the user's skill level ({case.user_skill}). image_prompt is ALWAYS English.
- "appearance" is the item's visible look (colour, shape, brand marks, material) taken from the case observations and
  the photo; it is prefixed to every image_prompt, so image_prompt itself only needs the action and framing.
- image_prompt describes the exact action of the step on THIS same item (same colour, brand marks, material),
  e.g. "close-up of hands lifting a stuck key cap off a black mechanical keyboard with a plastic keycap puller". No text in images."""
    prompt = f"""CASE:
{case.summary()}

Verdict: {v.get('tier')} - {v.get('fault_label')} | risk {v.get('risk_score')}/10
Safety notes from triage: {'; '.join(v.get('safety_notes') or []) or '-'}
Tools from triage: {', '.join(v.get('tools') or []) or '-'}
Curated steps:
{curated}
{'The latest user photo is attached; describe the real item in image_prompts.' if has_photo else ''}
Visible appearance noted so far: {'; '.join(case.observations[-6:]) or '-'}
Item: {item}"""
    if passages:
        prompt += "\n\nREPAIR MANUAL EXCERPTS:\n" + rag.context_block(passages)
    return system, prompt


async def make_plan(case: Case, item: str, photo: tuple[bytes, str] | None) -> Plan:
    max_steps = max(3, get_settings().guide_max_steps)
    passages = await rag.retrieve(rag.query_for(case))
    system, prompt = _prompt(case, item, max_steps, photo is not None, passages)
    try:
        raw = await llm.generate_json(system, prompt, [photo] if photo else None)
        plan = clean_plan(raw, item, max_steps, passages)
        if plan:
            return plan
        log.warning("guide plan JSON unusable, using fallback")
    except Exception as e:
        log.warning("guide plan failed, using fallback: %s", e)
    return fallback_plan(case, item, max_steps)
