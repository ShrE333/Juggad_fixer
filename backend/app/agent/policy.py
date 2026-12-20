"""Cedar safety policies: a declarative veto layer on top of the triage verdict.

triage.evaluate() proposes a verdict; if it says "fix it at home" (diy / diy_careful), the hard rules in
app/policies/repair_safety.cedar get the last word. A matching `forbid` escalates the verdict to
stop / expert / warranty - never the other way round, so the policies can only make things safer.

Everything here fails safe: if cedarpy is missing or evaluation errors, the triage verdict is returned unchanged
(triage is already safe on its own) and the error is logged once.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from app.agent.triage import ENERGY_DANGER_DEPTH, SEVERITY, SKILL, Tier, TriageInput, Verdict, service_search_url
from app.config import get_settings
from app.knowledge import get_device, get_fault

log = logging.getLogger(__name__)

POLICY_DIR = Path(__file__).resolve().parent.parent / "policies"
POLICY_PATH = POLICY_DIR / "repair_safety.cedar"
SCHEMA_PATH = POLICY_DIR / "repair_safety.cedarschema"

_ANNOTATED = re.compile(r'((?:@\w+\("(?:[^"\\]|\\.)*"\)\s*)+)(permit|forbid)\s*\(')
_ANNOTATION = re.compile(r'@(\w+)\("((?:[^"\\]|\\.)*)"\)')
_ESCALATE_TIER = {"stop": Tier.STOP, "expert": Tier.EXPERT, "warranty": Tier.WARRANTY}
_TOOL_TAGS = {"soldering": ("solder",), "welding": ("weld",), "gauge": ("gauge",)}

_error_logged = False
_state: dict = {"loaded": False, "count": 0, "error": None}


@dataclass(frozen=True)
class PolicyInfo:
    id: str
    reason: str
    escalate: str | None   # None for the permit
    effect: str            # permit | forbid
    source: str


def _log_once(msg: str, exc: BaseException) -> None:
    global _error_logged
    _state["error"] = f"{type(exc).__name__}: {exc}"[:300]
    if not _error_logged:
        _error_logged = True
        log.error("%s: %s", msg, exc)


def parse_policies(text: str) -> list[PolicyInfo]:
    """Policies in file order - Cedar reports matches as positional ids ("policy0", "policy1"...)."""
    matches = list(_ANNOTATED.finditer(text))
    out: list[PolicyInfo] = []
    for i, m in enumerate(matches):
        ann = dict(_ANNOTATION.findall(m.group(1)))
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        source = re.sub(r"(?m)^//.*\n?", "", text[m.start():end]).strip()
        out.append(PolicyInfo(
            id=ann.get("id", f"policy{i}"),
            reason=ann.get("reason", ""),
            escalate=ann.get("escalate"),
            effect=m.group(2),
            source=source,
        ))
    return out


@lru_cache
def _load() -> tuple[str, tuple[PolicyInfo, ...]]:
    text = POLICY_PATH.read_text(encoding="utf-8")
    infos = tuple(parse_policies(text))
    import cedarpy

    # Cedar must parse the text and agree on the policy count, or positional ids would map to the wrong policy.
    n = len(json.loads(cedarpy.policies_to_json_str(text))["staticPolicies"])
    if n != len(infos):
        raise ValueError(f"policy annotations out of sync: cedar sees {n}, parser found {len(infos)}")
    return text, infos


def _ensure() -> tuple[str, tuple[PolicyInfo, ...]] | None:
    try:
        text, infos = _load()
        _state.update(loaded=True, count=len(infos), error=None)
        return text, infos
    except Exception as e:  # missing cedarpy, bad file...
        _state.update(loaded=False, count=0)
        _log_once("Cedar safety policies unavailable - using triage verdict only", e)
        return None


def policy_summary() -> list[dict]:
    loaded = _ensure()
    if not loaded:
        return []
    return [
        {"id": p.id, "effect": p.effect, "reason": p.reason, "escalate": p.escalate, "source": p.source}
        for p in loaded[1]
    ]


def status() -> dict:
    _ensure()
    return {"enabled": get_settings().policy_enabled, "loaded": _state["loaded"],
            "count": _state["count"], "error": _state["error"]}


def build_context(inp: TriageInput, verdict: Verdict) -> dict:
    """Cedar context from the same facts triage used (typed: Long, Set<String>, Bool)."""
    device = get_device(inp.kb_device)
    fault = get_fault(inp.kb_device, inp.kb_fault)
    energy = [e for e in dict.fromkeys(inp.energy_sources) if e in ENERGY_DANGER_DEPTH and e != "none"]
    if device and device.mains and "mains_electricity" not in energy:
        energy.append("mains_electricity")
    tolerated = set(fault.tolerated_hazards) if fault else set()  # a playbook explains these away
    tools = [t.strip().lower() for t in (inp.special_tools or []) if t and t.strip()]
    joined = " ".join(tools)
    tags = [tag for tag, stems in _TOOL_TAGS.items() if any(s in joined for s in stems)]
    return {
        "tier": verdict.tier.value,
        "access_depth": int(verdict.depth),
        "skill_level": int(SKILL.get(inp.skill, 1)),
        "energy": sorted(energy),
        "hazards": sorted(h for h in dict.fromkeys(inp.hazards) if h not in tolerated),
        "special_tools": sorted(set(tools) | set(tags)),
        "safety_critical": bool(inp.safety_critical),
        "under_warranty": bool(inp.under_warranty),  # unknown -> false
        "user_skill": inp.user_skill or "novice",
    }


def matched_policies(context: dict) -> list[PolicyInfo]:
    """The forbid policies that fire for this context, in file order. Raises on engine failure."""
    import cedarpy

    text, infos = _load()
    request = {
        "principal": 'User::"user"',
        "action": 'Action::"RepairAtHome"',
        "resource": 'Item::"item"',
        "context": context,
    }
    result = cedarpy.is_authorized(request, text, [])
    if result.allowed:
        return []
    out = []
    for r in result.diagnostics.reasons:
        m = re.fullmatch(r"policy(\d+)", str(r))
        if m and int(m.group(1)) < len(infos):
            out.append(infos[int(m.group(1))])
    return out


def review(inp: TriageInput, verdict: Verdict) -> Verdict:
    """Apply the Cedar vetoes. Returns the verdict unchanged, or a stricter copy. Never raises."""
    try:
        if verdict.tier not in (Tier.DIY, Tier.DIY_CAREFUL) or not get_settings().policy_enabled:
            return verdict
        if _ensure() is None:
            return verdict
        hits = [p for p in matched_policies(build_context(inp, verdict)) if p.escalate in _ESCALATE_TIER]
        if not hits:
            return verdict
        target = max((_ESCALATE_TIER[p.escalate] for p in hits), key=SEVERITY.get)
        if SEVERITY[target] <= SEVERITY[verdict.tier]:
            return verdict
        hits.sort(key=lambda p: -SEVERITY[_ESCALATE_TIER[p.escalate]])  # strictest reason first
        return replace(
            verdict,
            tier=target,
            reasons=[f"Safety policy: {p.reason}" for p in hits] + list(verdict.reasons),
            risk_score=10 if target == Tier.STOP else max(verdict.risk_score, 6),
            part_search_url=None,
            service_search_url=service_search_url(inp.brand, inp.item),
            curated_steps=[],
            policies=[p.id for p in hits],
        )
    except Exception as e:
        _log_once("Cedar policy review failed - keeping triage verdict", e)
        return verdict
