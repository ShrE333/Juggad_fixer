"""Per-user repair case: everything the agent knows about one broken item (any object)."""

from __future__ import annotations

import time
import uuid
from enum import Enum

from pydantic import BaseModel, Field


class Stage(str, Enum):
    DIAGNOSING = "diagnosing"  # gathering photos/answers until confident
    VERDICT = "verdict"        # verdict given, waiting for "start" / "video" / more info
    GUIDING = "guiding"        # walking through DIY steps one at a time
    DONE = "done"


class DeviceInfo(BaseModel):
    item: str | None = None          # free text, any object: "Prestige induction cooktop", "wooden chair"
    kb_device: str | None = None     # playbook key if one matches, else None
    brand: str | None = None
    model: str | None = None
    part_numbers: list[str] = Field(default_factory=list)
    age_years: float | None = None
    under_warranty: bool | None = None
    weight_kg: float | None = None   # approximate weight, for the e-waste impact estimate


class Hypothesis(BaseModel):
    fault_key: str
    description: str = ""
    probability: float = 0.0


class Turn(BaseModel):
    role: str  # "user" | "agent"
    text: str
    ts: float = Field(default_factory=time.time)


class Case(BaseModel):
    chat_id: str
    case_id: str = Field(default_factory=lambda: uuid.uuid4().hex)  # ties the case to its RepairRecord
    started_at: float = Field(default_factory=time.time)
    verdict_at: float = 0.0          # when the current verdict was delivered (0 = none yet)
    stage: Stage = Stage.DIAGNOSING
    language: str = "en-IN"
    reply_in_voice: bool = False
    user_skill: str = "novice"

    device: DeviceInfo = Field(default_factory=DeviceInfo)
    symptoms: list[str] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    hazards: list[str] = Field(default_factory=list)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    confidence: float = 0.0
    questions_asked: int = 0

    # Generic risk attributes from the LLM (access, skill, energy_sources, ...) - see triage.TriageInput
    fault_attrs: dict = Field(default_factory=dict)
    fault_description: str = ""
    kb_fault: str | None = None

    verdict: dict | None = None
    verdict_signature: str = ""      # tier|kb_fault|normalised fault: the card is re-sent only when this changes
    tried_fixes: list[str] = Field(default_factory=list)  # hypotheses the user already tried / ruled out
    fix_rounds: int = 0              # how many times "still not working" came back
    last_choice: dict | None = None  # the last menu offered (serialised Choice): a typed "2" means ITS option 2
    steps: list[str] = Field(default_factory=list)
    step_idx: int = 0

    warranty_info: str | None = None
    warranty_lookup_started: bool = False

    # Illustrated PDF repair guide: "" -> "building" -> "sent" | "failed"
    guide_status: str = ""
    guide_key: str | None = None     # store media key of the last PDF
    guide_signature: str = ""        # verdict_signature the PDF was built for: never rebuilt for the same one

    active: bool = False             # conversation in progress (resets after active_timeout_minutes)
    last_active_at: float = 0.0

    image_keys: list[str] = Field(default_factory=list)
    history: list[Turn] = Field(default_factory=list)
    updated_at: float = Field(default_factory=time.time)

    def add_turn(self, role: str, text: str, keep: int = 30) -> None:
        self.history.append(Turn(role=role, text=text))
        self.history = self.history[-keep:]

    def top_hypothesis(self) -> Hypothesis | None:
        return max(self.hypotheses, key=lambda h: h.probability) if self.hypotheses else None

    def summary(self) -> str:
        """Short context block injected into prompts (WhatsApp and live call)."""
        d = self.device
        lines = [
            f"Item: {d.item or 'unknown'} (playbook: {d.kb_device or 'none'}) | brand: {d.brand or '?'} | model: {d.model or '?'}"
            f" | part numbers: {', '.join(d.part_numbers) or '-'} | age: {d.age_years or '?'} yrs"
            f" | under warranty: {d.under_warranty if d.under_warranty is not None else '?'}",
            f"User skill: {self.user_skill} | language: {self.language}",
            f"Symptoms: {'; '.join(self.symptoms) or '-'}",
            f"Observations from photos: {'; '.join(self.observations[-8:]) or '-'}",
            f"Hazards: {', '.join(self.hazards) or 'none'}",
            f"Current fault hypothesis: {self.fault_description or '-'} | risk attributes: {self.fault_attrs or '-'}",
            "Hypotheses: "
            + (", ".join(f"{h.fault_key} ({h.probability:.0%})" for h in self.hypotheses) or "-"),
        ]
        if self.tried_fixes:
            lines.append(f"Already tried / ruled out (do NOT suggest these again): {'; '.join(self.tried_fixes)}")
        if self.verdict:
            lines.append(f"Verdict: {self.verdict['tier']} - {self.verdict['fault_label']}")
        if self.steps:
            lines.append(f"Repair steps (currently on step {self.step_idx + 1}/{len(self.steps)}):")
            lines += [f"  {i + 1}. {s}" for i, s in enumerate(self.steps)]
        if self.warranty_info:
            lines.append(f"Warranty/service info: {self.warranty_info}")
        return "\n".join(lines)
