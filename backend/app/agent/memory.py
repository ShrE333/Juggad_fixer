"""Per-user repair memory: what we fixed for this person before (any object).

Cases are per conversation and reset after silence; the profile outlives them, so the bot can say
"welcome back - last time we fixed your table fan" and follow up days after a verdict.
"""

from __future__ import annotations

import time
from datetime import datetime

from pydantic import BaseModel, Field

OUTCOMES = ("", "fixed", "still_broken", "technician", "gave_up")
FIXED_OUTCOMES = ("fixed", "technician")  # counted as "got it working" in the impact numbers
DIY_TIERS = ("diy", "diy_careful")
KEEP_REPAIRS = 20


class RepairRecord(BaseModel):
    id: str                          # == Case.case_id
    item: str = ""
    brand: str = ""
    model: str = ""
    fault: str = ""
    tier: str = ""
    started_at: float = 0.0
    verdict_at: float = 0.0
    outcome: str = ""                # "" | fixed | still_broken | technician | gave_up
    outcome_at: float = 0.0
    guide_key: str = ""
    weight_kg: float | None = None
    saved_inr: int = 0
    est_cost_lo: int | None = None   # lower bound of the DIY estimate, to price the saving later


class UserProfile(BaseModel):
    chat_id: str
    name: str = ""
    language: str = ""
    repairs: list[RepairRecord] = Field(default_factory=list)
    followups_opt_out: bool = False
    pending_followup: dict | None = None  # {"repair_id", "day", "sent_at"}: what a "1/2/3" reply refers to
    counted_user: bool = False            # first verdict already counted in the impact numbers
    first_seen: float = 0.0
    last_seen: float = 0.0

    def find(self, repair_id: str) -> RepairRecord | None:
        return next((r for r in self.repairs if r.id == repair_id), None)

    def upsert(self, rec: RepairRecord) -> None:
        if self.find(rec.id) is None:
            self.repairs.append(rec)
        self.repairs = self.repairs[-KEEP_REPAIRS:]


def _day(ts: float) -> str:
    d = datetime.fromtimestamp(ts or time.time())
    return f"{d.day} {d:%b %Y}"


def profile_context(profile: UserProfile, limit: int = 5) -> str:
    """Prompt block listing this user's past repairs, newest first. Empty for a first-time user."""
    lines = []
    for r in reversed([r for r in profile.repairs if r.item][-limit:]):
        what = " ".join(x for x in (r.brand, r.model, r.item) if x)
        mark = {"fixed": "fixed ✅", "technician": "fixed by a technician ✅", "still_broken": "still broken ❌",
                "gave_up": "gave up"}.get(r.outcome, "unknown")
        how = "DIY" if r.tier in DIY_TIERS else (r.tier or "?")
        lines.append(f"{_day(r.verdict_at or r.started_at)} — {what}, {r.fault or 'fault unknown'}, {how}, outcome: {mark}")
    if not lines:
        return ""
    who = f"{profile.name}. " if profile.name else ""
    return f"{who}Past repairs with this user: " + "; ".join(lines)


def welcome_back_line(profile: UserProfile) -> str:
    hi = f"👋 Welcome back, {profile.name}!" if profile.name else "👋 Welcome back!"
    last = next((r for r in reversed(profile.repairs) if r.item), None)
    if not last:
        return hi
    if last.outcome in FIXED_OUTCOMES:
        return f"{hi} Last time we fixed your *{last.item}* ✅"
    return f"{hi} Last time we worked on your *{last.item}*"
