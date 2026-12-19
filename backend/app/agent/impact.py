"""Impact counters for the website: repairs, fixes, rupees saved, e-waste kept out of landfill.

Counters live in one store key and are updated per event (no table scans). Each update is a delta
between a repair record's contribution before and after, so changing an outcome (fixed -> still broken)
never double counts.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

from app.agent.memory import FIXED_OUTCOMES, RepairRecord

log = logging.getLogger(__name__)

KEY = "impact:counters"
TIERS = ("diy", "diy_careful", "warranty", "expert", "stop")
DEFAULT_WEIGHT_KG = 1.0


def _empty() -> dict:
    return {"repairs": 0, "fixed": 0, "known": 0, "saved_inr": 0, "ewaste_kg": 0.0, "users": 0,
            "by_tier": {t: 0 for t in TIERS}, "stops": 0, "updated_at": 0.0}


def _contrib(r: RepairRecord | None) -> tuple[int, int, int, float]:
    """(known outcome, fixed, saved_inr, kg) this record currently adds to the totals."""
    if r is None or not r.outcome:
        return 0, 0, 0, 0.0
    if r.outcome not in FIXED_OUTCOMES:
        return 1, 0, 0, 0.0
    return 1, 1, r.saved_inr, r.weight_kg if r.weight_kg else DEFAULT_WEIGHT_KG


class Impact:
    def __init__(self, store) -> None:
        self.store = store
        self._lock = asyncio.Lock()

    async def _load(self) -> dict:
        try:
            raw = await self.store.kv_get(KEY)
            return {**_empty(), **json.loads(raw)} if raw else _empty()
        except Exception:
            log.exception("impact counters unreadable; starting from zero")
            return _empty()

    async def update(self, before: RepairRecord | None, after: RepairRecord, new_user: bool = False) -> None:
        """Apply the change from `before` (None = first verdict for this repair) to `after`."""
        try:
            async with self._lock:
                c = await self._load()
                if before is None:
                    c["repairs"] += 1
                    c["by_tier"][after.tier] = c["by_tier"].get(after.tier, 0) + 1
                    c["stops"] += after.tier == "stop"
                if new_user:
                    c["users"] += 1
                b, a = _contrib(before), _contrib(after)
                c["known"] += a[0] - b[0]
                c["fixed"] += a[1] - b[1]
                c["saved_inr"] += a[2] - b[2]
                c["ewaste_kg"] = round(c["ewaste_kg"] + a[3] - b[3], 2)
                c["updated_at"] = time.time()
                await self.store.kv_put(KEY, json.dumps(c))
        except Exception:
            log.exception("impact update failed")

    async def snapshot(self) -> dict:
        c = await self._load()
        known = max(c.pop("known"), 0)
        c["fix_rate"] = round(min(c["fixed"] / known, 1.0), 3) if known else 0.0
        return c
