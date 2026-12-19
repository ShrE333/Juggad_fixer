"""Impact counters and GET /api/impact."""

import time

from app.agent.impact import Impact
from app.agent.memory import RepairRecord
from app.store import MemoryStore
from test_conversation import CONFIDENT, KEY, make, run

IMG = (b"img", "image/jpeg")
KEYS = {"repairs", "fixed", "fix_rate", "saved_inr", "ewaste_kg", "users", "by_tier", "stops", "updated_at"}


def rec(**kw):
    return RepairRecord(id="r1", item="fan", tier="diy", **kw)


def test_empty_snapshot_contract():
    snap = run(Impact(MemoryStore()).snapshot())
    assert set(snap) == KEYS and snap["fix_rate"] == 0 and snap["repairs"] == 0
    assert snap["by_tier"] == {"diy": 0, "diy_careful": 0, "warranty": 0, "expert": 0, "stop": 0}


def test_outcome_changes_never_double_count():
    imp = Impact(MemoryStore())

    async def flow():
        a = rec()
        await imp.update(None, a, new_user=True)
        b = a.model_copy(update={"outcome": "fixed", "saved_inr": 450, "weight_kg": 2.0})
        await imp.update(a, b)
        s = await imp.snapshot()
        assert (s["repairs"], s["fixed"], s["saved_inr"], s["ewaste_kg"], s["fix_rate"], s["users"]) == (1, 1, 450, 2.0, 1.0, 1)
        c = b.model_copy(update={"outcome": "still_broken", "saved_inr": 0})
        await imp.update(b, c)
        s = await imp.snapshot()
        assert (s["fixed"], s["saved_inr"], s["ewaste_kg"], s["fix_rate"]) == (0, 0, 0, 0)
        d = c.model_copy(update={"outcome": "fixed", "saved_inr": 450})
        await imp.update(c, d)
        await imp.update(d, d.model_copy())  # idempotent
        s = await imp.snapshot()
        assert (s["fixed"], s["saved_inr"], s["ewaste_kg"]) == (1, 450, 2.0) and s["repairs"] == 1

    run(flow())


def test_default_weight_and_fix_rate_over_known_outcomes():
    imp = Impact(MemoryStore())

    async def flow():
        for i, outcome in enumerate(["fixed", "still_broken", ""]):
            r = RepairRecord(id=str(i), tier="diy_careful")
            await imp.update(None, r, new_user=i == 0)
            if outcome:
                await imp.update(r, r.model_copy(update={"outcome": outcome, "saved_inr": 300}))
        s = await imp.snapshot()
        assert s["repairs"] == 3 and s["fixed"] == 1 and s["fix_rate"] == 0.5
        assert s["ewaste_kg"] == 1.0 and s["by_tier"]["diy_careful"] == 3 and s["users"] == 1

    run(flow())


def test_stop_verdicts_counted_and_technician_fix_saves_nothing():
    imp = Impact(MemoryStore())

    async def flow():
        await imp.update(None, RepairRecord(id="s", tier="stop"))
        e = RepairRecord(id="e", tier="expert", weight_kg=10)
        await imp.update(None, e)
        await imp.update(e, e.model_copy(update={"outcome": "technician"}))
        s = await imp.snapshot()
        assert s["stops"] == 1 and s["by_tier"]["stop"] == 1 and s["fixed"] == 1
        assert s["saved_inr"] == 0 and s["ewaste_kg"] == 10

    run(flow())


def test_brain_counts_verdict_users_and_done_flow_outcomes(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT, CONFIDENT])

    async def flow():
        await agent.handle_message(KEY, "chair wobbles", IMG)
        s = await agent.impact.snapshot()
        assert s["repairs"] == 1 and s["users"] == 1 and s["fixed"] == 0
        await agent.handle_message(KEY, "1")  # start step-by-step
        while (await agent.store.get_case(KEY)).stage.value != "done":
            await agent.handle_message(KEY, "done")
        r, c = await agent.handle_message(KEY, "1")  # fixed
        assert "landfill" in r[0]
        s = await agent.impact.snapshot()
        assert s["fixed"] == 1 and s["fix_rate"] == 1
        # same user, second repair: users stays 1
        await agent.handle_message(KEY, "new")
        await agent.handle_message(KEY, "chair again", IMG)
        s = await agent.impact.snapshot()
        assert s["repairs"] == 2 and s["users"] == 1

    run(flow())


def test_saved_inr_uses_estimate_lower_bound(monkeypatch):
    agent = make(monkeypatch)
    assert agent._saved_inr(RepairRecord(id="x", est_cost_lo=120)) == 380
    assert agent._saved_inr(RepairRecord(id="x", est_cost_lo=900)) == 0
    assert agent._saved_inr(RepairRecord(id="x")) == 500


def test_api_impact_endpoint_cached(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main

    calls = []

    async def snap():
        calls.append(1)
        return {"repairs": len(calls)}

    monkeypatch.setattr(main.agent.impact, "snapshot", snap)
    monkeypatch.setattr(main, "_impact_cache", (0.0, {}))
    c = TestClient(main.app)  # no `with`: skip lifespan workers
    assert c.get("/api/impact").json() == {"repairs": 1}
    assert c.get("/api/impact").json() == {"repairs": 1} and len(calls) == 1
    monkeypatch.setattr(main, "_impact_cache", (time.time() - 60, {"repairs": 1}))
    assert c.get("/api/impact").json() == {"repairs": 2}
