"""Per-user repair memory: records, prompt context, welcome-back, wake word."""

import asyncio

from app.agent import brain
from app.agent.memory import RepairRecord, UserProfile, profile_context, welcome_back_line
from app.agent.case import Stage
from test_conversation import ASK, CONFIDENT, KEY, make, run

IMG = (b"img", "image/jpeg")


def fix_chair(agent, weight=4.0):
    return agent.handle_message(KEY, "chair wobbles", IMG)


def test_record_created_on_verdict(monkeypatch):
    agent = make(monkeypatch, [{**CONFIDENT, "approx_weight_kg": 4, "brand": "Nilkamal"}])

    async def flow():
        _, case = await fix_chair(agent)
        prof = await agent.store.get_profile(KEY)
        rec = prof.find(case.case_id)
        assert rec and rec.item == "wooden dining chair" and rec.brand == "Nilkamal"
        assert rec.tier in ("diy", "diy_careful") and rec.fault and rec.verdict_at == case.verdict_at
        assert rec.weight_kg == 4 and rec.outcome == "" and prof.first_seen and prof.last_seen

    run(flow())


def test_guide_key_recorded(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        _, case = await fix_chair(agent)
        await asyncio.sleep(0.2)  # let the background guide finish
        prof = await agent.store.get_profile(KEY)
        assert prof.find(case.case_id).guide_key.endswith(".pdf")

    run(flow())


def test_name_is_stored(monkeypatch):
    agent = make(monkeypatch)

    async def flow():
        await agent.handle_message(KEY, "hello", name="Asha")
        assert (await agent.store.get_profile(KEY)).name == "Asha"

    run(flow())


def test_profile_context_and_welcome_back():
    p = UserProfile(chat_id="x", name="Asha", repairs=[
        RepairRecord(id="1", item="table fan", brand="Usha", fault="capacitor weak", tier="diy", verdict_at=1.7e9, outcome="fixed"),
        RepairRecord(id="2", item="mixer", fault="jar coupler worn", tier="expert", verdict_at=1.71e9),
    ])
    ctx = profile_context(p)
    assert "Usha table fan" in ctx and "outcome: fixed" in ctx and "mixer" in ctx and "Asha" in ctx
    assert welcome_back_line(p) == "👋 Welcome back, Asha! Last time we worked on your *mixer*"
    p.repairs.pop()
    assert welcome_back_line(p) == "👋 Welcome back, Asha! Last time we fixed your *table fan* ✅"
    assert welcome_back_line(UserProfile(chat_id="y")) == "👋 Welcome back!"
    assert profile_context(UserProfile(chat_id="y")) == ""


def test_profile_keeps_last_20():
    p = UserProfile(chat_id="x")
    for i in range(25):
        p.upsert(RepairRecord(id=str(i), item="x"))
    assert len(p.repairs) == 20 and p.repairs[-1].id == "24"


def test_context_injected_into_diagnose_prompt(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT, ASK])
    seen = []
    orig = brain.llm.generate_json

    async def spy(system, prompt, images=None):
        seen.append(prompt)
        return await orig(system, prompt, images)

    monkeypatch.setattr(brain.llm, "generate_json", spy)

    async def flow():
        await fix_chair(agent)
        await agent.handle_message(KEY, "new")
        await agent.handle_message(KEY, "my chair again", IMG)

    run(flow())
    assert "Past repairs with this user" not in seen[0]
    assert "Past repairs with this user" in seen[1] and "wooden dining chair" in seen[1]


def test_welcome_back_on_jugaad(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        await agent.handle_message(KEY, "hi", name="Asha")  # first-time: full card
        await fix_chair(agent)
        await agent.handle_message(KEY, "new")
        r, case = await agent.handle_message(KEY, "Jugaad!")
        assert "Welcome back, Asha" in r[0] and "wooden dining chair" in r[0]
        assert "I'm Jugaad Fixer" not in r[0] and "Send a *photo*" in r[0]
        assert case.history[-1].role == "agent" and case.stage == Stage.DIAGNOSING

    run(flow())


def test_first_time_user_gets_full_welcome(monkeypatch):
    agent = make(monkeypatch)
    r, _ = run(agent.handle_message(KEY, "jugaad"))
    assert "I'm Jugaad Fixer" in r[0]


def test_wake_word_variants_match():
    for w in ("jugaad", "jugad", "juggad", "jugaadu", "judaad", "jugaad fixer", "hi jugaad", "hello jugaad"):
        assert brain.WAKE_RE.match(w), w
    assert brain._wake("jugaad mixer broke") == (True, "mixer broke")      # the problem may follow the wake word
    assert brain._wake("Hi Jugaad, my fan is slow!") == (True, "my fan is slow")
    assert brain._wake("jugaad") == (True, "") and brain._wake("jugaadu") == (True, "")
    assert not brain._wake("my jugaad mixer broke")[0] and not brain._wake("hello")[0]


def test_wake_word_mid_conversation_keeps_case(monkeypatch):
    agent = make(monkeypatch, [ASK])

    async def flow():
        _, c1 = await agent.handle_message(KEY, "chair wobbles", IMG)
        r, c2 = await agent.handle_message(KEY, "jugaad")
        assert "I'm here" in r[0] and "wooden dining chair" in r[0]
        assert c2.case_id == c1.case_id and c2.history == c1.history

    run(flow())


def test_wake_word_after_done_opens_fresh(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        _, c1 = await fix_chair(agent)
        case = await agent.store.get_case(KEY)
        case.stage = Stage.DONE
        await agent.store.save_case(case)
        r, c2 = await agent.handle_message(KEY, "jugaad")
        assert "Welcome back" in r[0] and c2.case_id != c1.case_id

    run(flow())


def test_weight_merged_from_diagnosis():
    from app.agent.case import Case

    c = Case(chat_id="t")
    brain.merge_diagnosis(c, {"approx_weight_kg": 2.5})
    assert c.device.weight_kg == 2.5
    brain.merge_diagnosis(c, {"approx_weight_kg": None})
    assert c.device.weight_kg == 2.5
