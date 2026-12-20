"""End-to-end conversation flow with the LLM stubbed out."""

import asyncio

from app.agent import brain
from app.agent.case import Stage
from app.agent.choices import Choice
from app.store import MemoryStore

ASK = {
    "language": "en-IN", "item": "wooden dining chair", "kb_device": "chair",
    "new_symptoms": ["wobbles"], "hazards": [], "confidence": 0.5,
    "hypotheses": [{"fault": "loose joint", "probability": 0.5}, {"fault": "cracked leg", "probability": 0.3}],
    "best_guess": {"fault_description": "Loose joint", "kb_fault": "loose_joint", "access": "external",
                   "skill": "basic", "energy_sources": [], "safety_critical": True},
    "next_question": "Can you send a photo of the joint that moves?",
}
CONFIDENT = {**ASK, "confidence": 0.9, "next_question": None, "new_observations": ["glue joint gap at rear leg"]}


def run(coro):
    return asyncio.run(coro)


def menu(replies) -> Choice:
    return next(r for r in replies if isinstance(r, Choice))


def commands(replies) -> list[str]:
    return [o.command for o in menu(replies).options]


def make_agent(monkeypatch, outputs):
    calls = iter(outputs)

    async def fake_json(system, prompt, images=None):
        return next(calls)

    monkeypatch.setattr(brain.llm, "generate_json", fake_json)
    sent = []

    async def notify(chat_id, text):
        sent.append(text)

    async def no_guide(case, photo=None):
        raise RuntimeError("guide not under test")

    monkeypatch.setattr(brain.guide, "build_guide", no_guide)
    agent = brain.Agent(MemoryStore(), notify)
    for chat in ("u@c.us", "u2@c.us", "u3@c.us", "u4@c.us"):  # sessions already woken: the gate is tested elsewhere
        run(agent.sessions.start(chat))
    return agent


def test_ask_then_verdict_then_guided_steps(monkeypatch):
    agent = make_agent(monkeypatch, [ASK, CONFIDENT])

    async def flow():
        r1, c1 = await agent.handle("u@c.us", "my chair wobbles", (b"img", "image/jpeg"))
        assert r1[0].startswith("Can you send a photo") and c1.stage == Stage.DIAGNOSING

        r2, c2 = await agent.handle("u@c.us", "here", (b"img2", "image/jpeg"))
        assert c2.stage == Stage.VERDICT
        assert "🟡" in r2[0] and "Risk" in r2[0]  # safety-critical -> careful DIY
        assert "1️⃣" not in r2[0] and commands(r2) == ["start", "video", "new"]  # the menu is a trailing Choice

        r3, c3 = await agent.handle("u@c.us", "start")
        assert c3.stage == Stage.GUIDING and r3[1].startswith("*Step 1/")

        for _ in range(len(c3.steps) - 1):
            r, c = await agent.handle("u@c.us", "done")
            assert r[0].startswith("*Step")
        r_end, c_end = await agent.handle("u@c.us", "done")
        assert c_end.stage == Stage.DONE and "🎉" in r_end[0]

        r_new, c_new = await agent.handle("u@c.us", "new")
        assert c_new.stage == Stage.DIAGNOSING and not c_new.verdict

    run(flow())


def test_sparks_skip_questions_and_stop(monkeypatch):
    sparks = {**ASK, "item": "extension board", "kb_device": None, "hazards": ["sparks"], "confidence": 0.2}
    agent = make_agent(monkeypatch, [sparks])

    async def flow():
        r, c = await agent.handle("u2@c.us", "it sparked when I plugged in")
        assert "⛔" in r[0] and c.stage == Stage.DONE

    run(flow())


def test_live_command_returns_link(monkeypatch):
    agent = make_agent(monkeypatch, [])

    async def flow():
        r, _ = await agent.handle("u3@c.us", "video")
        assert "/live/" in r[0]

    run(flow())


def test_numbered_start_and_hazard_retriage(monkeypatch):
    sparks_mid = {"reply": "careful", "hazards": ["sparks"], "step_done": False}
    agent = make_agent(monkeypatch, [CONFIDENT, sparks_mid])

    async def flow():
        _, c = await agent.handle("u4@c.us", "chair wobbles", (b"i", "image/jpeg"))
        assert c.stage == Stage.VERDICT
        r, c = await agent.handle("u4@c.us", "1")  # numbered reply == start
        assert c.stage == Stage.GUIDING and r[1].startswith("*Step 1/")
        r, c = await agent.handle("u4@c.us", "it is sparking!")
        assert c.stage == Stage.VERDICT and ("⛔" in r[0] or "🔴" in r[0])

    run(flow())
