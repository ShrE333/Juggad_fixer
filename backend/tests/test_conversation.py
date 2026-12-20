"""Business-number conversation behaviour: per-sender cases, resets, quick replies, PDF guide delivery."""

import asyncio
import time

from app import guide as guide_mod
from app.agent import brain
from app.agent.case import Stage
from app.agent.choices import Choice
from app.store import MemoryStore

KEY = "wa:biz:919800000001@c.us"
ASK = {
    "language": "en-IN", "item": "wooden dining chair", "kb_device": "chair",
    "new_symptoms": ["wobbles"], "hazards": [], "confidence": 0.5,
    "hypotheses": [{"fault": "loose joint", "probability": 0.5}],
    "best_guess": {"fault_description": "Loose joint", "kb_fault": "loose_joint", "access": "external",
                   "skill": "basic", "energy_sources": [], "safety_critical": True},
    "next_question": "Can you send a photo of the joint?",
}
CONFIDENT = {**ASK, "confidence": 0.9, "next_question": None}
EXPERT = {**ASK, "item": "washing machine", "kb_device": None, "confidence": 0.9, "next_question": None,
          "best_guess": {"fault_description": "Drum bearing noise", "access": "sealed_system", "skill": "expert",
                         "energy_sources": ["mains"], "safety_critical": True}}
PDF = b"%PDF-1.4 fake"
NEXT_CAUSE = {"reply": "Sorry! Next suspect: the connection. Is it plugged in firmly?", "next_hypothesis": "loose connection",
              "needs_opening": False, "new_symptoms": [], "hazards": []}


def make(monkeypatch, outputs=(), with_send=True, build=None):
    it = iter(outputs)

    async def fake_json(system, prompt, images=None):
        return next(it)

    async def fake_text(system, prompt, *a, **k):
        return "TRANSLATED " + prompt.split("\n\n", 1)[-1]

    monkeypatch.setattr(brain.llm, "generate_json", fake_json)
    monkeypatch.setattr(brain.llm, "generate_text", fake_text)

    async def default_build(case, photo=None):
        return guide_mod.Guide(title="Fix chair", steps=["Make safe", "Glue joint", "Test it"],
                               pdf=PDF, filename="jugaad-fixer-chair.pdf", caption="Your guide")

    monkeypatch.setattr(brain.guide, "build_guide", build or default_build)
    notes, files = [], []

    async def notify(chat_id, text):
        notes.append((chat_id, text))

    async def send_file(chat_id, data, filename, mime, caption):
        files.append((chat_id, data, filename, mime, caption))
        return True

    agent = brain.Agent(MemoryStore(), notify, send_file if with_send else None)
    agent.notes, agent.files = notes, files
    run(agent.sessions.start(KEY))  # session already woken: the strict gate is tested in test_sessions.py
    return agent


def run(coro):
    return asyncio.run(coro)


def menu(replies) -> Choice:
    return next(r for r in replies if isinstance(r, Choice))


def commands(replies) -> list[str]:
    return [o.command for o in menu(replies).options]


async def settle(agent):
    await asyncio.gather(*agent._tasks)


def test_greeting_gets_welcome(monkeypatch):
    agent = make(monkeypatch)

    async def flow():
        r, c = await agent.handle_message(KEY, "Hello!")
        assert "Jugaad Fixer" in r[0] and "PDF" in r[0] and c.active
        assert c.stage == Stage.DIAGNOSING

    run(flow())


def test_problem_first_message_skips_welcome(monkeypatch):
    agent = make(monkeypatch, [ASK])

    async def flow():
        r, c = await agent.handle_message(KEY, "my chair wobbles", (b"img", "image/jpeg"))
        assert r == ["Can you send a photo of the joint?"]
        assert len(c.image_keys) == 1

    run(flow())


def test_old_case_starts_fresh_keeping_language(monkeypatch):
    agent = make(monkeypatch, [ASK])

    async def flow():
        await agent.handle_message(KEY, "chair wobbles")
        case = await agent.store.get_case(KEY)
        case.language = "hi-IN"
        case.last_active_at = time.time() - 100 * 3600   # beyond case_resume_hours
        await agent.store.save_case(case)
        await agent.sessions.end(KEY, "test")
        r, c = await agent.handle_message(KEY, "jugaad")
        assert c.language == "hi-IN" and c.questions_asked == 0 and "Jugaad Fixer" in r[0]
        assert r[0].startswith("TRANSLATED")

    run(flow())


def test_done_plus_new_photo_resets(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT, ASK])

    async def flow():
        await agent.handle_message(KEY, "chair", (b"a", "image/jpeg"))
        await settle(agent)
        case = await agent.store.get_case(KEY)
        case.stage = Stage.DONE
        await agent.store.save_case(case)
        r, c = await agent.handle_message(KEY, "now my fan", (b"b", "image/jpeg"))
        assert c.stage == Stage.DIAGNOSING and c.verdict is None and len(c.image_keys) == 1

    run(flow())


def test_numbers_diy_stage(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        r, c = await agent.handle_message(KEY, "chair wobbles", (b"a", "image/jpeg"))
        assert c.stage == Stage.VERDICT and commands(r) == ["start", "video", "new"] and "1️⃣" not in r[0]
        assert c.last_choice and c.last_choice["options"][1]["command"] == "video"
        await settle(agent)
        r, c = await agent.handle_message(KEY, "2")
        assert "/live/" in r[0] and c.stage == Stage.VERDICT
        r, c = await agent.handle_message(KEY, "1️⃣")
        assert c.stage == Stage.GUIDING and r[1].startswith("*Step 1/3")  # steps came from the guide
        for _ in range(2):
            r, c = await agent.handle_message(KEY, "1")
        r, c = await agent.handle_message(KEY, "1")
        assert c.stage == Stage.DONE and menu(r).question == "Did it work?"
        assert commands(r) == ["fixed", "still broken", "new"]
        r, c = await agent.handle_message(KEY, "1")
        assert "fixed" in r[0].lower() and c.stage == Stage.DONE
        r, c = await agent.handle_message(KEY, "3")
        assert c.stage == Stage.DIAGNOSING and c.verdict is None

    run(flow())


def test_still_broken_keeps_context(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT, NEXT_CAUSE])

    async def flow():
        await agent.handle_message(KEY, "chair wobbles", (b"a", "image/jpeg"))
        await settle(agent)
        await agent.handle_message(KEY, "1")
        for _ in range(3):
            await agent.handle_message(KEY, "done")
        r, c = await agent.handle_message(KEY, "2")  # option 2 of the "Did it work?" menu = still broken
        assert c.stage == Stage.DIAGNOSING and c.device.item == "wooden dining chair"
        assert "wobbles" in c.symptoms and c.steps == [] and c.verdict is None
        assert r == [NEXT_CAUSE["reply"]] and c.tried_fixes == ["Loose joint"]  # ONE question, a different cause

    run(flow())


def test_numbers_expert_stage(monkeypatch):
    agent = make(monkeypatch, [EXPERT])

    async def flow():
        r, c = await agent.handle_message(KEY, "washer is grinding", (b"a", "image/jpeg"))
        assert c.verdict["tier"] in ("expert", "warranty")
        assert commands(r) == ["video", "new"]
        assert "PDF" not in r[0]
        await settle(agent)
        assert agent.files == [] and c.guide_status == ""
        r, c = await agent.handle_message(KEY, "1")
        assert "/live/" in r[0]
        r, c = await agent.handle_message(KEY, "2")
        assert c.verdict is None and c.stage == Stage.DIAGNOSING

    run(flow())


def test_diy_verdict_sends_pdf_and_syncs_steps(monkeypatch):
    seen = {}

    async def build(case, photo=None):
        seen["photo"] = photo
        return guide_mod.Guide("t", ["A", "B", "C"], PDF, "g.pdf", "cap")

    agent = make(monkeypatch, [CONFIDENT], build=build)

    async def flow():
        r, c = await agent.handle_message(KEY, "chair wobbles", (b"\x89PNG\r\n\x1a\nxx", "image/png"))
        assert "📄" in r[0]
        await settle(agent)
        assert agent.files == [(KEY, PDF, "g.pdf", "application/pdf", "cap")]
        assert seen["photo"][1] == "image/png"
        c = await agent.store.get_case(KEY)
        assert c.steps == ["A", "B", "C"] and c.guide_status == "sent"
        assert await agent.store.get_media(c.guide_key) == PDF

    run(flow())


def test_no_send_file_still_stores_pdf(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT], with_send=False)

    async def flow():
        await agent.handle_message(KEY, "chair wobbles")
        await settle(agent)
        c = await agent.store.get_case(KEY)
        assert c.guide_key and await agent.store.get_media(c.guide_key) == PDF and c.guide_status == "sent"
        assert agent.notes == []

    run(flow())


def test_send_failure_falls_back_to_link(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def bad_send(*a):
        return False

    async def url(key, ttl_s=0):
        return "https://s3/x.pdf"

    agent.send_file = bad_send
    monkeypatch.setattr(agent.store, "media_url", url)

    async def flow():
        await agent.handle_message(KEY, "chair wobbles")
        await settle(agent)
        assert any("https://s3/x.pdf" in t for _, t in agent.notes)

    run(flow())


def test_build_failure_marks_failed_and_apologises(monkeypatch):
    async def boom(case, photo=None):
        raise RuntimeError("bedrock down")

    agent = make(monkeypatch, [CONFIDENT], build=boom)

    async def flow():
        await agent.handle_message(KEY, "chair wobbles")
        await settle(agent)
        c = await agent.store.get_case(KEY)
        assert c.guide_status == "failed" and c.stage == Stage.VERDICT
        assert agent.notes and "couldn't make the PDF" in agent.notes[0][1] and agent.files == []
        offer = agent.notes[1][1]
        assert isinstance(offer, Choice) and [o.command for o in offer.options] == ["start"]

    run(flow())


def test_pdf_command_resends_and_rebuilds(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        await agent.handle_message(KEY, "chair wobbles")
        await settle(agent)
        assert len(agent.files) == 1
        await agent.handle_message(KEY, "pdf")
        await settle(agent)
        assert len(agent.files) == 2 and agent.files[1][1] == PDF
        # lose the stored PDF -> rebuild
        c = await agent.store.get_case(KEY)
        agent.store._media.pop(c.guide_key)
        await agent.handle_message(KEY, "guide")
        await settle(agent)
        assert len(agent.files) == 3

    run(flow())
