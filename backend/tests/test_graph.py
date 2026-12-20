"""The conversation graph (understand -> route -> diagnose | converse | guide | troubleshoot_next | triage).

Replays the real wireless-mouse transcript that exposed the old rigid state machine, with every LLM call scripted.
"""

import asyncio
import time
from collections import defaultdict, deque

import pytest

from app import guide as guide_mod
from app.agent import brain, graph, prompts
from app.agent.case import Case, Hypothesis, Stage
from app.agent.choices import Choice
from app.ai import llm
from app.store import MemoryStore

KEY = "wa:biz:919800000002@c.us"
IMG = (b"img", "image/jpeg")
PDF = b"%PDF-1.4 fake"


def bg(desc, access="external", **kw):
    return {"fault_description": desc, "kb_fault": None, "access": access, "skill": "basic",
            "energy_sources": [], "safety_critical": False, **kw}


def diag(question, confidence=0.3, desc="Receiver not paired", **kw):
    return {"language": "en-IN", "item": "wireless mouse", "kb_device": None, "new_symptoms": ["not working with new battery"],
            "hazards": [], "confidence": confidence, "hypotheses": [{"fault": desc, "probability": confidence}],
            "best_guess": bg(desc), "next_question": question, **kw}


Q1 = "Did you plug in the small USB receiver into your computer? *Send a photo of the bottom side* so I can check the sensor and battery cover."
ASK1 = diag(Q1)
ASK2 = diag("Can you send a close-up photo of the battery compartment showing the metal contacts?")
ASK3 = diag("Does the LED on the bottom light up when you move it?")
VERDICT = diag(None, 0.9, "Dirty battery contacts")


def understand(intent, reply="", informative=None, **kw):
    informative = intent in ("new_info", "question", "still_broken") if informative is None else informative
    return {"intent": intent, "reply": reply, "is_informative": informative, "new_symptoms": [], "hazards": [], **kw}


def trouble(reply, hyp="receiver pairing", needs_opening=False, **kw):
    return {"reply": reply, "next_hypothesis": hyp, "needs_opening": needs_opening, "new_symptoms": [], "hazards": [], **kw}


class Rig:
    """A scripted LLM + a recording agent. Queues are per prompt kind; every call is logged."""

    def __init__(self, monkeypatch):
        self.q = defaultdict(deque)
        self.calls: list[tuple[str, str, bool]] = []
        self.builds = 0
        self.fail_vision = False
        self.notes, self.files = [], []

        async def fake_json(system, prompt, images=None, video=None):
            kind = {prompts.UNDERSTAND_SYSTEM: "understand", prompts.TROUBLESHOOT_SYSTEM: "trouble",
                    prompts.GUIDE_SYSTEM: "guide", prompts.STEPS_SYSTEM: "steps"}.get(system, "diagnose")
            self.calls.append((kind, prompt, bool(images)))
            if images and self.fail_vision:
                raise llm.AllProvidersFailed("every vision provider failed")
            return self.q[kind].popleft()

        async def fake_text(system, prompt, *a, **k):
            return "TRANSLATED " + prompt.split("\n\n", 1)[-1]

        async def build(case, photo=None):
            self.builds += 1
            return guide_mod.Guide("Fix mouse", ["Make safe", "Clean the contacts", "Test it"], PDF, "mouse.pdf", "Your guide")

        async def notify(chat_id, message):
            self.notes.append((chat_id, message))

        async def send_file(chat_id, data, filename, mime, caption):
            self.files.append((chat_id, filename))
            return True

        monkeypatch.setattr(brain.llm, "generate_json", fake_json)
        monkeypatch.setattr(brain.llm, "generate_text", fake_text)
        monkeypatch.setattr(brain.guide, "build_guide", build)
        self.agent = brain.Agent(MemoryStore(), notify, send_file)

    def script(self, **queues):
        for kind, items in queues.items():
            self.q[kind].extend(items)
        return self

    async def say(self, text, image=None):
        r, c = await self.agent.handle_message(KEY, text, image)
        await asyncio.gather(*self.agent._tasks)
        return r, c

    @property
    def kinds(self):
        return [k for k, _, _ in self.calls]


def run(coro):
    return asyncio.run(coro)


def texts(replies):
    return [r for r in replies if isinstance(r, str)]


def menu(replies) -> Choice:
    return next(r for r in replies if isinstance(r, Choice))


def commands(replies):
    return [o.command for o in menu(replies).options]


async def wake(rig, text="jugaad"):
    await rig.agent.sessions.start(KEY)
    return await rig.agent.handle_message(KEY, text)


# --------------------------------------------------------------------------- pure helpers
def test_one_question_keeps_only_the_first_ask():
    assert graph.one_question(Q1) == "Did you plug in the small USB receiver into your computer?"
    assert graph.one_question("Is it new? Does it click? Any smell?") == "Is it new?"
    assert graph.one_question("Send a photo of the label. Is it new?") == "Send a photo of the label."
    ok = "Can you send a photo of the joint?"
    assert graph.one_question(ok) == ok and graph.one_question("Does it hum?") == "Does it hum?"
    assert graph.one_question(None) == "" and graph.one_question("   ") == ""
    note = "The belt looks worn. Does it slip when you start it?"
    assert graph.one_question(note) == note   # context sentence + ONE question is fine


def test_real_item_and_sanitising():
    for bad in (None, "", " ", "unknown", "Unknown", "item", "?", "None"):
        assert graph.real_item(bad) == ""
        assert graph.item_or(bad, "your item") == "your item"
    assert graph.real_item(" wireless mouse ") == "wireless mouse"


def test_signature_dedup_rules():
    base = "diy|loose_joint|loose joint"
    assert graph.same_verdict(base, "diy|loose_joint|chair leg joint is loose")      # same playbook fault
    assert graph.same_verdict("diy||dirty battery contacts", "diy||battery contacts dirty")  # same words
    assert not graph.same_verdict("diy||dirty battery contacts", "diy||receiver not paired")
    assert not graph.same_verdict(base, "expert|loose_joint|loose joint")             # different tier
    assert not graph.same_verdict("", base) and not graph.same_verdict(base, "")


def test_parse_understanding_is_forgiving():
    u = graph.parse_understanding({"intent": "banana", "is_informative": False, "hazards": ["sparks", "nonsense"]})
    assert u.intent == "smalltalk" and u.hazards == ["sparks"]
    assert graph.parse_understanding({"intent": "banana"}).intent == "new_info"
    assert graph.parse_understanding({"intent": "want_pdf", "reply": " ok "}).reply == "ok"


def test_resumable_needs_real_progress():
    now = time.time()

    def case(**kw):
        c = Case(chat_id=KEY, last_active_at=now - 60, **kw)
        c.add_turn("user", "my mouse is dead")
        return c

    c = case()
    c.device.item = "unknown"
    assert not graph.resumable(c, now, 72)                         # nothing real yet
    c.hypotheses = [Hypothesis(fault_key="dead battery", probability=0.4)]
    assert graph.resumable(c, now, 72)                              # a hypothesis is enough
    c = case()
    c.device.item = "wireless mouse"
    assert graph.resumable(c, now, 72)
    c.last_active_at = now - 100 * 3600
    assert not graph.resumable(c, now, 72)                          # too old
    c.last_active_at, c.stage = now, Stage.DONE
    assert not graph.resumable(c, now, 72)                          # finished
    fresh = Case(chat_id=KEY, last_active_at=now)
    fresh.device.item = "wireless mouse"
    assert not graph.resumable(fresh, now, 72)                      # the user never said anything


# --------------------------------------------------------------------------- resume
def test_empty_or_unknown_case_is_not_resumed(monkeypatch):
    rig = Rig(monkeypatch)

    async def flow():
        stale = Case(chat_id=KEY, last_active_at=time.time(), language="en-IN")
        stale.device.item = "unknown"
        stale.add_turn("user", "hello?")
        await rig.agent.store.save_case(stale)
        r, c = await wake(rig, "jugaad")
        assert "continue" not in r[0].lower() and "unknown" not in r[0].lower()
        assert "Jugaad Fixer" in r[0] and c.case_id != stale.case_id    # the welcome card, a fresh case

    run(flow())


def test_resume_says_where_we_were_and_hides_unknown(monkeypatch):
    rig = Rig(monkeypatch).script(diagnose=[ASK1])

    async def flow():
        await wake(rig)
        await rig.say("my mouse is dead", IMG)
        await rig.agent.sessions.end(KEY, "timeout")
        r, c = await rig.agent.handle_message(KEY, "Hi jugaad")
        assert "continue with your *wireless mouse*" in r[0]
        assert "We were checking _receiver not paired_" in r[0] and "USB receiver" in r[0]
        assert "unknown" not in r[0].lower() and c.stage == Stage.DIAGNOSING

    run(flow())


# --------------------------------------------------------------------------- diagnose: one question, no forced verdict
def test_single_question_per_turn(monkeypatch):
    rig = Rig(monkeypatch).script(diagnose=[ASK1])

    async def flow():
        await wake(rig)
        r, c = await rig.say("This mouse is not working even with new battery cell", IMG)
        assert r == ["Did you plug in the small USB receiver into your computer?"]
        assert c.history[-1].text == r[0] and c.questions_asked == 1

    run(flow())


def test_vision_failure_answers_from_text_with_a_note(monkeypatch):
    rig = Rig(monkeypatch).script(diagnose=[ASK1, ASK3])

    async def flow():
        await wake(rig)
        await rig.say("my mouse is dead", IMG)
        rig.fail_vision = True
        r, c = await rig.say("here is the bottom", IMG)
        assert len(r) == 1 and r[0].startswith("📷 I couldn't open that photo just now, but ")
        assert "does the led on the bottom light up" in r[0].lower() and c.stage == Stage.DIAGNOSING
        retry = rig.calls[-1]
        assert retry[2] is False and "could not see" in retry[1]        # the retry is text-only, with the note
        assert len(c.image_keys) == 2                                   # the photo itself is still stored

    run(flow())


def test_vision_failure_then_text_failure_still_raises(monkeypatch):
    rig = Rig(monkeypatch)

    async def flow():
        await wake(rig)

        async def dead(*a, **k):
            raise llm.AllProvidersFailed("everything is down")

        monkeypatch.setattr(brain.llm, "generate_json", dead)
        with pytest.raises(llm.AllProvidersFailed):   # the channel turns this into the "overloaded" message
            await rig.agent.handle_message(KEY, "my mouse", IMG)

    run(flow())


def test_vision_failure_on_a_confident_verdict_prefixes_a_note_message(monkeypatch):
    rig = Rig(monkeypatch).script(diagnose=[VERDICT])

    async def flow():
        await wake(rig)
        rig.fail_vision = True
        r, c = await rig.say("mouse dead, contacts look green", IMG)
        assert r[0].startswith("📷 I couldn't open that photo just now, but") and "🟢" in r[1]
        assert c.stage == Stage.VERDICT

    run(flow())


def test_hello_mid_diagnosis_is_chat_not_a_verdict(monkeypatch):
    reask = "Hi! We're still working out why the mouse is dead. Did the receiver go into a USB port on the computer?"
    rig = Rig(monkeypatch).script(diagnose=[ASK1], understand=[understand("smalltalk", reask, False)])

    async def flow():
        await wake(rig)
        _, c1 = await rig.say("mouse is dead", IMG)
        r, c = await rig.say("Hello")
        assert r == [reask]
        assert c.questions_asked == c1.questions_asked == 1       # nothing was counted
        assert c.stage == Stage.DIAGNOSING and c.verdict is None
        assert rig.kinds.count("diagnose") == 1 and rig.builds == 0
        assert r[0] != Q1                                         # never the old question verbatim
        # a content-free message must not eat the question budget, even many times in a row
        for _ in range(5):
            rig.q["understand"].append(understand("smalltalk", reask, False))
            r, c = await rig.say("Listen to me")
        assert c.questions_asked == 1 and c.verdict is None

    run(flow())


def test_informative_answer_goes_to_diagnose_and_counts(monkeypatch):
    rig = Rig(monkeypatch).script(
        diagnose=[ASK1, ASK2], understand=[understand("new_info", "", True)])

    async def flow():
        await wake(rig)
        await rig.say("mouse is dead", IMG)
        r, c = await rig.say("Yes I did")
        assert r == ["Can you send a close-up photo of the battery compartment showing the metal contacts?"]
        assert c.questions_asked == 2 and rig.kinds == ["diagnose", "understand", "diagnose"]

    run(flow())


def test_bare_number_and_yes_no_skip_the_understand_call(monkeypatch):
    rig = Rig(monkeypatch).script(diagnose=[ASK1, ASK2, ASK3])

    async def flow():
        await wake(rig)
        await rig.say("mouse is dead", IMG)
        await rig.say("2")       # "how many blinks?" -> an answer, not a menu pick: no menu is open
        await rig.say("yes")
        assert rig.kinds == ["diagnose"] * 3

    run(flow())


# --------------------------------------------------------------------------- after the verdict: no repeats
async def to_verdict(rig):
    await wake(rig)
    await rig.say("mouse is dead", IMG)
    return await rig.say("battery contacts look dirty")


def verdict_rig(monkeypatch):
    return Rig(monkeypatch).script(diagnose=[ASK1, VERDICT], understand=[understand("new_info")])


def test_verdict_card_has_a_trailing_choice_and_the_pdf_goes_once(monkeypatch):
    rig = verdict_rig(monkeypatch)

    async def flow():
        r, c = await to_verdict(rig)
        assert c.stage == Stage.VERDICT and "🟢" in r[0] and "Dirty battery contacts" in r[0]
        assert "1️⃣" not in r[0] and "What next?" not in r[0]
        assert isinstance(r[-1], Choice) and commands(r) == ["start", "video", "new"]
        assert rig.builds == 1 and len(rig.files) == 1 and c.verdict_signature.startswith("diy|")
        assert c.guide_signature == c.verdict_signature

    run(flow())


def test_listen_to_me_after_verdict_is_a_short_reply_only(monkeypatch):
    rig = verdict_rig(monkeypatch)
    rig.script(understand=[understand("smalltalk", "I'm listening - tell me what's on your mind.", False)])

    async def flow():
        _, c0 = await to_verdict(rig)
        r, c = await rig.say("Listen to me")
        assert r == ["I'm listening - tell me what's on your mind."]
        assert rig.builds == 1 and len(rig.files) == 1             # no new PDF
        assert c.stage == Stage.VERDICT and c.verdict_at == c0.verdict_at

    run(flow())


def test_question_after_verdict_does_not_resend_the_card(monkeypatch):
    rig = verdict_rig(monkeypatch)
    rig.script(understand=[understand("question", "Isopropyl alcohol on a cotton bud works best.")])

    async def flow():
        await to_verdict(rig)
        r, c = await rig.say("what should I clean the contacts with?")
        assert r == ["Isopropyl alcohol on a cotton bud works best."] and rig.kinds[-1] == "understand"
        assert rig.builds == 1 and len(rig.files) == 1

    run(flow())


def test_want_pdf_resends_without_rebuilding(monkeypatch):
    rig = verdict_rig(monkeypatch)
    rig.script(understand=[understand("want_pdf", "")])

    async def flow():
        await to_verdict(rig)
        r, c = await rig.say("send me the guide again")
        assert "Sending your repair guide again" in r[0]
        assert len(rig.files) == 2 and rig.builds == 1

    run(flow())


def test_want_steps_and_want_video(monkeypatch):
    rig = verdict_rig(monkeypatch)
    rig.script(understand=[understand("want_video"), understand("want_steps")])

    async def flow():
        await to_verdict(rig)
        r, c = await rig.say("can we do a video call")
        assert "/live/" in r[0] and c.stage == Stage.VERDICT
        r, c = await rig.say("ok tell me the steps here")
        assert c.stage == Stage.GUIDING and r[1].startswith("*Step 1/3") and isinstance(r[-1], Choice)
        assert commands(r) == ["next", "video", "new"]

    run(flow())


def test_same_signature_rediagnosis_sends_no_card_and_no_pdf(monkeypatch):
    again = diag(None, 0.92, "Battery contacts dirty")          # same words, same tier
    rig = verdict_rig(monkeypatch)
    rig.script(diagnose=[again], understand=[understand("new_info")])

    async def flow():
        _, c0 = await to_verdict(rig)
        r, c = await rig.say("the contacts have a white crust on them")
        assert len(r) == 1 and r[0].startswith("That fits what I found") and "Risk" not in r[0]
        assert not any(isinstance(x, Choice) for x in r)
        assert rig.builds == 1 and len(rig.files) == 1
        assert c.verdict_at == c0.verdict_at and c.stage == Stage.VERDICT
        # the repair record was not re-created or re-scheduled either
        assert len((await rig.agent.store.get_profile(KEY)).repairs) == 1

    run(flow())


def test_materially_different_rediagnosis_sends_a_new_card_and_pdf(monkeypatch):
    other = diag(None, 0.9, "Worn out sensor", best_guess=bg("Worn out sensor", "internal_live", skill="specialist",
                                                              energy_sources=["mains_electricity"]))
    rig = verdict_rig(monkeypatch)
    rig.script(diagnose=[other], understand=[understand("new_info")])

    async def flow():
        _, c0 = await to_verdict(rig)
        r, c = await rig.say("it also sparks when I plug the charger")
        assert "Worn out sensor" in r[0] and c.verdict_at > c0.verdict_at and c.verdict_signature != c0.verdict_signature
        assert commands(r) == ["video", "new"] and rig.builds == 1   # an expert verdict: no PDF

    run(flow())


def test_new_hazard_from_understand_is_always_retriaged(monkeypatch):
    rig = verdict_rig(monkeypatch)
    rig.script(understand=[understand("smalltalk", "ok", False, hazards=["smoke_or_fire"])])

    async def flow():
        await to_verdict(rig)
        r, c = await rig.say("oh, it is smoking a bit")
        assert "⛔" in r[0] and c.stage == Stage.DONE and "smoke_or_fire" in c.hazards
        assert not any(isinstance(x, Choice) for x in r)

    run(flow())


def test_new_problem_intent_starts_a_fresh_case(monkeypatch):
    fan = {**diag("Does the fan hum?"), "item": "table fan"}
    rig = verdict_rig(monkeypatch)
    rig.script(diagnose=[fan], understand=[understand("new_problem")])

    async def flow():
        _, c0 = await to_verdict(rig)
        r, c = await rig.say("actually my table fan is making noise")
        assert r == ["Does the fan hum?"] and c.case_id != c0.case_id and c.verdict is None and c.tried_fixes == []

    run(flow())


def test_end_intent_ends_the_session(monkeypatch):
    rig = verdict_rig(monkeypatch)
    rig.script(understand=[understand("end", "", False)])

    async def flow():
        await to_verdict(rig)
        r, _ = await rig.say("that's all, thanks")
        assert "Session ended" in r[0] and not await rig.agent.sessions.is_active(KEY)

    run(flow())


# --------------------------------------------------------------------------- troubleshoot_next
def test_still_not_working_moves_to_the_next_hypothesis(monkeypatch):
    nxt = trouble("Okay, the contacts are fine. Next I suspect the receiver pairing - can you try another USB port?")
    rig = verdict_rig(monkeypatch).script(trouble=[nxt])

    async def flow():
        _, c0 = await to_verdict(rig)
        r, c = await rig.say("Still not working give me homemade fix")
        assert r == [nxt["reply"]]                                   # ONE question, no card, no menu
        assert rig.kinds[-1] == "trouble" and rig.kinds.count("understand") == 1   # the keyword shortcut skipped the LLM
        assert rig.builds == 1 and len(rig.files) == 1               # no second PDF
        assert c.tried_fixes == ["Dirty battery contacts"] and c.fix_rounds == 1
        assert c.fault_description == "receiver pairing" and c.hypotheses[0].fault_key == "receiver pairing"
        assert c.stage == Stage.DIAGNOSING and c.verdict is None and c.verdict_signature == c0.verdict_signature
        assert "Already tried" in c.summary() and "Dirty battery contacts" in rig.calls[-1][1]
        rec = (await rig.agent.store.get_profile(KEY)).find(c.case_id)
        assert rec.outcome == "still_broken"

    run(flow())


def test_after_two_failed_rounds_it_retriages(monkeypatch):
    r1 = trouble("Contacts are fine. Try another USB port?")
    r2 = trouble("Pairing did not help either.", "faulty sensor board",
                 best_guess=bg("Faulty optical sensor board", "internal_live", skill="specialist", energy_sources=["lithium_battery"]))
    rig = verdict_rig(monkeypatch).script(trouble=[r1, r2])

    async def flow():
        await to_verdict(rig)
        r, c = await rig.say("still not working")
        assert len(r) == 1 and c.stage == Stage.DIAGNOSING
        r, c = await rig.say("still not working, other port too")
        card = r[0]
        assert "🔴" in card and "Faulty optical sensor board" in card            # expert verdict
        assert "Home checks didn't solve it" in card and "Dirty battery contacts" in card  # with the reasons
        assert commands(r) == ["video", "new"]
        assert c.stage == Stage.VERDICT and c.fix_rounds == 2
        assert c.tried_fixes == ["Dirty battery contacts", "receiver pairing"]
        assert rig.builds == 1                                                    # expert: no new PDF

    run(flow())


def test_needs_opening_retriages_immediately(monkeypatch):
    opened = trouble("The remaining cause is inside.", "worn switch", needs_opening=True,
                     best_guess=bg("Worn click switch", "open_casing"))
    rig = verdict_rig(monkeypatch).script(trouble=[opened])

    async def flow():
        await to_verdict(rig)
        r, c = await rig.say("still not working")
        assert "Worn click switch" in r[0] and "Home checks didn't solve it" in r[0] and c.fix_rounds == 1
        assert c.verdict["tier"] in ("diy_careful", "expert", "warranty")

    run(flow())


def test_still_broken_menu_option_runs_troubleshoot(monkeypatch):
    rig = verdict_rig(monkeypatch).script(trouble=[trouble("Let's check the receiver. Is the little LED on it blinking?")])

    async def flow():
        await to_verdict(rig)
        await rig.say("start")                       # steps in chat
        for _ in range(3):
            r, c = await rig.say("1")                # option 1 of the "Done with this step?" menu = next
        assert menu(r).question == "Did it work?" and commands(r) == ["fixed", "still broken", "new"]
        r, c = await rig.say("2")                    # option 2 of the menu the user just saw
        assert r == ["Let's check the receiver. Is the little LED on it blinking?"] and c.stage == Stage.DIAGNOSING

    run(flow())


def test_still_broken_while_guiding_goes_to_troubleshoot(monkeypatch):
    rig = verdict_rig(monkeypatch).script(trouble=[trouble("Okay, which step failed?")])

    async def flow():
        await to_verdict(rig)
        await rig.say("start")
        r, c = await rig.say("I did the cleaning, it still doesn't work")
        assert r == ["Okay, which step failed?"] and c.stage == Stage.DIAGNOSING and c.steps == []

    run(flow())


# --------------------------------------------------------------------------- menus
def test_typed_number_maps_to_the_last_menu_offered(monkeypatch):
    rig = verdict_rig(monkeypatch)

    async def flow():
        r, c = await to_verdict(rig)
        assert c.last_choice["options"][1] == {"label": "Live video call", "command": "video"}
        r, c = await rig.say("2")
        assert "/live/" in r[0] and c.stage == Stage.VERDICT
        r, c = await rig.say("1️⃣")
        assert c.stage == Stage.GUIDING and c.last_choice["question"] == "Done with this step?"
        r, c = await rig.say("3")                     # option 3 of THIS menu is "New problem"
        assert c.verdict is None and c.stage == Stage.DIAGNOSING

    run(flow())


def test_a_plain_question_clears_the_menu_so_numbers_are_answers(monkeypatch):
    rig = Rig(monkeypatch).script(diagnose=[ASK1, ASK2])

    async def flow():
        await wake(rig)
        _, c = await rig.say("mouse is dead", IMG)
        assert c.last_choice is None
        r, c = await rig.say("2")
        assert r == [ASK2["next_question"]] and c.stage == Stage.DIAGNOSING     # not "option 2" of anything

    run(flow())


def test_poll_commands_arrive_as_typed_words(monkeypatch):
    rig = verdict_rig(monkeypatch).script(trouble=[trouble("Is the LED on the receiver blinking?")])

    async def flow():
        await to_verdict(rig)
        r, c = await rig.say("video")                 # a tap on "Live video call"
        assert "/live/" in r[0]
        r, c = await rig.say("pdf")                   # a typed or tapped "pdf"
        assert len(rig.files) == 2 and rig.builds == 1
        r, c = await rig.say("still broken")          # a tap on "Still broken"
        assert r == ["Is the LED on the receiver blinking?"]

    run(flow())


def test_followup_choice_answers_pass_the_gate(monkeypatch):
    rig = verdict_rig(monkeypatch)

    async def flow():
        _, case = await to_verdict(rig)
        await rig.agent.sessions.end(KEY, "timeout")
        c = await rig.agent.store.get_case(KEY)
        c.last_active_at = time.time() - 3600
        await rig.agent.store.save_case(c)
        await rig.agent.followups.handle_due(KEY, case.case_id, 1, case.verdict_at)
        text, ask = rig.notes[-2][1], rig.notes[-1][1]
        assert isinstance(ask, Choice) and [o.command for o in ask.options] == ["fixed it", "still broken", "need help"]
        assert "Checking in about your *wireless mouse*" in text
        assert not await rig.agent.accepts(KEY, "still broken?!", False)
        for cmd in ask.options:
            assert await rig.agent.accepts(KEY, cmd.command, False)
        r, c = await rig.agent.handle_message(KEY, "still broken")
        assert "Sorry to hear that" in r[0] and c.stage == Stage.DIAGNOSING
        assert (await rig.agent.store.get_profile(KEY)).find(case.case_id).outcome == "still_broken"

    run(flow())


# --------------------------------------------------------------------------- the whole transcript
def test_wireless_mouse_transcript(monkeypatch):
    rig = Rig(monkeypatch).script(
        diagnose=[ASK1, ASK2, ASK3, VERDICT],
        understand=[understand("new_info"),                                       # "Yes I did"
                    understand("smalltalk", "Hi! Still on the mouse: does the LED on its bottom light when you move it?", False),
                    # "the LED is dead and the contacts look green": 9 words mid-diagnosis -> no understand call
                    understand("smalltalk", "I'm listening. Say *start* for the steps or ask me anything.", False)],
        trouble=[trouble("Fair enough, so the contacts are fine. Does the receiver have a blinking light?")],
    )

    async def flow():
        agent = rig.agent
        r, c = await wake(rig, "jugaad")
        assert "Jugaad Fixer" in r[0] and "unknown" not in r[0].lower()                 # fresh welcome, no bogus resume

        r, c = await rig.say("This mouse is not working even with new battery cell", IMG)
        assert r == ["Did you plug in the small USB receiver into your computer?"]      # one question

        r, c = await rig.say("Yes I did")
        assert r == [ASK2["next_question"]]

        rig.fail_vision = True
        r, c = await rig.say("(photo of the bottom)", IMG)                             # vision providers down
        assert r[0].startswith("📷 I couldn't open that photo just now, but") and len(r) == 1
        rig.fail_vision = False

        await agent.sessions.end(KEY, "timeout")                                       # 15 quiet minutes
        r, c = await agent.handle_message(KEY, "Hi jugaad")
        assert "continue with your *wireless mouse*" in r[0] and "We were checking" in r[0]

        r, c = await rig.say("Hello")
        assert r[0].startswith("Hi! Still on the mouse") and c.verdict is None and c.stage == Stage.DIAGNOSING

        r, c = await rig.say("the LED is dead and the contacts look green")
        assert "🟢" in r[0] and rig.builds == 1 and len(rig.files) == 1                 # the verdict, once
        assert commands(r) == ["start", "video", "new"]

        r, c = await rig.say("Listen to me")
        assert r == ["I'm listening. Say *start* for the steps or ask me anything."]
        assert rig.builds == 1 and len(rig.files) == 1                                 # no second card or PDF

        r, c = await rig.say("Still not working give me homemade fix")
        assert r == ["Fair enough, so the contacts are fine. Does the receiver have a blinking light?"]
        assert rig.builds == 1 and len(rig.files) == 1                                 # not a third PDF

        r, c = await rig.say("Stop")
        assert "Session ended" in r[0] and not await agent.sessions.is_active(KEY)

    run(flow())


def test_unknown_item_never_shows_in_user_copy(monkeypatch):
    nameless = {**VERDICT, "item": None}
    rig = Rig(monkeypatch).script(diagnose=[nameless])

    async def flow():
        await wake(rig)
        r, c = await rig.say("it is broken")
        assert "unknown" not in r[0].lower() and "_your item_" in r[0]
        assert (await rig.agent.store.get_profile(KEY)).repairs[0].item == ""      # nothing bogus is remembered
        await rig.agent.handle_message(KEY, "stop")
        assert "your *" not in rig.agent._farewell(c)                               # no "your *item*" either

    run(flow())
