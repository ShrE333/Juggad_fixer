"""WhatsApp follow-ups: timing, both schedulers, sending rules, reply handling, opt-out."""

import json
import re
import time
from datetime import datetime

from app.agent import followups as fu
from app.agent.case import Stage
from app.agent.choices import Choice
from app.agent.memory import RepairRecord
from test_conversation import CONFIDENT, EXPERT, KEY, make, run

IST = fu.get_tz("Asia/Kolkata")
IMG = (b"img", "image/jpeg")


SMALLTALK = {"intent": "smalltalk", "reply": "Anytime!", "is_informative": False, "new_symptoms": [], "hazards": []}


def check_in(agent) -> tuple[str, Choice]:
    """The last follow-up we sent: its text and the tap-to-answer menu right after it."""
    *_, (_, text), (_, menu) = agent.notes
    assert isinstance(menu, Choice) and isinstance(text, str)
    return text, menu


def ist(y, mo, d, h, mi=0) -> float:
    return datetime(y, mo, d, h, mi, tzinfo=IST).timestamp()


def at(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, IST)


# ---------------------------------------------------------------- timing
def test_window_shifts_late_evening_to_next_morning():
    out = at(fu.shift_into_window(ist(2026, 3, 12, 23, 30), IST, (9, 21)))
    assert (out.day, out.hour, out.minute) == (13, 9, 0)


def test_window_shifts_across_month_end():
    out = at(fu.shift_into_window(ist(2026, 3, 31, 22), IST, (9, 21)))
    assert (out.month, out.day, out.hour) == (4, 1, 9)


def test_window_shifts_early_morning_same_day():
    out = at(fu.shift_into_window(ist(2026, 3, 12, 7), IST, (9, 21)))
    assert (out.day, out.hour) == (12, 9)


def test_window_keeps_daytime_and_end_is_exclusive():
    assert fu.shift_into_window(ist(2026, 3, 12, 14, 15), IST, (9, 21)) == ist(2026, 3, 12, 14, 15)
    assert at(fu.shift_into_window(ist(2026, 3, 12, 21), IST, (9, 21))).day == 13


def test_parse_settings():
    assert fu.parse_days("1, 3,7") == [1, 3, 7] and fu.parse_days("junk") == [1, 3, 7]
    assert fu.parse_window("8-20") == (8, 20) and fu.parse_window("bad") == (9, 21)


def test_due_time_lands_in_window():
    d1 = at(fu.due_time(ist(2026, 3, 12, 23, 40), 1))
    assert (d1.day, d1.hour) == (14, 9)  # 23:40 + 1 day = 23:40 on the 13th -> 09:00 on the 14th


# ---------------------------------------------------------------- helpers
def verdict_flow(agent, key=KEY):
    return agent.handle_message(key, "chair wobbles", IMG)


async def pending(agent):
    return json.loads(await agent.store.kv_get("followups:pending") or "[]")


async def idle(agent):
    """Pretend the user has been quiet for an hour (so a follow-up may be sent)."""
    c = await agent.store.get_case(KEY)
    c.last_active_at = time.time() - 3600
    await agent.store.save_case(c)


async def send_followup(agent, case, day=1):
    await idle(agent)
    await agent.sessions.end(KEY, "test")  # days later: the chat session is long over, the tap alone must be accepted
    await agent.followups.handle_due(KEY, case.case_id, day, case.verdict_at)


# ---------------------------------------------------------------- in-app scheduler
def test_verdict_schedules_three_followups(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        _, case = await verdict_flow(agent)
        items = await pending(agent)
        assert [i["day"] for i in items] == [1, 3, 7] and {i["repair_id"] for i in items} == {case.case_id}
        for i in items:
            assert 9 <= at(i["due_at"]).hour < 21 and i["due_at"] > time.time() and i["v"] == case.verdict_at

    run(flow())


def test_no_followups_for_non_whatsapp_or_stop_or_optout(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT, {**CONFIDENT, "hazards": ["smoke_or_fire"]}, CONFIDENT])

    async def flow():
        await agent.sessions.start("u@c.us")
        await verdict_flow(agent, "u@c.us")
        assert await pending(agent) == []
        await agent.handle_message(KEY, "it is smoking", IMG)
        assert await pending(agent) == []
        await agent.handle_message(KEY, "stop reminders")
        await agent.handle_message(KEY, "new")
        await verdict_flow(agent)
        assert await pending(agent) == []

    run(flow())


def test_run_once_fires_due_and_sends_day1(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        _, case = await verdict_flow(agent)
        await idle(agent)
        sched = agent.followups.scheduler
        assert await sched.run_once(agent.followups.handle_due, now=time.time()) == 0
        assert await sched.run_once(agent.followups.handle_due, now=time.time() + 2 * 86400) == 1
        text, menu = check_in(agent)
        assert agent.notes[-1][0] == KEY and "about your *wooden dining chair* repair" in text
        assert menu.question == "How did the repair go?"
        assert [o.command for o in menu.options] == ["fixed it", "still broken", "need help"]
        prof = await agent.store.get_profile(KEY)
        assert prof.pending_followup["repair_id"] == case.case_id and prof.pending_followup["day"] == 1
        assert [i["day"] for i in await pending(agent)] == [3, 7]

    run(flow())


def test_postpones_when_user_is_mid_conversation(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        _, case = await verdict_flow(agent)  # last_active_at = now, stage VERDICT
        n = len(agent.notes)
        await agent.followups.handle_due(KEY, case.case_id, 1, case.verdict_at)
        assert len(agent.notes) == n
        d1 = [i for i in await pending(agent) if i["day"] == 1][0]
        assert 1.5 * 3600 < d1["due_at"] - time.time() < 14 * 3600 and 9 <= at(d1["due_at"]).hour < 21

    run(flow())


def test_sends_when_case_done_even_if_recent(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        _, case = await verdict_flow(agent)
        c = await agent.store.get_case(KEY)
        c.stage = Stage.DONE
        await agent.store.save_case(c)
        await agent.followups.handle_due(KEY, case.case_id, 1, case.verdict_at)
        assert "Checking in about your *wooden dining chair*" in check_in(agent)[0]

    run(flow())


def test_skips_opted_out_missing_and_superseded(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        _, case = await verdict_flow(agent)
        await idle(agent)
        n = len(agent.notes)
        await agent.followups.handle_due(KEY, "nope", 1)                              # repair gone
        await agent.followups.handle_due(KEY, case.case_id, 1, case.verdict_at + 99)  # superseded verdict
        prof = await agent.store.get_profile(KEY)
        prof.followups_opt_out = True
        await agent.store.save_profile(prof)
        await agent.followups.handle_due(KEY, case.case_id, 1, case.verdict_at)       # opted out
        assert len(agent.notes) == n

    run(flow())


def test_completed_repair_skips_day3_but_gets_day7_note(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        _, case = await verdict_flow(agent)
        await send_followup(agent, case)
        await agent.handle_message(KEY, "1")  # fixed
        await idle(agent)
        n = len(agent.notes)
        await agent.followups.handle_due(KEY, case.case_id, 3, case.verdict_at)
        assert len(agent.notes) == n
        await agent.followups.handle_due(KEY, case.case_id, 7, case.verdict_at)
        text = agent.notes[-1][1]
        assert "One week since we fixed your *wooden dining chair*" in text and "type *jugaad*" in text
        assert (await agent.store.get_profile(KEY)).pending_followup is None  # the note has no numbered options

    run(flow())


def test_still_broken_repair_gets_no_more_followups(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        _, case = await verdict_flow(agent)
        await send_followup(agent, case)
        await agent.handle_message(KEY, "2")
        await idle(agent)
        n = len(agent.notes)
        await agent.followups.handle_due(KEY, case.case_id, 7, case.verdict_at)
        assert len(agent.notes) == n

    run(flow())


def test_day3_and_expert_copy():
    diy = RepairRecord(id="a", item="table fan", tier="diy")
    t3, m3 = fu.followup_text(3, diy, "Asha", False)
    assert "Hi Asha!" in t3 and "*table fan*" in t3 and "stop reminders" in t3
    assert m3.question == "Is it still working well?" and [o.command for o in m3.options] == ["all good", "problem again", "need help"]
    ex = RepairRecord(id="b", item="washing machine", tier="expert")
    t1, m1 = fu.followup_text(1, ex, "", False)
    assert "Hi!" in t1 and "*washing machine*" in t1
    assert m1.question == "Did you get it checked?" and [o.command for o in m1.options] == ["fixed it", "not yet", "need help"]
    # a tapped option and its number mean the same thing
    assert [fu.followup_answer(c) for c in ("fixed it", "all good", "still broken", "problem again", "not yet", "need help", "2", "x")]         == ["1", "1", "2", "2", "2", "3", "2", None]
    done = RepairRecord(id="c", item="fan", tier="diy", outcome="fixed")
    assert fu.followup_text(7, done, "", True)[1] is None


# ---------------------------------------------------------------- reply handling
def test_reply_1_fixed_with_impact_even_after_stale_conversation(monkeypatch):
    agent = make(monkeypatch, [{**CONFIDENT, "approx_weight_kg": 2}])

    async def flow():
        _, case = await verdict_flow(agent)
        await send_followup(agent, case)
        c = await agent.store.get_case(KEY)
        c.last_active_at = time.time() - 5 * 86400  # long stale: a plain "1" would normally be a new chat
        await agent.store.save_case(c)
        r, _ = await agent.handle_message(KEY, "1")
        rec = (await agent.store.get_profile(KEY)).find(case.case_id)
        assert rec.outcome == "fixed" and rec.outcome_at and rec.saved_inr > 0
        assert "Wonderful" in r[0] and f"₹{rec.saved_inr}" in r[0] and "2 kg" in r[0]
        snap = await agent.impact.snapshot()
        assert snap["fixed"] == 1 and snap["saved_inr"] == rec.saved_inr and snap["ewaste_kg"] == 2 and snap["fix_rate"] == 1

    run(flow())


def test_reply_2_reopens_case_with_context(monkeypatch):
    agent = make(monkeypatch, [{**CONFIDENT, "brand": "Nilkamal"}])

    async def flow():
        _, case = await verdict_flow(agent)
        await send_followup(agent, case)
        r, c = await agent.handle_message(KEY, "2")
        assert "Sorry to hear that" in r[0] and "photo or video" in r[0]
        assert c.case_id == case.case_id and c.stage == Stage.DIAGNOSING and c.verdict is None
        assert c.device.item == "wooden dining chair" and c.device.brand == "Nilkamal"
        assert any("still not working" in s for s in c.symptoms)
        assert (await agent.store.get_profile(KEY)).find(case.case_id).outcome == "still_broken"
        assert await pending(agent) == []  # remaining follow-ups cancelled
        saved = await agent.store.get_case(KEY)
        assert saved.case_id == case.case_id and saved.history

    run(flow())


def test_reply_2_then_new_verdict_reschedules(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT, CONFIDENT])

    async def flow():
        _, case = await verdict_flow(agent)
        await send_followup(agent, case)
        await agent.handle_message(KEY, "2")
        _, c2 = await agent.handle_message(KEY, "motor hums but no spin", IMG)
        assert c2.case_id == case.case_id and c2.verdict_at > case.verdict_at
        items = await pending(agent)
        assert [i["day"] for i in items] == [1, 3, 7] and all(i["v"] == c2.verdict_at for i in items)
        rec = (await agent.store.get_profile(KEY)).find(case.case_id)
        assert rec.outcome == "" and rec.verdict_at == c2.verdict_at
        snap = await agent.impact.snapshot()
        assert snap["repairs"] == 1 and snap["fixed"] == 0 and snap["fix_rate"] == 0

    run(flow())


def test_reply_3_opens_welcome_back(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        _, case = await verdict_flow(agent)
        await send_followup(agent, case)
        r, c = await agent.handle_message(KEY, "3")
        assert "Welcome back" in r[0] and c.case_id != case.case_id and c.stage == Stage.DIAGNOSING

    run(flow())


def test_expert_reply_1_is_technician_fix_and_2_is_not_yet(monkeypatch):
    agent = make(monkeypatch, [EXPERT])

    async def flow():
        _, case = await agent.handle_message(KEY, "washer grinds", IMG)
        assert case.verdict["tier"] in ("expert", "warranty")
        await send_followup(agent, case)
        assert "Checking in about your *washing machine*" in check_in(agent)[0]
        r, _ = await agent.handle_message(KEY, "not yet")  # a poll tap arrives as its command
        assert "tell them" in r[0]
        assert (await agent.store.get_profile(KEY)).find(case.case_id).outcome == ""
        await send_followup(agent, case)
        r, _ = await agent.handle_message(KEY, "1")
        rec = (await agent.store.get_profile(KEY)).find(case.case_id)
        assert rec.outcome == "technician" and rec.saved_inr == 0 and "landfill" in r[0] and "saved" not in r[0]

    run(flow())


def test_non_number_reply_clears_pending_and_goes_normal(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT, SMALLTALK])

    async def flow():
        _, case = await verdict_flow(agent)
        await send_followup(agent, case)
        await agent.sessions.start(KEY)  # they woke the bot some other way and just said thanks
        await agent.handle_message(KEY, "thanks")
        assert (await agent.store.get_profile(KEY)).pending_followup is None
        await agent.handle_message(KEY, "1")  # no longer a follow-up answer
        assert (await agent.store.get_profile(KEY)).find(case.case_id).outcome == ""

    run(flow())


# ---------------------------------------------------------------- opt-out
def test_opt_out_and_in(monkeypatch):
    agent = make(monkeypatch, [CONFIDENT])

    async def flow():
        await verdict_flow(agent)
        assert len(await pending(agent)) == 3
        r, _ = await agent.handle_message(KEY, "Stop reminders")
        assert "no more reminders" in r[0] and "*jugaad*" in r[0]
        assert (await agent.store.get_profile(KEY)).followups_opt_out and await pending(agent) == []
        r, _ = await agent.handle_message(KEY, "start reminders")
        assert "back on" in r[0] and not (await agent.store.get_profile(KEY)).followups_opt_out
        await agent.handle_message(KEY, "unsubscribe")
        assert (await agent.store.get_profile(KEY)).followups_opt_out

    run(flow())


# ---------------------------------------------------------------- AWS scheduler
class ClientErr(Exception):
    def __init__(self, code):
        self.response = {"Error": {"Code": code}}


class FakeScheduler:
    def __init__(self):
        self.created, self.deleted, self.conflict = [], [], False

    def create_schedule(self, **kw):
        if self.conflict:
            self.conflict = False
            raise ClientErr("ConflictException")
        self.created.append(kw)

    def delete_schedule(self, Name):
        self.deleted.append(Name)
        if Name.endswith("-d3"):
            raise ClientErr("ResourceNotFoundException")


class FakeSqs:
    def __init__(self, bodies):
        self.msgs = [{"Body": b, "ReceiptHandle": f"r{i}"} for i, b in enumerate(bodies)]
        self.deleted = []

    def receive_message(self, **kw):
        assert kw["WaitTimeSeconds"] == 20
        out, self.msgs = self.msgs, []
        return {"Messages": out}

    def delete_message(self, QueueUrl, ReceiptHandle):
        self.deleted.append(ReceiptHandle)


def aws(sqs=None):
    sch = FakeScheduler()
    return fu.AwsScheduler("https://sqs/q", "arn:aws:sqs:ap-south-1:1:jf", "arn:aws:iam::1:role/sch",
                           "ap-south-1", sch, sqs), sch


def test_aws_create_schedule_call():
    s, sch = aws()
    rid = "a" * 32
    run(s.schedule("wa:biz:91@c.us", rid, 1, time.time() + 86400, 123.5))
    kw, = sch.created
    assert kw["Name"] == f"jf-{rid}-d1" and len(kw["Name"]) <= 64 and re.fullmatch(r"[0-9a-zA-Z_.-]+", kw["Name"])
    assert re.fullmatch(r"at\(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\)", kw["ScheduleExpression"])
    assert kw["ScheduleExpressionTimezone"] == "UTC" and kw["FlexibleTimeWindow"] == {"Mode": "OFF"}
    assert kw["ActionAfterCompletion"] == "DELETE"
    t = kw["Target"]
    assert t["Arn"] == "arn:aws:sqs:ap-south-1:1:jf" and t["RoleArn"] == "arn:aws:iam::1:role/sch"
    assert json.loads(t["Input"]) == {"chat_id": "wa:biz:91@c.us", "repair_id": rid, "day": 1, "v": 123.5}


def test_aws_at_expression_is_utc_and_never_in_the_past():
    s, sch = aws()
    due = datetime(2036, 12, 20, 9, 0, tzinfo=IST).timestamp()
    run(s.schedule("c", "r1", 3, due))
    assert sch.created[0]["ScheduleExpression"] == "at(2036-12-20T03:30:00)"
    run(s.schedule("c", "r1", 3, 1.0))
    assert sch.created[1]["ScheduleExpression"] > "at(2026"


def test_aws_conflict_replaces_schedule():
    s, sch = aws()
    sch.conflict = True
    run(s.schedule("c", "r1", 1, time.time() + 3600))
    assert sch.deleted == ["jf-r1-d1"] and len(sch.created) == 1


def test_aws_cancel_all_ignores_not_found():
    s, sch = aws()
    run(s.cancel_all("c", "r1"))
    assert sch.deleted == ["jf-r1-d1", "jf-r1-d3", "jf-r1-d7"]


def test_sqs_worker_handles_and_deletes():
    good = json.dumps({"chat_id": "c", "repair_id": "r", "day": 3, "v": 5.0})
    sqs = FakeSqs([good, "not json", json.dumps({"x": 1})])
    s, _ = aws(sqs)
    got = []

    async def handler(*a):
        got.append(a)

    assert run(s.poll_once(handler)) == 3
    assert got == [("c", "r", 3, 5.0)]
    assert sqs.deleted == ["r0", "r1", "r2"]  # malformed ones are dropped, not retried forever


def test_sqs_worker_keeps_message_when_handler_fails():
    sqs = FakeSqs([json.dumps({"chat_id": "c", "repair_id": "r", "day": 1})])
    s, _ = aws(sqs)

    async def boom(*a):
        raise RuntimeError("whatsapp down")

    run(s.poll_once(boom))
    assert sqs.deleted == []


def test_make_scheduler_picks_aws_only_when_fully_configured(monkeypatch):
    from app.config import Settings
    from app.store import MemoryStore

    cfg = Settings(followup_queue_url="u", followup_queue_arn="a", followup_scheduler_role_arn="")
    monkeypatch.setattr(fu, "get_settings", lambda: cfg)
    assert isinstance(fu.make_scheduler(MemoryStore()), fu.InAppScheduler)
    cfg2 = Settings(followup_queue_url="u", followup_queue_arn="a", followup_scheduler_role_arn="r")
    monkeypatch.setattr(fu, "get_settings", lambda: cfg2)
    assert isinstance(fu.make_scheduler(MemoryStore()), fu.AwsScheduler)
