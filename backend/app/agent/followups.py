"""WhatsApp follow-ups after a verdict: day 1 / 3 / 7 check-ins, scheduled for the user's daytime.

Two schedulers behind one interface:
- AwsScheduler: Amazon EventBridge Scheduler one-time schedules -> SQS queue; a worker long-polls the queue.
  Survives restarts and needs no polling of our own data.
- InAppScheduler: pending items persisted in the store, checked every minute (local / dev fallback).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Awaitable, Callable
from zoneinfo import ZoneInfo

from app.agent.case import Case
from app.agent.choices import Choice, Option
from app.agent.memory import DIY_TIERS, RepairRecord, UserProfile
from app.config import get_settings

log = logging.getLogger(__name__)

# (chat_id, repair_id, day, verdict_at) -> None
Handler = Callable[[str, str, int, float], Awaitable[None]]

BUSY_MINUTES = 30        # user chatted this recently -> don't interrupt
POSTPONE_S = 2 * 3600
FINAL_OUTCOMES = ("fixed", "technician", "gave_up")
STOP_HINT = "_Reply *stop reminders* to turn off reminders._"


# ------------------------------------------------------------------ timing
def parse_days(raw: str) -> list[int]:
    days = sorted({int(x) for x in re.findall(r"\d+", raw or "") if 0 < int(x) <= 60})
    return days or [1, 3, 7]


def parse_window(raw: str) -> tuple[int, int]:
    m = re.match(r"\s*(\d{1,2})\s*-\s*(\d{1,2})\s*$", raw or "")
    lo, hi = (int(m[1]), int(m[2])) if m else (9, 21)
    return (lo, hi) if 0 <= lo < hi <= 24 else (9, 21)


def get_tz(name: str) -> tzinfo:
    try:
        return ZoneInfo(name)
    except Exception:  # tzdata missing on a slim image: IST is the product's home market
        log.warning("timezone %r unavailable, using %s", name, "IST" if name == "Asia/Kolkata" else "UTC")
        return timezone(timedelta(hours=5, minutes=30)) if name == "Asia/Kolkata" else timezone.utc


def shift_into_window(due: float, tz: tzinfo, window: tuple[int, int]) -> float:
    """Move a timestamp into the allowed local hours: too early -> window start, too late -> start next day."""
    lo, hi = window
    dt = datetime.fromtimestamp(due, tz)
    if dt.hour < lo:
        dt = dt.replace(hour=lo, minute=0, second=0, microsecond=0)
    elif dt.hour >= hi:
        dt = (dt + timedelta(days=1)).replace(hour=lo, minute=0, second=0, microsecond=0)
    return dt.timestamp()


def due_time(verdict_at: float, day: int) -> float:
    s = get_settings()
    return shift_into_window(verdict_at + day * 86400, get_tz(s.timezone), parse_window(s.followup_window))


# ------------------------------------------------------------------ schedulers
class InAppScheduler:
    """Pending follow-ups as a JSON list in the store. Fine for one worker; the lock guards read-modify-write."""

    KEY = "followups:pending"

    def __init__(self, store) -> None:
        self.store = store
        self._lock = asyncio.Lock()

    async def _load(self) -> list[dict]:
        raw = await self.store.kv_get(self.KEY)
        return json.loads(raw) if raw else []

    async def _save(self, items: list[dict]) -> None:
        await self.store.kv_put(self.KEY, json.dumps(items))

    async def schedule(self, chat_id: str, repair_id: str, day: int, due_at: float, verdict_at: float = 0.0) -> None:
        async with self._lock:
            items = [i for i in await self._load() if not (i["repair_id"] == repair_id and i["day"] == day)]
            items.append({"chat_id": chat_id, "repair_id": repair_id, "day": day, "due_at": due_at, "v": verdict_at})
            await self._save(items)

    async def cancel_all(self, chat_id: str, repair_id: str) -> None:
        async with self._lock:
            items = await self._load()
            kept = [i for i in items if i["repair_id"] != repair_id]
            if len(kept) != len(items):
                await self._save(kept)

    async def run_once(self, handler: Handler, now: float | None = None) -> int:
        """Fire everything that is due. A handler crash retries later (max 3 times), never loops hot."""
        now = now or time.time()
        async with self._lock:
            items = await self._load()
            due = [i for i in items if i["due_at"] <= now]
            if due:
                await self._save([i for i in items if i["due_at"] > now])
        for i in due:
            try:
                await handler(i["chat_id"], i["repair_id"], i["day"], i.get("v", 0.0))
            except Exception:
                log.exception("follow-up failed for %s", i["repair_id"])
                if i.get("tries", 0) < 3:
                    async with self._lock:
                        items = await self._load()
                        items.append({**i, "due_at": now + 1800, "tries": i.get("tries", 0) + 1})
                        await self._save(items)
        return len(due)

    async def run(self, handler: Handler, interval: float = 60) -> None:
        while True:
            try:
                await self.run_once(handler)
            except Exception:
                log.exception("in-app follow-up loop error")
            await asyncio.sleep(interval)


def _error_code(e: Exception) -> str:
    return (getattr(e, "response", None) or {}).get("Error", {}).get("Code", "")


class AwsScheduler:
    """EventBridge Scheduler (one-time `at()` schedule) -> SQS; the worker long-polls the queue."""

    def __init__(self, queue_url: str, queue_arn: str, role_arn: str, region: str,
                 scheduler_client=None, sqs_client=None) -> None:
        self.queue_url, self.queue_arn, self.role_arn, self.region = queue_url, queue_arn, role_arn, region
        self._scheduler, self._sqs = scheduler_client, sqs_client

    @property
    def scheduler(self):
        if self._scheduler is None:
            import boto3

            self._scheduler = boto3.client("scheduler", region_name=self.region)
        return self._scheduler

    @property
    def sqs(self):
        if self._sqs is None:
            import boto3

            self._sqs = boto3.client("sqs", region_name=self.region)
        return self._sqs

    @staticmethod
    def name(repair_id: str, day: int) -> str:
        """<= 64 chars of [0-9a-zA-Z-_.]; one schedule per (repair, day) so re-scheduling replaces it."""
        return "jf-" + re.sub(r"[^0-9a-zA-Z_.-]", "", repair_id)[:48] + f"-d{day}"

    def _create(self, chat_id: str, repair_id: str, day: int, due_at: float, verdict_at: float) -> None:
        at = max(due_at, time.time() + 60)  # Scheduler rejects times in the past
        kw = dict(
            Name=self.name(repair_id, day),
            ScheduleExpression="at(" + datetime.fromtimestamp(at, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + ")",
            ScheduleExpressionTimezone="UTC",
            FlexibleTimeWindow={"Mode": "OFF"},
            Target={
                "Arn": self.queue_arn, "RoleArn": self.role_arn,
                "Input": json.dumps({"chat_id": chat_id, "repair_id": repair_id, "day": day, "v": verdict_at}),
            },
            ActionAfterCompletion="DELETE",
        )
        try:
            self.scheduler.create_schedule(**kw)
        except Exception as e:
            if _error_code(e) != "ConflictException":
                raise
            self._delete(repair_id, day)  # replace: a re-verdict or a postponement reuses the name
            self.scheduler.create_schedule(**kw)

    def _delete(self, repair_id: str, day: int) -> None:
        try:
            self.scheduler.delete_schedule(Name=self.name(repair_id, day))
        except Exception as e:
            if _error_code(e) != "ResourceNotFoundException":
                raise

    async def schedule(self, chat_id: str, repair_id: str, day: int, due_at: float, verdict_at: float = 0.0) -> None:
        await asyncio.to_thread(self._create, chat_id, repair_id, day, due_at, verdict_at)

    async def cancel_all(self, chat_id: str, repair_id: str) -> None:
        for day in parse_days(get_settings().followup_days):
            try:
                await asyncio.to_thread(self._delete, repair_id, day)
            except Exception:
                log.exception("could not delete schedule for %s day %s", repair_id, day)

    async def poll_once(self, handler: Handler, wait_s: int = 20) -> int:
        res = await asyncio.to_thread(
            self.sqs.receive_message, QueueUrl=self.queue_url, MaxNumberOfMessages=5, WaitTimeSeconds=wait_s
        )
        msgs = res.get("Messages", [])
        for m in msgs:
            try:
                body = json.loads(m["Body"])
                await handler(body["chat_id"], body["repair_id"], int(body["day"]), float(body.get("v", 0.0)))
            except (KeyError, ValueError, TypeError):
                log.warning("dropping malformed follow-up message")  # unparseable: retrying can't help
            except Exception:
                log.exception("follow-up handler failed; leaving the message for SQS to redeliver")
                continue
            await asyncio.to_thread(self.sqs.delete_message, QueueUrl=self.queue_url, ReceiptHandle=m["ReceiptHandle"])
        return len(msgs)

    async def run(self, handler: Handler) -> None:
        while True:
            try:
                await self.poll_once(handler)
            except Exception:
                log.exception("SQS follow-up poll failed")
                await asyncio.sleep(10)


def make_scheduler(store):
    s = get_settings()
    if s.followup_queue_url and s.followup_queue_arn and s.followup_scheduler_role_arn:
        return AwsScheduler(s.followup_queue_url, s.followup_queue_arn, s.followup_scheduler_role_arn, s.aws_region)
    return InAppScheduler(store)


# ------------------------------------------------------------------ copy
# What a tapped poll option (or typed word) means as a follow-up answer: the old 1 / 2 / 3.
FOLLOWUP_ANSWERS = {
    "fixed it": "1", "all good": "1",
    "still broken": "2", "problem again": "2", "not yet": "2",
    "need help": "3",
}


def followup_answer(t: str) -> str | None:
    """"1" / "2" / "3" for a typed number or a follow-up poll command; None for anything else."""
    return t if t in ("1", "2", "3") else FOLLOWUP_ANSWERS.get(t)


def followup_text(day: int, rec: RepairRecord, name: str, last_day: bool) -> tuple[str, Choice | None]:
    """(message, the tap-to-answer Choice or None). Copy differs for DIY vs expert/warranty verdicts."""
    item, diy = rec.item or "item", rec.tier in DIY_TIERS
    hi = f"👋 Hi{' ' + name if name else ''}!"
    done = rec.outcome in ("fixed", "technician")
    if last_day and done:
        what = f"we fixed your *{item}*" if diy else f"your *{item}* was looked at"
        return (f"One week since {what} 🛠️ Hope it's still going strong!\n"
                "If anything else breaks - phone, fan, chair, anything - just type *jugaad* and send a photo. "
                f"I'll remember your {item}."), None
    need = Option("Need help", "need help")
    if not diy:
        return (f"{hi} Checking in about your *{item}*.\n{STOP_HINT}",
                Choice("Did you get it checked?", [Option("Yes, it's fixed", "fixed it"), Option("Not yet", "not yet"), need]))
    if day <= 1 or last_day:  # first check-in, or the last one when we never heard back
        return (f"{hi} Checking in about your *{item}* repair.\n{STOP_HINT}",
                Choice("How did the repair go?", [Option("Fixed it 🎉", "fixed it"), Option("Still broken", "still broken"), need]))
    return (f"{hi} Checking in about your *{item}* again.\n{STOP_HINT}",
            Choice("Is it still working well?", [Option("All good", "all good"), Option("Problem again", "problem again"), need]))


# ------------------------------------------------------------------ service
class Followups:
    """Glue between the brain (profiles, cases, notify) and a scheduler. Check-ins are a text plus a tap-to-answer Choice."""

    def __init__(self, agent) -> None:
        self.agent = agent
        self._scheduler = None

    @property
    def scheduler(self):
        if self._scheduler is None:
            self._scheduler = make_scheduler(self.agent.store)
        return self._scheduler

    @scheduler.setter
    def scheduler(self, value) -> None:
        self._scheduler = value

    @staticmethod
    def applies(profile: UserProfile, rec: RepairRecord) -> bool:
        from app.channels.waha import is_whatsapp  # lazy: waha imports the agent runtime

        return (get_settings().followups_enabled and not profile.followups_opt_out
                and is_whatsapp(profile.chat_id) and rec.tier != "stop")

    async def on_verdict(self, profile: UserProfile, rec: RepairRecord) -> None:
        if not self.applies(profile, rec):
            return
        try:
            for day in parse_days(get_settings().followup_days):
                await self.scheduler.schedule(profile.chat_id, rec.id, day, due_time(rec.verdict_at, day), rec.verdict_at)
        except Exception:
            log.exception("could not schedule follow-ups for %s", rec.id)

    async def cancel(self, chat_id: str, repair_id: str) -> None:
        try:
            await self.scheduler.cancel_all(chat_id, repair_id)
        except Exception:
            log.exception("could not cancel follow-ups for %s", repair_id)

    async def handle_due(self, chat_id: str, repair_id: str, day: int, verdict_at: float = 0.0) -> None:
        agent, s = self.agent, get_settings()
        last_day = day >= max(parse_days(s.followup_days))
        async with agent.lock(chat_id):
            profile = await agent.store.get_profile(chat_id)
            rec = profile.find(repair_id)
            if profile.followups_opt_out or rec is None or not s.followups_enabled:
                return
            if verdict_at and rec.verdict_at and abs(rec.verdict_at - verdict_at) > 1:
                return  # a newer verdict replaced the one this check-in was for
            if rec.outcome == "still_broken" or (rec.outcome in FINAL_OUTCOMES and not last_day):
                return
            case = await agent.store.get_case(chat_id)
            now = time.time()
            if case.last_active_at and now - case.last_active_at < BUSY_MINUTES * 60 and case.stage.value != "done":
                later = shift_into_window(now + POSTPONE_S, get_tz(s.timezone), parse_window(s.followup_window))
                await self.scheduler.schedule(chat_id, repair_id, day, later, rec.verdict_at)
                return
            text, choice = followup_text(day, rec, profile.name, last_day)
            lang = Case(chat_id=chat_id, language=profile.language or "en-IN")
            await agent.notify(chat_id, await agent.localize(text, lang))
            if choice:
                await agent.notify(chat_id, await agent.localize_choice(choice, lang))
            profile.pending_followup = {"repair_id": repair_id, "day": day, "sent_at": now} if choice else None
            await agent.store.save_profile(profile)

    async def run(self) -> None:
        if not get_settings().followups_enabled:
            return
        await self.scheduler.run(self.handle_due)
