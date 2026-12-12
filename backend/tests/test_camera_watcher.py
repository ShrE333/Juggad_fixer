"""The live agent must continue on its own once the user does what it asked on camera."""

import asyncio

from app.live.watcher import CameraWatcher, nudge_text


def _run(scenario):
    asyncio.run(scenario())


def _watcher(frames, answers, nudges, checks):
    it = iter(answers)

    async def check(utterance, before, now):
        checks.append((utterance, before, now))
        return next(it)

    async def nudge(seen):
        nudges.append(seen)

    return CameraWatcher(get_frame=lambda: frames[-1], nudge=nudge, check=check, interval_s=0.01, max_s=2)


def test_bring_closer_triggers_one_nudge_when_done():
    async def scenario():
        frames, nudges, checks = [b"far"], [], []
        w = _watcher(frames, [
            {"waiting_for_camera": True, "done": False},
            {"waiting_for_camera": True, "done": True, "seen": "ESP32-WROOM-32 module, USB port visible"},
        ], nudges, checks)
        w.on_agent_turn_complete("Bring it closer to the camera.")
        frames.append(b"close")
        await asyncio.sleep(0.2)
        assert nudges == ["ESP32-WROOM-32 module, USB port visible"]       # fired exactly once
        assert checks[0][1] == b"far"                                       # compared against frame A
    _run(scenario)


def test_spoken_question_does_not_trigger():
    async def scenario():
        nudges, checks = [], []
        w = _watcher([b"f"], [{"waiting_for_camera": False, "done": False}], nudges, checks)
        w.on_agent_turn_complete("How old is it?")
        await asyncio.sleep(0.1)
        assert nudges == [] and len(checks) == 1                            # one check, then waits for the user
    _run(scenario)


def test_user_speaking_cancels_the_watch():
    async def scenario():
        nudges, checks = [], []
        w = _watcher([b"f"], [{"waiting_for_camera": True, "done": True, "seen": "x"}] * 5, nudges, checks)
        w.interval_s = 0.05
        w.on_agent_turn_complete("Show me the label.")
        w.on_user_speech()                                                  # user answers before the check
        await asyncio.sleep(0.15)
        assert nudges == []
    _run(scenario)


def test_failing_vision_check_never_breaks_the_call():
    async def scenario():
        async def broken(*_):
            raise RuntimeError("quota")
        w = CameraWatcher(get_frame=lambda: b"f", nudge=lambda s: None, check=broken, interval_s=0.01, max_s=1)
        w.on_agent_turn_complete("Turn it over.")
        await asyncio.sleep(0.05)                                           # no exception escapes
    _run(scenario)


def test_nudge_text_is_marked_as_automatic():
    t = nudge_text("label reads ESP32")
    assert t.startswith("[CAMERA") and "label reads ESP32" in t and "not the user" in t
