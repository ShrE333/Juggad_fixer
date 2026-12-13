"""Camera watcher: lets the live agent react to what it SEES, not only to what it hears.

Gemini Live is turn-based - it only answers after the user stops talking. So after
"bring it closer", the agent could see the board but had no trigger to speak until
the user said something. The watcher closes that gap:

  agent finishes a turn  ->  every ~1 s a fast vision model compares the frame from
  when the agent spoke with the current frame and answers two questions:
     1. was that an instruction to do something on camera?   (no -> stop watching)
     2. has the user now done it?                            (yes -> nudge the agent)
  the nudge is a "[CAMERA] ..." text turn, so the agent continues on its own.

Safety net: vision models get overloaded (503) or slow. If no verdict arrives within
`fallback_s` after a camera instruction, the live agent itself is asked to look at the
camera and continue - it sees the same frames, so the call never stalls waiting for
the user to speak.

The watcher stands down the moment the user talks or the agent starts speaking, so
it never talks over anyone, and it fires at most once per agent turn.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable

from app.ai import gemini

log = logging.getLogger(__name__)

WATCH_SYSTEM = """You help an AI repair assistant on a live video call by watching the user's camera.
The assistant just said something to the user. You get two frames: A = when the assistant spoke, B = now.
Answer:
- waiting_for_camera: true only if the assistant asked the user to DO something visible on camera
  (show / bring closer / move back / turn / flip / hold steady / point at / open / plug in / press / switch on...).
  A question the user answers by talking ("how old is it?", "what happened?") is false.
- done: true if frame B shows the user has now done it well enough for the assistant to continue
  (after "bring it closer" the item is clearly bigger and details are readable; after "show the label" a label
  is visible; after "turn it over" the other side is showing). If B looks the same as A, or is blurry, false.
- seen: one short sentence about what is visible in B that matters for the repair (text on labels, parts, damage).
Return JSON: {"waiting_for_camera": bool, "done": bool, "seen": string}"""

# Words that mark a camera instruction (English + common Hinglish), used when no vision verdict is available.
CAMERA_WORDS = re.compile(
    r"\b(show|bring|closer|close up|hold|turn|flip|rotate|move|point|camera|zoom|open|plug|press|switch|tilt|"
    r"back side|other side|label|torch|light|steady|dikha\w*|paas|laa\w*|ghuma\w*|palat\w*|pakad\w*|kholo|"
    r"dabao|camera ke)\b",
    re.I,
)

_cooling: dict[str, float] = {}    # model -> time it may be used again (after 503 / 429 / timeout)


async def vision_check(utterance: str, before: bytes | None, now: bytes, timeout_s: float = 4.0) -> dict:
    """Ask the fastest healthy model; an overloaded or slow model is skipped for a minute."""
    images = ([(before, "image/jpeg")] if before else []) + [(now, "image/jpeg")]
    prompt = (f'The assistant said: "{utterance}"\n'
              + ("Frame A is first, frame B second." if before else "Only frame B (now) is available."))
    last: Exception | None = None
    for model in await gemini.watch_models():
        if _cooling.get(model, 0) > time.time():
            continue
        try:
            return await asyncio.wait_for(
                gemini.quick_json(WATCH_SYSTEM, prompt, images, model, timeout_s), timeout_s + 1)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            last = e
            _cooling[model] = time.time() + 60
            log.info("camera check on %s failed (%s) - trying the next model", model, str(e)[:120])
    raise last or RuntimeError("no camera-check model available")


class CameraWatcher:
    def __init__(
        self,
        get_frame: Callable[[], bytes | None],
        nudge: Callable[[str], Awaitable[None]],
        look: Callable[[], Awaitable[None]] | None = None,
        check: Callable[..., Awaitable[dict]] = vision_check,
        interval_s: float = 1.0,
        max_s: float = 20.0,
        timeout_s: float = 4.0,
        fallback_s: float = 6.0,
    ) -> None:
        self.get_frame, self.nudge, self.look, self.check = get_frame, nudge, look, check
        self.interval_s, self.max_s, self.timeout_s, self.fallback_s = interval_s, max_s, timeout_s, fallback_s
        self._task: asyncio.Task | None = None

    # ----------------------------------------------------------- events from the call
    def on_agent_turn_complete(self, utterance: str) -> None:
        self.cancel()
        utterance = (utterance or "").strip()
        if utterance:
            self._task = asyncio.create_task(self._watch(utterance, self.get_frame()))

    def on_user_speech(self) -> None:
        self.cancel()      # the user is answering: normal turn-taking takes over

    def on_agent_speaking(self) -> None:
        self.cancel()      # the agent is already talking: nothing to nudge

    def cancel(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
        self._task = None

    # ----------------------------------------------------------- the watch loop
    async def _watch(self, utterance: str, before: bytes | None) -> None:
        loop = asyncio.get_running_loop()
        start = loop.time()
        camera_request = bool(CAMERA_WORDS.search(utterance))
        verdict_seen = False                              # got at least one real answer from a vision model
        try:
            await asyncio.sleep(self.interval_s)          # give the user a moment to move
            while loop.time() - start < self.max_s:
                now = self.get_frame()
                if now is not None:
                    try:
                        res = await self.check(utterance, before, now, timeout_s=self.timeout_s)
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:                # overloaded / slow / down: keep going, fall back below
                        log.info("camera check unavailable: %s", str(e)[:160])
                        res = None
                    if res is not None:
                        verdict_seen = True
                        if not res.get("waiting_for_camera"):
                            return                        # it was a spoken question - wait for the user
                        if res.get("done"):
                            log.info("camera watcher: request done (%s)", res.get("seen", ""))
                            await self.nudge(str(res.get("seen") or "").strip())
                            return
                # Safety net: no usable verdict in time after a camera instruction -> the agent looks itself.
                if camera_request and not verdict_seen and self.look and loop.time() - start >= self.fallback_s:
                    log.info("camera watcher: no vision verdict in %.0fs - asking the live agent to look", self.fallback_s)
                    await self.look()
                    return
                await asyncio.sleep(self.interval_s)
        except asyncio.CancelledError:
            raise
        except Exception as e:                            # a watcher problem must never break the call
            log.warning("camera watcher stopped: %s", e)


def nudge_text(seen: str) -> str:
    return ("[CAMERA - automatic observation, not the user speaking] The user has done what you asked."
            + (f" Now visible: {seen}" if seen else "")
            + " Continue right away with your next step - don't wait for them to speak.")


LOOK_TEXT = ("[CAMERA CHECK - automatic, not the user speaking] Look at the camera right now. If the user has done "
             "what you asked, say what you see in a few words and give the next step. If not yet, give one short, "
             "specific hint (e.g. 'a little closer', 'tilt it towards the light'). Don't wait for them to speak.")
