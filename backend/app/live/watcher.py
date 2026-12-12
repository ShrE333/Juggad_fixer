"""Camera watcher: lets the live agent react to what it SEES, not only to what it hears.

Gemini Live is turn-based - it only answers after the user stops talking. So after
"bring it closer", the agent could see the board but had no trigger to speak until
the user said something. The watcher closes that gap:

  agent finishes a turn  ->  every ~1.2 s a fast vision model compares the frame from
  when the agent spoke with the current frame and answers two questions:
     1. was that an instruction to do something on camera?   (no -> stop watching)
     2. has the user now done it?                            (yes -> nudge the agent)
  the nudge is a "[CAMERA] ..." text turn, so the agent continues on its own.

The watcher stands down the moment the user talks or the agent starts speaking, so
it never talks over anyone, and it fires at most once per agent turn.
"""

from __future__ import annotations

import asyncio
import logging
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


async def vision_check(utterance: str, before: bytes | None, now: bytes) -> dict:
    images = ([(before, "image/jpeg")] if before else []) + [(now, "image/jpeg")]
    prompt = (f'The assistant said: "{utterance}"\n'
              + ("Frame A is first, frame B second." if before else "Only frame B (now) is available."))
    return await gemini.generate_json(WATCH_SYSTEM, prompt, images, temperature=0.0)


class CameraWatcher:
    def __init__(
        self,
        get_frame: Callable[[], bytes | None],
        nudge: Callable[[str], Awaitable[None]],
        check: Callable[[str, bytes | None, bytes], Awaitable[dict]] = vision_check,
        interval_s: float = 1.2,
        max_s: float = 20.0,
    ) -> None:
        self.get_frame, self.nudge, self.check = get_frame, nudge, check
        self.interval_s, self.max_s = interval_s, max_s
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
        deadline = loop.time() + self.max_s
        try:
            await asyncio.sleep(self.interval_s)          # give the user a moment to move
            while loop.time() < deadline:
                now = self.get_frame()
                if now is not None:
                    res = await self.check(utterance, before, now)
                    if not res.get("waiting_for_camera"):
                        return                            # it was a spoken question - wait for the user
                    if res.get("done"):
                        log.info("camera watcher: request done (%s)", res.get("seen", ""))
                        await self.nudge(str(res.get("seen") or "").strip())
                        return
                await asyncio.sleep(self.interval_s)
        except asyncio.CancelledError:
            raise
        except Exception as e:                            # a failed check must never break the call
            log.warning("camera watcher stopped: %s", e)


def nudge_text(seen: str) -> str:
    return ("[CAMERA - automatic observation, not the user speaking] The user has done what you asked."
            + (f" Now visible: {seen}" if seen else "")
            + " Continue right away with your next step - don't wait for them to speak.")
