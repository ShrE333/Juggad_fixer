"""Nova Canvas illustrations: cover + one per step, concurrent, best-effort (missing image = fine)."""

from __future__ import annotations

import asyncio
import logging

from app.ai import bedrock
from app.guide.planner import Plan

log = logging.getLogger(__name__)

STYLE = ("clean, well-lit instructional photo-illustration, plain light background, single clear subject, "
         "no text, no labels, no watermark, no logos. ")
SEED = 7  # same seed for every image so the item looks consistent across steps


async def illustrate(plan: Plan, item: str, fault: str, photo: tuple[bytes, str] | None,
                     budget: float = 75.0) -> tuple[bytes | None, list[bytes | None]]:
    """Return (cover, per-step images); every slot is None if it failed or the budget ran out."""
    sem = asyncio.Semaphore(3)
    prompts = [STYLE + f"The {item} showing this problem: {fault}. Whole item visible."] + [
        STYLE + (s.image_prompt or f"{item}, {s.title}") for s in plan.steps]
    results: list[bytes | None] = [None] * len(prompts)

    async def one(i: int, p: str) -> None:
        async with sem:
            try:
                results[i] = await bedrock.generate_image(p, reference=photo, seed=SEED)
            except Exception as e:  # generate_image should never raise, but be safe
                log.warning("image %d failed: %s", i, e)

    tasks = [asyncio.create_task(one(i, p)) for i, p in enumerate(prompts)]
    _, pending = await asyncio.wait(tasks, timeout=budget)
    for t in pending:
        t.cancel()
    if pending:
        log.warning("guide images: %d timed out", len(pending))
    return results[0], results[1:]
