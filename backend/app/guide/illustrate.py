"""AI illustrations (Nano Banana / Nova Canvas / Cloudflare FLUX / Pollinations via app.ai.images): cover + one per step, concurrent, best-effort (missing image = fine)."""

from __future__ import annotations

import asyncio
import logging

from app.ai import images
from app.guide.planner import Plan

log = logging.getLogger(__name__)

STYLE = ("clean, well-lit instructional photo-illustration, plain light background, single clear subject, "
         "no text, no labels, no watermark, no logos. ")
SEED = 7  # same seed for every image so the item looks consistent across steps


async def illustrate(plan: Plan, item: str, fault: str, photo: tuple[bytes, str] | None,
                     budget: float = 75.0) -> tuple[bytes | None, list[bytes | None]]:
    """Return (cover, per-step images); every slot is None if it failed or the budget ran out."""
    sem = asyncio.Semaphore(2)  # Pollinations is slower and rate-limited
    look = f"{plan.appearance} " if plan.appearance else ""
    prompts = [STYLE + f"{look}The {item} showing this problem clearly visible: {fault}. Whole item visible."] + [
        STYLE + (s.image_prompt or f"{look}{item}, {s.title}") for s in plan.steps]
    cap = images.budget()  # keyless free tier: just the cover; steps get numbered panels in the PDF
    if cap is not None:
        prompts = prompts[:cap] + [""] * (len(prompts) - cap)
    results: list[bytes | None] = [None] * len(prompts)

    async def one(i: int, p: str) -> None:
        async with sem:
            try:
                results[i] = await images.generate(p, reference=photo, seed=SEED)
            except Exception as e:  # generate_image should never raise, but be safe
                log.warning("image %d failed: %s", i, e)

    tasks = [asyncio.create_task(one(i, p)) for i, p in enumerate(prompts) if p]
    _, pending = await asyncio.wait(tasks, timeout=budget)
    for t in pending:
        t.cancel()
    if pending:
        log.warning("guide images: %d timed out", len(pending))
    return results[0], results[1:]
