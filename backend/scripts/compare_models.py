"""Compare Gemini vs Bedrock on YOUR photos before choosing LLM_PRIMARY.

Runs every photo through the exact diagnosis prompt the bot uses, with each provider, then
through the same triage engine, and prints what each one saw, the verdict and the latency.

    cd backend
    python scripts/compare_models.py photos/ --note "keys are stuck"   # one note for every photo
    python scripts/compare_models.py photos/ --csv results.csv

Optional: put a text file next to a photo (keyboard.jpg + keyboard.txt) with what the user
would say about it; it overrides --note for that photo. Needs GEMINI_API_KEY and AWS creds
with Bedrock access (reads backend/.env like the app does).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import mimetypes
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent import prompts  # noqa: E402
from app.agent.brain import merge_diagnosis, run_triage  # noqa: E402
from app.agent.case import Case  # noqa: E402
from app.ai import bedrock, gemini  # noqa: E402

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp"}


async def _diagnose(provider: str, image: tuple[bytes, str], note: str) -> dict:
    case = Case(chat_id=f"compare:{provider}")
    system = prompts.diagnose_system(None)
    prompt = prompts.diagnose_prompt(case.summary(), "(start of chat)", note, True)
    t0 = time.perf_counter()
    try:
        if provider == "gemini":
            out = await gemini.generate_json(system, prompt, [image])
        else:
            out = await bedrock.converse_json(system, prompt, [image])
    except Exception as e:
        return {"provider": provider, "error": f"{type(e).__name__}: {str(e)[:120]}",
                "seconds": round(time.perf_counter() - t0, 1)}
    seconds = round(time.perf_counter() - t0, 1)
    merge_diagnosis(case, out)
    v = run_triage(case)
    return {
        "provider": provider,
        "seconds": seconds,
        "item": case.device.item or "?",
        "brand": case.device.brand or "",
        "fault": case.fault_description or "?",
        "confidence": round(case.confidence, 2),
        "access": case.fault_attrs.get("access", "?"),
        "hazards": ",".join(case.hazards),
        "tier": v.tier.value,
        "question": (out.get("next_question") or "")[:80],
    }


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--note", default="This is broken, what's wrong and can I fix it?")
    ap.add_argument("--csv", type=Path, help="also write all rows to this CSV file")
    ap.add_argument("--providers", nargs="+", default=["gemini", "bedrock"], choices=["gemini", "bedrock"])
    args = ap.parse_args()

    photos = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in PHOTO_EXT)
    if not photos:
        sys.exit(f"no photos ({', '.join(sorted(PHOTO_EXT))}) in {args.folder}")

    rows: list[dict] = []
    for p in photos:
        note_file = p.with_suffix(".txt")
        note = note_file.read_text(encoding="utf-8").strip() if note_file.exists() else args.note
        image = (p.read_bytes(), mimetypes.guess_type(p.name)[0] or "image/jpeg")
        results = await asyncio.gather(*(_diagnose(pr, image, note) for pr in args.providers))
        print(f"\n=== {p.name}  ({note})")
        for r in results:
            rows.append({"photo": p.name, **r})
            if "error" in r:
                print(f"  {r['provider']:8} ERROR after {r['seconds']}s: {r['error']}")
                continue
            print(f"  {r['provider']:8} {r['seconds']:>5}s  {r['tier']:<12} conf {r['confidence']:<5} "
                  f"{r['item']} | {r['fault']} | access={r['access']} hazards={r['hazards'] or '-'}")
            if r["question"]:
                print(f"  {'':8} would ask: {r['question']}")
        tiers = {r.get("tier") for r in results if "tier" in r}
        if len(tiers) > 1:
            print("  !! providers disagree on the verdict")

    print("\n--- summary")
    for pr in args.providers:
        ok = [r for r in rows if r["provider"] == pr and "error" not in r]
        if ok:
            avg_s = sum(r["seconds"] for r in ok) / len(ok)
            avg_c = sum(r["confidence"] for r in ok) / len(ok)
            print(f"  {pr:8} {len(ok)}/{len(photos)} ok · avg {avg_s:.1f}s · avg confidence {avg_c:.2f}")
        else:
            print(f"  {pr:8} 0/{len(photos)} ok")

    if args.csv:
        keys = sorted({k for r in rows for k in r})
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    asyncio.run(main())
