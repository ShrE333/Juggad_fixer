"""Retrieval from the Bedrock Knowledge Base of real repair manuals (iFixit, manufacturer PDFs).

The triage engine decides *whether* a repair is DIY; passages only inform *how*. Retrieval must never
stall or break a conversation, so every failure (no KB, no credentials, timeout) just returns [].
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

from app.agent.case import Case
from app.ai.bedrock import client
from app.config import get_settings

log = logging.getLogger(__name__)

TIMEOUT_S = 6.0
MAX_CHARS = 1500
_WARN_EVERY = 300.0
_last_warn = 0.0


@dataclass
class Passage:
    text: str
    title: str
    source_url: str | None
    source: str                 # "ifixit" | "manual" | "playbook" | ...
    score: float
    license: str | None = None


def _warn(msg: str, *args) -> None:
    """Rate-limited: a dead KB would otherwise log on every conversation turn."""
    global _last_warn
    if time.monotonic() - _last_warn >= _WARN_EVERY:
        _last_warn = time.monotonic()
        log.warning(msg, *args)


def _attr(meta: dict, key: str) -> str | None:
    v = meta.get(key)
    if isinstance(v, list):
        v = v[0] if v else None
    return str(v).strip() or None if v is not None else None


def _to_passage(r: dict) -> Passage | None:
    text = ((r.get("content") or {}).get("text") or "").strip()
    if not text:
        return None
    meta = r.get("metadata") or {}
    uri = ((r.get("location") or {}).get("s3Location") or {}).get("uri") or ""
    title = _attr(meta, "title") or (uri.rsplit("/", 1)[-1].rsplit(".", 1)[0].replace("-", " ") if uri else "Repair manual")
    return Passage(text=text[:MAX_CHARS], title=title, source_url=_attr(meta, "source_url"),
                   source=_attr(meta, "source") or "manual", score=float(r.get("score") or 0.0),
                   license=_attr(meta, "license"))


def parse_results(results: list[dict], min_score: float) -> list[Passage]:
    out: list[Passage] = []
    seen: set[tuple[str, str]] = set()
    for r in sorted(results, key=lambda r: -(r.get("score") or 0.0)):
        p = _to_passage(r)
        if not p or p.score < min_score:
            continue
        key = (p.title.lower(), p.text[:80].lower())
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _retrieve_sync(query: str, k: int) -> list[dict]:
    s = get_settings()
    c = client("bedrock-agent-runtime", s.kb_region or s.bedrock_region_name)
    resp = c.retrieve(knowledgeBaseId=s.kb_id, retrievalQuery={"text": query[:1000]},
                      retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}})
    return resp.get("retrievalResults") or []


async def retrieve(query: str, k: int | None = None) -> list[Passage]:
    s = get_settings()
    if not s.kb_id or not query.strip():
        return []
    try:
        results = await asyncio.wait_for(asyncio.to_thread(_retrieve_sync, query, k or s.kb_results), TIMEOUT_S)
        return parse_results(results, s.kb_min_score)
    except asyncio.TimeoutError:
        _warn("knowledge base retrieval timed out after %.0fs", TIMEOUT_S)
    except Exception as e:
        _warn("knowledge base retrieval failed: %s", e)
    return []


def query_for(case: Case) -> str:
    """Item + brand/model + fault + top symptoms: what a repair manual title/body would mention."""
    d = case.device
    parts = [d.item or (case.verdict or {}).get("item") or "", d.brand or "", d.model or "",
             case.fault_description or (case.verdict or {}).get("fault_label") or "",
             "; ".join(case.symptoms[:3])]
    return "repair " + " ".join(p.strip() for p in parts if p and p.strip())


def context_block(passages: list[Passage]) -> str:
    return "\n\n".join(f"[{i}] {p.title} ({p.source})\n{p.text}" for i, p in enumerate(passages, 1))
