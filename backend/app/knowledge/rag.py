"""Retrieval of real repair manuals (iFixit, manufacturer PDFs, our curated playbooks).

Two backends: the Bedrock Knowledge Base (when `kb_id` is set and Bedrock is enabled), otherwise - or when
it errors - a built-in pure-Python BM25 index over the playbooks plus any Markdown in `app/knowledge/corpus/`
and `settings.kb_local_dir`. Free, no AWS needed.

The triage engine decides *whether* a repair is DIY; passages only inform *how*. Retrieval must never
stall or break a conversation, so every failure (no KB, no credentials, timeout) just returns [].
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.agent.case import Case
from app.ai.bedrock import client
from app.config import get_settings
from app.knowledge.corpus import playbook_docs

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


# ---- built-in BM25 index (no Bedrock) ---------------------------------------------------

CORPUS_DIR = Path(__file__).with_name("corpus")
K1, B = 1.5, 0.75
MIN_RAW_SCORE = 0.5            # absolute floor: a lone common-word match is not a result
_STOP = frozenset("""a an the and or of to in on at for with without by from is are was were be been it its this that
these those i my me we our you your not no nor do does did has have had can cannot could should would will just
very so as if then than but how what why when which who whom into out up down over off about also any some
repair fix fixing broken problem issue help please hai hain ka ki ke ko se me mein par aur ya nahi nahin kya
का की के को से में पर और या है हैं नहीं क्या इस एक""".split())
# word characters incl. Devanagari / other Indic scripts, whose vowel signs are marks that \w does not match
_TOKEN = re.compile(r"[\ẁ-ͯऀ-ॣ०-ൿ]+")


def tokenize(text: str) -> list[str]:
    return [w for w in _TOKEN.findall(text.lower()) if w not in _STOP and (len(w) > 1 or w.isdigit())]


@dataclass
class _Doc:
    tokens: Counter
    length: int
    text: str
    meta: dict


class LocalIndex:
    def __init__(self, docs: list[tuple[str, dict]]):
        self.docs: list[_Doc] = []
        for body, meta in docs:
            title = str(meta.get("title") or "")
            toks = tokenize(f"{title} {title} {body}")        # title counted twice: it names the device + fault
            if toks:
                self.docs.append(_Doc(Counter(toks), len(toks), body, meta))
        n = len(self.docs)
        self.avg = (sum(d.length for d in self.docs) / n) if n else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.tokens.keys())
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def search(self, query: str, k: int) -> list[tuple[float, _Doc]]:
        """(score 0..1, doc). Score = share of the best match's BM25 x idf-weighted query coverage."""
        q = [w for w in dict.fromkeys(tokenize(query)) if w in self.idf]
        if not q or not self.docs:
            return []
        total_idf = sum(self.idf[w] for w in q)
        scored = []
        for d in self.docs:
            raw = cov = 0.0
            for w in q:
                f = d.tokens.get(w, 0)
                if f:
                    raw += self.idf[w] * f * (K1 + 1) / (f + K1 * (1 - B + B * d.length / self.avg))
                    cov += self.idf[w]
            if raw >= MIN_RAW_SCORE:
                scored.append((raw, cov / total_idf, d))
        if not scored:
            return []
        top = max(r for r, _, _ in scored)
        out = [((r / top) * (0.4 + 0.6 * c), d) for r, c, d in scored]
        out.sort(key=lambda x: -x[0])
        return out[:k]


def _read_dir(folder: Path) -> list[tuple[str, dict]]:
    docs = []
    for p in sorted(folder.glob("*.md")):
        if p.name.lower() == "readme.md":
            continue
        try:
            body = p.read_text(encoding="utf-8")
            meta: dict = {}
            side = p.with_name(p.name + ".metadata.json")
            if side.exists():
                raw = json.loads(side.read_text(encoding="utf-8"))
                meta = dict(raw.get("metadataAttributes", raw)) if isinstance(raw, dict) else {}
        except Exception as e:
            log.warning("skipping corpus file %s: %s", p.name, e)
            continue
        meta.setdefault("title", re.sub(r"[_-]+", " ", p.stem).strip())
        meta.setdefault("source", "manual")
        docs.append((body, meta))
    return docs


_index: dict[tuple, LocalIndex] = {}


def reset_local_index() -> None:
    _index.clear()


def local_index() -> LocalIndex:
    """Built once (lazily) per set of corpus folders, then cached."""
    extra = get_settings().kb_local_dir
    dirs = (str(CORPUS_DIR),) + ((extra,) if extra else ())
    if dirs not in _index:
        docs = [(body, attrs) for _, body, attrs in playbook_docs()]
        for d in dirs:
            if Path(d).is_dir():
                docs += _read_dir(Path(d))
        _index[dirs] = LocalIndex(docs)
        log.info("built-in manual search: %d documents", len(_index[dirs].docs))
    return _index[dirs]


def _local_search(query: str, k: int, min_score: float) -> list[Passage]:
    out: list[Passage] = []
    seen: set[tuple[str, str]] = set()
    for score, d in local_index().search(query, k * 2):
        if score < min_score:
            continue
        m = d.meta
        title = str(m.get("title") or "Repair manual")
        key = (title.lower(), d.text[:80].lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(Passage(text=d.text.strip()[:MAX_CHARS], title=title, source_url=m.get("source_url") or None,
                           source=str(m.get("source") or "manual"), score=score, license=m.get("license") or None))
    return out[:k]


async def retrieve(query: str, k: int | None = None) -> list[Passage]:
    s = get_settings()
    if not query.strip():
        return []
    k = k or s.kb_results
    if s.kb_id and s.bedrock_enabled:
        try:
            results = await asyncio.wait_for(asyncio.to_thread(_retrieve_sync, query, k), TIMEOUT_S)
            return parse_results(results, s.kb_min_score)
        except asyncio.TimeoutError:
            _warn("knowledge base retrieval timed out after %.0fs; using the built-in index", TIMEOUT_S)
        except Exception as e:
            _warn("knowledge base retrieval failed (%s); using the built-in index", e)
    try:
        return await asyncio.to_thread(_local_search, query[:1000], k, s.kb_min_score)
    except Exception as e:
        _warn("built-in manual search failed: %s", e)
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
