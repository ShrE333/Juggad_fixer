"""Knowledge-base retrieval (fake Bedrock client) and the ingestion script's document building."""

import asyncio
import json

import pytest

from app.agent.case import Case
from app.config import get_settings
from app.knowledge import rag
from scripts import ingest_kb


def _res(text, score, title="Fix keyboard", **meta):
    m = {"title": title, "source_url": "https://ifixit.com/g/1", "source": "ifixit", "license": "CC BY-NC-SA 3.0"}
    m.update(meta)
    return {"content": {"text": text}, "score": score, "metadata": m,
            "location": {"s3Location": {"uri": "s3://b/kb/ifixit-1-fix.md"}}}


@pytest.fixture
def kb(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "kb_id", "KB1")
    monkeypatch.setattr(s, "kb_min_score", 0.35)
    monkeypatch.setattr(rag, "_last_warn", 0.0)
    return s


def _fake(monkeypatch, fn):
    class C:
        def retrieve(self, **kw):
            return fn(kw)
    monkeypatch.setattr(rag, "client", lambda svc, region: C())


def test_retrieve_maps_filters_dedups(monkeypatch, kb):
    seen = {}
    def fn(kw):
        seen.update(kw)
        return {"retrievalResults": [_res("a" * 3000, 0.9), _res("a" * 3000, 0.8), _res("low", 0.1),
                                     _res("other", 0.6, title="Other")]}
    _fake(monkeypatch, fn)
    out = asyncio.run(rag.retrieve("x" * 2000))
    assert [p.title for p in out] == ["Fix keyboard", "Other"] and len(out[0].text) == 1500
    assert out[0].source == "ifixit" and out[0].license == "CC BY-NC-SA 3.0" and out[0].source_url
    assert seen["knowledgeBaseId"] == "KB1" and len(seen["retrievalQuery"]["text"]) == 1000
    assert seen["retrievalConfiguration"]["vectorSearchConfiguration"]["numberOfResults"] == kb.kb_results


def test_retrieve_never_raises(monkeypatch, kb):
    assert asyncio.run(rag.retrieve("")) == []
    def boom(kw):
        raise RuntimeError("denied")
    _fake(monkeypatch, boom)
    assert asyncio.run(rag.retrieve("keyboard")) == []
    monkeypatch.setattr(rag, "TIMEOUT_S", 0.05)
    import time
    _fake(monkeypatch, lambda kw: time.sleep(0.5) or {"retrievalResults": []})
    assert asyncio.run(rag.retrieve("keyboard")) == []
    monkeypatch.setattr(kb, "kb_id", "")
    _fake(monkeypatch, lambda kw: pytest.fail("no call without kb_id"))
    assert asyncio.run(rag.retrieve("keyboard")) == []


def test_query_and_context():
    c = Case(chat_id="t")
    c.device.item, c.device.brand, c.device.model = "keyboard", "Logitech", "K120"
    c.fault_description = "stuck key"
    c.symptoms = ["key stuck", "sticky", "noisy", "ignored"]
    q = rag.query_for(c)
    assert "keyboard" in q and "Logitech K120" in q and "stuck key" in q and "noisy" in q and "ignored" not in q
    ps = [rag.Passage("do x", "T1", None, "ifixit", 0.9), rag.Passage("do y", "T2", None, "manual", 0.8)]
    assert rag.context_block(ps) == "[1] T1 (ifixit)\ndo x\n\n[2] T2 (manual)\ndo y"


GUIDE = {"guideid": 42, "title": "Replace <Key>", "category": "Keyboard", "difficulty": "Easy",
         "url": "https://www.ifixit.com/Guide/42", "tools": [{"text": "Keycap puller"}],
         "parts": [{"text": "Switch"}],
         "steps": [{"lines": [{"text_raw": "Pull the cap."}, {"text_raw": "Set aside."}]},
                   {"lines": [{"text_raw": "  "}]}, {"lines": [{"text_raw": "Press new cap."}]}]}


def test_ifixit_doc_and_sidecar():
    name, md, attrs = ingest_kb.ifixit_doc(GUIDE)
    assert name == "ifixit-42-keyboard-replace-key.md"  # device prefixed: "Replace <Key>" alone is vague
    assert "1. Pull the cap. Set aside." in md and "2. Press new cap." in md and "Tools: Keycap puller" in md
    assert "https://www.ifixit.com/Guide/42" in md and "CC BY-NC-SA 3.0" in md
    side = json.loads(ingest_kb.sidecar(attrs))["metadataAttributes"]
    assert side == {"title": "Keyboard Replace <Key>", "source_url": "https://www.ifixit.com/Guide/42", "source": "ifixit",
                    "license": "CC BY-NC-SA 3.0", "device": "Keyboard"}
    assert ingest_kb.ifixit_doc({"title": "x", "steps": []}) is None


def test_playbooks_and_local_write(tmp_path):
    docs = ingest_kb.playbook_docs()
    assert docs and all(a["source"] == "playbook" for _, _, a in docs)
    pdf = tmp_path / "Bajaj_mixer-manual.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    files = ingest_kb.write_local(tmp_path / "out", docs[:1], ingest_kb.manual_files(tmp_path))
    names = {n for n, _ in files}
    assert "Bajaj_mixer-manual.pdf.metadata.json" in names and (tmp_path / "out" / docs[0][0]).exists()
    side = json.loads((tmp_path / "out" / "Bajaj_mixer-manual.pdf.metadata.json").read_text())
    assert side["metadataAttributes"] == {"title": "Bajaj mixer manual", "source": "manual"}
