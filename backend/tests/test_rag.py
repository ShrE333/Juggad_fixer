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
    monkeypatch.setattr(s, "bedrock_enabled", True)
    monkeypatch.setattr(rag, "_last_warn", 0.0)
    monkeypatch.setattr(rag, "_local_search", lambda q, k, m: [])   # these tests are about the Bedrock path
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
    monkeypatch.setattr(kb, "kb_id", "KB1")
    monkeypatch.setattr(kb, "bedrock_enabled", False)
    assert asyncio.run(rag.retrieve("keyboard")) == []   # Bedrock disabled: never called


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


# ---- built-in BM25 search -------------------------------------------------------------

@pytest.fixture
def local(monkeypatch, tmp_path):
    s = get_settings()
    monkeypatch.setattr(s, "kb_id", "")
    monkeypatch.setattr(s, "kb_min_score", 0.35)
    monkeypatch.setattr(s, "kb_local_dir", str(tmp_path))
    monkeypatch.setattr(rag, "CORPUS_DIR", tmp_path / "none")
    monkeypatch.setattr(rag, "_last_warn", 0.0)
    rag.reset_local_index()
    yield tmp_path
    rag.reset_local_index()


def test_local_finds_playbook(local):
    out = asyncio.run(rag.retrieve("repair mixer jar not spinning"))
    assert out and out[0].title.startswith("Mixer grinder") and out[0].source == "playbook"
    assert out[0].score == 1.0 and all(0 <= p.score <= 1 for p in out) and len(out[0].text) <= 1500


def test_local_unrelated_and_blank_return_nothing(local):
    assert asyncio.run(rag.retrieve("quantum chromodynamics lagrangian")) == []
    assert asyncio.run(rag.retrieve("   ")) == []


def test_local_min_score_filters(local, monkeypatch):
    q = "repair mixer jar not spinning"
    loose = asyncio.run(rag.retrieve(q))
    monkeypatch.setattr(get_settings(), "kb_min_score", 0.999)
    strict = asyncio.run(rag.retrieve(q))
    assert 0 < len(strict) < len(loose)


def test_local_corpus_files_sidecar_and_devanagari(local):
    (local / "cooler.md").write_text("# \u0915\u0942\u0932\u0930 \u092a\u0902\u092a\n\u0915\u0942\u0932\u0930 \u0915\u093e \u092a\u093e\u0928\u0940 \u0928\u0939\u0940\u0902 \u0906 \u0930\u0939\u093e: \u092a\u0902\u092a \u0938\u093e\u092b \u0915\u0930\u0947\u0902\u0964", encoding="utf-8")
    (local / "cooler.md.metadata.json").write_text(json.dumps({"metadataAttributes": {
        "title": "Cooler pump", "source_url": "https://ifixit.com/g/9", "source": "ifixit",
        "license": "CC BY-NC-SA 3.0"}}), encoding="utf-8")
    (local / "README.md").write_text("zzyzx readme should never be indexed", encoding="utf-8")
    (local / "plain-guide.md").write_text("Descale the zorblat kettle element with vinegar.", encoding="utf-8")
    rag.reset_local_index()
    cooler, water = "\u0915\u0942\u0932\u0930", "\u092a\u093e\u0928\u0940"
    assert rag.tokenize(f"{cooler} \u0915\u093e {water}") == [cooler, water]   # matras stay inside words
    out = asyncio.run(rag.retrieve(f"{cooler} {water}"))
    assert out and out[0].title == "Cooler pump" and out[0].source == "ifixit"
    assert out[0].source_url == "https://ifixit.com/g/9" and out[0].license == "CC BY-NC-SA 3.0"
    assert asyncio.run(rag.retrieve("zzyzx readme")) == []
    plain = asyncio.run(rag.retrieve("zorblat kettle descale"))
    assert plain and plain[0].title == "plain guide" and plain[0].source == "manual" and plain[0].license is None


def test_local_index_is_cached(local, monkeypatch):
    asyncio.run(rag.retrieve("mixer jar"))
    monkeypatch.setattr(rag, "playbook_docs", lambda: pytest.fail("index rebuilt"))
    asyncio.run(rag.retrieve("mixer jar"))


def test_falls_back_to_local_when_bedrock_kb_errors(local, monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "kb_id", "KB1")
    monkeypatch.setattr(s, "bedrock_enabled", True)

    def boom(kw):
        raise RuntimeError("Operation not allowed")
    _fake(monkeypatch, boom)
    out = asyncio.run(rag.retrieve("repair mixer jar not spinning"))
    assert out and out[0].title.startswith("Mixer grinder")


def test_bedrock_disabled_skips_kb_and_uses_local(local, monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "kb_id", "KB1")
    monkeypatch.setattr(s, "bedrock_enabled", False)
    _fake(monkeypatch, lambda kw: pytest.fail("Bedrock must not be called"))
    assert asyncio.run(rag.retrieve("repair mixer jar not spinning"))


def test_ingest_local_writes_corpus_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest_kb, "CORPUS_DIR", tmp_path / "corpus")
    assert ingest_kb.main(["--playbooks", "--local"]) == 0
    files = list((tmp_path / "corpus").glob("playbook-*.md"))
    assert files and (tmp_path / "corpus" / (files[0].name + ".metadata.json")).exists()
