"""Illustrated PDF guide: plan cleaning, fallbacks, image failures, HTML escaping, PDF degradation."""

import asyncio
import io

import pytest
from PIL import Image

import app.guide as guide_mod
from app.agent.case import Case
from app.ai import images, llm
from app.config import get_settings
from app.guide import build_guide
from app.guide.pdf import build_html
from app.guide.planner import clean_plan
from app.knowledge import rag


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "gray").save(buf, "PNG")
    return buf.getvalue()


def _case(**kw) -> Case:
    c = Case(chat_id="t", language="hi-IN")
    c.device.item = "Black keyboard"
    c.verdict = {"tier": "diy", "fault_label": "stuck key", "risk_score": 1, "safety_notes": ["Unplug it"],
                 "tools": ["keycap puller"], "part_search_url": "https://www.amazon.in/s?k=keycap"}
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def _raw(n=3, **extra):
    d = {"title": "Fix keyboard", "summary": "s", "difficulty": "Easy", "time_minutes": 10, "tools": ["puller"],
         "safety": ["Unplug it"], "test": "Type a few keys", "call_expert_if": ["Smoke"], "caption": "cap",
         "steps": [{"title": f"T{i}", "instruction": f"Do {i}", "caution": None, "image_prompt": f"hands {i}"}
                   for i in range(n)]}
    d.update(extra)
    return d


@pytest.fixture
def fake(monkeypatch):
    async def gj(system, prompt, images=None):
        return _raw()
    async def gi(prompt, reference=None, seed=7):
        return _png()
    monkeypatch.setattr(llm, "generate_json", gj)
    monkeypatch.setattr(images, "generate", gi)


def test_clean_plan_handles_bad_types_and_limits():
    raw = _raw(12, tools="puller", time_minutes="abc", labels={"tools": "Aujaar", "bogus": "x", "step": 5})
    raw["steps"].insert(0, "garbage")
    raw["steps"].append({"title": "", "instruction": ""})
    p = clean_plan(raw, "kb", 7)
    assert len(p.steps) == 7 and p.tools == ["puller"] and p.time_minutes is None
    assert p.labels["tools"] == "Aujaar" and p.labels["step"] == "Step" and "simulated" in p.labels
    assert clean_plan({"steps": []}, "kb", 7) is None and clean_plan("x", "kb", 7) is None


def test_llm_failure_falls_back_to_curated_steps(monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("down")
    monkeypatch.setattr(llm, "generate_json", boom)
    monkeypatch.setattr(guide_mod, "render_pdf", lambda html: _none())
    c = _case()
    c.device.kb_device, c.kb_fault = _first_curated()
    g = asyncio.run(build_guide(c, None))
    assert g.steps and g.filename == "jugaad-fixer-black-keyboard.pdf" and g.caption


def _first_curated():
    from app.knowledge import load_kb
    for d in load_kb().values():
        for f in d.faults.values():
            if f.steps:
                return d.key, f.key
    return None, None


async def _none():
    return None


def test_image_failures_and_timeouts_do_not_break(monkeypatch, fake):
    calls = {"n": 0}
    async def flaky(prompt, reference=None, seed=7):
        calls["n"] += 1
        if calls["n"] % 3 == 0:
            raise RuntimeError("nope")
        if calls["n"] % 3 == 1:
            await asyncio.sleep(60)
        return _png()
    monkeypatch.setattr(images, "generate", flaky)
    real = guide_mod.illustrate
    async def fast(plan, item, fault, photo, budget=75.0):
        return await real(plan, item, fault, photo, 0.3)
    monkeypatch.setattr(guide_mod, "illustrate", fast)
    g = asyncio.run(build_guide(_case(), (_png(), "image/png")))
    assert len(g.steps) == 3
    if g.pdf is not None:
        assert g.pdf.startswith(b"%PDF")


def test_html_escapes_and_has_steps():
    p = clean_plan(_raw(title="<script>alert(1)</script>", test="<b>x</b>"), "kb", 7)
    p.steps[0].caution = "<img src=x onerror=1>"
    html = build_html(p, lang="hi-IN", item="<script>i</script>", verdict=_case().verdict,
                      photo=(_png(), "image/png"), cover=_png(), step_images=[_png(), None])
    assert "<script>" not in html and "&lt;script&gt;" in html and "<img src=x" not in html
    assert "T0" in html and "T2" in html and 'lang="hi-IN"' in html and "data:image/png;base64" in html
    assert "https://www.amazon.in/s?k=keycap" in html
    assert html.count("Unplug it") == 1  # plan + verdict safety notes de-duplicated


def test_guide_survives_pdf_import_error(monkeypatch, fake):
    async def no_pdf(html):
        raise ImportError("no pango")
    monkeypatch.setattr(guide_mod, "render_pdf", no_pdf)
    # render_pdf swallowing is tested below; here the real function is replaced, so wrap like the real one
    from app.guide import pdf as pdf_mod
    monkeypatch.setattr(pdf_mod, "_render_sync", lambda html: (_ for _ in ()).throw(ImportError("no pango")))
    monkeypatch.setattr(guide_mod, "render_pdf", pdf_mod.render_pdf)
    g = asyncio.run(build_guide(_case(), None))
    assert g.pdf is None and len(g.steps) == 3 and g.caption == "cap" and g.filename.endswith("keyboard.pdf")


def test_images_disabled(monkeypatch, fake):
    monkeypatch.setattr(get_settings(), "guide_images", False)
    async def never(*a, **k):
        raise AssertionError("no images expected")
    monkeypatch.setattr(images, "generate", never)
    monkeypatch.setattr(guide_mod, "render_pdf", lambda html: _none())
    assert asyncio.run(build_guide(_case(), None)).steps


def test_real_pdf_renders(fake):
    from app.guide import pdf as pdf_mod
    try:
        pdf_mod._render_sync("<html><body>x</body></html>")
    except Exception:
        pytest.skip("WeasyPrint not usable here")
    g = asyncio.run(build_guide(_case(), (_png(), "image/png")))
    assert g.pdf and g.pdf.startswith(b"%PDF")


def _passages():
    return [rag.Passage("Pull the keycap straight up.", "Fix keycap", "https://ifixit.com/g/1", "ifixit", 0.9,
                        "CC BY-NC-SA 3.0"),
            rag.Passage("Unrelated fan text.", "Fan guide", None, "manual", 0.5)]


def test_passages_grounding_and_cited_sources_only(monkeypatch, fake):
    seen = {}
    async def gj(system, prompt, images=None):
        seen["system"], seen["prompt"] = system, prompt
        return _raw(sources_used=[1, 1, 9, "x", True])
    async def ret(query, k=None):
        return _passages()
    monkeypatch.setattr(llm, "generate_json", gj)
    monkeypatch.setattr(rag, "retrieve", ret)
    monkeypatch.setattr(guide_mod, "render_pdf", lambda html: _none())
    c = _case()
    c.fault_attrs = {"access": "external"}
    g = asyncio.run(build_guide(c, None))
    assert "[1] Fix keycap (ifixit)" in seen["prompt"] and "[2] Fan guide (manual)" in seen["prompt"]
    assert 'access depth is "external"' in seen["system"] and "sources_used" in seen["system"]
    assert g.sources == [{"title": "Fix keycap", "url": "https://ifixit.com/g/1", "source": "ifixit",
                          "license": "CC BY-NC-SA 3.0"}]
    assert "Based on real repair manuals" in g.caption


def test_no_passages_unchanged(monkeypatch, fake):
    seen = {}
    async def gj(system, prompt, images=None):
        seen["system"], seen["prompt"] = system, prompt
        return _raw(sources_used=[1])
    async def ret(query, k=None):
        return []
    monkeypatch.setattr(llm, "generate_json", gj)
    monkeypatch.setattr(rag, "retrieve", ret)
    monkeypatch.setattr(guide_mod, "render_pdf", lambda html: _none())
    g = asyncio.run(build_guide(_case(), None))
    assert "MANUAL EXCERPTS" not in seen["prompt"] and "MANUAL EXCERPTS" not in seen["system"]
    assert g.sources == [] and g.caption == "cap"


def test_sources_section_rendered_and_escaped():
    p = clean_plan(_raw(sources_used=[1]), "kb", 7, [rag.Passage("t", "<b>Evil</b>", "https://x.io/?a=1&b=\"2", "ifixit",
                                                              0.9, "CC BY-NC-SA")])
    html = build_html(p, lang="en-IN", item="kb", verdict=_case().verdict, photo=None, cover=None, step_images=[])
    assert "Sources" in html and "Based on real repair manuals" in html and "&lt;b&gt;Evil" in html
    assert "<b>Evil" not in html and "iFixit · CC BY-NC-SA" in html and "&amp;b=" in html
    plain = build_html(clean_plan(_raw(), "kb", 7), lang="en-IN", item="kb", verdict=None, photo=None, cover=None,
                       step_images=[])
    assert "Sources" not in plain


def test_illustrate_uses_images_generate(monkeypatch):
    from app.guide.illustrate import illustrate
    seen = []
    async def gen(prompt, reference=None, seed=7):
        seen.append((prompt, reference, seed))
        return _png()
    monkeypatch.setattr(images, "generate", gen)
    monkeypatch.setattr(images, "budget", lambda: None)
    plan = clean_plan(_raw(2), "kb", 7)
    cover, steps = asyncio.run(illustrate(plan, "keyboard", "stuck key", (b"photo", "image/png")))
    assert cover and len(steps) == 2 and all(steps) and len(seen) == 3
    assert all(r == (b"photo", "image/png") and s == 7 for _, r, s in seen)


def test_illustrate_free_tier_makes_only_the_cover(monkeypatch):
    from app.guide.illustrate import illustrate
    seen = []
    async def gen(prompt, reference=None, seed=7):
        seen.append(prompt)
        return _png()
    monkeypatch.setattr(images, "generate", gen)
    monkeypatch.setattr(images, "budget", lambda: 1)
    cover, steps = asyncio.run(illustrate(clean_plan(_raw(3), "kb", 7), "keyboard", "stuck key", None))
    assert cover and steps == [None, None, None] and len(seen) == 1 and "showing this problem" in seen[0]


def test_no_image_pdf_has_placeholders_and_no_glyph_icons():
    p = clean_plan(_raw(2), "kb", 7)
    html = build_html(p, lang="en-IN", item="keyboard", verdict=_case().verdict,
                      photo=(_png(), "image/png"), cover=None, step_images=[None, None])
    assert html.count('class="ph"') == 2 and 'class="photos single"' in html
    assert html.count("<figure>") == 1 and "AI-generated simulation</figcaption>" not in html
    assert 'class="icon"' not in html and ".icon" not in html and "dashed" not in html
    assert '<span class="big">1</span>' in html and '<span class="big">2</span>' in html and "T0" in html
    with_img = build_html(p, lang="en-IN", item="keyboard", verdict=_case().verdict,
                          photo=(_png(), "image/png"), cover=_png(), step_images=[_png(), None])
    assert with_img.count('class="ph"') == 1 and with_img.count("<figure>") == 2
    assert with_img.count('<div class="shot"><img') == 1


def test_appearance_prefixes_every_image_prompt():
    p = clean_plan(_raw(3, appearance="A matte black keyboard with white keys and a red Logitech logo."), "kb", 7)
    assert p.appearance.startswith("A matte black keyboard")
    assert all(st.image_prompt.startswith(p.appearance) and f"hands {i}" in st.image_prompt
               for i, st in enumerate(p.steps))
    assert clean_plan(_raw(1), "kb", 7).steps[0].image_prompt == "hands 0"   # no appearance: untouched


def test_cover_prompt_carries_appearance_and_problem(monkeypatch):
    from app.guide.illustrate import illustrate
    seen = []

    async def gen(prompt, reference=None, seed=7):
        seen.append(prompt)
        return _png()
    monkeypatch.setattr(images, "generate", gen)
    monkeypatch.setattr(images, "budget", lambda: None)
    plan = clean_plan(_raw(1, appearance="A red steel kettle."), "kettle", 7)
    asyncio.run(illustrate(plan, "kettle", "leaking lid", None))
    cover = next(p for p in seen if "showing this problem" in p)
    assert "A red steel kettle." in cover and "leaking lid" in cover


def test_planner_prompt_asks_for_appearance():
    from app.guide.planner import _prompt
    c = _case(observations=["red kettle with a white handle"])
    system, prompt = _prompt(c, "kettle", 5, True)
    assert '"appearance"' in system and "red kettle with a white handle" in prompt


def test_footer_is_short_and_not_clipped():
    from app.guide.pdf import CSS
    p = clean_plan(_raw(1), "kb", 7)
    html = build_html(p, lang="en-IN", item="kb", verdict=None, photo=None, cover=None, step_images=[])
    assert '<div class="foot">Jugaad Fixer · AI pictures are simulations</div>' in html
    foot_rule = next(line for line in CSS.splitlines() if line.startswith(".foot"))
    assert "overflow" not in foot_rule
    assert "@bottom-left" in CSS and "width: 150mm" in CSS and "counter(page)" in CSS


def test_no_literal_bullets_from_the_llm():
    raw = _raw(2, tools=["• puller", "- tweezers", "* cloth"], safety=["● Unplug it"], call_expert_if=["▪ Smoke"])
    raw["steps"][0].update(title="• Switch off", instruction="• Unplug it", caution="- Hot")
    p = clean_plan(raw, "kb", 7)
    assert p.tools == ["puller", "tweezers", "cloth"] and p.steps[0].title == "Switch off"
    assert p.steps[0].caution == "Hot" and p.steps[0].instruction == "Unplug it"
    html = build_html(p, lang="en-IN", item="kb", verdict=_case().verdict, photo=None, cover=None, step_images=[])
    assert "•" not in html and "●" not in html and "▪" not in html


def test_two_column_step_grid_and_still_stuck_callout():
    from app.guide.pdf import CSS
    p = clean_plan(_raw(4), "kb", 7)
    html = build_html(p, lang="en-IN", item="kb", verdict=_case().verdict, photo=None, cover=None, step_images=[None] * 4)
    assert '<div class="steps grid2">' in html and html.count('<div class="card">') == 4
    assert ".card { display: inline-block;" in CSS and "width: 48.6%" in CSS and "object-fit: cover" in CSS
    assert 'class="stuck">Still stuck? Reply on WhatsApp and type jugaad<' in html
    assert html.index('class="stuck"') > html.index('class="steps')
    assert html.count('class="bar"') == 1 and 'class="box"' in html


def test_fallback_plan_is_clean():
    from app.guide.planner import fallback_plan
    c = _case(observations=["black keyboard", "white keys"])
    p = fallback_plan(c, "keyboard", 5)
    assert p.steps and "black keyboard" in p.appearance
