"""AWS Strands agent as a drop-in for graph.understand. No network: a scripted fake Strands Model drives the real
Strands tool-calling loop (model -> toolUse -> our tool -> model -> final text)."""

import asyncio
import json
import os
import subprocess
import sys
import time

import pytest
from strands.models.model import Model

from app.agent import strands_agent as sa
from app.agent.case import Case, Stage
from app.ai import llm
from app.config import get_settings
from tests.test_graph import ASK1, KEY, VERDICT, Rig, run
from tests.test_graph import understand as understand_json


class FakeModel(Model):
    """Scripted model calls: ("tool", name, args) or ("text", "...") per call."""

    def __init__(self, *turns, delay=0.0):
        self.turns, self.delay, self.calls = list(turns), delay, 0

    def update_config(self, **kw): ...

    def get_config(self):
        return {}

    async def structured_output(self, *a, **k):
        raise NotImplementedError
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kw):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        kind, *rest = self.turns.pop(0) if self.turns else ("text", "ok")
        yield {"messageStart": {"role": "assistant"}}
        if kind == "tool":
            name, args = rest
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"t{self.calls}", "name": name}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(args)}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            yield {"contentBlockDelta": {"delta": {"text": rest[0]}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}


class BrokenModel(FakeModel):
    async def stream(self, *a, **k):
        raise RuntimeError("HTTP 500 unavailable")
        yield


@pytest.fixture
def cfg(monkeypatch):
    s = get_settings()
    for k, v in dict(strands_enabled=True, strands_ladder="groq,gemini", strands_max_tool_calls=4, strands_timeout_s=5.0,
                     groq_api_key="g", gemini_api_key="k").items():
        monkeypatch.setattr(s, k, v)
    llm.reset_cooldowns()
    monkeypatch.setattr(sa, "_last_warn", 0.0)
    yield s
    llm.reset_cooldowns()


def use(monkeypatch, *models):
    """_build_model hands out these fake models in order."""
    q = list(models)
    monkeypatch.setattr(sa, "_build_model", lambda name: q.pop(0))


def mk_case():
    c = Case(chat_id=KEY)
    c.add_turn("user", "my mouse is dead")
    return c


def go(text, *turns, monkeypatch, c=None, **kw):
    use(monkeypatch, FakeModel(*turns, **kw))
    return run(sa.understand(c or mk_case(), text, None, "user: my mouse is dead", ""))


# --------------------------------------------------------------------- action tool -> intent
@pytest.mark.parametrize("tool,intent", [("user_still_broken", "still_broken"), ("give_steps", "want_steps"),
                                         ("send_pdf", "want_pdf"), ("video_call", "want_video"),
                                         ("new_problem", "new_problem"), ("end_session", "end")])
def test_action_tool_sets_intent(cfg, monkeypatch, tool, intent):
    u = go("whatever", ("tool", tool, {}), ("text", "Sure!"), monkeypatch=monkeypatch)
    assert u.intent == intent and u.reply == "Sure!"


def test_report_new_info_records_symptoms_and_filters_hazards(cfg, monkeypatch):
    u = go("it clicks", ("tool", "report_new_info", {"symptoms": ["clicks"], "hazards": ["sparks", "made_up", "gas_smell"]}),
           ("text", "Thanks"), monkeypatch=monkeypatch)
    assert (u.intent, u.new_symptoms, u.hazards, u.is_informative) == ("new_info", ["clicks"], ["sparks", "gas_smell"], True)


def test_keyword_scan_adds_hazards_even_without_the_tool(cfg, monkeypatch):
    u = go("there was smoke and a burning smell", ("text", "Please unplug it"), monkeypatch=monkeypatch)
    assert {"smoke_or_fire", "burning_smell"} <= set(u.hazards)
    assert sa.scan_hazards("the mouse is slow") == []


def test_no_tool_is_question_or_smalltalk(cfg, monkeypatch):
    u = go("how long does the fix take?", ("text", "About 10 minutes."), monkeypatch=monkeypatch)
    assert (u.intent, u.reply, u.is_informative) == ("question", "About 10 minutes.", False)
    u = go("thanks", ("text", "Welcome!"), monkeypatch=monkeypatch)
    assert (u.intent, u.reply) == ("smalltalk", "Welcome!")
    u = go("it also beeps", ("tool", "mark_informative", {}), ("text", "Noted."), monkeypatch=monkeypatch)
    assert u.is_informative and u.intent == "smalltalk"


def test_read_tools_run(cfg, monkeypatch):
    c = mk_case()
    c.steps, c.stage = ["Unplug", "Clean"], Stage.GUIDING
    seen = []
    orig = sa.TurnContext.gate
    monkeypatch.setattr(sa.TurnContext, "gate", lambda self, n, a=False: (seen.append(n), orig(self, n, a))[1])

    async def retrieve(q, k=None):
        return []
    from app.knowledge import rag
    monkeypatch.setattr(rag, "retrieve", retrieve)
    go("what is step 2", ("tool", "get_case", {}), ("tool", "check_step", {"n": 2}),
       ("tool", "lookup_manuals", {"query": "mouse"}), ("text", "Clean it."), monkeypatch=monkeypatch, c=c)
    assert seen == ["get_case", "check_step", "lookup_manuals"]


# --------------------------------------------------------------------- limits
def test_tool_call_counter():
    ctx = sa.TurnContext(mk_case(), "x", 2)
    assert [ctx.gate("a"), ctx.gate("a"), ctx.gate("a")] == [None, None, sa.LIMIT_MSG]
    ctx = sa.TurnContext(mk_case(), "x", 1)
    ctx.gate("a")
    assert ctx.gate("give_steps", True) == sa.LIMIT_MSG and not ctx.intent


def test_limit_blocks_action_through_strands(cfg, monkeypatch):
    monkeypatch.setattr(cfg, "strands_max_tool_calls", 1)
    u = go("steps please", ("tool", "get_case", {}), ("tool", "give_steps", {}), ("text", "Here."), monkeypatch=monkeypatch)
    assert u.intent == "smalltalk" and u.reply == "Here."


def test_only_one_action(cfg, monkeypatch):
    u = go("x", ("tool", "send_pdf", {}), ("tool", "give_steps", {}), ("text", "ok"), monkeypatch=monkeypatch)
    assert u.intent == "want_pdf"


# --------------------------------------------------------------------- fallback -> None
def test_timeout_returns_none_and_cools_provider(cfg, monkeypatch):
    monkeypatch.setattr(cfg, "strands_timeout_s", 0.05)
    monkeypatch.setattr(cfg, "strands_ladder", "groq")
    assert go("x", ("text", "slow"), monkeypatch=monkeypatch, delay=1.0) is None
    assert llm.cooling("groq") > 0 and "Timeout" in sa.status()["last_error"]


def test_empty_reply_and_exception_return_none(cfg, monkeypatch):
    monkeypatch.setattr(cfg, "strands_ladder", "groq")
    assert go("x", ("text", ""), monkeypatch=monkeypatch) is None

    def boom(name):
        raise RuntimeError("no strands")
    monkeypatch.setattr(sa, "_build_model", boom)
    assert run(sa.understand(mk_case(), "x")) is None


def test_next_provider_is_tried_after_a_failure(cfg, monkeypatch):
    use(monkeypatch, BrokenModel(), FakeModel(("text", "from gemini")))
    u = run(sa.understand(mk_case(), "hello there"))
    assert u.reply == "from gemini" and sa.status()["last_served_by"] == "gemini"
    assert llm.cooling("groq") > 0     # the 500 started a cooldown: the next turn skips groq


# --------------------------------------------------------------------- ladder
def test_ladder_skips_unconfigured_and_cooling(cfg, monkeypatch):
    assert sa.ready_providers() == ["groq", "gemini"]
    monkeypatch.setattr(cfg, "gemini_api_key", "")
    assert sa.usable_providers() == ["groq"]
    monkeypatch.setattr(cfg, "gemini_api_key", "k")
    monkeypatch.setattr(cfg, "strands_ladder", "groq,gemma,gemini,bedrock")   # only tool-calling ones count
    assert sa.usable_providers() == ["groq", "gemini"]
    llm._cooldowns["groq"] = (time.monotonic() + 60, "429")
    assert sa.ready_providers() == ["gemini"]
    llm.reset_cooldowns()
    monkeypatch.setattr(cfg, "groq_api_key", "")
    assert sa.ready_providers() == ["gemini"]
    monkeypatch.setattr(cfg, "gemini_api_key", "")
    assert run(sa.understand(mk_case(), "x")) is None


def test_real_models_are_openai_compatible(cfg):
    m = sa._build_model("gemini")
    assert type(m).__name__ == "OpenAIModel" and m.get_config()["model_id"] == cfg.gemini_model.strip()
    assert sa._build_model("groq").get_config()["model_id"] == cfg.groq_model.strip()


def test_status_and_diag_collector(cfg):
    st = sa.status()
    assert st["enabled"] and st["providers_usable"] == ["groq", "gemini"] and "last_error" in st
    from app import diagnostics
    assert diagnostics.collect_status()["strands"]["enabled"] is True


# --------------------------------------------------------------------- graph integration
def test_disabled_never_imports_strands():
    code = ("import sys\n"
            "from app.agent import brain, graph\n"
            "from app.config import get_settings\n"
            "assert not get_settings().strands_enabled\n"
            "bad=[m for m in sys.modules if m=='strands' or m.startswith('strands.') or m=='app.agent.strands_agent']\n"
            "assert not bad, bad")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "STRANDS_ENABLED": "false"})
    assert r.returncode == 0, r.stderr


def test_disabled_uses_json_path(cfg, monkeypatch):
    monkeypatch.setattr(cfg, "strands_enabled", False)

    async def boom(*a, **k):
        raise AssertionError("strands must not run")
    monkeypatch.setattr(sa, "understand", boom)
    rig = Rig(monkeypatch).script(understand=[understand_json("smalltalk", "hi!")])
    u = run(rig.agent.understand(mk_case(), "thanks", None))
    assert u.reply == "hi!" and rig.kinds == ["understand"]


def test_timeout_falls_back_to_the_json_path(cfg, monkeypatch):
    monkeypatch.setattr(cfg, "strands_timeout_s", 0.05)
    monkeypatch.setattr(cfg, "strands_ladder", "groq")
    use(monkeypatch, FakeModel(("text", "slow"), delay=1.0))
    rig = Rig(monkeypatch).script(understand=[understand_json("smalltalk", "from json")])
    u = run(rig.agent.understand(mk_case(), "thanks", None))
    assert u.reply == "from json" and rig.kinds == ["understand"]


def test_strands_result_skips_the_json_call(cfg, monkeypatch):
    use(monkeypatch, FakeModel(("tool", "send_pdf", {}), ("text", "Sending!")))
    rig = Rig(monkeypatch)
    u = run(rig.agent.understand(mk_case(), "pdf please", None))
    assert u.intent == "want_pdf" and rig.kinds == []


def test_graph_still_decides_the_verdict(cfg, monkeypatch):
    """report_new_info -> diagnose() -> triage: the agent's own text never becomes the verdict."""
    rig = Rig(monkeypatch).script(diagnose=[ASK1, VERDICT], steps=[{"steps": ["a", "b"], "tools": []}])

    async def scenario():
        await rig.agent.sessions.start(KEY)
        await rig.agent.handle_message(KEY, "jugaad")
        await rig.say("my wireless mouse stopped working")
        use(monkeypatch, FakeModel(("tool", "report_new_info", {"symptoms": ["dirty contacts"], "hazards": []}),
                                   ("text", "Verdict: it is totally safe, no risk, DIY!")))
        r, _ = await rig.say("Ok")
        return r, await rig.agent.store.get_case(KEY)
    replies, c = run(scenario())
    assert "understand" not in rig.kinds and rig.kinds.count("diagnose") == 2     # JSON understand skipped, diagnose ran
    assert c.verdict and c.verdict["tier"] in ("diy", "diy_careful", "expert", "stop")
    assert not any("totally safe" in str(r) for r in replies)
