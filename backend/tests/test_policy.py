"""Cedar safety policies: a veto layer that can only make a home-repair verdict stricter."""

import dataclasses
import random

import pytest
from fastapi.testclient import TestClient

from app.agent import policy, triage
from app.agent.triage import SEVERITY, Tier, TriageInput, evaluate
from app.config import get_settings
from app.knowledge import load_kb


def raw(**kw) -> triage.Verdict:
    """Triage verdict with the policy layer switched off."""
    kw.setdefault("item", "thing")
    s = get_settings()
    old, s.policy_enabled = s.policy_enabled, False
    try:
        return evaluate(TriageInput(**kw))
    finally:
        s.policy_enabled = old


def diy(**kw) -> triage.Verdict:
    """A verdict that triage called DIY, for feeding the policy layer directly."""
    return dataclasses.replace(raw(**kw), tier=Tier.DIY)


def ctx(**kw) -> dict:
    base = {"tier": "diy", "access_depth": 0, "skill_level": 0, "energy": [], "hazards": [], "special_tools": [],
            "safety_critical": False, "under_warranty": False, "user_skill": "some"}
    return {**base, **kw}


def fired(**kw) -> set[str]:
    return {p.id for p in policy.matched_policies(ctx(**kw))}


def test_policies_validate_against_schema():
    import cedarpy

    res = cedarpy.validate_policies(policy.POLICY_PATH.read_text(encoding="utf-8"),
                                    policy.SCHEMA_PATH.read_text(encoding="utf-8"))
    assert res.validation_passed, res.errors


def test_every_policy_is_annotated_and_ids_unique():
    infos = policy.parse_policies(policy.POLICY_PATH.read_text(encoding="utf-8"))
    ids = [p.id for p in infos]
    assert len(ids) == len(set(ids)) and not any(i.startswith("policy") for i in ids)
    for p in infos:
        assert p.reason
        assert (p.effect == "permit") == (p.escalate is None)
        assert p.escalate in (None, "stop", "expert", "warranty")
    assert [p["id"] for p in policy.policy_summary()] == ids


@pytest.mark.parametrize("pid,case", [
    ("live_danger", dict(hazards=["gas_smell"])),
    ("live_danger", dict(hazards=["sparks"])),
    ("damaged_battery_or_sealed_system", dict(hazards=["swollen_battery"])),
    ("mains_internals", dict(energy=["mains_electricity"], access_depth=3)),
    ("stored_charge_or_high_voltage", dict(energy=["stored_charge"], access_depth=2)),
    ("stored_charge_or_high_voltage", dict(energy=["high_voltage"], access_depth=2)),
    ("open_lithium_cells", dict(energy=["lithium_battery"], access_depth=3)),
    ("gas_or_fuel_beyond_outside", dict(energy=["gas_or_fuel"], access_depth=1)),
    ("refrigerant_or_sealed_system", dict(energy=["refrigerant"], access_depth=1)),
    ("refrigerant_or_sealed_system", dict(access_depth=4)),
    ("safety_critical_skilled_repair", dict(safety_critical=True, skill_level=2)),
    ("novice_specialist_work", dict(user_skill="novice", special_tools=["soldering"])),
    ("novice_specialist_work", dict(user_skill="novice", skill_level=4)),
    ("warranty_opening", dict(under_warranty=True, access_depth=2)),
])
def test_each_forbid_fires_and_maps_to_its_id(pid, case):
    assert pid in fired(**case)


def test_positional_ids_map_to_annotation_ids_and_reasons():
    infos = policy.parse_policies(policy.POLICY_PATH.read_text(encoding="utf-8"))
    hits = policy.matched_policies(ctx(under_warranty=True, access_depth=2))
    assert [h.id for h in hits] == ["warranty_opening"]
    assert hits[0].reason == next(p.reason for p in infos if p.id == "warranty_opening")
    assert infos[0].effect == "permit" and infos[-1].id == "warranty_opening"  # last policy: no off-by-one


@pytest.mark.parametrize("case", [
    dict(),
    dict(energy=["lithium_battery"], access_depth=1),                      # swapping a sealed pack is fine
    dict(energy=["mains_electricity"], access_depth=2),
    dict(energy=["gas_or_fuel"], access_depth=0),
    dict(energy=["mains_electricity"], access_depth=3, user_skill="experienced"),  # as triage allows
    dict(hazards=["cracked_glass", "sharp_edges"], access_depth=1),
    dict(safety_critical=True, skill_level=1),
])
def test_benign_cases_pass(case):
    assert fired(**case) == set()


def test_benign_diy_is_unchanged():
    v = evaluate(TriageInput(item="remote", access="external", skill="none"))
    assert v.tier == Tier.DIY and v.policies == []


def test_swapping_sealed_lithium_pack_stays_diy():
    v = evaluate(TriageInput(item="torch", access="user_serviceable", skill="basic", energy_sources=["lithium_battery"]))
    assert v.tier in (Tier.DIY, Tier.DIY_CAREFUL) and v.policies == []


def test_sparks_escalate_to_stop_with_policy_reason():
    # Triage normally floors sparks to STOP itself; hand the policy a DIY verdict directly.
    v = policy.review(TriageInput(item="fan", hazards=["sparks"]), diy(item="fan"))
    assert v.tier == Tier.STOP and v.policies == ["live_danger"] and v.risk_score == 10
    assert v.reasons[0].startswith("Safety policy: ") and v.service_search_url
    assert v.curated_steps == [] and v.part_search_url is None


def test_warranty_escalation():
    base = dataclasses.replace(raw(item="mixer", access="open_casing"), tier=Tier.DIY_CAREFUL)
    v = policy.review(TriageInput(item="mixer", access="open_casing", under_warranty=True), base)
    assert v.tier == Tier.WARRANTY and v.policies == ["warranty_opening"] and v.service_search_url


def test_strictest_escalation_wins():
    inp = TriageInput(item="gadget", access="open_casing", under_warranty=True, hazards=["swollen_battery"],
                      energy_sources=["stored_charge"])
    base = dataclasses.replace(raw(item="gadget", access="open_casing"), tier=Tier.DIY_CAREFUL, depth=2)
    v = policy.review(inp, base)
    assert v.tier == Tier.EXPERT
    assert {"damaged_battery_or_sealed_system", "stored_charge_or_high_voltage", "warranty_opening"} <= set(v.policies)
    assert v.reasons[0].startswith("Safety policy: ")
    inp.hazards.append("gas_smell")
    assert policy.review(inp, base).tier == Tier.STOP


def test_review_keeps_fault_and_links():
    base = raw(item="stove", brand="Usha", energy_sources=["gas_or_fuel"], access="user_serviceable", part_needed="valve")
    v = policy.review(TriageInput(item="stove", brand="Usha", energy_sources=["gas_or_fuel"]),
                      dataclasses.replace(base, tier=Tier.DIY, depth=1))
    assert v.tier == Tier.EXPERT and v.fault_label == base.fault_label
    assert v.service_search_url and "Usha" in v.service_search_url and v.part_search_url is None


def test_policy_never_makes_verdict_less_strict():
    rnd = random.Random(1234)
    kb = [(d.key, f.key) for d in load_kb().values() for f in d.faults.values()]
    energies = [e for e in triage.ENERGY_DANGER_DEPTH if e != "none"]
    for _ in range(600):
        kw = dict(
            item="thing",
            access=rnd.choice(list(triage.ACCESS)),
            skill=rnd.choice(list(triage.SKILL)),
            energy_sources=rnd.sample(energies, rnd.randint(0, 3)),
            special_tools=rnd.choice([[], ["screwdriver"], ["soldering iron"], ["welding"], ["pressure gauge"]]),
            safety_critical=rnd.random() < 0.3,
            hazards=rnd.sample(list(triage.HAZARDS), rnd.randint(0, 2)),
            user_skill=rnd.choice(["novice", "some", "experienced"]),
            under_warranty=rnd.choice([None, True, False]),
        )
        if rnd.random() < 0.3:
            kw["kb_device"], kw["kb_fault"] = rnd.choice(kb)
        before = raw(**kw)
        after = evaluate(TriageInput(**kw))
        assert SEVERITY[after.tier] >= SEVERITY[before.tier], kw
        if after.tier != before.tier:
            assert after.policies and after.reasons[0].startswith("Safety policy: ")
        else:
            assert after.policies == []


def test_never_reviews_a_non_diy_verdict():
    v = dataclasses.replace(raw(item="x"), tier=Tier.EXPERT)
    assert policy.review(TriageInput(item="x", hazards=["sparks"]), v) is v


def test_disabled_flag_passes_through(monkeypatch):
    monkeypatch.setattr(get_settings(), "policy_enabled", False)
    v = diy(item="x")
    assert policy.review(TriageInput(item="x", hazards=["sparks"]), v) is v


def test_engine_failure_passes_through_and_logs_once(monkeypatch, caplog):
    def boom(_):
        raise RuntimeError("cedar exploded")

    monkeypatch.setattr(policy, "matched_policies", boom)
    monkeypatch.setattr(policy, "_error_logged", False)
    inp, v = TriageInput(item="x", hazards=["sparks"]), diy(item="x")
    with caplog.at_level("ERROR"):
        assert policy.review(inp, v) is v
        assert policy.review(inp, v) is v
    assert len([r for r in caplog.records if r.levelname == "ERROR"]) == 1


def test_import_failure_passes_through(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "cedarpy":
            raise ImportError("no cedarpy")
        return real(name, *a, **k)

    v = diy(item="x")
    policy._load.cache_clear()
    monkeypatch.setattr(policy, "_error_logged", True)
    with monkeypatch.context() as m:
        m.setattr(builtins, "__import__", fake)
        assert policy.review(TriageInput(item="x", hazards=["sparks"]), v) is v
        st = policy.status()
        assert st["loaded"] is False and "cedarpy" in st["error"]
        assert policy.policy_summary() == []
    policy._load.cache_clear()
    assert policy.status()["loaded"] is True


def test_verdict_dict_includes_policies():
    assert evaluate(TriageInput(item="remote", access="external", skill="none")).to_dict()["policies"] == []


def test_api_policies_lists_ids():
    from app.main import app

    r = TestClient(app).get("/api/policies")
    assert r.status_code == 200
    body = r.json()
    ids = {p["id"] for p in body["policies"]}
    assert {"live_danger", "mains_internals", "warranty_opening", "allow_home_repair"} <= ids
    assert body["status"]["loaded"] is True and body["status"]["count"] == len(body["policies"])
    assert all(p["source"] for p in body["policies"])


# Curated playbooks that triage calls DIY must survive Cedar unless a policy is intentionally stricter.
INTENTIONALLY_STRICTER: dict[tuple[str, str], str] = {}


def test_curated_diy_faults_consistent_with_policies():
    stricter = []
    for d in load_kb().values():
        for f in d.faults.values():
            kw = dict(item=d.label, kb_device=d.key, kb_fault=f.key)
            before = raw(**kw)
            if before.tier not in (Tier.DIY, Tier.DIY_CAREFUL):
                continue
            after = evaluate(TriageInput(**kw))
            if after.tier != before.tier:
                stricter.append((d.key, f.key, after.policies))
    assert {(d, f) for d, f, _ in stricter} == set(INTENTIONALLY_STRICTER), stricter
