"""The triage engine must give sane, safe answers for ANY kind of object."""

from app.agent.triage import Tier, TriageInput, evaluate


def t(**kw) -> Tier:
    kw.setdefault("item", "thing")
    return evaluate(TriageInput(**kw)).tier


# --- playbook fast path -------------------------------------------------------
def test_playbook_mixer_coupler_is_diy_with_amazon_part():
    v = evaluate(TriageInput(item="mixer", kb_device="mixer_grinder", kb_fault="jar_coupler_worn", brand="Bajaj"))
    assert v.tier == Tier.DIY
    assert v.part_search_url and "amazon.in" in v.part_search_url and "Bajaj" in v.part_search_url
    assert v.curated_steps
    assert any("Unplug" in s for s in v.safety_notes)  # mains appliance


def test_playbook_tolerated_hazard_does_not_escalate():
    v = evaluate(TriageInput(item="mixer", kb_device="mixer_grinder", kb_fault="overload_tripped", hazards=["burning_smell"]))
    assert v.tier == Tier.DIY


def test_microwave_not_heating_is_expert():
    assert t(item="microwave", kb_device="microwave", kb_fault="not_heating") == Tier.EXPERT


# --- generic objects (no playbook) -------------------------------------------
def test_wobbly_chair_is_careful_diy_because_safety_critical():
    assert t(item="wooden chair", access="external", skill="basic", safety_critical=True) == Tier.DIY_CAREFUL


def test_broken_load_bearing_weld_needs_expert():
    assert t(item="metal ladder", access="internal_live", skill="specialist", safety_critical=True) == Tier.EXPERT


def test_toy_battery_swap_is_diy():
    assert t(item="RC car", access="user_serviceable", skill="none", energy_sources=["lithium_battery"]) == Tier.DIY


def test_opening_lithium_pack_needs_expert():
    assert t(item="power bank", access="internal_live", skill="intermediate", energy_sources=["lithium_battery"]) == Tier.EXPERT


def test_gas_stove_beyond_outside_is_expert():
    assert t(item="gas stove", access="user_serviceable", skill="basic", energy_sources=["gas_or_fuel"]) == Tier.EXPERT


def test_cleaning_gas_stove_burner_is_diy():
    assert t(item="gas stove", access="external", skill="none", energy_sources=["gas_or_fuel"]) == Tier.DIY


def test_soldering_requirement_raises_depth():
    assert t(item="speaker", access="open_casing", skill="basic", special_tools=["soldering iron"]) == Tier.EXPERT


def test_experienced_user_may_open_mains_appliance_carefully():
    v = evaluate(TriageInput(item="table fan", access="internal_live", skill="intermediate",
                             energy_sources=["mains_electricity"], user_skill="experienced"))
    assert v.tier == Tier.DIY_CAREFUL
    assert any("unplugged" in s for s in v.safety_notes)


def test_stored_charge_never_relaxed_for_experienced():
    assert t(item="microwave", access="open_casing", skill="intermediate",
             energy_sources=["stored_charge"], user_skill="experienced") == Tier.EXPERT


# --- hazards & warranty -----------------------------------------------------
def test_sparks_force_stop():
    v = evaluate(TriageInput(item="extension board", access="external", hazards=["sparks"]))
    assert v.tier == Tier.STOP and v.risk_score == 10 and v.service_search_url


def test_swollen_battery_phone_is_expert():
    assert t(item="phone", access="user_serviceable", hazards=["swollen_battery"]) == Tier.EXPERT


def test_warranty_beats_opening():
    assert t(item="laptop", access="open_casing", skill="basic", under_warranty=True) == Tier.WARRANTY


def test_warranty_ignored_for_external_fix():
    assert t(item="laptop", access="external", skill="none", under_warranty=True) == Tier.DIY


def test_warranty_never_hides_danger():
    assert t(item="laptop", access="external", under_warranty=True, hazards=["smoke_or_fire"]) == Tier.STOP
