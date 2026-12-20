"""Deterministic "fix it at home vs. hand it to an expert" triage engine.

Works for ANY broken object - phone, fridge, chair, bicycle, tap - because it
never reasons about specific products. It scores a repair on generic risk
dimensions that the vision/LLM layer extracts:

  * energy sources    - what can hurt you (mains, lithium, stored charge, gas,
                        refrigerant, pressure, spring tension, heat, blades...)
  * access depth      - how far in you must go (outside -> sealed system)
  * skill & tools     - what the user needs to know / own
  * safety-critical   - would a bad repair injure someone? (chair, ladder,
                        helmet, brakes, gas pipe)
  * live hazards      - things observed right now (smoke, sparks, swelling...)

The LLM only perceives; this module decides. That makes the decision
explainable, unit-testable, identical on WhatsApp and the live video call, and
impossible to "talk into" an unsafe answer. Curated playbooks (knowledge base)
are an optional fast path that pins the depth for well-known faults.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from urllib.parse import quote_plus

from app.knowledge import get_device, get_fault


class Tier(str, Enum):
    DIY = "diy"                  # safe to fix at home, little or no tools
    DIY_CAREFUL = "diy_careful"  # fixable at home with care and basic tools
    WARRANTY = "warranty"        # take it to the brand - opening would void warranty
    EXPERT = "expert"            # needs a technician / professional
    STOP = "stop"                # immediate danger - stop using it now


SEVERITY = {Tier.DIY: 0, Tier.DIY_CAREFUL: 1, Tier.WARRANTY: 2, Tier.EXPERT: 3, Tier.STOP: 4}

# --- Generic vocabularies (shared with the LLM prompts) ----------------------

# How deep the repair goes. Value = depth score 0..4.
ACCESS = {
    "external": 0,          # nothing opened: reset, clean, tighten, reseat, settings
    "user_serviceable": 1,  # parts designed to be swapped: batteries, filters, blades, bulbs, couplers
    "open_casing": 2,       # open/disassemble a body or frame (unplugged, no stored energy)
    "internal_live": 3,     # mains/HV internals, soldering, structural welding
    "sealed_system": 4,     # sealed gas/refrigerant/hydraulic, board-level, calibrated systems
}
SKILL = {"none": 0, "basic": 1, "intermediate": 2, "specialist": 4}

# Energy sources -> the access depth at which they become dangerous.
# If the repair reaches that depth, the job goes to an expert.
ENERGY_DANGER_DEPTH = {
    "mains_electricity": 3,
    "stored_charge": 2,       # capacitors in microwaves, power boards, camera flashes, fans
    "high_voltage": 2,        # CRTs, microwaves, ignition coils
    "lithium_battery": 3,     # fine to swap a sealed user pack; never open/pierce cells
    "gas_or_fuel": 1,         # LPG, petrol, gas geysers - anything beyond the outside
    "refrigerant": 1,
    "pressurized": 2,         # pressure cookers, compressors, hydraulics, tyres beyond inflation
    "spring_tension": 2,      # garage doors, recliner mechanisms, clock mainsprings
    "heat": 3,                # heating elements, irons, ovens (burn risk when hot)
    "sharp_blades": 4,        # never forces expert on its own - adds a safety note
    "chemicals": 2,           # battery acid, solvents, refrigerant oil
    "none": 9,
}

# Hazards observed right now -> (minimum tier, why)
HAZARDS: dict[str, tuple[Tier, str]] = {
    "smoke_or_fire": (Tier.STOP, "Smoke or fire was reported - unplug at the wall and keep away."),
    "sparks": (Tier.STOP, "Sparking means a live short circuit."),
    "electric_shock": (Tier.STOP, "It gave an electric shock - insulation or earthing has failed."),
    "exposed_live_wire": (Tier.STOP, "Bare wire on a mains device can electrocute."),
    "gas_smell": (Tier.STOP, "Gas smell: open windows, don't switch anything on/off, call the gas agency."),
    "swollen_battery": (Tier.EXPERT, "A swollen lithium battery can catch fire if pressed, punctured or charged."),
    "liquid_ingress": (Tier.EXPERT, "Liquid inside electronics causes hidden corrosion and shorts - don't power it on."),
    "refrigerant_leak": (Tier.EXPERT, "Refrigerant systems are sealed and need certified handling."),
    "burnt_pcb": (Tier.EXPERT, "Burn marks on a circuit board mean a component failed violently."),
    "burning_smell": (Tier.EXPERT, "A burning smell usually means overheated wiring or a burnt motor."),
    "structural_crack": (Tier.DIY_CAREFUL, "A crack in a load-bearing part - don't use it until it is repaired and load-tested."),
    "cracked_glass": (Tier.DIY_CAREFUL, "Broken glass - wear gloves and tape the crack first."),
    "sharp_edges": (Tier.DIY_CAREFUL, "Sharp edges - handle with a cloth or gloves."),
    "mould_or_pests": (Tier.DIY_CAREFUL, "Mould/pests - wear a mask and gloves."),
}

DEPTH_TEXT = {
    0: "Nothing needs to be opened.",
    1: "Only user-replaceable parts are involved.",
    2: "It has to be opened or taken apart.",
    3: "It involves live/mains internals, soldering or structural work.",
    4: "It needs a specialist: sealed systems, board-level or calibrated work.",
}

ENERGY_TEXT = {
    "mains_electricity": "mains electricity",
    "stored_charge": "capacitors that stay charged after unplugging",
    "high_voltage": "high voltage",
    "lithium_battery": "a lithium battery",
    "gas_or_fuel": "gas/fuel",
    "refrigerant": "refrigerant gas",
    "pressurized": "stored pressure",
    "spring_tension": "a loaded spring",
    "heat": "heating parts",
    "chemicals": "chemicals",
}


@dataclass
class TriageInput:
    item: str                                   # free text: "Bajaj mixer grinder", "wooden dining chair"
    fault_description: str = ""
    access: str = "external"                    # key of ACCESS
    skill: str = "basic"                        # key of SKILL
    energy_sources: list[str] = field(default_factory=list)
    special_tools: list[str] = field(default_factory=list)  # e.g. soldering iron, multimeter, welding
    safety_critical: bool = False               # failure of the repair could injure someone
    hazards: list[str] = field(default_factory=list)
    user_skill: str = "novice"                  # novice | some | experienced
    under_warranty: bool | None = None
    age_years: float | None = None
    brand: str | None = None
    part_needed: str | None = None              # free text for a parts search
    # Optional curated-playbook match
    kb_device: str | None = None
    kb_fault: str | None = None


@dataclass
class Verdict:
    tier: Tier
    item: str
    fault_key: str | None
    fault_label: str
    depth: int
    risk_score: int                             # 0..10, for display
    reasons: list[str]
    safety_notes: list[str]
    tools: list[str]
    est_cost_inr: tuple[int, int] | None
    part_search_url: str | None
    service_search_url: str | None
    curated_steps: list[str]
    from_playbook: bool
    policies: list[str] = field(default_factory=list)  # ids of Cedar safety policies that vetoed a DIY verdict

    @property
    def is_diy(self) -> bool:
        return self.tier in (Tier.DIY, Tier.DIY_CAREFUL)

    def to_dict(self) -> dict:
        return {
            "tier": self.tier.value,
            "item": self.item,
            "fault_key": self.fault_key,
            "fault_label": self.fault_label,
            "risk_score": self.risk_score,
            "reasons": self.reasons,
            "safety_notes": self.safety_notes,
            "tools": self.tools,
            "est_cost_inr": list(self.est_cost_inr) if self.est_cost_inr else None,
            "part_search_url": self.part_search_url,
            "service_search_url": self.service_search_url,
            "has_curated_steps": bool(self.curated_steps),
            "policies": self.policies,
        }


def amazon_search_url(query: str) -> str:
    return f"https://www.amazon.in/s?k={quote_plus(query)}"


def service_search_url(brand: str | None, item: str) -> str:
    q = f"{brand + ' ' if brand and brand.lower() not in item.lower() else ''}{item} repair near me"
    return f"https://www.google.com/maps/search/{quote_plus(q)}"


def evaluate(inp: TriageInput) -> Verdict:
    device = get_device(inp.kb_device)
    fault = get_fault(inp.kb_device, inp.kb_fault)

    energy = [e for e in dict.fromkeys(inp.energy_sources) if e in ENERGY_DANGER_DEPTH and e != "none"]
    if device and device.mains and "mains_electricity" not in energy:
        energy.append("mains_electricity")

    reasons: list[str] = []
    safety: list[str] = []

    # 1. How deep does the repair go?  Playbook depth wins over the LLM's estimate.
    if fault:
        depth = fault.tier
        label = fault.label
    else:
        depth = max(ACCESS.get(inp.access, 2), min(SKILL.get(inp.skill, 1), 4))
        if inp.special_tools and depth < 3:
            depth = 3 if any(t in " ".join(inp.special_tools).lower() for t in ("solder", "weld", "gauge")) else max(depth, 2)
        label = inp.fault_description or "Unidentified fault"
    reasons.append(f"Likely problem: {label}. {DEPTH_TEXT[depth]}")

    # 2. Base tier from depth + user's own skill.
    if depth <= 1:
        tier = Tier.DIY
    elif depth == 2:
        tier = Tier.DIY_CAREFUL
    elif depth == 3:
        tier = Tier.DIY_CAREFUL if inp.user_skill == "experienced" else Tier.EXPERT
        if tier == Tier.DIY_CAREFUL:
            reasons.append("You said you're experienced, so this is DIY-with-care rather than expert-only.")
    else:
        tier = Tier.EXPERT

    # 3. Energy sources: dangerous once the repair reaches their danger depth.
    for e in energy:
        danger_at = ENERGY_DANGER_DEPTH[e]
        # Experienced users may work on unplugged mains/heating internals; nothing else is relaxed.
        relaxed = inp.user_skill == "experienced" and e in ("mains_electricity", "heat") and depth <= 3
        if depth >= danger_at and e != "sharp_blades" and not relaxed:
            if SEVERITY[Tier.EXPERT] > SEVERITY[tier]:
                tier = Tier.EXPERT
                reasons.append(f"The repair reaches {ENERGY_TEXT.get(e, e)} - that's a job for a professional.")
            elif tier == Tier.DIY_CAREFUL:
                safety.append(f"Careful: this involves {ENERGY_TEXT.get(e, e)}.")
        elif relaxed and depth >= danger_at:
            safety.append(f"Careful: this involves {ENERGY_TEXT.get(e, e)} - work only with it fully unplugged.")
        elif e == "heat":
            safety.append("Let it cool down completely first.")
        elif e == "sharp_blades":
            safety.append("Handle blades with a cloth, never bare fingers.")

    # 4. Safety-critical items (chairs, ladders, helmets, brakes...) are never casual fixes.
    if inp.safety_critical:
        safety.append("Someone's safety depends on this repair - test it carefully under load before using it again.")
        if tier == Tier.DIY:
            tier = Tier.DIY_CAREFUL
        if depth >= 3 and SEVERITY[tier] < SEVERITY[Tier.EXPERT]:
            tier = Tier.EXPERT
            reasons.append("It's safety-critical and needs structural work, so get a professional.")

    # 5. Hazards observed right now are floors.
    tolerated = set(fault.tolerated_hazards) if fault else set()
    for h in dict.fromkeys(inp.hazards):
        if h not in HAZARDS:
            continue
        floor, why = HAZARDS[h]
        if h in tolerated:
            safety.append(f"{why} (Common with this fault - stop if it continues.)")
            continue
        safety.append(why)
        if SEVERITY[floor] > SEVERITY[tier]:
            tier = floor
            reasons.append(f"Overridden for safety: {why}")

    # 6. Warranty: opening anything voids it -> send it to the brand instead.
    if inp.under_warranty and tier != Tier.STOP and (depth >= 2 or tier == Tier.EXPERT):
        tier = Tier.WARRANTY
        reasons.append("It's under warranty - a free brand repair beats opening it yourself (that voids the warranty).")
    elif inp.under_warranty and tier == Tier.DIY:
        reasons.append("This fix doesn't open the device, so your warranty stays intact.")

    # 7. Repair vs replace hint.
    if device and inp.age_years and inp.age_years >= device.lifespan_years and tier == Tier.EXPERT:
        reasons.append(
            f"At {inp.age_years:g} years it's near the end of a typical life (~{device.lifespan_years} yrs) - "
            "compare the repair quote with buying new."
        )

    if "mains_electricity" in energy and tier in (Tier.DIY, Tier.DIY_CAREFUL):
        safety.insert(0, "Unplug it from the wall socket before touching anything.")
    if "lithium_battery" in energy and tier in (Tier.DIY, Tier.DIY_CAREFUL):
        safety.append("Never press, bend or pierce the battery.")

    live = [h for h in inp.hazards if h in HAZARDS and h not in tolerated]
    risk = depth * 2 + sum(2 if HAZARDS[h][0] == Tier.STOP else 1 for h in live)
    risk += {"novice": 1, "some": 0, "experienced": -1}.get(inp.user_skill, 1)
    risk += 1 if energy else 0
    risk += 1 if inp.safety_critical else 0
    risk = 10 if tier == Tier.STOP else max(0, min(10, risk))

    part_query = (fault.part_search if fault else None) or inp.part_needed
    part_url = None
    if part_query and tier in (Tier.DIY, Tier.DIY_CAREFUL):
        part_url = amazon_search_url(f"{inp.brand + ' ' if inp.brand else ''}{part_query}")

    verdict = Verdict(
        tier=tier,
        item=inp.item,
        fault_key=fault.key if fault else None,
        fault_label=label,
        depth=depth,
        risk_score=risk,
        reasons=reasons,
        safety_notes=list(dict.fromkeys(safety)),
        tools=list(fault.tools) if fault else list(inp.special_tools),
        est_cost_inr=fault.est_cost_inr if fault and any(fault.est_cost_inr) else None,
        part_search_url=part_url,
        service_search_url=service_search_url(inp.brand, inp.item) if tier in (Tier.EXPERT, Tier.WARRANTY, Tier.STOP) else None,
        curated_steps=list(fault.steps) if fault and tier in (Tier.DIY, Tier.DIY_CAREFUL) else [],
        from_playbook=fault is not None,
    )

    # 8. Declarative Cedar safety policies get the last word - they can only make this stricter.
    from app.agent import policy  # lazy: policy imports this module's types

    return policy.review(inp, verdict)
