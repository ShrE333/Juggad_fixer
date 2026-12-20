// Jugaad Fixer - hard safety rules for home repairs, written as AWS Cedar policies.
//
// The LLM only perceives, app/agent/triage.py proposes a verdict, and these policies
// get the last word. They can only VETO a do-it-yourself verdict (diy / diy_careful):
// a matching forbid escalates it to stop / expert / warranty. Nothing here can ever make
// a verdict less strict.
//
// Annotations (read by app/agent/policy.py):
//   @id        stable policy name, shown in the audit trail
//   @reason    plain-English reason shown to the user
//   @escalate  stop | expert | warranty  (strictest match wins: stop > expert > warranty)

// Baseline: a home repair is allowed unless a forbid below matches.
@id("allow_home_repair")
@reason("No safety rule objects to a home repair.")
permit (
  principal,
  action == Action::"RepairAtHome",
  resource
);

// --- Live danger: something is happening right now ----------------------------------
@id("live_danger")
@reason("Smoke, sparks, gas smell, an electric shock or a bare live wire means stop using it now - this is not a home repair.")
@escalate("stop")
forbid (
  principal,
  action == Action::"RepairAtHome",
  resource
) when {
  context.hazards.containsAny(["smoke_or_fire", "sparks", "electric_shock", "exposed_live_wire", "gas_smell"])
};

@id("damaged_battery_or_sealed_system")
@reason("A swollen battery, liquid inside electronics, a refrigerant leak or a burnt circuit board needs a technician, not a home repair.")
@escalate("expert")
forbid (
  principal,
  action == Action::"RepairAtHome",
  resource
) when {
  context.hazards.containsAny(["swollen_battery", "liquid_ingress", "refrigerant_leak", "burnt_pcb"])
};

// --- Energy sources reached by the repair ----------------------------------------------
@id("mains_internals")
@reason("Working inside mains-powered internals can electrocute you.")
@escalate("expert")
forbid (
  principal,
  action == Action::"RepairAtHome",
  resource
) when {
  // An experienced user may open an unplugged appliance (depth 3, as triage allows); sealed work (4) never.
  context.energy.contains("mains_electricity")
    && (context.access_depth >= 4 || (context.access_depth >= 3 && context.user_skill != "experienced"))
};

@id("stored_charge_or_high_voltage")
@reason("Capacitors and high-voltage parts can shock you even when unplugged.")
@escalate("expert")
forbid (
  principal,
  action == Action::"RepairAtHome",
  resource
) when {
  (context.energy.contains("stored_charge") || context.energy.contains("high_voltage"))
    && context.access_depth >= 2
};

@id("open_lithium_cells")
@reason("Opening or touching lithium cells can start a fire. Only swapping a sealed battery pack is safe at home.")
@escalate("expert")
forbid (
  principal,
  action == Action::"RepairAtHome",
  resource
) when {
  context.energy.contains("lithium_battery") && context.access_depth >= 3
};

@id("gas_or_fuel_beyond_outside")
@reason("Gas or fuel lines can leak or explode - leave anything beyond the outside to a licensed technician.")
@escalate("expert")
forbid (
  principal,
  action == Action::"RepairAtHome",
  resource
) when {
  context.energy.contains("gas_or_fuel") && context.access_depth >= 1
};

@id("refrigerant_or_sealed_system")
@reason("Refrigerant and sealed systems need certified tools and handling.")
@escalate("expert")
forbid (
  principal,
  action == Action::"RepairAtHome",
  resource
) when {
  context.access_depth >= 4
  || (context.energy.contains("refrigerant") && context.access_depth >= 1)
};

// --- The item and the person doing the repair --------------------------------------
@id("safety_critical_skilled_repair")
@reason("Someone's safety depends on this item and the repair needs real skill, so a professional should do it.")
@escalate("expert")
forbid (
  principal,
  action == Action::"RepairAtHome",
  resource
) when {
  context.safety_critical && context.skill_level >= 2
};

@id("novice_specialist_work")
@reason("This needs specialist skill or tools such as soldering or welding, which is too much for a first-timer.")
@escalate("expert")
forbid (
  principal,
  action == Action::"RepairAtHome",
  resource
) when {
  context.user_skill == "novice"
  && (context.skill_level >= 4 || context.special_tools.containsAny(["soldering", "welding", "gauge"]))
};

// --- Warranty -----------------------------------------------------------------------------
@id("warranty_opening")
@reason("It is under warranty - opening it yourself can void it, so take it to the brand for a free repair.")
@escalate("warranty")
forbid (
  principal,
  action == Action::"RepairAtHome",
  resource
) when {
  context.under_warranty && context.access_depth >= 2
};
