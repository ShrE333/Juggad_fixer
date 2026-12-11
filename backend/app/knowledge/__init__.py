"""Curated repair playbooks (optional fast path - the agent handles any object without one)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

KB_PATH = Path(__file__).with_name("repair_kb.yaml")


@dataclass(frozen=True)
class Fault:
    key: str
    label: str
    tier: int
    symptoms: tuple[str, ...] = ()
    tolerated_hazards: tuple[str, ...] = ()
    part_search: str | None = None
    est_cost_inr: tuple[int, int] = (0, 0)
    tools: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()


@dataclass(frozen=True)
class Device:
    key: str
    label: str
    aliases: tuple[str, ...]
    mains: bool
    lifespan_years: int
    faults: dict[str, Fault] = field(default_factory=dict)


@lru_cache
def load_kb() -> dict[str, Device]:
    raw = yaml.safe_load(KB_PATH.read_text(encoding="utf-8"))["devices"]
    devices: dict[str, Device] = {}
    for dkey, d in raw.items():
        faults = {
            fkey: Fault(
                key=fkey,
                label=f["label"],
                tier=int(f["tier"]),
                symptoms=tuple(f.get("symptoms") or ()),
                tolerated_hazards=tuple(f.get("tolerated_hazards") or ()),
                part_search=f.get("part_search"),
                est_cost_inr=tuple(f.get("est_cost_inr") or (0, 0)),
                tools=tuple(f.get("tools") or ()),
                steps=tuple(f.get("steps") or ()),
            )
            for fkey, f in (d.get("faults") or {}).items()
        }
        devices[dkey] = Device(
            key=dkey,
            label=d["label"],
            aliases=tuple(d.get("aliases") or ()),
            mains=bool(d.get("mains", True)),
            lifespan_years=int(d.get("lifespan_years", 8)),
            faults=faults,
        )
    return devices


def get_device(key: str | None) -> Device | None:
    return load_kb().get(key or "")


def get_fault(device_key: str | None, fault_key: str | None) -> Fault | None:
    device = get_device(device_key)
    return device.faults.get(fault_key or "") if device else None


def device_catalog() -> str:
    """Compact list of playbook item keys for prompts."""
    return "\n".join(
        f"- {d.key}: {d.label} (aka {', '.join(d.aliases[:4])})" for d in load_kb().values()
    )


def fault_catalog(device_key: str | None) -> str:
    """Fault keys + symptoms for one device, so the LLM picks from a closed set."""
    device = get_device(device_key)
    if not device:
        return "(no playbook for this item - set kb_fault to null and describe the fault)"
    lines = [
        f"- {f.key}: {f.label}; symptoms: {', '.join(f.symptoms)}" for f in device.faults.values()
    ]
    lines.append("- null: none of these fit (describe the fault yourself)")
    return "\n".join(lines)
