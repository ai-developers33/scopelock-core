"""Finite, serializable permission constraints for alternative-aware edit regions.

These constraints describe *permission* to implement a repair. Satisfying a
choice does not establish that a generated adapter or contract is correct.
Activation conditions are recorded inputs to a frozen model, not predicates
silently inferred by this module.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


OBJECTIVES = ("units", "source_tokens", "source_bytes", "risk", "criticality")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class MandatoryObligation:
    id: str
    source: str
    target: str
    active: bool = True
    provenance: str = ""
    activation_condition: str = "always"

    def to_dict(self) -> dict:
        return {"id": self.id, "source": self.source, "target": self.target,
                "active": self.active, "provenance": self.provenance,
                "activation_condition": self.activation_condition}

    @classmethod
    def from_dict(cls, value: dict) -> "MandatoryObligation":
        return cls(**value)


@dataclass(frozen=True)
class RepairChoice:
    id: str
    required_units: tuple[str, ...]
    forbidden_units: tuple[str, ...] = ()
    description: str = ""
    contract_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {"id": self.id, "required_units": sorted(self.required_units),
                "forbidden_units": sorted(self.forbidden_units), "description": self.description,
                "contract_ids": sorted(self.contract_ids)}

    @classmethod
    def from_dict(cls, value: dict) -> "RepairChoice":
        data = dict(value)
        for name in ("required_units", "forbidden_units", "contract_ids"):
            data[name] = tuple(data.get(name, ()))
        return cls(**data)


@dataclass(frozen=True)
class RepairObligation:
    id: str
    trigger_units: tuple[str, ...]
    choices: tuple[RepairChoice, ...]
    active: bool = True
    provenance: str = ""

    def to_dict(self) -> dict:
        return {"id": self.id, "trigger_units": sorted(self.trigger_units),
                "choices": [choice.to_dict() for choice in sorted(self.choices, key=lambda c: c.id)],
                "active": self.active, "provenance": self.provenance}

    @classmethod
    def from_dict(cls, value: dict) -> "RepairObligation":
        data = dict(value)
        data["trigger_units"] = tuple(data.get("trigger_units", ()))
        data["choices"] = tuple(RepairChoice.from_dict(c) for c in data.get("choices", ()))
        return cls(**data)


@dataclass(frozen=True)
class FiniteRepairModel:
    units: tuple[str, ...]
    seeds: tuple[str, ...]
    mandatory: tuple[MandatoryObligation, ...] = ()
    repairs: tuple[RepairObligation, ...] = ()
    forbidden: tuple[str, ...] = ()
    costs: dict[str, dict[str, int]] = field(default_factory=dict)
    graph_digest: str = ""
    assumptions: tuple[str, ...] = ()
    cost_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("units", "seeds", "forbidden"):
            values = getattr(self, name)
            if any(not isinstance(v, str) or not v for v in values) or len(set(values)) != len(values):
                raise ValueError(name + " must contain distinct nonempty string identifiers")
        known = set(self.units)
        def references(values, label):
            if any(not isinstance(v, str) for v in values) or not set(values) <= known:
                raise ValueError(label + " refers to an unknown unit")
            if len(set(values)) != len(values):
                raise ValueError(label + " contains duplicate units")
        references(self.seeds, "seeds")
        references(self.forbidden, "forbidden")
        ids = []
        for edge in self.mandatory:
            if not isinstance(edge, MandatoryObligation) or type(edge.active) is not bool:
                raise ValueError("Invalid mandatory obligation")
            ids.append(edge.id)
            references((edge.source,), "mandatory source")
            references((edge.target,), "mandatory target")
        for repair in self.repairs:
            if not isinstance(repair, RepairObligation) or type(repair.active) is not bool:
                raise ValueError("Invalid repair obligation")
            ids.append(repair.id)
            references(repair.trigger_units, "repair trigger")
            choice_ids = []
            for choice in repair.choices:
                if not isinstance(choice, RepairChoice):
                    raise ValueError("Invalid repair choice")
                choice_ids.append(choice.id)
                references(choice.required_units, "choice required units")
                references(choice.forbidden_units, "choice forbidden units")
                if any(not isinstance(c, str) or not c for c in choice.contract_ids):
                    raise ValueError("Contract identifiers must be nonempty strings")
            if any(not isinstance(i, str) or not i for i in choice_ids) or len(set(choice_ids)) != len(choice_ids):
                raise ValueError("Choice identifiers must be unique within an obligation")
        if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Obligation identifiers must be distinct nonempty strings")
        for objective, weights in self.costs.items():
            if objective not in OBJECTIVES:
                raise ValueError("Unknown objective: " + objective)
            if set(weights) != known or any(type(v) is not int or v < 0 for v in weights.values()):
                raise ValueError("Cost maps must assign a nonnegative integer to every unit")
            if objective == "units" and any(v != 1 for v in weights.values()):
                raise ValueError("The units objective always assigns one to each unit")
        # Reject non-JSON metadata, NaN and infinities at the model boundary.
        canonical_json(self.to_dict())

    def weights(self, objective: str = "units") -> dict[str, int]:
        if objective not in OBJECTIVES:
            raise ValueError("Unknown objective: " + objective)
        if objective == "units":
            return {u: 1 for u in self.units}
        if objective not in self.costs:
            raise ValueError("No declared weights for objective " + objective)
        return dict(self.costs[objective])

    def to_dict(self) -> dict:
        return {"schema": "scopelock.finite-repair.v1", "units": sorted(self.units),
                "seeds": sorted(self.seeds), "forbidden": sorted(self.forbidden),
                "mandatory": [o.to_dict() for o in sorted(self.mandatory, key=lambda o: o.id)],
                "repairs": [o.to_dict() for o in sorted(self.repairs, key=lambda o: o.id)],
                "costs": {k: dict(sorted(v.items())) for k, v in sorted(self.costs.items())},
                "graph_digest": self.graph_digest, "assumptions": list(self.assumptions),
                "cost_metadata": self.cost_metadata}

    @classmethod
    def from_dict(cls, value: dict) -> "FiniteRepairModel":
        data = dict(value)
        if data.pop("schema", "scopelock.finite-repair.v1") != "scopelock.finite-repair.v1":
            raise ValueError("Unsupported finite repair model schema")
        for name in ("units", "seeds", "forbidden", "assumptions"):
            data[name] = tuple(data.get(name, ()))
        data["mandatory"] = tuple(MandatoryObligation.from_dict(o) for o in data.get("mandatory", ()))
        data["repairs"] = tuple(RepairObligation.from_dict(o) for o in data.get("repairs", ()))
        return cls(**data)

    @property
    def model_digest(self) -> str:
        return digest(self.to_dict())


def feasibility_violations(model: FiniteRepairModel, region) -> list[str]:
    """Human-readable constraint checks; no generated-code semantics are assumed."""
    selected = set(region)
    problems = []
    if not selected <= set(model.units): problems.append("unknown editable units")
    if not set(model.seeds) <= selected: problems.append("missing mandatory seed")
    if selected & set(model.forbidden): problems.append("protected unit unlocked")
    for edge in model.mandatory:
        if edge.active and edge.source in selected and edge.target not in selected:
            problems.append("mandatory:" + edge.id)
    for repair in model.repairs:
        if repair.active and set(repair.trigger_units) <= selected:
            if not any(set(c.required_units) <= selected and not (set(c.forbidden_units) & selected)
                       for c in repair.choices):
                problems.append("repair:" + repair.id)
    return problems
