"""Machine-readable validation failures; failure alone never proves scope necessity."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field

CATEGORIES = frozenset({'unresolved_function_call', 'signature_incompatibility', 'missing_argument',
    'type_mismatch', 'sql_column_reference', 'infrastructure_dependency', 'protected_state_modification',
    'observable_behavior_change', 'engineering_invariant', 'cross_unit_reference', 'syntax_error',
    'unsupported_verification', 'generation_error'})

@dataclass(frozen=True)
class Counterexample:
    identifier: str
    category: str
    contract_id: str
    affected_units: tuple[str, ...] = ()
    dependency_path: tuple[str, ...] = ()
    repair_alternatives: tuple[dict, ...] = ()
    evidence: dict = field(default_factory=dict)
    scope_necessity: str = 'candidate_specific'
    obligation: dict | None = None

    def __post_init__(self):
        if self.category not in CATEGORIES:
            raise ValueError('Unknown counterexample category: ' + self.category)
        if self.scope_necessity not in {'candidate_specific', 'unknown', 'proven_model_obligation'}:
            raise ValueError('Invalid scope-necessity classification')
        if not self.identifier or not self.contract_id:
            raise ValueError('Counterexamples require identifiers and violated contract identifiers')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        value['identifier'] = value.pop('counterexample_id', value.get('identifier', ''))
        for key in ('affected_units', 'dependency_path', 'repair_alternatives'):
            value[key] = tuple(value.get(key, ()))
        return cls(**value)

@dataclass(frozen=True)
class ValidationOutcome:
    accepted: bool
    counterexamples: tuple[Counterexample, ...] = ()
    structural_status: str = 'UNKNOWN'
    interface_status: str = 'UNKNOWN'
    semantic_status: str = 'UNKNOWN'
    evidence: dict = field(default_factory=dict)

    def __post_init__(self):
        statuses = {'PROVED', 'TESTED', 'UNKNOWN', 'VIOLATED'}
        if any(s not in statuses for s in (self.structural_status, self.interface_status, self.semantic_status)):
            raise ValueError('Invalid verification status')
        if self.accepted and (self.counterexamples or self.structural_status != 'PROVED' or
                              self.interface_status not in {'PROVED', 'TESTED'} or
                              self.semantic_status not in {'PROVED', 'TESTED'}):
            raise ValueError('Accepted candidates must meet all declared verification levels; UNKNOWN is not success')

    def to_dict(self):
        return asdict(self)
