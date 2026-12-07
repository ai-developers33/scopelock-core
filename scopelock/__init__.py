"""ScopeLock: Certified Minimal-Region Code Editing with Dependency-Aware Constrained Decoding."""

from .pdg import ArtifactUnit, ProgramDependenceGraph, extract_pdg
from .closure import AttributionResult, compute_signature_adaptive_closure
from .automaton import FrozenSpan, EditableHole, PushdownSplicePlan, compile_splice_plan, PushdownBoundaryAutomaton

__version__ = "1.0.0"
__all__ = [
    "ArtifactUnit",
    "ProgramDependenceGraph",
    "extract_pdg",
    "AttributionResult",
    "compute_signature_adaptive_closure",
    "FrozenSpan",
    "EditableHole",
    "PushdownSplicePlan",
    "compile_splice_plan",
    "PushdownBoundaryAutomaton",
]
