"""The operator representation contract (docs/STATIC_LOD_CONTRACT_DESIGN.md, D142, D175, D299, D301).

An operator representation is a static, definition-time level-of-detail (LoD) law on
``cells.model.resolved_pump_composite@1``: it pairs a detailed composite operator (such as
``cells.operator.site_occupancy@1``) with a coarse composite operator (such as
``cells.operator.scheduled_species_exchange@1``) through one physical interface, an explicit
validity envelope, named refusals, and a host-side definition-time lowering hook.

Built on ``Law`` (``registry/laws.py``) with ``LEVEL_OF_DETAIL = True``, making it the second
D175 consumer of ``Law``'s four level-of-detail fields (``represents``, ``preserves``,
``supports``, ``qualified``) alongside ``cells.assembly_representation@1``.

This module imports only the lightweight registry modules (``ids``, ``kind_registry``, ``laws``)
so ``cells.modules`` can re-export ``OperatorRepresentation`` without loading any model,
operator, or law package.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

from cells.registry import ids
from cells.registry import laws as law_registry
from cells.registry.kind_registry import qualified

__all__ = (
    "COMPOSITE_MODEL_ID",
    "LOD_FIELDS",
    "OPERATOR_REPRESENTATION",
    "OperatorRepresentation",
    "get",
    "lookup",
    "registered",
)

OPERATOR_REPRESENTATION = "cells.operator_representation@1"
COMPOSITE_MODEL_ID = "cells.model.resolved_pump_composite@1"
LOD_FIELDS = ("represents", "preserves", "supports", "qualified")


def _named(value):
    return isinstance(value, str) and bool(value)


def _named_tuple(value):
    return isinstance(value, tuple) and bool(value) and all(map(_named, value))


@dataclass(frozen=True)
class OperatorRepresentation(law_registry.Law):
    """``cells.operator_representation@1``: a static definition-time LoD pair on the composite.

    - **What a level declares (D175):** ``Law``'s four level-of-detail fields, each required:
      ``represents`` (detailed operator, coarse operator, scope, reduction), ``preserves``
      (invariants kept to rounding and reduction error budgets), ``supports`` (supported and
      refused readouts), and ``qualified`` (envelope, error budget, qualification status);
    - **The pair:** ``detailed_operator``, ``coarse_operator``, ``scope_kind`` (the physical scope
      guarded against dual writers), ``readouts``, ``refused_readouts``, ``refusals`` (the named
      refusal codes), ``pair``, ``formulas``, and ``lower`` (the host-side lowering callable).

    A representation is chosen once at definition time (``model.representations``) and lowered
    statically before compilation; runtime switching is never performed.
    """

    detailed_operator: str
    coarse_operator: str
    scope_kind: str
    readouts: tuple[str, ...]
    refused_readouts: tuple[str, ...]
    refusals: tuple[str, ...]
    pair: dict
    formulas: dict
    lower: Callable

    interface: ClassVar[str] = OPERATOR_REPRESENTATION
    LEVEL_OF_DETAIL: ClassVar[bool] = True

    def errors(self):
        out = super().errors()
        if qualified(self.host) != qualified(COMPOSITE_MODEL_ID):
            out.append(f"a law of {type(self).interface} is hosted by {COMPOSITE_MODEL_ID}")
        for name in LOD_FIELDS:
            if getattr(self, name) is None:
                out.append(f"a level of detail declares `{name}` (Law's reserved field)")
        for field_name, label in (
            ("detailed_operator", "its detailed operator"),
            ("coarse_operator", "its coarse operator"),
        ):
            why = ids.reason(getattr(self, field_name), family="operator", what=label)
            if why is not None:
                out.append(f"{label}: {why}")
        if not _named(self.scope_kind):
            out.append("its scope_kind is a non-empty name")
        for name in ("readouts", "refused_readouts", "refusals"):
            value = getattr(self, name)
            if not _named_tuple(value):
                out.append(f"its {name} is a non-empty tuple of names")
        if _named_tuple(self.refusals) and len(set(self.refusals)) != len(self.refusals):
            out.append("its refusals are distinct names")
        if not isinstance(self.pair, dict) or not self.pair:
            out.append("its pair states what the two levels agree on")
        if not isinstance(self.formulas, dict) or not self.formulas:
            out.append("its formulas state its equations in words and symbols")
        if not callable(self.lower):
            out.append("its lower hook is callable")
        return out


def registered(host=COMPOSITE_MODEL_ID):
    """Registered operator representations hosted by ``host``, in canonical sorted ID order."""
    return law_registry.hosted_laws(OPERATOR_REPRESENTATION, host)


def lookup(law_id):
    """Look up a registered ``OperatorRepresentation`` by ID, raising KeyError if absent."""
    law = law_registry.active().lookup(law_id)
    if not isinstance(law, OperatorRepresentation):
        raise KeyError(f"Law {law_id!r} is not an {OPERATOR_REPRESENTATION}")
    return law


def get(law_id):
    """Return the registered ``OperatorRepresentation`` for ``law_id``, or None."""
    if not isinstance(law_id, str):
        return None
    registry = law_registry.active()
    if law_id not in registry:
        return None
    law = registry.lookup(law_id)
    return law if isinstance(law, OperatorRepresentation) else None
