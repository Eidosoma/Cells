"""The molecular-machine registry (docs/O2_DECLARED_MACHINES_DESIGN.md; D345, D371).

A declared molecular machine (`cells.machine.<name>@<major>`) is a runnable, conserved,
first-class entity that binds registered engine pieces (laws, kinds, and operators) to active
models, states explicitly what it models and what it omits, carries a minimal biological identity
and cited reference preparations, and provides live runnable builders (`build_transporter` and
`build_world_definition`).

Design invariants:
- **Neutral and general:** zero machine-specific names or biochemical constants live here.
- **Runnable-only contract:** every declaration requires callable `build_transporter` and
  `build_world_definition` hooks; illustration-only records without live engine bindings are
  refused structurally at registration.
- **Live registry closure:** every bound piece ID must exist in active `law_registry`,
  `kind_registry`, or `operator_registry`, `host_kind` must exist in `kind_registry` and appear
  among `bound_pieces`, and every model ID must exist in `model_table.MODELS`.
- **Import-order independence:** built-in machines load lazily and deterministically from
  `model_table.MACHINE_HOMES` after `law_registry.active()`, `kind_registry.active()`, and
  `operator_registry.active()` are loaded.
"""

from __future__ import annotations

import importlib
import re
import sys
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType

from cells.registry import ids, kind_registry, model_table
from cells.registry import laws as law_registry
from cells.registry import operators as operator_registry
from cells.registry.kind_registry import NAMESPACE, qualified

__all__ = (
    "BUILTIN",
    "BUILTIN_HOMES",
    "PARAMETER_STATUSES",
    "PROVENANCES",
    "BiologicalIdentity",
    "BiologicalPreparation",
    "BoundPiece",
    "MachineDeclaration",
    "MachineRegistry",
    "active",
    "piece_kind_of",
    "scope",
)

PARAMETER_STATUSES = ("stoichiometry_only", "calibrated_kinetics")
PROVENANCES = law_registry.PROVENANCES
_PLAIN_ID = re.compile(r"^[a-z][a-z0-9_]*$")


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _plain_identifier(value: object) -> bool:
    return isinstance(value, str) and _PLAIN_ID.fullmatch(value) is not None


def _exact_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def piece_kind_of(
    piece_id: str,
    *,
    laws: law_registry.LawRegistry | None = None,
    kinds: kind_registry.KindRegistry | None = None,
    operators: operator_registry.OperatorRegistry | None = None,
) -> str | None:
    """Return ``'law'``, ``'kind'``, or ``'operator'`` if ``piece_id`` is registered, else None."""
    if not isinstance(piece_id, str) or not ids.piece(piece_id):
        return None
    key = qualified(piece_id)
    law_reg = law_registry.active() if laws is None else laws
    if key in law_reg:
        return "law"
    kind_reg = kind_registry.active() if kinds is None else kinds
    if key in kind_reg:
        return "kind"
    op_reg = operator_registry.active() if operators is None else operators
    if key in op_reg or any(
        qualified(decl.operator_id) == key for decl in op_reg.family_operators()
    ):
        return "operator"
    return None


@dataclass(frozen=True)
class BoundPiece:
    """One registered engine piece bound by a declared molecular machine."""

    id: str
    role: str
    required: bool = True
    summary: str = ""

    def errors(self) -> list[str]:
        out: list[str] = []
        why = ids.reason(self.id, what="a bound piece")
        if why is not None:
            out.append(f"bound piece id: {why}")
        if not _nonempty_str(self.role):
            out.append("bound piece role must be a non-empty string")
        if not isinstance(self.required, bool):
            out.append("bound piece required flag must be a bool")
        if not isinstance(self.summary, str):
            out.append("bound piece summary must be a string")
        return out


@dataclass(frozen=True)
class BiologicalPreparation:
    """A cited biological reference preparation associated with a molecular machine."""

    preparation_id: str
    organism: str
    taxon_id: int
    compartment: str
    stoichiometry: Mapping[str, int]
    parameter_status: str
    citation: str
    doi: str
    c_ring_subunits: int | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.stoichiometry, dict):
            object.__setattr__(
                self, "stoichiometry", MappingProxyType(dict(self.stoichiometry))
            )

    def errors(self) -> list[str]:
        out: list[str] = []
        if not _plain_identifier(self.preparation_id):
            out.append(
                f"preparation_id {self.preparation_id!r} must be a lowercase plain identifier"
            )
        label = f"preparation {self.preparation_id!r}"
        if not _nonempty_str(self.organism):
            out.append(f"{label}: organism must be a non-empty string")
        if not (_exact_int(self.taxon_id) and self.taxon_id > 0):
            out.append(f"{label}: taxon_id must be a positive exact int")
        if not _nonempty_str(self.compartment):
            out.append(f"{label}: compartment must be a non-empty string")
        if self.c_ring_subunits is not None and not (
            _exact_int(self.c_ring_subunits) and self.c_ring_subunits > 0
        ):
            out.append(f"{label}: c_ring_subunits must be None or a positive exact int")
        if (
            not isinstance(self.stoichiometry, Mapping)
            or not self.stoichiometry
            or any(
                not _nonempty_str(k) or not (_exact_int(v) and v > 0)
                for k, v in self.stoichiometry.items()
            )
        ):
            out.append(
                f"{label}: stoichiometry must be a non-empty mapping of non-empty str -> "
                "positive exact int"
            )
        if self.parameter_status not in PARAMETER_STATUSES:
            out.append(
                f"{label}: parameter_status must be one of {', '.join(PARAMETER_STATUSES)}"
            )
        if not _nonempty_str(self.citation):
            out.append(f"{label}: citation must be a non-empty string")
        if not _nonempty_str(self.doi):
            out.append(f"{label}: doi must be a non-empty string")
        if not isinstance(self.notes, str):
            out.append(f"{label}: notes must be a string")
        return out


@dataclass(frozen=True)
class BiologicalIdentity:
    """Minimal biological identity record attached to a declared molecular machine."""

    canonical_name: str
    complex_class: str
    ec_number: str
    go_complex_id: str
    subunit_architecture: Mapping[str, str]
    preparations: tuple[BiologicalPreparation, ...]

    def __post_init__(self) -> None:
        if isinstance(self.subunit_architecture, dict):
            object.__setattr__(
                self,
                "subunit_architecture",
                MappingProxyType(dict(self.subunit_architecture)),
            )

    def errors(self) -> list[str]:
        out: list[str] = []
        if not _nonempty_str(self.canonical_name):
            out.append("identity.canonical_name must be a non-empty string")
        if not _plain_identifier(self.complex_class):
            out.append("identity.complex_class must be a lowercase plain identifier")
        if not _nonempty_str(self.ec_number):
            out.append("identity.ec_number must be a non-empty string")
        if not _nonempty_str(self.go_complex_id):
            out.append("identity.go_complex_id must be a non-empty string")
        if (
            not isinstance(self.subunit_architecture, Mapping)
            or not self.subunit_architecture
            or any(
                not _nonempty_str(k) or not _nonempty_str(v)
                for k, v in self.subunit_architecture.items()
            )
        ):
            out.append(
                "identity.subunit_architecture must be a non-empty mapping of non-empty str -> str"
            )
        if not isinstance(self.preparations, tuple) or not self.preparations:
            out.append("identity.preparations must be a non-empty tuple of BiologicalPreparation")
        else:
            seen: set[str] = set()
            for prep in self.preparations:
                if not isinstance(prep, BiologicalPreparation):
                    out.append(
                        f"identity.preparations entry {prep!r} must be a BiologicalPreparation"
                    )
                    continue
                out.extend(prep.errors())
                if isinstance(prep.preparation_id, str):
                    if prep.preparation_id in seen:
                        out.append(
                            f"identity.preparations: duplicate preparation_id "
                            f"{prep.preparation_id!r}"
                        )
                    seen.add(prep.preparation_id)
        return out


@dataclass(frozen=True)
class MachineDeclaration:
    """A runnable, conserved molecular machine binding registered engine pieces and models."""

    machine_id: str
    representation: str
    models: tuple[str, ...]
    host_kind: str
    host_location: str
    host_ends: Mapping[str, str]
    bound_pieces: tuple[BoundPiece, ...]
    models_explicitly: tuple[str, ...]
    omits: tuple[str, ...]
    identity: BiologicalIdentity
    build_transporter: Callable
    build_world_definition: Callable
    provenance: str = "cited"
    source: object = None
    test: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.host_ends, dict):
            object.__setattr__(self, "host_ends", MappingProxyType(dict(self.host_ends)))

    def errors(
        self,
        *,
        laws: law_registry.LawRegistry | None = None,
        kinds: kind_registry.KindRegistry | None = None,
        operators: operator_registry.OperatorRegistry | None = None,
    ) -> list[str]:
        """Return validation errors against the contract and active registries (empty: valid)."""
        out: list[str] = []
        why = ids.reason(self.machine_id, family="machine", what="a machine")
        if why is not None:
            out.append(why)
        if not _plain_identifier(self.representation):
            out.append("representation must be a non-empty lowercase plain identifier")
        if (
            not isinstance(self.models, tuple)
            or not self.models
            or any(not isinstance(m, str) for m in self.models)
        ):
            out.append("models must be a non-empty tuple of registered model IDs")
        else:
            if len(set(self.models)) != len(self.models):
                out.append("models must not contain duplicate model IDs")
            for model_id in self.models:
                if model_id not in model_table.MODELS:
                    out.append(f"model {model_id!r} is not in model_table.MODELS")

        law_reg = law_registry.active() if laws is None else laws
        kind_reg = kind_registry.active() if kinds is None else kinds
        op_reg = operator_registry.active() if operators is None else operators

        host_why = ids.reason(self.host_kind, family="kind", what="a host kind")
        host_key: str | None = None
        if host_why is not None:
            out.append(f"host_kind: {host_why}")
        else:
            host_key = qualified(self.host_kind)
            if host_key not in kind_reg:
                out.append(f"host_kind {host_key!r} is not registered in kind_registry")

        if not _plain_identifier(self.host_location):
            out.append("host_location must be a non-empty lowercase plain identifier")
        if (
            not isinstance(self.host_ends, Mapping)
            or not self.host_ends
            or any(
                not _nonempty_str(k) or not _nonempty_str(v) for k, v in self.host_ends.items()
            )
        ):
            out.append("host_ends must be a non-empty mapping of non-empty str -> str")

        if not isinstance(self.bound_pieces, tuple) or not self.bound_pieces:
            out.append("bound_pieces must be a non-empty tuple of BoundPiece")
        else:
            seen_pairs: set[tuple[str, str]] = set()
            bound_ids: set[str] = set()
            for bp in self.bound_pieces:
                if not isinstance(bp, BoundPiece):
                    out.append(f"bound_pieces entry {bp!r} must be a BoundPiece")
                    continue
                bp_errors = bp.errors()
                out.extend(bp_errors)
                if bp_errors:
                    continue
                bp_key = qualified(bp.id)
                pair = (bp_key, bp.role)
                if pair in seen_pairs:
                    out.append(f"duplicate bound piece (id, role): {pair!r}")
                seen_pairs.add(pair)
                bound_ids.add(bp_key)
                if piece_kind_of(bp_key, laws=law_reg, kinds=kind_reg, operators=op_reg) is None:
                    out.append(
                        f"bound piece {bp_key!r} is not registered in law, kind, or operator "
                        "registries"
                    )
            if host_key is not None and host_key not in bound_ids:
                out.append(f"host_kind {host_key!r} must appear in bound_pieces")

        if (
            not isinstance(self.models_explicitly, tuple)
            or not self.models_explicitly
            or any(not _nonempty_str(item) for item in self.models_explicitly)
            or len(set(self.models_explicitly)) != len(self.models_explicitly)
        ):
            out.append("models_explicitly must be a non-empty tuple of distinct non-empty strings")

        if (
            not isinstance(self.omits, tuple)
            or not self.omits
            or any(not _nonempty_str(item) for item in self.omits)
            or len(set(self.omits)) != len(self.omits)
        ):
            out.append(
                "omits must be a non-empty tuple of distinct non-empty strings "
                "(every declared machine must state what it omits)"
            )

        if not isinstance(self.identity, BiologicalIdentity):
            out.append("identity must be a BiologicalIdentity")
        else:
            out.extend(self.identity.errors())

        if not callable(self.build_transporter):
            out.append(
                "build_transporter must be callable "
                "(illustration-only machines without runnable engine bindings are refused)"
            )
        if not callable(self.build_world_definition):
            out.append(
                "build_world_definition must be callable "
                "(illustration-only machines without runnable engine bindings are refused)"
            )

        out.extend(law_registry.source_errors(self.provenance, self.source, self.test, "machine"))
        return out


class MachineRegistry:
    """Registered molecular machines keyed by canonical namespaced ID."""

    def __init__(self) -> None:
        self._machines: dict[str, MachineDeclaration] = {}
        self._modules: dict[str, str | None] = {}

    def register(self, machine: MachineDeclaration) -> MachineDeclaration:
        """Validate and register `machine`, recording its declaring module."""
        return self._register(machine, sys._getframe(1).f_globals.get("__name__"))

    def _register(
        self, machine: MachineDeclaration, module: str | None
    ) -> MachineDeclaration:
        if not isinstance(machine, MachineDeclaration):
            raise ValueError(
                f"A machine declaration must be a MachineDeclaration, not {machine!r}"
            )
        laws = law_registry.active()
        kinds = kind_registry.active()
        operators = operator_registry.active()
        problems = machine.errors(laws=laws, kinds=kinds, operators=operators)
        if problems:
            raise ValueError(f"Machine {machine.machine_id!r}: " + "; ".join(problems))
        key = qualified(machine.machine_id)
        known = self._machines.get(key)
        if known is machine:
            return machine
        if known is not None:
            raise ValueError(f"Machine {key} is already registered")
        if self is not BUILTIN and key.split(".", 1)[0] == NAMESPACE:
            _load_builtins()
            if BUILTIN._machines.get(key) is not machine:
                raise ValueError(
                    f"Machine {key} is in the cells namespace: another registry holds a cells "
                    "machine only as BUILTIN's own declaration (one object per cells ID)"
                )
        self._machines[key] = machine
        self._modules[key] = module
        return machine

    def lookup(self, machine_id: str) -> MachineDeclaration:
        """Return the registered machine for `machine_id`, raising KeyError if absent."""
        key = qualified(machine_id)
        if key not in self._machines:
            raise KeyError(f"No registered machine {key}")
        return self._machines[key]

    def get(
        self, machine_id: str, default: MachineDeclaration | None = None
    ) -> MachineDeclaration | None:
        """Return the registered machine for `machine_id`, or `default` if absent."""
        if not isinstance(machine_id, str) or not ids.piece(machine_id, family="machine"):
            return default
        return self._machines.get(qualified(machine_id), default)

    def module(self, machine_id: str) -> str | None:
        """The module that declared `machine_id`, or None."""
        return self._modules.get(qualified(machine_id))

    def __contains__(self, machine_id: object) -> bool:
        return (
            isinstance(machine_id, str)
            and ids.piece(machine_id, family="machine")
            and qualified(machine_id) in self._machines
        )

    def machines(self) -> tuple[MachineDeclaration, ...]:
        """All registered machines in canonical sorted ID order."""
        return tuple(machine for _, machine in sorted(self._machines.items()))

    def extended(self, *machines: MachineDeclaration) -> MachineRegistry:
        """Return a new registry containing this one's machines plus `machines`."""
        if self is BUILTIN:
            _load_builtins()
        caller = sys._getframe(1).f_globals.get("__name__")
        out = MachineRegistry()
        for key, machine in self._machines.items():
            out._register(machine, self._modules.get(key))
        for machine in machines:
            key = qualified(machine.machine_id) if isinstance(machine, MachineDeclaration) else None
            is_new = key is None or key not in out._machines
            out._register(machine, caller if is_new else out._modules.get(key))
        return out


BUILTIN = MachineRegistry()
BUILTIN_HOMES = model_table.MACHINE_HOMES
_ACTIVE: ContextVar[MachineRegistry | None] = ContextVar("cells_machine_registry", default=None)
_builtins_loaded = False


def _load_builtins() -> None:
    """Import built-in machine homes deterministically after piece registries are loaded."""
    global _builtins_loaded
    if not _builtins_loaded:
        law_registry.active()
        kind_registry.active()
        operator_registry.active()
        for name in BUILTIN_HOMES:
            machine = getattr(importlib.import_module(name), "MACHINE", None)
            if (
                isinstance(machine, MachineDeclaration)
                and BUILTIN._machines.get(qualified(machine.machine_id)) is not machine
            ):
                BUILTIN._register(machine, name)
        _builtins_loaded = True


def active() -> MachineRegistry:
    """The active machine registry: BUILTIN with built-ins loaded, unless `scope()` overrides."""
    registry = _ACTIVE.get()
    if registry is not None:
        return registry
    _load_builtins()
    return BUILTIN


@contextmanager
def scope(registry: MachineRegistry):
    """Run with `registry` as the active machine registry, restoring the prior one on exit."""
    token = _ACTIVE.set(registry)
    try:
        yield registry
    finally:
        _ACTIVE.reset(token)
