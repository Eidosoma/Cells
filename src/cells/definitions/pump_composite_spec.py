"""cells.model.resolved_pump_composite@1: an inner pump-tissue model plus an ordered list of operators.

Definition (D143; docs/CELL_DIVISION_DESIGN.md §3.2). The model holds the inner
model's own fields, parsed by that identity's own parser (here only
cells.model.resolved_pump_tissue@3), plus

* ``inner_model``: the inner identity;
* ``operators``: an ordered list of operator declarations, each naming its law
  (``law``, one of models/operators.OPERATORS) with its parameters, parsed by that
  operator.

The experiment adds each operator's schedule under the operator's own keys (for
example ``water_controls``, ``symport_controls``, ``replacement_events``), parsed
by the operator; two operators may not declare one key. The schedule union
(experiment.changes) holds light records: the time, the inner record active then
(shared, not copied) and each operator's record at that time.

A run's identity is the composite ID, the inner ID and the ordered operator IDs
(identity()); all of them enter the batch signature and the run manifest. New
combinations are definitions, not model families. A combination is not qualified
by its parts: an unqualified combination runs as a labelled development run, and
judged status comes only from a registered protocol (D143).

frozen_definition(raw) rewrites a cells.model.resolved_pump_tissue@3, cells.model.resolved_pump_water@1,
cells.model.resolved_pump_water@2 or cells.model.resolved_pump_replacement@1 definition as the equivalent
composition (their frozen experiment keys are the operators' keys).

A retired operator law (RETIRED; pre-alpha, superseded mechanisms leave once their replacement
lands) is refused at parse by name, the message naming what takes its place.
"""

import copy
from bisect import bisect_right
from dataclasses import MISSING, dataclass, field, fields, make_dataclass, replace
from functools import cache, cached_property
from typing import NamedTuple

import numpy as np

from cells.definitions import surface_pump_v3_spec as ionic
from cells.definitions.specs import ConfigError
from cells.registry import kind_registry

MODEL_ID = "cells.model.resolved_pump_composite@1"
INNER_MODEL_IDS = (ionic.MODEL_ID,)
DEVELOPMENT_STATUS = (
    "development composition: integration grants no acceptance; judged status only "
    "from a registered protocol for this composition"
)
# Retired operator laws, each with what its refusal says after the ID. A definition that declares
# one runs from a snapshot of a revision before the law's retirement.
RETIRED = {
    "cells.operator.scheduled_compartment_wash@1": (
        "retired (D437): cells.operator.liquid_routing@1 takes its place. Each wash (time, node, "
        "fraction, buffer_mM) is one of its portion events, the node's sample to a sink and the "
        "buffer from an inlet into the node at the wash's fraction, bit for bit "
        "(the takeover: validation/liquid_routing/takeover.py's router_side re-declares a washed "
        "definition). A washed definition as declared runs from a snapshot before the retirement "
        "(main 96e9e318 holds the wash)"
    ),
}


def _model_fields():
    inner = fields(ionic.SurfacePumpChannelModel)
    required = [
        (f.name, f.type) for f in inner if f.default is MISSING and f.default_factory is MISSING
    ]
    optional = [
        (f.name, f.type, field(default=f.default)) for f in inner if f.default is not MISSING
    ]
    return [
        *required,
        ("inner_model", str),
        ("operators", tuple),
        *optional,
        ("representations", tuple, field(default=())),
        ("declared_operators", object, field(default=None)),
        ("representation_summaries", tuple, field(default=())),
    ]


# The inner model's fields (whatever @3 declares), its identity and the operators.
CompositeModel = make_dataclass("CompositeModel", _model_fields(), frozen=True, module=__name__)


@dataclass(frozen=True)
class OperatorSchedule:
    """One operator's parsed schedule (its law and operator-defined data)."""

    law: str
    data: object


@dataclass(frozen=True)
class CompositeChange:
    """One schedule time: the inner record active then and each operator's record."""

    time: float
    inner: object
    operators: tuple


@dataclass(frozen=True)
class Experiment(ionic.Experiment):
    """The inner experiment plus one OperatorSchedule per declared operator."""

    operators: tuple
    declared_operators: tuple | None = None

    @cached_property
    def changes(self):
        from cells.operators import OPERATORS

        inner = ionic.Experiment.changes.fget(self)
        inner_times = [c.time for c in inner]
        laws = [OPERATORS[s.law] for s in self.operators]
        times = sorted(
            {
                *inner_times,
                *(
                    t
                    for op, s in zip(laws, self.operators, strict=True)
                    for t in op.schedule_times(s.data)
                ),
            }
        )
        return tuple(
            CompositeChange(
                t,
                inner[bisect_right(inner_times, t) - 1],
                tuple(op.value_at(s.data, t) for op, s in zip(laws, self.operators, strict=True)),
            )
            for t in times
        )


def projection(spec):
    """The inner (cells.model.resolved_pump_tissue@3) definition: no composite declarations."""
    m, e = spec.model, spec.experiment
    model = ionic.SurfacePumpChannelModel(
        **{k: getattr(m, k) for k in ionic.SurfacePumpChannelModel.__dataclass_fields__}
    )
    experiment = ionic.Experiment(
        **{k: getattr(e, k) for k in ionic.Experiment.__dataclass_fields__}
    )
    return replace(spec, model=model, experiment=experiment)


def operator_laws(model):
    return tuple(d.law for d in model.operators)


def identity(model):
    """The run identity: composite ID, inner ID and the ordered operator IDs."""
    out = dict(model=MODEL_ID, inner_model=model.inner_model, operators=list(operator_laws(model)))
    reps = getattr(model, "representations", ())
    if reps:
        out["representations"] = [r.law for r in reps]
    return out


def operator_for(model, law):
    """The operator instance for ``law`` on ``model`` (FR-83: uses the buffered held-bath variant
    of ``cells.operator.scheduled_bath_composition@1`` only when a scheduled bath is also held by a
    stage read; FR-84 Phase 2a/2b: uses the buffered/charged or overlapping Law A* variant of
    ``cells.operator.continuum_field_exchange@1`` only when declared; FR-89: uses the extended
    reversible saturable variant of ``cells.operator.local_species_reactions@1`` only when FR-89
    passive saturable kinetics are declared, leaving every other world's operator, state, control,
    and jaxpr unchanged under D148)."""
    from cells.operators import (
        OPERATORS,
        bath_schedule,
        continuum_field_exchange,
        moving_slot_division,
        species_reactions,
    )

    if law == bath_schedule.LAW_ID and bath_schedule.scheduled_buffered_baths(model):
        return bath_schedule.BUFFERED_OPERATOR
    if law == moving_slot_division.LAW_ID:
        return moving_slot_division.operator_for(model)
    if law == continuum_field_exchange.LAW_ID:
        if continuum_field_exchange.uses_dormant_ports(model):
            base_mode = (
                "buffered"
                if continuum_field_exchange.uses_buffered_staging(model)
                else "overlapping"
                if continuum_field_exchange.uses_overlapping_staging(model)
                else "disjoint"
            )
            box_span = continuum_field_exchange.physical_box_span_xyz(model)
            if continuum_field_exchange.increment_variant_key(model) is not None:
                return (
                    continuum_field_exchange.dormant_increment_operator(base_mode, box_span)
                    if box_span is not None
                    else continuum_field_exchange.dormant_increment_operator(base_mode)
                )
            return (
                continuum_field_exchange.dormant_ports_operator(base_mode, box_span)
                if box_span is not None
                else continuum_field_exchange.dormant_ports_operator(base_mode)
            )
        inc = continuum_field_exchange.increment_variant_key(model)
        if inc is not None:
            return continuum_field_exchange.increment_operator(*inc)
        p2c = continuum_field_exchange.phase2c_variant_key(model)
        if p2c is not None:
            return continuum_field_exchange.phase2c_operator(*p2c)
        if continuum_field_exchange.uses_buffered_staging(model):
            return continuum_field_exchange.BUFFERED_OPERATOR
        if continuum_field_exchange.uses_overlapping_staging(model):
            return continuum_field_exchange.OVERLAP_OPERATOR
    if law == species_reactions.LAW_ID:
        dormant = species_reactions.uses_dormant_outside_active(model)
        extended = species_reactions.uses_extended_passive_kinetics(model)
        if dormant:
            return (
                species_reactions.DORMANT_EXTENDED_OPERATOR
                if extended
                else species_reactions.DORMANT_OPERATOR
            )
        if extended:
            return species_reactions.EXTENDED_OPERATOR
    return OPERATORS[law]


def entries(spec):
    """(operator, declaration, schedule data) for each declared operator, in order."""
    return tuple(
        (operator_for(spec.model, d.law), d, s.data)
        for d, s in zip(spec.model.operators, spec.experiment.operators, strict=True)
    )


def to_dict(spec):
    m, e = spec.model, spec.experiment
    if type(m) is not CompositeModel or type(e) is not Experiment:
        raise ConfigError("The composite requires its own model and experiment")
    if len(m.operators) != len(e.operators) or any(
        type(s) is not OperatorSchedule or s.law != d.law
        for d, s in zip(m.operators, e.operators, strict=True)
    ):
        raise ConfigError("Require one operator schedule per declared operator, in order")
    base = projection(spec)
    raw = ionic.to_dict(base)
    raw["model"]["id"] = MODEL_ID
    raw["model"]["inner_model"] = m.inner_model
    if m.representations:
        from cells.operators import OPERATORS

        if m.declared_operators is None or e.declared_operators is None:
            raise ConfigError("Representations require declared operators and schedules")
        declared = tuple(
            (OPERATORS[d.law], d, s.data)
            for d, s in zip(m.declared_operators, e.declared_operators, strict=True)
        )
        raw["model"]["operators"] = [op.to_dict(d, base) for op, d, _ in declared]
        raw["model"]["representations"] = [r.to_dict() for r in m.representations]
        for op, d, s in declared:
            raw["experiment"].update(op.schedule_to_dict(s, base, d))
    else:
        raw["model"]["operators"] = [op.to_dict(d, base) for op, d, _ in entries(spec)]
        for op, d, s in entries(spec):
            raw["experiment"].update(op.schedule_to_dict(s, base, d))
    return raw


def _parse_representations(raw_reps):
    """Validate and parse ``model.representations`` syntax before lowering."""
    from cells.laws.representations import site_uptake_saturable_sink as site_sink
    from cells.registry import ids
    from cells.registry import representations as rep_registry

    if type(raw_reps) is not list:
        raise ConfigError(
            f"{MODEL_ID}: {site_sink.INVALID_REPRESENTATION_SCHEMA}: model.representations must "
            "be a non-empty list"
        )
    if not raw_reps:
        raise ConfigError(
            f"{MODEL_ID}: {site_sink.EMPTY_REPRESENTATIONS}: model.representations must be a "
            "non-empty list; omission is the only spelling"
        )
    parsed = []
    seen_populations = set()
    for entry in raw_reps:
        if not isinstance(entry, dict):
            raise ConfigError(
                f"{MODEL_ID}: {site_sink.INVALID_REPRESENTATION_SCHEMA}: each entry in "
                "model.representations must be an object"
            )
        switching = sorted(set(entry) & site_sink.RUNTIME_SWITCH_KEYS)
        if switching:
            raise ConfigError(
                f"{MODEL_ID}: {site_sink.RUNTIME_SWITCHING_UNSUPPORTED}: runtime switching "
                f"key(s) {switching} are refused; representation selection is static only"
            )
        if "law" not in entry:
            raise ConfigError(
                f"{MODEL_ID}: {site_sink.INVALID_REPRESENTATION_SCHEMA}: each entry in "
                "model.representations requires 'law'"
            )
        law_id = entry["law"]
        rep_law = rep_registry.get(law_id)
        if rep_law is None:
            why = ids.reason(
                law_id, family="operator_representation", what="an operator representation"
            )
            available = ", ".join(r.law_id for r in rep_registry.registered())
            detail = f" ({why})" if why is not None else ""
            raise ConfigError(
                f"{MODEL_ID}: {site_sink.UNKNOWN_REPRESENTATION_LAW}: {law_id!r} is not a "
                f"registered {rep_registry.OPERATOR_REPRESENTATION} law{detail}; "
                f"available: {available}"
            )
        if law_id != site_sink.LAW_ID:
            raise ConfigError(
                f"{MODEL_ID}: {site_sink.UNKNOWN_REPRESENTATION_LAW}: no parser for {law_id!r}"
            )
        decl = site_sink.parse_entry(entry)
        for pid in decl.populations:
            if pid in seen_populations:
                raise ConfigError(
                    f"{MODEL_ID}: {site_sink.EMPTY_OR_DUPLICATE_POPULATIONS}: population {pid!r} "
                    "is named more than once in model.representations"
                )
            seen_populations.add(pid)
        parsed.append(decl)
    return tuple(parsed)


def _extra_trace_concentrations(base, declared_entries):
    """Collect extra (where, species_id, mM) concentrations from templates, baths, and inlets."""
    m = base.model
    ids = list(m.species_ids)
    volumes = {c.id: c.volume_pL for c in m.extracellular}
    extra = []
    for op, decl, sched in declared_entries:
        if op.LAW_ID == "cells.operator.scheduled_cell_replacement@1":
            for template in decl.templates:
                if template.amounts_fmol is None or template.volume_pL is None:
                    continue
                for row, species_id in enumerate(ids):
                    extra.append(
                        (
                            f"template {template.id}",
                            species_id,
                            template.amounts_fmol[row] / template.volume_pL,
                        )
                    )
        elif op.LAW_ID == "cells.operator.scheduled_bath_composition@1":
            for bath, series in zip(decl.baths, sched.data.held, strict=True):
                for time, amounts in series[1:]:
                    for row, species_id in enumerate(ids):
                        extra.append(
                            (
                                f"scheduled bath {bath} from {time:g} s",
                                species_id,
                                amounts[row] / volumes[bath],
                            )
                        )
        elif op.LAW_ID == "cells.operator.liquid_routing@1":
            for inlet, species_id, changes in sched.data.inlets:
                for time, mM in changes:
                    extra.append((f"inlet {inlet} from {time:g} s", species_id, mM))
    return tuple(extra)


def _lower_representations(base, inner, operators, declarations, schedules, parsed_reps):
    """Statically lower declared representations before compilation.

    Returns ``(effective_declarations, effective_schedules, summaries)``.
    """
    from cells.laws.representations import site_uptake_saturable_sink as site_sink
    from cells.models.pump_composite import representation_scope_errors
    from cells.operators import site_occupancy, species_common, species_exchange
    from cells.registry import representations as rep_registry

    declared_model = CompositeModel(
        **{k: getattr(base.model, k) for k in ionic.SurfacePumpChannelModel.__dataclass_fields__},
        inner_model=inner,
        operators=tuple(declarations),
    )
    declared_experiment = Experiment(
        **{k: getattr(base.experiment, k) for k in ionic.Experiment.__dataclass_fields__},
        operators=tuple(schedules),
    )
    declared_spec = replace(base, model=declared_model, experiment=declared_experiment)
    declared_pairs = list(zip(operators, declarations, strict=True))

    # Pre-lowering conservation check: refuse any dual-writer conflict before lowering can hide it.
    conflicts = representation_scope_errors(declared_pairs, declared_spec)
    if conflicts:
        raise ConfigError("Invalid composite definition: Invalid operator composition: " + "; ".join(conflicts))

    declared_entries = list(zip(operators, declarations, schedules, strict=True))
    compartment_nodes = frozenset(
        c.node
        for op, decl, _ in declared_entries
        if op.LAW_ID == "cells.operator.cell_owned_compartments@1"
        for c in decl.compartments
    )
    replaced_cells = set()
    for op, decl, sched in declared_entries:
        for cell_id, records in op.slot_occupants(declared_spec, decl, sched.data).items():
            if len(records) > 1 or any(o.kind != "founder" for o in records):
                replaced_cells.add(cell_id)
    has_dynamic_area = any("membrane_area" in op.VIEW_FIELDS for op in operators)
    has_occupant_replacement = any(
        op.LAW_ID == "cells.operator.site_occupant_replacement@1" for op in operators
    )
    site_population_readers = tuple(
        (c.id, c.source, c.quantity)
        for op, decl, _ in declared_entries
        if op.LAW_ID == "cells.operator.species_regulated_availability@2"
        for c in decl.couplings
        if getattr(c, "source_kind", None) == "site"
    )
    extra_concentrations = _extra_trace_concentrations(base, declared_entries)

    # Group entries by representation law so collective invariants (E1) see all reduced populations.
    by_law = {}
    for idx, rep in enumerate(parsed_reps):
        by_law.setdefault(rep.law, []).append((idx, rep))

    eff_declarations = list(declarations)
    eff_schedules = list(schedules)
    summaries = [None] * len(parsed_reps)

    for law_id, indexed_group in by_law.items():
        rep_law = rep_registry.lookup(law_id)
        group = tuple(rep for _, rep in indexed_group)
        if law_id != site_sink.LAW_ID:
            raise ConfigError(
                f"{MODEL_ID}: {site_sink.UNKNOWN_REPRESENTATION_LAW}: unsupported lowering for "
                f"{law_id!r}"
            )
        plan = rep_law.lower(
            base,
            tuple((op.LAW_ID, d, s.data) for op, d, s in declared_entries),
            group,
            compartment_nodes=compartment_nodes,
            replaced_cells=frozenset(replaced_cells),
            has_dynamic_area=has_dynamic_area,
            has_occupant_replacement=has_occupant_replacement,
            site_population_readers=site_population_readers,
            extra_concentrations=extra_concentrations,
        )
        for (orig_idx, _), summary in zip(indexed_group, plan.summaries, strict=True):
            summaries[orig_idx] = summary

        # Apply the lowering plan to the effective operator declarations & schedules.
        site_idx = next(
            i for i, d in enumerate(eff_declarations) if d.law == site_occupancy.LAW_ID
        )
        ex_idx = next(
            (i for i, d in enumerate(eff_declarations) if d.law == species_exchange.LAW_ID),
            None,
        )
        new_routes = tuple(
            species_exchange.Route(
                id=r.route_id,
                species=r.species_id,
                patch=r.patch_id,
                direction="import",
                law="saturable",
                cell=r.cell_id,
                outside=r.outside_id,
            )
            for r in plan.lowered_routes
        )
        new_schedules = tuple(
            species_common.RouteSchedule(
                route_id=r.route_id,
                carrier_id=r.cell_id,
                changes=r.changes,
            )
            for r in plan.lowered_routes
        )
        lowered_identities = []
        seen_species = set()
        for r in plan.lowered_routes:
            if r.species_id not in seen_species:
                seen_species.add(r.species_id)
                lowered_identities.append(
                    species_common.SpeciesIdentity(r.species_id, r.catalogue, r.evidence)
                )

        if ex_idx is not None:
            existing_ex = eff_declarations[ex_idx]
            existing_ids = {s.id for s in existing_ex.species}
            merged_species = (
                *existing_ex.species,
                *(s for s in lowered_identities if s.id not in existing_ids),
            )
            eff_declarations[ex_idx] = species_exchange.Exchange(
                law=species_exchange.LAW_ID,
                species=merged_species,
                routes=(*existing_ex.routes, *new_routes),
                templates=existing_ex.templates,
            )
            eff_schedules[ex_idx] = OperatorSchedule(
                species_exchange.LAW_ID,
                (*eff_schedules[ex_idx].data, *new_schedules),
            )
            synthesized_exchange = None
        else:
            synthesized_exchange = (
                species_exchange.Exchange(
                    law=species_exchange.LAW_ID,
                    species=tuple(lowered_identities),
                    routes=new_routes,
                    templates=(),
                ),
                OperatorSchedule(species_exchange.LAW_ID, new_schedules),
            )

        if not plan.remaining_population_ids:
            # Full static reduction: drop cells.operator.site_occupancy@1 completely (zero site_* leaves).
            if synthesized_exchange is not None:
                eff_declarations[site_idx], eff_schedules[site_idx] = synthesized_exchange
            else:
                eff_declarations.pop(site_idx)
                eff_schedules.pop(site_idx)
        else:
            # Static mixed-detail: keep only unreduced populations in cells.operator.site_occupancy@1.
            remaining_set = frozenset(plan.remaining_population_ids)
            orig_site = eff_declarations[site_idx]
            orig_site_sched = eff_schedules[site_idx].data
            eff_declarations[site_idx] = site_occupancy.Occupancy(
                law=orig_site.law,
                species=orig_site.species,
                populations=tuple(p for p in orig_site.populations if p.id in remaining_set),
                site_sets=orig_site.site_sets,
            )
            eff_schedules[site_idx] = OperatorSchedule(
                site_occupancy.LAW_ID,
                tuple(c for c in orig_site_sched if c.population in remaining_set),
            )
            if synthesized_exchange is not None:
                eff_declarations.insert(site_idx + 1, synthesized_exchange[0])
                eff_schedules.insert(site_idx + 1, synthesized_exchange[1])

    return tuple(eff_declarations), tuple(eff_schedules), tuple(summaries)


def parse(data):
    from cells.operators import OPERATORS

    raw = copy.deepcopy(data)
    m, e = raw.get("model"), raw.get("experiment")
    if not isinstance(m, dict) or not isinstance(e, dict) or m.get("id") != MODEL_ID:
        raise ConfigError("Require " + MODEL_ID)
    if "inner_model" not in m or "operators" not in m:
        raise ConfigError("Declare inner_model and operators")
    parsed_reps = ()
    if "representations" in m:
        parsed_reps = _parse_representations(m.pop("representations"))
    inner, declared = m.pop("inner_model"), m.pop("operators")
    if inner not in INNER_MODEL_IDS:
        raise ConfigError("Composite inner model must be one of " + ", ".join(INNER_MODEL_IDS))
    if type(declared) is not list:
        raise ConfigError("Composite operators require an explicit list")
    operators = []
    for block in declared:
        if isinstance(block, dict) and block.get("law") in RETIRED:
            raise ConfigError(f"{block['law']} is {RETIRED[block['law']]}")
        if not isinstance(block, dict) or block.get("law") not in OPERATORS:
            raise ConfigError(
                "Each operator names a registered law: " + ", ".join(sorted(OPERATORS))
            )
        operators.append(OPERATORS[block["law"]])
    keys = [k for op in operators for k in op.EXPERIMENT_KEYS]
    if len(keys) != len(set(keys)):
        raise ConfigError("Two operators declare the same experiment key")
    # An inner kind's schedule keys are its own (docs/INNER_MODEL_V4_DESIGN.md §7.4 (l)): an
    # operator that declared one would take the kind's schedule before the inner parse reads it.
    claimed = kind_registry.active().experiment_keys()
    taken = sorted(k for k in keys if k in claimed)
    if taken:
        raise ConfigError(
            f"An operator declares the experiment key {taken[0]!r}, which kind "
            f"{kind_registry.qualified(claimed[taken[0]].kind_id)} owns"
        )
    scheduled = {}
    for key in keys:
        if key not in e:
            raise ConfigError(f"Declare the operator schedule {key}")
        scheduled[key] = e.pop(key)
    m["id"] = inner
    base = ionic.parse(raw)
    declarations, schedules = [], []
    for op, block in zip(operators, declared, strict=True):
        declaration = op.parse(block, base, inner)
        schedule = op.parse_schedule(
            {k: scheduled[k] for k in op.EXPERIMENT_KEYS}, base, declaration
        )
        declarations.append(declaration)
        schedules.append(OperatorSchedule(op.LAW_ID, schedule))
    if parsed_reps:
        eff_declarations, eff_schedules, rep_summaries = _lower_representations(
            base, inner, operators, declarations, schedules, parsed_reps
        )
        model = CompositeModel(
            **{k: getattr(base.model, k) for k in ionic.SurfacePumpChannelModel.__dataclass_fields__},
            inner_model=inner,
            operators=eff_declarations,
            representations=parsed_reps,
            declared_operators=tuple(declarations),
            representation_summaries=rep_summaries,
        )
        experiment = Experiment(
            **{k: getattr(base.experiment, k) for k in ionic.Experiment.__dataclass_fields__},
            operators=eff_schedules,
            declared_operators=tuple(schedules),
        )
    else:
        model = CompositeModel(
            **{k: getattr(base.model, k) for k in ionic.SurfacePumpChannelModel.__dataclass_fields__},
            inner_model=inner,
            operators=tuple(declarations),
        )
        experiment = Experiment(
            **{k: getattr(base.experiment, k) for k in ionic.Experiment.__dataclass_fields__},
            operators=tuple(schedules),
        )
    spec = replace(base, model=model, experiment=experiment)
    from cells.models.pump_composite import check_definition

    try:
        check_definition(spec)
    except (ArithmeticError, ValueError) as error:  # ConfigError included, as the family does.
        raise ConfigError("Invalid composite definition: " + str(error)) from error
    return spec


@cache
def control_type(names):
    """The composite control type for these field names (one class per composition)."""
    return NamedTuple("CompositeControl", [(k, object) for k in names])


def control_fields(model):
    return (
        *inner_control_type(model)._fields,
        *(k for law in operator_laws(model) for k in operator_for(model, law).CONTROL_FIELDS),
    )


def inner_control_type(model):
    """The inner model's control type for this model block: @3's Control, or, where the block
    declares kinds, its structure's, the implementation object's own (schema A,
    docs/INNER_MODEL_V4_DESIGN.md §7.4 (j): today's fields, then the kinds' controls in canonical
    order)."""
    if not getattr(model, "kinds", ()):
        return ionic.Control
    from cells.models import surface_pump_v3 as inner

    return inner.implementation(inner.structure(model)).Control


def control_values(spec, times):
    """Inner controls, then each operator's control arrays (CONTROL_FIELDS order)."""
    base = ionic.control_values(projection(spec), times)
    changes = spec.experiment.changes
    indices = np.searchsorted([c.time for c in changes], times, side="right") - 1
    arrays = []
    for k, (op, declaration, schedule) in enumerate(entries(spec)):
        records = [c.operators[k] for c in changes]
        values = tuple(op.control_values(spec, declaration, schedule, records, indices, times))
        if len(values) != len(op.CONTROL_FIELDS):
            raise ConfigError(f"Operator {op.LAW_ID} returned the wrong control arrays")
        arrays.extend(values)
    return control_type(control_fields(spec.model))(*base, *arrays)


# ------------------------------------------------------------------ frozen definitions


def frozen_definition(data):
    """A cells.model.resolved_pump_tissue@3, water@1, water@2 or replacement@1 definition as a composition.

    The operators carry the frozen blocks unchanged (each names its law), and the
    experiment keeps the frozen schedule keys, which are the operators' keys.
    """
    raw = copy.deepcopy(data)
    m = raw["model"]
    kind = m["id"]
    operators, inner = [], ionic.MODEL_ID
    if kind == ionic.MODEL_ID:
        pass
    elif kind in ("cells.model.resolved_pump_water@1", "cells.model.resolved_pump_water@2"):
        operators.append(m.pop("water"))
        if kind == "cells.model.resolved_pump_water@2":
            operators.append(m.pop("symport"))
    elif kind == "cells.model.resolved_pump_replacement@1":
        block = m.pop("replacement")
        inner = block.pop("inner_model")
        operators.append(block)
    else:
        raise ConfigError("frozen_definition takes a resolved pump @3, water or replacement model")
    m["id"] = MODEL_ID
    m["inner_model"] = inner
    m["operators"] = operators
    return raw
