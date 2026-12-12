"""Admission rules for composing buffered proton closures, rotors, and passive reactions (FR-71).

This module defines the shared, fail-closed predicates checked at definition time when a
composite world combines any subset of:
- a monoprotic rapid proton buffer closure (``cells.kind.rapid_proton_buffer@1``, either version
  1's declaration or ``cells.binding.rapid_binding@1`` with one proton ligand and inert one-site
  monoprotic binders);
- one or more ion-coupled rotary populations (``cells.cycle.ion_rotary_step@1``);
- passive membrane proton leak (``cells.kind.passive_routes@1``) or non-buffered membrane routes;
- one or more passive, closed, charge-balanced shared-inventory reactions
  (``cells.operator.local_species_reactions@1``).

Nothing here runs on the device; every check operates on parsed specifications at definition time
and fails closed when an unsupported feature (driven reactions, templates, changing volume,
non-CPU execution, multi-ligand or non-monoprotic closures, binder-writing reactions, or
unrelated operators beside rotors) is present.
"""

PROTON_BUFFER_KIND_ID = "cells.kind.rapid_proton_buffer@1"
REACTIONS_LAW_ID = "cells.operator.local_species_reactions@1"
PASSIVE_REACTION_LAW_ID = "cells.species_reaction.ideal_detailed_balance_mass_action@1"
PASSIVE_SATURABLE_REACTION_LAW_ID = (
    "cells.species_reaction.reversible_saturable_detailed_balance@1"
)
PASSIVE_REACTION_LAW_IDS = frozenset(
    (PASSIVE_REACTION_LAW_ID, PASSIVE_SATURABLE_REACTION_LAW_ID)
)
VOLUME_FIELDS = frozenset({"volume", "extracellular_volume"})
CELL_GROWTH_LAW_ID = "cells.operator.cell_growth@1"


def _proton_buffer_declaration(spec):
    return dict(getattr(spec.model, "kinds", ())).get(PROTON_BUFFER_KIND_ID)


def monoprotic_buffer_closure(spec):
    """Return ``(proton_row, binder_rows)`` when ``spec`` declares a monoprotic rapid proton
    buffer with inert one-site binders (either version 1's declaration or
    ``cells.binding.rapid_binding@1`` with one proton ligand and single-proton binder forms),
    else ``None``."""
    from cells.registry import species_registry

    closure = _proton_buffer_declaration(spec)
    if closure is None:
        return None
    proton = getattr(closure, "proton", None)
    if proton is None:
        return None
    if hasattr(closure, "buffers"):
        binders = tuple(row for row, _ in closure.k_on)
        return (proton, binders) if binders else None
    if not hasattr(closure, "ligands") or closure.ligands != (proton,):
        return None
    registry = species_registry.declared(spec)
    if registry is None:
        return None
    binders = tuple(row for row, _ in closure.k_on)
    if not binders:
        return None
    for row in binders:
        entry = registry.entry(row)
        if entry is None or len(entry.forms) != 1:
            return None
        if entry.forms[0].counts != ((proton, 1),):
            return None
    return proton, binders


def _buffered_nodes(closure):
    if closure is None:
        return frozenset()
    if hasattr(closure, "buffers"):
        if isinstance(closure.buffers, dict):
            return frozenset(closure.buffers.keys())
        return frozenset(node for node, _ in closure.buffers)
    if hasattr(closure, "closure_rows"):
        return frozenset(node for _, node in closure.closure_rows)
    return frozenset()


def _reaction_outside_nodes(spec):
    nodes = set()
    for entry in getattr(spec.model, "operators", ()):
        if getattr(entry, "law", None) == REACTIONS_LAW_ID:
            for route in getattr(entry, "routes", ()):
                if getattr(route, "kind", None) == "outside":
                    nodes.add(route.node)
    return frozenset(nodes)


def _volume_changing_operator(spec):
    from cells.definitions import pump_composite_spec as composite_spec
    from cells.operators import OPERATORS

    closure = _proton_buffer_declaration(spec)
    reaction_outside = _reaction_outside_nodes(spec)
    protected = _buffered_nodes(closure) | reaction_outside
    for entry in getattr(spec.model, "operators", ()):
        law_id = getattr(entry, "law", None)
        if law_id not in OPERATORS:
            continue
        op = composite_spec.operator_for(spec.model, law_id)
        if "volume" in getattr(op, "VIEW_FIELDS", ()) or (
            "volume_increment_pL" in getattr(op, "ENTITY_WRITES", {})
        ):
            if law_id == CELL_GROWTH_LAW_ID:
                continue
            return op.LAW_ID
        if "extracellular_volume" in getattr(op, "VIEW_FIELDS", ()):
            if law_id == "cells.operator.continuum_field_exchange@1":
                ports = {pt.outside_node for pt in getattr(entry, "ports", ())}
                check_nodes = (
                    reaction_outside
                    if getattr(entry, "electrolyte", None) is not None
                    else protected
                )
                if ports & check_nodes:
                    return op.LAW_ID
                continue
            return op.LAW_ID
    return None


def _held_stage_species(closure):
    if closure is None:
        return frozenset()
    if hasattr(closure, "buffers"):
        return frozenset((closure.proton, *(row for row, _ in closure.k_on)))
    if hasattr(closure, "closure_rows"):
        return frozenset(species for species, _ in closure.closure_rows)
    return frozenset()


def passive_reactions_refusal(spec, declaration, *, require_buffer=False):
    """Return a refusal reason string if ``declaration``
    (``cells.operator.local_species_reactions@1``) cannot be admitted beside a monoprotic proton
    buffer and/or rotary populations, or ``None`` when admitted."""
    from cells.registry import species_registry

    if declaration is None or getattr(declaration, "law", None) != REACTIONS_LAW_ID:
        return f"requires a parsed {REACTIONS_LAW_ID} declaration"
    execution = getattr(spec, "execution", None)
    if execution is None or getattr(execution, "backend", None) != "cpu":
        return "buffered or rotor-coupled passive reactions are qualified on the cpu backend only"
    if getattr(execution, "solver", None) == "rk4":
        return f"{REACTIONS_LAW_ID} refuses rk4"
    if getattr(declaration, "templates", ()):
        return "cell-replacement templates are refused beside rotors or rapid proton buffers"
    changer = _volume_changing_operator(spec)
    if changer is not None:
        return f"volume-changing operator {changer} is refused beside buffered or rotor reactions"
    for reaction in declaration.reactions:
        if reaction.law not in PASSIVE_REACTION_LAW_IDS:
            allowed = ", ".join(sorted(PASSIVE_REACTION_LAW_IDS))
            return (
                f"reaction {reaction.id!r} uses {reaction.law}; only passive closed reactions "
                f"({allowed}) are admitted here"
            )
        if reaction.kind != "closed":
            return f"reaction {reaction.id!r} is {reaction.kind}, not closed"
        if reaction.law == PASSIVE_REACTION_LAW_ID:
            if reaction.factors:
                return f"reaction {reaction.id!r} declares rate factors"
            if reaction.catalyst is not None:
                return f"reaction {reaction.id!r} declares a catalyst"

    closure = _proton_buffer_declaration(spec)
    listed = {s.identity.id for s in declaration.species}
    held = _held_stage_species(closure)
    touches_closure = bool(listed & held)
    if require_buffer or touches_closure:
        monoprotic = monoprotic_buffer_closure(spec)
        if monoprotic is None:
            return (
                "only a monoprotic one-site proton buffer closure "
                f"({PROTON_BUFFER_KIND_ID} or one-ligand monoprotic "
                "cells.binding.rapid_binding@1) is admitted beside passive reactions"
            )
        proton, binders = monoprotic
        if species_registry.declared(spec) is None:
            return "a species registry is required beside a rapid proton buffer"
        if species_registry.standard_potential(spec, proton) is None:
            return f"proton row {proton!r} requires a standard_mu_RT in the species registry"
        if listed & set(binders):
            hit = sorted(listed & set(binders))[0]
            return f"reactions cannot name or modify inert buffer row {hit!r}"
        extra = sorted((listed & held) - {proton})
        if extra:
            return f"reactions cannot name non-proton stage-read row {extra[0]!r}"
    return None


def buffered_reactions_refusal(spec, kind_id, declaration):
    """Return a refusal reason string if ``check_stage_read_rows`` must refuse
    ``cells.operator.local_species_reactions@1`` naming a row held by ``kind_id``, or ``None``
    when admitted."""
    if kind_id != PROTON_BUFFER_KIND_ID:
        return f"stage read {kind_id} is not {PROTON_BUFFER_KIND_ID}"
    return passive_reactions_refusal(spec, declaration, require_buffer=True)


def admitted_buffered_reactions(spec, kind_id, declaration):
    """Whether ``check_stage_read_rows`` admits ``cells.operator.local_species_reactions@1``
    naming the proton row held by ``kind_id``."""
    return buffered_reactions_refusal(spec, kind_id, declaration) is None


def admitted_reactions_beside_rotors(spec, declaration):
    """Return ``(admitted, reason)`` for ``cells.operator.local_species_reactions@1`` beside
    declared rotors."""
    reason = passive_reactions_refusal(spec, declaration, require_buffer=False)
    return reason is None, reason
