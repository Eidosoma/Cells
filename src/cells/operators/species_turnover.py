"""Operator cells.operator.scheduled_species_turnover@1: production and first-order clearance of neutral species.

docs/SECRETED_SPECIES_TRANSPORT_DESIGN.md §2.2 (D150, version 1). A secreted species is one more
row of @3's species axis (valence 0), which @3 owns and its face law carries (core/inventory_species
declares it). This operator writes that inventory at nodes, booked in its own accumulators.

Declaration: the species it acts on, with their identity (species_common.parse_species), and
routes, each a species, a node and a kind: production (cells only) or clearance (cells and finite
outside nodes; a held bath is refused, its composition is held). Templates: rates of newcomers made
from replacement templates, keyed by template ID, then route ID.

Schedule `turnover_controls`: piecewise-constant rates, production P (fmol/s) or clearance k (1/s),
per route, changing at exact multiples of dt: per-world control data, never closed-over constants.
Cell-side routes are keyed by carrier, not slot (the occupant rule, species_common; §5.2): a slot's
rates follow its occupant, a newcomer takes its template's rates, and a donor copy is admitted only
when its route values equal the slot's. Outside-node routes are scheduled per node.

Law, exact over each half-step h, per species and node with total production P and total
clearance k (several clearance routes at one node add: simultaneous first-order processes):
    n' = n e^{-kh} + P g,   g = (1 - e^{-kh}) / k   (g = h when k = 0),
booked as produced = P h and cleared = n f + P (h - g) >= 0 with f = -expm1(-kh) and h - g formed
as (kh + expm1(-kh)) / k, which is >= 0 in floating point too. The moved amount is applied to @3's
stored increment, never as n' - reference: produced - cleared where kh <= NET_EXPONENT (1), and
the net change (P/k - n) f where kh > 1.
- Why: each booking is right to an ulp, but at kh >> 1 both are about P h, so their difference
  keeps only about eps P h = eps (P/k) kh of absolute precision, eps kh of the pool. The
  independent Lean project (lean/claims/scheduled-species-turnover.md, 20 November 2026) found a
  1 fmol change lost at kh = 2^53: produced and cleared rounded to one value, and zero work was
  booked. Generic rates lose 4e-10 of the pool at kh = 6.5e6. The net form keeps eps max(n, P/k).
- The threshold: at kh <= 1 the two forms carry the same rounding (eps max(P h, n) against
  eps max(P/k, n)). Every registered world's half-step kh is at most 0.025 (20 November 2026), so
  they keep the gross form. The choice and the net read the rates, h and n only, never the
  bookings' products.
- The balance: the bookings stay gross (they are the ledgers), so per half-step the stored change
  and produced - cleared agree to the bookings' rounding, |change - (produced - cleared)| <= about
  2 eps (produced + cleared). The material ledgers' rounding allowance counts produced + cleared
  (magnitude_terms), so their checks hold the balance.
The work is the exact free-energy change of the touched node from that moved amount
(adapter.species_chemical_free_energy_pJ, @3's own term, one species row at a time), booked as
signed work: a first-order law can run uphill in the 1 mM reference convention (removing material
below 1 mM raises G), and the dissipation check refuses a decreasing heat element. Its real
metabolic cost (synthesis, proteolysis) lies outside the modelled inventory, a declared limit. The
rounding magnitudes are the moved amounts and the absolute terms of each booked change.

Energy guards. Under the IMEX solvers the shared energy bound is set by the ions' flows and is blind
to these bookings at µM–nM (bound/change 1.7 to 1,721 in a probed mixed world); the species-only
world and a NumPy ΔG test per law are the guards of record. Guard worlds start the species from a
pre-formed profile (a resolved switch-on); a ramped source is not admissible until a probe measures
it. A switch-on from the trace is transported exactly, but its first step books the face heat a few
percent off: in a mixed world that passes unseen under the ions' bound, a known limit (§2.6, §11.4).
Under RK4 the bound is the absolute 2e-8 pJ (no solver tolerance); RK4 is guarded, not refused, and
keeps exact half-steps around @3's RK4 step ("split").

Volumes and masks (FR-65, docs/TURNOVER_CHANGING_VOLUME_DESIGN.md §3; option A, the same law
ID). Its own reads, not species_common's shared list. The cell volumes, the outside volumes at its
outside route nodes, and both activity masks are current reads at the split: where an operator
changes them each half-step takes the view's, held over the half-step; where none does, the part
receives no view and reads the declared ones (C1's fallback), so every such world keeps its
program. Water (the volumes), the partition (the cell mask), insertion@2 (the outside mask) and a
lumen (its node's volume) are its changers, each declared before it, as C2's order rule requires of
a change at the split (the partition closes at its event, seen in any order). The update
n' = n e^{-kh} + P g reads no volume, so its amounts stay exact; only the work booking reads the
volume, and at the view's volume it is the exact change of the composite's stored free energy (@3's
chemical term at V0 plus water's dilution term). A closed slot is untouched: a pending daughter, a
retired parent, a closed onset node. The masks are also reference reads at the end (C3): the
domain's existence checks read the declared slots. The outside anchors are a reference read, kept
true by the anchor guard.

Refusals. At the definition: a charged species (charged turnover routes wait for a turnover@2,
FR-15 S1: a charged source is a source reaction), a production route on an outside node, a route on
a held bath, a negative rate, a schedule change off the dt grid, more than 1,024 species per world
(FR-43 / D315; species_common), an occupant without its rates (the occupant rule: a founder's or a
daughter's own schedule from its birth, species_common.route_tables), a donor copy whose route
values differ from the slot's, an outside route's positive rate before its node's onset (D150
§5.3), a volume changer other than water at a volume it reads (replacement@2, a lumen at a node it
clears: species_common.check_volume_changers), and a provider of the outside anchors whose change
reaches a node it clears (the anchor guard: insertion@1 there; check_anchor_providers). At run
time: non-finite values and any written amount that would not stay positive. Each half-step returns
the finiteness and positivity of every amount it wrote as its validity, and the operator's own
domain re-checks its species rows, since the composite re-runs @3's domain at the step end only for
an operator whose view follows its split. The stationary analysis does not admit the composite (its
own ID check), and version 1 keeps it so: trace and nM species need per-species Newton tolerances
first (§8).

Idle: no route, statically idle; no positive rate in a half-step, the start state is selected;
untouched entries are selected, never offset by zero, so @3's ion rows are bitwise unchanged. The
face diffusivity that carries the species is the effective (FRAP) kind (§6).

Labels (FR-42, D289; operators/species_labels.py): a reporter. Given labels (rows, arrival), the
half-step also returns its one-way moves for the labelled rows (one_way_moves): out, the clearance
it booked; into, the production it booked, at the label the step's window names. The physics is
unchanged: the labelled call's state is bit for bit the unlabelled one's, and without labels
nothing of it is traced.
"""

from dataclasses import dataclass
from types import MappingProxyType

import jax.numpy as jnp
import numpy as np

from cells.definitions import pump_composite_spec as composite_spec
from cells.definitions.spec_values import identifier
from cells.definitions.specs import ConfigError, _fields
from cells.models import pump_composite_adapter as adapter
from cells.numerics.compensated_sum import OUTSIDE_PAIR_KEY, add_outside_term, add_total_term
from cells.numerics.species_sums import entity_sum, species_sum
from cells.operators import species_common as common
from cells.operators.contract import Operator, Read

LAW_ID = "cells.operator.scheduled_species_turnover@1"
# FR-15 S1 (the lead's ruling of 19 November 2026): charged turnover routes are deferred. A charged
# source with its counter-ion is a source reaction of cells.operator.local_species_reactions@1; exact first-order
# clearance of a charged row waits for a turnover@2 when a consumer needs it.
CHARGED_LIMIT = (
    ": charged turnover routes wait for a scheduled_species_turnover@2 when a consumer needs exact "
    "first-order clearance of a charged row; a charged source with its counter-ion is a source "
    "reaction of cells.operator.local_species_reactions@1 (FR-15)"
)
STEP_ID = "exact_production_clearance_half_steps@1"
KINDS = ("production", "clearance")
# A route's value where its slot has no occupant (the occupant rule's idle value, FR-65 §3.4): a
# pending daughter's slot before its birth and a retired carrier's after its retirement.
IDLE = (0.0,)
# _node_update: the half-step clearance exponent kh above which the stored change is formed net,
# (P/k - n) f, rather than as produced - cleared (the module docstring).
NET_EXPONENT = 1.0
# A7 (the summation SPEC.md §2; D182): the former row_sum folds, here and in D152's half step,
# are species_sum in the same order and without the device barrier, as the 113-world rehearsal
# of A7's tolerance file ran them (its call-site patch folded the S0 and SF sites only and left
# row_sum as it was). A barrier here is a separate change: turnover's ledgers have no pattern in
# that file, so a rounding move would fail G1.
ROW_BARRIER = False

STATE_AXES = {
    "turnover_produced_fmol": ["species", "cell_slot"],
    "turnover_cleared_fmol": ["species", "cell_slot"],
    "turnover_outside_cleared_fmol": ["species", "extracellular_slot"],
    "turnover_work_pJ": ["cell_slot"],
    "turnover_outside_work_pJ": ["extracellular_slot"],
    "turnover_energy_magnitude_pJ": ["cell_slot"],
    "turnover_outside_energy_magnitude_pJ": ["extracellular_slot"],
}
LAYOUT_FIELDS = (
    "turnover_rows",  # [species rows] int64: the species it acts on, in declared order.
    "turnover_route_row",  # [route] int64: the route's position in turnover_rows.
    "turnover_route_node",  # [route] int64: its cell or outside node.
    "turnover_route_outside",  # [route] bool: an outside node (else a cell).
    "turnover_route_production",  # [route] bool: production (else clearance).
)


@dataclass(frozen=True)
class Route:
    id: str
    species: str
    node: str
    kind: str
    cell: str | None  # The node when it is a cell (keyed by carrier); None for an outside node.


@dataclass(frozen=True)
class Turnover:
    law: str
    species: tuple
    routes: tuple
    templates: tuple


def _rate(value, what):
    if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
        raise ConfigError(f"{LAW_ID}: {what} is a finite rate >= 0")
    return float(value)


def parse_turnover(raw, base):
    _fields(raw, {"law", "species", "routes", "templates"}, "species turnover")
    if raw["law"] != LAW_ID:
        raise ConfigError("Species turnover requires law " + LAW_ID)
    species = common.parse_species(raw["species"], base, LAW_ID, limit=CHARGED_LIMIT)
    listed = {s.id for s in species}
    m = base.model
    cells = {c.id for c in m.cells}
    outside = {c.id: c for c in m.extracellular}
    if type(raw["routes"]) is not list:
        raise ConfigError(f"{LAW_ID} routes require an explicit list")
    routes = []
    for entry in raw["routes"]:
        _fields(entry, {"id", "species", "node", "kind"}, "species turnover route")
        name, kind = identifier(entry["id"]), entry["kind"]
        species_id, node = entry["species"], entry["node"]
        if species_id not in listed:
            raise ConfigError(
                f"{LAW_ID}: route {name} acts on {species_id!r}, not a listed species"
            )
        if kind not in KINDS:
            raise ConfigError(f"{LAW_ID}: a route's kind is one of " + ", ".join(KINDS))
        if node in outside:
            if outside[node].reservoir:
                raise ConfigError(
                    f"{LAW_ID}: route {name} is on a held bath ({node}), whose composition is held"
                )
            if kind == "production":
                raise ConfigError(
                    f"{LAW_ID}: production is a cell's (route {name} is on outside node {node})"
                )
        elif node not in cells:
            raise ConfigError(f"{LAW_ID}: route {name} is on an undeclared node {node!r}")
        routes.append(Route(name, species_id, node, kind, node if node in cells else None))
    if len({r.id for r in routes}) != len(routes):
        raise ConfigError(f"{LAW_ID}: route IDs are unique")
    templates = common.parse_templates(
        raw["templates"],
        routes,
        LAW_ID,
        lambda route, v: (_rate(v, f"template rate of {route.id}"),),
    )
    return Turnover(LAW_ID, species, tuple(routes), templates)


def turnover_to_dict(declaration):
    if type(declaration) is not Turnover or any(type(r) is not Route for r in declaration.routes):
        raise ConfigError("Require explicit immutable species turnover declaration types")
    return dict(
        law=declaration.law,
        species=common.species_to_dict(declaration.species),
        routes=[
            dict(id=r.id, species=r.species, node=r.node, kind=r.kind) for r in declaration.routes
        ],
        templates=[
            dict(template_id=t.template_id, rates={k: v[0] for k, v in t.rates})
            for t in declaration.templates
        ],
    )


def parse_controls(raw, base, declaration):
    def values(route, change):
        _fields(change, {"time", "rate"}, f"{LAW_ID} schedule change")
        return (_rate(change["rate"], f"the rate of route {route.id}"),)

    return common.parse_schedules(
        raw["turnover_controls"], base, declaration.routes, LAW_ID, "turnover_controls", values
    )


def bind(spec, declaration):
    m, x = spec.model, spec.execution
    species = list(m.species_ids)
    rows = [species.index(s.id) for s in declaration.species]
    cells = [c.id for c in m.cells]
    outside = [c.id for c in m.extracellular]
    routes = declaration.routes
    layout = dict(
        turnover_rows=np.asarray(rows, dtype=np.int64),
        turnover_route_row=np.asarray(
            [[s.id for s in declaration.species].index(r.species) for r in routes], dtype=np.int64
        ),
        turnover_route_node=np.asarray(
            [cells.index(r.node) if r.cell is not None else outside.index(r.node) for r in routes],
            dtype=np.int64,
        ),
        turnover_route_outside=np.asarray([r.cell is None for r in routes], dtype=bool),
        turnover_route_production=np.asarray([r.kind == "production" for r in routes], dtype=bool),
    )
    s, n, o = len(species), x.capacity, x.extracellular_capacity
    shapes = dict(species=s, cell_slot=n, extracellular_slot=o)
    state = {k: np.zeros([shapes[a] for a in axes]) for k, axes in STATE_AXES.items()}
    return state, layout


# ------------------------------------------------------------------ the law


def scatter_add(base, index, values, *, xp):
    if xp is jnp:
        return base.at[index].add(values)
    out = np.array(base, copy=True)
    np.add.at(out, index, values)
    return out


def set_rows(full, rows, values, *, xp):
    """full with its listed species rows replaced (the other rows untouched, bit for bit)."""
    if xp is jnp:
        return full.at[rows].set(values)
    out = np.array(full, copy=True)
    out[rows] = values
    return out


def produced_cleared(n, production, clearance, h, *, xp):
    """(produced, cleared) over h from amount n (module docstring): P h and n f + P (h - g)."""
    x = clearance * h
    positive = clearance > 0
    safe = xp.where(positive, clearance, 1.0)
    f = -xp.expm1(-x)
    lag = xp.where(positive, (x + xp.expm1(-x)) / safe, 0.0)  # h - g >= 0.
    return production * h, n * f + production * lag


def net_change(n, production, clearance, h, *, xp):
    """n' - n = (P/k - n) f over h (k > 0), formed directly: no difference of gross bookings."""
    return (production / clearance - n) * -xp.expm1(-(clearance * h))


def _node_update(increment, anchor, volume, mask, production, clearance, h, temperature, *, xp):
    """One node kind's update on the operator's rows: (increment', produced, cleared, work,
    magnitude, touched, valid), every per-element output zero or unchanged where untouched. The
    moved amount is produced - cleared where k h <= NET_EXPONENT and net_change where k h exceeds
    it (the module docstring); the choice and the net read the rates, h and n only, and the net
    branch reads k = 1 where it is not taken."""
    touched = mask[None, :] & ((production > 0) | (clearance > 0))
    n = xp.where(mask[None, :], anchor + increment, 1.0)
    produced, cleared = produced_cleared(n, production, clearance, h, xp=xp)
    stiff = clearance > NET_EXPONENT / h
    net = net_change(n, production, xp.where(stiff, clearance, 1.0), h, xp=xp)
    moved = xp.where(touched, xp.where(stiff, net, produced - cleared), 0.0)
    new = xp.where(touched, increment + moved, increment)
    after = anchor + new
    valid = xp.all(xp.where(touched, xp.isfinite(after) & (after > 0), True))
    work = adapter.species_chemical_free_energy_pJ(n, moved, volume, temperature, xp=xp)
    magnitude = adapter.species_chemical_magnitude_pJ(n, moved, volume, temperature, xp=xp)
    return (
        new,
        xp.where(touched, produced, 0.0),
        xp.where(touched, cleared, 0.0),
        xp.where(touched, work, 0.0),
        xp.where(touched, magnitude, 0.0),
        touched,
        valid,
    )


def turnover_half_step(state, rate, h, p, *, xp=jnp, labels=None, view=None):
    """(state after h of turnover, every written amount finite and positive); with labels (FR-42,
    D289; static), also its one-way moves (one_way_moves). view (FR-65; static): the reader view
    the composite passes where an operator changes a field it reads current, whose volumes and
    masks the half-step takes, held over it; None: the declared ones (today's program)."""
    if view is None:
        volume, outside_volume, active, outside_active = (
            p.volume, p.extracellular_volume, p.active, p.outside_active,
        )  # fmt: skip
    else:
        volume, outside_volume, active, outside_active = (
            view.volume, view.extracellular_volume, view.active, view.outside_active,
        )  # fmt: skip
    rows = p.turnover_rows
    k, n, o = rows.shape[0], p.active.size, p.outside_active.size
    row, node = p.turnover_route_row, p.turnover_route_node
    on_cell, on_outside = ~p.turnover_route_outside, p.turnover_route_outside
    production = p.turnover_route_production

    def totals(mask, size):
        return scatter_add(
            xp.zeros((k, size)), (row, xp.where(mask, node, 0)), xp.where(mask, rate, 0.0), xp=xp
        )

    produce = totals(on_cell & production, n)
    clear_cell = totals(on_cell & ~production, n)
    clear_outside = totals(on_outside & ~production, o)
    t = p.temperature
    inc, prod, clr, work, mag, touched, ok_cell = _node_update(
        state.amount_increment[rows],
        p.amount_reference[rows],
        volume,
        active,
        produce,
        clear_cell,
        h,
        t,
        xp=xp,
    )
    finite = outside_active & ~p.reservoir  # Held baths are refused at the definition.
    out_inc, _, out_clr, out_work, out_mag, out_touched, ok_outside = _node_update(
        state.extracellular_amount_increment[rows],
        p.extracellular_amount_reference[rows],
        outside_volume,
        finite,
        xp.zeros((k, o)),
        clear_outside,
        h,
        t,
        xp=xp,
    )
    cell_touched, outside_touched = xp.any(touched, axis=0), xp.any(out_touched, axis=0)
    new = state._replace(
        amount_increment=set_rows(state.amount_increment, rows, inc, xp=xp),
        extracellular_amount_increment=set_rows(
            state.extracellular_amount_increment, rows, out_inc, xp=xp
        ),
        turnover_produced_fmol=set_rows(
            state.turnover_produced_fmol,
            rows,
            xp.where(
                touched,
                state.turnover_produced_fmol[rows] + prod,
                state.turnover_produced_fmol[rows],
            ),
            xp=xp,
        ),
        turnover_cleared_fmol=set_rows(
            state.turnover_cleared_fmol,
            rows,
            xp.where(
                touched, state.turnover_cleared_fmol[rows] + clr, state.turnover_cleared_fmol[rows]
            ),
            xp=xp,
        ),
        turnover_outside_cleared_fmol=set_rows(
            state.turnover_outside_cleared_fmol,
            rows,
            xp.where(
                out_touched,
                state.turnover_outside_cleared_fmol[rows] + out_clr,
                state.turnover_outside_cleared_fmol[rows],
            ),
            xp=xp,
        ),
        turnover_work_pJ=xp.where(
            cell_touched,
            state.turnover_work_pJ + species_sum(work, xp=xp, barrier=ROW_BARRIER),
            state.turnover_work_pJ,
        ),
        turnover_outside_work_pJ=xp.where(
            outside_touched,
            state.turnover_outside_work_pJ + species_sum(out_work, xp=xp, barrier=ROW_BARRIER),
            state.turnover_outside_work_pJ,
        ),
        turnover_energy_magnitude_pJ=xp.where(
            cell_touched,
            state.turnover_energy_magnitude_pJ + species_sum(mag, xp=xp, barrier=ROW_BARRIER),
            state.turnover_energy_magnitude_pJ,
        ),
        turnover_outside_energy_magnitude_pJ=xp.where(
            outside_touched,
            state.turnover_outside_energy_magnitude_pJ
            + species_sum(out_mag, xp=xp, barrier=ROW_BARRIER),
            state.turnover_outside_energy_magnitude_pJ,
        ),
    )
    flowing = xp.any(rate > 0)  # No positive rate: select the start state (bitwise idle).
    selected = type(state)(*(xp.where(flowing, a, b) for a, b in zip(new, state, strict=True)))
    valid = ok_cell & ok_outside & _own_valid(selected, xp=xp)
    if labels is None:
        return selected, valid
    moves = one_way_moves(rows, (prod, clr, out_clr), labels, xp=xp)
    return selected, valid, tuple(xp.where(flowing, m, 0.0) for m in moves[:2]) + ((),)


def one_way_moves(rows, booked, labels, *, xp):
    """(out [m, node], into [m, label, node], ()) of the labelled rows over a half-step (FR-42's
    interface, operators/contract.py; the node axis the cells, then the outside nodes): out the
    clearance booked, into the production booked, at the arrival label. booked: (produced,
    cleared) [turnover rows, cell] and cleared [turnover rows, outside node], zero where untouched.
    Into minus out is each row's booked move, at rounding."""
    produced, cleared, outside_cleared = booked
    label_rows, arrival = labels
    match = rows[None, :] == xp.asarray(label_rows)[:, None]  # [m, turnover rows]
    own, at = xp.any(match, axis=1)[:, None], xp.argmax(match, axis=1)

    def pick(values):
        return xp.where(own, values[at], 0.0)

    out = xp.concatenate((pick(cleared), pick(outside_cleared)), axis=1)
    made = xp.concatenate((pick(produced), xp.zeros_like(pick(outside_cleared))), axis=1)
    return out, arrival[:, :, None] * made[:, None, :], ()


def _own_valid(state, *, xp):
    valid = xp.asarray(True)
    for name in (
        "turnover_produced_fmol",
        "turnover_cleared_fmol",
        "turnover_outside_cleared_fmol",
        "turnover_energy_magnitude_pJ",
        "turnover_outside_energy_magnitude_pJ",
    ):
        value = getattr(state, name)
        valid &= xp.all(xp.isfinite(value)) & xp.all(value >= 0)
    for name in ("turnover_work_pJ", "turnover_outside_work_pJ"):
        valid &= xp.all(xp.isfinite(getattr(state, name)))
    return valid


def turnover_domain_valid(state, p, *, xp):
    """Its own fields (finite, signed as booked, zero on padding) and its species rows' amounts
    (finite and positive at active cells and finite outside nodes)."""
    valid = _own_valid(state, xp=xp)
    rows = p.turnover_rows
    for name in ("turnover_produced_fmol", "turnover_cleared_fmol", "turnover_work_pJ"):
        value = getattr(state, name)
        mask = p.active if value.ndim == 1 else p.active[None, :]
        valid &= xp.all(xp.where(mask, True, value == 0))
    finite = p.outside_active & ~p.reservoir
    for name in ("turnover_outside_cleared_fmol", "turnover_outside_work_pJ"):
        value = getattr(state, name)
        mask = finite if value.ndim == 1 else finite[None, :]
        valid &= xp.all(xp.where(mask, True, value == 0))
    cells = p.amount_reference[rows] + state.amount_increment[rows]
    nodes = p.extracellular_amount_reference[rows] + state.extracellular_amount_increment[rows]
    valid &= xp.all(xp.where(p.active[None, :], xp.isfinite(cells) & (cells > 0), True))
    valid &= xp.all(xp.where(finite[None, :], xp.isfinite(nodes) & (nodes > 0), True))
    return valid


# ------------------------------------------------------------------ the operator


def key_of(route):
    return (route.species, route.kind)


def outside_route_nodes(spec, declaration):
    """The outside nodes its routes act at, by index into the definition's extracellular list,
    in increasing order: the only outside nodes whose volume and anchors it reads (FR-65)."""
    index = {c.id: i for i, c in enumerate(spec.model.extracellular)}
    return tuple(sorted({index[r.node] for r in declaration.routes if r.cell is None}))


def check_anchor_providers(spec, declaration):
    """FR-65 §3.1 (i), the anchor guard. It reads an outside node's anchor as declared (a
    reference read: n = anchor + increment at the finite nodes it clears), which holds while no
    operator changes the anchor there. So a provider of extracellular_amount_reference whose change
    reaches one of its outside route nodes is refused: an unscoped change reaches every node
    (insertion@1's), a scoped one the slots its changed_slots names (the bath schedule's held baths,
    where no route of this operator acts). A closer pads only closed nodes, where it writes nothing,
    and the composite refuses an anchor provider beside a closer."""
    nodes = set(outside_route_nodes(spec, declaration))
    if not nodes:
        return
    ids = [c.id for c in spec.model.extracellular]
    name = "extracellular_amount_reference"
    for op, other, _ in composite_spec.entries(spec):
        if op.LAW_ID == LAW_ID or name not in op.VIEW_FIELDS:
            continue
        reached = (
            {int(k) for k in op.changed_slots(spec, other).get(name, ())}
            if op.view_change(name).scoped
            else set(range(len(ids)))
        )
        shared = sorted(nodes & reached)
        if shared:
            route = next(
                r for r in declaration.routes if r.cell is None and ids.index(r.node) in shared
            )
            raise ConfigError(
                f"{LAW_ID}: {op.LAW_ID} changes the outside anchors at "
                f"{', '.join(ids[k] for k in shared)}, where route {route.id} clears; turnover "
                "reads an outside node's anchor as declared (FR-65's anchor guard), so it acts "
                "beside this provider at cells only"
            )


class ScheduledSpeciesTurnover(Operator):
    LAW_ID = LAW_ID
    IDENTITY_ROLE = "author"  # Species registry (D176): it declares its species.
    ROW_MOVES = "conversion"  # FR-43 part 3: production and clearance at its routes' nodes.
    STEP_ID = STEP_ID
    SPLIT = True
    RK4 = "split"
    STATE_AXES = STATE_AXES
    WORK_FIELDS = ("turnover_work_pJ", "turnover_outside_work_pJ")
    LAYOUT_FIELDS = LAYOUT_FIELDS
    CONTROL_FIELDS = ("turnover_rate",)
    # B1′: production P and clearance k per route, which a rate route may multiply in the
    # half-steps (docs/INVENTORY_COUPLING_DESIGN.md §2.1; the scheduled rate is the maximum).
    ROUTABLE_CONTROLS = MappingProxyType({"turnover_rate": "rate"})
    EXPERIMENT_KEYS = ("turnover_controls",)
    # FR-65 (docs/TURNOVER_CHANGING_VOLUME_DESIGN.md §3.1; option A): its own reads, not
    # species_common's shared list, which exchange, the coupling and the unit producer read. The
    # volumes and masks are current reads at the split (the module docstring); the outside volume
    # only at its outside route nodes (read_slots). The masks are also reference reads at the end
    # (C3): the domain reads the declared slots for existence. The outside anchors are a reference
    # read at the split and at the end, kept true by the anchor guard (check_anchor_providers).
    # membrane_active is not read. Water is the one volume changer admitted at a volume it reads
    # (species_common.check_volume_changers).
    CONFLICTS_VIEW = ()
    VIEW_READS = ("volume", "extracellular_volume", "active", "outside_active")
    SCOPED_READS = MappingProxyType(
        {
            "volume": Read("current", "split"),
            "extracellular_volume": Read("current", "split", scoped=True),
            "active": (Read("current", "split"), Read("reference", "end")),
            "outside_active": (Read("current", "split"), Read("reference", "end")),
            "extracellular_amount_reference": (
                Read("reference", "split"),
                Read("reference", "end"),
            ),
        }
    )
    ENTITY_WRITES = {
        "amount_increment": ("turnover_produced_fmol", "turnover_cleared_fmol"),
        "extracellular_amount_increment": ("turnover_outside_cleared_fmol",),
    }
    # Its layer in the run view (docs/RUN_VIEW_DESIGN.md §3): scheduled rates, prescribed.
    VIEW_LAYERS = ({"id": "turnover", "label": "Species turnover", "representation": "prescribed"},)
    # Its records in the run view (the contract): every accumulator is a total since the start
    # (produced and cleared grow by P h and n f + P (h - g), both >= 0; the magnitudes by absolute
    # terms; the work is a declared work field).
    RECORD_KINDS = {
        "turnover_produced_fmol": "cumulative",
        "turnover_cleared_fmol": "cumulative",
        "turnover_outside_cleared_fmol": "cumulative",
        "turnover_energy_magnitude_pJ": "cumulative",
        "turnover_outside_energy_magnitude_pJ": "cumulative",
    }

    def view_sets(self, spec, declaration):
        """The run view's set of its routes (cells/records/run_view.py; no field has that axis): each with
        the species it carries, its kind and the cell or outside node it acts at."""  # noqa: E501
        routes = declaration.routes
        return {
            "turnover_route": {
                "id": "turnover_route",
                "ids": tuple(r.id for r in routes),
                "holds": "turnover route",
                "carries": tuple(r.species for r in routes),
                "kinds": tuple(r.kind for r in routes),
                "at": tuple({"cell" if r.cell is not None else "outside": r.node} for r in routes),
            }
        }

    # ------------------------------------------------------------ definition

    def parse(self, raw, base, inner_model):
        return parse_turnover(raw, base)

    def to_dict(self, declaration, base):
        return turnover_to_dict(declaration)

    def parse_schedule(self, raw, base, declaration):
        return parse_controls(raw, base, declaration)

    def schedule_to_dict(self, schedule, base, declaration):
        return dict(
            turnover_controls=common.schedules_to_dict(schedule, lambda _, v: dict(rate=v[0]))
        )

    def schedule_times(self, schedule):
        return common.schedule_times(schedule)

    def value_at(self, schedule, time):
        return common.value_at(schedule, time)

    def control_values(self, spec, declaration, schedule, records, indices, times):
        tables = common.route_tables(
            spec, declaration.routes, schedule, declaration.templates, LAW_ID, idle=IDLE
        )
        return (common.control_arrays(tables, times, 1)[..., 0],)

    def routable_elements(self, declaration, field):
        """B1′: turnover_rate's elements are its routes, by route ID, each at its cell (None for
        an outside node), in control order."""
        return tuple((route.id, route.cell) for route in declaration.routes)

    def read_slots(self, spec, declaration):
        """Door S: its outside volume read is at its outside route nodes only; the cells' volumes
        and both masks are read on every slot."""
        return {"extracellular_volume": outside_route_nodes(spec, declaration)}

    def half_step_rows(self, declaration):
        """B1′: each cell route's species at its cell (production and clearance both move it)."""
        return tuple(
            dict.fromkeys((r.species, r.cell) for r in declaration.routes if r.cell is not None)
        )

    def species_identities(self, declaration):
        return declaration.species

    def written_rows(self, spec, declaration):
        """FR-43 part 3: each route's species at its node, a cell or a finite outside node (a route
        on a held bath is refused)."""
        return tuple(dict.fromkeys((r.species, r.node) for r in declaration.routes))

    def production_bound(self, spec, declaration):
        """{(species, cell): fmol/s}: the largest total production of each row, for a consumer's
        bounds (the unit producer's R5, population_unit_turnover.supply_bound; the integer
        population's event rates, integer_unit_population.check_hazard_bound; FR-43 / D315 and
        part 3): each production route's largest scheduled rate over its schedules, summed per
        row. A rate route's factor is at most 1, so the scheduled rate is the maximum."""
        from cells.definitions import pump_composite_spec as composite_spec

        (schedule,) = (s for _, d, s in composite_spec.entries(spec) if d is declaration)
        kind = {r.id: r for r in declaration.routes}
        top = {}
        for s in schedule:
            route = kind[s.route_id]
            if route.kind == "production" and route.cell is not None:
                peak = max(float(v[0]) for _, v in s.changes)
                top[route.id] = max(top.get(route.id, 0.0), peak)
        out = {}
        for route_id, peak in top.items():
            route = kind[route_id]
            key = (route.species, route.cell)
            out[key] = out.get(key, 0.0) + peak
        return out

    def check_definition(self, spec, declaration, schedule, model):
        common.check_species_cap(spec, LAW_ID)
        common.check_identities(spec, LAW_ID, declaration.species)
        common.check_volume_changers(spec, LAW_ID, outside_route_nodes(spec, declaration))
        check_anchor_providers(spec, declaration)
        common.check_templates(spec, declaration.templates, declaration.routes, LAW_ID)
        tables = common.route_tables(
            spec, declaration.routes, schedule, declaration.templates, LAW_ID, idle=IDLE
        )
        common.check_donor_copies(spec, declaration.routes, tables, LAW_ID, key_of)
        common.check_node_onsets(spec, declaration.routes, tables, LAW_ID)

    def batch_signature(self, declaration):
        """The static route structure; identities and rates are not part of it."""
        return (
            LAW_ID,
            tuple(s.id for s in declaration.species),
            tuple((r.species, r.node, r.kind) for r in declaration.routes),
        )

    def working_size(self, spec):
        x, s = spec.execution, len(spec.model.species_ids)
        return 8 * (s + 2) * (x.capacity + x.extracellular_capacity)

    def summary(self, spec, declaration, schedule, history):
        return {
            "turnover_law": LAW_ID,
            "turnover_species": common.summary_identities(declaration.species),
            "turnover_routes": {
                r.id: dict(species=r.species, node=r.node, kind=r.kind) for r in declaration.routes
            },
            "turnover_rk4": "exact half-steps around the inner RK4 step",
        }

    # ------------------------------------------------------------ binding

    def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
        return bind(spec, declaration)

    # ------------------------------------------------------------ step parts

    def statically_idle(self, p):
        return p.turnover_route_node.shape[0] == 0

    def half_step(self, state, h, control, p, *, xp, labels=None, view=None):
        """labels (FR-42, D289; static): (rows, arrival); the call then also returns its one-way
        moves. view (FR-65): the reader view the composite passes where an operator changes a
        field it reads current. Without either, today's call."""
        if labels is None:
            return turnover_half_step(state, control.turnover_rate, h, p, xp=xp, view=view)
        return turnover_half_step(
            state, control.turnover_rate, h, p, xp=xp, labels=labels, view=view
        )

    def control_valid(self, control, p, *, xp):
        rate = control.turnover_rate
        return xp.all(xp.isfinite(rate) & (rate >= 0))

    def rates(self, state, control, p, view, *, xp):
        return {k: xp.zeros_like(getattr(state, k)) for k in self.STATE_AXES}, None, None

    def rate_checks(self, state, control, p, valid, *, xp):
        return valid & turnover_domain_valid(state, p, xp=xp)

    def domain_valid(self, state, p, valid, *, xp):
        own = turnover_domain_valid(state, p, xp=xp)
        return own if valid is None else valid & own

    # ------------------------------------------------------------ ledgers

    def ledger_terms(self, result, row, p, *, xp):
        net = row.turnover_cleared_fmol - row.turnover_produced_fmol
        outside = row.turnover_outside_cleared_fmol
        result["local"] = result["local"] + net
        if OUTSIDE_PAIR_KEY in result:
            add_outside_term(result, outside, xp=xp)
        else:
            result["outside"] = result["outside"] + outside
        add_total_term(result, net, xp=xp)
        add_total_term(result, outside, xp=xp)
        result["energy"] = (
            result["energy"]
            - entity_sum(row.turnover_work_pJ, axis=None, xp=xp)
            - entity_sum(row.turnover_outside_work_pJ, axis=None, xp=xp)
        )
        return result, {}

    def magnitude_terms(self, magnitudes, row, p, *, xp):
        """Moved amounts in the material ledgers and the absolute terms of every booked work in
        the energy ledger's; every term is zero without turnover, so the bounds are then @3's."""
        cell = row.turnover_produced_fmol + row.turnover_cleared_fmol
        outside = row.turnover_outside_cleared_fmol
        magnitudes[0] = magnitudes[0] + cell
        magnitudes[1] = magnitudes[1] + outside
        magnitudes[2] = (
            magnitudes[2] + entity_sum(cell, axis=1, xp=xp) + entity_sum(outside, axis=1, xp=xp)
        )
        energy = entity_sum(row.turnover_energy_magnitude_pJ, axis=None, xp=xp) + entity_sum(
            row.turnover_outside_energy_magnitude_pJ, axis=None, xp=xp
        )
        magnitudes[6] = energy if magnitudes[6] is None else magnitudes[6] + energy
        return magnitudes
