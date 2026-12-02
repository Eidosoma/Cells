"""Stage A of FR-3's milestone 1: cells.operator.site_occupancy@1's contract fit, in NumPy (no compile).

docs/SITE_OCCUPANCY_DESIGN.md §1, §2, §4.3, §6.2; criteria A1 to A5 in
/mnt/workspaces/Cells/site-occupancy-m1-20261115-01/HANDOFF.md, fixed before any code:
* A1, every refusal of §6.2 fires with its reason;
* A2, the declaration round-trips;
* A3, the binding layout: S = alpha nu N / N_f, B0 = theta0 S, R0 = S - B0, ln(K_d / 1 mM), the
  facing and receiving indices, and the component map against hand-built cases;
* A4, identities are metadata: a catalogue reference or a functional unit changes no binding;
* A5, the contract: check_declarations admits it, the field map has one owner per row and the
  ACCEPTS_WRITES wiring with no writer, and no view, mask or capacitance is provided, so an
  occupancy-only composition has no field inputs (ARCHITECTURE.md: ownership is separate from
  solver invalidation).
"""

import copy
import math

import numpy as np
import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import ConfigError, parse_spec
from cells.models import pump_composite
from cells.models import pump_composite_adapter as adapter
from cells.operators import OPERATORS, species_common
from cells.operators import site_occupancy as so
from cells.operators.contract import check_declarations
from cells.registry.models import get_model
from validation.liquid_routing.retirement import routed as _routed
from validation.tissue import bath_schedule_fixtures as bfx
from validation.tissue import compartment_fixtures as cfx
from validation.tissue import secreted_species_fixtures as fx
from validation.tissue import site_occupancy_fixtures as sfx
from validation.tissue import species_reactions_fixtures as rfx


def world(populations=None, **kwargs):
    return sfx.face_free_sites(populations, **kwargs)


def block(raw):
    return next(op for op in raw["model"]["operators"] if op["law"] == so.LAW_ID)


def changed(raw, edit):
    out = copy.deepcopy(raw)
    edit(out)
    return out


def two_cells(populations, *, replaced=False):
    """Two cells on the bath joined by a gated junction j0; cell_1 replaced at 5 ms if asked."""
    raw = fx.world(
        cells=(("cell_0", 1.0), ("cell_1", 1.0)),
        nodes=(("ecs_0", 1.0),),
        contacts=(("contact_0", "cell_0", "ecs_0"),),
        faces=(),
        junctions=(("j0", "cell_0", "cell_1"),),
        end=0.01,
        trace_mM=sfx.TRACE_mM,
        concentrations_mM=dict(cell_0=1e-3, cell_1=1e-3, ecs_0=1e-3),
    )
    if replaced:
        template = fx.template(raw, "cell_1", "T", s_mM=1e-3)
        raw = fx.with_replacement(raw, [template], [(0.005, "cell_1", "T", "c1_new")])
    return sfx.with_site_occupancy(raw, populations)


# ------------------------------------------------------------------ A1, the refusals


def _pop(**changes):
    return [sfx.population(**changes)]


def _unlisted(raw):
    block(raw)["populations"][0]["ligand"] = "Na"


def _extra_key(raw):
    block(raw)["populations"][0]["colour"] = "red"


def _permeant(raw):
    next(p for p in raw["model"]["membranes"] if p["id"] == "wall_cell_0")["permeability_m_per_s"][
        sfx.LIGAND
    ] = 1e-12


def _schedule(edit):
    def apply(raw):
        edit(raw["experiment"]["site_controls"])

    return apply


REFUSALS = {
    "a charged ligand": (lambda: world(ligands=[sfx.ligand(species="K")]), "neutral species only"),
    "an undeclared ligand": (lambda: world(ligands=[sfx.ligand(species="X")]), "does not declare"),
    "a permeant ligand": (lambda: changed(world(), _permeant), "zero membrane, junction"),
    "a node below the trace": (
        lambda: world(ligands=[sfx.ligand(trace_mM=2e-3)]),
        "below its declared trace",
    ),
    # FR-23 (D244): the bath at the trace, halved at 10 ms, a step the bath schedule's own rule
    # admits (neutral, down, ratio 2): only the sites' trace rule refuses it.
    "a scheduled dose below the trace": (
        lambda: bfx.with_bath_schedule(
            world(), ["bath"], bfx.CARGO, [(bfx.on_grid(0.01, 1e-3), ["bath"], {"cargo": -5e-13})]
        ),
        "scheduled bath bath from 0.01 s, below its declared trace",
    ),
    "a trace above 1e-6 K_d": (
        lambda: world(_pop(k_on=1e7, k_off=1.0)),
        "exceeds 1e-06 K_d",
    ),
    "an unknown patch": (lambda: world(_pop(patch="nope")), "unknown patch"),
    "an unknown contact": (lambda: world(_pop(contact="j9", side="first")), "unknown contact"),
    "a face not outside or inside": (lambda: world(_pop(face="up")), "faces one of"),
    "an outward population facing the held bath": (
        lambda: world(_pop(patch="wall_cell_0", face="outside")),
        "faces the held bath",
    ),
    "copies <= 0": (lambda: world(_pop(copies=0.0)), "copies must be >"),
    "sites per copy not an int": (lambda: world(_pop(sites_per_copy=1.5)), "positive integer"),
    "sites per copy 0": (lambda: world(_pop(sites_per_copy=0)), "positive integer"),
    "alpha 0": (lambda: world(_pop(alpha=0.0)), "lies in \\(0, 1\\]"),
    "alpha above 1": (lambda: world(_pop(alpha=1.5)), "lies in \\(0, 1\\]"),
    "an unlisted ligand": (lambda: changed(world(), _unlisted), "unlisted ligand"),
    "initial occupancy below 0": (lambda: world(_pop(theta0=-0.1)), "lies in \\[0, 1\\]"),
    "initial occupancy above 1": (lambda: world(_pop(theta0=1.1)), "lies in \\[0, 1\\]"),
    "k_on <= 0": (lambda: world(_pop(k_on=0.0)), "k_on must be >"),
    "k_off <= 0": (lambda: world(_pop(k_off=0.0)), "k_off must be >"),
    "k_int < 0": (lambda: world(_pop(k_int=-1.0)), "internalisation rate must be >="),
    "internalisation on an inward patch": (
        lambda: world(_pop(patch="wall_cell_0", face="inside", k_int=0.1)),
        "only an outward-facing patch",
    ),
    "internalisation on a contact": (
        lambda: two_cells([sfx.population("k0", contact="j0", side="first", k_int=0.1)]),
        "only an outward-facing patch",
    ),
    "a destination other than cell": (
        lambda: world(_pop(k_int=0.1, destination="lysosome")),
        "destination is one of",
    ),
    "RK4": (lambda: world(solver="rk4", dt=1e-4, end=1e-3), "refuses RK4"),
    "an unknown key": (lambda: changed(world(), _extra_key), "unknown"),
    "a population twice": (lambda: world([sfx.population(), sfx.population()]), "twice"),
    "a missing route schedule": (
        lambda: changed(world(_pop(k_int=0.1)), _schedule(lambda c: c.pop())),
        "missing",
    ),
    "a schedule not from 0": (
        lambda: changed(world(), _schedule(lambda c: c[0]["schedule"][0].update(time=0.002))),
        "starts at time 0",
    ),
    "a change off the grid": (
        lambda: changed(
            world(),
            _schedule(lambda c: c[0]["schedule"].append(dict(time=0.0015, multiplier=1.0))),
        ),
        "on the clock's grid",
    ),
    "a change beyond the horizon": (
        lambda: changed(
            world(), _schedule(lambda c: c[0]["schedule"].append(dict(time=1.0, multiplier=1.0)))
        ),
        "outside the horizon",
    ),
    "a negative multiplier": (
        lambda: changed(world(), _schedule(lambda c: c[0]["schedule"][0].update(multiplier=-1.0))),
        "must be >= 0",
    ),
    "a schedule for an undeclared route": (
        lambda: changed(
            world(),
            _schedule(
                lambda c: c.append(
                    dict(
                        population="r0",
                        route="internalisation",
                        schedule=[dict(time=0.0, multiplier=1.0)],
                    )
                )
            ),
        ),
        "names no declared route",
    ),
}


# FR-26 (D244, W): cells.operator.site_occupant_replacement@1 on replaced_sites' world (cell_1 replaced at 5 ms
# from template T), with an outward population o1 on contact_1 and an inward i1 on wall_cell_1,
# both on cell_1, and o0 on cell_0's contact_0.
W_POPULATIONS = (
    ("o1", dict(patch="contact_1", theta0=0.5)),
    ("i1", dict(patch="wall_cell_1", face="inside", theta0=0.3)),
    ("o0", dict(patch="contact_0", theta0=0.4)),
)
W_TEMPLATE = {"o1": (0.1, 2.0, None), "i1": (0.9, 0.5, None)}


def w_world(occupants=W_TEMPLATE, *, populations=W_POPULATIONS, **kwargs):
    pops = [sfx.population(pid, **dict(attrs)) for pid, attrs in populations]
    return sfx.replaced_sites(pops, occupants, **kwargs)


def _w_edit(edit):
    def make():
        raw = w_world()
        edit(raw)
        return raw

    return make


def _w_block(raw):
    return next(b for b in raw["model"]["operators"] if b["law"] == so.OCCUPANT_LAW)


def _late_founder_change(raw):
    for c in raw["experiment"]["site_controls"]:
        if c["population"] == "o1":
            c["schedule"].append(dict(time=0.007, multiplier=0.5))


def _donor_copy(raw):
    raw["experiment"]["replacement_events"][0].update(
        newcomer="donor_copy", template=None, donor="cell_0"
    )


def _w_first(raw):
    ops = raw["model"]["operators"]
    w = ops.pop()
    ops.insert(1, w)  # After replacement@1, before the site operator.


REFUSALS.update(
    {
        "W: a template that is not a replacement template": (
            _w_edit(lambda r: _w_block(r)["templates"][0].update(template_id="U")),
            "declares U, not a replacement template",
        ),
        "W: a population not on a slot its newcomers fill": (
            lambda: w_world({**W_TEMPLATE, "o0": (0.2, 1.0, None)}),
            "names o0, not a population on a slot its newcomers fill",
        ),
        "W: a newcomer without an arrival occupancy": (
            lambda: w_world({"o1": (0.1, 2.0, None)}),
            "declares no arrival occupancy for i1",
        ),
        "W: a donor copy onto a slot with populations": (
            _w_edit(_donor_copy),
            "a donor copy onto cell_1, which holds site populations, is version 1.1",
        ),
        "W: an internalisation multiplier without the route": (
            lambda: w_world({**W_TEMPLATE, "o1": (0.1, 2.0, 1.0)}),
            "an internalisation multiplier exactly when it internalises",
        ),
        "W: before the site operator": (
            _w_edit(_w_first),
            "requires cells.operator.site_occupancy@1 before it",
        ),
        "W: without replacement@1": (
            lambda: sfx.with_occupant(
                sfx.face_free_sites([sfx.population("r0")]), {"T": {"r0": (0.1, 1.0, None)}}
            ),
            "requires cells.operator.scheduled_cell_replacement@1 before it",
        ),
        "W: an empty newcomer": (
            lambda: w_world({**W_TEMPLATE, "o1": (0.0, 2.0, None)}),
            "occupancy of o1 lies in \\(0, 1\\) in version 1",
        ),
        "W: a full newcomer": (
            lambda: w_world({**W_TEMPLATE, "i1": (1.0, 0.5, None)}),
            "occupancy of i1 lies in \\(0, 1\\) in version 1",
        ),
        "W: a newcomer within the capacity's rounding of empty": (
            lambda: w_world({**W_TEMPLATE, "o1": (1e-17, 2.0, None)}),
            "occupancy 1e-17 of o1 leaves its bound sites within 4 ulps of its capacity",
        ),
        "W: a newcomer within the capacity's rounding of full": (
            lambda: w_world({**W_TEMPLATE, "i1": (1 - 2**-53, 0.5, None)}),
            "of i1 leaves its free sites within 4 ulps of its capacity",
        ),
        "W: a founder's change after its death": (
            _w_edit(_late_founder_change),
            "changes at 0.007 s, after its founder's death at 0.005 s",
        ),
    }
)


# FR-45: shared site sets (D327; FR-45's protocol §1; the lead's rulings of 27 November 2026).
# Invented worlds only. Every refusal of version 1 is named by the engine's own REFUSALS entry.


def set_world(populations=None, site_sets=None, **kwargs):
    """Q1 and Q2 competing for one set on contact_0's outside face (ecs_0, 1 pL)."""
    pops = (
        [sfx.member("m1", ligand="Q1"), sfx.member("m2", ligand="Q2", k_on=1.1e3, k_off=0.25)]
        if populations is None
        else populations
    )
    kwargs.setdefault("node_mM", {"Q1": 2.4e-3, "Q2": 1.3e-3})
    return sfx.set_world(pops, [sfx.site_set()] if site_sets is None else site_sets, **kwargs)


def _replaced_set_world(*, on_slot, occupant=False):
    """sfx.two_cell_set_world: cell_1 replaced at 5 ms, the set on its slot or off it; W too."""
    raw = sfx.two_cell_set_world(on_slot=on_slot)
    return sfx.with_occupant(raw, {"T": {"m1": (0.35, 1.0, None)}}) if occupant else raw


def _sets(edit):
    def build():
        raw = set_world()
        edit(block(raw))
        return raw

    return build


def _private_q2_internalising():
    pop = sfx.population("i0", patch="contact_0", k_on=8e2, k_off=0.65, k_int=0.5)
    pop["ligand"] = "Q2"
    return set_world([sfx.member("m1", ligand="Q1"), sfx.member("m2", ligand="Q2"), pop])


def _sparse_field():
    raw = set_world()
    raw["execution"]["field_solver"] = (
        "cells.solver.sparse_capacitive_reduction_gauged_damped_newton@1"
    )
    return raw


REFUSALS.update(
    {
        "FR-45: an empty site_sets list": (
            _sets(lambda b: b.update(site_sets=[])),
            "non-empty list; a declaration without shared sets leaves site_sets out",
        ),
        "FR-45: a member on an undeclared set": (
            lambda: set_world([sfx.member("m1", ligand="Q1"), sfx.member("m2", "nowhere")]),
            so.SET_UNKNOWN,
        ),
        "FR-45: a member without site_sets": (
            _sets(lambda b: b.pop("site_sets")),
            so.SET_UNKNOWN,
        ),
        "FR-45: a member that internalises": (
            lambda: set_world(
                [sfx.member("m1", ligand="Q1"), sfx.member("m2", ligand="Q2", k_int=0.3)]
            ),
            so.INTERNALISATION_BESIDE_SETS,
        ),
        "FR-45: internalisation elsewhere beside a set": (
            _private_q2_internalising,
            f"{so.INTERNALISATION_BESIDE_SETS}: population i0 internalises",
        ),
        "FR-45: a set of one population": (
            lambda: set_world([sfx.member("m1", ligand="Q1")]),
            so.SET_TOO_FEW,
        ),
        "FR-45: a set no population names": (
            lambda: set_world(None, [sfx.site_set(), sfx.site_set("spare")]),
            so.SET_TOO_FEW,
        ),
        "FR-45: one ligand twice on a set": (
            lambda: set_world([sfx.member("m1", ligand="Q1"), sfx.member("m2", ligand="Q1")]),
            so.SET_LIGAND_TWICE,
        ),
        "FR-45: initial occupancies over 1 on a set": (
            lambda: set_world(
                [
                    sfx.member("m1", ligand="Q1", theta0=0.7),
                    sfx.member("m2", ligand="Q2", theta0=0.45),
                ]
            ),  # fmt: skip
            so.SET_OVERFULL,
        ),
        "FR-45: a set ID declared twice": (
            lambda: set_world(None, [sfx.site_set(), sfx.site_set()]),
            so.SET_NAMED_TWICE,
        ),
        "FR-45: a set ID a private population takes": (
            lambda: set_world(
                [
                    sfx.member("m1", ligand="Q1"),
                    sfx.member("m2", ligand="Q2"),
                    dict(
                        sfx.population("lattice", face="inside", k_on=8e2, k_off=0.65), ligand="Q2"
                    ),
                ]
            ),  # fmt: skip
            so.SET_NAMED_TWICE,
        ),
        "FR-45: a set facing the held bath": (
            lambda: set_world(None, [sfx.site_set(patch="wall_cell_0")]),
            "site set lattice faces a held bath",
        ),
        "FR-45: a shared set on a replaced slot": (
            lambda: _replaced_set_world(on_slot=True),
            so.SET_ON_REPLACED_SLOT,
        ),
        "FR-45: W beside site sets": (
            lambda: _replaced_set_world(on_slot=False, occupant=True),
            so.OCCUPANT_BESIDE_SETS,
        ),
        "FR-45: an operator not admitted beside sets": (
            lambda: rcfx_with_coupling_v1(set_world()),
            f"{so.PARTNER_BESIDE_SETS}: cells.operator.species_regulated_availability@1",
        ),
        "FR-45: the sparse field beside sets": (
            _sparse_field,
            f"{so.OPTION_BESIDE_SETS}: the field solver",
        ),
        # The trace rule per ligand (the note's §15): the second member's ligand dosed or washed
        # below its trace, each a step its own operator admits.
        "FR-45: a scheduled dose of a member's ligand below its trace": (
            lambda: bfx.with_bath_schedule(
                set_world(dt=1e-3),
                ["bath"],
                {"q2": {"Q2": 1}},
                [(bfx.on_grid(0.008, 1e-3), ["bath"], {"q2": -5e-13})],
            ),  # fmt: skip
            "scheduled bath bath from 0.008 s, below its declared trace",
        ),
        # D327: the labels stay refused beside sets (the compartments are a partner since FR-49's
        # site pairing: test_fr45_the_partners_beside_sets_parse).
        "FR-45: labels beside sets": (
            lambda: _labelled(set_world()),
            f"{so.PARTNER_BESIDE_SETS}: cells.operator.neutral_arrival_labels@1",
        ),
        # The router's inlet (the wash's buffer, re-declared through the takeover, D437).
        "FR-45: a wash buffer with a member's ligand below its trace": (
            lambda: _wash(set_world(), {"Q1": sfx.SET_TRACE_mM, "Q2": 1.5e-12}),
            "ligand Q2 is declared at 1.5e-12 mM at inlet buffer from 0 s, below its declared "
            "trace",
        ),
    }
)


def _labelled(raw):
    """FR-42's labels on Q1, every share at ecs_0 under one label (an operator law the sets do
    not admit)."""
    out = copy.deepcopy(raw)
    out["model"]["operators"].append(
        dict(
            law="cells.operator.neutral_arrival_labels@1",
            species=[
                dict(id="Q1", labels=["x", "y"], initial=[dict(node="ecs_0", shares={"x": 1.0})])
            ],
        )
    )
    out["experiment"]["label_arrivals"] = []
    return out


def _wash(raw, ligands_mM):
    """raw with ecs_0 washed at 0.01 s on the router (the retired wash's world re-declared through
    the takeover, D437)."""
    from validation.liquid_routing import takeover
    from validation.tissue import wash_schedule_fixtures as wfx

    events = [(0.01, "ecs_0", 0.4, {wfx.TRACER: 3e-12, **ligands_mM})]
    return takeover.router_side(wfx.with_wash(raw, ["ecs_0"], events))


def rcfx_with_coupling_v1(raw):
    """An empty coupling @1 block: an operator law the sets do not admit (FR-45, D327)."""
    from validation.tissue import regulated_availability_fixtures as rf

    return rf.with_coupling(raw, species=[], couplings=[])


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_definition_refusals(name):
    build, message = REFUSALS[name]
    with pytest.raises(ConfigError, match=message):
        parse_spec(build())


def test_populations_on_a_replaced_slot_are_refused_and_elsewhere_admitted():
    """FR-26 (D244, W): a patch population on a replaced slot is admitted with
    cells.operator.site_occupant_replacement@1 and refused without it, naming it; a contact population incident
    to a replaced slot stays refused."""
    inward = sfx.population("w1", patch="wall_cell_1", face="inside")
    with pytest.raises(
        ConfigError, match="its occupants need cells.operator.site_occupant_replacement@1"
    ):
        parse_spec(two_cells([inward], replaced=True))
    parse_spec(sfx.with_occupant(two_cells([inward], replaced=True), {"T": {"w1": (0.2, 1, None)}}))
    on_contact = sfx.population("k0", contact="j0", side="first")
    with pytest.raises(ConfigError, match="a contact population there is refused in version 1"):
        parse_spec(two_cells([on_contact], replaced=True))
    parse_spec(two_cells([sfx.population("w0", patch="wall_cell_0", face="inside")], replaced=True))
    parse_spec(two_cells([on_contact]))  # A contact population, no replacement.


def _w_event(raw, time=0.005):
    """(spec, model, the bound state, p, the control at `time`, the state after the event maps)."""
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [time])))
    after = state
    for op in model.events:
        after, ok = op.event(after, control, p, xp=np)
        assert ok is None or bool(ok)
    return spec, model, state, p, control, after


def _w_energy(spec, model, row, p):
    tol = np.asarray(spec.execution.material_balance_atol_fmol)
    rtol = model.ENERGY_RTOL[spec.execution.solver]
    _, limits = model.ledger_limits(row, p, tol, rtol, steps=1, magnitudes=model.magnitudes(row, p))
    return float(model.inner_balances(row, p)["energy"]), float(limits[6])


def test_w_resets_a_replaced_slots_populations_from_the_newcomers_template():
    """FR-26's event rows (D244, W; NumPy, no world compiled, about 1 s). At t_e the newcomer's
    populations hold B = theta' S and R = S - B, to the anchored increments' ulp; the other
    cell's population and the facing node keep their bits; W's departed is the bound amount
    before and its arrived theta' S; its jump is the owner's own site free energy's change; the
    owner's ledgers close with W's external terms (dropped, the bound ledger misses by arrived -
    departed) and @3's energy ledger with its term, at the event's own step, for a nearly empty
    and a nearly full newcomer of 60 fmol capacity too (theta' of exactly 0 or 1 is refused).
    The multipliers switch from the founder's schedule to the template's at t_e. A count the
    state has not reached refuses the step; nothing more is due at the same control."""
    spec, model, state, p, control, after = _w_event(w_world())
    sites = next(o for o in model.operators if o.LAW_ID == so.LAW_ID)
    w = next(o for o in model.operators if o.LAW_ID == so.OCCUPANT_LAW)
    s = np.asarray(p.site_capacity_fmol)
    before = np.asarray(p.site_bound_anchor_fmol) + np.asarray(state.site_bound_increment_fmol)
    bound = np.asarray(p.site_bound_anchor_fmol) + np.asarray(after.site_bound_increment_fmol)
    free = np.asarray(p.site_free_anchor_fmol) + np.asarray(after.site_free_increment_fmol)
    theta = np.asarray([0.1, 0.9])  # The anchored increments hold them to an ulp or two.
    assert bound[:2] == pytest.approx(theta * s[:2], rel=4 * np.finfo(float).eps, abs=0)
    assert free[:2] == pytest.approx(s[:2] - theta * s[:2], rel=4 * np.finfo(float).eps, abs=0)
    for name, axes in so.STATE_AXES.items():  # o0, on cell_0, keeps its bits.
        if axes in (["site_population"], ["site_set"]):  # FR-45: R is on the set axis.
            assert np.asarray(getattr(after, name))[2] == np.asarray(getattr(state, name))[2]
    ecs = [c.id for c in spec.model.extracellular].index("ecs_0")
    assert (
        np.asarray(after.extracellular_amount_increment)[:, ecs].tobytes()
        == np.asarray(state.extracellular_amount_increment)[:, ecs].tobytes()
    )
    assert np.asarray(after.site_departed_fmol)[:2].tobytes() == before[:2].tobytes()
    assert np.asarray(after.site_arrived_fmol)[:2].tobytes() == (theta * s[:2]).tobytes()
    g0, _ = so.site_energy(state, p, xp=np)
    g1, _ = so.site_energy(after, p, xp=np)
    jump = float(np.sum(after.site_replacement_free_energy_pJ))
    assert jump == pytest.approx(g1 - g0, rel=1e-12, abs=1e-18)
    ledgers = model._own_ledgers(sites, after, p, xp=np)
    assert not np.any(ledgers["site_bound_entity"]) and not np.any(ledgers["site_moiety_entity"])
    planted = sites.own_ledgers(after, p, xp=np)["site_bound_entity"]  # W's term dropped.
    expected = np.asarray(after.site_arrived_fmol) - np.asarray(after.site_departed_fmol)
    assert planted.tobytes() == expected.tobytes() and np.any(planted)
    residual, bound_e = _w_energy(spec, model, after, p)
    assert abs(residual) <= 1e-3 * bound_e
    assert abs(residual + jump) > 1e3 * bound_e  # Without W's term the ledger fails.
    assert np.asarray(control.site_binding_multiplier).tolist() == [2.0, 0.5, 1.0]
    early = cs.control_values(spec, [0.004])
    names = list(model.CONTROL_TYPE._fields)
    assert early[names.index("site_binding_multiplier")][0].tolist() == [1.0, 1.0, 1.0]
    again, ok = w.event(after, control, p, xp=np)
    assert ok and all(
        np.asarray(x).tobytes() == np.asarray(y).tobytes()
        for x, y in zip(again, after, strict=True)
    )
    stale = control._replace(site_replacement_count=control.site_replacement_count + 1)
    assert not bool(w.event(state, stale, p, xp=np)[1])
    theta = np.asarray(control.site_arrival_occupancy).copy()
    theta[0] = (
        1e-17  # Below o1's anchor rounding: the definition refuses it; the event fails closed.
    )
    assert not bool(w.event(state, control._replace(site_arrival_occupancy=theta), p, xp=np)[1])
    big = (("o1", dict(patch="contact_1", theta0=0.5, copies=60 * so.SITES_PER_FMOL, alpha=1.0)),)
    for theta_new in (1e-9, 1.0 - 1e-9):
        raw = w_world({"o1": (theta_new, 1.0, None)}, populations=big)
        spec2, model2, _, p2, _, after2 = _w_event(raw)
        residual, bound_e = _w_energy(spec2, model2, after2, p2)
        assert np.isfinite(residual) and abs(residual) <= bound_e, (theta_new, residual, bound_e)


def test_internalisation_from_a_compartment_is_refused():
    raw = world(_pop(k_int=0.1))
    raw = cfx.with_compartments(raw, [cfx.compartment()])
    with pytest.raises(ConfigError, match="internalises from compartment"):
        parse_spec(raw)


def test_identities_must_agree_with_d150_in_either_order():
    raw = world()
    catalogue = dict(catalogue="uniprot", entry="P00001")
    other = fx.identity(catalogue=catalogue, evidence="model")
    exchanged = fx.with_exchange(
        raw,
        [("sec", "contact_0", "export", "first_order")],
        [("sec", "cell_0", [(0.0, 0.1)])],
        species=other,
    )
    with pytest.raises(ConfigError, match="another identity"):
        parse_spec(exchanged)
    first = copy.deepcopy(exchanged)
    ops = first["model"]["operators"]
    first["model"]["operators"] = [ops[1], ops[0]]
    with pytest.raises(ConfigError, match="another identity"):
        parse_spec(first)
    agreeing = copy.deepcopy(exchanged)
    block(agreeing)["species"] = [sfx.ligand(catalogue=catalogue, evidence="model")]
    parse_spec(agreeing)


def test_identities_must_agree_with_d152_in_either_order():
    """D152's reaction network declares S with a catalogue reference; the sites declare S without
    one (refused), or with the same one (admitted), with either operator first."""
    tag = dict(catalogue=dict(catalogue="uniprot", entry="P00001"), evidence="model")
    raw = rfx.enzyme_network()
    network = next(op for op in raw["model"]["operators"] if op["law"] == rfx.REACTIONS)
    next(s for s in network["species"] if s["id"] == sfx.LIGAND).update(tag)
    sited = sfx.with_site_occupancy(raw, [sfx.population("out")])
    agreeing = copy.deepcopy(sited)
    block(agreeing)["species"] = [sfx.ligand(**tag)]
    for first in (False, True):
        refused, admitted = copy.deepcopy(sited), copy.deepcopy(agreeing)
        if first:
            for spec in (refused, admitted):
                spec["model"]["operators"].reverse()
        with pytest.raises(
            ConfigError, match="another identity than cells.operator.local_species_reactions@1"
        ):
            parse_spec(refused)
        parse_spec(admitted)


def test_the_stationary_analysis_does_not_admit_the_composite():
    from cells.analysis import stationary

    with pytest.raises(ConfigError, match="not cells.model.resolved_pump_composite@1"):
        stationary.problem(parse_spec(world()))


def test_the_species_cap_is_checked(monkeypatch):
    """Its call to the cap (1,024 since FR-43 / D315), set to 16 here so the world stays small."""
    monkeypatch.setattr(species_common, "MAX_SPECIES", 16)
    raw = world()
    for k in range(13):  # 4 + 13 = 17 species.
        name = f"N{k}"
        raw["model"]["species"].append(dict(id=name, valence=0))
        for node in (*raw["model"]["cells"], *raw["model"]["extracellular"]):
            node["initial_amount_fmol"][name] = 1e-3 * node["volume_pL"]
        for patch in raw["model"]["membranes"]:
            patch["permeability_m_per_s"][name] = 0.0
        raw["execution"]["material_balance_atol_fmol"][name] = 1e-10
    with pytest.raises(ConfigError, match="at most 16 species"):
        parse_spec(raw)


STATE, WATER = (
    "cells.operator.membrane_entity_state@1",
    "cells.operator.ideal_osmosis_linear_compliance_water@1",
)
VIEW_REFUSED = {
    "water": (WATER,),
    "insertion@1": (STATE, "cells.operator.scheduled_membrane_insertion@1"),
    "insertion@2": (STATE, "cells.operator.scheduled_membrane_insertion@2"),
    "the partition": (STATE, "cells.operator.isopotential_partition@1"),
    "lumen@1": (
        STATE,
        "cells.operator.scheduled_membrane_insertion@1",
        "cells.operator.restricted_cleft_lumen@1",
    ),
    "lumen@2": (
        STATE,
        "cells.operator.scheduled_membrane_insertion@2",
        "cells.operator.restricted_cleft_lumen@2",
    ),
}


@pytest.mark.parametrize("name", sorted(VIEW_REFUSED))
def test_the_structure_check_refuses_providers_and_closers_of_what_it_reads(name):
    laws = VIEW_REFUSED[name]
    for order in ((*laws, so.LAW_ID), (so.LAW_ID, *laws)):
        errors = pump_composite.structure_errors(adapter, tuple(OPERATORS[k] for k in order))
        # The refusal names the provider or closer itself, not only a law it requires.
        assert any(e.startswith(so.LAW_ID + " reads") and laws[-1] in e for e in errors), (
            order,
            errors,
        )


def test_the_structure_check_admits_its_neighbours():
    for laws in (
        ("cells.operator.scheduled_species_exchange@1",),
        ("cells.operator.scheduled_species_turnover@1",),
        ("cells.operator.local_species_reactions@1",),
        ("cells.operator.species_regulated_availability@1",),
        ("cells.operator.electrode_current_injection@1",),
        ("cells.operator.scheduled_cell_replacement@1",),
        (
            "cells.operator.scheduled_bath_composition@1",
        ),  # FR-23 (D244): both declare their slots (door S).
        (STATE,),
    ):
        for order in ((*laws, so.LAW_ID), (so.LAW_ID, *laws)):
            errors = pump_composite.structure_errors(adapter, tuple(OPERATORS[k] for k in order))
            assert errors == [], (order, errors)


def test_a_bath_dose_beside_occupied_sites_books_the_dose_and_leaves_the_sites():
    """FR-23's acceptance at the event boundary (D244), in NumPy with no compile, about a second.
    The bath schedule's dosed world: the held bath joined by face_0 to the finite node ecs_0, which
    an occupied outward population on cell_0's contact_0 faces, and a x10 dose of the ligand at the
    bath at t_e (a measured step). Admitted with the sites' reads scoped to ecs_0; the event maps at
    t_e book the dose as the held content's change and leave every site field bitwise."""
    t_e, offset = bfx.on_grid(0.02, 1e-3), 9e-3
    raw = bfx.dosed_world(c0=1e-3, trace_mM=sfx.TRACE_mM, end=0.05)
    raw = sfx.with_site_occupancy(raw, [sfx.population("r0", theta0=0.5)])
    spec = parse_spec(
        bfx.with_bath_schedule(raw, ["bath"], bfx.CARGO, [(t_e, ["bath"], {"cargo": offset})])
    )
    sites = next(op for op in OPERATORS.values() if op.LAW_ID == so.LAW_ID)
    outside = [c.id for c in spec.model.extracellular]
    declaration = next(d for op, d, _ in cs.entries(spec) if op.LAW_ID == so.LAW_ID)
    assert sites.read_slots(spec, declaration) == dict.fromkeys(
        so.SiteOccupancy.SCOPED_READS, (outside.index("ecs_0"),)
    )
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [t_e])))
    after = state
    for op in model.events:
        after, ok = op.event(after, control, p, xp=np)
        assert ok is None or bool(ok)
    for name in so.STATE_AXES:  # Occupied sites keep their bound material across the event.
        assert (
            np.asarray(getattr(after, name)).tobytes() == np.asarray(getattr(state, name)).tobytes()
        )
    s, bath = list(spec.model.species_ids).index(fx.SPECIES), outside.index("bath")
    change = (
        np.asarray(after.bath_held_amount_fmol)[s, bath]
        - np.asarray(state.bath_held_amount_fmol)[s, bath]
    )
    dose = np.asarray(after.bath_dose_fmol)[s, bath]
    assert dose == change  # The bath records the dose: its held content's change, bit for bit.
    assert dose == pytest.approx(
        spec.model.extracellular[bath].volume_pL * offset, rel=1e-15, abs=0
    )


# ------------------------------------------------------------------ A2 to A4


def test_the_declaration_round_trips():
    spec = parse_spec(world([sfx.population(k_int=0.1, theta0=0.2), sfx.population("r1")]))
    assert parse_spec(cs.to_dict(spec)) == spec


def layout(raw):
    spec = parse_spec(raw)
    _, p = get_model(spec.model).initial_values(spec)
    return spec, p


def test_the_binding_layout():
    pops = [
        sfx.population("o", copies=2e5, sites_per_copy=3, alpha=0.25, theta0=0.4, k_int=0.2),
        sfx.population("i", patch="wall_cell_0", face="inside", k_on=2e3, k_off=0.5),
    ]
    spec, p = layout(world(pops))
    s = np.asarray(p.site_capacity_fmol)
    assert s[0] == 0.25 * 3 * 2e5 / so.SITES_PER_FMOL
    assert s[1] == 0.5 * 1 * 1e5 / so.SITES_PER_FMOL
    assert np.asarray(p.site_bound_anchor_fmol)[0] == 0.4 * s[0]
    assert np.asarray(p.site_free_anchor_fmol)[0] == s[0] - 0.4 * s[0]
    assert np.asarray(p.site_standard_RT)[1] == math.log(0.5 / 2e3)
    assert list(np.asarray(p.site_facing_kind)) == [so.OUTSIDE, so.CELL]
    outside = [c.id for c in spec.model.extracellular]
    assert list(np.asarray(p.site_facing_node)) == [outside.index("ecs_0"), 0]
    assert list(np.asarray(p.site_internalises)) == [True, False]
    assert list(np.asarray(p.site_internalisation_rate)) == [0.2, 0.0]
    # R3's readable quantities (FR-24) at the bound state, and theta at saturation: exactly 1 though
    # B exceeds S by rounding there (B + R is S to the moiety's rounding).
    op = OPERATORS[so.LAW_ID]
    state, _ = get_model(spec.model).initial_values(spec)
    q = op.quantities(state, p, xp=np)
    b = np.asarray(p.site_bound_anchor_fmol)
    assert list(q["site_occupied_fraction"]) == list(b / (b + np.asarray(p.site_free_anchor_fmol)))
    assert q["site_occupied_fmol"].tobytes() == b.tobytes() and q["site_capacity_fmol"] is s
    full = state._replace(
        site_free_increment_fmol=-np.asarray(p.site_free_anchor_fmol),
        site_bound_increment_fmol=np.asarray(p.site_free_anchor_fmol) * (1 + 1e-15),
    )
    assert list(op.quantities(full, p, xp=np)["site_occupied_fraction"]) == [1.0, 1.0]


def test_a_contact_population_faces_the_cell_on_its_side():
    """A contact's first side faces the junction's sender, its second the receiver (§1.1); two
    populations on one contact face different cells, so they are two components."""
    pops = [
        sfx.population("k0", contact="j0", side="first"),
        sfx.population("k1", contact="j0", side="second"),
    ]
    spec, p = layout(two_cells(pops))
    cells = [c.id for c in spec.model.cells]
    assert list(np.asarray(p.site_facing_kind)) == [so.CELL, so.CELL]
    assert list(np.asarray(p.site_facing_node)) == [cells.index("cell_0"), cells.index("cell_1")]
    assert list(np.asarray(p.site_internalises)) == [False, False]
    assert list(np.asarray(p.site_component)) == [0, 1]


def test_the_component_map():
    # Two populations sharing a node are one component.
    _, p = layout(world([sfx.population("a"), sfx.population("b")]))
    assert list(np.asarray(p.site_component)) == [0, 0]
    # An outward and an inward population with no internalisation: two components.
    _, p = layout(
        world([sfx.population("a"), sfx.population("b", patch="wall_cell_0", face="inside")])
    )
    assert list(np.asarray(p.site_component)) == [0, 1]
    # Internalisation into the cell joins them.
    pops = [sfx.population("a", k_int=0.1), sfx.population("b", patch="wall_cell_0", face="inside")]
    _, p = layout(world(pops))
    assert list(np.asarray(p.site_component)) == [0, 0]


def test_identities_are_metadata():
    plain = cfx.bindings(world())
    for edit in (
        dict(catalogue=dict(catalogue="uniprot", entry="P00002")),
        dict(unit="site_unit_z"),
    ):
        other = cfx.bindings(world([sfx.population(**edit)]))
        assert cfx.same_bindings(plain, other) == []


# ------------------------------------------------------------------ A5, the contract


def test_the_contract_fit():
    assert check_declarations(so.SiteOccupancy) is so.SiteOccupancy
    spec = parse_spec(world([sfx.population(k_int=0.1)]))
    model = get_model(spec.model)
    state = model.FIELD_MAP["state"]
    for name in so.STATE_AXES:
        assert state[name]["owner"] == so.LAW_ID and state[name]["writers"] == [], name
    assert so.LAW_ID in state["amount_increment"]["writers"]
    assert so.LAW_ID in state["extracellular_amount_increment"]["writers"]
    assert set(so.SiteOccupancy.ACCEPTS_WRITES) == {
        "site_free_increment_fmol",
        "site_bound_increment_fmol",
    }
    assert not so.SiteOccupancy.VIEW_FIELDS and not so.SiteOccupancy.CLOSES
    assert not model.field_inputs  # Occupancy only: no field refresh (D174).


def test_no_population_is_statically_idle():
    spec = parse_spec(world([]))
    model = get_model(spec.model)
    _, p = model.initial_values(spec)
    op = next(o for o in model.operators if o.LAW_ID == so.LAW_ID)
    assert op.statically_idle(p)


# ------------------------------------------------------------------ FR-28: a node's own sites


def _node_sites_refusals():
    """FR-28's refusals (D268, option A; docs/NODE_SURFACE_SITES_DESIGN.md §7), each a world."""
    from validation.tissue import wash_schedule_fixtures as wfx

    def edited(edit):
        raw = wfx.well(wall="node")
        sites = next(o for o in raw["model"]["operators"] if o["law"] == so.LAW_ID)
        edit(next(q for q in sites["populations"] if q["id"] == "wall_sites"))
        return raw

    def internalising(q):
        q["internalisation"] = dict(rate_per_s=0.01, destination="cell")

    return {
        "a held bath": (lambda: edited(lambda q: q.update(owner=dict(node="bath"))), "held bath"),
        "an unknown node": (
            lambda: edited(lambda q: q.update(owner=dict(node="pond"))),
            "is unknown",
        ),
        "a cell as a node": (
            lambda: edited(lambda q: q.update(owner=dict(node="specimen"))),
            "is a cell, whose sites sit on its patches",
        ),
        "a face beside the node": (
            lambda: edited(lambda q: q.update(owner=dict(node="well", face="outside"))),
            "no face or side beside it",
        ),
        "an internalisation route": (
            lambda: edited(internalising),
            "only an outward-facing patch population may",
        ),
    }


def test_a_nodes_own_sites_are_the_stand_ins_layout_and_round_trip():
    """FR-28 (D268, option A; host only, about 1 s): the review's well with its wall owned by the
    node, against the same well with the review's stand-in cell. Every site layout array is
    bitwise the same, since the layout reads the facing pool, never the owner; the declaration
    round-trips; the summary records the owner kind node; the population belongs to no cell. Each
    refusal of the note's §7 fires, @2's included."""
    from validation.tissue import wash_schedule_fixtures as wfx

    node, stand_in = (parse_spec(wfx.well(wall=w)) for w in ("node", "stand-in"))
    for spec in (node, stand_in):
        assert parse_spec(cs.to_dict(spec)) == spec
    p_node = get_model(node.model).initial_values(node)[1]
    p_stand = get_model(stand_in.model).initial_values(stand_in)[1]
    fields = [f for f in type(p_node)._fields if f.startswith("site_")]
    assert len(fields) > 10
    for f in fields:
        a, b = np.asarray(getattr(p_node, f)), np.asarray(getattr(p_stand, f))
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), f
    sites = next(d for o, d, _ in cs.entries(node) if o.LAW_ID == so.LAW_ID)
    wall = next(q for q in sites.populations if q.id == "wall_sites")
    assert (wall.owner_kind, wall.owner_id, wall.facing) == ("node", "well", so.SURFACE)
    assert so.population_cell(node.model, wall) is None
    owner = next(e for e in so.identity_block(sites)["site_populations"] if e["id"] == "wall_sites")
    assert owner["owner"] == dict(kind="node", id="well", facing=so.SURFACE)
    for build, message in _node_sites_refusals().values():
        with pytest.raises(ConfigError, match=message):
            parse_spec(build())
    from validation.tissue import regulated_availability_fixtures as rf

    raw = wfx.well(wall="node")
    raw = add_turnover_target(raw)
    entry = dict(
        id="c_wall",
        target=dict(operator=fx.TURNOVER, control="turnover_rate", ids=["make_x"],
                    evaluation="target_half_steps", operating_range=[0.0, 1.0]),
        source={"site_population": "wall_sites", "quantity": "occupied_fraction"},
        law="site_fraction", basal=0.1,
    )  # fmt: skip
    raw = rf.with_coupling(raw, species=[], couplings=[entry])
    next(b for b in raw["model"]["operators"] if b["law"] == rf.LAW)["law"] = (
        "cells.operator.species_regulated_availability@2"
    )
    rank = {so.LAW_ID: 0, "cells.operator.species_regulated_availability@2": 1, fx.TURNOVER: 2}
    raw["model"]["operators"].sort(key=lambda b: rank.get(b["law"], -1))
    with pytest.raises(ConfigError, match="a node's own sites, which belong to no cell"):
        parse_spec(raw)


def add_turnover_target(raw):
    """The specimen cell's production of S (route make_x), a target for @2's row above."""
    return fx.with_turnover(raw, [("make_x", "specimen", "production")],
                            [("make_x", "specimen", [(0.0, 1e-9)])])  # fmt: skip


def test_a_nodes_own_sites_are_left_by_a_replacement_at_cell_0(monkeypatch):
    """FR-28's aliasing row (docs/NODE_SURFACE_SITES_DESIGN.md §8; host only, about 1 s). cell_0,
    index 0 (W's padding index), is replaced beside a node-owned wall at ecs_0, the node its
    population o0 faces. After the event maps at t_e:
    - o0 is reset to its template, within W's 4 ulps;
    - the wall's R and B are bitwise unchanged, and its departed, arrived and jump entries are 0;
    - the summed departed is o0's B before the event, so it excludes the wall;
    - the owner's bound ledger closes with W's terms.
    Planted, the wall read as cell_0's (site_replaced true at its padding index 0): the event resets
    it and books its B as departed."""
    pops = [sfx.population("o0", patch="contact_0", theta0=0.4),
            sfx.population("wall", node="ecs_0", theta0=0.5)]  # fmt: skip
    raw = sfx.replaced_sites(pops, {"o0": (0.9, 1.0, None)}, slot="cell_0")
    spec, model, state, p, control, after = _w_event(raw)
    w_index, o_index = 1, 0
    bound0 = np.asarray(p.site_bound_anchor_fmol) + np.asarray(state.site_bound_increment_fmol)
    bound1 = np.asarray(p.site_bound_anchor_fmol) + np.asarray(after.site_bound_increment_fmol)
    capacity = np.asarray(p.site_capacity_fmol)
    assert bound1[o_index] == pytest.approx(0.9 * capacity[o_index], rel=4 * np.finfo(float).eps)
    for name in ("site_bound_increment_fmol", "site_free_increment_fmol"):
        assert (
            np.asarray(getattr(after, name))[w_index] == np.asarray(getattr(state, name))[w_index]
        )
    for name in ("site_departed_fmol", "site_arrived_fmol", "site_replacement_free_energy_pJ"):
        assert np.asarray(getattr(after, name))[w_index] == 0.0
    assert float(np.sum(np.asarray(after.site_departed_fmol))) == bound0[o_index]
    sites = next(o for o in model.operators if o.LAW_ID == so.LAW_ID)
    ledgers = model._own_ledgers(sites, after, p, xp=np)
    assert not np.any(ledgers["site_bound_entity"]) and not np.any(ledgers["site_moiety_entity"])
    planted = p._replace(site_replaced=np.asarray(p.site_replaced).copy())
    planted.site_replaced[w_index] = True
    again = state
    for op in model.events:
        again, _ = op.event(again, control, planted, xp=np)
    assert np.asarray(again.site_departed_fmol)[w_index] == bound0[w_index] != 0.0


# ------------------------------------------------------------------ FR-45: shared site sets
#
# The design note's §16.1 rows (fr44-45-design-20261123/DESIGN.md), on invented worlds only, in
# NumPy with no compile: the static switch, the set axis, the two paths' twin, the free-site root
# as the scheme's fixed point and its relaxation, third order at fixed concentrations, the summed
# stage condition and its report, the booked heat against a 50-digit -dG, and the wash's event map.


def _numpy(tree):
    return type(tree)(*(np.asarray(v) for v in tree))


def _bound(raw, time=0.0):
    """(spec, state, layout, control at `time`), host side."""
    spec = parse_spec(raw)
    state, p = get_model(spec.model).initial_values(spec)
    controls = cs.control_values(spec, [time])
    return spec, _numpy(state), _numpy(p), type(controls)(*(np.asarray(v[0]) for v in controls))


def _sets_of(spec):
    return next(d for op, d, _ in cs.entries(spec) if op.LAW_ID == so.LAW_ID)


def test_fr45_a_world_without_sets_keeps_its_declaration_layout_and_fraction():
    own = dict(sfx.population("own", k_on=8e2, k_off=0.65, copies=2e5, theta0=0.15), ligand="Q1")
    spec, state, p, _ = _bound(sfx.set_world([own], None, ligands=("Q1",), node_mM={"Q1": 1.4e-3}))
    declaration = _sets_of(spec)
    assert declaration.site_sets == () and so.SITE_SETS_KEY not in so.occupancy_to_dict(declaration)
    for name in (
        "site_set_of",
        "site_set_capacity_fmol",
        "site_set_facing_kind",
        "site_set_facing_node",
    ):
        assert getattr(p, name).shape == (0,), name  # The static switch: today's path.
    assert state.site_free_increment_fmol.shape == p.site_capacity_fmol.shape
    q = OPERATORS[so.LAW_ID].quantities(state, p, xp=np)
    free = p.site_free_anchor_fmol + state.site_free_increment_fmol
    bound = p.site_bound_anchor_fmol + state.site_bound_increment_fmol
    assert np.array_equal(q["site_occupied_fraction"], bound / (free + bound))


def test_fr45_the_set_axis_its_layout_and_its_round_trip():
    pops = [sfx.member("m1", ligand="Q1", theta0=0.25), sfx.member("m2", ligand="Q2", theta0=0.45),
            dict(sfx.population("own", patch="contact_0", face="inside", copies=2e5, k_on=8e2,
                 k_off=0.65), ligand="Q3")]  # fmt: skip
    raw = set_world(pops, ligands=("Q1", "Q2", "Q3"), cell_mM={"Q3": 3e-3})
    spec, state, p, _ = _bound(raw)
    declaration = _sets_of(spec)
    assert [key for key, _, _ in so.set_axis(declaration)] == ["lattice", "own"]
    assert p.site_set_of.tolist() == [0, 0, 1]
    s = 0.5 * 1 * 3e5 / so.SITES_PER_FMOL
    s_own = 0.5 * 1 * 2e5 / so.SITES_PER_FMOL
    assert p.site_set_capacity_fmol.tolist() == [s, s_own]
    assert p.site_capacity_fmol.tolist() == [s, s, s_own]
    assert p.site_bound_anchor_fmol.tolist() == [0.25 * s, 0.45 * s, 0.0]
    assert p.site_free_anchor_fmol.tolist() == [s - math.fsum([0.25 * s, 0.45 * s]), s_own]
    assert p.site_set_facing_kind.tolist() == [so.OUTSIDE, so.CELL]
    assert state.site_free_increment_fmol.shape == (2,)
    again = parse_spec(spec.to_dict())
    assert again.to_dict() == spec.to_dict() and _sets_of(again) == declaration
    op = OPERATORS[so.LAW_ID]
    assert op.batch_signature(declaration)[-1] == (("lattice", (0, 1)), ("own", (2,)))
    assert op.summary(spec, declaration, None, None)["site_sets"][0]["populations"] == ["m1", "m2"]
    sets = op.view_sets(spec, declaration)
    assert sets["site_set"]["ids"] == ("lattice", "own")
    assert sets["site_set"]["at"] == ({"membrane": "contact_0"}, {"membrane": "contact_0"})


def test_fr45_the_general_path_on_private_sets_is_todays_within_two_ulps():
    """The two paths' twin: today's half-step against the general one, its set map forced on a
    world whose sets are all private (two populations of one ligand, from a disequilibrium)."""
    pops = [dict(sfx.population("a", copies=1e5, theta0=0.15, k_on=8e2, k_off=0.65), ligand="Q1"),
            dict(sfx.population("b", patch="contact_0", face="inside", copies=2e5, theta0=0.6,
                                k_on=3.2e3, k_off=2.2), ligand="Q1")]  # fmt: skip
    raw = sfx.set_world(pops, None, ligands=("Q1",), node_mM={"Q1": 1.4e-3}, cell_mM={"Q1": 0.8e-3})
    spec, state, p, control = _bound(raw)
    n = p.site_capacity_fmol.shape[0]
    forced = p._replace(site_set_of=np.arange(n, dtype=np.int64),
                        site_set_capacity_fmol=p.site_capacity_fmol,
                        site_set_facing_kind=p.site_facing_kind,
                        site_set_facing_node=p.site_facing_node)  # fmt: skip
    mb, mi = control.site_binding_multiplier, control.site_internalisation_multiplier
    today, general = state, state
    for _ in range(5):
        today, ok = so.site_half_step(today, mb, mi, 5e-4, p, xp=np)
        general, ok2 = so.site_half_step(general, mb, mi, 5e-4, forced, xp=np)
        assert bool(ok) and bool(ok2)
    for name in ("amount_increment", "extracellular_amount_increment", "site_free_increment_fmol",
                 "site_bound_increment_fmol"):  # fmt: skip
        a, b = np.asarray(getattr(today, name)), np.asarray(getattr(general, name))
        scale = np.maximum(np.abs(a), np.finfo(float).tiny)
        assert np.all(np.abs(a - b) <= 2 * np.spacing(scale)), name
    # The heat is a short sum of larger terms booked in another order (per node, not per pool):
    # within 2 ulps of the terms' summed magnitude, which the step books beside it.
    terms = float(np.sum(today.site_energy_magnitude_pJ))
    for name in ("site_dissipated_energy_pJ", "site_outside_dissipated_energy_pJ"):
        a, b = np.asarray(getattr(today, name)), np.asarray(getattr(general, name))
        assert np.all(np.abs(a - b) <= 2 * np.spacing(terms)), name


def _root(totals, K, S, V):
    """The free-site root of one set with ligands that bind it once, at 50 digits (SPEC's §3.1):
    R + sum N_l R / (K_l V + R) = S, by bisection."""
    from decimal import Decimal, getcontext

    getcontext().prec = 50
    totals, K = [Decimal(x) for x in totals], [Decimal(x) for x in K]
    S, V, lo, hi = Decimal(S), Decimal(V), Decimal(0), Decimal(S)
    for _ in range(200):
        r = (lo + hi) / 2
        if r + sum(n * r / (k * V + r) for n, k in zip(totals, K, strict=True)) > S:
            hi = r
        else:
            lo = r
    r = (lo + hi) / 2
    return r, [n * r / (k * V + r) for n, k in zip(totals, K, strict=True)]


def test_fr45_the_free_site_root_is_the_fixed_point_and_the_relaxation_meets_it():
    k_on, k_off, V = (2e5, 1e5), (40.0, 25.0), 1.3
    K = [b / a for a, b in zip(k_on, k_off, strict=True)]
    concentrations = (2.2e-4, 1.4e-4)  # mM in the 1.3 pL node.
    totals = [c * V for c in concentrations]
    pops = [sfx.member("m1", ligand="Q1", k_on=k_on[0], k_off=k_off[0]),
            sfx.member("m2", ligand="Q2", k_on=k_on[1], k_off=k_off[1])]  # fmt: skip
    raw = set_world(pops, node_mM={"Q1": concentrations[0], "Q2": concentrations[1]})
    spec, state, p, control = _bound(raw)
    S = float(p.site_set_capacity_fmol[0])
    totals = [float(x) for x in so.pool_amounts(state, p, xp=np)]  # The declared amounts, as bound.
    r, bound = _root(totals, K, S, V)
    # From empty sites, half-steps of 2.2 ms relax the closed node to its root.
    x = state
    for _ in range(1000):
        x, ok = so.site_half_step(x, control.site_binding_multiplier,
                                  control.site_internalisation_multiplier, 2.2e-3, p, xp=np)  # fmt: skip
        assert bool(ok)
    R = float(so.free_sites(x, p, xp=np)[0])
    B = so.bound_sites(x, p, xp=np)
    assert abs(R - float(r)) <= 1e-12 * S
    assert np.all(np.abs(B - np.asarray([float(b) for b in bound])) <= 1e-12 * S)
    # Started at the root (the declared start rounded once), one half-step moves no pool or site
    # by more than 2 ulps of its own size.
    from decimal import Decimal

    theta = [float(b / Decimal(S)) for b in bound]
    pops = [dict(pops[0], initial_occupancy=theta[0]), dict(pops[1], initial_occupancy=theta[1])]
    free = {
        g: float((Decimal(t) - b) / Decimal(V))
        for g, t, b in zip(("Q1", "Q2"), totals, bound, strict=True)
    }
    spec, state, p, control = _bound(set_world(pops, node_mM=free))
    moved, ok = so.site_half_step(state, control.site_binding_multiplier,
                                  control.site_internalisation_multiplier, 2.2e-3, p, xp=np)  # fmt: skip
    assert bool(ok)
    before = (
        so.pool_amounts(state, p, xp=np),
        so.bound_sites(state, p, xp=np),
        so.free_sites(state, p, xp=np),
    )
    after = (
        so.pool_amounts(moved, p, xp=np),
        so.bound_sites(moved, p, xp=np),
        so.free_sites(moved, p, xp=np),
    )
    for a, b in zip(before, after, strict=True):
        assert np.all(np.abs(b - a) <= 2 * np.spacing(np.abs(a))), (a, b)


def test_fr45_third_order_at_fixed_concentrations():
    """Two ligands at fixed concentrations (a 1.2 mL node, depletion about 1e-9) against the 2x2
    matrix exponential (SPEC's §3.2): the error falls by 7 to 10 per halving of h."""
    from scipy.linalg import expm

    k_on, k_off, c = (1.4e3, 4e2), (0.8, 0.11), (1.1e-3, 0.7e-3)
    pops = [sfx.member("m1", ligand="Q1", k_on=k_on[0], k_off=k_off[0]),
            sfx.member("m2", ligand="Q2", k_on=k_on[1], k_off=k_off[1])]  # fmt: skip
    raw = set_world(pops, node_mM={"Q1": c[0], "Q2": c[1]}, volume=1.2e9, dt=0.22, end=2.42,
                    observation_times=[0.0, 2.42])  # fmt: skip
    spec, state, p, control = _bound(raw)
    S, T = float(p.site_set_capacity_fmol[0]), 1.44
    A = np.array([[-(k_on[0] * c[0] + k_off[0]), -k_on[0] * c[0]],
                  [-k_on[1] * c[1], -(k_on[1] * c[1] + k_off[1])]])  # fmt: skip
    b = S * np.array([k_on[0] * c[0], k_on[1] * c[1]])
    eq = -np.linalg.solve(A, b)
    exact = eq + expm(A * T) @ (np.zeros(2) - eq)
    errors = []
    for h in (0.12, 0.06, 0.03):
        x = state
        for _ in range(int(round(T / h))):
            x, ok = so.site_half_step(x, control.site_binding_multiplier,
                                      control.site_internalisation_multiplier, h, p, xp=np)  # fmt: skip
            assert bool(ok)
        errors.append(np.max(np.abs(so.bound_sites(x, p, xp=np) - exact)) / S)
    ratios = errors[0] / errors[1], errors[1] / errors[2]
    assert all(7.0 <= r <= 10.0 for r in ratios), (errors, ratios)


def test_fr45_the_stage_condition_sums_a_sets_free_site_load_and_reports_it(monkeypatch):
    """Two members, each at h k_on c = 0.3, sum to 0.6 at their set: refused, named, and reported
    with every first-stage load; the free-site load taken per population (plant P4's form)
    admits them."""
    pops = [sfx.member("m1", ligand="Q1", k_on=4e2, k_off=0.05),
            sfx.member("m2", ligand="Q2", k_on=2.5e2, k_off=0.05)]  # fmt: skip
    raw = set_world(pops, node_mM={"Q1": 1.25e-2, "Q2": 2e-2}, dt=0.12, end=1.32,
                    observation_times=[0.0, 1.32])  # fmt: skip
    spec, state, p, control = _bound(raw)
    report = so.step_report(spec, _sets_of(spec), state, control, p, 0.12)
    assert report["step"] == 1 and report["h_s"] == 0.06 and report["limit"] == so.THETA
    loads = {(x["kind"], x["id"]): x for x in report["loads"]}
    assert loads[("L_R", "lattice")]["sums"] == ["m1", "m2"]
    assert loads[("L_R", "lattice")]["per_s"] == pytest.approx(10.0, rel=1e-12)
    assert report["max_load"] == loads[("L_R", "lattice")]
    assert report["h_max_load"] == pytest.approx(0.6, rel=1e-12)
    assert report["first_stage_verdict"] == "refused" and not report["stage_admitted"]
    assert so.refusal_condition(state, control, p, 0.12) == so.STAGE_CONDITION
    step = so.set_half_step_terms(state, control.site_binding_multiplier, 0.06, p, xp=np)
    assert not bool(step.stage_ok) and bool(step.domain_ok)
    honest = so.stage_loads

    def per_population(n, member_free, c, vol, mb, p, *, xp):  # Plant P4's form.
        load_n, _, load_b = honest(n, member_free, c, vol, mb, p, xp=xp)
        return load_n, mb * p.site_on_rate * c, load_b

    monkeypatch.setattr(so, "stage_loads", per_population)
    step = so.set_half_step_terms(state, control.site_binding_multiplier, 0.06, p, xp=np)
    assert bool(step.stage_ok)
    assert so.refusal_condition(state, control, p, 0.12) is None


def _site_G(n, V, B, R, S_pop, S_set, K, rt):
    """SPEC's §1.3 G of one node's pools and the sets facing it, at 50 digits (pJ)."""
    from decimal import Decimal as D

    def xlnx(x, s):
        return D(0) if x == 0 else x * (x / s).ln()

    g = sum(D(rt) * D(a) * ((D(a) / D(v)).ln() - 1) for a, v in zip(n, V, strict=True))
    g += sum(
        D(b) * D(rt) * D(k).ln() + D(rt) * xlnx(D(b), D(s))
        for b, s, k in zip(B, S_pop, K, strict=True)
    )
    g += sum(D(rt) * xlnx(D(r), D(s)) for r, s in zip(R, S_set, strict=True))
    return g


@pytest.mark.parametrize("planted", [False, True])
def test_fr45_the_booked_heat_is_minus_the_lattice_free_energy_change(planted, monkeypatch):
    """200 random admitted half-steps of three members on two sets at one node: the node's
    booked heat equals -dG of its pools and sets at 50 digits, within the rounding floor 16 eps
    RT sum |x| (|ln x| + 1), and never falls below it. Plant P3's lattice (each member's free
    sites S - B_b) breaks the equality on some half-steps."""
    from decimal import getcontext

    getcontext().prec = 50
    pops = [sfx.member("m1", ligand="Q1"), sfx.member("m2", ligand="Q2", k_on=1.1e3, k_off=0.25),
            sfx.member("w1", "wall", ligand="Q3", k_on=4.5e2, k_off=0.13),
            sfx.member("w2", "wall", ligand="Q1", k_on=7e2, k_off=0.35)]  # fmt: skip
    sets = [sfx.site_set(), sfx.site_set("wall", copies=1e5)]
    spec, state, p, control = _bound(set_world(pops, sets, ligands=("Q1", "Q2", "Q3"),
                                               node_mM={"Q1": 2.4e-3, "Q2": 1.3e-3, "Q3": 5e-4}))  # fmt: skip
    if planted:
        honest = so.site_lattice_terms

        def p3(B, dB, R, dR, p, *, xp):  # Plant P3's lattice: each member's free sites S - B_b.
            dg_b, terms_b, _, terms_r = honest(B, dB, R, dR, p, xp=xp)
            own = p.site_capacity_fmol - B
            rt = so.site_rt(p.temperature)
            dg_own, _ = so.site_free_energy(own, -dB, 0.0, p.site_capacity_fmol, rt, xp=xp)
            return dg_b, terms_b, so._scatter(dg_own, p.site_set_of, R.shape[0], xp=xp), terms_r

        monkeypatch.setattr(so, "site_lattice_terms", p3)
    rng = np.random.default_rng(45)
    rt = float(so.site_rt(p.temperature))
    K = (p.site_off_rate / p.site_on_rate).tolist()
    node = [c.id for c in spec.model.extracellular].index("ecs_0")
    rows = [list(spec.model.species_ids).index(g) for g in ("Q1", "Q2", "Q3")]
    eps, misses, worst = np.finfo(float).eps, 0, 0.0
    for _ in range(200):
        theta = rng.uniform(0.0, 1.0, 4)  # m1, m2 on the lattice; w1, w2 on the wall.
        theta[:2] *= rng.uniform(0.0, 1.0) / max(theta[:2].sum(), 1e-12)
        theta[2:] *= rng.uniform(0.0, 1.0) / max(theta[2:].sum(), 1e-12)
        B = theta * p.site_capacity_fmol
        R = p.site_set_capacity_fmol - np.array([B[0] + B[1], B[2] + B[3]])
        amounts = rng.uniform(1e-4, 3e-3, 3)
        x = state._replace(
            site_bound_increment_fmol=B - p.site_bound_anchor_fmol,
            site_free_increment_fmol=R - p.site_free_anchor_fmol,
            extracellular_amount_increment=state.extracellular_amount_increment.copy(),
        )
        x.extracellular_amount_increment[rows, node] = (
            amounts - p.extracellular_amount_reference[rows, node]
        )
        h = float(rng.uniform(1e-4, 2e-2))
        moved, ok = so.site_half_step(x, control.site_binding_multiplier,
                                      control.site_internalisation_multiplier, h, p, xp=np)  # fmt: skip
        if not bool(ok):
            continue
        heat = float(
            moved.site_outside_dissipated_energy_pJ[node]
            - x.site_outside_dissipated_energy_pJ[node]
        )
        before = (
            so.pool_amounts(x, p, xp=np),
            so.bound_sites(x, p, xp=np),
            so.free_sites(x, p, xp=np),
        )
        after = (
            so.pool_amounts(moved, p, xp=np),
            so.bound_sites(moved, p, xp=np),
            so.free_sites(moved, p, xp=np),
        )
        V = so.pool_volumes(p, xp=np).tolist()
        g0 = _site_G(before[0].tolist(), V, before[1].tolist(), before[2].tolist(),
                     p.site_capacity_fmol.tolist(), p.site_set_capacity_fmol.tolist(), K, rt)  # fmt: skip
        g1 = _site_G(after[0].tolist(), V, after[1].tolist(), after[2].tolist(),
                     p.site_capacity_fmol.tolist(), p.site_set_capacity_fmol.tolist(), K, rt)  # fmt: skip
        values = np.concatenate([before[0], before[1], before[2]])
        floor = (
            16
            * eps
            * rt
            * float(
                np.sum(np.abs(values) * (np.abs(np.log(np.where(values > 0, values, 1.0))) + 1))
            )
        )
        gap = abs(heat - float(g0 - g1))
        worst = max(worst, gap / floor)
        misses += gap > floor or heat < -floor
    if planted:
        assert misses > 0
    else:
        assert misses == 0, worst


def test_fr45_the_wash_leaves_every_set_bit_for_bit():
    """The router's wash-form event map alone (NumPy; the retired wash's row, its world re-declared
    through the takeover, D437) on a set world at a nonzero occupancy: every set's R and every
    member's B keep their bits; the liquid's ligands change."""
    from cells.operators import liquid_routing as lr

    pops = [sfx.member("m1", ligand="Q1", theta0=0.3), sfx.member("m2", ligand="Q2", theta0=0.15)]
    raw = _wash(set_world(pops), {"Q1": sfx.SET_TRACE_mM, "Q2": 4e-3})
    spec, state, p, control = _bound(raw, time=0.01)
    after, ok, _ = lr.apply_events(state, control, p, xp=np)
    assert bool(ok)
    for name in ("site_free_increment_fmol", "site_bound_increment_fmol"):
        assert (
            np.asarray(getattr(after, name)).tobytes() == np.asarray(getattr(state, name)).tobytes()
        )
    assert not np.array_equal(
        after.extracellular_amount_increment, state.extracellular_amount_increment
    )


@pytest.mark.parametrize(
    "partner",
    ["turnover", "exchange", "reactions", "bath", "wash", "replacement", "compartments"],
)
def test_fr45_the_partners_beside_sets_parse(partner):
    """D327, the lead's ruling 2: the design note's §15 partners parse beside a site set (their
    runs are checked in test_site_competition_*runs.py), the wash's place taken by the router
    beside its events (D437); every other operator law is refused by name (the REFUSALS rows).
    The compartments are FR-49's partner (its site pairing, D327): the set faces the compartment
    on its bounding patch, and the facing rule is their check
    (test_fr49_sites_beside_a_compartment), with FR-49's C2 the registered one."""

    raw = set_world()
    if partner == "turnover":
        raw = fx.with_turnover(
            raw, [("make", "cell_0", "production")], [("make", "cell_0", [(0.0, 1e-6)])]
        )
    elif partner == "exchange":
        raw = fx.with_exchange(raw, [("out", "contact_0", "export", "first_order")],
                               [("out", "cell_0", [(0.0, 1e-3)])])  # fmt: skip
    elif partner == "reactions":  # D152 converting a set's ligand at the set's node.
        raw = set_world(ligands=("Q1", "Q2", "Q3"))
        moiety = {"M": 1}
        raw = rfx.with_reactions(
            raw,
            [rfx.species("Q1", moieties=moiety), rfx.species("Q3", moieties=moiety)],
            [rfx.passive("conv", {"outside": ["ecs_0"]}, {"Q1": 1}, {"Q3": 1}, 0.3)],
            [("conv", None, [(0.0, 1.0)])],
        )
    elif partner == "bath":
        raw = bfx.with_bath_schedule(set_world(dt=1e-3), ["bath"], bfx.CARGO,
                                     [(bfx.on_grid(0.01, 1e-3), ["bath"], {"cargo": 9e-12})])  # fmt: skip
    elif partner == "wash":  # The router's wash-form event (D437).
        raw = _wash(raw, {"Q1": sfx.SET_TRACE_mM, "Q2": sfx.SET_TRACE_mM})
    elif partner == "compartments":  # contact_0 bounds ecs_0, the compartment the set faces.
        raw = cfx.with_compartments(raw, [cfx.compartment()])
    else:
        raw = _replaced_set_world(on_slot=False)
    parse_spec(raw)


@pytest.mark.parametrize(
    "option", ["one_way_records", "a blocked channel", "a shifted channel", "energy_check"]
)
def test_fr45_the_inner_options_beside_sets_are_refused_by_name(option):
    """D327: @3's later options beside sets, each refused by name (the sparse field is a REFUSALS
    row). One-way records, a blocked channel and a channel with a declared voltage shift (FR-64,
    the second to land beside sets, a gate's shift with no block) are set on a parsed set world's
    model, so the fields the check reads must be the model's own (replace refuses a field it
    lacks). X2's block
    is attached after the definition's checks have run (energy_check_spec.parse_definition), so
    the world parses, and its binding refuses it before any step."""
    from dataclasses import replace
    from types import SimpleNamespace

    from cells.definitions.energy_check_spec import CHECK_ID

    raw = set_world()
    if option == "energy_check":
        raw["execution"]["energy_check"] = {"check": CHECK_ID, "integration_error_cap": 3e-3}
        spec = parse_spec(raw)
        with pytest.raises(ConfigError, match=f"{so.OPTION_BESIDE_SETS}: execution.energy_check"):
            get_model(spec.model).initial_values(spec)
        return
    spec = parse_spec(raw)
    m = spec.model
    if option == "one_way_records":
        changed, words = (
            replace(m, one_way_records=(SimpleNamespace(),)),
            "@3's own one_way records",
        )
    elif option == "a blocked channel":
        blocked = SimpleNamespace(id="blocked", block=SimpleNamespace())
        changed, words = replace(m, channels=(*m.channels, blocked)), "a blocked channel population"
    else:
        shifted = SimpleNamespace(id="shifted", block=None, voltage_shift=SimpleNamespace())
        changed, words = replace(m, channels=(*m.channels, shifted)), "a declared voltage shift"
    with pytest.raises(ConfigError, match=f"{so.OPTION_BESIDE_SETS}: {words}"):
        so.check_set_composition(replace(spec, model=changed), _sets_of(spec))


# ------------------------------------------------------------ FR-49: sites beside a compartment

# FR-49's site pairing (D327; validation/fr49/REGISTRATION.md, Part H's Sites row; rulings 2 and 3),
# on its registered worlds (validation/fr49/worlds_bc.py, pinned with the wash; each washed world
# here is re-declared on the router through the takeover, _routed, D437). Host only: parses and
# bindings, no compile. Rows: (build, None for admitted, or the refusal's message).


FR49_SITES = {
    "World B's population facing the compartment on its bounding patch": (
        lambda wb: _routed(wb.world_b()),
        None,
    ),
    "World B's population owned by the compartment's node (ruling 2)": (
        lambda wb: _routed(wb.world_b(owner="node")),
        None,
    ),
    "C2's shared set facing the compartment": (lambda wb: wb.world_c2(), None),
    "C2's shared set owned by the compartment's node": (lambda wb: wb.world_c2(owner="node"), None),
    "an inward population on the bounding patch (ruling 3)": (
        lambda wb: _routed(wb.world_b(face="inside")),
        f"{so.INWARD_ON_BOUNDING_PATCH}: population lumen_sites faces the cytosol of 'specimen'",
    ),
    "an inward shared set on the bounding patch": (
        lambda wb: wb.world_c2(face="inside"),
        f"{so.INWARD_ON_BOUNDING_PATCH}: site set lumen_set faces the cytosol of 'specimen'",
    ),
}


@pytest.mark.parametrize("name", sorted(FR49_SITES))
def test_fr49_sites_beside_a_compartment(name):
    """The facing rule (site_occupancy.check_compartments): on a compartment's bounding patch a
    population or shared set that faces the compartment is admitted, and so is one its node owns
    (FR-28); one facing the owner's cytosol is refused by name, before the internalisation rule
    (test_internalisation_from_a_compartment_is_refused keeps that one)."""
    from validation.fr49 import worlds_bc as wb

    build, message = FR49_SITES[name]
    if message is None:
        parse_spec(build(wb))
        return
    with pytest.raises(ConfigError, match=message):
        parse_spec(build(wb))


def test_fr49_the_facing_rule_names_the_refusal(monkeypatch):
    """Part H's Sites plant: without the facing rule, the inward population and the inward set
    both parse, so their refusal comes from the facing rule alone."""
    from validation.fr49 import worlds_bc as wb

    monkeypatch.setattr(so, "check_compartments", lambda spec, declaration: None)
    parse_spec(_routed(wb.world_b(face="inside")))
    parse_spec(wb.world_c2(face="inside"))


@pytest.mark.parametrize("sites", ["population", "set"])
def test_fr49_b6_node_owned_sites_have_the_facing_ones_layout(sites):
    """B6 (REGISTRATION.md §4.2) and Part H's Sites row: World B's population, and C2's set,
    owned by the compartment's node have every site layout array bitwise the facing one's on the
    bounding patch (the layout reads the facing pool, never the owner), so the node-owned run is
    World B's."""
    from validation.fr49 import worlds_bc as wb

    build = wb.world_b if sites == "population" else wb.world_c2
    facing, owned = (_bound(_routed(build(owner=owner)))[2] for owner in ("patch", "node"))
    fields = [f for f in type(facing)._fields if f.startswith("site_")]
    assert len(fields) > 10
    for f in fields:
        a, b = np.asarray(getattr(facing, f)), np.asarray(getattr(owned, f))
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), f


def _lumen_sites(owner="patch"):
    """World B's compartment and population, with no wash."""
    from validation.fr49 import worlds_bc as wb

    raw = wb.set_amount(wb.topology(dt=0.1, end=1.0, every=0.5), wb.LYS, wb.LIGAND, 1e-4)
    population = wb.lumen_population(owner=owner)
    return sfx.with_site_occupancy(raw, [population], ligands=[sfx.ligand(trace_mM=wb.B_TRACE_mM)])


@pytest.mark.parametrize("owner", ["patch", "node"])
def test_fr49_coupling_v2_reads_a_lumen_facing_population_as_its_owners(owner):
    """D424 (FR-49's Q10): cells.operator.species_regulated_availability@2's site source reading a
    population that faces a compartment. On the bounding patch the population belongs to the
    owner (the patch's cell, population_cell), so the coupling reads its occupied fraction as the
    owner's source, as FR-24 reads any patch population's, whichever face it binds from: the pair
    parses, and its source is that cell's. Owned by the compartment's node, it belongs to no cell,
    and the coupling's own rule refuses it by name. Host only."""
    from validation.tissue import regulated_availability_fixtures as rf

    raw = add_turnover_target(_lumen_sites(owner))
    entry = dict(
        id="c_lumen",
        target=dict(operator=fx.TURNOVER, control="turnover_rate", ids=["make_x"],
                    evaluation="target_half_steps", operating_range=[0.0, 1.0]),
        source={"site_population": "lumen_sites", "quantity": "occupied_fraction"},
        law="site_fraction", basal=0.1,
    )  # fmt: skip
    raw = rf.with_coupling(raw, species=[], couplings=[entry])
    next(b for b in raw["model"]["operators"] if b["law"] == rf.LAW)["law"] = (
        "cells.operator.species_regulated_availability@2"
    )
    rank = {so.LAW_ID: 0, "cells.operator.species_regulated_availability@2": 1, fx.TURNOVER: 2}
    raw["model"]["operators"].sort(key=lambda b: rank.get(b["law"], -1))
    if owner == "node":
        with pytest.raises(ConfigError, match="a node's own sites, which belong to no cell"):
            parse_spec(raw)
        return
    spec = parse_spec(raw)
    lumen = next(p for p in _sets_of(spec).populations if p.id == "lumen_sites")
    assert so.facing_node(spec.model, lumen) == (so.OUTSIDE, "lys")
    assert so.population_cell(spec.model, lumen) == "specimen"


def test_fr49_sets_at_a_compartment_keep_every_bit_across_a_wash_elsewhere():
    """D424 (FR-49's Q10): FR-45's shared sets at a compartment beside the wash of another node
    (C2's world with World B's wash of the well), on the router (re-declared through the takeover,
    D437). It parses, and the router's event map alone (NumPy), at the wash's time, leaves every
    set's R and every member's B, and every row at the compartment's node, bit for bit, while it
    applies at the well: B5's claim, on sets."""
    from cells.operators import liquid_routing as lr
    from validation.fr49 import worlds_bc as wb
    from validation.liquid_routing import takeover

    spec, state, p, control = _bound(takeover.router_side(wb.world_c2(wash=True)), time=300.0)
    after, ok, _ = lr.apply_events(state, control, p, xp=np)
    assert bool(ok)
    for name in ("site_free_increment_fmol", "site_bound_increment_fmol"):
        assert (
            np.asarray(getattr(after, name)).tobytes() == np.asarray(getattr(state, name)).tobytes()
        )
    nodes = [c.id for c in spec.model.extracellular]
    lys, well = nodes.index(wb.LYS), nodes.index(wb.WELL)
    kept = np.asarray(state.extracellular_amount_increment)[:, lys]
    assert np.asarray(after.extracellular_amount_increment)[:, lys].tobytes() == kept.tobytes()
    assert int(np.asarray(after.routing_events_applied)[0]) == 1
    assert np.asarray(after.routing_removed_fmol)[:, well].sum() > 0  # The well's sample.
    assert not np.any(np.asarray(after.routing_removed_fmol)[:, lys])  # lys is never routed.


def _fr49_alone(law):
    """World B's compartment with only its sites (law "sites"), or only the well's wash ("wash"),
    on the router (re-declared through the takeover, D437)."""
    from validation.fr49 import worlds_bc as wb
    from validation.liquid_routing import takeover
    from validation.tissue import wash_schedule_fixtures as wfx

    raw = wb.set_amount(wb.topology(dt=0.1, end=1.0, every=0.5), wb.LYS, wb.LIGAND, 1e-4)
    if law == "sites":
        population = wb.lumen_population()
        ligand = sfx.ligand(trace_mM=wb.B_TRACE_mM)
        return sfx.with_site_occupancy(raw, [population], ligands=[ligand])
    events = [(0.5, wb.WELL, 0.5, {wb.LIGAND: wb.B_TRACE_mM})]
    return takeover.router_side(wfx.with_wash(raw, [wb.WELL], events))


FR49_OPTIONS = {  # name: (the probe's builder's name, the refusal's words, at binding)
    "X2": ("with_x2", "execution.energy_check \\(X2, D224\\)", True),
    "the sparse field solver": ("with_sparse", "the field solver", False),
    "the one-way records (FR-50 phase 2)": ("with_records", "@3's own one_way records", False),
    "a blocked channel": ("with_leak_blocked", "a blocked channel population \\(FR-51\\)", False),
    "a gate's voltage shift": ("with_gated", "a declared voltage shift \\(FR-64\\)", False),
}


def _option(name):
    from validation.fr49 import d327_probe as probe

    builder = FR49_OPTIONS[name][0]
    if builder == "with_leak_blocked":
        return lambda raw: probe.with_leak(raw, block=True)
    return getattr(probe, builder)


@pytest.mark.parametrize("law", ["sites", "wash"])
@pytest.mark.parametrize("option", sorted(FR49_OPTIONS))
def test_fr49_the_later_options_are_refused_beside_sites_or_the_wash(option, law):
    """D424 (FR-49's D327 probe, validation/fr49/d327_probe.py): beside a compartment, site
    occupancy and the wash (the router since D437, the wash's world re-declared through the
    takeover) are qualified without the inner model's later options, so each is refused by name
    beside either (compartments.refuse_later_options) until a world qualifies the pair; X2,
    attached after the definition's checks, at binding. Host only."""
    from cells.operators import compartments as comp

    _, words, at_binding = FR49_OPTIONS[option]
    raw = _option(option)(_fr49_alone(law))
    with pytest.raises(ConfigError, match=f"{comp.OPTION_BESIDE}: {words}"):
        spec = parse_spec(raw)
        if at_binding:
            get_model(spec.model).initial_values(spec)


def test_fr49_a_compartment_world_with_neither_keeps_the_later_options():
    """The refusal's control: World B's compartment alone (neither site occupancy nor the router)
    still takes X2, which binds, and a gate's voltage shift."""
    from validation.fr49 import d327_probe as probe
    from validation.fr49 import worlds_bc as wb

    raw = wb.set_amount(wb.topology(dt=0.1, end=1.0, every=0.5), wb.LYS, wb.LIGAND, 1e-4)
    spec = parse_spec(probe.with_x2(raw))
    get_model(spec.model).initial_values(spec)
    parse_spec(probe.with_gated(raw))


def _without_compartment(raw):
    out = copy.deepcopy(raw)
    law = "cells.operator.cell_owned_compartments@1"
    out["model"]["operators"] = [b for b in out["model"]["operators"] if b["law"] != law]
    return out


def _fr49_identity_worlds():
    from validation.fr49 import d327_probe as probe
    from validation.fr49 import worlds_bc as wb
    from validation.liquid_routing import takeover

    return {  # The washed world on the router, re-declared through the takeover (D437).
        "sites facing the well, the well washed": lambda: takeover.router_side(
            probe.sites_at_the_well(wb, sfx)
        ),
        "World B with a K leak on the owner's wall": lambda: _routed(probe.with_leak(wb.world_b())),
    }


@pytest.mark.parametrize("world", ["sites facing the well, the well washed",
                                   "World B with a K leak on the owner's wall"])  # fmt: skip
def test_fr49_beside_sites_elsewhere_or_a_channel_the_compartment_adds_nothing(world):
    """D424's probe (validation/fr49/d327_probe.py) found these newly parsing: site occupancy in a
    compartment world but not at the compartment (the review's two populations facing the well,
    the well washed), and FR-49's World B with a channel population, a gate-free K leak with no
    later option, on the owner's wall. Each parses, and binds bit for bit as the same world without
    the compartments' declaration (S5's identity at binding: the declaration owns no state and runs
    no part), so each is that world, admitted on its own qualification. Host only."""
    build = _fr49_identity_worlds()[world]
    declared, without = cfx.bindings(build()), cfx.bindings(_without_compartment(build()))
    assert cfx.same_bindings(declared, without) == []


@pytest.mark.parametrize("world", ["World B, node-owned", "C1", "C2"])
def test_fr49_a_channel_population_off_the_bounding_patch_parses_and_on_it_is_refused(world):
    """The same leak on the owner's wall beside FR-49's other worlds parses (the probe's other new
    rows); on the compartment's bounding patch it is refusal 4's, by name."""
    from validation.fr49 import d327_probe as probe
    from validation.fr49 import worlds_bc as wb

    builds = {"World B, node-owned": lambda: wb.world_b(owner="node"), "C1": wb.world_c1,
              "C2": wb.world_c2}  # fmt: skip
    parse_spec(_routed(probe.with_leak(builds[world]())))
    refused = "carries an ion route refusal 4 refuses there, probe_leak"
    with pytest.raises(ConfigError, match=refused):
        parse_spec(_routed(probe.with_leak(wb.world_b(), patch=wb.LYS_FACE)))


# ------------------------------------------------------------------ Static LoD: site uptake -> saturable sink


def _lod_world(populations=None, *, controls=None, node_mM=1e-3, cell_mM=1e-3, dt=1e-3, end=0.5):
    pops = (
        [
            sfx.population(
                "r0",
                copies=1e4,
                sites_per_copy=1,
                alpha=0.5,
                k_on=1e4,
                k_off=10.0,
                k_int=10.0,
                theta0=0.0,
            )
        ]
        if populations is None
        else populations
    )
    return sfx.face_free_sites(
        pops, node_mM=node_mM, cell_mM=cell_mM, dt=dt, end=end, controls=controls
    )


def _with_lod(
    raw,
    entries=None,
    *,
    populations=("r0",),
    max_epsilon=0.05,
    min_relax=10.0,
    provenance="Segel-Slemrod QSS",
):
    from cells.laws.representations import site_uptake_saturable_sink as site_sink

    out = copy.deepcopy(raw)
    if entries is None:
        entries = [
            {
                "law": site_sink.LAW_ID,
                "populations": list(populations),
                "envelope": {
                    "max_epsilon": max_epsilon,
                    "min_horizon_relaxations": min_relax,
                    "provenance": provenance,
                },
            }
        ]
    out["model"]["representations"] = entries
    return out


def test_static_lod_qss_parameter_map_and_breakpoint_union():
    """Exact fine->coarse QSS map (§2.2): S = alpha*nu*N/N_f, V_max,e = m_i*k_int*S/A_p,
    K_M,e = K_d + (m_i/m_b)*(k_int/k_on) for m_b > 0, and idle epoch m_b=m_i=0 -> V_max=0."""
    from cells.laws.representations import site_uptake_saturable_sink as site_sink

    s_fmol, epochs = site_sink.qss_epoch_parameters(
        copies=2.0e4,
        sites_per_copy=3,
        accessible_fraction=0.5,
        k_on=1e4,
        k_off=10.0,
        k_int=20.0,
        area_m2=1e-10,
        binding_changes=((0.0, 1.0), (0.2, 0.5), (0.4, 0.0)),
        internalisation_changes=((0.0, 1.0), (0.1, 2.0), (0.4, 0.0)),
        end_time=0.5,
        population_id="r0",
    )
    expected_s = 0.5 * 3 * 2.0e4 / site_sink.SITES_PER_FMOL
    assert math.isclose(s_fmol, expected_s, rel_tol=0.0, abs_tol=1e-20)
    assert [e.time for e in epochs] == [0.0, 0.1, 0.2, 0.4]
    assert [round(e.dt_epoch, 12) for e in epochs] == [0.1, 0.1, 0.2, 0.1]
    # Epoch 0: m_b=1, m_i=1 -> K_M = (10+20)/1e4 = 3e-3, V_max = 1*20*S/1e-10.
    assert math.isclose(epochs[0].k_m, 3e-3, rel_tol=1e-14)
    assert math.isclose(epochs[0].v_max, 20.0 * expected_s / 1e-10, rel_tol=1e-14)
    # Epoch 1: m_b=1, m_i=2 -> K_M = (10+40)/1e4 = 5e-3, V_max = 2*20*S/1e-10.
    assert math.isclose(epochs[1].k_m, 5e-3, rel_tol=1e-14)
    assert math.isclose(epochs[1].v_max, 40.0 * expected_s / 1e-10, rel_tol=1e-14)
    # Epoch 2: m_b=0.5, m_i=2 -> K_M = (5+40)/(0.5*1e4) = 9e-3.
    assert math.isclose(epochs[2].k_m, 9e-3, rel_tol=1e-14)
    assert math.isclose(epochs[2].v_max, 40.0 * expected_s / 1e-10, rel_tol=1e-14)
    # Epoch 3: idle m_b=0, m_i=0 -> V_max = 0, K_M = (10+20)/1e4 = 3e-3.
    assert epochs[3].v_max == 0.0
    assert math.isclose(epochs[3].k_m, 3e-3, rel_tol=1e-14)
    # m_b=0 with m_i>0 is refused by ENVELOPE_BINDING_OFF_WITH_UPTAKE.
    with pytest.raises(ConfigError, match=site_sink.ENVELOPE_BINDING_OFF_WITH_UPTAKE):
        site_sink.qss_epoch_parameters(
            copies=1e4,
            sites_per_copy=1,
            accessible_fraction=0.5,
            k_on=1e4,
            k_off=10.0,
            k_int=10.0,
            area_m2=1e-10,
            binding_changes=((0.0, 1.0), (0.2, 0.0)),
            internalisation_changes=((0.0, 1.0),),
            end_time=0.5,
            population_id="r0",
        )


def test_static_lod_named_refusals_cover_schema_entity_envelope_and_readouts():
    """Host-only check of every named refusal category in docs/STATIC_LOD_CONTRACT_DESIGN.md §4."""
    from cells.laws.representations import site_uptake_saturable_sink as site_sink
    from cells.operators import membrane_state, species_exchange

    base = _lod_world()

    # Syntax & scope refusals.
    syntax_cases = [
        ("empty list", _with_lod(base, entries=[]), site_sink.EMPTY_REPRESENTATIONS),
        (
            "unknown law",
            _with_lod(
                base,
                entries=[
                    {
                        "law": "cells.operator_representation.unknown_lod@1",
                        "populations": ["r0"],
                        "envelope": {
                            "max_epsilon": 0.05,
                            "min_horizon_relaxations": 10.0,
                            "provenance": "p",
                        },
                    }
                ],
            ),
            site_sink.UNKNOWN_REPRESENTATION_LAW,
        ),
        (
            "extra entry key",
            _with_lod(
                base,
                entries=[
                    {
                        "law": site_sink.LAW_ID,
                        "populations": ["r0"],
                        "envelope": {
                            "max_epsilon": 0.05,
                            "min_horizon_relaxations": 10.0,
                            "provenance": "p",
                        },
                        "extra": 1,
                    }
                ],
            ),
            site_sink.INVALID_REPRESENTATION_SCHEMA,
        ),
        (
            "runtime switching key",
            _with_lod(
                base,
                entries=[
                    {
                        "law": site_sink.LAW_ID,
                        "populations": ["r0"],
                        "switch_at": 0.1,
                        "envelope": {
                            "max_epsilon": 0.05,
                            "min_horizon_relaxations": 10.0,
                            "provenance": "p",
                        },
                    }
                ],
            ),
            site_sink.RUNTIME_SWITCHING_UNSUPPORTED,
        ),
        (
            "max_epsilon > 0.05",
            _with_lod(base, max_epsilon=0.06),
            site_sink.INVALID_ENVELOPE_BOUNDS,
        ),
        ("max_epsilon <= 0", _with_lod(base, max_epsilon=0.0), site_sink.INVALID_ENVELOPE_BOUNDS),
        (
            "min_horizon_relaxations < 10",
            _with_lod(base, min_relax=5.0),
            site_sink.INVALID_ENVELOPE_BOUNDS,
        ),
        ("empty provenance", _with_lod(base, provenance="   "), site_sink.INVALID_ENVELOPE_BOUNDS),
        (
            "empty populations",
            _with_lod(base, populations=()),
            site_sink.EMPTY_OR_DUPLICATE_POPULATIONS,
        ),
        (
            "duplicate populations",
            _with_lod(base, populations=("r0", "r0")),
            site_sink.EMPTY_OR_DUPLICATE_POPULATIONS,
        ),
        (
            "duplicate across entries",
            _with_lod(
                base,
                entries=[
                    {
                        "law": site_sink.LAW_ID,
                        "populations": ["r0"],
                        "envelope": {
                            "max_epsilon": 0.05,
                            "min_horizon_relaxations": 10.0,
                            "provenance": "p",
                        },
                    },
                    {
                        "law": site_sink.LAW_ID,
                        "populations": ["r0"],
                        "envelope": {
                            "max_epsilon": 0.05,
                            "min_horizon_relaxations": 10.0,
                            "provenance": "p",
                        },
                    },
                ],
            ),
            site_sink.EMPTY_OR_DUPLICATE_POPULATIONS,
        ),
    ]
    for _label, raw, code in syntax_cases:
        with pytest.raises(ConfigError, match=code):
            parse_spec(raw)

    # Entity & composition refusals.
    with pytest.raises(ConfigError, match=site_sink.UNKNOWN_REDUCED_POPULATION):
        parse_spec(_with_lod(base, populations=("missing_pop",)))

    # Missing detailed operator altogether.
    no_sites = copy.deepcopy(base)
    no_sites["model"]["operators"] = []
    del no_sites["experiment"]["site_controls"]
    with pytest.raises(ConfigError, match=site_sink.UNKNOWN_REDUCED_POPULATION):
        parse_spec(_with_lod(no_sites))

    # Non-patch-outward owners: inward patch, contact, node surface.
    inward = _lod_world([sfx.population("r0", patch="wall_cell_0", face="inside", k_int=None)])
    with pytest.raises(ConfigError, match=site_sink.NON_PATCH_OUTWARD_OWNER):
        parse_spec(_with_lod(inward))
    contact_owned = two_cells([sfx.population("r0", contact="j0", side="first", k_int=None)])
    with pytest.raises(ConfigError, match=site_sink.NON_PATCH_OUTWARD_OWNER):
        parse_spec(_with_lod(contact_owned))
    node_owned = _lod_world([sfx.population("r0", node="ecs_0", k_int=None)])
    with pytest.raises(ConfigError, match=site_sink.NON_PATCH_OUTWARD_OWNER):
        parse_spec(_with_lod(node_owned))

    # Missing internalisation (None or k_int == 0).
    for k_int in (None, 0.0):
        no_int = _lod_world([sfx.population("r0", k_on=1e4, k_off=10.0, k_int=k_int)])
        with pytest.raises(ConfigError, match=site_sink.MISSING_INTERNALISATION):
            parse_spec(_with_lod(no_int))

    # Shared site set (FR-45).
    with pytest.raises(ConfigError, match=site_sink.SHARED_SITE_SET_REDUCED):
        parse_spec(_with_lod(set_world(), populations=("m1",)))

    # Compartment-facing reduced population.
    comp_sites = cfx.with_compartments(base, [cfx.compartment()])
    with pytest.raises(ConfigError, match=site_sink.COMPARTMENT_FACING_REDUCED):
        parse_spec(_with_lod(comp_sites))

    # Held-bath facing (refused at parse).
    held_raw = _lod_world(
        [
            sfx.population(
                "r0", patch="wall_cell_0", face="outside", k_on=1e4, k_off=10.0, k_int=10.0
            )
        ]
    )
    with pytest.raises(ConfigError, match="held bath"):
        parse_spec(_with_lod(held_raw))

    # Dynamic area provider (cells.operator.membrane_entity_state@1).
    dyn = copy.deepcopy(base)
    dyn["model"]["operators"].insert(
        0,
        dict(law=membrane_state.LAW_ID, populations=[]),
    )
    with pytest.raises(ConfigError, match=site_sink.DYNAMIC_AREA_UNSUPPORTED):
        parse_spec(_with_lod(dyn))

    # Replaced slot / cells.operator.site_occupant_replacement@1.
    rep_slot_raw = sfx.replaced_sites(
        [sfx.population("r1", patch="contact_1", copies=1e4, k_on=1e4, k_off=10.0, k_int=10.0)],
        {"r1": (0.2, 1.0, 1.0)},
        end=0.5,
        dt=1e-3,
    )
    with pytest.raises(ConfigError, match=site_sink.REPLACED_SLOT_UNSUPPORTED):
        parse_spec(_with_lod(rep_slot_raw, populations=("r1",)))

    # Species identity mismatch with coexisting cells.operator.scheduled_species_exchange@1.
    mismatch = copy.deepcopy(base)
    mismatch["model"]["operators"].append(
        dict(
            law=species_exchange.LAW_ID,
            species=fx.identity(dict(catalogue="cells-proteins@0", entry="OTHER"), "model"),
            routes=[
                dict(
                    id="ex0", species=fx.SPECIES, patch="contact_0", direction="export", law="flux"
                )
            ],
            templates=[],
        )
    )
    mismatch["experiment"]["exchange_controls"] = [
        dict(route_id="ex0", carrier_id="cell_0", schedule=[dict(time=0.0, rate=0.0)])
    ]
    with pytest.raises(ConfigError, match=site_sink.SPECIES_MISMATCH):
        parse_spec(_with_lod(mismatch))

    # Envelope E1: single population exceeding max_epsilon (0.05).
    # S/V_o = 0.5*1*2e5 / 602214076 / 1.0 ~= 1.66e-4, K_M = 2e-3 -> eps_cap ~= 0.083 > 0.05.
    theta_qss = 1e-3 / (2e-3 + 1e-3)
    big_eps = _lod_world(
        [sfx.population("r0", copies=2e5, k_on=1e4, k_off=10.0, k_int=10.0, theta0=theta_qss)]
    )
    with pytest.raises(ConfigError, match=site_sink.ENVELOPE_EPSILON_EXCEEDED):
        parse_spec(_with_lod(big_eps))

    # Envelope E1 collective sum on shared outside node ecs_0 (each ~0.033 <= 0.05, sum ~0.066 > 0.05).
    shared_base = fx.world(
        cells=(("cell_0", 1.0), ("cell_1", 1.0)),
        nodes=(("ecs_0", 1.0),),
        contacts=(("contact_0", "cell_0", "ecs_0"), ("contact_1", "cell_1", "ecs_0")),
        faces=(),
        dt=1e-3,
        end=0.5,
        trace_mM=sfx.TRACE_mM,
        concentrations_mM=dict(cell_0=1e-3, cell_1=1e-3, ecs_0=1e-3),
    )
    shared = sfx.with_site_occupancy(
        shared_base,
        [
            sfx.population(
                "r0",
                patch="contact_0",
                copies=8e4,
                k_on=1e4,
                k_off=10.0,
                k_int=10.0,
                theta0=theta_qss,
            ),
            sfx.population(
                "r1",
                patch="contact_1",
                copies=8e4,
                k_on=1e4,
                k_off=10.0,
                k_int=10.0,
                theta0=theta_qss,
            ),
        ],
    )
    with pytest.raises(ConfigError, match=site_sink.ENVELOPE_EPSILON_EXCEEDED):
        parse_spec(_with_lod(shared, populations=("r0", "r1")))
    # Collective sum also enforced when split across two representation entries!
    with pytest.raises(ConfigError, match=site_sink.ENVELOPE_EPSILON_EXCEEDED):
        parse_spec(
            _with_lod(
                shared,
                entries=[
                    {
                        "law": site_sink.LAW_ID,
                        "populations": ["r0"],
                        "envelope": {
                            "max_epsilon": 0.05,
                            "min_horizon_relaxations": 10.0,
                            "provenance": "p",
                        },
                    },
                    {
                        "law": site_sink.LAW_ID,
                        "populations": ["r1"],
                        "envelope": {
                            "max_epsilon": 0.05,
                            "min_horizon_relaxations": 10.0,
                            "provenance": "p",
                        },
                    },
                ],
            )
        )

    # Envelope E2: relaxation too slow (Lambda_min * dt_e < 10.0).
    slow = _lod_world([sfx.population("r0", copies=1e4, k_on=1e4, k_off=10.0, k_int=10.0)], end=0.1)
    # Lambda_min = 20 s^-1, end = 0.1 s -> Lambda_min * T = 2.0 < 10.0.
    with pytest.raises(ConfigError, match=site_sink.ENVELOPE_RELAXATION_TOO_SLOW):
        parse_spec(_with_lod(slow))

    # Envelope E3: pre-loaded start (theta0 = 1.0 at c0 << K_M) exceeds max_epsilon.
    # S = 5e-5 fmol (copies=6.022e4, alpha=0.5), K_M = 2e-3 mM, c0 = 1e-4 mM (n0 = 1e-4 fmol).
    # eps_cap = 5e-5 / 2e-3 = 0.025 <= 0.05, but |B0 - B_qss| / n0 ~= 5e-5 / 1e-4 = 0.5 >> 0.05.
    preloaded = _lod_world(
        [sfx.population("r0", copies=6e4, k_on=1e4, k_off=10.0, k_int=10.0, theta0=1.0)],
        node_mM=1e-4,
    )
    with pytest.raises(ConfigError, match=site_sink.ENVELOPE_INITIAL_MISMATCH):
        parse_spec(_with_lod(preloaded))

    # Envelope E4: binding off with uptake on.
    off_bind = _lod_world(
        controls={
            ("r0", "binding"): [(0.0, 1.0), (0.2, 0.0)],
            ("r0", "internalisation"): [(0.0, 1.0)],
        }
    )
    with pytest.raises(ConfigError, match=site_sink.ENVELOPE_BINDING_OFF_WITH_UPTAKE):
        parse_spec(_with_lod(off_bind))

    # Unsupported readout: R3 cells.operator.species_regulated_availability@2 reading a reduced population.
    from cells.registry.inventory_species import add_inventory_species
    from validation.tissue import regulated_availability_fixtures as rafx

    r3_base = _lod_world(
        [
            sfx.population("r0", patch="contact_0", copies=1e4, k_on=1e4, k_off=10.0, k_int=10.0),
            sfx.population(
                "r_keep",
                patch="wall_cell_0",
                face="inside",
                copies=1e4,
                k_on=1e4,
                k_off=10.0,
                k_int=None,
            ),
        ]
    )
    r3_base = add_inventory_species(
        r3_base, "X0", trace_mM=1e-9, diffusivity_m2_per_s=1e-10, floor_fmol=1e-20
    )
    r3_on_reduced = rafx.with_coupling(
        r3_base,
        species=(),
        couplings=[
            dict(
                id="c0",
                target=dict(
                    operator=fx.TURNOVER,
                    control="turnover_rate",
                    ids=["make_x0"],
                    evaluation="target_half_steps",
                    operating_range=[0.0, 1.0],
                ),
                source=dict(site_population="r0", quantity="occupied_fraction"),
                law="site_fraction",
                basal=0.1,
            )
        ],
    )
    for op in r3_on_reduced["model"]["operators"]:
        if op["law"] == rafx.LAW:
            op["law"] = "cells.operator.species_regulated_availability@2"
    r3_on_reduced["model"]["operators"].append(
        dict(
            law=fx.TURNOVER,
            species=rafx.identities(["X0"]),
            routes=[dict(id="make_x0", species="X0", node="cell_0", kind="production")],
            templates=[],
        )
    )
    r3_on_reduced["experiment"]["turnover_controls"] = [
        dict(route_id="make_x0", carrier_id="cell_0", schedule=[dict(time=0.0, rate=1e-4)])
    ]
    with pytest.raises(ConfigError, match=site_sink.UNSUPPORTED_READOUT):
        parse_spec(_with_lod(r3_on_reduced, populations=("r0",)))
    # Control: reading the UNREDUCED population r_keep in a mixed-detail world is admitted!
    r3_on_unreduced = copy.deepcopy(r3_on_reduced)
    next(
        op
        for op in r3_on_unreduced["model"]["operators"]
        if op["law"] == "cells.operator.species_regulated_availability@2"
    )["couplings"][0]["source"]["site_population"] = "r_keep"
    mixed_r3 = parse_spec(_with_lod(r3_on_unreduced, populations=("r0",)))
    assert "cells.operator.site_occupancy@1" in cs.operator_laws(mixed_r3.model)
    assert "cells.operator.scheduled_species_exchange@1" in cs.operator_laws(mixed_r3.model)

    # Direct readout column check refuses site-internal columns on reduced scope.
    with pytest.raises(ConfigError, match=site_sink.UNSUPPORTED_READOUT):
        site_sink.check_readout_columns(["site_occupancy"], reduced_populations=("r0",))


def test_static_lod_collective_e3_and_passive_buffer_e1_contract():
    """Post-D462 Static LoD envelope hardening (host-only, <0.3 s):
    (a) adviser's 1-pop eps_node=0.001, theta_0=0.041 counterexample refused by E3;
    (b) 4-pop collective E3 refused (single- and split-entry, plus n_o(0)=0 edge case);
    (c) passive-buffer (m_b > 0, m_i = 0) reduced partner included in collective E1 while
        initially-idle (m_b = m_i = 0) and unreduced fine partners stay admitted;
    (d) single- & multi-pop empty starts (theta_0 = 0) and QSS starts admitted;
    (e) boundary pre-loaded start (delta_init = 0.8 * eps_node) admitted and 1.05 * eps_node refused;
    (f) B1 staggered active -> idle frozen-pool retention refused (3-pop & 4-pop) while
        constant-K_M active -> idle -> active cycles remain admitted;
    (g) B2 multi-cycle K_M-switching QSS ratchets (passive<->active K1 and strictly active K3)
        and combined preload + switch (delta_init + switch_bolus > eps_node) refused, while
        single K_M-switching transition at QSS (delta_init = 0, switch_bolus < eps_node) stays admitted.
    """
    from dataclasses import replace

    from cells.laws.representations import site_uptake_saturable_sink as site_sink

    # (a) Adviser's exact 1-population counterexample:
    # V_o = 1 pL, c_0 = 1e-5 mM, S = 1e-5 fmol, k_on = 1000, k_off = 5, k_int = 5 -> K_M = 0.01 mM,
    # eps_node = 0.001 <= 0.05, theta_qss = 1/1001, theta_0 = 0.041 -> delta_init ~= 0.040001 > 0.001.
    s_adv = 1e-5
    copies_adv = 2.0 * s_adv * site_sink.SITES_PER_FMOL
    km_adv = (5.0 + 5.0) / 1000.0
    theta_qss_adv = 1e-5 / (km_adv + 1e-5)

    def _adv_world(theta0, *, node_mM=1e-5):
        return _lod_world(
            [
                sfx.population(
                    "r0",
                    copies=copies_adv,
                    sites_per_copy=1,
                    alpha=0.5,
                    k_on=1000.0,
                    k_off=5.0,
                    k_int=5.0,
                    theta0=theta0,
                )
            ],
            node_mM=node_mM,
            cell_mM=node_mM,
            dt=5e-3,
            end=2.0,
        )

    with pytest.raises(ConfigError, match=site_sink.ENVELOPE_INITIAL_MISMATCH):
        parse_spec(_with_lod(_adv_world(0.041), max_epsilon=0.05, min_relax=10.0))

    # (d) Single-population QSS start and empty starts (including ultra-low c_0 IEEE-754 edge) admitted.
    qss_spec = parse_spec(_with_lod(_adv_world(theta_qss_adv), max_epsilon=0.05, min_relax=10.0))
    assert qss_spec.model.representation_summaries[0].max_initial_mismatch == pytest.approx(
        0.0, abs=1e-15
    )
    for c_empty in (1e-5, 1e-12):
        empty_spec = parse_spec(
            _with_lod(_adv_world(0.0, node_mM=c_empty), max_epsilon=0.05, min_relax=10.0)
        )
        summary = empty_spec.model.representation_summaries[0]
        assert summary.epsilon_cap == pytest.approx(0.001, rel=1e-14)
        assert summary.max_initial_mismatch <= summary.epsilon_cap

    # (e) Admitted non-QSS boundary (0.8 * eps_node) vs refused just-above boundary (1.05 * eps_node).
    admitted_boundary = parse_spec(
        _with_lod(_adv_world(theta_qss_adv + 0.8 * 0.001), max_epsilon=0.05, min_relax=10.0)
    )
    b_summary = admitted_boundary.model.representation_summaries[0]
    assert b_summary.max_initial_mismatch == pytest.approx(0.0008, rel=1e-12)
    assert b_summary.per_node[0].initial_mismatch == pytest.approx(0.0008, rel=1e-12)
    with pytest.raises(ConfigError, match=site_sink.ENVELOPE_INITIAL_MISMATCH):
        parse_spec(
            _with_lod(_adv_world(theta_qss_adv + 1.05 * 0.001), max_epsilon=0.05, min_relax=10.0)
        )

    # (b) 4-population shared outside node: each eps_k = 0.01 (eps_node = 0.04 <= 0.05), K_M = 2e-3 mM,
    # c_0 = 0.25 * K_M = 5e-4 mM -> theta_qss = 0.2.
    # Each theta_0 = 1.0 gives individual delta_k = 0.032 <= 0.05, collective 0.128 > 0.04 (refused).
    # Each theta_0 = 0.46 gives individual delta_k = 0.0104 <= 0.04, collective 0.0416 > 0.04 (refused).
    copies_01 = (
        2.0 * (0.01 * 2e-3) * site_sink.SITES_PER_FMOL
    )  # S = 2e-5 fmol -> (S/V_o)/K_M = 0.01.

    def _four_pop_shared(theta0):
        base_4 = fx.world(
            cells=tuple((f"cell_{i}", 1.0) for i in range(4)),
            nodes=(("ecs_0", 1.0),),
            contacts=tuple((f"contact_{i}", f"cell_{i}", "ecs_0") for i in range(4)),
            faces=(),
            dt=1e-3,
            end=0.5,
            trace_mM=sfx.TRACE_mM,
            concentrations_mM={**{f"cell_{i}": 5e-4 for i in range(4)}, "ecs_0": 5e-4},
        )
        pops_4 = [
            sfx.population(
                f"r{i}",
                patch=f"contact_{i}",
                copies=copies_01,
                sites_per_copy=1,
                alpha=0.5,
                k_on=1e4,
                k_off=10.0,
                k_int=10.0,
                theta0=theta0,
            )
            for i in range(4)
        ]
        return sfx.with_site_occupancy(base_4, pops_4)

    for bad_theta in (1.0, 0.46):
        raw_4 = _four_pop_shared(bad_theta)
        with pytest.raises(ConfigError, match=site_sink.ENVELOPE_INITIAL_MISMATCH):
            parse_spec(_with_lod(raw_4, populations=("r0", "r1", "r2", "r3")))
        # Also refused when split across 4 separate representation entries.
        split_entries = [
            {
                "law": site_sink.LAW_ID,
                "populations": [f"r{i}"],
                "envelope": {
                    "max_epsilon": 0.05,
                    "min_horizon_relaxations": 10.0,
                    "provenance": "p",
                },
            }
            for i in range(4)
        ]
        with pytest.raises(ConfigError, match=site_sink.ENVELOPE_INITIAL_MISMATCH):
            parse_spec(_with_lod(raw_4, entries=split_entries))

    # Multi-population empty start (theta_0 = 0) and admitted collective boundary (0.8 * eps_node).
    empty_4 = parse_spec(_with_lod(_four_pop_shared(0.0), populations=("r0", "r1", "r2", "r3")))
    s4 = empty_4.model.representation_summaries[0]
    assert s4.epsilon_cap == pytest.approx(0.04, rel=1e-12)
    assert s4.per_node[0].initial_mismatch == pytest.approx(0.032, rel=1e-12)
    assert s4.max_initial_mismatch <= s4.epsilon_cap

    # theta_0 = 0.2 + 0.2 = 0.4 -> each delta_k = 0.008, collective = 0.032 = 0.8 * 0.04 <= 0.04.
    ok_4 = parse_spec(_with_lod(_four_pop_shared(0.4), populations=("r0", "r1", "r2", "r3")))
    assert ok_4.model.representation_summaries[0].max_initial_mismatch == pytest.approx(
        0.032, rel=1e-12
    )

    # Edge case n_o(0) == 0 handled cleanly without ZeroDivisionError:
    # theta_0 > 0 refuses ENVELOPE_INITIAL_MISMATCH, theta_0 == 0 admits cleanly.
    for th_zero, should_refuse in ((0.01, True), (0.0, False)):
        fine_spec = parse_spec(_adv_world(th_zero))
        row_s = list(fine_spec.model.species_ids).index(sfx.LIGAND)
        zero_ecs = tuple(
            replace(
                o,
                initial_amount_fmol=tuple(
                    0.0 if idx == row_s else v for idx, v in enumerate(o.initial_amount_fmol)
                ),
            )
            if o.id == "ecs_0"
            else o
            for o in fine_spec.model.extracellular
        )
        zero_base = replace(fine_spec, model=replace(fine_spec.model, extracellular=zero_ecs))
        # Bypass _check_trace_regime by calling lower_site_uptake on a trace=0 ligand declaration.
        site_idx = next(i for i, d in enumerate(fine_spec.model.operators) if d.law == so.LAW_ID)
        site_decl = fine_spec.model.operators[site_idx]
        zero_lig = replace(site_decl.species[0], trace_mM=0.0)
        patched_decl = replace(site_decl, species=(zero_lig,))
        declared = [(so.LAW_ID, patched_decl, fine_spec.experiment.operators[site_idx].data)]
        rep_decl = site_sink.parse_entry(
            {
                "law": site_sink.LAW_ID,
                "populations": ["r0"],
                "envelope": {
                    "max_epsilon": 0.05,
                    "min_horizon_relaxations": 10.0,
                    "provenance": "n_0=0 edge check",
                },
            }
        )
        if should_refuse:
            with pytest.raises(ConfigError, match=site_sink.ENVELOPE_INITIAL_MISMATCH):
                site_sink.lower_site_uptake(zero_base, declared, [rep_decl])
        else:
            plan = site_sink.lower_site_uptake(zero_base, declared, [rep_decl])
            assert plan.summaries[0].max_initial_mismatch == 0.0

    # (c) Passive-buffer (m_b > 0, m_i = 0) reduced partner counted in collective E1.
    # Two populations on ecs_0 (V_o = 1 pL, c_0 = 1e-3 mM), k_on = 1e4, k_off = 10, k_int = 10:
    # K_d = 1e-3 mM, K_M(m_b=1, m_i=1) = 2e-3 mM.
    # Each S = 4e-5 fmol -> (S/V_o)/K_M = 0.02 when uptake active, (S/V_o)/K_d = 0.04 when passive buffer!
    # r_act (m_b=1, m_i=1) contributes 0.02; r_buf (m_b=1, m_i=0 on [0, 0.6)) contributes 0.04 ->
    # collective 0.06 > 0.05 -> REFUSED by ENVELOPE_EPSILON_EXCEEDED!
    copies_02 = 2.0 * (0.02 * 2e-3) * site_sink.SITES_PER_FMOL
    two_base = fx.world(
        cells=(("cell_0", 1.0), ("cell_1", 1.0)),
        nodes=(("ecs_0", 1.0),),
        contacts=(("contact_0", "cell_0", "ecs_0"), ("contact_1", "cell_1", "ecs_0")),
        faces=(),
        dt=1e-3,
        end=1.2,
        trace_mM=sfx.TRACE_mM,
        concentrations_mM=dict(cell_0=1e-3, cell_1=1e-3, ecs_0=1e-3),
    )
    buf_pops = [
        sfx.population(
            "r_act",
            patch="contact_0",
            copies=copies_02,
            k_on=1e4,
            k_off=10.0,
            k_int=10.0,
            theta0=0.0,
        ),
        sfx.population(
            "r_buf",
            patch="contact_1",
            copies=copies_02,
            k_on=1e4,
            k_off=10.0,
            k_int=10.0,
            theta0=0.0,
        ),
    ]
    passive_buf_raw = sfx.with_site_occupancy(
        two_base,
        buf_pops,
        controls={
            ("r_act", "binding"): [(0.0, 1.0)],
            ("r_act", "internalisation"): [(0.0, 1.0)],
            ("r_buf", "binding"): [(0.0, 1.0)],
            ("r_buf", "internalisation"): [(0.0, 0.0), (0.6, 1.0)],
        },
    )
    with pytest.raises(ConfigError, match=site_sink.ENVELOPE_EPSILON_EXCEEDED):
        parse_spec(_with_lod(passive_buf_raw, populations=("r_act", "r_buf")))
    # Also refused across split representation entries.
    with pytest.raises(ConfigError, match=site_sink.ENVELOPE_EPSILON_EXCEEDED):
        parse_spec(
            _with_lod(
                passive_buf_raw,
                entries=[
                    {
                        "law": site_sink.LAW_ID,
                        "populations": ["r_act"],
                        "envelope": {
                            "max_epsilon": 0.05,
                            "min_horizon_relaxations": 10.0,
                            "provenance": "p",
                        },
                    },
                    {
                        "law": site_sink.LAW_ID,
                        "populations": ["r_buf"],
                        "envelope": {
                            "max_epsilon": 0.05,
                            "min_horizon_relaxations": 10.0,
                            "provenance": "p",
                        },
                    },
                ],
            )
        )

    # Control 1: idle epoch (m_b = 0, m_i = 0) on [0, 0.6) contributes 0, then uptake-active
    # (0.02 + 0.02 = 0.04 <= 0.05, Lambda_min * 0.6 = 12 >= 10) on [0.6, 1.2) -> admitted!
    idle_partner_raw = sfx.with_site_occupancy(
        two_base,
        buf_pops,
        controls={
            ("r_act", "binding"): [(0.0, 1.0)],
            ("r_act", "internalisation"): [(0.0, 1.0)],
            ("r_buf", "binding"): [(0.0, 0.0), (0.6, 1.0)],
            ("r_buf", "internalisation"): [(0.0, 0.0), (0.6, 1.0)],
        },
    )
    idle_spec = parse_spec(_with_lod(idle_partner_raw, populations=("r_act", "r_buf")))
    assert idle_spec.model.representation_summaries[0].epsilon_cap == pytest.approx(0.04, rel=1e-12)
    assert idle_spec.model.representation_summaries[0].per_node[0].switch_bolus == 0.0

    # Control 2: an UNREDUCED fine passive-buffer population on the same outside node keeps its
    # own explicit bound state in both fine and coarse worlds and is outside the reduced E1 sum.
    unreduced_buf_raw = sfx.with_site_occupancy(
        two_base,
        [
            sfx.population(
                "r_act",
                patch="contact_0",
                copies=copies_02,
                k_on=1e4,
                k_off=10.0,
                k_int=10.0,
                theta0=0.0,
            ),
            sfx.population(
                "r_fine_buf",
                patch="contact_1",
                copies=10.0 * copies_02,
                k_on=1e4,
                k_off=10.0,
                k_int=None,
                theta0=0.0,
            ),
        ],
    )
    mixed_buf_spec = parse_spec(_with_lod(unreduced_buf_raw, populations=("r_act",)))
    assert mixed_buf_spec.model.representation_summaries[0].mode == "mixed"
    assert mixed_buf_spec.model.representation_summaries[0].epsilon_cap == pytest.approx(
        0.02, rel=1e-12
    )

    # (f) B1: Frozen bound-pool retention on staggered active -> idle transitions.
    # 3 staggered pops sharing ecs_0, each eps = 0.05 (k_on=1e4, k_off=20, k_int=0.01 -> K_M=2.001e-3):
    # r0 active [0, 1) then frozen idle [1, 3); r1 active [1, 2) then frozen idle [2, 3); r2 active [2, 3).
    # At t = 1 s, r0's frozen bound pool + r1's active pool sum to 0.10 > 0.05 -> REFUSED!
    km_freeze = (20.0 + 0.01) / 1e4
    copies_freeze_05 = 2.0 * (0.05 * km_freeze) * site_sink.SITES_PER_FMOL
    three_base = fx.world(
        cells=tuple((f"cell_{i}", 1.0) for i in range(3)),
        nodes=(("ecs_0", 1.0),),
        contacts=tuple((f"contact_{i}", f"cell_{i}", "ecs_0") for i in range(3)),
        faces=(),
        dt=1e-2,
        end=3.0,
        trace_mM=sfx.TRACE_mM,
        concentrations_mM={**{f"cell_{i}": 1e-4 for i in range(3)}, "ecs_0": 1e-4},
    )
    freeze_3_raw = sfx.with_site_occupancy(
        three_base,
        [
            sfx.population(
                f"r{i}",
                patch=f"contact_{i}",
                copies=copies_freeze_05,
                k_on=1e4,
                k_off=20.0,
                k_int=0.01,
                theta0=0.0,
            )
            for i in range(3)
        ],
        controls={
            ("r0", "binding"): [(0.0, 1.0), (1.0, 0.0)],
            ("r0", "internalisation"): [(0.0, 1.0), (1.0, 0.0)],
            ("r1", "binding"): [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)],
            ("r1", "internalisation"): [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)],
            ("r2", "binding"): [(0.0, 0.0), (2.0, 1.0)],
            ("r2", "internalisation"): [(0.0, 0.0), (2.0, 1.0)],
        },
    )
    with pytest.raises(
        ConfigError, match=f"{site_sink.ENVELOPE_EPSILON_EXCEEDED}.*frozen bound pools"
    ):
        parse_spec(_with_lod(freeze_3_raw, populations=("r0", "r1", "r2")))

    # 4 staggered pops each eps = 0.01: refused under max_epsilon=0.01 (collective frozen+active=0.04);
    # under max_epsilon=0.05 admitted with honest node epsilon_cap = 0.04 (not 0.01).
    copies_freeze_01 = 2.0 * (0.01 * km_freeze) * site_sink.SITES_PER_FMOL
    four_freeze_base = fx.world(
        cells=tuple((f"cell_{i}", 1.0) for i in range(4)),
        nodes=(("ecs_0", 1.0),),
        contacts=tuple((f"contact_{i}", f"cell_{i}", "ecs_0") for i in range(4)),
        faces=(),
        dt=1e-2,
        end=4.0,
        trace_mM=sfx.TRACE_mM,
        concentrations_mM={**{f"cell_{i}": 1e-4 for i in range(4)}, "ecs_0": 1e-4},
    )
    freeze_4_controls = {}
    for i in range(4):
        sched = [(0.0, 1.0), (1.0, 0.0)] if i == 0 else [(0.0, 0.0), (float(i), 1.0)]
        if 0 < i < 3:
            sched.append((float(i + 1), 0.0))
        freeze_4_controls[(f"r{i}", "binding")] = sched
        freeze_4_controls[(f"r{i}", "internalisation")] = sched
    freeze_4_raw = sfx.with_site_occupancy(
        four_freeze_base,
        [
            sfx.population(
                f"r{i}",
                patch=f"contact_{i}",
                copies=copies_freeze_01,
                k_on=1e4,
                k_off=20.0,
                k_int=0.01,
                theta0=0.0,
            )
            for i in range(4)
        ],
        controls=freeze_4_controls,
    )
    with pytest.raises(ConfigError, match=site_sink.ENVELOPE_EPSILON_EXCEEDED):
        parse_spec(_with_lod(freeze_4_raw, populations=("r0", "r1", "r2", "r3"), max_epsilon=0.01))
    freeze_4_ok = parse_spec(
        _with_lod(freeze_4_raw, populations=("r0", "r1", "r2", "r3"), max_epsilon=0.05)
    )
    assert freeze_4_ok.model.representation_summaries[0].epsilon_cap == pytest.approx(
        0.04, rel=1e-12
    )

    # Control: constant-K_M single-population active -> idle -> active cycle has switch_bolus == 0
    # and stays admitted.
    const_km_cycle_raw = _lod_world(
        [sfx.population("r0", copies=copies_02, k_on=1e4, k_off=10.0, k_int=10.0, theta0=0.0)],
        controls={
            ("r0", "binding"): [(0.0, 1.0), (0.6, 0.0), (1.2, 1.0)],
            ("r0", "internalisation"): [(0.0, 1.0), (0.6, 0.0), (1.2, 1.0)],
        },
        dt=1e-2,
        end=1.8,
    )
    const_km_spec = parse_spec(_with_lod(const_km_cycle_raw))
    const_km_node = const_km_spec.model.representation_summaries[0].per_node[0]
    assert const_km_node.epsilon_cap == pytest.approx(0.02, rel=1e-12)
    assert const_km_node.switch_bolus == 0.0

    # (g) B2: Cumulative K_M-switching bolus bound (delta_init_node + switch_bolus_node <= epsilon_node).
    # K1: 6 cycles passive (m_b=1, m_i=0, K_M=K_d=1e-4) <-> active (m_b=1, m_i=1, K_M=1.01e-2)
    # starting at exact QSS (delta_init == 0) -> switch_bolus ~= 6 * 0.0495 > eps_node=0.05 -> REFUSED.
    kd_k1 = 1.0 / 1e4
    copies_k1 = 2.0 * (0.05 * kd_k1) * site_sink.SITES_PER_FMOL
    theta_qss_k1 = 1e-4 / (kd_k1 + 1e-4)
    k1_mi = []
    for cyc in range(6):
        k1_mi.append((round(cyc * 1.2, 6), 0.0))
        k1_mi.append((round(cyc * 1.2 + 1.0, 6), 1.0))
    k1_raw = _lod_world(
        [
            sfx.population(
                "r0", copies=copies_k1, k_on=1e4, k_off=1.0, k_int=100.0, theta0=theta_qss_k1
            )
        ],
        controls={("r0", "binding"): [(0.0, 1.0)], ("r0", "internalisation"): k1_mi},
        node_mM=1e-4,
        cell_mM=1e-4,
        dt=1e-2,
        end=7.2,
    )
    with pytest.raises(
        ConfigError, match=f"{site_sink.ENVELOPE_EPSILON_EXCEEDED}.*switch_bolus_node"
    ):
        parse_spec(_with_lod(k1_raw))

    # K3: 6 cycles strictly uptake-active (m_b=1, m_i in {0.005, 1.0}, ZERO idle/passive epochs)
    # at eps_node=0.001, exact QSS start (delta_init == 0) -> switch_bolus ~= 0.00591 > 0.001 -> REFUSED.
    km_k3_low = (1.0 + 0.005 * 100.0) / 1e4
    copies_k3 = 2.0 * (0.001 * km_k3_low) * site_sink.SITES_PER_FMOL
    theta_qss_k3 = 1e-4 / (km_k3_low + 1e-4)
    k3_mi = []
    for cyc in range(6):
        k3_mi.append((round(cyc * 8.2, 6), 0.005))
        k3_mi.append((round(cyc * 8.2 + 8.0, 6), 1.0))
    k3_raw = _lod_world(
        [
            sfx.population(
                "r0", copies=copies_k3, k_on=1e4, k_off=1.0, k_int=100.0, theta0=theta_qss_k3
            )
        ],
        controls={("r0", "binding"): [(0.0, 1.0)], ("r0", "internalisation"): k3_mi},
        node_mM=1e-4,
        cell_mM=1e-4,
        dt=0.1,
        end=49.2,
    )
    with pytest.raises(
        ConfigError, match=f"{site_sink.ENVELOPE_EPSILON_EXCEEDED}.*switch_bolus_node"
    ):
        parse_spec(_with_lod(k3_raw))

    # Single active -> passive -> active cycle (E3 geometry, eps_node = 0.02, bolus = 0.02 * 100/101):
    # - At exact QSS start (delta_init = 0): 0 + 0.019802 <= 0.02 -> ADMITTED, switch_bolus recorded.
    # - With preload delta_init = 0.01 (individually <= 0.02): 0.01 + 0.019802 > 0.02 -> REFUSED!
    km_e3_act = (1.0 + 100.0) / 1e4
    s_e3 = 0.02 * kd_k1
    copies_e3 = 2.0 * s_e3 * site_sink.SITES_PER_FMOL
    theta_qss_e3 = 1e-4 / (km_e3_act + 1e-4)
    e3_controls = {
        ("r0", "binding"): [(0.0, 1.0)],
        ("r0", "internalisation"): [(0.0, 1.0), (0.2, 0.0), (1.2, 1.0)],
    }
    e3_qss_raw = _lod_world(
        [
            sfx.population(
                "r0", copies=copies_e3, k_on=1e4, k_off=1.0, k_int=100.0, theta0=theta_qss_e3
            )
        ],
        controls=e3_controls,
        node_mM=1e-4,
        cell_mM=1e-4,
        dt=1e-2,
        end=1.4,
    )
    e3_qss_spec = parse_spec(_with_lod(e3_qss_raw))
    e3_summary = e3_qss_spec.model.representation_summaries[0]
    expected_bolus = 0.02 * (1.0 - 1.0 / 101.0)
    assert e3_summary.per_node[0].initial_mismatch == pytest.approx(0.0, abs=1e-15)
    assert e3_summary.per_node[0].switch_bolus == pytest.approx(expected_bolus, rel=1e-12)
    assert e3_summary.to_dict()["per_node"][f"{sfx.LIGAND}@ecs_0"]["switch_bolus"] == pytest.approx(
        expected_bolus, rel=1e-12
    )

    # Combined preload (delta_init = 0.01 <= 0.02) + switch_bolus (0.019802 <= 0.02) > 0.02 -> REFUSED.
    theta_preload_e3 = theta_qss_e3 + 0.01 * (1e-4 / s_e3)
    e3_preload_raw = _lod_world(
        [
            sfx.population(
                "r0", copies=copies_e3, k_on=1e4, k_off=1.0, k_int=100.0, theta0=theta_preload_e3
            )
        ],
        controls=e3_controls,
        node_mM=1e-4,
        cell_mM=1e-4,
        dt=1e-2,
        end=1.4,
    )
    with pytest.raises(
        ConfigError, match=f"{site_sink.ENVELOPE_EPSILON_EXCEEDED}.*switch_bolus_node"
    ):
        parse_spec(_with_lod(e3_preload_raw))
