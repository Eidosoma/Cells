"""Operators beside a stage read that stores totals, refused at the definition
(registry/species_registry.py, check_stage_read_rows): the second review's finding 3, verified, and
the lead's ruling, option (a), of 18 November 2026.

At a version-1 buffered node the proton row stores H_eq (free plus bound), and an operator reads
the stored row. So, beside a declared buffer read:
- an operator that names the buffered proton row (here a regulated availability's state input
  of H) would read H_eq/V as free h: refused;
- the water law's osmolyte sum counts the stored rows, so the bound protons count twice: refused;
- the lumen's fill sums the lumen's stored rows the same way, and the closure reads that outside
  node at its declared volume: refused where the read holds rows at an outside node.
The plants are the verifier's worlds (its three-cell and water cases), each with the same world
unbuffered as its admitted control, and for the lumen a buffered cleft (refused today first by the
insertion beside a declared kind) with the registry's rule tested directly. A read that rewrites
no row (the planted exchange kind's identity read) stores no totals, so water beside it is
admitted (the composite kinds' own world). Parse only, with nothing run.
"""

import copy
import math
from types import SimpleNamespace

import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import ConfigError, parse_spec
from cells.operators import restricted_lumen as lumen
from cells.registry import species_registry as registry
from tests import membrane_insertion_fixtures as fx
from validation.compartment_ph_engine import definitions as fr
from validation.tissue import pump_water_fixtures as water
from validation.tissue import regulated_availability_fixtures as rf
from validation.tissue import species_reactions_fixtures as rfx
from validation.tissue import surface_pump_v3_fixtures as fixtures

LN10 = math.log(10.0)
C0_MM, PK, PH, BATH_PH = 1000.0, 7.2, 7.2, 7.4


def h_mM(ph):
    return C0_MM * 10.0 ** (-ph)


def with_buffer_rows(raw, buffered_mM, *, extra_outside=None):
    """raw's @3 block with a proton row H and a two-form buffer row B (pK 7.2 at c0 = 1000 mM): at
    each node named in buffered_mM, B at that total and H at its proton equivalents at pH 7.2
    (their charge in the node's anchor); elsewhere H at the bath's pH with B at the same
    concentration, so the added pair is electroneutral there (a lumen's source must be). Every
    patch and face carries neither row."""
    m = raw["model"]
    m["species"] += [
        dict(id="H", valence=1, standard_mu_RT=0.0),
        dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-PK * LN10),
    ]
    m["standard_concentration_mM"] = C0_MM
    h0, k = h_mM(PH), h_mM(PK)
    for node in (*m["cells"], *m["extracellular"]):
        b = buffered_mM.get(node["id"])
        h_row = h0 + b * h0 / (h0 + k) if b else h_mM(BATH_PH)
        b_row = b if b else h_row
        volume = node["volume_pL"]
        node["initial_amount_fmol"] |= dict(H=h_row * volume, B=b_row * volume)
        node["fixed_charge_equivalent_fmol"] -= h_row * volume - b_row * volume
    for patch in m["membranes"]:
        patch["permeability_m_per_s"] |= dict(H=0.0, B=0.0)
    for face in m.get("faces", ()):
        face["diffusivity_m2_per_s"] |= dict(H=0.0, B=0.0)
    raw["execution"]["material_balance_atol_fmol"] |= dict(H=1e-10, B=1e-10)
    return raw


def declare_buffer(raw, nodes):
    raw["model"]["stage_reads"] = [
        dict(read_id="cells.kind.rapid_proton_buffer@1", proton_row="H", buffers={n: ["B"] for n in nodes},
             k_on_per_mM_s={"B": 1e7})
    ]  # fmt: skip
    return raw


def quiet(raw):
    for group in ("membrane_controls", "channel_controls", "pump_controls"):
        for entry in raw["experiment"][group]:
            entry["schedule"] = [dict(time=0.0, availability=0.0)]
    return raw


def three_cells(*, buffered):
    """The verifier's three-cell plant: heredity cells D with 50, 10 and 0 mM of B at free pH 7.2
    (the first two declared under the buffer read when `buffered`), and a regulated availability
    with two Hill-activation inputs of H in every cell."""
    kind = fixtures.HEREDITY_STATES["D"][:4]
    raw = copy.deepcopy(fixtures.heredity_cells([kind] * 3, dt=1e-3, end_time=0.01))
    cells = [c["id"] for c in raw["model"]["cells"]]
    raw = quiet(with_buffer_rows(raw, {cells[0]: 50.0, cells[1]: 10.0}))
    if buffered:
        declare_buffer(raw, cells[:2])
    raw = cs.frozen_definition(raw)
    states = [
        rf.state("s_free", "all", [("hill_activation", "H", h_mM(PH), 1.0)], on=10.0, off=10.0),
        rf.state("s_hi", "all", [("hill_activation", "H", 20.0, 1.0)], on=10.0, off=10.0),
    ]
    return rf.with_coupling(raw, species=["H"], states=states)


def reactions_with_proton_counter_ion(*, buffered):
    """FR-15 S1: the three-cell plant's world with cells.operator.local_species_reactions@1 making a trace anion X
    with H as its counter-ion (0 -> X + H in cell_0), H flagged counter_ion: beside the buffer read,
    the network names the stored proton row, so check_stage_read_rows refuses it (no new code)."""
    kind = fixtures.HEREDITY_STATES["D"][:4]
    raw = copy.deepcopy(fixtures.heredity_cells([kind] * 3, dt=1e-3, end_time=0.01))
    cells = [c["id"] for c in raw["model"]["cells"]]
    raw = quiet(with_buffer_rows(raw, {cells[0]: 50.0, cells[1]: 10.0}))
    if buffered:
        declare_buffer(raw, cells[:2])
    raw = rfx.with_charged_trace(cs.frozen_definition(raw), "X", -1)
    listed = [rfx.species("X"), dict(rfx.species("H"), counter_ion=True)]
    make = rfx.mass_action("make", {"cells": [cells[0]]}, {}, {"X": 1, "H": 1}, 1e-6)
    # c0 the world's 1000 mM, so H's mu°/RT agrees with the species registry's (one authority).
    return rfx.with_reactions(raw, listed, [make], [("make", None, [(0.0, 1.0)])], c0=C0_MM)


def two_cells_with_water(*, buffered):
    """The verifier's water plant: two heredity cells D with 50 mM of B at free pH 7.2 (the first
    declared under the buffer read when `buffered`), osmotic water on."""
    kind = fixtures.HEREDITY_STATES["D"][:4]
    raw = copy.deepcopy(fixtures.heredity_cells([kind] * 2, dt=1e-3, end_time=0.01))
    cells = [c["id"] for c in raw["model"]["cells"]]
    raw = quiet(with_buffer_rows(raw, {cells[0]: 50.0, cells[1]: 50.0}))
    if buffered:
        declare_buffer(raw, cells[:1])
    return cs.frozen_definition(water.with_water(raw))


def buffered_cleft(*, buffered):
    """The membrane-insertion cleft cell with cells.operator.restricted_cleft_lumen@1 filling its cleft from the
    bath, the cleft (a finite outside node) holding 50 mM of B, declared under the buffer read when
    `buffered`."""
    base = with_buffer_rows(fx.cleft_cell(), {"cleft": 50.0})
    if buffered:
        declare_buffer(base, ["cleft"])
    raw = fx.with_operators(base, fx.furrow_insertion(rate=1e-11, onset=0.002))
    raw["model"]["operators"].append(
        dict(law=lumen.LAW_ID, lumens=[dict(node_id="cleft", source_id="bath_0", gap_width_m=2e-6)])
    )
    return raw


@pytest.mark.parametrize(
    "world, message",
    [
        (three_cells, r"species H is held by the stage read of cells.kind.rapid_proton_buffer@1 at "
                      r"cell_0: cells.operator.species_regulated_availability@1 names or moves it"),
        (two_cells_with_water, r"cells.operator.ideal_osmosis_linear_compliance_water@1 sums every stored row as "
                               "free particles"),
        (reactions_with_proton_counter_ion,
         r"species H is held by the stage read of cells.kind.rapid_proton_buffer@1 at cell_0: "
         r"cells.operator.local_species_reactions@1 names or moves it"),  # FR-15 S1: B4's proton as counter-ion.
    ],
    ids=["regulated_availability", "water", "proton_counter_ion"],
)  # fmt: skip
def test_an_operator_beside_a_stored_total_is_refused_and_the_unbuffered_control_admitted(
    world, message
):
    """Composite worlds with operators beside version 1's read, whose stage rows carry the read's
    law as a third item (P1's selector): the check reads each row's (species, node), so it
    refuses with the row's species and node. Unpacking a whole three-item row would raise a
    ValueError here instead."""
    parse_spec(world(buffered=False))  # The control: the same world with no buffer read.
    with pytest.raises(ConfigError, match=message):
        parse_spec(world(buffered=True))


def test_water_beside_a_read_that_rewrites_no_row_is_admitted():
    """The planted exchange kind's stage read is the identity, and its stage_rows name no row, so
    it stores no totals and water beside it counts nothing twice: admitted. This is the composite
    kinds' world (tests/unit/test_pump_composite_kinds.py), which 3de621a4's rule refused. Water
    beside the buffer read, which rewrites rows, stays refused."""
    from cells.registry import kind_registry
    from tests import kind_fixtures as kf
    from tests.unit.test_pump_composite_kinds import RATE, world

    assert kf.EXCHANGE.stage_read is not None and kf.EXCHANGE.stage_rows(None) == ()
    with kind_registry.scope(kf.registry()):
        parse_spec(cs.frozen_definition(water.with_water(kf.declare(world(), rate=RATE))))
    with pytest.raises(ConfigError, match="sums every stored row as free particles"):
        parse_spec(two_cells_with_water(buffered=True))  # Beside the closure: still refused.


def test_the_lumen_fill_beside_a_buffered_outside_node_is_refused(monkeypatch):
    """The lumen's fill needs the membrane insertion, which today is refused beside any declared
    kind until kinds declare partition roles, so the buffered cleft is refused first by the
    insertion (shown, with the unbuffered cleft admitted). The registry's own rule stands behind
    it, tested directly: a lumen fill beside FR-4's buffer read, which holds rows at its lumen (an
    outside node), is refused; beside the read at the cell alone it is admitted (the control)."""
    parse_spec(buffered_cleft(buffered=False))
    with pytest.raises(
        ConfigError,
        match=r"cells.operator.scheduled_membrane_insertion@1 .* beside declared kinds|cells.operator.restricted_cleft_lumen@1's",
    ):
        parse_spec(buffered_cleft(buffered=True))

    def v1(cell_only):
        raw = fr.development_world(fr.fr4_world())
        if cell_only:
            read = raw["model"]["stage_reads"][0]
            read["buffers"] = {fr.CELL: ["B_c"]}
            read["k_on_per_mM_s"] = {"B_c": read["k_on_per_mM_s"]["B_c"]}
        return parse_spec(raw).model

    cell_only, both = v1(cell_only=True), v1(cell_only=False)  # Parsed before any patch.
    fill = SimpleNamespace(LAW_ID=lumen.LAW_ID, PROCESS=False, species_identities=lambda _: ())
    spec = SimpleNamespace(model=SimpleNamespace(operators=()))
    monkeypatch.setattr(registry, "_entries", lambda _: ((fill, None),))
    monkeypatch.setattr(registry, "_inner_model", lambda _: cell_only)
    registry.check_stage_read_rows(spec)
    monkeypatch.setattr(registry, "_inner_model", lambda _: both)
    with pytest.raises(
        ConfigError,
        match=rf"cells.operator.restricted_cleft_lumen@1's fill .* outside node {fr.LUMEN}",
    ):
        registry.check_stage_read_rows(spec)


def injected_fr4(carrier):
    """FR-4's development world as a composite, with an electrode at its buffered cell carrying
    its current by `carrier` (the binding owner's planted injection, runs/injection-01: carried by
    H+, the energy ledger refuses the run; carried by K+, it closes)."""
    raw = cs.frozen_definition(fr.development_world(fr.fr4_world()))
    raw["model"].setdefault("operators", []).append(
        dict(law="cells.operator.electrode_current_injection@1",
             electrodes=[dict(cell_id=fr.CELL, carriers={carrier: 1.0})])
    )  # fmt: skip
    raw["experiment"]["injection_controls"] = [
        dict(cell_id=fr.CELL, schedule=[dict(time=0.0, current_A=2e-12)])
    ]
    return raw


def test_an_injection_carried_by_a_held_species_is_refused_at_definition():
    """The current injection names its carriers (NamedRow, no identity claim), so an injection
    carried by H+ into a buffered cell is refused at the definition, as every mover of a held row
    is, where the run would refuse at its energy ledger. The K+-carried control is admitted."""
    parse_spec(injected_fr4("K"))
    with pytest.raises(
        ConfigError,
        match=r"species H is held by the stage read of cells.kind.rapid_proton_buffer@1 at cell_0: "
        "cells.operator.electrode_current_injection@1 names or moves it",
    ):
        parse_spec(injected_fr4("H"))


def injection_worlds():
    """Existing worlds with the injection: its own test world (K and M carriers, a heredity cell),
    the same composed with a regulated availability reading K, and FR-4's K-carried composite."""
    from tests.unit.test_current_injection_runs import definition

    alone = definition([(0, 1e-12)])
    coupled = copy.deepcopy(alone)
    cell = coupled["model"]["cells"][0]["id"]
    coupled = rf.with_coupling(
        coupled, species=["K"],
        states=[rf.state("s", [cell], [("hill_activation", "K", 140.0, 4.0)], on=20.0, off=5.0,
                         initial=0.5)],
    )  # fmt: skip
    return [parse_spec(alone), parse_spec(coupled), parse_spec(injected_fr4("K"))]


def test_the_injections_named_carriers_change_no_identity_and_meet_the_two_form_check(
    monkeypatch,
):
    """The three effects of the injection's named carriers, on existing worlds:
    - every species' resolved identity, and its source, is the same as with no names at all: a
      NamedRow sets none, and check_identities compares none;
    - check_two_form_rows passes: the carriers are ions;
    - planted: a carrier that is a two-form row is refused by check_two_form_rows, naming the
      injection, so the check does see the carriers."""
    from cells.operators import current_injection

    for spec in injection_worlds():
        named = registry.identities(spec)
        monkeypatch.setattr(
            current_injection.ElectrodeCurrentInjection, "species_identities", lambda s, d: ()
        )
        assert registry.identities(spec) == named
        monkeypatch.undo()
        registry.check_two_form_rows(spec)
        ops = [op for op, d in registry._entries(spec) if op.LAW_ID == current_injection.LAW_ID]
        assert ops and all(
            isinstance(item, registry.NamedRow)
            for op, d in registry._entries(spec)
            if op.LAW_ID == current_injection.LAW_ID
            for item in registry.operator_identities(op, d)
        )
    with pytest.raises(
        ConfigError,
        match=r"species B_c has two forms .*: cells.operator.electrode_current_injection@1 names it",
    ):
        parse_spec(injected_fr4("B_c"))


def test_monoprotic_buffered_passive_reactions_and_rotors_admission_and_refusals():
    """FR-71: generalized admission of multi-rotor + monoprotic proton buffers (v1 and general) +
    passive proton leak + multiple passive closed reactions sharing buffered H, with fail-closed
    refusals for driven reactions, binder-naming reactions, non-monoprotic or multi-ligand
    closures, mismatched potentials, non-CPU backends, volume changers, and unrelated operators."""
    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_step
    from cells.operators import species_reactions as sr

    ln10 = math.log(10.0)

    def make_world(
        *, mode="v1", with_rotors=True, with_leak=True, with_rxns=True, with_water=False
    ):
        raw = copy.deepcopy(
            fixtures.heredity_cells([fixtures.HEREDITY_STATES["D"][:4]], dt=1e-3, end_time=0.004)
        )
        m = raw["model"]
        cell = m["cells"][0]["id"]
        patch = m["membranes"][0]["id"]
        m["standard_concentration_mM"] = C0_MM
        for s in m["species"]:
            s["standard_mu_RT"] = 0.0
        b1_spec = dict(id="B1", valence=-1, standard_mu_RT=0.0)
        b2_spec = dict(id="B2", valence=-1, standard_mu_RT=0.0)
        if mode == "v1":
            b1_spec["protonated_standard_mu_RT"] = -6.8 * ln10
            b2_spec["protonated_standard_mu_RT"] = -7.6 * ln10
        elif mode == "general":
            b1_spec["forms"] = [
                dict(id="HB1", counts={"H": 1}, standard_mu_RT=-6.8 * ln10, valence=0)
            ]
            b2_spec["forms"] = [
                dict(id="HB2", counts={"H": 1}, standard_mu_RT=-7.6 * ln10, valence=0)
            ]
        m["species"] += [
            dict(id="H", valence=1, standard_mu_RT=0.0),
            b1_spec,
            b2_spec,
            dict(id="HA", valence=0, standard_mu_RT=-7.0 * ln10),
            dict(id="A", valence=-1, standard_mu_RT=0.0),
            dict(id="H2C", valence=0, standard_mu_RT=-14.2 * ln10),
            dict(id="C2", valence=-2, standard_mu_RT=0.0),
        ]
        h0 = h_mM(7.4)
        k1, k2 = h_mM(6.8), h_mM(7.6)
        heq = h0 + 25.0 * h0 / (h0 + k1) + 25.0 * h0 / (h0 + k2)
        for node, h_c, b_c in (
            (m["cells"][0], heq if mode != "none" else h0, 25.0),
            (m["extracellular"][0], h_mM(6.5), 1e-9),
        ):
            v = node["volume_pL"]
            node["initial_amount_fmol"] |= dict(
                H=h_c * v, B1=b_c * v, B2=b_c * v, HA=2.0 * v, A=1.0 * v, H2C=1.0 * v, C2=1.0 * v
            )
            node["fixed_charge_equivalent_fmol"] -= (
                (h_c - 2 * b_c - 1.0 - 2.0) * v
            )
        for p in m["membranes"]:
            p["permeability_m_per_s"] |= dict(H=0.0, B1=0.0, B2=0.0, HA=0.0, A=0.0, H2C=0.0, C2=0.0)
        raw["execution"]["material_balance_atol_fmol"] |= dict.fromkeys(
            ("H", "B1", "B2", "HA", "A", "H2C", "C2"), 1e-10
        )
        if mode == "v1":
            m[proton_buffer.MODEL_KEY] = [
                dict(
                    read_id="cells.kind.rapid_proton_buffer@1",
                    proton_row="H",
                    buffers={cell: ["B1", "B2"]},
                    k_on_per_mM_s={"B1": 1e7, "B2": 1e7},
                )
            ]
        elif mode == "general":
            m[proton_buffer.MODEL_KEY] = [
                dict(
                    read_id="cells.binding.rapid_binding@1",
                    ligand_rows=["H"],
                    proton_row="H",
                    binders={cell: ["B1", "B2"]},
                    k_on_per_mM_s={"B1": {"H": 1e7}, "B2": {"H": 1e7}},
                )
            ]
        if with_rotors:
            m[transporter.MODEL_KEY] = dict(
                populations=[
                    dict(
                        id="m0", host=patch, law=ion_rotary_step.DECLARED_ID,
                        orientation={"N": "a"}, capacity_fmol_s=1e-9, roles={"ion": "H"},
                        parameters=dict(steps_per_turn=10, load_share=0.5, voltage_share=0.5),
                        held_rows=[], one_way=True,
                    ),
                    dict(
                        id="m1", host=patch, law=ion_rotary_step.DECLARED_ID,
                        orientation={"N": "b"}, capacity_fmol_s=1e-9, roles={"ion": "H"},
                        parameters=dict(steps_per_turn=8, load_share=0.5, voltage_share=0.5),
                        held_rows=[], one_way=True,
                    ),
                ],
                rotors=[
                    dict(id="r0", host=patch, count=1, drag=dict(value=0.05, per="rad_per_s"),
                         turned_by="m0", external_source="load"),
                    dict(id="r1", host=patch, count=1, drag=dict(value=0.04, per="rad_per_s"),
                         turned_by="m1", external_source="load"),
                ],
            )
            raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
                dict(rotor_id="r0", torque=[dict(time=0.0, torque_pN_nm=2.0)]),
                dict(rotor_id="r1", torque=[dict(time=0.0, torque_pN_nm=-2.0)]),
            ]
            raw["experiment"]["transporter_controls"] = [
                dict(transporter_id="m0", schedule=[dict(time=0.0, availability=1.0)]),
                dict(transporter_id="m1", schedule=[dict(time=0.0, availability=1.0)]),
            ]
        if with_leak:
            law = passive_routes.LEAK_V2_LAW_ID if mode == "general" else passive_routes.LEAK_LAW_ID
            m[passive_routes.MODEL_KEY] = [
                dict(id="h_leak", patch=patch, law=law, species="H", permeability_m_per_s=1e-6)
            ]
        raw = cs.frozen_definition(water.with_water(raw) if with_water else raw)
        if with_rxns:
            listed = [
                dict(id="H", moieties={"H": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
                dict(
                    id="HA",
                    moieties={"H": 1, "A": 1},
                    standard_mu_RT=-7.0 * ln10,
                    catalogue=None,
                    evidence=None,
                ),
                dict(id="A", moieties={"A": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
                dict(
                    id="H2C",
                    moieties={"H": 2, "C": 1},
                    standard_mu_RT=-14.2 * ln10,
                    catalogue=None,
                    evidence=None,
                ),
                dict(id="C2", moieties={"C": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
            ]
            rxs = [
                dict(
                    id="ha",
                    sites={"cells": [cell]},
                    reactants={"HA": 1},
                    products={"H": 1, "A": 1},
                    law=sr.PASSIVE_LAW,
                    forward_rate_per_s=2.0,
                    factors=[],
                ),
                dict(
                    id="h2c",
                    sites={"cells": [cell]},
                    reactants={"H2C": 1},
                    products={"H": 2, "C2": 1},
                    law=sr.PASSIVE_LAW,
                    forward_rate_per_s=1.0,
                    factors=[],
                ),
            ]
            raw = rfx.with_reactions(
                raw,
                listed,
                rxs,
                [("ha", None, [(0.0, 1.0)]), ("h2c", None, [(0.0, 1.0)])],
                c0=C0_MM,
            )
        return raw

    # Admissions across all buffer modes (none, v1, general) with 2 rotors + leak + 2 rxns
    for mode in ("none", "v1", "general"):
        parse_spec(make_world(mode=mode, with_rotors=True, with_leak=True, with_rxns=True))

    # Refusal 1: driven reaction beside proton buffer or rotor
    for mode in ("none", "v1", "general"):
        bad = make_world(mode=mode)
        rx = bad["model"]["operators"][0]["reactions"][0]
        rx["law"] = "mass_action"
        rx["rate_constant"] = rx.pop("forward_rate_per_s")
        with pytest.raises(ConfigError, match="only passive closed reactions"):
            parse_spec(bad)

    # Refusal 2: reaction naming inert binder row
    for mode in ("v1", "general"):
        bad = make_world(mode=mode)
        bad["model"]["operators"][0]["species"].append(
            dict(id="B1", moieties={"B1": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None)
        )
        with pytest.raises(ConfigError, match="inert buffer row|forms|stage read"):
            parse_spec(bad)

    # Refusal 3: diprotic binder in general closure beside passive H reactions
    bad_dip = make_world(mode="general")
    b1 = next(e for e in bad_dip["model"]["species"] if e["id"] == "B1")
    b1["forms"].append(dict(id="H2B1", counts={"H": 2}, standard_mu_RT=-20.0, valence=1))
    with pytest.raises(ConfigError, match="monoprotic one-site proton buffer"):
        parse_spec(bad_dip)

    # Refusal 4: mismatched standard_mu_RT
    bad_mu = make_world(mode="v1")
    h_entry = next(s for s in bad_mu["model"]["operators"][0]["species"] if s["id"] == "H")
    h_entry["standard_mu_RT"] = 2.0
    with pytest.raises(ConfigError, match="standard_mu_RT|standard potential"):
        parse_spec(bad_mu)

    # Refusal 5: non-CPU backend (rotorless buffered reactions & reactionless buffered rotors)
    for mode in ("v1", "general"):
        bad_gpu_rxn = make_world(mode=mode, with_rotors=False, with_leak=False, with_rxns=True)
        bad_gpu_rxn["execution"]["backend"] = "gpu"
        with pytest.raises(ConfigError, match="cpu backend only"):
            parse_spec(bad_gpu_rxn)
        bad_gpu_rot = make_world(mode=mode, with_rotors=True, with_leak=False, with_rxns=False)
        bad_gpu_rot["execution"]["backend"] = "gpu"
        expected = "has no derivative" if mode == "v1" else "cpu backend only"
        with pytest.raises(ConfigError, match=expected):
            parse_spec(bad_gpu_rot)

    # Refusal 6: schema-valid volume-changing operators (water, lumens, cell replacement v2)
    from types import SimpleNamespace

    from cells.registry import buffered_proton_composition as bpc

    # Control: schema-valid OsmoticWater + passive reactions parses when unbuffered & rotorless
    water_rx_spec = parse_spec(
        make_world(mode="none", with_rotors=False, with_leak=False, with_rxns=True, with_water=True)
    )
    rx_decl = next(
        op for op in water_rx_spec.model.operators if op.law == bpc.REACTIONS_LAW_ID
    )
    assert (
        bpc._volume_changing_operator(water_rx_spec)
        == "cells.operator.ideal_osmosis_linear_compliance_water@1"
    )
    reason = bpc.passive_reactions_refusal(water_rx_spec, rx_decl, require_buffer=False)
    assert reason is not None and "volume-changing operator" in reason
    # Schema-valid OsmoticWater refused at parse beside buffer or rotors
    with pytest.raises(ConfigError, match="sums every stored row as free particles"):
        parse_spec(
            make_world(
                mode="v1", with_rotors=False, with_leak=False, with_rxns=True, with_water=True
            )
        )
    with pytest.raises(ConfigError, match="refused beside the rotor|volume-changing operator"):
        parse_spec(
            make_world(
                mode="none", with_rotors=True, with_leak=False, with_rxns=True, with_water=True
            )
        )
    # Direct volume-changer detection across all four volume-modifying operator laws
    for law_id in (
        "cells.operator.ideal_osmosis_linear_compliance_water@1",
        "cells.operator.restricted_cleft_lumen@1",
        "cells.operator.restricted_cleft_lumen@2",
        "cells.operator.scheduled_cell_replacement@2",
    ):
        probe_spec = SimpleNamespace(
            execution=water_rx_spec.execution,
            model=SimpleNamespace(operators=(SimpleNamespace(law=law_id), rx_decl), kinds=()),
        )
        assert bpc._volume_changing_operator(probe_spec) == law_id
        ref = bpc.passive_reactions_refusal(probe_spec, rx_decl, require_buffer=False)
        assert ref is not None and f"volume-changing operator {law_id}" in ref
