"""FR-59's development worlds (docs/EMPTY_POOL_TRANSPORT_DESIGN.md §5.2 and §15): invented values,
never a registered world. Definitions only, for the tests, the D148 round and the D327 probe.

``cell_pool``: one cell and one finite outside pool of 1 pL each, the pool the gauge, one patch of
1000 um^2 and 10 pF at -50 mV with the Na/K cycle (the design probes' constants), and the pool's
potassium at a declared start (a trace in landing 1). With ``bath=True`` the cell also faces a held
bath, at a declared potential, through a second patch with a Cl route and K and Na leak populations
(the design note's probe F). ``bookings`` gives the model's heat_bookings; EXACT_PICKS picks the
exact booking for every class it serves.
"""

import copy
import math

F = 6.02214076e23 * 1.602176634e-19
CHARGE_PER_FMOL = F * 1e-15
TEMPERATURE_K = 310.15
CAPACITANCE_F, AREA_M2, VOLTAGE_V = 1e-11, 1e-9, -0.050
INSIDE_mM = dict(Na=12.0, K=140.0, Cl=10.0)
OUTSIDE_mM = dict(Na=145.0, Cl=145.0)
BATH_mM = dict(Na=145.0, K=5.0, Cl=150.0)
VALENCE = dict(Na=1, K=1, Cl=-1)
PUMP = dict(capacity_fmol_per_s=0.1, km_na_mM=12.0, km_k_mM=0.2, km_atp_mM=0.5, atp_mM=1.5,
            adp_mM=0.1, pi_mM=0.1, delta_g0_J_per_mol=-37000.0)  # fmt: skip
ARS = "cells.solver.imex_ars222_face_electromigration@1"
EULER = "cells.solver.imex_euler_face_electromigration@1"
EXACT = "cells.heat.exact_free_energy_heat@1"
EXACT_PICKS = {"channels": EXACT, "membranes": EXACT, "pumps": EXACT}
POSITIVE_PUMP = "cells.cycle.nak_atp_mass_action_positive@1"
NONNEGATIVE_PUMP = "cells.cycle.nak_atp_mass_action_nonnegative@1"
ALWAYS = ({"time": 0.0, "availability": 1.0},)


def _node(name, mM, charge, *, reservoir=None, boundary=0.0):
    amounts = dict(mM)  # 1 pL: fmol = mM.
    node = dict(
        id=name,
        volume_pL=1.0,
        initial_amount_fmol=amounts,
        fixed_charge_equivalent_fmol=charge / CHARGE_PER_FMOL
        - math.fsum(VALENCE[s] * amounts[s] for s in VALENCE),
        initial_charge_C=charge,
    )
    if reservoir is not None:
        node |= dict(reservoir=reservoir, boundary_potential_V=boundary)
    return node


def cell_pool(
    k_out_mM,
    *,
    dt=1e-3,
    steps=4,
    leak=None,
    bath=False,
    phi_b=0.0,
    bookings=None,
    solver=ARS,
    capacity=None,
    observe_every=1,
    pump_law=None,
    initially_empty=None,
):
    """The world's raw definition (the module docstring); leak: the first patch's own
    permeabilities {species: m/s} (none by default). pump_law defaults to the positive parity law;
    initially_empty (FR-59 landing 2) is omitted unless passed."""
    q = CAPACITANCE_F * VOLTAGE_V
    pump = dict(
        id="pump",
        law=POSITIVE_PUMP if pump_law is None else pump_law,
        roles=dict(sodium="Na", potassium="K"),
        stoichiometry=dict(Na=-3, K=2),
        capacity_fmol_per_s=PUMP["capacity_fmol_per_s"] if capacity is None else capacity,
        km_na_mM=PUMP["km_na_mM"],
        km_k_mM=PUMP["km_k_mM"],
        km_atp_mM=PUMP["km_atp_mM"],
        metabolism=dict(
            kind="cells.fuel_kind.maintained_chemical_reservoirs@1",
            **{k: PUMP[k] for k in ("atp_mM", "adp_mM", "pi_mM", "delta_g0_J_per_mol")},
        ),
    )
    patch = dict(
        id="patch", inside="cell", outside="pool", area_m2=AREA_M2, capacitance_F=CAPACITANCE_F,
        permeability_m_per_s=dict(Na=0.0, K=0.0, Cl=0.0) | dict(leak or {}),
        law="cells.route.constant_field@1", pump=pump, calcium_pump=None,
    )  # fmt: skip
    cell = _node("cell", INSIDE_mM, (2 if bath else 1) * q)
    pool = _node("pool", OUTSIDE_mM | dict(K=k_out_mM), -q, reservoir=False)
    model = dict(
        id="cells.model.resolved_pump_tissue@3",
        temperature_K=TEMPERATURE_K,
        species=[dict(id=s, valence=z) for s, z in VALENCE.items()],
        cells=[cell],
        extracellular=[pool],
        membranes=[patch],
        junctions=[],
        faces=[],
        channels=[],
        closure=dict(
            law="cells.field_closure.resolved_capacitor_components_current_continuity@1",
            gauge_reference="pool",
        ),
    )
    end = dt * steps
    times = sorted({*(k * dt for k in range(0, steps + 1, observe_every)), end})
    experiment = dict(
        end_time=end,
        observation_times=times,
        membrane_controls=[dict(membrane_id="patch", schedule=[dict(c) for c in ALWAYS])],
        junction_controls=[],
        pump_controls=[dict(pump_id="pump", schedule=[dict(c) for c in ALWAYS])],
        calcium_pump_controls=[],
        channel_controls=[],
    )
    execution = dict(
        dt=dt, backend="cpu", precision="float64", solver=solver, jit=True, max_steps=steps + 8,
        max_trace_bytes=2**31, capacity=1, extracellular_capacity=1, membrane_capacity=1,
        edge_capacity=0, face_capacity=0, channel_capacity=0,
        field_solver="cells.solver.capacitive_reduction_gauged_damped_newton@2",
        material_balance_atol_fmol=dict(Na=1e-10, K=1e-10, Cl=1e-10),
    )  # fmt: skip
    if bath:
        model["extracellular"].append(_node("bath", BATH_mM, 0.0, reservoir=True, boundary=phi_b))
        model["closure"]["gauge_reference"] = None
        model["membranes"].append(
            dict(
                id="wall", inside="cell", outside="bath", area_m2=AREA_M2,
                capacitance_F=CAPACITANCE_F, permeability_m_per_s=dict(Na=0.0, K=0.0, Cl=5e-11),
                law="cells.route.constant_field@1", pump=None, calcium_pump=None,
            )  # fmt: skip
        )
        model["channels"] = [
            dict(id="k_leak", membrane_id="wall", kinetic_law="cells.channel.kleak_always_open@1",
                 max_permeability_m_per_s=2e-10, abundance=1.0, initial_gate=[],
                 permeant_ions=[dict(species_id="K", relative_permeability=1.0)]),
            dict(id="na_leak", membrane_id="wall", kinetic_law="cells.channel.naleak_always_open@1",
                 max_permeability_m_per_s=5e-12, abundance=1.0, initial_gate=[],
                 permeant_ions=[dict(species_id="Na", relative_permeability=1.0)]),
        ]  # fmt: skip
        experiment["membrane_controls"] = [
            dict(membrane_id=k, schedule=[dict(c) for c in ALWAYS]) for k in ("patch", "wall")
        ]
        experiment["channel_controls"] = [
            dict(channel_id=k, schedule=[dict(c) for c in ALWAYS]) for k in ("k_leak", "na_leak")
        ]
        execution.update(extracellular_capacity=2, membrane_capacity=2, channel_capacity=2)
    if bookings:
        model["heat_bookings"] = dict(bookings)
    if initially_empty is not None:
        model["initially_empty"] = {k: list(v) for k, v in initially_empty.items()}
    return dict(schema_version=1, model=model, experiment=experiment, execution=execution)


# D327's options beside the exact charged booking (validation/empty_pool_transport/d327_probe.py and
# tests/unit/test_heat_bookings_formula.py): edits of cell_pool's bath world, each returning it.
BLOCK = {  # FR-51's B1 (FR-64's probe's), on the gate-free K leak population.
    "law": "cells.channel_block.open_channel_block_weighted_modes@1",
    "blocker": {"id": "blocker", "valence": 4, "side": "inside", "concentration_mM": 5e-3},
    "modes": [
        {"weight": 0.6, "k0_mM": 1e-3, "electrical_distance": 0.85},
        {"weight": 0.4, "k0_mM": 1e-1, "electrical_distance": 0.30},
    ],
}


def with_leak_options(raw, *, block=False, shift=False, records=False):
    """The bath world's K leak population with an option: FR-51's block, FR-64's shift (on the
    block), @3's own one-way records (on the wall's Cl route and the K leak)."""
    m = raw["model"]
    channel = next(c for c in m["channels"] if c["id"] == "k_leak")
    if block:
        channel["block"] = copy.deepcopy(BLOCK)
    if shift:
        channel["voltage_shift"] = {"block": {"reversal_of": "K"}}
    if records:
        m["one_way_records"] = [
            dict(entity="membrane", id="wall", species=["Cl"]),
            dict(entity="channel", id="k_leak", species=["K"]),
        ]
    return raw


def with_calcium_pump(raw):
    """A calcium pump on the patch, moving Ca that no exact mover moves."""
    from validation.tissue import surface_pump_v2_fixtures as calcium

    m = raw["model"]
    m["species"].append(dict(id="Ca", valence=2))
    for owner, mM in ((m["cells"][0], 1e-4), *((node, 2.0) for node in m["extracellular"])):
        owner["initial_amount_fmol"]["Ca"] = mM  # 1 pL.
        owner["fixed_charge_equivalent_fmol"] -= 2 * mM
    for patch in m["membranes"]:
        patch["permeability_m_per_s"]["Ca"] = 0.0
    m["membranes"][0]["calcium_pump"] = calcium.calcium_pump(0)
    raw["experiment"]["calcium_pump_controls"] = [
        dict(pump_id="calcium_pump_0", schedule=[dict(time=0.0, availability=1.0)])
    ]
    raw["execution"]["material_balance_atol_fmol"]["Ca"] = 1e-10
    return raw


def with_neutral_face(raw):
    """A neutral species S at every node, carried by a face from the pool to the bath alone."""
    m = raw["model"]
    m["species"].append(dict(id="S", valence=0))
    for owner in (*m["cells"], *m["extracellular"]):
        owner["initial_amount_fmol"]["S"] = 0.5
    for patch in m["membranes"]:
        patch["permeability_m_per_s"]["S"] = 0.0
    m["faces"] = [
        dict(id="drain", sender="pool", receiver="bath", area_m2=1e-10, length_m=1e-5,
             diffusivity_m2_per_s=dict(Na=0.0, K=0.0, Cl=0.0, S=1e-12),
             law="cells.route.logmean_electrodiffusion@1")
    ]  # fmt: skip
    raw["execution"]["face_capacity"] = 1
    raw["execution"]["material_balance_atol_fmol"]["S"] = 1e-10
    return raw


def with_field_solver(solver):
    def edit(raw):
        raw["execution"]["field_solver"] = solver
        return raw

    return edit


# {option: its edit}, the probe's admissions beside the booking.
OPTIONS = {
    "FR-51's block": lambda raw: with_leak_options(raw, block=True),
    "FR-64's shift": lambda raw: with_leak_options(raw, block=True, shift=True),
    "@3's own one-way records": lambda raw: with_leak_options(raw, records=True),
    "a calcium pump on other rows": with_calcium_pump,
    "a neutral face on other rows": with_neutral_face,
}
# The options whose every charge mover books exactly, so the energy ledger closes to rounding;
# beside a tableau-booked mover it closes to that mover's quadrature instead.
EXACT_ALONE = ("FR-51's block", "FR-64's shift", "@3's own one-way records")
