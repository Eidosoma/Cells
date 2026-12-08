"""B4: FR-4's rapid-buffer closure as the inner model's stage read (cells.kind.rapid_proton_buffer@1).

docs/INNER_MODEL_V4_DESIGN.md §7.4 (g) 1, (k); docs/COMPARTMENT_PH_TRANSFER_DESIGN.md §4; the F3
criterion of §15.6. A heredity cell D gains a proton row H and a buffer row B (base valence -1,
pK 7.2 from the registry's potentials at c0 = 1000 mM), 50 mM of buffer at pH 7.2 in the cell
and an unbuffered held bath at pH 7.4:
- the read gives h = 10^-7.2 M at the buffered cell and h = H at the bath;
- charge and field: with or without the closure, the potentials are the same bits; with every
  route at availability 0 the closure moves nothing;
- material and energy: protons carried out of the buffered cell (the planted charged carrier,
  B5's role) leave H_eq by exactly what moved, and the energy ledger closes with the closure's
  declared term as stored free energy; without that term it fails;
- admission: an inner route for H at the buffered node is refused; the envelope refuses a k_on
  outside it at the definition and admits the declared one; buffered held baths (FR-80) are
  admitted and price reservoir work at equilibrium free concentrations while failing closed on
  cells.operator.scheduled_bath_composition@1, structure=None, projective, and unknown stage reads;
- a failed read (the protons gone) refuses the step.
"""

import copy
import math

import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.definitions.surface_pump_v3_spec import control_values
from cells.execution.errors import NumericalError
from cells.execution.runner import run
from cells.kinds import proton_buffer
from cells.laws.electrochemistry import CHARGE_PER_FMOL
from cells.registry import kind_registry
from cells.registry.models import get_model
from tests import kind_fixtures
from validation.tissue import pump_water_fixtures as water_fixtures

LN10 = math.log(10.0)
C0_MM = 1000.0
PK = 7.2
BUFFER_MM = 50.0
CELL_PH, BATH_PH = 7.2, 7.4


def h_mM(ph):
    return C0_MM * 10.0 ** (-ph)


def buffered_world(*, end_time=0.004, k_on=1e7, quiet=False, h_route=0.0, declare=True):
    """Heredity cell D with H and B rows; the closure declared on the cell (B at a trace in the
    bath, undeclared there). quiet: every route, channel and pump at availability 0."""
    raw = copy.deepcopy(water_fixtures.heredity_cell("D", end_time=end_time))
    m = raw["model"]
    m["species"] += [
        dict(id="H", valence=1, standard_mu_RT=0.0),
        dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-PK * LN10),
    ]
    m["standard_concentration_mM"] = C0_MM
    h0, k = h_mM(CELL_PH), h_mM(PK)
    for node, h_eq, b in (
        (m["cells"][0], h0 + BUFFER_MM * h0 / (h0 + k), BUFFER_MM),
        (m["extracellular"][0], h_mM(BATH_PH), 1e-9),
    ):
        volume = node["volume_pL"]
        node["initial_amount_fmol"] |= dict(H=h_eq * volume, B=b * volume)
        node["fixed_charge_equivalent_fmol"] -= h_eq * volume - b * volume
    for patch in m["membranes"]:
        patch["permeability_m_per_s"] |= dict(H=h_route, B=0.0)
    raw["execution"]["material_balance_atol_fmol"] |= dict(H=1e-10, B=1e-10)
    if quiet:
        for group in ("membrane_controls", "channel_controls", "pump_controls"):
            for entry in raw["experiment"][group]:
                entry["schedule"] = [dict(time=0.0, availability=0.0)]
    if declare:
        m[proton_buffer.MODEL_KEY] = read({m["cells"][0]["id"]: ["B"]}, {"B": k_on})
    return raw


def read(buffers, k_on):
    """The stage_reads declaration in FR-4's form
    (validation/compartment_ph_engine/definitions.py)."""
    return [
        dict(
            read_id="cells.kind.rapid_proton_buffer@1",
            proton_row="H",
            buffers=buffers,
            k_on_per_mM_s=k_on,
        )
    ]


def host(spec):
    impl = get_model(spec.model)
    state, p = impl.initial_values(spec)
    control = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
    return impl, state, p, control


def test_the_read_gives_free_protons_and_leaves_charge_and_field():
    spec = parse_spec(buffered_world())
    impl, state, p, control = host(spec)
    assert [k for k, _ in impl.structure.kinds] == [proton_buffer.KIND_ID]
    values = impl.readouts(state, control, p, xp=np)
    assert values.valid
    read, valid = proton_buffer.stage_read(state, p, xp=np)
    assert valid
    row = list(spec.model.species_ids).index("H")
    ci = (p.amount_reference + read.amount_increment)[row] / p.volume
    co = (p.extracellular_amount_reference + read.extracellular_amount_increment)[row]
    assert float(ci[0]) == pytest.approx(h_mM(CELL_PH), rel=1e-9)  # Free h at the buffered cell.
    stored = p.extracellular_amount_reference + state.extracellular_amount_increment
    assert float(co[0]) == float(stored[row, 0])  # The bath is read as stored.
    h, ph = proton_buffer.readouts(state, state, None, control, p, xp=np)
    assert float(ph[0]) == pytest.approx(CELL_PH, abs=1e-9)
    assert float(ph[1]) == pytest.approx(BATH_PH, abs=1e-9)
    assert float(np.sum(proton_buffer.ledger_terms(state, p, xp=np)["stored_pJ"])) == 0.0
    plain = parse_spec(buffered_world(declare=False))
    impl0, state0, p0, control0 = host(plain)
    base = impl0.readouts(state0, control0, p0, xp=np)
    assert values.field.potential_V.tobytes() == base.field.potential_V.tobytes()


def test_two_buffers_take_the_kernels_bisection_and_agree_with_one():
    """Two identical buffers of 25 mM at pK 7.2 are one of 50 mM: the kernel's bisection (two
    buffer rows) gives the closed form's h (one row) to rounding, and its declared term too."""
    raw = buffered_world()
    m = raw["model"]
    m["species"].append(dict(m["species"][-1], id="B2"))
    for node in (*m["cells"], *m["extracellular"]):
        half = node["initial_amount_fmol"]["B"] / 2
        node["initial_amount_fmol"] |= dict(B=half, B2=half)
    for patch in m["membranes"]:
        patch["permeability_m_per_s"]["B2"] = 0.0
    raw["execution"]["material_balance_atol_fmol"]["B2"] = 1e-10
    cell = m["cells"][0]["id"]
    m[proton_buffer.MODEL_KEY] = read({cell: ["B", "B2"]}, {"B": 1e7, "B2": 1e7})
    two = parse_spec(raw)
    impl, state, p, control = host(two)
    assert impl.structure.kinds == ((proton_buffer.KIND_ID, (2,)),)
    h_two, _ = proton_buffer.readouts(state, state, None, control, p, xp=np)
    one = parse_spec(buffered_world())
    impl1, state1, p1, control1 = host(one)
    h_one, _ = proton_buffer.readouts(state1, state1, None, control1, p1, xp=np)
    assert float(h_two[0]) == pytest.approx(float(h_one[0]), rel=1e-12)
    terms = [
        float(np.sum(proton_buffer._declared_terms(q, proton_buffer._amounts(s, q, np), xp=np)))
        for s, q in ((state, p), (state1, p1))
    ]
    assert terms[0] == pytest.approx(terms[1], rel=1e-9)


def test_with_only_the_closure_nothing_moves():
    result = run(parse_spec(buffered_world(quiet=True)))
    final = result.final.state
    for name in ("amount_increment", "extracellular_amount_increment"):
        assert not np.any(np.asarray(getattr(final, name))), name
    volts = result.observations.membrane_voltage_V
    assert volts[-1].tobytes() == volts[0].tobytes()
    assert result.observations.pH[-1, 0] == pytest.approx(CELL_PH, abs=1e-9)


def with_standard_part(state, p, *, xp):
    """The kernel's term as it stands: B4's term plus the proton's standard part on the stored
    proton equivalents, RT n (mu°_H/RT - ln c0), whose change @3's reservoir work never books."""
    from cells.laws.electrochemistry import R

    amounts = proton_buffer._amounts(state, p, xp)
    start = xp.concatenate((p.amount_reference, p.extracellular_amount_reference), axis=1)
    row = p.proton_buffer_rows[0]
    standard = p.proton_buffer_proton_mu_RT - xp.log(p.proton_buffer_c0_mM)
    extra = 1e-3 * R * p.temperature * (amounts[row] - start[row]) * standard
    stored = proton_buffer.ledger_terms(state, p, xp=xp)["stored_pJ"]
    return dict(stored_pJ=stored + extra)


def carried(*, ledger=True, rate=1e-3, k_on=1e7, end_time=0.004):
    """The buffered world (routes quiet) with H+ carried out of the cell by the planted carrier,
    under a registry holding the carrier and the closure (its stored term dropped if not ledger,
    or taken with the proton's standard part if ledger == "standard")."""
    from dataclasses import replace

    kind = proton_buffer.PROTON_BUFFER
    if not ledger:
        kind = replace(kind, ledger_terms=None)
    elif ledger == "standard":
        kind = replace(kind, ledger_terms=with_standard_part)
    kinds = kind_fixtures.registry(kind_fixtures.carrier(), kind)
    raw = buffered_world(quiet=True, k_on=k_on, end_time=end_time)
    return kinds, kind_fixtures.declare_carrier(raw, species="H", rate=rate)


def test_carried_protons_close_material_and_energy_with_the_declared_term():
    kinds, raw = carried()
    with kind_registry.scope(kinds):
        spec = parse_spec(raw)
        result = run(spec)  # Every row's host checks, the energy ledger with the stored term.
    final, obs = result.final.state, result.observations
    row = list(spec.model.species_ids).index("H")
    moved = 1e-3 * spec.experiment.end_time
    assert float(final.carrier_transferred[row, 0]) == pytest.approx(moved, rel=1e-12)
    assert float(final.amount_increment[row, 0]) == pytest.approx(-moved, rel=1e-12)  # H_eq.
    b = list(spec.model.species_ids).index("B")
    assert float(final.amount_increment[b, 0]) == 0.0  # Buffer totals never move.
    assert obs.pH[-1, 0] > CELL_PH  # Protons left: the cell alkalinises a little.
    # Gap 7: the running extrema over every stage (the margin; a breach would refuse the step).
    lag = np.asarray(final.proton_buffer_max_lag_pH)
    assert 0.0 < float(lag[0]) <= 1e-3 and float(lag[1]) == 0.0  # Buffered cell; bath.
    low, high = np.asarray(final.proton_buffer_min_pH), np.asarray(final.proton_buffer_max_pH)
    assert float(low[0]) == pytest.approx(CELL_PH, abs=1e-9)  # The start's stage: pH rises.
    assert CELL_PH < float(high[0]) <= float(obs.pH[-1, 0])  # The last stage precedes the end.
    charge = CHARGE_PER_FMOL * moved
    assert float(final.electrode_charge_transferred_C[0]) == pytest.approx(charge, rel=1e-9)
    assert result.diagnostics["max_energy_balance_relative"] < 1e-3
    for planted in (False, "standard"):  # No term; the kernel's term with the standard part.
        kinds, raw = carried(ledger=planted)
        with kind_registry.scope(kinds):
            with pytest.raises(NumericalError, match="accounting failed: energy"):
                run(parse_spec(raw))


def test_the_closure_runs_on_the_vector_window_path():
    """The carried-proton world through one compiled window: every row passes the device checks,
    the closure's read and its stored term included (traced under jax.numpy)."""
    from cells.execution import vector_windows
    from cells.execution.batch import BatchSpec, WorldSpec
    from cells.execution.windows import WindowPolicy

    steps, big = 4, 2**53 - 1
    kinds, raw = carried()
    with kind_registry.scope(kinds):
        spec = parse_spec(raw)
        batch = BatchSpec((WorldSpec(1, spec),), 1, big, big)
        window = next(
            iter(vector_windows.iter_vector_windows(batch, WindowPolicy(steps, "checkpoints")))
        )
        names = get_model(spec.model).STATE_TYPE._fields
    final = window.checkpoints[1].state
    row = list(spec.model.species_ids).index("H")
    moved = float(np.asarray(final[names.index("carrier_transferred")])[row, 0])
    assert moved == pytest.approx(1e-3 * steps * spec.execution.dt, rel=1e-9)
    increment = np.asarray(final[names.index("amount_increment")])
    assert float(increment[row, 0]) == pytest.approx(-moved, rel=1e-9)


LEAK_M_S = 6e-7  # FR-4's proton leak (6e-5 cm/s).


def leak_route(**overrides):
    """The proton leak in FR-4's form (validation/compartment_ph_engine/definitions.py)."""
    entry = dict(
        id="proton_leak_0",
        patch="membrane_0",
        law="cells.route.proton_constant_field_leak@1",
        permeability_m_per_s=LEAK_M_S,
    )
    return entry | overrides


def leaky_world(**kwargs):
    raw = buffered_world(**kwargs)
    raw["model"]["passive_routes"] = [leak_route()]
    return raw


def test_the_proton_leak_reads_free_h_and_joins_the_stage_rule():
    """cells.kind.passive_routes@1's charged law: its flux is the kernel's at the closure's free h (not
    H_eq / V) and the patch voltage, it is the patch's only H flux (gap 9), and its slope
    conductance joins membrane_rate (gap 5)."""
    from cells.kinds import passive_routes
    from cells.laws.transport import proton_leak
    from validation.tissue.surface_pump_v3_fixtures import HEREDITY_AREA_M2

    spec = parse_spec(leaky_world())
    impl, state, p, control = host(spec)
    kinds = {k for k, _ in impl.structure.kinds}
    assert kinds == {passive_routes.KIND_ID, proton_buffer.KIND_ID}
    values = impl.readouts(state, control, p, xp=np)
    assert values.valid
    row = list(spec.model.species_ids).index("H")
    t = spec.model.temperature_K
    voltage = float(values.field.rates.membrane_voltage_V[0])
    args = (h_mM(CELL_PH), h_mM(BATH_PH), voltage, t, HEREDITY_AREA_M2, LEAK_M_S, 1.0)
    inward = float(proton_leak.flux_fmol_s(*args, xp=np))
    outward = float(values.field.rates.membrane_flux_fmol_s[row, 0])
    assert outward == pytest.approx(-inward, rel=1e-8)  # At free h, the patch's only H mover.
    plain = parse_spec(buffered_world())
    impl0, state0, p0, control0 = host(plain)
    added = impl.membrane_rate(state, control, p, xp=np) - impl0.membrane_rate(
        state0, control0, p0, xp=np
    )
    slope = float(proton_leak.conductance_S(*args, xp=np))
    assert float(added) == pytest.approx(slope / p.membrane_capacitance[0], rel=1e-9)


def test_the_proton_leak_runs_with_every_ledger():
    result = run(parse_spec(leaky_world()))  # Host checks: material, charge, energy.
    heat = np.asarray(result.final.state.passive_dissipated_energy_pJ)
    assert float(heat[0]) > 0.0  # Tableau-booked, never exact: a charged route.


def test_the_proton_leaks_admission():
    # A single-form row of another valence is the kind's own refusal (M, the world's valence -1
    # anion). The buffer's two-form row B is refused first by the species registry, whose checks
    # run ahead of the kinds': its moved_in_step joins the kinds' moved_rows (the operators'
    # registry join), so check_two_form_rows sees the leak's route.
    for overrides, message in (
        (dict(patch=None, junction="j"), "the proton leak sits on a membrane patch"),
        (dict(species="Na"), "is not the closure's proton row"),
        (dict(species="M"), "carries a valence \\+1 proton row"),
        (
            dict(species="B"),
            "species B has two forms .*cells.route.proton_constant_field_leak@1\\) at cell_0 moves "
            "its cell "
            "rows, and no law declares how it moves the forms",
        ),
        # The routing door (§7.4 (n), 207393ba): factors are factor-source IDs, and binding
        # refuses an ID that no declared kind exposes (FR-5's sources are the FR lane's kinds).
        (dict(factors=[dict(law="damage", id="damage_0")]), "a list of distinct factor-source IDs"),
        (dict(factors=["damage_0"]), "names unknown factor sources \\['damage_0'\\]"),
    ):
        raw = buffered_world()
        entry = {k: v for k, v in leak_route(**overrides).items() if v is not None}
        raw["model"]["passive_routes"] = [entry]
        with pytest.raises(ConfigError, match=message):
            parse_spec(raw)
    raw = buffered_world(h_route=1e-9)
    raw["model"]["passive_routes"] = [leak_route()]
    with pytest.raises(ConfigError, match="has its own permeability for H"):
        parse_spec(raw)


def test_an_inner_route_for_the_proton_at_a_buffered_node_is_refused():
    with pytest.raises(ConfigError, match="moves the proton row H at a buffered node"):
        parse_spec(buffered_world(h_route=1e-9))
    parse_spec(buffered_world(h_route=1e-9, declare=False))  # Unbuffered, @3's route is fine.


def _held_bath_leak_world(
    *,
    bath_buffered=True,
    cell_buffered=False,
    bath_volume_pL=None,
    dt=1e-3,
    end_time=0.004,
    general=False,
):
    """Heredity cell D with bath free H = 1e-4 mM (pH 7.0) and cell free H = h(7.4).
    When bath_buffered is True, the held bath carries 1.0 mM buffer at pK_a = 7.0 (so stored total
    H_eq = 0.5001 mM, 5001x free H); when False, the bath holds unbuffered H = 1e-4 mM.
    All channels, pumps and non-proton routes stay at availability 0 (only the proton leak moves H)
    unless overridden by a caller."""
    from cells.kinds import passive_routes

    raw = copy.deepcopy(water_fixtures.heredity_cell("D", dt=dt, end_time=end_time))
    m = raw["model"]
    m["temperature_K"] = 310.0
    m["standard_concentration_mM"] = C0_MM
    pk_bath = 7.0
    for s in m["species"]:
        s["standard_mu_RT"] = 0.0
    b_entry = dict(id="B", valence=-1, standard_mu_RT=0.0)
    if general:
        b_entry["forms"] = [dict(id="HB", counts={"H": 1}, standard_mu_RT=-pk_bath * LN10)]
    else:
        b_entry["protonated_standard_mu_RT"] = -pk_bath * LN10
    m["species"] += [dict(id="H", valence=1, standard_mu_RT=0.0), b_entry]
    k_b = h_mM(pk_bath)  # 1e-4 mM
    h_bath_free = h_mM(7.0)  # 1e-4 mM
    h_cell_free = h_mM(7.4)
    b_bath = 1.0 if bath_buffered else 1e-9
    h_bath_tot = (
        h_bath_free + b_bath * h_bath_free / (h_bath_free + k_b) if bath_buffered else h_bath_free
    )
    b_cell = 20.0 if cell_buffered else 1e-9
    h_cell_tot = (
        h_cell_free + b_cell * h_cell_free / (h_cell_free + k_b) if cell_buffered else h_cell_free
    )
    if bath_volume_pL is not None:
        m["extracellular"][0]["volume_pL"] = bath_volume_pL
    for node, h_eq, b_tot in (
        (m["cells"][0], h_cell_tot, b_cell),
        (m["extracellular"][0], h_bath_tot, b_bath),
    ):
        v = node["volume_pL"]
        node["initial_amount_fmol"] |= dict(H=h_eq * v, B=b_tot * v)
        node["fixed_charge_equivalent_fmol"] -= (h_eq - b_tot) * v
    m["channels"] = []
    for patch in m["membranes"]:
        patch["pump"] = None
        patch["permeability_m_per_s"] = {s["id"]: 0.0 for s in m["species"]}
    raw["execution"]["material_balance_atol_fmol"] |= dict(H=1e-10, B=1e-10)
    for grp in ("channel_controls", "pump_controls", "calcium_pump_controls"):
        raw["experiment"][grp] = []
    cell, bath = m["cells"][0]["id"], m["extracellular"][0]["id"]
    buffered_nodes = {}
    if cell_buffered:
        buffered_nodes[cell] = ["B"]
    if bath_buffered:
        buffered_nodes[bath] = ["B"]
    if buffered_nodes:
        if general:
            m[proton_buffer.MODEL_KEY] = [
                dict(
                    read_id=proton_buffer.GENERAL_READ_ID,
                    ligand_rows=["H"],
                    proton_row="H",
                    binders=buffered_nodes,
                    k_on_per_mM_s={"B": {"H": 1e8}},
                )
            ]
        else:
            m[proton_buffer.MODEL_KEY] = read(buffered_nodes, {"B": 1e8})
    leak_law = passive_routes.LEAK_V2_LAW_ID if general else passive_routes.LEAK_LAW_ID
    m[passive_routes.MODEL_KEY] = [
        dict(
            id="h_leak",
            patch=m["membranes"][0]["id"],
            law=leak_law,
            species="H",
            permeability_m_per_s=1e-7,
        )
    ]
    return raw


def _window_run(spec, *, width=2, row_checks="device", checkpoint=None):
    """Run compiled windows (reusing one executable across host/device, dt/dt2, and restart)
    and return ``(window_list, observations_or_None, final_checkpoint)``."""
    from tests.window_row_check_fixtures import windows

    out = windows(spec, width, row_checks, checkpoint)
    if row_checks == "device":
        assert any(w.row_checks.decided_by == "device" for w in out)
    else:
        assert all(getattr(w, "row_checks", None) is None for w in out)
    if checkpoint is not None:
        return out, None, out[-1].final
    rows = {}
    for w in out:
        for k, t in enumerate(np.asarray(w.times)):
            rows[float(t)] = type(w.final.state)(*(np.asarray(v)[k] for v in w.history))
    times = np.asarray(sorted(rows), dtype=float)
    model = get_model(spec.model)
    history = model.STATE_TYPE(*(np.stack(v) for v in zip(*(rows[t] for t in times), strict=True)))
    obs = model.observe_history(
        times, history, out[-1].final.layout, spec.experiment.observation_times, spec
    )
    return out, obs, out[-1].final


def test_buffered_held_bath_matches_unbuffered_reference_and_plants_total_pricing():
    """FR-80 analytical reference (v1): a buffered held bath at 0.0001 mM free H+ (0.5001 mM total
    H, 1.0 mM buffer at pK_a 7.0) beside an unbuffered cell and passive proton leak matches an
    unbuffered held bath at 0.0001 mM H+ to < 1e-12 across PMF, proton flux, leak heat, and
    reservoir work; ledgers close to machine precision; large nominal bath volume (1e9 pL) gives
    exact 0.0 held-bath stored_pJ on host and device; and pricing reservoir work at stored total
    (0.5001 mM) shifts bath potential by ~227 mV and fails energy closure by orders of magnitude.
    D224 landing note: 2 compiled @3 window programs (~15 s cold)."""
    import jax.numpy as jnp

    from cells.laws.electrochemistry import F, R

    spec_buf = parse_spec(_held_bath_leak_world(bath_buffered=True, cell_buffered=False))
    spec_ref = parse_spec(_held_bath_leak_world(bath_buffered=False, cell_buffered=False))
    impl_buf, s0_buf, p_buf, c0_buf = host(spec_buf)
    impl_ref, s0_ref, p_ref, c0_ref = host(spec_ref)
    assert impl_buf.structure.buffered_held_baths is True
    assert impl_ref.structure.buffered_held_baths is False
    assert hasattr(p_buf, "reservoir_free_mask") and not hasattr(p_ref, "reservoir_free_mask")
    h_row = list(spec_buf.model.species_ids).index("H")
    assert bool(p_buf.reservoir_free_mask[h_row, 0])
    assert float(p_buf.reservoir_free_concentration_mM[h_row, 0]) == pytest.approx(1e-4, rel=1e-14)
    # Instantaneous readouts match unbuffered reference to < 1e-12 and close power balance.
    v_buf = impl_buf.readouts(s0_buf, c0_buf, p_buf, xp=np)
    v_ref = impl_ref.readouts(s0_ref, c0_ref, p_ref, xp=np)
    assert v_buf.valid and v_ref.valid
    vm_buf = float(v_buf.field.rates.membrane_voltage_V[0])
    vm_ref = float(v_ref.field.rates.membrane_voltage_V[0])
    assert vm_buf == pytest.approx(vm_ref, rel=1e-13, abs=1e-15)
    pmf_buf = vm_buf + (R * 310.0 / F) * math.log(
        float((p_buf.amount_reference[h_row, 0] / p_buf.volume[0]) / 1e-4)
    )
    pmf_ref = vm_ref + (R * 310.0 / F) * math.log(
        float((p_ref.amount_reference[h_row, 0] / p_ref.volume[0]) / 1e-4)
    )
    assert pmf_buf == pytest.approx(pmf_ref, rel=1e-13, abs=1e-15)
    flux_buf = float(v_buf.field.rates.membrane_flux_fmol_s[h_row, 0])
    flux_ref = float(v_ref.field.rates.membrane_flux_fmol_s[h_row, 0])
    assert abs(flux_buf) > 0.0
    assert flux_buf == pytest.approx(flux_ref, rel=1e-12)
    assert abs(float(v_buf.field.energy_balance_pJ_s)) <= 1e-14 * abs(
        float(v_buf.field.reservoir_power_pJ_s)
    )
    # Compiled runs on host and device share one window program and match unbuffered reference.
    _, obs_buf, fin_buf = _window_run(spec_buf, width=2, row_checks="device")
    _, _, fin_host = _window_run(spec_buf, width=2, row_checks="host")
    _, obs_ref, fin_ref = _window_run(spec_ref, width=2, row_checks="device")
    f_buf, f_ref, f_host = fin_buf.state, fin_ref.state, fin_host.state
    for a, b in zip(f_buf, f_host, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert float(f_buf.passive_dissipated_energy_pJ[0]) == pytest.approx(
        float(f_ref.passive_dissipated_energy_pJ[0]), rel=1e-12
    )
    assert float(f_buf.reservoir_work_pJ[0]) == pytest.approx(
        float(f_ref.reservoir_work_pJ[0]), rel=1e-12
    )
    assert float(f_buf.reservoir_supplied[h_row, 0]) == pytest.approx(
        float(f_ref.reservoir_supplied[h_row, 0]), rel=1e-12
    )
    assert float(obs_buf.membrane_voltage_V[-1, 0]) == pytest.approx(
        float(obs_ref.membrane_voltage_V[-1, 0]), rel=1e-12
    )
    bal_buf = impl_buf.balances(type(f_buf)(*map(np.asarray, f_buf)), p_buf)
    assert abs(float(bal_buf["energy"])) <= 1e-14
    assert abs(float(bal_buf["reservoir_work"][0])) <= 1e-15 * abs(float(f_buf.reservoir_work_pJ[0]))
    # Planted failure: pricing reservoir supply at stored total (0.5001 mM) shifts bath chemical
    # potential by RT/F * ln(5001) ~ 227.3 mV and breaks energy closure by orders of magnitude.
    shift_mV = 1e3 * (R * 310.0 / F) * math.log(0.5001 / 0.0001)
    assert shift_mV == pytest.approx(227.3, abs=0.5)
    p_planted = p_buf._replace(
        reservoir_free_mask=np.zeros_like(p_buf.reservoir_free_mask, dtype=bool)
    )
    planted_bal = impl_buf.balances(type(f_buf)(*map(np.asarray, f_buf)), p_planted)
    expected_work_err = (
        1e-3 * R * 310.0 * math.log(0.5001 / 0.0001) * float(f_buf.reservoir_supplied[h_row, 0])
    )
    assert abs(float(planted_bal["reservoir_work"][0])) == pytest.approx(
        abs(expected_work_err), rel=1e-11
    )
    assert abs(float(planted_bal["reservoir_work"][0])) > 1e6 * max(
        abs(float(bal_buf["reservoir_work"][0])), 1e-20
    )
    # Large nominal bath volume (1e9 pL): held-bath stored_pJ is identically 0.0 on host & device.
    spec_big = parse_spec(_held_bath_leak_world(bath_buffered=True, bath_volume_pL=1e9))
    _, s_big, p_big, _ = host(spec_big)
    stored_np = np.asarray(proton_buffer.ledger_terms(s_big, p_big, xp=np)["stored_pJ"])
    stored_jnp = np.asarray(proton_buffer.ledger_terms(s_big, p_big, xp=jnp)["stored_pJ"])
    assert float(stored_np[1]) == 0.0 and float(stored_jnp[1]) == 0.0


def test_buffered_held_bath_with_buffered_cell_rotors_trapezoid_reactions_device_dt_and_restart():
    """FR-80 full coupled world: buffered held bath (0.0001 mM free H+, 0.5001 mM total H) +
    buffered cell + passive proton leak + cells.cycle.ion_rotary_step@1 +
    cells.cycle.ion_rotary_serial@1 + cells.heat.trapezoid_nonnegative@1 +
    cells.operator.local_species_reactions@1. Matches unbuffered held-bath reference
    to < 1e-12 across PMF, flux, leak heat, rotor velocities/angles, external work, and reservoir
    work; verifies host/device parity, dt vs dt/2 convergence, and bitwise checkpoint restart.
    D224 landing note: 2 compiled composite window programs reusing width=2 across host/device,
    dt/2, and restart (~52 s cold)."""
    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import transporter
    from cells.laws.cycles import ion_rotary_serial, ion_rotary_step
    from cells.operators import species_reactions as sr
    from validation.tissue import species_reactions_fixtures as rfx

    def build(bath_buffered, *, dt=1e-3):
        raw = _held_bath_leak_world(
            bath_buffered=bath_buffered,
            cell_buffered=True,
            dt=dt,
            end_time=0.004,
        )
        raw["experiment"]["observation_times"] = [0.0, 0.002, 0.004]
        m = raw["model"]
        cell = m["cells"][0]["id"]
        patch = m["membranes"][0]["id"]
        m["species"] += [
            dict(id="HA", valence=0, standard_mu_RT=-7.0 * LN10),
            dict(id="A", valence=-1, standard_mu_RT=0.0),
        ]
        for node in (*m["cells"], *m["extracellular"]):
            v = node["volume_pL"]
            node["initial_amount_fmol"] |= dict(HA=2.0 * v, A=1.0 * v)
            node["fixed_charge_equivalent_fmol"] += 1.0 * v
        for p in m["membranes"]:
            p["permeability_m_per_s"] |= dict(HA=0.0, A=0.0)
        raw["execution"]["material_balance_atol_fmol"] |= dict(HA=1e-10, A=1e-10)
        m["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}
        m[transporter.MODEL_KEY] = dict(
            populations=[
                dict(
                    id="m_step",
                    host=patch,
                    law=ion_rotary_step.DECLARED_ID,
                    orientation={"N": "a"},
                    capacity_fmol_s=5e-9,
                    roles={"ion": "H"},
                    parameters=dict(steps_per_turn=4, load_share=0.5, voltage_share=0.5),
                    held_rows=[],
                    one_way=True,
                ),
                dict(
                    id="m_serial",
                    host=patch,
                    law=ion_rotary_serial.DECLARED_ID,
                    orientation={"N": "a"},
                    capacity_fmol_s=1e-5,
                    roles={"ion": "H"},
                    parameters=dict(
                        steps_per_turn=30,
                        intermediate_energy_kT=3.0,
                        inhibition_k_mM=5e-4,
                    ),
                    held_rows=[],
                    one_way=True,
                ),
            ],
            rotors=[
                dict(
                    id="r_step",
                    host=patch,
                    count=1,
                    drag=dict(value=0.05, per="rad_per_s"),
                    turned_by="m_step",
                    external_source="load",
                ),
                dict(
                    id="r_serial",
                    host=patch,
                    count=1,
                    drag=dict(value=0.15, per="rad_per_s"),
                    turned_by="m_serial",
                    external_source="load",
                ),
            ],
        )
        raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
            dict(rotor_id="r_step", torque=[dict(time=0.0, torque_pN_nm=3.0)]),
            dict(rotor_id="r_serial", torque=[dict(time=0.0, torque_pN_nm=-2.5)]),
        ]
        raw["experiment"]["transporter_controls"] = [
            dict(transporter_id="m_step", schedule=[dict(time=0.0, availability=1.0)]),
            dict(transporter_id="m_serial", schedule=[dict(time=0.0, availability=1.0)]),
        ]
        listed = [
            dict(id="H", moieties={"H": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
            dict(
                id="HA",
                moieties={"H": 1, "A": 1},
                standard_mu_RT=-7.0 * LN10,
                catalogue=None,
                evidence=None,
            ),
            dict(id="A", moieties={"A": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
        ]
        rxs = [
            dict(
                id="ha",
                sites={"cells": [cell]},
                reactants={"HA": 1},
                products={"H": 1, "A": 1},
                law=sr.PASSIVE_LAW,
                forward_rate_per_s=4.0,
                factors=[],
            )
        ]
        return rfx.with_reactions(
            cs.frozen_definition(raw), listed, rxs, [("ha", None, [(0.0, 1.0)])], c0=C0_MM
        )

    spec_buf = parse_spec(build(True, dt=1e-3))
    spec_ref = parse_spec(build(False, dt=1e-3))
    spec_half = parse_spec(build(True, dt=5e-4))

    dev_buf, obs_buf, fin_buf = _window_run(spec_buf, width=2, row_checks="device")
    _, _, fin_host = _window_run(spec_buf, width=2, row_checks="host")
    _, obs_ref, fin_ref = _window_run(spec_ref, width=2, row_checks="device")
    _, _, fin_half = _window_run(spec_half, width=2, row_checks="device")

    f_buf, f_ref, f_host, f_half = fin_buf.state, fin_ref.state, fin_host.state, fin_half.state
    # Bitwise parity between device and host row checks.
    for a, b in zip(f_buf, f_host, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    # Match unbuffered held-bath reference to < 1e-12 on all observables and works.
    assert np.allclose(
        np.asarray(f_buf.rotor_angle_rad), np.asarray(f_ref.rotor_angle_rad), rtol=1e-12, atol=0.0
    )
    assert np.allclose(
        np.asarray(obs_buf.rotor_speed_rad_s[-1]),
        np.asarray(obs_ref.rotor_speed_rad_s[-1]),
        rtol=1e-12,
        atol=0.0,
    )
    assert np.allclose(
        np.asarray(f_buf.rotor_external_work_pJ),
        np.asarray(f_ref.rotor_external_work_pJ),
        rtol=1e-12,
        atol=0.0,
    )
    assert float(f_buf.passive_dissipated_energy_pJ[0]) == pytest.approx(
        float(f_ref.passive_dissipated_energy_pJ[0]), rel=1e-12
    )
    assert float(f_buf.reservoir_work_pJ[0]) == pytest.approx(
        float(f_ref.reservoir_work_pJ[0]), rel=1e-12
    )
    assert float(obs_buf.membrane_voltage_V[-1, 0]) == pytest.approx(
        float(obs_ref.membrane_voltage_V[-1, 0]), rel=1e-12
    )
    # Machine-precision ledger closure and dt vs dt/2 convergence.
    model = get_model(spec_buf.model)
    bal_buf = model.balances(type(f_buf)(*map(np.asarray, f_buf)), fin_buf.layout)
    bal_half = model.balances(type(f_half)(*map(np.asarray, f_half)), fin_half.layout)
    assert abs(float(bal_buf["energy"])) < 1e-12
    assert abs(float(bal_buf["reservoir_work"][0])) <= 1e-14 * abs(float(f_buf.reservoir_work_pJ[0]))
    assert abs(float(bal_half["energy"])) <= abs(float(bal_buf["energy"])) + 1e-15
    assert np.allclose(
        np.asarray(f_half.rotor_angle_rad),
        np.asarray(f_buf.rotor_angle_rad),
        rtol=1e-5,
    )
    # Bitwise checkpoint restart at midpoint t = 2 ms (reusing same window program).
    mid = next(w.final for w in dev_buf if abs(float(w.final.time) - 0.002) < 1e-12)
    _, _, restarted = _window_run(spec_buf, width=2, row_checks="device", checkpoint=mid)
    for a, b in zip(f_buf, restarted.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def test_buffered_held_bath_under_general_rapid_binding_monoprotic_and_multi_ligand():
    """FR-80 under cells.binding.rapid_binding@1:
    (1) monoprotic buffered held bath with cells.route.proton_constant_field_leak@2 matches the
        unbuffered held-bath reference to < 1e-12 and closes host + device ledgers;
    (2) multi-ligand / multi-binder buffered held bath (H and Mg on binder nuc4) prices held
        ligands at free x and held binder at free base form c_base, closing ledgers to machine
        precision on host and device for both ligand and binder transport, with exact 0.0
        held-bath stored_pJ at large bath volume.
    D224 landing note: 3 compiled @3 window programs (~45 s cold)."""
    import jax.numpy as jnp

    from cells.registry import laws
    from tests.unit.test_rapid_binding_world import reading_carrier, reads_law, reference_cell

    # (1) Monoprotic cells.binding.rapid_binding@1 + cells.route.proton_constant_field_leak@2 on host & device.
    spec_g = parse_spec(_held_bath_leak_world(bath_buffered=True, general=True))
    spec_ref = parse_spec(_held_bath_leak_world(bath_buffered=False, general=True))
    _, _, fin_g = _window_run(spec_g, width=2, row_checks="device")
    _, _, fin_host = _window_run(spec_g, width=2, row_checks="host")
    _, _, fin_ref = _window_run(spec_ref, width=2, row_checks="device")
    for a, b in zip(fin_g.state, fin_host.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert float(fin_g.state.passive_dissipated_energy_pJ[0]) == pytest.approx(
        float(fin_ref.state.passive_dissipated_energy_pJ[0]), rel=1e-12
    )
    assert float(fin_g.state.reservoir_work_pJ[0]) == pytest.approx(
        float(fin_ref.state.reservoir_work_pJ[0]), rel=1e-12
    )
    # (2) Multi-ligand (H, Mg) on binder nuc4 in the held bath (S3 speciation).
    raw, _ = reference_cell("S3", 0)
    m = raw["model"]
    cell, bath = m["cells"][0]["id"], m["extracellular"][0]["id"]
    val = {s["id"]: s["valence"] for s in m["species"]}
    old_v_bath = m["extracellular"][0]["volume_pL"]
    v_bath = 1e9
    m["extracellular"][0]["volume_pL"] = v_bath
    scale_bath = v_bath / old_v_bath
    for s in list(m["extracellular"][0]["initial_amount_fmol"]):
        m["extracellular"][0]["initial_amount_fmol"][s] *= scale_bath
    cell_init = m["cells"][0]["initial_amount_fmol"]
    v_cell = m["cells"][0]["volume_pL"]
    for s in ("H", "Mg", "nuc4"):
        m["extracellular"][0]["initial_amount_fmol"][s] = cell_init[s] * (v_bath / v_cell)
    m["extracellular"][0]["fixed_charge_equivalent_fmol"] = -sum(
        val[s] * a for s, a in m["extracellular"][0]["initial_amount_fmol"].items()
    )
    m["extracellular"][0]["initial_charge_C"] = 0.0
    m[proton_buffer.MODEL_KEY][0]["binders"] = {cell: ["nuc4"], bath: ["nuc4"]}
    registry = laws.active().extended(reads_law())
    kinds = kind_fixtures.registry(reading_carrier(), proton_buffer.PROTON_BUFFER)
    with kind_registry.scope(kinds), laws.scope(registry):
        for carried_species, rate in (("H", 1e-10), ("nuc4", 1e-6)):
            world = copy.deepcopy(raw)
            spec = parse_spec(
                kind_fixtures.declare_carrier(world, species=carried_species, rate=rate)
            )
            impl, s0, p, _ = host(spec)
            ids = list(spec.model.species_ids)
            for s in ("H", "Mg", "nuc4"):
                assert bool(p.reservoir_free_mask[ids.index(s), 0])
            # Free base form of nuc4 is strictly below its stored total concentration.
            b_idx = ids.index("nuc4")
            b_tot = float(p.extracellular_amount_reference[b_idx, 0] / p.extracellular_volume[0])
            assert 0.0 < float(p.reservoir_free_concentration_mM[b_idx, 0]) < b_tot
            # Exact 0.0 held-bath stored_pJ at V_bath = 1e9 pL on host and device.
            assert float(np.asarray(proton_buffer.ledger_terms(s0, p, xp=np)["stored_pJ"])[1]) == 0.0
            assert float(np.asarray(proton_buffer.ledger_terms(s0, p, xp=jnp)["stored_pJ"])[1]) == 0.0
            _, _, fin = _window_run(spec, width=2, row_checks="device")
            final = fin.state
            bal = impl.balances(type(final)(*map(np.asarray, final)), p)
            assert abs(float(bal["energy"])) < 1e-13
            assert abs(float(bal["reservoir_work"][0])) <= 1e-14 * abs(
                float(final.reservoir_work_pJ[0])
            )


def test_buffered_held_bath_fail_closed_boundaries():
    """FR-80 fail-closed checks:
    - cells.operator.scheduled_bath_composition@1 targeting a buffered held bath is refused
      (for both held H and unheld NaM);
    - cells.operator.scheduled_bath_composition@1 targeting a separate unbuffered held bath in a
      two-bath world where the other bath is buffered is admitted and closes every ledger;
    - structure=None on @3 initial_values / check_definition refuses a buffered held bath;
    - execution.projective refuses a buffered held bath;
    - an unknown custom stage-read kind targeting a held bath fails closed.
    D224 landing note: 1 compiled two-bath composite window program (~20 s cold)."""
    from cells.definitions import pump_composite_spec as cs
    from cells.models import surface_pump_v3
    from validation.tissue import bath_schedule_fixtures as bfx

    base = _held_bath_leak_world(bath_buffered=True, cell_buffered=False, dt=1e-3, end_time=0.004)
    bath_id = base["model"]["extracellular"][0]["id"]
    # (1) cells.operator.scheduled_bath_composition@1 targeting the buffered held bath is refused.
    for units, offset in (
        ({"NaM": {"Na": 1, "M": 1}}, {"NaM": 1.0}),
        ({"HM": {"H": 1, "M": 1}}, {"HM": 1e-4}),
    ):
        scheduled = bfx.with_bath_schedule(
            cs.frozen_definition(copy.deepcopy(base)),
            [bath_id],
            units,
            [(0.002, [bath_id], offset)],
        )
        with pytest.raises(ConfigError, match="buffered held bath"):
            parse_spec(scheduled)
    # (2) Two held baths: bath_0 buffered, bath_1 unbuffered and scheduled -> admitted & closes!
    two_bath = copy.deepcopy(base)
    m = two_bath["model"]
    bath_1 = copy.deepcopy(m["extracellular"][0])
    bath_1["id"] = "bath_1"
    v1 = bath_1["volume_pL"]
    bath_1["initial_amount_fmol"] |= dict(H=h_mM(7.0) * v1, B=1e-9 * v1)
    # Neutralize bath_1 cleanly (match charge of initial amounts).
    val = {s["id"]: s["valence"] for s in m["species"]}
    bath_1["fixed_charge_equivalent_fmol"] = -sum(
        val[s] * a for s, a in bath_1["initial_amount_fmol"].items()
    )
    bath_1["initial_charge_C"] = 0.0
    m["extracellular"].append(bath_1)
    mem_1 = copy.deepcopy(m["membranes"][0])
    mem_1["id"] = "membrane_1"
    mem_1["outside"] = "bath_1"
    mem_1["permeability_m_per_s"] |= dict(Na=1e-9, K=1e-9)
    m["membranes"].append(mem_1)
    two_bath["experiment"]["membrane_controls"].append(
        dict(membrane_id="membrane_1", schedule=[dict(time=0.0, availability=1.0)])
    )
    two_bath["execution"]["extracellular_capacity"] = 2
    two_bath["execution"]["membrane_capacity"] = 2
    two_bath_sched = bfx.with_bath_schedule(
        cs.frozen_definition(two_bath),
        ["bath_1"],
        {"NaM": {"Na": 1, "M": 1}, "KM": {"K": 1, "M": 1}},
        [(0.002, ["bath_1"], {"NaM": -10.0, "KM": 10.0})],
    )
    spec_two = parse_spec(two_bath_sched)
    _, _, fin_dev = _window_run(spec_two, width=2, row_checks="device")
    _, _, fin_host = _window_run(spec_two, width=2, row_checks="host")
    f_two = fin_dev.state
    for a, b in zip(f_two, fin_host.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    h_row = list(spec_two.model.species_ids).index("H")
    assert bool(fin_dev.layout.reservoir_free_mask[h_row, 0])
    assert not bool(np.any(fin_dev.layout.reservoir_free_mask[:, 1]))
    assert float(f_two.bath_dose_fmol[list(spec_two.model.species_ids).index("K"), 1]) > 0.0
    # (3) structure=None refuses buffered held baths on initial_values and check_definition.
    spec_plain = parse_spec(base)
    with pytest.raises(ConfigError, match="buffered held baths run in @3 through its structure"):
        surface_pump_v3.initial_values(spec_plain, structure=None)
    with pytest.raises(ConfigError, match="buffered held baths run in @3 through its structure"):
        surface_pump_v3.check_definition(spec_plain, structure=None)
    # (4) execution.projective refuses buffered held baths.
    proj = copy.deepcopy(base)
    proj["execution"]["projective"] = dict(
        method="cells.execution.projective_forward_euler@1",
        windows=[dict(start_time=0.0, end_time=0.004)],
        burst_steps=4,
        slope_steps=2,
        jump=dict(rule="fixed", steps=2, min_steps=1),
        tolerance=dict(concentration_mM=1e-2, membrane_voltage_V=1e-3, gate=1e-2),
        safety=dict(
            max_membrane_voltage_rate_V_per_s=1.0,
            max_gate_distance=0.1,
            max_correction=1.0,
            energy_defect_rtol=1e-3,
            energy_defect_atol_pJ=1e-9,
            rejection_shrink=0.5,
            cooldown_bursts=1,
        ),
        row_checks="host",
    )
    with pytest.raises(ConfigError, match="execution.projective refuses buffered held baths"):
        parse_spec(proj)
    # (5) Unknown custom stage-read kind holding a held bath fails closed.
    from dataclasses import replace as dc_replace

    custom = dc_replace(
        kind_fixtures.EXCHANGE,
        stage_rows=lambda decl: (("Na", bath_id),),
        check_definition=None,
    )
    custom_raw = copy.deepcopy(water_fixtures.heredity_cell("D", dt=1e-3, end_time=0.004))
    custom_raw["model"]["test_exchange"] = dict(
        species="Na",
        cell=custom_raw["model"]["cells"][0]["id"],
        node=bath_id,
        rate_fmol_s=0.0,
    )
    reg = kind_registry.KindRegistry()
    reg.register(custom)
    with kind_registry.scope(reg):
        with pytest.raises(ConfigError, match="qualified for buffered held-bath"):
            parse_spec(custom_raw)


def test_the_envelope_refuses_a_k_on_outside_it():
    kinds, raw = carried(k_on=1e-9)  # Far outside: the lag at the carried flux is huge.
    with kind_registry.scope(kinds):
        with pytest.raises(ConfigError, match="domain invalid"):
            parse_spec(raw)
    kinds, raw = carried()  # The declared k_on: admitted.
    with kind_registry.scope(kinds):
        parse_spec(raw)


def test_a_root_that_misses_the_residual_check_refuses(monkeypatch):
    """The kernel's convergence check (|g|/H <= 1e-13) is the read's validity: with the check made
    impossible, the row and the step's end state are refused (domain_valid reads them)."""
    from cells.laws.reactions import rapid_proton_buffer as closure

    spec = parse_spec(buffered_world())
    impl, state, p, control = host(spec)
    assert impl.readouts(state, control, p, xp=np).valid
    monkeypatch.setattr(closure, "RESIDUAL_RTOL", -1.0)
    assert not impl.readouts(state, control, p, xp=np).valid
    assert not impl.domain_valid(state, p, p.active, xp=np)
    plain = parse_spec(buffered_world(declare=False))  # The same state without the closure.
    impl0, state0, p0, _ = host(plain)
    assert impl0.domain_valid(state0, p0, p0.active, xp=np)
