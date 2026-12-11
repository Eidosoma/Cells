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
  outside it at the definition and admits the declared one; buffered held baths (FR-80) and
  scheduled buffered held baths (FR-83) price reservoir work and bath dose free energy at
  equilibrium free concentrations (with ΔS_c) while failing closed on unmeasured steps, GPU,
  structure=None, projective, and unknown stage reads;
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
    # FR-83 + FR-81 composition: scheduled buffered held-bath pH switch (7.0 -> 6.5 at t = 2 ms)
    # driving active cells.cycle.ion_rotary_step@1 + cells.cycle.ion_rotary_serial@1 rotors +
    # cells.heat.trapezoid_nonnegative@1 + buffered cell + passive closed
    # cells.operator.local_species_reactions@1: closes every ledger and maintains bitwise
    # host/device parity and checkpoint restart across the switch boundary.
    from validation.tissue import bath_schedule_fixtures as bfx

    raw_rot_sched = build(True)
    bath_id = raw_rot_sched["model"]["extracellular"][0]["id"]
    h70, h65 = _total_h_v1(7.0), _total_h_v1(6.5)
    spec_rot_sched = parse_spec(
        bfx.with_bath_schedule(
            raw_rot_sched,
            [bath_id],
            {"HM": {"H": 1, "M": 1}},
            [(0.002, [bath_id], {"HM": h65 - h70})],
        )
    )
    dev_rs, _, fin_rs = _window_run(spec_rot_sched, width=2, row_checks="device")
    _, _, fin_rs_host = _window_run(spec_rot_sched, width=2, row_checks="host")
    for a, b in zip(fin_rs.state, fin_rs_host.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    model_rs = get_model(spec_rot_sched.model)
    bal_rs = model_rs.balances(type(fin_rs.state)(*map(np.asarray, fin_rs.state)), fin_rs.layout)
    assert abs(float(bal_rs["energy"])) < 1e-12
    assert abs(float(bal_rs["reservoir_work"][0])) <= 1e-14 * abs(float(fin_rs.state.reservoir_work_pJ[0]))
    assert abs(float(bal_rs["bath_dose_free_energy"][0])) < 1e-12 * abs(
        float(fin_rs.state.bath_dose_free_energy_pJ[0])
    )
    assert np.max(np.abs(np.asarray(bal_rs["rotor_energy"]))) < 1e-12
    # Rotors respond to the pH 7.0 -> 6.5 switch (angle diverges from the static pH 7.0 run).
    assert not np.allclose(
        np.asarray(fin_rs.state.rotor_angle_rad), np.asarray(f_buf.rotor_angle_rad), rtol=1e-2
    )
    mid_rs = next(w.final for w in dev_rs if abs(float(w.final.time) - 0.002) < 1e-12)
    _, _, rs_restarted = _window_run(spec_rot_sched, width=2, row_checks="device", checkpoint=mid_rs)
    for a, b in zip(fin_rs.state, rs_restarted.state, strict=True):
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
    """FR-80 / FR-83 fail-closed checks:
    - unsupported cells.operator.scheduled_bath_composition@1 targets on a buffered held bath
      (unmeasured NaM step, oversized 2-pH-unit step, GPU backend) are refused fail-closed;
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
    # (1) Unsupported cells.operator.scheduled_bath_composition@1 steps on a buffered held bath fail closed:
    # unmeasured NaM step, oversized pH 7.0 -> 5.0 jump (ratio 100x > 10x), and non-CPU backend.
    h70 = h_mM(7.0) + 1.0 * h_mM(7.0) / (h_mM(7.0) + h_mM(7.0))
    h50 = h_mM(5.0) + 1.0 * h_mM(5.0) / (h_mM(5.0) + h_mM(7.0))
    for units, offset, pattern in (
        ({"NaM": {"Na": 1, "M": 1}}, {"NaM": 1.0}, "measured region"),
        ({"HM": {"H": 1, "M": 1}}, {"HM": h50 - h70}, "buffered_proton"),
    ):
        scheduled = bfx.with_bath_schedule(
            cs.frozen_definition(copy.deepcopy(base)),
            [bath_id],
            units,
            [(0.002, [bath_id], offset)],
        )
        with pytest.raises(ConfigError, match=pattern):
            parse_spec(scheduled)
    gpu_base = copy.deepcopy(base)
    gpu_base["execution"]["backend"] = "gpu"
    with pytest.raises(ConfigError, match="requires the cpu backend"):
        parse_spec(
            bfx.with_bath_schedule(
                cs.frozen_definition(gpu_base),
                [bath_id],
                {"HM": {"H": 1, "M": 1}},
                [(0.002, [bath_id], {"HM": 1e-4})],
            )
        )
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


# ------------------------------------------------------------ FR-83: scheduled buffered held baths


def _total_h_v1(ph, b_mM=1.0, pka=7.0):
    h = h_mM(ph)
    kd = h_mM(pka)
    return h + b_mM * h / (h + kd)


def _scale_bath_volume(raw, bath_volume_pL):
    """Scale every species amount and fixed charge on extracellular[0] proportionally to
    `bath_volume_pL` so all concentrations and charge neutrality are preserved exactly."""
    node = raw["model"]["extracellular"][0]
    scale = bath_volume_pL / node["volume_pL"]
    node["volume_pL"] = bath_volume_pL
    for s in list(node["initial_amount_fmol"]):
        node["initial_amount_fmol"][s] *= scale
    node["fixed_charge_equivalent_fmol"] *= scale
    node["initial_charge_C"] = 0.0


def _quadrature_dose_free_energy_pJ(spec, amt0, amt1, bath_slot=0, n_quad=64):
    """Independent 64-point Gauss-Legendre reversible work integral
    int_0^1 sum_s 1e-3 R T ln(c_free,s(n(lam))) (n1 - n0)_s dlam (pJ)."""
    from cells.laws.electrochemistry import R

    xs, ws = np.polynomial.legendre.leggauss(n_quad)
    lams = 0.5 * (xs + 1.0)
    wts = 0.5 * ws
    dn = amt1 - amt0
    base = np.zeros((len(spec.model.species_ids), spec.execution.extracellular_capacity))
    for j, node in enumerate(spec.model.extracellular):
        base[:, j] = np.asarray(node.initial_amount_fmol, dtype=float)
    states = []
    for lam in lams:
        arr = base.copy()
        arr[:, bath_slot] = amt0 + lam * dn
        states.append(arr)
    _, _, _, all_free = proton_buffer.evaluate_held_bath_targets(spec, states)
    t_K = float(spec.model.temperature_K)
    total = 0.0
    for w, c_free in zip(wts, all_free, strict=True):
        total += float(w) * float(1e-3 * R * t_K * np.sum(np.log(c_free[:, bath_slot]) * dn))
    return total


def _independent_free_h_ode(spec, schedule_free_h, n_sub=400):
    """Independent fine-step RK4 ODE of an equivalent unbuffered free-H+ held bath stepping
    through piecewise-constant `schedule_free_h = [(t0, h0), (t1, h1), ...]` beside an unbuffered
    cell with constant-field proton leak."""
    from cells.laws.electrochemistry import F, R

    m = spec.model
    ids = list(m.species_ids)
    h_row = ids.index("H")
    t_K = float(m.temperature_K)
    rt_f = R * t_K / F
    v_cell = float(m.cells[0].volume_pL)
    patch = m.membranes[0]
    area = float(patch.area_m2)
    cap = float(patch.capacitance_F)
    perm = float(dict(m.kinds)["cells.kind.passive_routes@1"][0].permeability)
    phi_bath = float(m.extracellular[0].boundary_potential_V)

    n_cell0 = float(m.cells[0].initial_amount_fmol[h_row])
    q_cell0 = float(m.cells[0].initial_charge_C)
    # Initial cell potential from capacitor Q = C (V_cell - phi_bath).
    # For single cell with single membrane to held bath, V_m = Q_cell / C.

    def _bernoulli(x):
        return 1.0 - 0.5 * x + (x * x) / 12.0 if abs(x) < 1e-6 else x / math.expm1(x)

    def _rates(n_h, h_bath):
        q_c = q_cell0 + CHARGE_PER_FMOL * (n_h - n_cell0)
        v_m = q_c / cap
        c_in = n_h / v_cell
        x = v_m / rt_f
        # Outward flux J_out (fmol/s) = 1e15 * A * P * (c_in * B(-x) - h_bath * B(x))
        j_out = 1e15 * area * perm * (c_in * _bernoulli(-x) - h_bath * _bernoulli(x))
        dmu = R * t_K * math.log(c_in / h_bath) + F * v_m  # J/mol
        q_diss_rate = 1e-3 * j_out * dmu  # pJ/s
        # Reservoir supplies +(-j_out) = -j_out to bath? Supply S_H = fmol taken FROM bath -> +(-j_out) = influx!
        s_rate = -j_out  # fmol/s taken from bath into cell
        w_res_rate = 1e-3 * (R * t_K * math.log(h_bath) + F * phi_bath) * s_rate
        return -j_out, q_diss_rate, w_res_rate, s_rate, v_m, dmu / F

    n_h, q_diss, w_res, s_h = n_cell0, 0.0, 0.0, 0.0
    t_end = float(spec.experiment.end_time)
    segs = list(schedule_free_h) + [(t_end, None)]
    for (t0, h_b), (t1, _) in zip(segs[:-1], segs[1:], strict=True):
        h_dt = (t1 - t0) / n_sub
        for _ in range(n_sub):
            k1 = _rates(n_h, h_b)[:4]
            k2 = _rates(n_h + 0.5 * h_dt * k1[0], h_b)[:4]
            k3 = _rates(n_h + 0.5 * h_dt * k2[0], h_b)[:4]
            k4 = _rates(n_h + h_dt * k3[0], h_b)[:4]
            n_h += (h_dt / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            q_diss += (h_dt / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            w_res += (h_dt / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
            s_h += (h_dt / 6.0) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
    _, _, _, _, v_m, pmf = _rates(n_h, schedule_free_h[-1][1])
    return dict(n_h=n_h, q_diss=q_diss, w_res=w_res, s_h=s_h, v_m=v_m, pmf=pmf)


def test_scheduled_buffered_held_bath_ph_steps_match_ode_and_unbuffered_reference():
    """FR-83 v1 end-to-end verification:
    - pH 7.0 -> 6.5 -> 7.2 schedule on a buffered held bath matches an independent fine-step RK4
      ODE of an equivalent unbuffered free-H+ bath across flux/S_H, V_m, PMF, Q_diss, and W_res,
      with 4x 2nd-order dt -> dt/2 convergence;
    - bath_dose_free_energy_pJ (including exact ΔS_c) matches 64-pt Gauss-Legendre reversible work
      to < 1e-14 at both normal V_b and large nominal V_b = 1e9 pL, and for weak-acid HA titration;
    - live observations (pH, free_proton_mM), host/device bitwise parity, bitwise checkpoint
      restart across switch boundaries, X2 step-doubled energy check, neutral unbuffered solute
      on a buffered bath, and planted total-vs-free reconciliation failure.
    D224 landing note: 3 compiled composite programs (v1 window reused across dt/dt2/V_b/HA/restart,
    v1 X2 scan, and neutral-solute window; ~71 s cold on 2 cores)."""
    from cells.definitions import pump_composite_spec as cs
    from cells.laws.electrochemistry import F, R
    from cells.operators import bath_schedule
    from validation.tissue import bath_schedule_fixtures as bfx

    def _make_ph_world(*, dt=1e-3, bath_volume_pL=None, x2=False):
        base = _held_bath_leak_world(
            bath_buffered=True, cell_buffered=False, dt=dt, end_time=0.006,
        )
        base["model"]["passive_routes"][0]["permeability_m_per_s"] = 1e-6
        if bath_volume_pL is not None:
            _scale_bath_volume(base, bath_volume_pL)
        bath_id = base["model"]["extracellular"][0]["id"]
        h70, h65, h72 = _total_h_v1(7.0), _total_h_v1(6.5), _total_h_v1(7.2)
        raw = bfx.with_bath_schedule(
            cs.frozen_definition(base),
            [bath_id],
            {"HM": {"H": 1, "M": 1}},
            [(0.002, [bath_id], {"HM": h65 - h70}), (0.004, [bath_id], {"HM": h72 - h70})],
        )
        raw["experiment"]["observation_times"] = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006]
        if x2:
            raw["execution"]["energy_check"] = dict(
                check="cells.execution.step_doubled_energy@1",
                integration_error_cap=1e-2,
            )
        return raw

    spec_dt = parse_spec(_make_ph_world(dt=1e-3))
    spec_half = parse_spec(_make_ph_world(dt=5e-4))
    spec_big = parse_spec(_make_ph_world(dt=1e-3, bath_volume_pL=1e9))

    out_dt, obs_dt, fin_dt = _window_run(spec_dt, width=2, row_checks="device")
    _, _, fin_host = _window_run(spec_dt, width=2, row_checks="host")
    _, _, fin_half = _window_run(spec_half, width=2, row_checks="device")
    _, _, fin_big = _window_run(spec_big, width=2, row_checks="device")

    # (1) Host/device bitwise parity.
    for a, b in zip(fin_dt.state, fin_host.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

    # (2) Live observations reflect piecewise-constant pH 7.0 -> 6.5 -> 7.2.
    ph_obs = np.asarray(obs_dt.pH)[:, 1]
    assert ph_obs[0] == pytest.approx(7.0, abs=1e-12)
    assert ph_obs[2] == pytest.approx(7.0, abs=1e-12)
    assert ph_obs[3] == pytest.approx(6.5, abs=1e-12)
    assert ph_obs[4] == pytest.approx(6.5, abs=1e-12)
    assert ph_obs[5] == pytest.approx(7.2, abs=1e-12)
    assert ph_obs[6] == pytest.approx(7.2, abs=1e-12)

    # (3) Independent equivalent unbuffered free-H+ ODE + 4x dt/2 convergence.
    ref = _independent_free_h_ode(
        spec_dt, [(0.0, h_mM(7.0)), (0.002, h_mM(6.5)), (0.004, h_mM(7.2))]
    )
    h_row = list(spec_dt.model.species_ids).index("H")
    q_dt = float(fin_dt.state.passive_dissipated_energy_pJ[0])
    q_half = float(fin_half.state.passive_dissipated_energy_pJ[0])
    w_dt = float(fin_dt.state.reservoir_work_pJ[0])
    w_half = float(fin_half.state.reservoir_work_pJ[0])
    s_dt = float(fin_dt.state.reservoir_supplied[h_row, 0])
    err_q_dt = abs(q_dt - ref["q_diss"]) / abs(ref["q_diss"])
    err_q_half = abs(q_half - ref["q_diss"]) / abs(ref["q_diss"])
    err_w_dt = abs(w_dt - ref["w_res"]) / abs(ref["w_res"])
    err_w_half = abs(w_half - ref["w_res"]) / abs(ref["w_res"])
    assert err_q_dt < 1e-5 and err_w_dt < 1e-6
    assert 3.8 < err_q_dt / err_q_half < 4.2
    assert 3.8 < err_w_dt / err_w_half < 4.2
    assert abs(s_dt - ref["s_h"]) / abs(ref["s_h"]) < 1e-6
    vm_end = float(np.asarray(obs_dt.membrane_voltage_V)[-1, 0])
    assert abs(vm_end - ref["v_m"]) < 1e-11
    c_in_end = float(
        (fin_dt.layout.amount_reference[h_row, 0] + fin_dt.state.amount_increment[h_row, 0])
        / fin_dt.layout.volume[0]
    )
    pmf_end = vm_end + (R * 310.0 / F) * math.log(c_in_end / h_mM(7.2))
    assert abs(pmf_end - ref["pmf"]) < 1e-10

    # (4) Exact bath_dose_free_energy_pJ (with ΔS_c) vs 64-pt Gauss-Legendre at V_b and 1e9 pL.
    for sp, fin in ((spec_dt, fin_dt), (spec_big, fin_big)):
        amt0 = np.asarray(fin.layout.extracellular_amount_reference)[:, 0]
        amt1 = np.asarray(fin.state.bath_held_amount_fmol)[:, 0]
        df_quad = _quadrature_dose_free_energy_pJ(sp, amt0, amt1)
        booked = float(fin.state.bath_dose_free_energy_pJ[0])
        assert abs(booked - df_quad) / abs(df_quad) < 1e-14
        model = get_model(sp.model)
        bal = model.balances(type(fin.state)(*map(np.asarray, fin.state)), fin.layout)
        assert abs(float(bal["bath_dose_free_energy"][0])) < 1e-12 * abs(booked)
        assert abs(float(bal["reservoir_work"][0])) < 1e-14 * abs(float(fin.state.reservoir_work_pJ[0]))

    # (5) Weak-acid HA = {H: 1, B: 1} titration (reuses same v1 window executable).
    base_ha = _held_bath_leak_world(bath_buffered=True, cell_buffered=False, dt=1e-3, end_time=0.004)
    bath_id = base_ha["model"]["extracellular"][0]["id"]
    spec_ha = parse_spec(
        bfx.with_bath_schedule(
            cs.frozen_definition(base_ha),
            [bath_id],
            {"HA": {"H": 1, "B": 1}},
            [(0.002, [bath_id], {"HA": 0.5})],
        )
    )
    _, _, fin_ha = _window_run(spec_ha, width=2, row_checks="device")
    df_ha_quad = _quadrature_dose_free_energy_pJ(
        spec_ha,
        np.asarray(fin_ha.layout.extracellular_amount_reference)[:, 0],
        np.asarray(fin_ha.state.bath_held_amount_fmol)[:, 0],
    )
    assert float(fin_ha.state.bath_dose_free_energy_pJ[0]) == pytest.approx(df_ha_quad, rel=1e-14)

    # (6) Bitwise checkpoint restart across both switch boundaries (t = 2 ms and t = 4 ms).
    for w_idx in (0, 1):
        _, _, restarted = _window_run(
            spec_dt, width=2, row_checks="device", checkpoint=out_dt[w_idx].final
        )
        for a, b in zip(fin_dt.state, restarted.state, strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

    # (7) Planted total-vs-free reconciliation failure on the accepted trajectory.
    model_dt = get_model(spec_dt.model)
    p_dt = fin_dt.layout
    final_row = type(fin_dt.state)(*map(np.asarray, fin_dt.state))
    bal_dt = model_dt.balances(final_row, p_dt)
    model_dt.check_values(final_row, spec_dt, steps=[6])
    rows = {}
    for w in out_dt:
        for k, t in enumerate(np.asarray(w.times)):
            rows[float(t)] = type(w.final.state)(*(np.asarray(v)[k] for v in w.history))
    hist = model_dt.STATE_TYPE(*(np.stack(v) for v in zip(*(rows[t] for t in sorted(rows)), strict=True)))
    k_free, _ = bath_schedule.reconciliation(final_row, p_dt, xp=np)
    b_planted = (
        1e-3 * R * 310.0 * np.sum(
            np.log(np.asarray(hist.bath_held_amount_fmol)[0] / np.asarray(hist.bath_held_amount_fmol)[3])
            * np.asarray(hist.reservoir_supplied)[2],
            axis=0,
        )
        + 1e-3 * R * 310.0 * np.sum(
            np.log(np.asarray(hist.bath_held_amount_fmol)[3] / np.asarray(hist.bath_held_amount_fmol)[5])
            * np.asarray(hist.reservoir_supplied)[4],
            axis=0,
        )
    )
    k_planted = b_planted + 1e-3 * R * 310.0 * np.sum(
        np.log(np.asarray(final_row.bath_held_amount_fmol) / np.asarray(p_dt.extracellular_amount_reference))
        * np.asarray(final_row.reservoir_supplied),
        axis=0,
    )
    honest_rw = abs(float(bal_dt["reservoir_work"][0]))
    planted_rw = abs(float(bal_dt["reservoir_work"][0] + k_free[0] - k_planted[0]))
    assert planted_rw > 1e6 * max(honest_rw, 1e-16)
    planted_row = final_row._replace(
        bath_reservoir_work_term_pJ=final_row.bath_reservoir_work_term_pJ + (k_planted - k_free)
    )
    with pytest.raises(NumericalError, match="reservoir_work"):
        model_dt.check_values(planted_row, spec_dt, steps=[6])

    # (8) Step-doubled energy check X2 passes on the pH 7.0 -> 6.5 -> 7.2 buffered bath schedule.
    res_x2 = run(parse_spec(_make_ph_world(dt=1e-3, x2=True)))
    ec = res_x2.final.energy_check
    assert ec is not None and len(ec.counted_q) >= 1
    assert 3.9 < float(np.median(ec.counted_q)) < 4.1
    assert ec.max_integration_error < 1e-2

    # (9) Neutral unbuffered solute G stepped on the pH-buffered held bath preserves free H and ΔS_c = 0.
    base_g = _held_bath_leak_world(bath_buffered=True, cell_buffered=False, dt=1e-3, end_time=0.004)
    base_g["model"]["species"].append(dict(id="G", valence=0, standard_mu_RT=0.0))
    for node in (*base_g["model"]["cells"], *base_g["model"]["extracellular"]):
        node["initial_amount_fmol"]["G"] = 1.0 * node["volume_pL"]
    base_g["model"]["membranes"][0]["permeability_m_per_s"]["G"] = 1e-7
    base_g["execution"]["material_balance_atol_fmol"]["G"] = 1e-10
    bath_g = base_g["model"]["extracellular"][0]["id"]
    spec_g = parse_spec(
        bfx.with_bath_schedule(
            cs.frozen_definition(base_g),
            [bath_g],
            {"G": {"G": 1}},
            [(0.002, [bath_g], {"G": 1.0})],
        )
    )
    _, _, fin_g = _window_run(spec_g, width=2, row_checks="device")
    assert float(fin_g.state.bath_held_speciation_energy_pJ[0]) == 0.0
    assert float(fin_g.state.bath_held_free_concentration_mM[h_row, 0]) == pytest.approx(
        h_mM(7.0), rel=1e-14
    )
    v_b = float(base_g["model"]["extracellular"][0]["volume_pL"])
    df_g = 1e-3 * R * 310.0 * (2.0 * v_b * math.log(2.0) - v_b)
    assert float(fin_g.state.bath_dose_free_energy_pJ[0]) == pytest.approx(df_g, rel=1e-14)


def test_scheduled_buffered_held_bath_under_general_rapid_binding():
    """FR-83 general cells.binding.rapid_binding@1 verification:
    - monoprotic B + H <-> HB (cells.route.proton_constant_field_leak@2, pH 7.0 -> 6.5 -> 7.2) matches v1's
      bath_dose_free_energy_pJ and reservoir_work_pJ, keeps bitwise host/device parity, and passes
      the X2 step-doubled energy check;
    - multi-ligand H + Mg on binder nuc4 (S3 at V_b = 1e9 pL) stepping total H +10% shifts all
      three coupled equilibrium free concentrations (H, Mg, nuc4 base), matches 64-pt Gauss-Legendre
      reversible work to < 1e-14, and closes every ledger with row_checks='device'.
    D224 landing note: 3 compiled general-binding composite programs (monoprotic window, monoprotic
    X2 scan, S3 multi-ligand window; ~127 s cold on 2 cores)."""
    from cells.definitions import pump_composite_spec as cs
    from cells.registry import laws
    from tests.unit.test_rapid_binding_world import reading_carrier, reads_law, reference_cell
    from validation.tissue import bath_schedule_fixtures as bfx

    # (1) Monoprotic cells.binding.rapid_binding@1 stepping pH 7.0 -> 6.5 -> 7.2 + X2.
    base_g = _held_bath_leak_world(
        bath_buffered=True, cell_buffered=False, dt=1e-3, end_time=0.006, general=True
    )
    base_g["model"]["passive_routes"][0]["permeability_m_per_s"] = 1e-6
    bath_id = base_g["model"]["extracellular"][0]["id"]
    h70, h65, h72 = _total_h_v1(7.0), _total_h_v1(6.5), _total_h_v1(7.2)
    raw_g = bfx.with_bath_schedule(
        cs.frozen_definition(base_g),
        [bath_id],
        {"HM": {"H": 1, "M": 1}},
        [(0.002, [bath_id], {"HM": h65 - h70}), (0.004, [bath_id], {"HM": h72 - h70})],
    )
    spec_g = parse_spec(raw_g)
    _, _, fin_g = _window_run(spec_g, width=2, row_checks="device")
    _, _, fin_g_host = _window_run(spec_g, width=2, row_checks="host")
    for a, b in zip(fin_g.state, fin_g_host.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    df_quad_g = _quadrature_dose_free_energy_pJ(
        spec_g,
        np.asarray(fin_g.layout.extracellular_amount_reference)[:, 0],
        np.asarray(fin_g.state.bath_held_amount_fmol)[:, 0],
    )
    assert float(fin_g.state.bath_dose_free_energy_pJ[0]) == pytest.approx(df_quad_g, rel=1e-14)
    ref = _independent_free_h_ode(
        spec_g, [(0.0, h_mM(7.0)), (0.002, h_mM(6.5)), (0.004, h_mM(7.2))]
    )
    assert abs(float(fin_g.state.reservoir_work_pJ[0]) - ref["w_res"]) / abs(ref["w_res"]) < 1e-6
    raw_g_x2 = copy.deepcopy(raw_g)
    raw_g_x2["execution"]["energy_check"] = dict(
        check="cells.execution.step_doubled_energy@1",
        integration_error_cap=1e-2,
    )
    res_g_x2 = run(parse_spec(raw_g_x2))
    ec_g = res_g_x2.final.energy_check
    assert ec_g is not None and len(ec_g.counted_q) >= 1
    assert 3.9 < float(np.median(ec_g.counted_q)) < 4.1
    assert ec_g.max_integration_error < 1e-2

    # (2) Multi-ligand H + Mg on binder nuc4 (S3 at V_b = 1e9 pL).
    raw_s3, _ = reference_cell("S3", 0)
    m = raw_s3["model"]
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
    raw_s3["experiment"]["end_time"] = 0.004
    raw_s3["experiment"]["observation_times"] = [0.0, 0.004]
    h_tot_mM = m["extracellular"][0]["initial_amount_fmol"]["H"] / v_bath
    raw_s3_carried = kind_fixtures.declare_carrier(raw_s3, species="H", rate=1e-10)
    raw_s3_sched = bfx.with_bath_schedule(
        cs.frozen_definition(raw_s3_carried),
        [bath],
        {"HM": {"H": 1, "M": 1}},
        [(0.002, [bath], {"HM": 0.1 * h_tot_mM})],
    )
    registry = laws.active().extended(reads_law())
    kinds = kind_fixtures.registry(reading_carrier(), proton_buffer.PROTON_BUFFER)
    with kind_registry.scope(kinds), laws.scope(registry):
        spec_s3 = parse_spec(raw_s3_sched)
        _, _, fin_s3 = _window_run(spec_s3, width=2, row_checks="device")
        ids = list(spec_s3.model.species_ids)
        # All three coupled equilibrium free concentrations shift at the H step.
        for sp_name, expect_up in (("H", True), ("Mg", True), ("nuc4", False)):
            r = ids.index(sp_name)
            c0 = float(fin_s3.layout.reservoir_free_concentration_mM[r, 0])
            c1 = float(fin_s3.state.bath_held_free_concentration_mM[r, 0])
            assert (c1 > c0) if expect_up else (c1 < c0)
        df_s3_quad = _quadrature_dose_free_energy_pJ(
            spec_s3,
            np.asarray(fin_s3.layout.extracellular_amount_reference)[:, 0],
            np.asarray(fin_s3.state.bath_held_amount_fmol)[:, 0],
        )
        booked_s3 = float(fin_s3.state.bath_dose_free_energy_pJ[0])
        assert abs(booked_s3 - df_s3_quad) / abs(df_s3_quad) < 1e-14
        model_s3 = get_model(spec_s3.model)
        bal_s3 = model_s3.balances(type(fin_s3.state)(*map(np.asarray, fin_s3.state)), fin_s3.layout)
        assert abs(float(bal_s3["bath_dose_free_energy"][0])) < 1e-12 * abs(booked_s3)
        assert abs(float(bal_s3["reservoir_work"][0])) < 1e-14 * max(
            abs(float(fin_s3.state.reservoir_work_pJ[0])), 1e-12
        )


def test_continuum_field_exchange_phase2b_buffered_equivalence_deep_depletion_general_and_hybrid():
    """FR-84 Phase 2b compiled end-to-end buffered continuum suite (Tier 3, ~150 s cold on 1 core):
    (1) buffered exterior continuum (h = 1e-4 mM, 1 mM buffer, pKa = 7.0) with
        cells.route.proton_constant_field_leak@1 + cells.cycle.ion_rotary_serial@1 +
        cells.heat.trapezoid_nonnegative@1, exact free-H readout, two-plate capacitance, and
        < 1e-12 pJ closure;
    (2) deep depletion through the buffer equivalence point (h/h_0 < 1e-5) with exact
        field_grid_energy < 1e-12 pJ;
    (3) general multi-ligand cells.binding.rapid_binding@1 (H + Mg + immobile ATP) with
        cells.route.proton_constant_field_leak@2, row_checks='device' bitwise parity, and
        < 1e-12 pJ closure;
    (4) hybrid world combining a facilitated (D_H = 16 D_B) buffered continuum port with passive
        cytosolic cells.operator.local_species_reactions@1 and cells.cycle.ion_rotary_serial@1."""
    from cells.definitions import pump_composite_spec as cs
    from cells.execution.runner import run as run_sim
    from cells.kinds import passive_routes, transporter
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import species_reactions as sr
    from tests.unit.test_species_exchange import _fr84_phase2b_raw
    from tests.window_row_check_fixtures import assert_same_windows, windows
    from validation.tissue import secreted_species_fixtures as fx
    from validation.tissue import species_reactions_fixtures as rfx

    def _max_err(res, spec):
        m = get_model(spec.model)
        _, p = m.initial_values(spec)
        e_max, ge_max = 0.0, 0.0
        for k in range(len(res.times)):
            row = m.STATE_TYPE(*(np.asarray(v)[k] for v in res.history))
            bal = m.balances(row, p)
            e_max = max(e_max, abs(float(bal["energy"])))
            ge_max = max(ge_max, abs(float(bal["field_grid_energy"])))
        return e_max, ge_max, m, p

    # (1) Buffered exterior equivalence + single-cell gauge_reference two-plate capacitance
    raw_eq = _fr84_phase2b_raw(buffered_outside=True, with_rotor=True, k_exch=1, dt=1e-4, n_steps=4)
    raw_eq["execution"]["jit"] = True
    spec_eq = parse_spec(raw_eq)
    res_eq = run_sim(spec_eq)
    e_eq, ge_eq, _, p_eq = _max_err(res_eq, spec_eq)
    assert abs(float(res_eq.history.field_sampled_concentration_mM[0, 0, 0]) - 1e-4) <= 1e-15
    assert e_eq < 1e-12 and ge_eq < 1e-12
    z_eq = np.asarray(p_eq.valence)
    qc = np.asarray(p_eq.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_eq * np.asarray(res_eq.history.amount_increment[-1]), axis=0
    )
    qo = np.asarray(p_eq.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_eq * np.asarray(res_eq.history.extracellular_amount_increment[-1]), axis=0
    )
    assert float(np.max(np.abs(qc + qo))) <= 1e-26
    assert float(np.max(np.abs(qo + np.asarray(p_eq.membrane_capacitance) * np.asarray(res_eq.observations.membrane_voltage_V[-1])))) <= 1e-25

    # (2) Deep depletion h/h_0 < 1e-5 through buffer equivalence point
    raw_dep = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=True,
        grid_shape=(2, 1, 1),
        spacing_m=(1e-6, 1e-6, 1e-6),
        h_free_ext_mM=1e-4,
        b_ext_mM=0.002,
        pk_b=7.0,
        k_on_ext=1e12,
        h_free_cell_mM=1e-10,
        b_cell_mM=5.0,
        v_m0=-0.060,
        leak_perm=2e-4,
        with_rotor=True,
        d_h=0.0,
        d_b=0.0,
        k_exch=1,
        dt=2.5e-4,
        n_steps=200,
        max_lj_V=1e-2,
    )
    raw_dep["execution"]["jit"] = True
    raw_dep["model"]["membranes"][0]["area_m2"] = 1e-11
    raw_dep["model"]["membranes"][0]["capacitance_F"] = 5e-11
    q_dep_c = 5e-11 * (-0.060)
    raw_dep["model"]["cells"][0]["initial_charge_C"] = q_dep_c
    raw_dep["model"]["extracellular"][0]["initial_charge_C"] = -q_dep_c
    val_dep = {s["id"]: s["valence"] for s in raw_dep["model"]["species"]}
    raw_dep["model"]["cells"][0]["fixed_charge_equivalent_fmol"] = q_dep_c / CHARGE_PER_FMOL - sum(
        val_dep[s] * a for s, a in raw_dep["model"]["cells"][0]["initial_amount_fmol"].items()
    )
    raw_dep["model"]["extracellular"][0]["fixed_charge_equivalent_fmol"] = -q_dep_c / CHARGE_PER_FMOL - sum(
        val_dep[s] * a for s, a in raw_dep["model"]["extracellular"][0]["initial_amount_fmol"].items()
    )
    raw_dep["model"][transporter.MODEL_KEY]["populations"][0]["capacity_fmol_s"] = 1e-9
    raw_dep["model"][transporter.MODEL_KEY]["populations"][0]["parameters"]["steps_per_turn"] = 3
    raw_dep["experiment"][transporter.ROTOR_SCHEDULE_KEY][0]["torque"][0]["torque_pN_nm"] = 0.0
    spec_dep = parse_spec(raw_dep)
    res_dep = run_sim(spec_dep)
    _, ge_dep, _, _ = _max_err(res_dep, spec_dep)
    h_post = np.asarray(res_dep.history.field_post_exchange_concentration_mM)[:, 0, 0]
    assert float(h_post[-1] / h_post[0]) < 1e-5
    assert ge_dep < 1e-12

    # (3) General multi-ligand cells.binding.rapid_binding@1 (H + Mg + immobile ATP) with device checks
    ln10 = math.log(10.0)
    cap_F, v_m0 = 1e-12, -0.050
    q_c = cap_F * v_m0 / CHARGE_PER_FMOL
    val_g = dict(Na=1, Cl=-1, H=1, Mg=2, ATP=-4)
    cc_g = dict(Na=10.0, Cl=20.0, H=0.5, Mg=1.0, ATP=2.0)
    oc_g = dict(Na=145.0, Cl=150.0, H=0.8, Mg=1.2, ATP=2.0)
    base_g = {
        "schema_version": 1,
        "model": {
            "id": "cells.model.resolved_pump_tissue@3",
            "temperature_K": 310.0,
            "standard_concentration_mM": 1000.0,
            "species": [
                dict(id="Na", valence=1, standard_mu_RT=0.0),
                dict(id="Cl", valence=-1, standard_mu_RT=0.0),
                dict(id="H", valence=1, standard_mu_RT=0.0),
                dict(id="Mg", valence=2, standard_mu_RT=0.0),
                dict(
                    id="ATP",
                    valence=-4,
                    standard_mu_RT=0.0,
                    forms=[
                        dict(id="HATP", counts={"H": 1}, valence=-3, standard_mu_RT=-6.5 * ln10),
                        dict(id="MgATP", counts={"Mg": 1}, valence=-2, standard_mu_RT=-4.0 * ln10),
                    ],
                ),
            ],
            "cells": [
                {
                    "id": "cell_0",
                    "volume_pL": 1.0,
                    "initial_amount_fmol": dict(cc_g),
                    "fixed_charge_equivalent_fmol": q_c - sum(val_g[s] * cc_g[s] for s in val_g),
                    "initial_charge_C": cap_F * v_m0,
                }
            ],
            "extracellular": [
                {
                    "id": "port_0",
                    "volume_pL": 1.0,
                    "initial_amount_fmol": dict(oc_g),
                    "fixed_charge_equivalent_fmol": -q_c - sum(val_g[s] * oc_g[s] for s in val_g),
                    "initial_charge_C": -cap_F * v_m0,
                    "reservoir": False,
                    "boundary_potential_V": 0.0,
                }
            ],
            "closure": {
                "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                "gauge_reference": "port_0",
            },
            "membranes": [
                {
                    "id": "mem_0",
                    "inside": "cell_0",
                    "outside": "port_0",
                    "area_m2": 1e-10,
                    "capacitance_F": cap_F,
                    "permeability_m_per_s": dict.fromkeys(val_g, 0.0),
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                }
            ],
            "channels": [],
            "junctions": [],
            "faces": [],
            passive_routes.MODEL_KEY: [
                {
                    "id": "h_leak_v2",
                    "patch": "mem_0",
                    "law": "cells.route.proton_constant_field_leak@2",
                    "species": "H",
                    "permeability_m_per_s": 1e-6,
                }
            ],
            proton_buffer.MODEL_KEY: [
                {
                    "read_id": proton_buffer.GENERAL_READ_ID,
                    "ligand_rows": ["H", "Mg"],
                    "binders": {"cell_0": ["ATP"], "port_0": ["ATP"]},
                    "k_on_per_mM_s": {"ATP": {"H": 1e9, "Mg": 1e8}},
                    "proton_row": "H",
                }
            ],
        },
        "experiment": {
            "end_time": 0.004,
            "observation_times": [0.0, 0.001, 0.002, 0.003, 0.004],
            "membrane_controls": [{"membrane_id": "mem_0", "schedule": [{"time": 0.0, "availability": 1.0}]}],
            "channel_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "junction_controls": [],
        },
        "execution": {
            "backend": "cpu",
            "solver": fx.IMEX,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": 1e-3,
            "max_steps": 8,
            "capacity": 1,
            "extracellular_capacity": 1,
            "membrane_capacity": 1,
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": True,
            "material_balance_atol_fmol": dict.fromkeys(val_g, 1e-10),
        },
    }
    raw_g = cs.frozen_definition(base_g)
    raw_g["model"]["operators"] = [
        {
            "law": cfe.LAW_ID,
            "grid": {
                "shape": [4, 1, 1],
                "low_m": [0.0, 0.0, 0.0],
                "spacing_m": [1e-5, 1e-5, 1e-5],
                "boundaries": {k: {"kind": "neumann"} for k in cfe.FACE_KEYS},
            },
            "electrolyte": {
                "counter_ion": "Cl",
                "background_ionic_strength_mM": 150.0,
                "max_liquid_junction_V": 1e-3,
            },
            "species": [
                {"id": "H", "diffusivity_m2_per_s": 1e-9, "initial": {"form": "uniform", "concentration_mM": oc_g["H"]}, "catalogue": None, "evidence": None},
                {"id": "Mg", "diffusivity_m2_per_s": 5e-10, "initial": {"form": "uniform", "concentration_mM": oc_g["Mg"]}, "catalogue": None, "evidence": None},
                {"id": "ATP", "diffusivity_m2_per_s": 0.0, "initial": {"form": "uniform", "concentration_mM": oc_g["ATP"]}, "catalogue": None, "evidence": None},
            ],
            "ports": [
                {"id": "p_0", "outside_node": "port_0", "footprint": {"law": "nearest"}, "exchange_interval_steps": 2, "initial_position_m": [5e-6, 5e-6, 5e-6]}
            ],
        }
    ]
    raw_g["experiment"][cfe.TRAJECTORIES_KEY] = {}
    spec_g = parse_spec(raw_g)
    assert_same_windows(windows(spec_g, 2, "host"), windows(spec_g, 2, "device"))
    e_g, ge_g, _, _ = _max_err(run_sim(spec_g), spec_g)
    assert e_g < 1e-12 and ge_g < 1e-12

    # (4) Hybrid world: facilitated buffered continuum + cytosolic passive reactions + rotor
    raw_hyb = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=True,
        d_h=1.6e-9,
        d_b=1e-10,
        with_rotor=True,
        k_exch=2,
        dt=1e-3,
        n_steps=4,
    )
    raw_hyb["execution"]["jit"] = True
    for sid, mu in (("S", 0.0), ("P_prod", -0.5)):
        raw_hyb["model"]["species"].append(dict(id=sid, valence=0, standard_mu_RT=mu))
        for n in (*raw_hyb["model"]["cells"], *raw_hyb["model"]["extracellular"]):
            n["initial_amount_fmol"][sid] = (2.0 if sid == "S" and n["id"] == "port_0" else 0.5) * n["volume_pL"]
        for m in raw_hyb["model"]["membranes"]:
            m["permeability_m_per_s"][sid] = 0.0
        raw_hyb["execution"]["material_balance_atol_fmol"][sid] = 1e-10
    raw_hyb["model"][passive_routes.MODEL_KEY].append(
        {"id": "s_perm", "patch": "mem_0", "law": "cells.route.passive_neutral_permeation@1", "species": "S", "permeability_m_per_s": 5e-7}
    )
    op_hyb = raw_hyb["model"]["operators"][0]
    op_hyb["species"].append(
        {"id": "S", "diffusivity_m2_per_s": 5e-10, "initial": {"form": "uniform", "concentration_mM": 2.0}, "catalogue": None, "evidence": None}
    )
    traj_hyb = raw_hyb["experiment"].pop(cfe.TRAJECTORIES_KEY)
    raw_hyb["model"]["operators"] = []
    raw_hyb = rfx.with_reactions(
        raw_hyb,
        [
            dict(id="S", moieties={"S": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
            dict(id="P_prod", moieties={"S": 1}, standard_mu_RT=-0.5, catalogue=None, evidence=None),
        ],
        [dict(id="iso", sites={"cells": ["cell_0"]}, reactants={"S": 1}, products={"P_prod": 1}, law=sr.PASSIVE_LAW, forward_rate_per_s=2.0, factors=[])],
        [("iso", None, [(0.0, 1.0)])],
        c0=1000.0,
    )
    raw_hyb["model"]["operators"].append(op_hyb)
    raw_hyb["experiment"][cfe.TRAJECTORIES_KEY] = traj_hyb
    spec_hyb = parse_spec(raw_hyb)
    e_h, ge_h, _, _ = _max_err(run_sim(spec_hyb), spec_hyb)
    assert e_h < 1e-12 and ge_h < 1e-12



# ------------------------------------------------------------------ FR-89 full bioenergetic composition


def _fr89_bioenergetic_world(
    *,
    with_bath_schedule=False,
    with_continuum_phase2a=False,
    with_continuum_phase2b=False,
    swap_cells=False,
    dt=5e-4,
    end=2e-3,
):
    """Build a full Frame-B bioenergetic world combining monoprotic cells.binding.rapid_binding@1,
    all four FR-82/FR-86 membrane cycles, coupled 2-shaft cells.cycle.ion_rotary_serial@1 rotors,
    cells.route.proton_constant_field_leak@2, cells.heat.trapezoid_nonnegative@1, and an FR-89
    passive saturable metabolic network (common_modular + independent, catalyst, Hill & basal-Hill
    factors, affinity_share=2, unsaturated Water), optionally with FR-83 buffered bath switch,
    FR-84 Phase 2a 2-cell overlapping neutral continuum field, or FR-84 Phase 2b 2-cell overlapping
    buffered & charged exterior continuum field."""
    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import passive_routes, transporter
    from cells.laws.cycles import (
        ion_rotary_serial,
        nadh_quinone_oxidoreductase_nonpumping,
        pep_sugar_phosphotransferase,
        proton_coupled_multi_atp_synthase,
        quinol_oxygen_proton_cycle,
    )
    from cells.operators import continuum_field_exchange, species_reactions as sr
    from validation.tissue import bath_schedule_fixtures as bfx
    from validation.tissue import secreted_species_fixtures as fx
    from validation.tissue import species_reactions_fixtures as rfx

    c0 = 1.0
    t_k = 310.15
    v_cell, v_bath = 1.0, 1e6
    area, cap, v_m0 = 1e-10, 1e-12, -0.100
    val = {
        "Na": 1, "K": 1, "Cl": -1, "H": 1, "B": 0,
        "ATP": -4, "ADP": -3, "Pi": -2, "Water": 0,
        "NAD": -1, "NADH": -2, "Q": 0, "QH2": 0, "O2": 0,
        "Sugar": 0, "SugarP": -2, "PEP": -3, "Pyruvate": -1, "E_cat": 0,
    }
    mu = {
        "Na": 0.0, "K": 0.0, "Cl": 0.0, "H": 0.0, "B": 0.0,
        "ATP": 12.0, "ADP": 0.0, "Pi": 0.0, "Water": -math.log(55000.0),
        "NAD": 0.0, "NADH": 8.0, "Q": 0.0, "QH2": 4.0, "O2": 10.0,
        "Sugar": 5.0, "SugarP": 2.0, "PEP": 10.0, "Pyruvate": 0.0, "E_cat": 0.0,
    }
    k_b = 1e-4
    mu_bh = math.log(k_b / c0)
    h_in, b_in = 10.0 ** (-4.4), 25.0
    h_eq_in = h_in + b_in * h_in / (h_in + k_b)
    h_bath, b_bath = 10.0 ** (-3.6), 20.0
    h_eq_bath = h_bath + b_bath * h_bath / (h_bath + k_b)

    cell_c = {
        "Na": 15.0, "K": 140.0, "Cl": 30.0, "H": h_eq_in, "B": b_in,
        "ATP": 4.0, "ADP": 1.0, "Pi": 5.0, "Water": 55000.0,
        "NAD": 2.0, "NADH": 0.5, "Q": 1.0, "QH2": 1.0, "O2": 0.2,
        "Sugar": 1.0, "SugarP": 1.0, "PEP": 1.0, "Pyruvate": 1.0, "E_cat": 0.1,
    }
    bath_c = {
        "Na": 145.0, "K": 5.0, "Cl": 150.0, "H": h_eq_bath, "B": b_bath,
        "ATP": 1e-3, "ADP": 1e-3, "Pi": 1.0, "Water": 55000.0,
        "NAD": 1e-3, "NADH": 1e-3, "Q": 1e-3, "QH2": 1e-3, "O2": 0.25,
        "Sugar": 5.0, "SugarP": 1e-3, "PEP": 1e-3, "Pyruvate": 1e-3, "E_cat": 1e-3,
    }
    q_cell_fmol = cap * v_m0 / CHARGE_PER_FMOL
    fixed_cell = q_cell_fmol - sum(val[s] * cell_c[s] * v_cell for s in val)
    fixed_bath = -sum(val[s] * bath_c[s] * v_bath for s in val)

    sp_list = []
    for s, z in val.items():
        e = {"id": s, "valence": z, "standard_mu_RT": mu[s]}
        if s == "B":
            e["forms"] = [{"id": "BH", "counts": {"H": 1}, "standard_mu_RT": mu_bh, "valence": 1}]
        sp_list.append(e)

    n_cells = 2 if (with_continuum_phase2a or with_continuum_phase2b) else 1
    order = (
        [1, 0] if ((with_continuum_phase2a or with_continuum_phase2b) and swap_cells) else list(range(n_cells))
    )
    cells_list = [
        {
            "id": f"cell_{i}",
            "volume_pL": v_cell,
            "initial_amount_fmol": {s: cell_c[s] * v_cell for s in val},
            "fixed_charge_equivalent_fmol": fixed_cell,
            "initial_charge_C": cap * v_m0,
        }
        for i in order
    ]
    perm_zero = dict.fromkeys(val, 0.0)
    perm_mem = dict(perm_zero) if with_continuum_phase2b else dict(perm_zero, K=1e-10)
    membranes = []
    p_routes = []
    if with_continuum_phase2b:
        v_port = 1.0
        fixed_port = -q_cell_fmol - sum(val[s] * bath_c[s] * v_port for s in val)
        extracellular = [
            {
                "id": f"port_{i}",
                "volume_pL": v_port,
                "initial_amount_fmol": {s: bath_c[s] * v_port for s in val},
                "fixed_charge_equivalent_fmol": fixed_port,
                "initial_charge_C": -cap * v_m0,
                "reservoir": False,
                "boundary_potential_V": 0.0,
            }
            for i in order
        ]
        for i in order:
            membranes.append(
                {
                    "id": f"mem_{i}",
                    "inside": f"cell_{i}",
                    "outside": f"port_{i}",
                    "area_m2": area,
                    "capacitance_F": cap,
                    "permeability_m_per_s": dict(perm_mem),
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                }
            )
            p_routes.extend(
                [
                    {
                        "id": f"h_leak_{i}",
                        "patch": f"mem_{i}",
                        "law": "cells.route.proton_constant_field_leak@2",
                        "species": "H",
                        "permeability_m_per_s": 1e-8,
                    },
                    {
                        "id": f"sugar_port_{i}",
                        "patch": f"mem_{i}",
                        "law": "cells.route.passive_neutral_permeation@1",
                        "species": "Sugar",
                        "permeability_m_per_s": 1e-7,
                    },
                    {
                        "id": f"o2_port_{i}",
                        "patch": f"mem_{i}",
                        "law": "cells.route.passive_neutral_permeation@1",
                        "species": "O2",
                        "permeability_m_per_s": 1e-7,
                    },
                ]
            )
        buffered_nodes = [f"cell_{i}" for i in order] + [f"port_{i}" for i in order]
        closure_cfg = {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_references": [f"port_{i}" for i in order],
        }
    else:
        extracellular = [
            {
                "id": "bath_0",
                "volume_pL": v_bath,
                "initial_amount_fmol": {s: bath_c[s] * v_bath for s in val},
                "fixed_charge_equivalent_fmol": fixed_bath,
                "initial_charge_C": 0.0,
                "reservoir": True,
                "boundary_potential_V": 0.0,
            }
        ]
        for i in order:
            membranes.append(
                {
                    "id": f"mem_{i}",
                    "inside": f"cell_{i}",
                    "outside": "bath_0",
                    "area_m2": area,
                    "capacitance_F": cap,
                    "permeability_m_per_s": dict(perm_mem),
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                }
            )
            p_routes.append(
                {
                    "id": f"h_leak_{i}",
                    "patch": f"mem_{i}",
                    "law": "cells.route.proton_constant_field_leak@2",
                    "species": "H",
                    "permeability_m_per_s": 1e-8,
                }
            )
        if with_continuum_phase2a:
            v_port = 1.0
            fixed_port = -sum(val[s] * bath_c[s] * v_port for s in val)
            for i in order:
                extracellular.append(
                    {
                        "id": f"port_{i}",
                        "volume_pL": v_port,
                        "initial_amount_fmol": {s: bath_c[s] * v_port for s in val},
                        "fixed_charge_equivalent_fmol": fixed_port,
                        "initial_charge_C": 0.0,
                        "reservoir": False,
                        "boundary_potential_V": 0.0,
                    }
                )
                membranes.append(
                    {
                        "id": f"port_mem_{i}",
                        "inside": f"cell_{i}",
                        "outside": f"port_{i}",
                        "area_m2": area,
                        "capacitance_F": 1e-15,
                        "permeability_m_per_s": dict(perm_zero),
                        "law": "cells.route.constant_field@1",
                        "pump": None,
                        "calcium_pump": None,
                    }
                )
                p_routes.extend(
                    [
                        {
                            "id": f"sugar_port_{i}",
                            "patch": f"port_mem_{i}",
                            "law": "cells.route.passive_neutral_permeation@1",
                            "species": "Sugar",
                            "permeability_m_per_s": 1e-7,
                        },
                        {
                            "id": f"o2_port_{i}",
                            "patch": f"port_mem_{i}",
                            "law": "cells.route.passive_neutral_permeation@1",
                            "species": "O2",
                            "permeability_m_per_s": 1e-7,
                        },
                    ]
                )
        buffered_nodes = [f"cell_{i}" for i in order] + ["bath_0"]
        closure_cfg = {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_reference": None,
        }
    pb_block = [
        {
            "read_id": "cells.binding.rapid_binding@1",
            "ligand_rows": ["H"],
            "binders": {n: ["B"] for n in buffered_nodes},
            "k_on_per_mM_s": {"B": {"H": 1e9 if with_continuum_phase2b else 1e7}},
            "proton_row": "H",
        }
    ]
    pops, rots, coups, t_ctrls, r_ctrls = [], [], [], [], []
    for i in order:
        host_m = f"mem_{i}"
        pops_i = [
            {
                "id": f"pts_{i}",
                "host": host_m,
                "law": pep_sugar_phosphotransferase.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-4,
                "roles": {"Sugar": "Sugar", "PEP": "PEP", "SugarP": "SugarP", "Pyruvate": "Pyruvate"},
                "parameters": {"K_Sugar_mM": 0.5, "K_PEP_mM": 0.5},
                "held_rows": [],
            },
            {
                "id": f"ndh2_{i}",
                "host": host_m,
                "law": nadh_quinone_oxidoreductase_nonpumping.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-4,
                "roles": {"NADH": "NADH", "Q": "Q", "NAD": "NAD", "QH2": "QH2", "H": "H"},
                "parameters": {"K_NADH_mM": 0.1, "K_Q_mM": 0.2},
                "held_rows": [],
            },
            {
                "id": f"ox_{i}",
                "host": host_m,
                "law": quinol_oxygen_proton_cycle.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-4,
                "roles": {"QH2": "QH2", "O2": "O2", "Q": "Q", "H": "H"},
                "parameters": {"n_H": 4, "k_O2": 1e-4},
                "held_rows": [],
            },
            {
                "id": f"atpsyn_{i}",
                "host": host_m,
                "law": proton_coupled_multi_atp_synthase.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-4,
                "roles": {"ADP": "ADP", "Pi": "Pi", "ATP": "ATP", "H": "H", "Water": "Water"},
                "parameters": {
                    "n_H": 10,
                    "n_ATP": 3,
                    "affinity_share": 3,
                    "K_ADP_mM": 0.2,
                    "K_Pi_mM": 1.0,
                },
                "held_rows": [],
            },
            {
                "id": f"mot_a_{i}",
                "host": host_m,
                "law": ion_rotary_serial.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-7,
                "roles": {"ion": "H"},
                "parameters": {
                    "steps_per_turn": 26,
                    "intermediate_energy_kT": 1.5,
                    "inhibition_k_mM": 1e-3,
                },
                "held_rows": [],
                "one_way": True,
            },
            {
                "id": f"mot_b_{i}",
                "host": host_m,
                "law": ion_rotary_serial.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-7,
                "roles": {"ion": "H"},
                "parameters": {
                    "steps_per_turn": 26,
                    "intermediate_energy_kT": 1.5,
                    "inhibition_k_mM": 1e-3,
                },
                "held_rows": [],
                "one_way": True,
            },
        ]
        pops.extend(pops_i)
        for p_item in pops_i:
            t_ctrls.append(
                {"transporter_id": p_item["id"], "schedule": [{"time": 0.0, "availability": 1.0}]}
            )
        rots.extend(
            [
                {
                    "id": f"rot_a_{i}",
                    "host": host_m,
                    "count": 100,
                    "drag": {"value": 0.05, "per": "rad_per_s"},
                    "turned_by": f"mot_a_{i}",
                    "external_source": "load",
                },
                {
                    "id": f"rot_b_{i}",
                    "host": host_m,
                    "count": 100,
                    "drag": {"value": 0.05, "per": "rad_per_s"},
                    "turned_by": f"mot_b_{i}",
                    "external_source": "load",
                },
            ]
        )
        coups.append(
            {
                "id": f"coup_{i}",
                "rotors": [f"rot_a_{i}", f"rot_b_{i}"],
                "resistance": {"per": "rad_per_s", "matrix": [[0.05, 0.01], [0.01, 0.05]]},
            }
        )
        r_ctrls.extend(
            [
                {"rotor_id": f"rot_a_{i}", "torque": [{"time": 0.0, "torque_pN_nm": 0.0}]},
                {"rotor_id": f"rot_b_{i}", "torque": [{"time": 0.0, "torque_pN_nm": 0.0}]},
            ]
        )

    raw = cs.frozen_definition(
        {
            "schema_version": 1,
            "model": {
                "id": "cells.model.resolved_pump_tissue@3",
                "temperature_K": t_k,
                "standard_concentration_mM": c0,
                "species": sp_list,
                "cells": cells_list,
                "extracellular": extracellular,
                "closure": closure_cfg,
                "membranes": membranes,
                "channels": [],
                "junctions": [],
                "faces": [],
                "heat_bookings": {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
                proton_buffer.MODEL_KEY: pb_block,
                passive_routes.MODEL_KEY: p_routes,
                transporter.MODEL_KEY: {
                    "populations": pops,
                    "rotors": rots,
                    "rotor_couplings": coups,
                },
                "moieties": [
                    {"id": "Adenine", "weights": {"ATP": 1, "ADP": 1}},
                    {"id": "Nicotinamide", "weights": {"NAD": 1, "NADH": 1}},
                    {"id": "Quinone", "weights": {"Q": 1, "QH2": 1}},
                    {"id": "Phosphate", "weights": {"ATP": 3, "ADP": 2, "Pi": 1, "SugarP": 1, "PEP": 1}},
                    {"id": "Hexose", "weights": {"Sugar": 1, "SugarP": 1}},
                    {"id": "C3", "weights": {"PEP": 1, "Pyruvate": 1}},
                ],
            },
            "experiment": {
                "end_time": end,
                "observation_times": [0.0, end / 2, end],
                "membrane_controls": [
                    {"membrane_id": m["id"], "schedule": [{"time": 0.0, "availability": 1.0}]}
                    for m in membranes
                ],
                "channel_controls": [],
                "pump_controls": [],
                "calcium_pump_controls": [],
                "junction_controls": [],
                "transporter_controls": t_ctrls,
                transporter.ROTOR_SCHEDULE_KEY: r_ctrls,
            },
            "execution": {
                "backend": "cpu",
                "solver": fx.IMEX,
                "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
                "precision": "float64",
                "dt": dt,
                "max_steps": int(round(end / dt)) + 8,
                "capacity": n_cells,
                "extracellular_capacity": len(extracellular),
                "membrane_capacity": len(membranes),
                "edge_capacity": 0,
                "face_capacity": 0,
                "channel_capacity": 0,
                "max_trace_bytes": 1 << 28,
                "jit": True,
                "material_balance_atol_fmol": dict.fromkeys(val, 1e-10),
            },
        }
    )

    listed = [
        rfx.species("H", moieties={"H_el": 1}, mu=mu["H"]),
        rfx.species("ATP", moieties={"Ad": 1, "P": 3, "O": 13, "H_el": 12}, mu=mu["ATP"]),
        rfx.species("ADP", moieties={"Ad": 1, "P": 2, "O": 10, "H_el": 12}, mu=mu["ADP"]),
        rfx.species("Pi", moieties={"P": 1, "O": 4, "H_el": 1}, mu=mu["Pi"]),
        rfx.species("Water", moieties={"O": 1, "H_el": 2}, mu=mu["Water"]),
        rfx.species("PEP", moieties={"C3": 1, "P": 1, "O": 6, "H_el": 2}, mu=mu["PEP"]),
        rfx.species("Pyruvate", moieties={"C3": 1, "O": 3, "H_el": 3}, mu=mu["Pyruvate"]),
        rfx.species("SugarP", moieties={"Hex": 1, "P": 1, "O": 9, "H_el": 11}, mu=mu["SugarP"]),
        rfx.species("E_cat", moieties={"E": 1}, mu=mu["E_cat"]),
    ]
    rxs = [
        {
            "id": "atp_hydrolysis",
            "sites": {"cells": "all"},
            "reactants": {"ATP": 1, "Water": 1},
            "products": {"ADP": 1, "Pi": 1, "H": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": "E_cat",
            "catalytic_rate_per_s": 0.1 / 55000.0,
            "saturation_mM": {"ATP": 1.0, "ADP": 0.5, "Pi": 2.0},  # Water & H unsaturated
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [
                {
                    "law": "hill_inhibition",
                    "species": "ADP",
                    "half_saturation_mM": 2.0,
                    "hill_coefficient": 2.0,
                    "basal_fraction": 0.15,
                }
            ],
        },
        {
            "id": "pyruvate_kinase",
            "sites": {"cells": "all"},
            "reactants": {"PEP": 1, "ADP": 1, "H": 1},
            "products": {"Pyruvate": 1, "ATP": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.05,
            "saturation_mM": {"PEP": 0.4, "ADP": 0.5, "H": 1e-4, "Pyruvate": 1.0, "ATP": 2.0},
            "denominator": "independent",
            "affinity_share": 2,
            "factors": [
                {
                    "law": "hill_activation",
                    "species": "SugarP",
                    "half_saturation_mM": 0.5,
                    "hill_coefficient": 2.0,
                }
            ],
        },
    ]
    raw = rfx.with_reactions(raw, listed, rxs, [(r["id"], None, [(0.0, 1.0)]) for r in rxs], c0=c0)

    if with_bath_schedule:
        raw = bfx.with_bath_schedule(
            raw, ["bath_0"], {"hcl": {"H": 1, "Cl": 1}}, [(end / 2, ["bath_0"], {"hcl": 0.5})]
        )

    if with_continuum_phase2a:
        positions = {0: [1.5e-5, 1.5e-5, 1.5e-5], 1: [1.7e-5, 1.5e-5, 1.5e-5]}
        end_pos = {0: [1.6e-5, 1.5e-5, 1.5e-5], 1: [1.8e-5, 1.5e-5, 1.5e-5]}
        raw["model"]["operators"].append(
            {
                "law": continuum_field_exchange.LAW_ID,
                "overlap_mode": "volume_partitioned",
                "grid": {
                    "shape": [4, 4, 4],
                    "low_m": [0.0, 0.0, 0.0],
                    "spacing_m": [1e-5, 1e-5, 1e-5],
                    "boundaries": dict.fromkeys(
                        ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high"),
                        {"kind": "neumann"},
                    ),
                },
                "species": [
                    {
                        "id": "Sugar",
                        "diffusivity_m2_per_s": [1e-10, 1e-10, 1e-10],
                        "initial": {"form": "uniform", "concentration_mM": 5.0},
                        "catalogue": None,
                        "evidence": None,
                    },
                    {
                        "id": "O2",
                        "diffusivity_m2_per_s": [1e-9, 1e-9, 1e-9],
                        "initial": {"form": "uniform", "concentration_mM": 0.25},
                        "catalogue": None,
                        "evidence": None,
                    },
                ],
                "ports": [
                    {
                        "id": f"p_{i}",
                        "outside_node": f"port_{i}",
                        "footprint": {"law": "trilinear"},
                        "exchange_interval_steps": 2,
                        "initial_position_m": positions[i],
                    }
                    for i in order
                ],
            }
        )
        raw["experiment"]["continuum_field_trajectories"] = {
            f"p_{i}": [
                {"time": 0.0, "position_m": positions[i]},
                {"time": end, "position_m": end_pos[i]},
            ]
            for i in order
        }

    if with_continuum_phase2b:
        dx = 1e-5
        positions = {0: [1.5 * dx, 0.5 * dx, 0.5 * dx], 1: [1.5 * dx, 0.5 * dx, 0.5 * dx]}
        end_pos = {0: [1.8 * dx, 0.5 * dx, 0.5 * dx], 1: [1.2 * dx, 0.5 * dx, 0.5 * dx]}
        raw["model"]["operators"].append(
            {
                "law": continuum_field_exchange.LAW_ID,
                "overlap_mode": "volume_partitioned",
                "grid": {
                    "shape": [4, 1, 1],
                    "low_m": [0.0, 0.0, 0.0],
                    "spacing_m": [dx, dx, dx],
                    "boundaries": dict.fromkeys(
                        ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high"),
                        {"kind": "neumann"},
                    ),
                },
                "electrolyte": {
                    "counter_ion": "Cl",
                    "background_ionic_strength_mM": 150.0,
                    "max_liquid_junction_V": 1e-3,
                },
                "species": [
                    {
                        "id": "H",
                        "diffusivity_m2_per_s": 1.6e-9,
                        "initial": {"form": "uniform", "concentration_mM": bath_c["H"]},
                        "catalogue": None,
                        "evidence": None,
                    },
                    {
                        "id": "B",
                        "diffusivity_m2_per_s": 1e-10,
                        "initial": {"form": "uniform", "concentration_mM": bath_c["B"]},
                        "catalogue": None,
                        "evidence": None,
                    },
                    {
                        "id": "Sugar",
                        "diffusivity_m2_per_s": 5e-10,
                        "initial": {"form": "uniform", "concentration_mM": bath_c["Sugar"]},
                        "catalogue": None,
                        "evidence": None,
                    },
                    {
                        "id": "O2",
                        "diffusivity_m2_per_s": 1e-9,
                        "initial": {"form": "uniform", "concentration_mM": bath_c["O2"]},
                        "catalogue": None,
                        "evidence": None,
                    },
                    {
                        "id": "Water",
                        "diffusivity_m2_per_s": 2e-9,
                        "initial": {"form": "uniform", "concentration_mM": bath_c["Water"]},
                        "catalogue": None,
                        "evidence": None,
                    },
                ],
                "ports": [
                    {
                        "id": f"p_{i}",
                        "outside_node": f"port_{i}",
                        "footprint": {"law": "nearest"},
                        "exchange_interval_steps": 2,
                        "initial_position_m": positions[i],
                    }
                    for i in order
                ],
            }
        )
        raw["experiment"]["continuum_field_trajectories"] = {
            f"p_{i}": [
                {"time": 0.0, "position_m": positions[i]},
                {"time": end, "position_m": end_pos[i]},
            ]
            for i in order
        }
    return raw


def test_fr89_full_bioenergetic_composition_worlds_a_b_c(tmp_path):
    """FR-89 Tier-3 end-to-end multi-physics composition verification (D224 landing note: 4
    compiled bioenergetic composite worlds — World A + offline X2, World B Phase 2a 2-cell
    overlap, World C LiveMotorSession X2-off, and World D FR-84 Phase 2b buffered/charged
    exterior continuum + FR-89 combined witness; placed in Tier 3 test_proton_buffer_kind.py to
    stay clear of Tier 2's 90 s cap):
    - World A: all 4 FR-82/FR-86 membrane cycles + coupled 2-shaft rotors + monoprotic
      cells.binding.rapid_binding@1 + FR-89 passive saturable network + FR-83 buffered held-bath
      pH jump, plus FR-68 audit_spec and separate offline X2 energy check;
    - World B: FR-84 Phase 2a 2-cell overlapping continuum field + full bioenergetic + rotors +
      FR-89 passive saturable network, verifying closed ledgers and 0-ULP cell-permutation parity;
    - World C: LiveMotorSession (strictly X2-off, Adviser Amendment 5) over World A verifying
      compile_count == 1, row_checks_compile_count == 1, split-checkpoint save/load 0-ULP parity,
      and export_replay_spec() offline 0-ULP parity;
    - World D: FR-84 Phase 2b buffered & charged 3D exterior continuum (uniform phi_o == 0,
      two-plate capacitance, electrolyte, facilitated monoprotic cells.binding.rapid_binding@1)
      coupled to 2 overlapping cells running FR-89 intracellular metabolism, all 4 FR-82/FR-86
      electrogenic membrane cycles, and coupled cells.cycle.ion_rotary_serial@1 rotors, verifying
      reaction-on-port refusal, row_checks='device' bitwise parity, full material/charge/energy/
      work/heat closure, and 0-ULP split-checkpoint save/load restart."""
    from cells.execution.live_session import LiveMotorSession
    from cells.execution.windows import WindowPolicy, run_windowed
    from cells.registry import thermodynamic_consistency as tc

    # ---- World A: Full Bioenergetic + Coupled Rotors + FR-89 + FR-83 Buffered Bath Switch ----
    raw_a = _fr89_bioenergetic_world(with_bath_schedule=True, dt=5e-4, end=2e-3)
    spec_a = parse_spec(raw_a)
    audit_a = tc.audit_spec(spec_a)
    assert audit_a["ok"] and audit_a["joint_feasible"]
    res_a = run(spec_a)
    h_a = res_a.history
    assert float(np.max(np.abs(h_a.reaction_work_pJ))) == 0.0
    assert float(h_a.reaction_dissipated_energy_pJ[-1, 0]) > 0.0
    assert np.all(np.asarray(h_a.reaction_route_heat_pJ[-1]) > 0.0)
    assert (
        abs(
            float(np.sum(h_a.reaction_route_heat_pJ[-1]))
            - float(h_a.reaction_dissipated_energy_pJ[-1, 0])
        )
        <= 1e-14
    )
    assert np.all(np.asarray(res_a.observations.reaction_dissipation_rate_pJ_per_s) >= 0.0)

    # Separate offline X2 energy check on World A (Adviser Amendment 5):
    raw_a_x2 = copy.deepcopy(raw_a)
    raw_a_x2["execution"]["energy_check"] = dict(
        check="cells.execution.step_doubled_energy@1",
        integration_error_cap=2e-3,
    )
    res_a_x2 = run(parse_spec(raw_a_x2))
    ec_a = res_a_x2.final.energy_check
    assert ec_a is not None and ec_a.max_integration_error <= 2e-3

    # ---- World B: FR-84 Phase 2a 2-Cell Overlapping Continuum Field + FR-89 + Rotors ----
    raw_b = _fr89_bioenergetic_world(with_continuum_phase2a=True, dt=5e-4, end=2e-3)
    spec_b = parse_spec(raw_b)
    res_b = run(spec_b)
    h_b = res_b.history
    assert float(np.max(np.abs(h_b.reaction_work_pJ))) == 0.0
    assert np.all(np.asarray(h_b.reaction_dissipated_energy_pJ[-1]) > 0.0)
    # 2 reactions x 2 cells = 4 routes (reaction-major: [r0:c0, r0:c1, r1:c0, r1:c1]).
    r_heat_b = np.asarray(h_b.reaction_route_heat_pJ[-1])
    assert abs((r_heat_b[0] + r_heat_b[2]) - float(h_b.reaction_dissipated_energy_pJ[-1, 0])) <= 1e-14
    assert abs((r_heat_b[1] + r_heat_b[3]) - float(h_b.reaction_dissipated_energy_pJ[-1, 1])) <= 1e-14
    # 0-ULP cell-permutation invariance on World B:
    spec_b_swap = parse_spec(
        _fr89_bioenergetic_world(with_continuum_phase2a=True, swap_cells=True, dt=5e-4, end=2e-3)
    )
    res_b_swap = run(spec_b_swap)
    np.testing.assert_array_equal(
        np.asarray(res_b.final.state.reaction_dissipated_energy_pJ),
        np.asarray(res_b_swap.final.state.reaction_dissipated_energy_pJ)[::-1],
    )

    # ---- World C: LiveMotorSession (strictly X2-off!) over World A ----
    raw_c = _fr89_bioenergetic_world(with_bath_schedule=True, dt=5e-4, end=4e-3)
    spec_c = parse_spec(raw_c)
    policy = WindowPolicy(window_steps=4, row_checks="device")
    r_rev = [[0.055, 0.008], [0.008, 0.052]]
    with LiveMotorSession(spec_c, policy=policy) as session:
        session.advance_to(2e-3, observe="end")
        session.set_rotor_controls(directions={"rot_a_0": -1}, coupling_resistance=r_rev)
        ckpt_dir = session.save_snapshot(tmp_path / "fr89_world_c_ckpt")
        seg_end = session.advance_to(4e-3, observe="end")
        st_end = seg_end.checkpoint.state
        assert session.compile_count == 1
        assert session.row_checks_compile_count == 1
        assert session.row_checks_report["host_decided"]["failed"] == 0
        replay_spec = session.export_replay_spec()

    # Split-checkpoint reload 0-ULP bitwise parity:
    with LiveMotorSession.load_snapshot(ckpt_dir, policy=policy) as resumed:
        res_seg = resumed.advance_to(4e-3, observe="end")
        for a, b in zip(st_end, res_seg.checkpoint.state, strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

    # Offline export_replay_spec() 0-ULP bitwise parity:
    off_res = run_windowed(replay_spec, policy=policy)
    for a, b in zip(st_end, off_res.final.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

    # ---- World D: FR-84 Phase 2b (Buffered & Charged Exterior Continuum) + FR-89 Combined ----
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import species_reactions as sr
    from cells.records.io import load_snapshot, write_snapshot
    from tests.window_row_check_fixtures import assert_same_windows, windows

    raw_d = _fr89_bioenergetic_world(with_continuum_phase2b=True, dt=5e-4, end=2e-3)
    # Fail-closed check: reaction routes directly on buffered continuum ports stay strictly refused.
    raw_d_port_rxn = copy.deepcopy(raw_d)
    for op_entry in raw_d_port_rxn["model"]["operators"]:
        if op_entry["law"] == sr.LAW_ID:
            op_entry["reactions"][0]["sites"] = {"cells": ["cell_0"], "outside": ["port_0"]}
    with pytest.raises(ConfigError):
        parse_spec(raw_d_port_rxn)

    spec_d = parse_spec(raw_d)
    assert cfe.uses_buffered_staging(spec_d.model)
    assert sr.uses_extended_passive_kinetics(spec_d.model)
    model_d = get_model(spec_d.model)
    n_checks_d = len(model_d.inner.LEDGERS) + sum(len(op.LEDGERS) for op in model_d.operators)
    assert n_checks_d <= 31

    dev_d = windows(spec_d, 2, "device")
    host_d = windows(spec_d, 2, "host")
    assert any(w.row_checks.decided_by == "device" for w in dev_d)
    assert_same_windows(host_d, dev_d)

    _, p_d = model_d.initial_values(spec_d)
    z_d = np.asarray(p_d.valence).reshape(-1, 1)
    cap_d = np.asarray(p_d.membrane_capacitance)
    for w in dev_d:
        assert np.all(np.asarray(w.observations.reaction_dissipation_rate_pJ_per_s) >= 0.0)
        vm_by_t = {
            round(float(t), 10): v
            for t, v in zip(
                w.observations.times, np.asarray(w.observations.membrane_voltage_V), strict=True
            )
        }
        for k in range(len(w.times)):
            row = model_d.STATE_TYPE(*(np.asarray(v)[k] for v in w.history))
            bal = model_d.balances(row, p_d)
            assert abs(float(bal["energy"])) < 1e-5
            assert abs(float(bal["field_grid_energy"])) < 1e-9
            assert float(np.max(np.abs(bal["field_debit_sync"]))) <= 1e-14
            # 1 ULP of 55,000 fmol Water on a continuum voxel/port is 2^-37 ≈ 7.28e-12 fmol.
            assert float(np.max(np.abs(bal["field_material"]))) <= 1e-11
            assert float(np.max(np.abs(bal["local"]))) <= 1e-14
            assert float(np.max(np.abs(bal["outside"]))) <= 1e-11
            assert float(np.max(np.abs(bal["global_charge"]))) <= 1e-26
            assert float(np.max(np.abs(row.reaction_work_pJ))) == 0.0
            assert float(np.max(np.abs(row.electrode_charge_transferred_C))) == 0.0
            assert float(np.max(np.abs(row.electrode_work_pJ))) == 0.0
            qc = np.asarray(p_d.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
                z_d * np.asarray(row.amount_increment), axis=0
            )
            qo = np.asarray(p_d.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
                z_d * np.asarray(row.extracellular_amount_increment), axis=0
            )
            assert float(np.max(np.abs(qc + qo))) <= 1e-24
            tk = round(float(w.times[k]), 10)
            if tk in vm_by_t:
                assert float(np.max(np.abs(qo + cap_d * vm_by_t[tk]))) <= 1e-24

    f_d = dev_d[-1].final.state
    f_row = model_d.STATE_TYPE(*(np.asarray(v) for v in f_d))
    bal_f = model_d.balances(f_row, p_d)
    cfe_op_d = next(o for o in model_d.operators if o.LAW_ID == cfe.LAW_ID)
    _, _, e_mag_f = cfe_op_d.own_magnitudes(f_row, p_d, xp=np)
    assert abs(float(bal_f["field_grid_energy"])) <= 1e-14 * max(float(e_mag_f), 1.0)
    assert np.all(np.asarray(f_d.reaction_dissipated_energy_pJ) > 0.0)
    r_heat_d = np.asarray(f_d.reaction_route_heat_pJ)
    assert np.all(r_heat_d > 0.0)
    assert abs((r_heat_d[0] + r_heat_d[2]) - float(f_d.reaction_dissipated_energy_pJ[0])) <= 1e-14
    assert abs((r_heat_d[1] + r_heat_d[3]) - float(f_d.reaction_dissipated_energy_pJ[1])) <= 1e-14

    # Clean split-checkpoint save/load restart 0-ULP bitwise parity on World D:
    ckpt_d_dir = write_snapshot(tmp_path / "fr89_world_d_phase2b_ckpt", spec_d, dev_d[0].final)
    snap_d = load_snapshot(ckpt_d_dir)
    rest_d = windows(spec_d, 2, "device", snap_d.checkpoint)
    for a, b in zip(f_d, rest_d[-1].final.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
