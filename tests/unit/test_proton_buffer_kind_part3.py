"""Part 3 of B4 / rapid-buffer Tier-3 suite (sharded from test_proton_buffer_kind.py):
FR-83 scheduled buffered held-bath tests.
"""

import copy
import math

import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.execution.errors import NumericalError
from cells.execution.runner import run
from cells.kinds import proton_buffer
from cells.laws.electrochemistry import CHARGE_PER_FMOL
from cells.registry import kind_registry
from cells.registry.models import get_model
from tests import kind_fixtures
from tests.unit.test_proton_buffer_kind import (
    _held_bath_leak_world,
    _total_h_v1,
    _window_run,
    h_mM,
)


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
