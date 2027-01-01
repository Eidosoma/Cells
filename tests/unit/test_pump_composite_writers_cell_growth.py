"""Tier-2 regressions for cells.operator.cell_growth@1 declarations, inactive-cell masking,
spherocylinder drag, expanding-capacitor Reference 1, and buffered-dilution Reference 2 + plants.

Split out of tests/unit/test_pump_composite_writers.py.
"""

from typing import NamedTuple

import jax
import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import ConfigError, parse_spec
from cells.registry.models import get_model
from tests.unit.test_pump_composite_writers import (
    _cg_grounded_phase2b_world,
    _cg_host_rollout,
)
from validation.tissue import pump_water_fixtures as wfx


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


def test_cell_growth_declarations_inactive_mask_and_spherocylinder_drag():
    """FR-65 Phase A1 unit guards: round-trip parse/to_dict, negative/invalid refusals,
    inactive-cell masking (~view.active), and closed-form spherocylinder Stokes resistance."""
    import math

    import numpy as np

    from cells.execution.live_session import (
        spherocylinder_body_resistance_si,
        spherocylinder_grand_resistance,
    )
    from cells.operators import cell_growth as cg_op

    # 1. Round-trip for rod, sphere, explicit (Mode 1 & Mode 2).
    r_rod = 0.5e-6
    v0_rod = float(((5.0 / 12.0) * math.pi * (r_rod**3) * 1e15) * 4.0)  # L > 2R
    for coupling, kwargs in (
        ("rod_constant_radius", dict(v_cell=v0_rod, radius_m=r_rod, volume_rate=1e-4)),
        (
            "isotropic_sphere",
            dict(v_cell=2e-3, volume_rate=1e-4, capacitance_accounting="electromechanical_work"),
        ),
        ("explicit", dict(v_cell=2e-3, volume_rate=1e-4, area_rate=1e-12)),
    ):
        raw = _cg_grounded_phase2b_world(area_coupling=coupling, with_continuum=False, **kwargs)
        spec = parse_spec(raw)
        spec2 = parse_spec(spec.to_dict())
        assert spec2.to_dict() == spec.to_dict()

    # 2. Refusals: negative rates, explicit area rate on rod, L_0 < 2R.
    with pytest.raises(ConfigError, match="negative growth volume_rate_pL_per_s"):
        parse_spec(_cg_grounded_phase2b_world(with_continuum=False, volume_rate=-1e-4))
    with pytest.raises(ConfigError, match="negative growth area_rate_m2_per_s"):
        parse_spec(_cg_grounded_phase2b_world(with_continuum=False, area_rate=-1e-12))
    raw_bad_ar = _cg_grounded_phase2b_world(
        area_coupling="rod_constant_radius",
        v_cell=v0_rod,
        radius_m=r_rod,
        volume_rate=1e-4,
        with_continuum=False,
    )
    raw_bad_ar["experiment"][cg_op.CONTROLS_KEY][0]["schedule"][0]["area_rate_m2_per_s"] = 1e-12
    with pytest.raises(ConfigError, match="area_rate_m2_per_s > 0"):
        parse_spec(raw_bad_ar)
    with pytest.raises(ConfigError, match="initial_length_m"):
        parse_spec(
            _cg_grounded_phase2b_world(
                area_coupling="rod_constant_radius",
                v_cell=v0_rod,
                radius_m=r_rod,
                initial_length_m=1.5 * r_rod,
                with_continuum=False,
            )
        )

    # 3. Inactive cell masking (~view.active) zeros every growth increment.
    spec = parse_spec(
        _cg_grounded_phase2b_world(
            area_coupling="rod_constant_radius",
            v_cell=v0_rod,
            radius_m=r_rod,
            volume_rate=0.5,
            with_continuum=False,
        )
    )
    model = get_model(spec.model)
    state0, p0 = model.initial_values(spec)
    ctrl = cs.control_values(spec, [0.0])
    ctrl0 = type(ctrl)(*(np.asarray(v)[0] for v in ctrl))
    view_inactive = model.view(p0, state0, xp=np)._replace(active=np.zeros_like(p0.active))
    growth_op = model.operators[1]
    state1, ok1 = growth_op.half_step(state0, 0.001, ctrl0, p0, xp=np, view=view_inactive)
    assert bool(ok1)
    assert float(state1.growth_volume_increment_pL[0]) == 0.0
    assert float(state1.membrane_area_increment_m2[0]) == 0.0
    assert float(state1.membrane_capacitance_increment_F[0]) == 0.0
    assert float(state1.growth_volume_work_pJ[0]) == 0.0
    assert float(state1.growth_cap_dissipated_energy_pJ[0]) == 0.0

    # 4. Spherocylinder closed-form Stokes resistance & GrandResistanceCoupling helper (§2.5, Tirado
    # p=L/(2R)).
    eta = 1.0e-3
    R = 0.5e-6
    L1, L_mid, L2 = 2.0e-6, 3.0e-6, 4.0e-6
    rbb1 = spherocylinder_body_resistance_si(L1, R, eta)
    rbb_mid = spherocylinder_body_resistance_si(L_mid, R, eta)
    rbb2 = spherocylinder_body_resistance_si(L2, R, eta)
    # Independent 50-digit Decimal precomputed Tirado & Garcia de la Torre (1979/1980) references
    # (no tautological formula repetition):
    # p = 3.0 (L = 3 um, R = 0.5 um, eta = 1e-3 Pa*s):
    ref_p3 = np.array(
        [
            1.8615302405973775e-08,
            1.8615302405973775e-08,
            1.5662266288597820e-08,
            3.8378493055577319e-20,
            3.8378493055577319e-20,
            9.4247779607693804e-21,
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(np.diag(rbb_mid), ref_p3, rtol=1e-12, atol=0.0)
    # p = 2.0 (L1 = 2 um) and p = 4.0 (L2 = 4 um) + strict monotonicity with length:
    ref_p2 = np.array(
        [
            1.4934210787824842e-08,
            1.4934210787824842e-08,
            1.3327402895506122e-08,
            1.7557644162837683e-20,
            1.7557644162837683e-20,
            6.2831853071795867e-21,
        ],
        dtype=np.float64,
    )
    ref_p4 = np.array(
        [
            2.1987372205695248e-08,
            2.1987372205695248e-08,
            1.7749338405254024e-08,
            7.0516917077121639e-20,
            7.0516917077121639e-20,
            1.2566370614359173e-20,
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(np.diag(rbb1), ref_p2, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(np.diag(rbb2), ref_p4, rtol=1e-12, atol=0.0)
    assert np.all(np.diag(rbb2) > np.diag(rbb1))  # strictly monotonic with length
    assert np.all(
        np.diag(spherocylinder_body_resistance_si(30.0 * 2.0 * R, R, eta)) > np.diag(rbb2)
    )

    # Exact Stokes sphere isotropy at L = 2*R (p = 1) invariant under rotated body_axis.
    g_sph_trans = 6.0 * math.pi * eta * R
    g_sph_rot = 8.0 * math.pi * eta * (R**3)
    ref_sph = np.diag([g_sph_trans, g_sph_trans, g_sph_trans, g_sph_rot, g_sph_rot, g_sph_rot])
    for ax in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (1.0, 2.0, -3.0)):
        rbb_sph = spherocylinder_body_resistance_si(2.0 * R, R, eta, body_axis=ax)
        np.testing.assert_allclose(np.diag(rbb_sph), np.diag(ref_sph), rtol=1e-14, atol=0.0)
        assert float(np.max(np.abs(rbb_sph - np.diag(np.diag(rbb_sph))))) == 0.0

    # Refusal of L < 2R and unsupported aspect ratios p = 1.5 and p = 35.0.
    with pytest.raises(ConfigError, match="length_m"):
        spherocylinder_body_resistance_si(1.5 * R, R, eta)
    for bad_p in (1.5, 35.0):
        with pytest.raises(ConfigError, match=r"\[2, 30\]"):
            spherocylinder_body_resistance_si(bad_p * 2.0 * R, R, eta)

    # GrandResistanceCoupling Schur complement & mobility check (single mapping & sequence forms).
    r_bw = np.array([[0.0], [0.0], [-1.5e-15], [0.0], [0.0], [2.5e-21]])
    r_ww = np.array([[4.0e-21]])
    c1 = spherocylinder_grand_resistance(
        L1, R, eta, {"rotor_ids": ("r0",), "R_BW": r_bw, "R_WW": r_ww}
    )
    c1_seq = spherocylinder_grand_resistance(
        L1, R, eta, [{"rotor_id": "r0", "R_BW": r_bw[:, 0], "R_WW": 4.0e-21}]
    )
    assert np.array_equal(
        c1.effective_shaft_resistance_pN_nm_s_per_rad(),
        c1_seq.effective_shaft_resistance_pN_nm_s_per_rad(),
    )
    c2 = spherocylinder_grand_resistance(
        L2, R, eta, {"rotor_ids": ("r0",), "R_BW": r_bw, "R_WW": r_ww}
    )
    r_eff1_ref = 2.8364565151729368
    mv_z1_ref = 1.1255006033514499e-07
    mo_z1_ref = -3.9788735772973832e-01
    np.testing.assert_allclose(
        float(c1.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0]),
        r_eff1_ref,
        rtol=1e-12,
        atol=0.0,
    )
    # Longer rod -> larger R_eff (stiffer shaft load) and smaller forward mobility M_v[2, 0].
    assert float(c2.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0]) > float(
        c1.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0]
    )
    mv1, mo1 = c1.propulsion_mobility()
    mv2, _ = c2.propulsion_mobility()
    np.testing.assert_allclose(float(mv1[2, 0]), mv_z1_ref, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(float(mo1[2, 0]), mo_z1_ref, rtol=1e-12, atol=0.0)
    assert float(mv2[2, 0]) < float(mv1[2, 0])
    # Sequence-form R_BW rejects non-numeric entries and 2D arrays with ConfigError (not
    # ValueError).
    for bad_bw in (["a", "b", "c", "d", "e", "f"], np.zeros((3, 2))):
        with pytest.raises(ConfigError, match="R_BW"):
            spherocylinder_grand_resistance(
                L1, R, eta, [{"rotor_id": "r0", "R_BW": bad_bw, "R_WW": 4.0e-21}]
            )

    # 5. Blocker 1 + Polish #1 runtime sanitization under warnings.simplefilter('error'):
    # negative/NaN/±Inf rates, step size, state volume, and C+dC < 0 on dense Cholesky return
    # ok=False
    # with 0 RuntimeWarnings and 0 LinAlgErrors; 0-patch explicit cell refuses runtime area_rate >
    # 0.
    import warnings

    raw_res_chk = _cg_grounded_phase2b_world(
        area_coupling="explicit", v_cell=2e-3, volume_rate=1e-4, area_rate=0.0, with_continuum=False
    )
    raw_res_chk["model"]["extracellular"][0]["reservoir"] = True
    raw_res_chk["model"]["extracellular"][0]["initial_charge_C"] = 0.0
    raw_res_chk["model"]["extracellular"][0]["fixed_charge_equivalent_fmol"] = 0.0
    raw_res_chk["model"]["closure"]["gauge_reference"] = None
    spec_res_chk = parse_spec(raw_res_chk)
    m_res = get_model(spec_res_chk.model)
    st_r0, p_r0 = m_res.initial_values(spec_res_chk)
    c_r = cs.control_values(spec_res_chk, [0.0])
    c_r0 = type(c_r)(*(np.asarray(v)[0] for v in c_r))
    gop_r = m_res.operators[1]
    v_r0 = m_res.view(p_r0, st_r0, xp=np)
    bad_rt_cases = [
        (1e-3, c_r0._replace(growth_volume_rate_pL_s=np.array([-1e6])), st_r0),
        (1e-3, c_r0._replace(growth_volume_rate_pL_s=np.array([-np.inf])), st_r0),
        (0.0, c_r0._replace(growth_volume_rate_pL_s=np.array([np.inf])), st_r0),
        (1e-3, c_r0._replace(growth_area_rate_m2_s=np.array([-1e-5])), st_r0),  # C + dC < 0!
        (float("inf"), c_r0, st_r0),
        (1e-3, c_r0, st_r0._replace(growth_volume_increment_pL=np.array([np.inf]))),
        (1e-3, c_r0, st_r0._replace(membrane_area_increment_m2=np.array([np.nan]))),
        (1e-3, c_r0, st_r0._replace(membrane_capacitance_increment_F=np.array([-1.0]))),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for h_bad, c_bad, s_bad in bad_rt_cases:
            _, ok_bad = gop_r.half_step(s_bad, h_bad, c_bad, p_r0, xp=np, view=v_r0)
            assert not bool(ok_bad)

    # 0-patch explicit cell refuses synthetic runtime growth_area_rate_m2_s > 0.
    raw_0p = _cg_grounded_phase2b_world(
        area_coupling="explicit", v_cell=2e-3, volume_rate=1e-4, area_rate=0.0, with_continuum=False
    )
    raw_0p["model"]["operators"][1]["cells"][0]["patches"] = []
    spec_0p = parse_spec(raw_0p)
    m_0p = get_model(spec_0p.model)
    st_0p, p_0p = m_0p.initial_values(spec_0p)
    c_0p = cs.control_values(spec_0p, [0.0])
    c_0p_bad = type(c_0p)(*(np.asarray(v)[0] for v in c_0p))._replace(
        growth_area_rate_m2_s=np.array([1e-12])
    )
    gop_0p = m_0p.operators[1]
    assert not bool(gop_0p.control_valid(c_0p_bad, p_0p, xp=np))
    _, ok_0p = gop_0p.half_step(
        st_0p, 1e-3, c_0p_bad, p_0p, xp=np, view=m_0p.view(p_0p, st_0p, xp=np)
    )
    assert not bool(ok_0p)

    # Blocker 2 unit regression: growth_area_rate_m2_s resolves to "m2/s" (not "s").
    from cells.records import run_view

    assert dict(run_view.SUFFIX_UNITS)["_m2_s"] == "m2/s"
    assert run_view._suffix_unit("growth_area_rate_m2_s") == "m2/s"

    # 6. Increment-grid compatibility for max_voxel_volume_fraction (total, increment, or absent).
    import jax.numpy as jnp

    class _MockFieldLayout(NamedTuple):
        field_voxel_volume_pL: object
        growth_port_cell_weights: object

    class _MockTotalFieldState(NamedTuple):
        field_amount_fmol: object
        field_anchored_voxels: object
        field_anchored_weights: object

    class _MockIncrementFieldState(NamedTuple):
        field_amount_increment_fmol: object
        field_anchored_voxels: object
        field_anchored_weights: object

    class _MockNoGridFieldState(NamedTuple):
        field_anchored_voxels: object
        field_anchored_weights: object

    p_f = _MockFieldLayout(np.asarray(0.125), np.array([[1.0]], dtype=np.float64))
    idx_f = np.array([[0, 1]], dtype=np.int64)
    w_f = np.array([[0.75, 0.25]], dtype=np.float64)
    vols_f = np.array([0.01], dtype=np.float64)
    act_f = np.array([True])
    st_tot = _MockTotalFieldState(np.zeros((1, 1, 1, 2), dtype=np.float64), idx_f, w_f)
    st_inc = _MockIncrementFieldState(np.zeros((1, 1, 1, 2), dtype=np.float64), idx_f, w_f)
    st_none = _MockNoGridFieldState(idx_f, w_f)
    phi_ref = 0.01 * 0.75 / 0.125
    for xp_mod in (np, jnp):
        fn_phi = (
            cg_op.max_voxel_volume_fraction
            if xp_mod is np
            else jax.jit(cg_op.max_voxel_volume_fraction, static_argnames=("xp",))
        )
        pm, vm, am = jax.tree.map(xp_mod.asarray, (p_f, vols_f, act_f))
        phi_tot = float(fn_phi(jax.tree.map(xp_mod.asarray, st_tot), vm, am, pm, xp=xp_mod))
        phi_inc = float(fn_phi(jax.tree.map(xp_mod.asarray, st_inc), vm, am, pm, xp=xp_mod))
        phi_none = float(fn_phi(jax.tree.map(xp_mod.asarray, st_none), vm, am, pm, xp=xp_mod))
        assert abs(phi_tot - phi_ref) < 1e-15
        assert abs(phi_inc - phi_ref) < 1e-15
        assert phi_none == 0.0

    # 7. LiveMotorSession Finding 3 (live growth IMEX explicit-rate stability bound + atomic
    # rollback)
    # and Finding 13 (off-grid growth event step_index reconstruction on
    # save_snapshot/load_snapshot).
    import os
    import tempfile
    from dataclasses import replace as dc_replace

    from cells.execution import grid as event_grid
    from cells.execution import schedule as exec_schedule
    from cells.execution.live_session import LiveMotorSession, _reconstruct_growth_history
    from cells.execution.state import initialise
    from cells.execution.windows import WindowPolicy
    from cells.kinds import transporter as tr_kind

    a0_rod = float(2.0 * math.pi * r_rod * 2.0e-6)
    c0_rod = 0.01 * a0_rod
    raw_f3 = _cg_grounded_phase2b_world(
        area_coupling="rod_constant_radius",
        v_cell=float((10.0 / 3.0) * math.pi * (r_rod**3) * 1e15),
        area_m2=a0_rod,
        cap_F=c0_rod,
        radius_m=r_rod,
        volume_rate=0.0,
        with_continuum=False,
        dt=1e-3,
        end_time=1e-3,
    )
    raw_f3["model"]["membranes"][0]["permeability_m_per_s"]["K"] = 1.2e-8
    raw_f3["model"][tr_kind.MODEL_KEY] = dict(
        populations=[],
        rotors=[
            dict(
                id="r0",
                host="m_0",
                count=1,
                drag=dict(value=1.0, per="rad_per_s"),
                external_source="agent_0",
            )
        ],
    )
    spec_f3 = parse_spec(raw_f3)
    host_policy = WindowPolicy(window_steps=16, row_checks="host")
    with LiveMotorSession(spec_f3, policy=host_policy) as sess_f3:
        with pytest.raises(
            ConfigError, match="IMEX step exceeds the explicit-rate stability bound"
        ):
            sess_f3.set_growth_rates({"cell_0": {"volume_rate_pL_per_s": 2.0}})
        assert sess_f3.current_growth_rates.volume_rates_pL_per_s["cell_0"] == 0.0
        assert len(sess_f3.growth_rate_history) == 1
        assert sess_f3.time == 0.0 and sess_f3.step_index == 0
        # Combined set_controls rolls back rotor drag AND growth atomically on stability refusal.
        with pytest.raises(
            ConfigError, match="IMEX step exceeds the explicit-rate stability bound"
        ):
            sess_f3.set_controls(
                drag={"r0": 2.5},
                growth_rates={"cell_0": {"volume_rate_pL_per_s": 2.0}},
            )
        assert sess_f3.current_controls.drag["r0"] == 1.0
        assert sess_f3.current_growth_rates.volume_rates_pL_per_s["cell_0"] == 0.0
        # Safe live growth rate passes both live session preflight and offline checked_grid.
        sess_f3.set_growth_rates({"cell_0": {"volume_rate_pL_per_s": 0.5}})
        sess_f3._segment_times(1e-3)
        event_grid.checked_grid(sess_f3.export_replay_spec(exact_grid=True))

    # Finding 13: off-grid growth rate change at t=0.3 ms (dt=1 ms) preserves step_index=1 on
    # reload.
    raw_f13 = _cg_grounded_phase2b_world(
        area_coupling="rod_constant_radius",
        v_cell=float((10.0 / 3.0) * math.pi * (r_rod**3) * 1e15),
        area_m2=a0_rod,
        cap_F=c0_rod,
        radius_m=r_rod,
        volume_rate=0.0,
        with_continuum=False,
        dt=1e-3,
        end_time=2e-3,
    )
    raw_f13["model"][tr_kind.MODEL_KEY] = dict(
        populations=[],
        rotors=[
            dict(
                id="r0",
                host="m_0",
                count=1,
                drag=dict(value=1.0, per="rad_per_s"),
                external_source="agent_0",
            )
        ],
    )
    raw_f13["experiment"][tr_kind.ROTOR_SCHEDULE_KEY] = [
        dict(rotor_id="r0", lock=[dict(time=0.0, locked=0), dict(time=0.3e-3, locked=0)])
    ]
    spec_f13 = parse_spec(raw_f13)
    ckpt_off = dc_replace(
        initialise(spec_f13),
        time=0.3e-3,
        step_index=1,
        event_index=exec_schedule.event_index(spec_f13, 0.3e-3),
    )
    with tempfile.TemporaryDirectory() as td:
        snap_dir = os.path.join(td, "offgrid_growth_snap")
        with LiveMotorSession(
            spec_f13, policy=host_policy, live_drag=False, checkpoint=ckpt_off
        ) as sess_f13:
            assert sess_f13.step_index == 1 and sess_f13.time == 0.3e-3
            sess_f13.set_growth_rates({"cell_0": {"volume_rate_pL_per_s": 1e-4}})
            assert sess_f13.growth_rate_history[-1].step_index == 1
            sess_f13.save_snapshot(snap_dir)
        with LiveMotorSession.load_snapshot(snap_dir, policy=host_policy) as rel_f13:
            assert rel_f13.step_index == 1
            assert rel_f13.time == 0.3e-3
            assert len(rel_f13.growth_rate_history) == 2
            assert rel_f13.growth_rate_history[0].step_index == 0
            assert rel_f13.growth_rate_history[1].step_index == 1
            assert rel_f13.growth_rate_history[1].time == 0.3e-3
            assert rel_f13.growth_rate_history[1].volume_rates_pL_per_s["cell_0"] == 1e-4
    # Multi-off-grid history reconstruction assigns exact EventGrid indices (0, 1, 2, 3).
    raw_f13["experiment"][cg_op.CONTROLS_KEY] = [
        dict(
            cell_id="cell_0",
            schedule=[
                dict(time=0.0, volume_rate_pL_per_s=0.0),
                dict(time=0.3e-3, volume_rate_pL_per_s=1e-4),
                dict(time=0.7e-3, volume_rate_pL_per_s=2e-4),
                dict(time=1.0e-3, volume_rate_pL_per_s=3e-4),
            ],
        )
    ]
    spec_multi = parse_spec(raw_f13)
    g_decl = next(d for d in spec_multi.model.operators if d.law == cg_op.LAW_ID)
    g_sched = next(s.data for s in spec_multi.experiment.operators if s.law == cg_op.LAW_ID)
    h_multi = _reconstruct_growth_history(g_decl, g_sched, 1.0e-3, event_grid.EventGrid(spec_multi))
    assert [(h.step_index, h.time) for h in h_multi] == [
        (0, 0.0),
        (1, 0.3e-3),
        (2, 0.7e-3),
        (3, 1.0e-3),
    ]


@pytest.mark.parametrize("mode", ["dissipated_heat", "electromechanical_work"])
def test_cell_growth_reference1_expanding_capacitor_grounded_finite_port(mode):
    """Design §4.3 Reference 1: expanding capacitor C_0 -> 2 C_0 on a grounded finite Phase 2b
    continuum port (reservoir=False, gauge_reference='port_0'), verifying exact V_m(T)=V_0/2,
    Q_c + Q_o == 0, H_cap or -W_cap == (1/4) C_0 V_0^2, 0 C electrode charge, and <1e-12 pJ
    closure."""
    import numpy as np

    from cells.models import pump_composite_adapter as adapter

    c0 = 1e-13
    a0 = 1e-11
    v0 = -0.060
    T = 0.008
    raw = _cg_grounded_phase2b_world(
        v_cell=2e-3,
        area_m2=a0,
        cap_F=c0,
        v_m0=v0,
        area_coupling="explicit",
        volume_rate=0.0,
        area_rate=a0 / T,  # doubles area & capacitance over [0, T]
        capacitance_accounting=mode,
        with_continuum=True,
        dt=2e-3,
        end_time=T,
    )
    spec = parse_spec(raw)
    st, p, _ = _cg_host_rollout(spec, observe=False)
    model = get_model(spec.model)
    view = model.view(p, st, xp=np)
    phi = adapter.node_potentials(st, view, xp=np)
    vm = float(adapter.patch_voltages(phi, view, xp=np)[0])
    assert abs(vm - 0.5 * v0) <= 1e-14 * abs(v0)

    # Exact two-plate charge conservation Q_c + Q_o == 0 and zero electrode charge booked.
    qc = float(p.initial_cell_charge_C[0])
    qo = float(p.initial_outside_charge_C[0])
    assert abs(qc + qo) <= 1e-25
    assert float(np.max(np.abs(st.electrode_charge_transferred_C))) == 0.0
    assert float(np.max(np.abs(st.growth_image_charge_C))) == 0.0

    # Exact capacitance energy change dU = -1/4 C_0 V_0^2 (in pJ = 1e12 J).
    du_ref_pJ = -0.25 * 1e12 * c0 * (v0**2)
    if mode == "dissipated_heat":
        h_cap = float(st.growth_cap_dissipated_energy_pJ[0])
        assert abs(h_cap - (-du_ref_pJ)) <= 1e-13 * abs(du_ref_pJ)
        assert float(st.growth_cap_work_pJ[0]) == 0.0
    else:
        w_cap = float(st.growth_cap_work_pJ[0])
        assert abs(w_cap - du_ref_pJ) <= 1e-13 * abs(du_ref_pJ)
        assert float(st.growth_cap_dissipated_energy_pJ[0]) == 0.0

    bal = model.balances(st, p)
    assert abs(float(bal["energy"])) <= 1e-12
    assert float(np.max(np.abs(bal["growth_volume"]))) <= 1e-15
    assert float(np.max(np.abs(bal["membrane_area_entity"]))) <= 1e-24
    assert float(np.max(np.abs(bal["membrane_capacitance_entity"]))) <= 1e-26


def test_cell_growth_reference2_buffered_dilution_vs_quad_decimal_and_plants(monkeypatch):
    """Design §4.3 Reference 2 (v1 2-buffer rod + general multi-ligand cells.binding.rapid_binding@1
    sphere vs independent scipy.integrate.quad and 80-digit Decimal) + Planted Failures 3, 5, 6 +
    D148."""
    import decimal
    import math

    import numpy as np
    from scipy.integrate import quad
    from scipy.optimize import brentq

    from cells.execution.errors import NumericalError
    from cells.laws.electrochemistry import R as R_GAS
    from cells.operators import cell_growth as cg_op

    # --- Reference 2a: Monoprotic v1 (2 buffers K1, K2) + rod_constant_radius growing V_0 -> 2 V_0
    r_rod = 0.5e-6
    v0_rod = float((10.0 / 3.0) * math.pi * (r_rod**3) * 1e15)  # exact L_0 = 2.0 um spherocylinder
    T = 0.008
    raw_v1 = _cg_grounded_phase2b_world(
        v_cell=v0_rod,
        area_m2=2.0 * math.pi * r_rod * (2.0e-6),
        cap_F=0.01 * 2.0 * math.pi * r_rod * (2.0e-6),
        v_m0=-0.060,
        area_coupling="rod_constant_radius",
        radius_m=r_rod,
        volume_rate=v0_rod / T,
        buffered_v1=True,
        with_continuum=False,
        dt=4e-3,
        end_time=T,
    )
    spec_v1 = parse_spec(raw_v1)
    st_v1, p_v1, obs_end = _cg_host_rollout(spec_v1)
    model_v1 = get_model(spec_v1.model)

    # Independent scipy.optimize.brentq + scipy.integrate.quad envelope-theorem reference.
    temp_K = 310.15
    c0_mM = 1000.0
    k1, k2 = c0_mM * 10.0 ** (-6.8), c0_mM * 10.0 ** (-7.4)
    n_k = float(p_v1.amount_reference[0, 0])
    n_cl = float(p_v1.amount_reference[1, 0])
    n_h = float(p_v1.amount_reference[2, 0])
    n_b1 = float(p_v1.amount_reference[3, 0])
    n_b2 = float(p_v1.amount_reference[4, 0])

    def free_h(vol):
        ht, b1c, b2c = n_h / vol, n_b1 / vol, n_b2 / vol
        return brentq(
            lambda h: h + b1c * h / (h + k1) + b2c * h / (h + k2) - ht,
            1e-18,
            ht,
            xtol=1e-20,
            rtol=1e-14,
        )

    def integrand(vol):
        h = free_h(vol)
        return -1e-3 * R_GAS * temp_K * ((n_k + n_cl + n_b1 + n_b2) / vol + h)

    w_quad, _ = quad(integrand, v0_rod, 2.0 * v0_rod, epsabs=1e-18, epsrel=1e-13)

    # Independent 80-digit Decimal exact dual free-energy difference & pH root.
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        D = decimal.Decimal
        dR, dT = D(repr(R_GAS)), D(repr(temp_K))
        dRT = D("1e-3") * dR * dT
        d_k1 = D(1000) * (D(10) ** D("-6.8"))
        d_k2 = D(1000) * (D(10) ** D("-7.4"))
        d_nh, d_nb1, d_nb2 = D(repr(n_h)), D(repr(n_b1)), D(repr(n_b2))
        d_nu = D(repr(n_k)) + D(repr(n_cl))

        def dec_free_h(dv_str):
            dv = D(dv_str)
            ht, b1c, b2c = d_nh / dv, d_nb1 / dv, d_nb2 / dv
            h = D("1e-4")
            for _ in range(80):
                f = h + b1c * h / (h + d_k1) + b2c * h / (h + d_k2) - ht
                df = D(1) + b1c * d_k1 / ((h + d_k1) ** 2) + b2c * d_k2 / ((h + d_k2) ** 2)
                step = f / df
                h -= step
                if abs(step) <= D("1e-72") * abs(h):
                    break
            return h

        def dec_feq(dv_str):
            dv = D(dv_str)
            h = dec_free_h(dv_str)
            ln = decimal.Decimal.ln
            return dRT * (
                d_nu * (ln(D(1) / dv) - D(1))
                + d_nh * ln(h)
                - dv * h
                + d_nb1 * (ln(d_nb1 / dv) - D(1) - ln(D(1) + h / d_k1))
                + d_nb2 * (ln(d_nb2 / dv) - D(1) - ln(D(1) + h / d_k2))
            )

        w_dec = float(dec_feq(repr(2.0 * v0_rod)) - dec_feq(repr(v0_rod)))
        h_end_dec = dec_free_h(repr(2.0 * v0_rod))
        ph_end_dec = float(-(h_end_dec / D(1000)).log10())

    w_engine = float(st_v1.growth_volume_work_pJ[0])
    psi_bridge, _, ok_psi = cg_op.cell_volume_change_pJ(
        p_v1.amount_reference + st_v1.amount_increment,
        p_v1.volume,
        p_v1.volume + st_v1.growth_volume_increment_pL,
        p_v1,
        p_v1.active,
        xp=np,
    )
    assert bool(ok_psi[0])
    assert abs(w_engine - w_quad) <= 1e-12 * abs(w_quad)
    assert abs(w_engine - w_dec) <= 1e-12 * abs(w_dec)
    assert abs(float(psi_bridge[0]) - w_dec) <= 1e-12 * abs(w_dec)

    # Check final intracellular pH vs 80-digit Decimal root (< 1e-12 pH units).
    ph_engine = float(obs_end.pH[-1, 0])
    assert abs(ph_engine - ph_end_dec) < 1e-12

    # Check exact rod geometry coupling: dA = (2/R) dV_m3 and dL = dV_m3 / (pi R^2).
    dv_m3 = 1e-15 * v0_rod
    assert abs(float(st_v1.growth_inserted_area_m2[0]) - (2.0 / r_rod) * dv_m3) <= 1e-26
    assert (
        abs(float(obs_end.growth_cell_length_m[-1, 0]) - (2.0e-6 + dv_m3 / (math.pi * r_rod**2)))
        <= 1e-19
    )

    bal_v1 = model_v1.balances(st_v1, p_v1)
    assert abs(float(bal_v1["energy"])) < 1e-12

    # --- Planted Failure 3: zeroing Psi_cell volume-gauge bridge breaks composite energy ledger.
    def _zero_bridge(n_sc, v0_c, v1_c, p, active_c, *, xp):
        z = xp.zeros_like(v0_c)
        return z, z, xp.ones_like(active_c, dtype=bool)

    with monkeypatch.context() as mp:
        mp.setattr(cg_op, "cell_volume_change_pJ", _zero_bridge)
        bal_planted = model_v1.balances(st_v1, p_v1)
        assert abs(float(bal_planted["energy"])) > 0.5 * abs(w_dec)

    # --- Exact isotropic_sphere geometry coupling check (fast unbuffered sphere V_0 -> 2 V_0;
    # heavy general cells.binding.rapid_binding@1 ATP-H-Mg check runs in Tier-3
    # test_rotary_load_restart.py).
    v0_sph = 2e-3
    a0_sph = float((36.0 * math.pi) ** (1.0 / 3.0) * 1e-10 * (v0_sph ** (2.0 / 3.0)))
    raw_sph = _cg_grounded_phase2b_world(
        v_cell=v0_sph,
        area_m2=a0_sph,
        cap_F=0.01 * a0_sph,
        v_m0=-0.050,
        area_coupling="isotropic_sphere",
        volume_rate=v0_sph / T,
        with_continuum=False,
        dt=4e-3,
        end_time=T,
    )
    spec_sph = parse_spec(raw_sph)
    st_sph, p_sph, _ = _cg_host_rollout(spec_sph, observe=False)
    model_sph = get_model(spec_sph.model)
    bal_sph = model_sph.balances(st_sph, p_sph)
    assert abs(float(bal_sph["energy"])) < 1e-12
    da_sph_ref = float(
        (36.0 * math.pi) ** (1.0 / 3.0)
        * 1e-10
        * ((2.0 * v0_sph) ** (2.0 / 3.0) - v0_sph ** (2.0 / 3.0))
    )
    assert abs(float(st_sph.growth_inserted_area_m2[0]) - da_sph_ref) <= 1e-14 * da_sph_ref

    # --- Planted Failure 5: truly floating capacitor component (offset_free == True) refused.
    raw_float = _cg_grounded_phase2b_world(with_continuum=False, with_gauge=False)
    with pytest.raises(ConfigError, match="floating|gauge|return path"):
        parse_spec(raw_float)

    # --- Planted Failure 6: dilute volume-fraction cap refusal (definition-time AND runtime).
    # (a) Definition-time: V_0 = 0.02 pL in V_vox = 0.125 pL -> phi_0 = 0.16 > 0.10 -> refused.
    raw_dense_init = _cg_grounded_phase2b_world(
        v_cell=0.02, spacing_m=5e-6, max_dilute=0.10, with_continuum=True
    )
    with pytest.raises(ConfigError, match="max_dilute_volume_fraction"):
        parse_spec(raw_dense_init)

    # (b) Runtime: V_0 = 0.01 pL (phi_0 = 0.08 < 0.10) growing to 0.02 pL (phi = 0.16 > 0.10)
    #     must fail closed cleanly with NumericalError.
    raw_dense_grow = _cg_grounded_phase2b_world(
        v_cell=0.01,
        spacing_m=5e-6,
        volume_rate=2.0,  # reaches 0.014 pL (phi = 0.112 > 0.10) within 2 ms
        max_dilute=0.10,
        with_continuum=True,
        dt=2e-3,
        end_time=0.002,
    )
    spec_dense_grow = parse_spec(raw_dense_grow)
    with pytest.raises(NumericalError):
        _cg_host_rollout(spec_dense_grow, observe=False)

    # --- D148 static absence check: non-growth composite carries zero growth_* fields.
    spec_nongrowth = parse_spec(cs.frozen_definition(wfx.with_water(wfx.heredity_cell("D"))))
    m_ng = get_model(spec_nongrowth.model)
    assert not any(f.startswith("growth_") for f in m_ng.STATE_TYPE._fields)
    assert not any(f.startswith("growth_") for f in m_ng.LAYOUT_TYPE._fields)
    assert not any(f.startswith("growth_") for f in m_ng.CONTROL_TYPE._fields)

    # --- Sub-ULP dilution-work telescoping & ledger closure (2^-54 pL/s over 32 s:
    #     2 x 16 s vs 32 x 1 s half-step grids, NumPy composite + compiled CPU JAX).
    import jax.numpy as jnp

    rate_sub = 2.0**-54
    raw_sub_coarse = _cg_grounded_phase2b_world(
        v_cell=1.0,
        area_m2=1e-11,
        cap_F=1e-13,
        v_m0=0.0,
        area_coupling="explicit",
        volume_rate=rate_sub,
        area_rate=0.0,
        with_continuum=False,
        capacitance_accounting="dissipated_heat",
        dt=32.0,
        end_time=32.0,
    )
    raw_sub_fine = _cg_grounded_phase2b_world(
        v_cell=1.0,
        area_m2=1e-11,
        cap_F=1e-13,
        v_m0=0.0,
        area_coupling="explicit",
        volume_rate=rate_sub,
        area_rate=0.0,
        with_continuum=False,
        capacitance_accounting="dissipated_heat",
        dt=2.0,
        end_time=32.0,
    )
    spec_sub_coarse = parse_spec(raw_sub_coarse)
    spec_sub_fine = parse_spec(raw_sub_fine)
    osm_sub = sum(raw_sub_coarse["model"]["cells"][0]["initial_amount_fmol"].values())
    temp_sub = raw_sub_coarse["model"]["temperature_K"]
    w_sub_ref = -1e-3 * R_GAS * temp_sub * osm_sub * math.log1p(2.0**-49)

    model_sub = get_model(spec_sub_coarse.model)
    st_np_c, p_np_c, _ = _cg_host_rollout(spec_sub_coarse, observe=False)
    st_np_f, p_np_f, _ = _cg_host_rollout(spec_sub_fine, observe=False)
    for st_np, p_np in ((st_np_c, p_np_c), (st_np_f, p_np_f)):
        assert float(st_np.growth_volume_increment_pL[0]) == 2.0**-49
        w_np = float(st_np.growth_volume_work_pJ[0])
        assert math.isclose(w_np, w_sub_ref, rel_tol=2e-12, abs_tol=0.0)
        assert abs(float(model_sub.balances(st_np, p_np)["energy"])) <= 1e-18
    assert float(st_np_c.growth_volume_work_pJ[0]) == float(st_np_f.growth_volume_work_pJ[0])

    # Compiled CPU JAX half-steps (one JIT compilation shared across 2 x 16 s and 32 x 1 s).
    st0_sub, p0_sub = model_sub.initial_values(spec_sub_coarse)
    op_sub = next(o for o in model_sub.splits if o.LAW_ID == cg_op.LAW_ID)
    ctrl_batch = cs.control_values(spec_sub_coarse, np.array([0.0]))
    ctrl0_sub = type(ctrl_batch)(*(np.asarray(v)[0] for v in ctrl_batch))
    st_j0, p_j0, ctrl_j0 = jax.tree.map(jnp.asarray, (st0_sub, p0_sub, ctrl0_sub))
    step_sub_j = jax.jit(lambda s, h: model_sub._half_step(op_sub, s, h, ctrl_j0, p_j0, xp=jnp))
    bal_sub_j = jax.jit(lambda s: model_sub.device_balances(s, p_j0)["energy"])
    jax_works = []
    for n_half, h_val in ((2, 16.0), (32, 1.0)):
        st_j = st_j0
        h_j = jnp.asarray(h_val, dtype=jnp.float64)
        for _ in range(n_half):
            st_j, ok_j = step_sub_j(st_j, h_j)
            assert bool(ok_j)
        assert float(st_j.growth_volume_increment_pL[0]) == 2.0**-49
        w_j = float(st_j.growth_volume_work_pJ[0])
        assert math.isclose(w_j, w_sub_ref, rel_tol=2e-12, abs_tol=0.0)
        assert abs(float(bal_sub_j(st_j))) <= 1e-18
        jax_works.append(w_j)
    assert jax_works[0] == jax_works[1] == float(st_np_f.growth_volume_work_pJ[0])

    # --- 1-ULP dilute voxel-cap parity across NumPy, runtime-p JAX, and constant-p JAX
    #     (both "total" and "increment" continuum storage; exact equality at 3/32 admitted,
    #     1-ULP overshoot nextafter(0.0032768, inf) / 0.032768 > 0.10 refused).
    h_cap = 2.0**-11
    dv_cap = 2.0**-21
    for mode_cap in ("total", "increment"):
        for spacing_cap, target_cap, lim_cap, exp_ok_cap in (
            (2.0**-18, 3e15 * 2.0**-59, 3 / 32, True),
            (3.2e-6, math.nextafter(0.0032768, math.inf), 0.1, False),
        ):
            v0_cap = target_cap - dv_cap
            raw_cap = _cg_grounded_phase2b_world(
                spacing_m=spacing_cap,
                v_cell=v0_cap,
                v_m0=0.0,
                volume_rate=dv_cap / h_cap,
                dt=2 * h_cap,
                end_time=8 * h_cap,
                max_dilute=lim_cap,
            )
            next(o["grid"] for o in raw_cap["model"]["operators"] if "grid" in o)[
                "storage_mode"
            ] = mode_cap
            spec_cap = parse_spec(raw_cap)
            model_cap = get_model(spec_cap.model)
            st_cap, p_cap = model_cap.initial_values(spec_cap)
            op_cap = next(o for o in model_cap.splits if o.LAW_ID == cg_op.LAW_ID)
            cb_cap = cs.control_values(spec_cap, np.array([0.0]))
            u_cap = type(cb_cap)(*(np.asarray(v)[0] for v in cb_cap))
            res_np_c, ok_np_c = model_cap._half_step(op_cap, st_cap, h_cap, u_cap, p_cap, xp=np)
            assert bool(ok_np_c) is exp_ok_cap
            assert bool(cg_op.own_valid(res_np_c, p_cap, xp=np))
            st_jc, p_jc, u_jc = jax.tree.map(jnp.asarray, (st_cap, p_cap, u_cap))
            step_rt = jax.jit(
                lambda s, p, u, h, _m=model_cap, _o=op_cap: _m._half_step(_o, s, h, u, p, xp=jnp)
            )
            step_ct = jax.jit(
                lambda s, _m=model_cap, _o=op_cap, _u=u_jc, _p=p_jc: _m._half_step(
                    _o, s, jnp.asarray(h_cap), _u, _p, xp=jnp
                )
            )
            for res_jc, ok_jc in (step_rt(st_jc, p_jc, u_jc, jnp.asarray(h_cap)), step_ct(st_jc)):
                assert bool(ok_jc) is exp_ok_cap, (mode_cap, lim_cap)
                assert bool(cg_op.own_valid(jax.tree.map(np.asarray, res_jc), p_cap, xp=np))
