"""Tier-2 regression for LiveMotorSession online moving-slot division, lineage tracking,
slot exhaustion, off-grid division rollback, and snapshot metadata validation.

Split out of tests/unit/test_pump_composite_writers.py (Test 16 Part 1).
"""

import json
import math
from dataclasses import replace as dc_replace

import jax
import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution import grid as event_grid
from cells.execution import runner
from cells.execution.live_session import (
    LiveMotorSession,
    PropulsionMobilityCoupling,
    spherocylinder_grand_resistance,
)
from cells.kinds import transporter
from cells.laws.electrochemistry import CHARGE_PER_FMOL
from cells.laws.electrochemistry import F as FARADAY_C
from cells.laws.electrochemistry import R as GAS_R
from cells.operators import cell_growth as cg_op
from cells.operators import continuum_field_exchange as cfe_op
from cells.records import relations as rel
from tests.unit.test_pump_composite_writers import (
    _cg_host_rollout,
    _msd_phase2b_world,
)


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


def _setup_live_division_worlds(monkeypatch):
    """Build the N_max=2 rod-geometry world and N_max=3 off-grid division world with pure-NumPy
    discrete rollout patched onto runner._discrete_rollout for fast host-only session tests."""

    # Pure-NumPy (xp=np) step driver for jit=False Tier-1 execution (mirrors _cg_host_rollout
    # with zero jax.disable_jit overhead; compiled XLA JAX rollout is verified in Reference 5).
    def _np_discrete_rollout(state0, steps, controls, parameters, _active, checked_step):
        model = checked_step.__self__
        p = type(parameters)(*(np.asarray(v) for v in parameters))
        st = type(state0)(*(np.asarray(v) for v in state0))
        steps_np = np.asarray(steps, dtype=np.float64)
        ctrl_np = type(controls)(*(np.asarray(v) for v in controls))
        idle = tuple(op for op in model.operators if op.statically_idle(p))
        active_ops = tuple(op for op in model.operators if op not in idle)
        splits = tuple(op for op in model.splits if op in active_ops)
        rows = []
        valids = []
        for k in range(len(steps_np)):
            dt_k = float(steps_np[k])
            ctrl_k = type(ctrl_np)(*(v[k] for v in ctrl_np))
            cur = st
            ok = True
            for op in model.events:
                if op in active_ops:
                    kw = model._inner_keyword(op)
                    if model._passes_view(op):
                        kw["view"] = model._view_for(op, p, xp=np)
                    cur, ok_e = op.event(cur, ctrl_k, p, xp=np, **kw)
                    ok = ok and bool(ok_e)
            h = 0.5 * dt_k
            for op in splits:
                cur, ok_h = model._half_step(op, cur, h, ctrl_k, p, xp=np)
                ok = ok and bool(ok_h) and bool(op.control_valid(ctrl_k, p, xp=np))
            moved, ok_in = model.inner.imex_step(
                model.inner.inner_state(cur),
                dt_k,
                model.control_view(ctrl_k, cur, p, xp=np),
                model.view(p, cur, xp=np),
                xp=np,
            )
            ok = ok and bool(ok_in)
            cur = cur._replace(**moved._asdict())
            for op in reversed(splits):
                cur, ok_h2 = model._half_step(op, cur, h, ctrl_k, p, xp=np)
                ok = ok and bool(ok_h2)
            ok = ok and bool(model._end_domain(cur, p, active_ops, xp=np))
            st = cur
            rows.append(st)
            valids.append(ok)
        history = type(state0)(
            *(np.stack([getattr(r, f) for r in rows], axis=0) for f in type(state0)._fields)
        )
        return st, history, np.asarray(valids, dtype=bool)

    monkeypatch.setattr(runner, "_discrete_rollout", _np_discrete_rollout)

    r_rod = 0.5e-6
    eta = 1.0e-3
    l0_m = 3.5e-6
    v0_pL = float(math.pi * (r_rod**2) * (l0_m - (2.0 / 3.0) * r_rod) * 1e15)
    a0_m2 = float(2.0 * math.pi * r_rod * l0_m)
    cap0_F = 0.01 * a0_m2
    dx = 6.0e-6

    def _rod_prop(rid: str, length_m: float):
        return spherocylinder_grand_resistance(
            length_m,
            r_rod,
            eta,
            {
                "rotor_ids": (rid,),
                "R_BW": np.array(
                    [[0.0], [0.0], [-2.0e-15], [0.0], [0.0], [2.0e-21]], dtype=np.float64
                ),
                "R_WW": np.array([[1.5e-21]], dtype=np.float64),
            },
        )

    # Single compact N_max=2 rod-geometry world covering every Phase B2 refusal, displacement,
    # propulsion, threshold, slots_exhausted, cells.relations@2, 0-ULP replay & snapshot path.
    # Place p_0 near x=0 wall and on the exact y=dx voxel boundary (with dormant p_1 on same spot)
    # so default 0.5*L_m diagonal displacement (1,1,0)/sqrt(2) tests:
    # - x-axis Neumann wall reflection across x=0,
    # - y-axis exact CoM preservation (0.45*y'_m + 0.55*y_d == y_m) & active-port disjointness!
    p0_init = [0.05 * dx, 1.0 * dx, 0.5 * dx]
    raw = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=v0_pL,
        area_m2=a0_m2,
        cap_F=cap0_F,
        v_m0=-0.060,
        spacing_m=dx,
        grid_shape=(2, 2, 1),
        buffered_v1=True,
        with_rotor=True,
        rotor_count=2,
        rotor_split_mode="integer",
        allow_nonmotile_daughter=False,
        mismatch_carriers=[{"species": "K", "weight": 0.5}, {"species": "Cl", "weight": 0.5}],
        volume_rate=0.45,
        port_positions=[p0_init, p0_init],
        events=[],
        k_exch=2,
        dt=1e-3,
        end_time=0.010,
    )
    v_dorm, a_dorm, c_dorm = 0.6 * v0_pL, 0.6 * a0_m2, 0.6 * cap0_F
    gr0 = _rod_prop("r_0", l0_m)
    r_eff0 = float(gr0.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0])
    scale_d = v_dorm / raw["model"]["cells"][1]["volume_pL"]
    raw["model"]["cells"][1]["volume_pL"] = v_dorm
    for s_k in raw["model"]["cells"][1]["initial_amount_fmol"]:
        raw["model"]["cells"][1]["initial_amount_fmol"][s_k] *= scale_d
    raw["model"]["cells"][1]["fixed_charge_equivalent_fmol"] *= scale_d
    raw["model"]["membranes"][1]["area_m2"] = a_dorm
    raw["model"]["membranes"][1]["capacitance_F"] = c_dorm
    for i in range(2):
        raw["model"][transporter.MODEL_KEY]["rotors"][i]["drag"]["value"] = r_eff0
    raw["model"][transporter.MODEL_KEY]["rotors"][1]["count"] = 1
    raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
        dict(
            rotor_id=f"r_{i}",
            direction=[dict(time=0.0, direction=1)],
            drag=[dict(time=0.0, drag=r_eff0)],
        )
        for i in range(2)
    ]
    # Unbuffered K/Cl/H keeps Tier-1 parse_spec ~15x faster (buffered
    # cells.kind.rapid_proton_buffer@1 is
    # verified compiled in Tier-3 Reference 5).
    raw["model"].pop("stage_reads", None)
    raw["model"]["species"] = [sp for sp in raw["model"]["species"] if sp["id"] in ("K", "Cl", "H")]
    val_u = {"K": 1, "Cl": -1, "H": 1}
    for c_d in raw["model"]["cells"]:
        for bk in ("B1", "B2"):
            c_d["initial_amount_fmol"].pop(bk, None)
        c_d["initial_amount_fmol"]["H"] = 1.0 * c_d["volume_pL"]
        c_d["fixed_charge_equivalent_fmol"] = (c_d["initial_charge_C"] / CHARGE_PER_FMOL) - sum(
            val_u[s] * c_d["initial_amount_fmol"][s] for s in val_u
        )
    for e_d in raw["model"]["extracellular"]:
        for bk in ("B1", "B2"):
            e_d["initial_amount_fmol"].pop(bk, None)
        e_d["initial_amount_fmol"]["H"] = 3.0 * e_d["volume_pL"]
        e_d["fixed_charge_equivalent_fmol"] = (e_d["initial_charge_C"] / CHARGE_PER_FMOL) - sum(
            val_u[s] * e_d["initial_amount_fmol"][s] for s in val_u
        )
    for m_d in raw["model"]["membranes"]:
        for bk in ("B1", "B2"):
            m_d["permeability_m_per_s"].pop(bk, None)
    for bk in ("B1", "B2"):
        raw["execution"]["material_balance_atol_fmol"].pop(bk, None)
    for op in raw["model"]["operators"]:
        if op["law"] == cg_op.LAW_ID:
            for c_decl in op["cells"]:
                c_decl["area_coupling"] = cg_op.AREA_COUPLING_ROD
                c_decl["radius_m"] = r_rod
        if op["law"] == cfe_op.LAW_ID:
            op["species"] = [
                dict(
                    id="H",
                    diffusivity_m2_per_s=1.6e-9,
                    initial=dict(form="uniform", concentration_mM=3.0),
                    catalogue=None,
                    evidence=None,
                )
            ]
    for gc in raw["experiment"][cg_op.CONTROLS_KEY]:
        for row in gc["schedule"]:
            row.pop("area_rate_m2_per_s", None)

    raw["experiment"]["observation_times"] = [0.0, 0.002, 0.004, 0.006, 0.008, 0.010]
    spec = parse_spec(raw)
    gr_dorm = _rod_prop("r_1", 2.2e-6)
    pm_dorm = PropulsionMobilityCoupling(
        rotor_ids=("r_1",),
        linear_m_per_rad=((0.0,), (0.0,), (1.0e-8,)),
        angular_per_rad=((0.0,), (0.0,), (0.0,)),
    )

    l_off = 5.0e-6
    v_off = float(math.pi * (r_rod**2) * (l_off - (2.0 / 3.0) * r_rod) * 1e15)
    a_off = float(2.0 * math.pi * r_rod * l_off)
    c_off = 0.01 * a_off
    raw_off = _msd_phase2b_world(
        n_slots=3,
        n_init=1,
        v_cell=v_off,
        area_m2=a_off,
        cap_F=c_off,
        v_m0=-0.060,
        buffered_v1=False,
        with_continuum=False,
        with_rotor=True,
        rotor_count=4,
        rotor_split_mode="integer",
        allow_nonmotile_daughter=False,
        mismatch_carriers=[{"species": "K", "weight": 0.5}, {"species": "Cl", "weight": 0.5}],
        volume_rate=0.0,
        events=[],
        dt=1e-3,
        end_time=4e-3,
    )
    for m_d in raw_off["model"]["membranes"]:
        m_d["permeability_m_per_s"]["K"] = 1.2e-8
        m_d["outside"] = "port_0"
    ext0 = dict(raw_off["model"]["extracellular"][0], reservoir=True)
    # Match K+ Nernst potential to v_m0 = -60 mV so high P_K stays at equilibrium while
    # asymmetric divisions have strictly positive split_work_pJ across Gen-1 and Gen-2.
    c_k_eq = 140.0 * math.exp(FARADAY_C * (-0.060) / (GAS_R * 310.15))
    ext0_amt = dict(ext0["initial_amount_fmol"])
    ext0_amt["K"] = c_k_eq * ext0["volume_pL"]
    ext0["initial_amount_fmol"] = ext0_amt
    ext0["fixed_charge_equivalent_fmol"] = (ext0["initial_charge_C"] / CHARGE_PER_FMOL) - (
        ext0_amt["K"] - ext0_amt["Cl"]
    )
    raw_off["model"]["extracellular"] = [ext0]
    raw_off["model"]["closure"].pop("gauge_references", None)
    raw_off["model"]["closure"]["gauge_reference"] = None
    raw_off["execution"]["extracellular_capacity"] = 1
    for tp in raw_off["model"][transporter.MODEL_KEY]["populations"]:
        tp["roles"] = {"ion": "K"}
    for tc in raw_off["experiment"]["transporter_controls"]:
        for row in tc["schedule"]:
            row["availability"] = 0.0
    for op in raw_off["model"]["operators"]:
        if op["law"] == cg_op.LAW_ID:
            for c_decl in op["cells"]:
                c_decl["area_coupling"] = cg_op.AREA_COUPLING_ROD
                c_decl["radius_m"] = r_rod
    for gc in raw_off["experiment"][cg_op.CONTROLS_KEY]:
        for row in gc["schedule"]:
            row.pop("area_rate_m2_per_s", None)
    raw_off["experiment"]["observation_times"] = [0.0, 1e-3, 2e-3, 3e-3, 4e-3]
    return raw, spec, raw_off, _rod_prop, gr0, gr_dorm, pm_dorm, p0_init, r_rod, eta, dx, v0_pL


def test_live_motor_session_moving_slot_division_online_lineage_and_exhaustion(
    monkeypatch, tmp_path
):
    """FR-65/FR-73 Phase B2 Part 1: LiveMotorSession detection, active/dormant tracking,
    fail-closed refusals, asymmetric daughter displacement & CoM preservation, auto_trigger
    slots_exhausted stop, cells.relations@2 export, 0-ULP offline replay, off-grid division
    atomic rollback, live_division_meta.json validation, and live_division=False tracking."""
    (
        raw,
        spec,
        raw_off,
        _rod_prop,
        gr0,
        gr_dorm,
        pm_dorm,
        p0_init,
        r_rod,
        eta,
        dx,
        v0_pL,
    ) = _setup_live_division_worlds(monkeypatch)
    # Finding 1 x Phase B2: invalid aspect ratio p=1.5 is refused, exact Stokes sphere p=1.0 works.
    with pytest.raises(ConfigError, match=r"\[2, 30\]"):
        _rod_prop("r_1", 1.5 * 2.0 * r_rod)
    gr_sphere = spherocylinder_grand_resistance(
        2.0 * r_rod,
        r_rod,
        eta,
        {
            "rotor_ids": ("r_1",),
            "R_BW": np.array([[0.0], [0.0], [-1.0e-15], [0.0], [0.0], [1.0e-21]], dtype=np.float64),
            "R_WW": np.array([[1.5e-21]], dtype=np.float64),
        },
    )
    np.testing.assert_allclose(
        np.diag(np.asarray(gr_sphere.matrix_si)[:6, :6]),
        [
            6.0 * math.pi * eta * r_rod,
            6.0 * math.pi * eta * r_rod,
            6.0 * math.pi * eta * r_rod,
            8.0 * math.pi * eta * (r_rod**3),
            8.0 * math.pi * eta * (r_rod**3),
            8.0 * math.pi * eta * (r_rod**3),
        ],
        rtol=1e-14,
        atol=0.0,
    )
    assert float(gr0.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0]) > float(
        gr_dorm.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0]
    )

    # Refusal: attaching GrandResistanceCoupling to dormant slot at __init__ (both coupling types
    # are also verified via set_propulsion_couplings below).
    with pytest.raises(ConfigError, match="live_session_dormant_propulsion_refused"):
        LiveMotorSession(spec, propulsion={"cell_0": gr0, "cell_1": gr_dorm})

    with LiveMotorSession(spec, propulsion={"cell_0": gr0}) as sess:
        assert sess.has_moving_slot_division is True
        assert sess.capabilities["division"] is True
        assert sess.status == "active"
        assert sess.active_cell_ids == ("cell_0",)
        assert sess.dormant_cell_ids == ("cell_1",)

        # Refusal: dormant slot via set_propulsion_couplings (both coupling types).
        with pytest.raises(ConfigError, match="live_session_dormant_propulsion_refused"):
            sess.set_propulsion_couplings({"cell_0": gr0, "cell_1": gr_dorm})
        with pytest.raises(ConfigError, match="live_session_dormant_propulsion_refused"):
            sess.set_propulsion_couplings({"cell_0": gr0, "cell_1": pm_dorm})
        assert list(sess.propulsion_couplings.keys()) == ["cell_0"]

        # Refusals: step_index == 0 and mid-exchange step 1 (k_exch == 2).
        with pytest.raises(ConfigError, match="step_index=0"):
            sess.divide_cell("cell_0")
        sess.advance_to(0.001, observe=None)
        with pytest.raises(ConfigError, match="live_session_mid_exchange_division"):
            sess.divide_cell("cell_0")

        # Advance to exchange boundary t = 0.002 (step 2).
        sess.advance_to(0.002, observe=None)
        snap_ctrl_before = sess.current_controls
        snap_pos_before = sess.current_port_positions

        # Refusals: dormant mother, asymmetric without mismatch_carriers, active-port disjoint_only
        # collision, and Schur-complement mismatch (strong exception guarantee).
        with pytest.raises(ConfigError, match="not currently active"):
            sess.divide_cell("cell_1")

        orig_div_decl = sess._division_decl
        try:
            sess._division_decl = dc_replace(orig_div_decl, mismatch_carriers=())
            with pytest.raises(ConfigError, match="mismatch_carriers"):
                sess.divide_cell("cell_0", volume_fraction=0.45, area_fraction=0.55)
        finally:
            sess._division_decl = orig_div_decl

        orig_host_layout = sess._host_layout
        orig_field_decl = sess._field_decl
        try:
            sess._host_layout = orig_host_layout._replace(field_enforce_disjoint=True)
            sess._field_decl = dc_replace(orig_field_decl, overlap_mode=cfe_op.OVERLAP_DISJOINT)
            with pytest.raises(ConfigError, match="live_session_overlapping_ports_disjoint_mode"):
                sess.divide_cell("cell_0", separation_m=0.0)
            # Active sample_field_at ignores dormant p_1 on same voxel (sigma_0 == 1.0).
            assert float(sess.sample_field_at().stage_volume_scale[0]) == 1.0
        finally:
            sess._host_layout = orig_host_layout
            sess._field_decl = orig_field_decl

        # Blocker 1: dilute volume cap pre-commit refusal + atomic rollback across
        # set_port_positions, set_controls, and divide_cell for both cell_growth and
        # standalone continuum_field_exchange caps.
        vox_center = (0.5 * dx, 0.5 * dx, 0.5 * dx)
        try:
            sess._host_layout = orig_host_layout._replace(
                growth_max_dilute_volume_fraction=np.asarray(0.005, dtype=np.float64),
            )
            with pytest.raises(ConfigError, match="live_session_dilute_volume_cap_exceeded"):
                sess.set_port_positions({"p_0": vox_center})
            with pytest.raises(ConfigError, match="live_session_dilute_volume_cap_exceeded"):
                sess.set_controls(directions={"r_0": -1}, port_positions={"p_0": vox_center})
            with pytest.raises(ConfigError, match="live_session_dilute_volume_cap_exceeded"):
                sess.divide_cell(
                    "cell_0",
                    volume_fraction=0.5,
                    separation_axis=(0.0, 1.0, 0.0),
                    separation_m=dx,
                    boundary_mode="strict",
                )
            sess._host_layout = orig_host_layout._replace(
                growth_max_dilute_volume_fraction=np.asarray(1.0, dtype=np.float64),
                field_max_dilute_volume_fraction=np.asarray([0.005], dtype=np.float64),
                field_port_cell_weights=orig_host_layout.growth_port_cell_weights,
            )
            with pytest.raises(ConfigError, match="live_session_dilute_volume_cap_exceeded"):
                sess.set_port_positions({"p_0": vox_center})
            with pytest.raises(ConfigError, match="live_session_dilute_volume_cap_exceeded"):
                sess.divide_cell(
                    "cell_0",
                    volume_fraction=0.5,
                    separation_axis=(0.0, 1.0, 0.0),
                    separation_m=dx,
                    boundary_mode="strict",
                )
        finally:
            sess._host_layout = orig_host_layout
        assert sess.current_controls == snap_ctrl_before
        assert sess.current_port_positions == snap_pos_before
        assert sess.division_history == ()
        assert sess.active_cell_ids == ("cell_0",)

        gr_m1 = _rod_prop("r_0", 2.1e-6)
        gr_d1 = _rod_prop("r_1", 2.3e-6)
        with pytest.raises(ConfigError, match="live_session_propulsion_resistance_mismatch"):
            sess.divide_cell(
                "cell_0",
                volume_fraction=0.45,
                area_fraction=0.55,
                rotor_fraction=0.5,
                mother_propulsion=gr_m1,
                daughter_propulsion=gr_d1,
                daughter_drag=99.0,
            )
        assert sess.current_controls == snap_ctrl_before
        assert sess.current_port_positions == snap_pos_before
        assert sess.division_history == ()
        assert list(sess.propulsion_couplings.keys()) == ["cell_0"]

        # Asymmetric division with default separation_m=None (0.5*L_m) along (1,1,0)/sqrt(2)
        # under active-port disjoint_only check -> reflects across x=0 AND preserves y-CoM exact!
        l_before = float(sess.observe().growth_cell_length_m[0, 0])
        inv_s2 = 1.0 / math.sqrt(2.0)
        try:
            sess._host_layout = orig_host_layout._replace(field_enforce_disjoint=True)
            sess._field_decl = dc_replace(orig_field_decl, overlap_mode=cfe_op.OVERLAP_DISJOINT)
            div_a = sess.divide_cell(
                "cell_0",
                volume_fraction=0.45,
                area_fraction=0.55,
                rotor_fraction=0.5,
                separation_axis=(1.0, 1.0, 0.0),
                separation_m=None,
                boundary_mode="grid_reflect",
                mother_propulsion=gr_m1,
                daughter_propulsion=gr_d1,
            )
        finally:
            sess._host_layout = orig_host_layout
            sess._field_decl = orig_field_decl

        assert div_a.executed is True and div_a.event is not None
        assert div_a.event.daughter_cell_id == "cell_1"
        assert div_a.event.split_work_pJ > 0.0
        xm = np.asarray(div_a.event.mother_position_m, dtype=np.float64)
        xd = np.asarray(div_a.event.daughter_position_m, dtype=np.float64)
        dl_exp = 0.5 * l_before
        # x reflects across x=0: raw x'_m = p0_init[0] - 0.55*dl*inv_s2 < 0 -> reflected to
        # abs(...)!
        raw_xm_x = p0_init[0] - 0.55 * dl_exp * inv_s2
        assert raw_xm_x < 0.0
        assert abs(xm[0] - (-raw_xm_x)) < 1e-15
        assert abs(xd[0] - (p0_init[0] + 0.45 * dl_exp * inv_s2)) < 1e-15
        # y stays interior: exact CoM preservation & exact 0.5*L_m*inv_s2 separation!
        assert abs((0.45 * xm[1] + 0.55 * xd[1]) - p0_init[1]) < 1e-15
        assert abs((xd[1] - xm[1]) - dl_exp * inv_s2) < 1e-15

        # Duplicate division of same mother at same boundary refused.
        with pytest.raises(ConfigError, match="already has a division staged"):
            sess.divide_cell("cell_0")

        # Advance to t=0.004 -> verify live propulsion_readout & step_propulsion on both live cells.
        seg_post = sess.advance_to(0.004, observe=None)
        assert sess.active_cell_ids == ("cell_0", "cell_1")
        assert sess.dormant_cell_ids == ()
        pr_now = sess.propulsion_readout()
        assert set(pr_now.keys()) == {"cell_0", "cell_1"}
        assert float(pr_now["cell_0"].total_viscous_power_pJ_s) > 0.0
        assert float(pr_now["cell_1"].total_viscous_power_pJ_s) > 0.0
        steps_p = sess.step_propulsion(seg_post)
        assert set(steps_p.keys()) == {"cell_0", "cell_1"}
        for bstep in steps_p.values():
            assert np.allclose(bstep.orientation.T @ bstep.orientation, np.eye(3), atol=1e-12)

        # Size-threshold auto_trigger with 0 dormant slots left -> clean slots_exhausted stop!
        # Blocker 2: invalid observe= fails up front BEFORE early slots_exhausted executes.
        v_cur_0 = float(sess.observe().growth_cell_volume_pL[0, 0])
        sess.set_division_thresholds(
            volume_pL=v_cur_0 + 0.5e-3,
            volume_fraction=0.5,
            auto_trigger=True,
        )
        with pytest.raises(ConfigError, match="live_session_invalid_control"):
            sess.advance_to(0.010, observe="bogus")  # type: ignore[arg-type]
        assert sess.time == 0.004 and sess.status == "active"
        seg_ex = sess.advance_to(0.010, observe="end")
        assert sess.status == "incomplete"
        assert sess.incomplete_reason == "slots_exhausted"
        assert seg_ex.observations is not None
        assert seg_ex.observations.times.tolist() == [sess.time]
        assert sess.incomplete_detail is not None
        assert sess.incomplete_detail["trigger_cell_id"] == "cell_0"
        assert sess.incomplete_detail["step_index"] == sess.step_index
        assert sess.time < sess.end_time
        assert (
            len(seg_ex.divisions) == 1
            and seg_ex.divisions[0].incomplete_reason == "slots_exhausted"
        )

        # Ledgers strictly closed at pre-division boundary!
        m_ex = sess._model
        st_ex = m_ex.STATE_TYPE(*(np.asarray(v) for v in sess.checkpoint.state))
        bal_ex = m_ex.balances(st_ex, sess._host_layout)
        assert abs(float(bal_ex["energy"])) < 1e-12
        assert float(np.max(np.abs(bal_ex["charge"]))) < 1e-25
        assert float(np.max(np.abs(bal_ex["division_material_split"]))) < 1e-14
        assert float(np.max(np.abs(bal_ex["rotor_turns"]))) < 1e-12
        assert float(st_ex.division_split_work_pJ[0]) > 0.0

        # Post-exhaustion refusals citing slots_exhausted.
        for bad_call in (
            lambda: sess.advance_to(0.010),
            lambda: sess.advance_by(0.002),
            lambda: sess.divide_cell("cell_0"),
            lambda: sess.set_growth_rates({"cell_0": 0.1}),
            lambda: sess.set_port_positions({"p_0": p0_init}),
        ):
            with pytest.raises(ConfigError, match="slots_exhausted"):
                bad_call()

        # Export cells.relations@2 and verify via relations.read(..., files=True).
        rel_dir = tmp_path / "relations_v2"
        desc = sess.write_relations(rel_dir)
        assert desc["format"] == rel.FORMAT_V2
        loaded_desc, loaded_tables = rel.read(rel_dir, files=True)
        assert loaded_desc["format"] == "cells.relations@2"
        lives_by_id = {lf.id: lf for lf in loaded_tables["lives"]}
        assert set(lives_by_id.keys()) == {"carrier:0_0", "carrier:0_1", "carrier:0_2"}
        assert lives_by_id["carrier:0_0"].birth_kind == "founder"
        assert lives_by_id["carrier:0_0"].end_reason == "divided"
        assert lives_by_id["carrier:0_0"].end_event == "event:division/0_0"
        assert lives_by_id["carrier:0_1"].parent == "carrier:0_0"
        assert lives_by_id["carrier:0_1"].share == pytest.approx(0.45, rel=0.0, abs=1e-15)
        assert lives_by_id["carrier:0_1"].slot == "slot:cell_0"
        assert lives_by_id["carrier:0_2"].parent == "carrier:0_0"
        assert lives_by_id["carrier:0_2"].share == pytest.approx(0.55, rel=0.0, abs=1e-15)
        assert lives_by_id["carrier:0_2"].slot == "slot:cell_1"
        assert len(loaded_tables["events"]) == 1
        assert loaded_tables["events"][0].id == "event:division/0_0"
        assert loaded_tables["events"][0].source == "source:unmodelled_agent"
        sup_edges = [e for e in loaded_tables["edges"] if e.relation == "supplies"]
        assert len(sup_edges) == 1
        assert sup_edges[0].weight_record == "division_split_work_pJ"
        assert sup_edges[0].weight_index == "0"
        rec_npz = np.load(rel_dir / "division_records.npz")
        ev_pos = int(np.searchsorted(rec_npz["times"], 0.002, side="left"))
        assert float(
            rec_npz["division_split_work_pJ"][ev_pos + 1, 0]
            - rec_npz["division_split_work_pJ"][ev_pos, 0]
        ) == pytest.approx(float(st_ex.division_split_work_pJ[0]), rel=0.0, abs=1e-15)
        status_doc = json.loads((rel_dir / "session_status.json").read_text())
        assert status_doc["status"] == "incomplete"
        assert status_doc["incomplete_reason"] == "slots_exhausted"
        assert status_doc["slot_continuations"] == [
            {
                "slot": "slot:cell_0",
                "parent": "carrier:0_0",
                "daughter": "carrier:0_1",
                "event": "event:division/0_0",
            }
        ]

        # 0-ULP offline export_replay_spec parity + checked_grid acceptance!
        replay_spec = sess.export_replay_spec()
        event_grid.checked_grid(replay_spec)
        st_rep, _, _ = _cg_host_rollout(replay_spec, observe=False)
        for fname in type(st_ex)._fields:
            assert (
                np.asarray(getattr(st_ex, fname)).tobytes()
                == np.asarray(getattr(st_rep, fname)).tobytes()
            ), f"offline replay byte mismatch in {fname}"

        # Snapshot/load restores incomplete slots_exhausted status & byte-identical relations@2.
        snap_dir = tmp_path / "snap_ex"
        sess.save_snapshot(snap_dir)
        prop_active = dict(sess.propulsion_couplings)

    with LiveMotorSession.load_snapshot(snap_dir, propulsion=prop_active) as restored:
        assert restored.status == "incomplete"
        assert restored.incomplete_reason == "slots_exhausted"
        assert restored.active_cell_ids == ("cell_0", "cell_1")
        assert restored.dormant_cell_ids == ()
        assert len(restored.lineage_lives) == 3
        with pytest.raises(ConfigError, match="slots_exhausted"):
            restored.advance_to(0.010)
        rel_dir2 = tmp_path / "relations_v2_restored"
        restored.write_relations(rel_dir2)
        assert (rel_dir / "relations.json").read_bytes() == (
            rel_dir2 / "relations.json"
        ).read_bytes()
        with np.load(rel_dir / "relations.npz") as z1, np.load(rel_dir2 / "relations.npz") as z2:
            assert set(z1.files) == set(z2.files)
            for key_arr in z1.files:
                assert z1[key_arr].tobytes() == z2[key_arr].tobytes()

    # Blocker 2 + end-time uniformity (1 dormant slot left): _advance_to_auto_division preserves
    # observations across all sub-segments for 'all', explicit sequences, and 'scheduled', and
    # completes cleanly at end_time where explicit divide_cell raises
    # live_session_division_at_end_time.
    with LiveMotorSession(spec) as s_obs:
        s_obs.set_division_thresholds(volume_pL=1e9, auto_trigger=True)
        seg_all = s_obs.advance_to(0.004, observe="all")
        assert seg_all.observations is not None
        assert seg_all.observations.times.tolist() == seg_all.times.tolist()
        assert seg_all.observations.times.tolist() == [0.0, 0.001, 0.002, 0.003, 0.004]
        seg_seq = s_obs.advance_to(0.008, observe=[0.005, 0.008])
        assert seg_seq.observations is not None
        assert seg_seq.observations.times.tolist() == [0.005, 0.008]
        s_obs.set_division_thresholds(volume_pL=1e-9, auto_trigger=True)
        seg_end = s_obs.advance_to(0.010, observe="scheduled")
        assert seg_end.observations is not None
        assert seg_end.observations.times.tolist() == [0.010]
        assert s_obs.status == "complete"
        with pytest.raises(ConfigError, match="live_session_division_at_end_time"):
            s_obs.divide_cell("cell_0")

    # Finding 3 & Finding 13 x Phase B2 (non-continuum N_max=3 world):
    # - off-grid division at t=0.3 ms fails closed (live_session_off_grid_division) matching
    #   pump_composite's on-grid event contract;
    # - divide_cell and auto_trigger size-threshold division validate realized bind_step_checks
    #   with full atomic rollback on IMEX explicit-rate stability refusal;
    # - divisions at t=1.0 ms (step_index=2 after off-grid 0.3 ms) and t=2.0 ms (step_index=4
    #   after off-grid 1.7 ms) pass offline checked_grid + 0-ULP replay and reconstruct exact
    # EventGrid.exact_index step indices on load_snapshot (with and without meta, refusing tamper).
    spec_off = parse_spec(raw_off)
    snap_off = tmp_path / "snap_offgrid_div"

    with LiveMotorSession(spec_off) as sess_off:
        sess_off.advance_to(0.3e-3, observe=None)
        assert sess_off.step_index == 1 and sess_off.time == 0.3e-3

        # Off-grid division refused fail-closed for live-vs-offline composite parity.
        with pytest.raises(ConfigError, match="live_session_off_grid_division"):
            sess_off.divide_cell("cell_0")
        assert sess_off.division_history == ()

        # Finding 3: unstable growth_rate_factory under auto_trigger rolls back whole segment.
        sess_off.set_division_thresholds(
            volume_pL=0.5 * v0_pL,
            volume_fraction=0.5,
            growth_rate_factory=lambda *a, **kw: {"volume_rate_pL_per_s": 2.0},
            auto_trigger=True,
        )
        with pytest.raises(
            ConfigError, match="IMEX step exceeds the explicit-rate stability bound"
        ):
            sess_off.advance_to(1.0e-3, observe=None)
        assert sess_off.time == 0.3e-3 and sess_off.step_index == 1
        assert sess_off.division_history == ()
        assert sess_off.active_cell_ids == ("cell_0",)
        assert sess_off.current_growth_rates.volume_rates_pL_per_s["cell_1"] == 0.0
        sess_off.clear_division_thresholds()

        # Advance to on-grid t=1.0 ms (step_index=2, shifted by off-grid stop at 0.3 ms).
        sess_off.advance_to(1.0e-3, observe=None)
        assert sess_off.step_index == 2 and sess_off.time == 1.0e-3

        # Finding 3: unstable growth rate passed to divide_cell refuses atomically.
        with pytest.raises(
            ConfigError, match="IMEX step exceeds the explicit-rate stability bound"
        ):
            sess_off.divide_cell(
                "cell_0",
                daughter_growth_rates={"volume_rate_pL_per_s": 2.0},
            )
        assert sess_off.division_history == ()
        assert sess_off.active_cell_ids == ("cell_0",)
        assert sess_off.dormant_cell_ids == ("cell_1", "cell_2")
        assert sess_off.current_growth_rates.volume_rates_pL_per_s["cell_1"] == 0.0
        assert len(sess_off.growth_rate_history) == 1

        # Finding 13 + Blocker 4: asymmetric Gen-1 at t=1.0 ms (step 2), off-grid growth at
        # t=1.7 ms (step 3), and asymmetric Gen-2 at t=2.0 ms (step 4, shifted by 2 off-grid stops).
        div_off1 = sess_off.divide_cell(
            "cell_0",
            volume_fraction=0.45,
            area_fraction=0.55,
            daughter_growth_rates={"volume_rate_pL_per_s": 0.05},
        )
        assert div_off1.executed is True and div_off1.event is not None
        assert div_off1.event.step_index == 2 and div_off1.event.time == 1.0e-3
        sess_off.advance_to(1.7e-3, observe=None)
        assert sess_off.step_index == 3 and sess_off.time == 1.7e-3
        sess_off.set_growth_rates({"cell_0": {"volume_rate_pL_per_s": 0.04}})
        sess_off.advance_to(2.0e-3, observe=None)
        assert sess_off.step_index == 4 and sess_off.time == 2.0e-3
        div_off2 = sess_off.divide_cell(
            "cell_0",
            volume_fraction=0.45,
            area_fraction=0.55,
            daughter_growth_rates={"volume_rate_pL_per_s": 0.05},
        )
        assert div_off2.executed is True and div_off2.event is not None
        assert div_off2.event.step_index == 4 and div_off2.event.time == 2.0e-3
        snap_off_pend = tmp_path / "snap_offgrid_pending_nometa"
        sess_off.save_snapshot(snap_off_pend)
        sess_off.advance_to(3.0e-3, observe=None)
        assert sess_off.step_index == 5 and sess_off.time == 3.0e-3
        w1_off = sess_off.division_history[0].split_work_pJ
        w2_off = sess_off.division_history[1].split_work_pJ
        assert w1_off > 0.0 and w2_off > 0.0

        rep_off = sess_off.export_replay_spec(exact_grid=True)
        event_grid.checked_grid(rep_off)
        st_off_live = sess_off._model.STATE_TYPE(
            *(np.asarray(v) for v in sess_off.checkpoint.state)
        )
        from cells.execution.windows import WindowPolicy, iter_windows

        off_wins = list(iter_windows(rep_off, WindowPolicy(window_steps=16, row_checks="host")))
        st_off_rep = off_wins[-1].final.state
        assert off_wins[-1].final.step_index == 5
        for fname in type(st_off_live)._fields:
            assert (
                np.asarray(getattr(st_off_live, fname)).tobytes()
                == np.asarray(getattr(st_off_rep, fname)).tobytes()
            ), f"shifted-grid division offline replay byte mismatch in {fname}"
        sess_off.save_snapshot(snap_off)
        # Uniform end_time handling (0 dormant slots left): completes cleanly, explicit divide
        # refused.
        assert sess_off.dormant_cell_ids == ()
        sess_off.set_division_thresholds(volume_pL=1e-9, auto_trigger=True)
        sess_off.advance_to(4e-3, observe="end")
        assert sess_off.status == "complete"
        with pytest.raises(ConfigError, match="live_session_division_at_end_time"):
            sess_off.divide_cell("cell_0")

    with LiveMotorSession.load_snapshot(snap_off) as rel_off:
        assert rel_off.step_index == 5 and rel_off.time == 3.0e-3
        assert [(e.step_index, e.time) for e in rel_off.division_history] == [
            (2, 1.0e-3),
            (4, 2.0e-3),
        ]
        assert [(h.step_index, h.time) for h in rel_off.growth_rate_history] == [
            (0, 0.0),
            (2, 1.0e-3),
            (3, 1.7e-3),
            (4, 2.0e-3),
        ]

    # Blocker 4 + Blocker 2 ('scheduled' across multiple sub-segments): pending-division snapshot
    # reloaded WITHOUT live_division_meta.json preserves exact Gen-2 split_work_pJ (w_pre taken
    # from pre-step checkpoint, not zeros) while auto_trigger collects all scheduled observations.
    (snap_off_pend / "live_division_meta.json").unlink()
    with LiveMotorSession.load_snapshot(snap_off_pend) as rel_pend:
        rel_pend.set_division_thresholds(volume_pL=1e9, auto_trigger=True)
        seg_pend_sched = rel_pend.advance_to(4.0e-3, observe="scheduled")
        assert seg_pend_sched.observations is not None
        assert seg_pend_sched.observations.times.tolist() == [3.0e-3, 4.0e-3]
        assert rel_pend.division_history[1].split_work_pJ == pytest.approx(
            w2_off, rel=0.0, abs=1e-15
        )
        w_pre_row, w_post_row = rel_pend._division_work_rows[2.0e-3]
        assert float(w_pre_row[0]) == pytest.approx(w1_off, rel=0.0, abs=1e-15)
        assert float(w_post_row[0]) == pytest.approx(w1_off + w2_off, rel=0.0, abs=1e-15)

    # Blocker 3: fail-closed live_division_meta.json validation rejects malformed JSON, non-dict,
    # bad schema/keys, bool-as-int, mismatched top-level step_index/time, bad work rows/positions,
    # and mismatched daughter IDs with ConfigError("live_session_invalid_snapshot_meta").
    from cells.records import io as records_io

    meta_file = snap_off / "live_division_meta.json"
    orig_meta_text = meta_file.read_text()

    def _mut(fn):
        doc = json.loads(orig_meta_text)
        fn(doc)
        return json.dumps(doc)

    saved_off_bundle = records_io.load_snapshot(snap_off)
    extra_bad_payloads = [
        "{not valid json",
        "[]",
        _mut(lambda d: d.__setitem__("schema_version", True)),
        _mut(lambda d: d.__setitem__("unknown_extra_key", 1)),
        _mut(lambda d: d.__setitem__("step_index", 999)),
        _mut(lambda d: d.__setitem__("step_index", True)),
        _mut(lambda d: d.__setitem__("time", 999.0)),
        _mut(lambda d: d["division_events_meta"][0].__setitem__("step_index", 1)),
        _mut(lambda d: d["division_events_meta"][0].__setitem__("step_index", True)),
        _mut(lambda d: d["division_events_meta"][0].__setitem__("step_index", "two")),
        _mut(lambda d: d["division_events_meta"][0].__setitem__("daughter_cell_id", "cell_99")),
        _mut(lambda d: d["division_events_meta"][0].__setitem__("mother_position_m", [0.0, 0.0])),
        _mut(lambda d: d.__setitem__("division_work_rows", [{"time": 1e-3}])),
        _mut(
            lambda d: d.__setitem__(
                "division_work_rows",
                [{"time": 1e-3, "pre_pJ": [0.0], "post_pJ": [0.0]}],
            )
        ),
        orig_meta_text.replace('"time": 0.003', '"time": NaN'),
    ]
    with monkeypatch.context() as mp_meta:
        mp_meta.setattr(records_io, "load_snapshot", lambda _d: saved_off_bundle)
        for bad_payload in extra_bad_payloads:
            meta_file.write_text(bad_payload)
            with pytest.raises(ConfigError, match="live_session_invalid_snapshot_meta"):
                LiveMotorSession.load_snapshot(snap_off)

    meta_file.unlink()
    with LiveMotorSession.load_snapshot(snap_off) as rel_no_meta:
        assert [(e.step_index, e.time) for e in rel_no_meta.division_history] == [
            (2, 1.0e-3),
            (4, 2.0e-3),
        ]

    # Non-blocker (a): live_division=False tracks passed offline divisions in division_history
    # and write_relations consistently before and after save_snapshot/load_snapshot.
    import copy as _copy

    from cells.operators import moving_slot_division as msd_op_local

    raw_presc = _copy.deepcopy(raw_off)
    raw_presc["experiment"]["end_time"] = 2e-3
    raw_presc["experiment"]["observation_times"] = [0.0, 2e-3]
    raw_presc["experiment"][msd_op_local.EVENTS_KEY] = [
        dict(
            time=1e-3,
            mother="cell_0",
            daughter="cell_1",
            volume_fraction=0.5,
            area_fraction=0.5,
            rotor_fraction=0.5,
        )
    ]
    spec_presc = parse_spec(raw_presc)
    snap_presc = tmp_path / "snap_prescribed"
    rel_presc = tmp_path / "rel_prescribed"
    with LiveMotorSession(spec_presc) as sess_presc:
        assert sess_presc.capabilities["division"] is False
        sess_presc.advance_to(2e-3, observe=None)
        assert sess_presc.active_cell_ids == ("cell_0", "cell_1")
        assert len(sess_presc.division_history) == 1
        assert sess_presc.division_history[0].step_index == 1
        sess_presc.write_relations(rel_presc)
        _, presc_tbls = rel.read(rel_presc, files=True)
        assert len(presc_tbls["events"]) == 1
        sess_presc.save_snapshot(snap_presc)
    with LiveMotorSession.load_snapshot(snap_presc) as restored_presc:
        assert len(restored_presc.division_history) == 1
        assert restored_presc.division_history[0].step_index == 1
