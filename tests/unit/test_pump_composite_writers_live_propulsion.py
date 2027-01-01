"""Tier-2 regression for LiveMotorSession multi-interval auto_trigger propulsion aggregation,
late propulsion attachment/detachment, sparse boundary snapshots, prescribed split-work
invariance, and rod-below-sphere pre-commit guard.

Split out of tests/unit/test_pump_composite_writers.py (Test 16 Part 2).
"""

import copy as _copy
import math
from dataclasses import replace as dc_replace

import jax
import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.live_session import LiveMotorSession, PropulsionMobilityCoupling
from cells.laws.electrochemistry import CHARGE_PER_FMOL
from cells.operators import cell_growth as cg_op
from cells.operators import continuum_field_exchange as cfe_op
from cells.operators import moving_slot_division as msd_op_local
from tests.unit.test_pump_composite_writers_live_division import _setup_live_division_worlds


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


def test_live_motor_session_moving_slot_division_propulsion_and_guards(monkeypatch, tmp_path):
    """FR-65/FR-73 Phase B2 Part 2: multi-interval auto_trigger propulsion aggregation &
    chronological pose integration, late propulsion attachment/detach & sparse boundary
    snapshots, prescribed 2-event split-work invariance, and rod-below-sphere guard."""
    (
        raw,
        spec,
        raw_off,
        _rod_prop,
        gr0,
        _gr_dorm,
        _pm_dorm,
        _p0_init,
        _r_rod,
        _eta,
        dx,
        _v0_pL,
    ) = _setup_live_division_worlds(monkeypatch)

    # Review Track 2 Finding 1: multi-interval auto_trigger propulsion aggregation & chronological
    # pose integration (GrandResistanceCoupling + 3D turning PropulsionMobilityCoupling) matches
    # interval-by-interval stepping identically with/without endpoint birth and intermediate birth,
    # with newborn pre-birth displacement == 0.0.
    def _f1_gr_factory(_cid, *, volume_pL, area_m2, length_m, rotor_ids, coupling_id, is_daughter):
        return _rod_prop(rotor_ids[0], float(length_m))

    with LiveMotorSession(spec, propulsion={"cell_0": gr0}) as s_f1_nodiv:
        s_f1_nodiv.set_division_thresholds(
            length_m=1e-3,
            volume_fraction=0.5,
            area_fraction=0.5,
            rotor_fraction=0.5,
            separation_axis=(1.0, 0.0, 0.0),
            propulsion_factory=_f1_gr_factory,
            auto_trigger=True,
        )
        seg_nodiv = s_f1_nodiv.advance_to(0.004, observe=None)
        st_nodiv = s_f1_nodiv.step_propulsion(seg_nodiv)
        mv0, _ = gr0.propulsion_mobility()
        exp_disp_4 = mv0 @ np.asarray(
            [seg_nodiv.extents.delta_rotor_angle_rad[0]], dtype=np.float64
        )
        assert float(np.linalg.norm(exp_disp_4)) > 0.0
        np.testing.assert_allclose(
            seg_nodiv.propulsion["cell_0"].body_frame_integrated_displacement_m,
            exp_disp_4,
            rtol=1e-14,
            atol=1e-22,
        )
        np.testing.assert_allclose(
            st_nodiv["cell_0"].displacement_lab_m,
            exp_disp_4,
            rtol=1e-14,
            atol=1e-22,
        )

    with (
        LiveMotorSession(spec, propulsion={"cell_0": gr0}) as s_f1_one,
        LiveMotorSession(spec, propulsion={"cell_0": gr0}) as s_f1_two,
    ):
        for s_f1 in (s_f1_one, s_f1_two):
            s_f1.set_division_thresholds(
                length_m=5.0e-6,
                volume_fraction=0.5,
                area_fraction=0.5,
                rotor_fraction=0.5,
                separation_axis=(1.0, 0.0, 0.0),
                propulsion_factory=_f1_gr_factory,
                auto_trigger=True,
            )
        p0_start = np.asarray(s_f1_one.current_port_positions.positions_m["p_0"], dtype=np.float64)
        seg_div4 = s_f1_one.advance_to(0.004, observe=None)
        assert len(seg_div4.divisions) == 1 and seg_div4.divisions[0].executed is True
        st_div4 = s_f1_one.step_propulsion(seg_div4, positions={"cell_0": p0_start})
        pr_div4 = s_f1_one.propulsion_readout()
        for bid_eq in ("cell_0", "cell_1"):
            assert (
                st_div4[bid_eq].rotor_ids
                == st_div4[bid_eq].propulsion_state.rotor_ids
                == pr_div4[bid_eq].rotor_ids
            )
            np.testing.assert_allclose(
                st_div4[bid_eq].propulsion_state.linear_velocity_m_per_s,
                pr_div4[bid_eq].linear_velocity_m_per_s,
                rtol=1e-14,
                atol=1e-22,
            )
            np.testing.assert_allclose(
                st_div4[bid_eq].propulsion_state.angular_velocity_rad_per_s,
                pr_div4[bid_eq].angular_velocity_rad_per_s,
                rtol=1e-14,
                atol=1e-15,
            )
            assert st_div4[bid_eq].propulsion_state.total_viscous_power_pJ_s == pytest.approx(
                pr_div4[bid_eq].total_viscous_power_pJ_s, rel=1e-14, abs=1e-22
            )
        np.testing.assert_allclose(
            st_div4["cell_0"].propulsion_state.linear_velocity_m_per_s,
            st_div4["cell_1"].propulsion_state.linear_velocity_m_per_s,
            rtol=1e-10,
            atol=1e-18,
        )
        np.testing.assert_allclose(
            seg_div4.propulsion["cell_0"].body_frame_integrated_displacement_m,
            exp_disp_4,
            rtol=1e-14,
            atol=1e-22,
        )
        np.testing.assert_allclose(
            st_div4["cell_0"].displacement_lab_m,
            exp_disp_4,
            rtol=1e-14,
            atol=1e-22,
        )
        assert np.array_equal(st_div4["cell_1"].displacement_lab_m, np.zeros(3))
        assert np.array_equal(
            st_div4["cell_1"].propulsion_state.body_frame_integrated_displacement_m, np.zeros(3)
        )

        seg_2a = s_f1_two.advance_to(0.002, observe=None)
        st_2a = s_f1_two.step_propulsion(seg_2a, positions={"cell_0": p0_start})
        seg_2b = s_f1_two.advance_to(0.004, observe=None)
        st_2b = s_f1_two.step_propulsion(
            seg_2b,
            positions={"cell_0": st_2a["cell_0"].position_m},
            orientations={"cell_0": st_2a["cell_0"].orientation},
        )
        np.testing.assert_allclose(
            seg_div4.propulsion["cell_0"].body_frame_integrated_displacement_m,
            seg_2a.propulsion["cell_0"].body_frame_integrated_displacement_m
            + seg_2b.propulsion["cell_0"].body_frame_integrated_displacement_m,
            rtol=1e-14,
            atol=1e-22,
        )
        np.testing.assert_allclose(
            st_div4["cell_0"].displacement_lab_m,
            st_2a["cell_0"].displacement_lab_m + st_2b["cell_0"].displacement_lab_m,
            rtol=1e-14,
            atol=1e-22,
        )
        np.testing.assert_allclose(
            st_div4["cell_0"].position_m, st_2b["cell_0"].position_m, rtol=1e-14, atol=1e-22
        )
        np.testing.assert_allclose(
            st_div4["cell_0"].orientation, st_2b["cell_0"].orientation, rtol=1e-14, atol=1e-15
        )
        assert np.array_equal(st_2b["cell_1"].displacement_lab_m, np.zeros(3))
        np.testing.assert_allclose(
            st_div4["cell_1"].position_m, st_2b["cell_1"].position_m, rtol=1e-14, atol=1e-22
        )

    # Intermediate birth at t=0.004 inside advance_to(0.006) with 3D turning
    # PropulsionMobilityCoupling.
    pm_init = PropulsionMobilityCoupling(
        rotor_ids=("r_0",),
        linear_m_per_rad=((1.0e-7,), (2.0e-8,), (5.0e-8,)),
        angular_per_rad=((0.2,), (0.3,), (0.1,)),
    )

    def _f1_pm_factory(_cid, *, volume_pL, area_m2, length_m, rotor_ids, coupling_id, is_daughter):
        sc = 1.4 if not is_daughter else 0.7
        return PropulsionMobilityCoupling(
            rotor_ids=(rotor_ids[0],),
            linear_m_per_rad=((sc * 1.0e-7,), (sc * 2.0e-8,), (sc * 5.0e-8,)),
            angular_per_rad=((sc * 0.2,), (sc * 0.3,), (sc * 0.1,)),
        )

    with (
        LiveMotorSession(spec, propulsion={"cell_0": pm_init}) as s_pm1,
        LiveMotorSession(spec, propulsion={"cell_0": pm_init}) as s_pm2,
    ):
        for s_pm in (s_pm1, s_pm2):
            s_pm.set_division_thresholds(
                length_m=5.0e-6,
                volume_fraction=0.5,
                area_fraction=0.5,
                rotor_fraction=0.5,
                separation_axis=(1.0, 0.0, 0.0),
                propulsion_factory=_f1_pm_factory,
                auto_trigger=True,
            )
        seg_pm6 = s_pm1.advance_to(0.006, observe=None)
        st_pm6 = s_pm1.step_propulsion(seg_pm6)
        sg_p1 = s_pm2.advance_to(0.002, observe=None)
        tp_p1 = s_pm2.step_propulsion(sg_p1)
        sg_p2 = s_pm2.advance_to(0.004, observe=None)
        tp_p2 = s_pm2.step_propulsion(
            sg_p2,
            positions={"cell_0": tp_p1["cell_0"].position_m},
            orientations={"cell_0": tp_p1["cell_0"].orientation},
        )
        # Newborn inherits mother's rotated orientation at birth while having 0.0 pre-birth travel.
        np.testing.assert_allclose(
            tp_p2["cell_1"].orientation, tp_p2["cell_0"].orientation, rtol=1e-14, atol=1e-15
        )
        sg_p3 = s_pm2.advance_to(0.006, observe=None)
        tp_p3 = s_pm2.step_propulsion(
            sg_p3,
            positions={
                "cell_0": tp_p2["cell_0"].position_m,
                "cell_1": tp_p2["cell_1"].position_m,
            },
            orientations={
                "cell_0": tp_p2["cell_0"].orientation,
                "cell_1": tp_p2["cell_1"].orientation,
            },
        )
        np.testing.assert_allclose(
            st_pm6["cell_0"].displacement_lab_m,
            tp_p1["cell_0"].displacement_lab_m
            + tp_p2["cell_0"].displacement_lab_m
            + tp_p3["cell_0"].displacement_lab_m,
            rtol=1e-14,
            atol=1e-22,
        )
        np.testing.assert_allclose(
            st_pm6["cell_0"].position_m, tp_p3["cell_0"].position_m, rtol=1e-14, atol=1e-22
        )
        np.testing.assert_allclose(
            st_pm6["cell_0"].orientation, tp_p3["cell_0"].orientation, rtol=1e-14, atol=1e-15
        )
        np.testing.assert_allclose(
            st_pm6["cell_1"].displacement_lab_m,
            tp_p3["cell_1"].displacement_lab_m,
            rtol=1e-14,
            atol=1e-22,
        )
        np.testing.assert_allclose(
            st_pm6["cell_1"].position_m, tp_p3["cell_1"].position_m, rtol=1e-14, atol=1e-22
        )
        np.testing.assert_allclose(
            st_pm6["cell_1"].orientation, tp_p3["cell_1"].orientation, rtol=1e-14, atol=1e-15
        )
        np.testing.assert_allclose(
            seg_pm6.propulsion["cell_1"].body_frame_integrated_displacement_m,
            sg_p3.propulsion["cell_1"].body_frame_integrated_displacement_m,
            rtol=1e-14,
            atol=1e-22,
        )
        assert np.array_equal(tp_p2["cell_1"].displacement_lab_m, np.zeros(3))

    # Review 3 Finding 1 regressions: equal (f=0.5) and unequal (f=0.35) interior splits with
    # pre-split z travel, both with and without explicit starting positions, preserve exact
    # volume-weighted midpoint, separation vector, orientation inheritance, and 0.0 newborn travel.
    p_mid_interior = np.array([1.0 * dx, 1.0 * dx, 0.5 * dx], dtype=np.float64)
    sep_req = 2.0e-6
    for f_split, sep_ax in ((0.5, (1.0, 0.0, 0.0)), (0.35, (0.0, 1.0, 0.0))):
        with LiveMotorSession(spec, propulsion={"cell_0": gr0}) as s_split:
            s_split.set_division_thresholds(
                length_m=5.0e-6,
                volume_fraction=f_split,
                area_fraction=f_split,
                rotor_fraction=0.5,
                separation_axis=sep_ax,
                separation_m=sep_req,
                propulsion_factory=_f1_gr_factory,
                auto_trigger=True,
            )
            if sep_ax == (1.0, 0.0, 0.0):
                # Relocate to interior x=6 um at boundary t=2 ms, then swim & split at 4 ms.
                s_split.advance_to(0.002, observe=None)
                s_split.set_port_positions({"p_0": p_mid_interior})
                p_start_sp = p_mid_interior
            else:
                # y=6 um is already centered in [0, 12 um]; test full 0->4 ms pre-split travel.
                p_start_sp = np.asarray(
                    s_split.current_port_positions.positions_m["p_0"], dtype=np.float64
                )
            seg_sp = s_split.advance_to(0.004, observe=None)
            assert len(seg_sp.divisions) == 1 and seg_sp.divisions[0].executed
            st_no_p = s_split.step_propulsion(seg_sp)
            st_ex_p = s_split.step_propulsion(seg_sp, positions={"cell_0": p_start_sp})
            dz_pre = float(st_no_p["cell_0"].displacement_lab_m[2])
            assert abs(dz_pre) > 0.0
            sep_vec_exp = sep_req * np.asarray(sep_ax, dtype=np.float64)
            for st_res in (st_no_p, st_ex_p):
                xm_p = st_res["cell_0"].position_m
                xd_p = st_res["cell_1"].position_m
                com_p = f_split * xm_p + (1.0 - f_split) * xd_p
                np.testing.assert_allclose(
                    com_p,
                    p_start_sp + st_res["cell_0"].displacement_lab_m,
                    rtol=0.0,
                    atol=1e-18,
                )
                np.testing.assert_allclose(xd_p - xm_p, sep_vec_exp, rtol=0.0, atol=1e-18)
                assert xm_p[2] == pytest.approx(p_start_sp[2] + dz_pre, rel=0.0, abs=1e-18)
                assert xd_p[2] == pytest.approx(p_start_sp[2] + dz_pre, rel=0.0, abs=1e-18)
                assert np.array_equal(st_res["cell_1"].displacement_lab_m, np.zeros(3))
            np.testing.assert_allclose(
                st_no_p["cell_0"].position_m, st_ex_p["cell_0"].position_m, rtol=0.0, atol=1e-18
            )
            np.testing.assert_allclose(
                st_no_p["cell_1"].position_m, st_ex_p["cell_1"].position_m, rtol=0.0, atol=1e-18
            )

    # Review Track 2 Round 2 Blocker 1 + Review 3 Finding 2 + Review 4 Audit Blocker 2 regressions:
    # (a) real advance_to segments executed while propulsion=None record explicit empty propulsion
    #     intervals and yield 0.0 displacement & 0.0 rotation even after set_propulsion_couplings;
    #     direct legacy LiveSegmentResult without _propulsion_subsegments retains the fallback;
    # (b) mixed auto_trigger starting with propulsion=None where propulsion_factory attaches
    #     couplings at t=4 ms gives 0.0 pre-attachment displacement on 0->4 ms and identical
    #     1-call (0->6 ms) vs 2-call (0->4 ms + 4->6 ms) travel, position, and orientation.
    with LiveMotorSession(spec, propulsion=None) as s_late_prop:
        seg_late = s_late_prop.advance_to(0.002, observe=None)
        assert seg_late.propulsion is None
        s_late_prop.set_propulsion_couplings({"cell_0": pm_init})
        st_late = s_late_prop.step_propulsion(seg_late)
        pr_late = s_late_prop.propulsion_readout()
        assert np.array_equal(st_late["cell_0"].displacement_lab_m, np.zeros(3))
        assert np.array_equal(st_late["cell_0"].rotation_body_rad, np.zeros(3))
        assert np.array_equal(
            st_late["cell_0"].propulsion_state.body_frame_integrated_displacement_m, np.zeros(3)
        )
        np.testing.assert_allclose(
            st_late["cell_0"].propulsion_state.linear_velocity_m_per_s,
            pr_late["cell_0"].linear_velocity_m_per_s,
            rtol=1e-14,
            atol=1e-22,
        )
        # Direct legacy LiveSegmentResult without _propulsion_subsegments reproduces fallback.
        seg_legacy = dc_replace(seg_late, _propulsion_subsegments=None)
        seg_legacy_unowned = dc_replace(seg_late, _propulsion_subsegments=None, _session_token=None)
        st_legacy = s_late_prop.step_propulsion(seg_legacy)
        st_legacy_unowned = s_late_prop.step_propulsion(seg_legacy_unowned)
        mv_pm, mw_pm = pm_init.propulsion_mobility()
        dth_late = np.asarray([seg_late.extents.delta_rotor_angle_rad[0]], dtype=np.float64)
        exp_late_body = mv_pm @ dth_late
        exp_late_rot = mw_pm @ dth_late
        assert float(np.linalg.norm(exp_late_body)) > 0.0
        for st_chk in (st_legacy, st_legacy_unowned):
            np.testing.assert_allclose(
                st_chk["cell_0"].propulsion_state.body_frame_integrated_displacement_m,
                exp_late_body,
                rtol=1e-14,
                atol=1e-22,
            )
            np.testing.assert_allclose(
                st_chk["cell_0"].rotation_body_rad,
                exp_late_rot,
                rtol=1e-14,
                atol=1e-15,
            )
            assert float(np.linalg.norm(st_chk["cell_0"].displacement_lab_m)) > 0.0
        s_late_prop.advance_to(0.004, observe=None)
        st_late_replay = s_late_prop.step_propulsion(seg_late)
        assert np.array_equal(st_late_replay["cell_0"].displacement_lab_m, np.zeros(3))
        with pytest.raises(ConfigError, match="live_session_historical_propulsion_unavailable"):
            s_late_prop.step_propulsion(seg_legacy_unowned)

    with (
        LiveMotorSession(spec, propulsion=None) as s_mix_one,
        LiveMotorSession(spec, propulsion=None) as s_mix_step,
    ):
        for s_mx in (s_mix_one, s_mix_step):
            s_mx.set_division_thresholds(
                length_m=5.0e-6,
                volume_fraction=0.5,
                area_fraction=0.5,
                rotor_fraction=0.5,
                separation_axis=(1.0, 0.0, 0.0),
                propulsion_factory=_f1_pm_factory,
                auto_trigger=True,
            )
        seg_mx6 = s_mix_one.advance_to(0.006, observe=None)
        st_mx6 = s_mix_one.step_propulsion(seg_mx6)
        # Step-by-step: stop at 4 ms, call step_propulsion (0.0 displacement), then 4->6 ms.
        seg_mx4 = s_mix_step.advance_to(0.004, observe=None)
        assert seg_mx4.propulsion is None and len(seg_mx4.divisions) == 1
        st_mx4 = s_mix_step.step_propulsion(seg_mx4)
        seg_mx_post = s_mix_step.advance_to(0.006, observe=None)
        st_mx_post = s_mix_step.step_propulsion(
            seg_mx_post,
            positions={k: v.position_m for k, v in st_mx4.items()},
            orientations={k: v.orientation for k, v in st_mx4.items()},
        )
        for bid_mx in ("cell_0", "cell_1"):
            assert np.array_equal(st_mx4[bid_mx].displacement_lab_m, np.zeros(3))
            assert np.array_equal(
                st_mx4[bid_mx].propulsion_state.body_frame_integrated_displacement_m, np.zeros(3)
            )
            np.testing.assert_allclose(
                st_mx6[bid_mx].displacement_lab_m,
                st_mx4[bid_mx].displacement_lab_m + st_mx_post[bid_mx].displacement_lab_m,
                rtol=1e-14,
                atol=1e-22,
            )
            np.testing.assert_allclose(
                st_mx6[bid_mx].position_m,
                st_mx_post[bid_mx].position_m,
                rtol=1e-14,
                atol=1e-22,
            )
            np.testing.assert_allclose(
                st_mx6[bid_mx].orientation,
                st_mx_post[bid_mx].orientation,
                rtol=1e-14,
                atol=1e-15,
            )
            np.testing.assert_allclose(
                seg_mx6.propulsion[bid_mx].body_frame_integrated_displacement_m,
                seg_mx_post.propulsion[bid_mx].body_frame_integrated_displacement_m,
                rtol=1e-14,
                atol=1e-22,
            )
            np.testing.assert_allclose(
                seg_mx6.propulsion[bid_mx].body_frame_mean_linear_velocity_m_per_s,
                st_mx6[bid_mx].propulsion_state.body_frame_mean_linear_velocity_m_per_s,
                rtol=1e-14,
                atol=1e-22,
            )

    # Review 4 Finding 4 (NumPy): repeated historical reads of the identical saved 0->4 ms
    # segment (before and after advancing to 6 ms) remain 0-ULP invariant across manual and
    # automatic division paths, both with propulsion attached only at division and with
    # pre-division propulsion, plus manual divide_cell -> set_propulsion_couplings and
    # fail-closed missing historical division/propulsion history.
    def _assert_identical_propulsion_steps(st_before, st_after):
        assert set(st_before.keys()) == set(st_after.keys())
        for bid_c in st_before:
            a, b = st_before[bid_c], st_after[bid_c]
            for fld in (
                "position_m",
                "raw_position_m",
                "orientation",
                "displacement_lab_m",
                "rotation_body_rad",
            ):
                assert np.array_equal(getattr(a, fld), getattr(b, fld))
            pa, pb = a.propulsion_state, b.propulsion_state
            assert pa.frame == pb.frame and pa.rotor_ids == pb.rotor_ids
            for fld in (
                "rotor_speed_rad_s",
                "linear_velocity_m_per_s",
                "angular_velocity_rad_per_s",
                "body_frame_integrated_displacement_m",
                "body_frame_integrated_rotation_rad",
                "body_frame_mean_linear_velocity_m_per_s",
                "body_frame_mean_angular_velocity_rad_per_s",
                "total_viscous_power_pJ_s",
            ):
                va, vb = getattr(pa, fld), getattr(pb, fld)
                if isinstance(va, np.ndarray):
                    assert np.array_equal(va, vb)
                else:
                    assert va == vb
            if a.mapping is None:
                assert b.mapping is None
            else:
                assert b.mapping is not None
                assert dict(a.mapping.positions_m) == dict(b.mapping.positions_m)
                assert np.array_equal(a.mapping.positions_array_m, b.mapping.positions_array_m)

    raw_r4 = _copy.deepcopy(raw)
    center_r4 = [float(dx), float(dx), float(0.5 * dx)]
    for op_r4 in raw_r4["model"]["operators"]:
        if op_r4["law"] == cfe_op.LAW_ID:
            for pt_r4 in op_r4["ports"]:
                pt_r4["initial_position_m"] = list(center_r4)
    for pid_r4 in raw_r4["experiment"][cfe_op.TRAJECTORIES_KEY]:
        raw_r4["experiment"][cfe_op.TRAJECTORIES_KEY][pid_r4] = [
            dict(time=0.0, position_m=list(center_r4))
        ]
    spec_r4 = parse_spec(raw_r4)

    with LiveMotorSession(spec_r4, propulsion=None) as s_r4_one:
        s_r4_one.set_division_thresholds(
            length_m=5.0e-6,
            volume_fraction=0.5,
            area_fraction=0.5,
            rotor_fraction=0.5,
            separation_axis=(1.0, 0.0, 0.0),
            separation_m=2.0e-6,
            propulsion_factory=_f1_gr_factory,
            auto_trigger=True,
        )
        seg_r4_6 = s_r4_one.advance_to(0.006, observe=None)
        st_r4_6 = s_r4_one.step_propulsion(seg_r4_6)

    for init_p_r4 in (None, {"cell_0": gr0}):
        for mode_r4 in ("manual", "auto"):
            with LiveMotorSession(spec_r4, propulsion=init_p_r4) as s_r4:
                s_r4.set_division_thresholds(
                    length_m=5.0e-6,
                    volume_fraction=0.5,
                    area_fraction=0.5,
                    rotor_fraction=0.5,
                    separation_axis=(1.0, 0.0, 0.0),
                    separation_m=2.0e-6,
                    propulsion_factory=_f1_gr_factory,
                    auto_trigger=(mode_r4 == "auto"),
                )
                seg_r4_4 = s_r4.advance_to(0.004, observe=None)
                if mode_r4 == "manual":
                    divs_r4 = s_r4.evaluate_division_triggers()
                    assert len(divs_r4) == 1 and divs_r4[0].executed is True
                st_r4_before = s_r4.step_propulsion(seg_r4_4)
                seg_r4_46 = s_r4.advance_to(0.006, observe=None)
                assert len(s_r4._boundary_snapshots) == 1
                st_r4_after = s_r4.step_propulsion(seg_r4_4)
                _assert_identical_propulsion_steps(st_r4_before, st_r4_after)
                x_sep_r4 = float(
                    st_r4_after["cell_1"].position_m[0] - st_r4_after["cell_0"].position_m[0]
                )
                assert x_sep_r4 == pytest.approx(2.0e-6, rel=0.0, abs=1e-18)
                if init_p_r4 is None:
                    st_r4_46 = s_r4.step_propulsion(
                        seg_r4_46,
                        positions={k: v.position_m for k, v in st_r4_after.items()},
                        orientations={k: v.orientation for k, v in st_r4_after.items()},
                    )
                    for bid_r4 in ("cell_0", "cell_1"):
                        ps_r4 = st_r4_after[bid_r4].propulsion_state
                        assert np.array_equal(st_r4_after[bid_r4].displacement_lab_m, np.zeros(3))
                        assert np.array_equal(
                            ps_r4.body_frame_integrated_displacement_m, np.zeros(3)
                        )
                        np.testing.assert_allclose(
                            st_r4_6[bid_r4].displacement_lab_m,
                            st_r4_after[bid_r4].displacement_lab_m
                            + st_r4_46[bid_r4].displacement_lab_m,
                            rtol=1e-14,
                            atol=1e-22,
                        )
                        np.testing.assert_allclose(
                            st_r4_6[bid_r4].position_m,
                            st_r4_46[bid_r4].position_m,
                            rtol=1e-14,
                            atol=1e-22,
                        )
                        np.testing.assert_allclose(
                            st_r4_6[bid_r4].orientation,
                            st_r4_46[bid_r4].orientation,
                            rtol=1e-14,
                            atol=1e-15,
                        )
                else:
                    assert float(np.linalg.norm(st_r4_after["cell_0"].displacement_lab_m)) > 0.0
                    assert np.array_equal(st_r4_after["cell_1"].displacement_lab_m, np.zeros(3))
                    np.testing.assert_allclose(
                        st_r4_after["cell_0"].orientation,
                        st_r4_after["cell_1"].orientation,
                        rtol=0.0,
                        atol=1e-15,
                    )

    # Manual divide_cell followed by separate set_propulsion_couplings at 4 ms + earlier
    # non-dividing 0->2 ms historical read returning {} + reload refusal.
    snap_r4_pend = tmp_path / "snap_r4_manual_4ms"
    with LiveMotorSession(spec_r4, propulsion=None) as s_r4_sep:
        seg_sep_2 = s_r4_sep.advance_to(0.002, observe=None)
        seg_sep_4 = s_r4_sep.advance_to(0.004, observe=None)
        div_sep = s_r4_sep.divide_cell(
            "cell_0",
            volume_fraction=0.5,
            area_fraction=0.5,
            rotor_fraction=0.5,
            separation_axis=(1.0, 0.0, 0.0),
            separation_m=2.0e-6,
        )
        assert div_sep.executed is True
        s_r4_sep.set_propulsion_couplings(
            {
                "cell_0": _f1_pm_factory(
                    "cell_0",
                    volume_pL=0.0,
                    area_m2=0.0,
                    length_m=0.0,
                    rotor_ids=("r_0",),
                    coupling_id=None,
                    is_daughter=False,
                ),
                "cell_1": _f1_pm_factory(
                    "cell_1",
                    volume_pL=0.0,
                    area_m2=0.0,
                    length_m=0.0,
                    rotor_ids=("r_1",),
                    coupling_id=None,
                    is_daughter=True,
                ),
            }
        )
        prop_r4_sep = dict(s_r4_sep.propulsion_couplings)
        assert s_r4_sep.step_propulsion(seg_sep_2) == {}
        st_sep_before = s_r4_sep.step_propulsion(seg_sep_4)
        s_r4_sep.save_snapshot(snap_r4_pend)
        s_r4_sep.advance_to(0.006, observe=None)
        st_sep_after = s_r4_sep.step_propulsion(seg_sep_4)
        assert s_r4_sep.step_propulsion(seg_sep_2) == {}
        _assert_identical_propulsion_steps(st_sep_before, st_sep_after)
        assert np.array_equal(st_sep_after["cell_0"].displacement_lab_m, np.zeros(3))
        assert float(
            st_sep_after["cell_1"].position_m[0] - st_sep_after["cell_0"].position_m[0]
        ) == pytest.approx(2.0e-6, rel=0.0, abs=1e-18)

    with LiveMotorSession.load_snapshot(snap_r4_pend, propulsion=prop_r4_sep) as s_r4_rel:
        with pytest.raises(ConfigError, match="live_session_historical_propulsion_unavailable"):
            s_r4_rel.step_propulsion(seg_sep_4)
        seg_rel_6 = s_r4_rel.advance_to(0.006, observe=None)
        st_rel_6 = s_r4_rel.step_propulsion(seg_rel_6)
        assert set(st_rel_6.keys()) == {"cell_0", "cell_1"}
        with pytest.raises(ConfigError, match="live_session_historical_propulsion_unavailable"):
            s_r4_rel.step_propulsion(seg_sep_4)

    # Review 4 Audit Blockers 1-3 + Finding 4 regressions:
    # (1) Non-dividing late propulsion attachment at 4 ms: auto_trigger=False (1-step 0->4->6),
    #     auto_trigger=True (0 divisions), and 2-step 0->2->4->6 all give 0.0 nm on 0->4 ms and
    #     identical 0->6 ms travel, with sparse O(1) _boundary_snapshots.
    nd_totals: list[np.ndarray] = []
    for nd_mode in ("manual_1step", "auto_nodiv", "manual_2step"):
        with LiveMotorSession(spec_r4, propulsion=None) as s_nd:
            if nd_mode == "auto_nodiv":
                s_nd.set_division_thresholds(length_m=1.0, auto_trigger=True)
            if nd_mode == "manual_2step":
                seg_nd2 = s_nd.advance_to(0.002, observe=None)
            else:
                seg_nd2 = None
            seg_nd4 = s_nd.advance_to(0.004, observe=None)
            assert len(s_nd._boundary_snapshots) == 0
            s_nd.set_propulsion_couplings({"cell_0": gr0})
            assert len(s_nd._boundary_snapshots) == 1
            st_nd4_b = s_nd.step_propulsion(seg_nd4)
            assert np.array_equal(st_nd4_b["cell_0"].displacement_lab_m, np.zeros(3))
            assert np.array_equal(st_nd4_b["cell_0"].rotation_body_rad, np.zeros(3))
            if seg_nd2 is not None:
                assert s_nd.step_propulsion(seg_nd2) == {}
            seg_nd6 = s_nd.advance_to(0.006, observe=None)
            assert len(s_nd._boundary_snapshots) == 1
            st_nd4_a = s_nd.step_propulsion(seg_nd4)
            _assert_identical_propulsion_steps(st_nd4_b, st_nd4_a)
            st_nd6 = s_nd.step_propulsion(
                seg_nd6,
                positions={"cell_0": st_nd4_a["cell_0"].position_m},
                orientations={"cell_0": st_nd4_a["cell_0"].orientation},
            )
            assert float(np.linalg.norm(st_nd6["cell_0"].displacement_lab_m)) > 0.0
            nd_totals.append(
                st_nd4_a["cell_0"].displacement_lab_m + st_nd6["cell_0"].displacement_lab_m
            )
    np.testing.assert_allclose(nd_totals[0], nd_totals[1], rtol=0.0, atol=1e-22)
    np.testing.assert_allclose(nd_totals[0], nd_totals[2], rtol=0.0, atol=1e-22)

    # (2) Post-load_snapshot & cross-session non-dividing detach fail-closed (Blocker 3)
    #     + historical BodyPropulsionStep.mapping invariance after later port moves (Finding 4).
    snap_nd_det = tmp_path / "snap_r4_nondiv_detach"
    with (
        LiveMotorSession(spec_r4, propulsion={"cell_0": pm_init}) as s_det_a,
        LiveMotorSession(spec_r4, propulsion={"cell_0": pm_init}) as s_det_b,
    ):
        seg_det2 = s_det_a.advance_to(0.002, observe=None)
        st_det2_active = s_det_a.step_propulsion(seg_det2)
        s_det_a.set_propulsion_couplings({})
        assert s_det_a.step_propulsion(seg_det2) == {}
        s_det_a.advance_to(0.004, observe=None)
        assert s_det_a.step_propulsion(seg_det2) == {}
        s_det_a.save_snapshot(snap_nd_det)

        seg_b2 = s_det_b.advance_to(0.002, observe=None)
        st_b2_before = s_det_b.step_propulsion(seg_b2)
        s_det_b.advance_to(0.004, observe=None)
        s_det_b.set_port_positions({"p_1": (9.5e-6, 7.5e-6, 3.0e-6)})
        st_b2_after = s_det_b.step_propulsion(seg_b2)
        # Future port move of p_1 at 4 ms must not leak into seg_b2's mapping at 2 ms.
        _assert_identical_propulsion_steps(st_b2_before, st_b2_after)
        assert st_b2_after["cell_0"].mapping is not None
        assert st_b2_after["cell_0"].mapping.positions_m["p_1"] == tuple(center_r4)
        # Cross-session read of non-dividing seg_det2 fails closed.
        with pytest.raises(ConfigError, match="live_session_historical_propulsion_unavailable"):
            s_det_b.step_propulsion(seg_det2)
        assert float(np.linalg.norm(st_det2_active["cell_0"].displacement_lab_m)) > 0.0

    with LiveMotorSession.load_snapshot(snap_nd_det, propulsion=None) as s_det_rel:
        with pytest.raises(ConfigError, match="live_session_historical_propulsion_unavailable"):
            s_det_rel.step_propulsion(seg_det2)

    # (3) Sparse O(1) _boundary_snapshots across 200 steady non-dividing steps (Blocker 1).
    raw_sparse = _copy.deepcopy(raw_off)
    raw_sparse["execution"]["dt"] = 1e-4
    raw_sparse["execution"]["max_steps"] = 250
    raw_sparse["experiment"]["end_time"] = 0.022
    raw_sparse["experiment"]["observation_times"] = [0.0, 0.022]
    spec_sparse = parse_spec(raw_sparse)
    with LiveMotorSession(spec_sparse, propulsion={"cell_0": pm_init}) as s_sparse:
        s_sparse.set_division_thresholds(volume_pL=1e9, auto_trigger=True)
        for k_sp in range(1, 201):
            s_sparse.advance_to(k_sp * 1e-4, observe=None)
        assert len(s_sparse._boundary_snapshots) == 0
        assert len(s_sparse._boundary_times) == 0

    # Review Track 2 Finding 5: prescribed 2-event asymmetric divisions (2 ms, 4 ms) produce
    # identical division_history[*].split_work_pJ and division_records.npz regardless of caller
    # advance_to boundaries (6 ms vs 4 ms+6 ms vs 2 ms+4 ms+6 ms) and across snapshot/restart.
    raw_f5 = _copy.deepcopy(raw_off)
    raw_f5["experiment"]["end_time"] = 6e-3
    raw_f5["experiment"]["observation_times"] = [0.0, 2e-3, 4e-3, 6e-3]
    raw_f5["experiment"][msd_op_local.EVENTS_KEY] = [
        dict(
            time=2e-3,
            mother="cell_0",
            daughter="cell_1",
            volume_fraction=0.45,
            area_fraction=0.55,
            rotor_fraction=0.5,
        ),
        dict(
            time=4e-3,
            mother="cell_0",
            daughter="cell_2",
            volume_fraction=0.45,
            area_fraction=0.55,
            rotor_fraction=0.5,
        ),
    ]
    spec_f5 = parse_spec(raw_f5)
    with LiveMotorSession(spec_f5) as s5_one:
        seg5_one = s5_one.advance_to(6e-3, observe="all")
        assert seg5_one.observations is not None
        assert seg5_one.observations.times.tolist() == [0.0, 1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3]
        w5_one = [ev.split_work_pJ for ev in s5_one.division_history]
        s5_one.write_relations(tmp_path / "rel_f5_one")
    with LiveMotorSession(spec_f5) as s5_split:
        s5_split.advance_to(4e-3, observe=None)
        s5_split.save_snapshot(tmp_path / "snap_f5_4ms")
        s5_split.advance_to(6e-3, observe=None)
        w5_split = [ev.split_work_pJ for ev in s5_split.division_history]
        s5_split.write_relations(tmp_path / "rel_f5_split")
    with LiveMotorSession.load_snapshot(tmp_path / "snap_f5_4ms") as s5_res_meta:
        s5_res_meta.advance_to(6e-3, observe=None)
        w5_res_meta = [ev.split_work_pJ for ev in s5_res_meta.division_history]
        s5_res_meta.write_relations(tmp_path / "rel_f5_res_meta")
    (tmp_path / "snap_f5_4ms" / "live_division_meta.json").unlink()
    with LiveMotorSession.load_snapshot(tmp_path / "snap_f5_4ms") as s5_res_nometa:
        s5_res_nometa.advance_to(6e-3, observe=None)
        w5_res_nometa = [ev.split_work_pJ for ev in s5_res_nometa.division_history]
        s5_res_nometa.write_relations(tmp_path / "rel_f5_res_nometa")
    assert len(w5_one) == 2 and w5_one[0] > 0.0 and w5_one[1] > 0.0
    assert w5_one == w5_split == w5_res_meta == w5_res_nometa
    with np.load(tmp_path / "rel_f5_one" / "division_records.npz") as z5_one:
        t5_ref = z5_one["times"].copy()
        w5_ref = z5_one["division_split_work_pJ"].copy()
    for rel_sub in ("rel_f5_split", "rel_f5_res_meta", "rel_f5_res_nometa"):
        with np.load(tmp_path / rel_sub / "division_records.npz") as z5_cmp:
            assert np.array_equal(z5_cmp["times"], t5_ref)
            assert np.array_equal(z5_cmp["division_split_work_pJ"], w5_ref)
    i2 = int(np.searchsorted(t5_ref, 2e-3, side="left"))
    i4 = int(np.searchsorted(t5_ref, 4e-3, side="left"))
    assert float(w5_ref[i2 + 1, 0] - w5_ref[i2, 0]) == pytest.approx(w5_one[0], rel=0.0, abs=1e-15)
    assert float(w5_ref[i4 + 1, 0] - w5_ref[i4, 0]) == pytest.approx(w5_one[1], rel=0.0, abs=1e-15)

    # Review Track 2 Finding 4 live pre-commit guard: 0.004 pL rod (R = 0.75 um) with 25/75 split
    # raises ConfigError("live_session_rod_below_sphere_minimum") with atomic rollback across
    # divide_cell, evaluate_division_triggers, and auto_trigger, while exact sphere passes.
    r_f4 = 0.75e-6
    v_f4_pL = 0.004
    v_sph_f4_pL = (4.0 / 3.0) * math.pi * (r_f4**3) * 1e15
    raw_f4 = _copy.deepcopy(raw_off)
    for c_d in raw_f4["model"]["cells"]:
        sc_v = v_f4_pL / c_d["volume_pL"]
        c_d["volume_pL"] = v_f4_pL
        for s_k in c_d["initial_amount_fmol"]:
            c_d["initial_amount_fmol"][s_k] *= sc_v
        c_d["fixed_charge_equivalent_fmol"] = (c_d["initial_charge_C"] / CHARGE_PER_FMOL) - (
            c_d["initial_amount_fmol"]["K"] - c_d["initial_amount_fmol"]["Cl"]
        )
    for op in raw_f4["model"]["operators"]:
        if op["law"] == cg_op.LAW_ID:
            for c_decl in op["cells"]:
                c_decl["area_coupling"] = cg_op.AREA_COUPLING_ROD
                c_decl["radius_m"] = r_f4
    spec_f4 = parse_spec(raw_f4)
    with LiveMotorSession(spec_f4) as s_f4:
        s_f4.advance_to(1e-3, observe=None)
        for bad_f in (0.25, 0.75):
            with pytest.raises(ConfigError, match="live_session_rod_below_sphere_minimum"):
                s_f4.divide_cell("cell_0", volume_fraction=bad_f)
            assert s_f4.division_history == () and s_f4.active_cell_ids == ("cell_0",)
        s_f4.set_division_thresholds(volume_pL=0.003, volume_fraction=0.25, auto_trigger=True)
        with pytest.raises(ConfigError, match="live_session_rod_below_sphere_minimum"):
            s_f4.evaluate_division_triggers()
        assert s_f4.division_history == () and s_f4.active_cell_ids == ("cell_0",)
        with pytest.raises(ConfigError, match="live_session_rod_below_sphere_minimum"):
            s_f4.advance_to(2e-3, observe=None)
        assert s_f4.time == 1e-3 and s_f4.step_index == 1 and s_f4.division_history == ()
        s_f4.clear_division_thresholds()
        for sub_tol in (1e-12, 5e-13, 1e-14):
            f_sub_sph = (v_sph_f4_pL * (1.0 - sub_tol)) / v_f4_pL
            with pytest.raises(ConfigError, match="live_session_rod_below_sphere_minimum"):
                s_f4.divide_cell("cell_0", volume_fraction=f_sub_sph)
            assert s_f4.division_history == () and s_f4.active_cell_ids == ("cell_0",)
        f_sph_exact = v_sph_f4_pL / v_f4_pL
        res_sph = s_f4.divide_cell("cell_0", volume_fraction=f_sph_exact)
        assert res_sph.executed is True
        s_f4.advance_to(2e-3, observe=None)
        assert s_f4.active_cell_ids == ("cell_0", "cell_1")
