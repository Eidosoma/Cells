"""Part 10 of rotary-load / coupled-rotor Tier-3 suite (sharded from test_rotary_load_restart.py):
FR-65/FR-73 Phase B2 Reference 5 online moving-slot division lineage compiled verification.
Kept in its own Tier-3 file so every shard finishes comfortably under the 1,800 s weekly
Tier-3 per-file cap and low RAM peak.
"""

import numpy as np

from cells.definitions.specs import parse_spec
from tests.unit.test_rotary_load_runs import same_state


def _msd_reference5_world(
    *,
    l0_m: float = 3.2e-6,
    l_dorm_m: float = 2.2e-6,
    r_rod: float = 0.5e-6,
    initial_drag_pN_nm_s_per_rad: float = 1.0,
    volume_rate_pL_per_s: float = 0.19634954084936207,
    dt: float = 1e-3,
    end_time: float = 0.024,
    k_exch: int = 2,
    jit: bool = True,
):
    """Build Design §4.3 Reference 5 N_max=4 compiled dividing motile-rod world:
    1 founder (cell_0, N_r=4) + 3 dormant slots (cell_1..cell_3) on a 4x2x1 buffered trilinear
    increment-storage continuum grid with cell_growth@1 (rod_constant_radius), moving_slot_division@1,
    cells.operator.membrane_entity_state@1, cells.kind.rapid_proton_buffer@1, and ion_rotary_serial@1 rotors
    (N_r splits 4 -> (2,2) -> (1,1,1,1) cleanly)."""
    import math

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import surface_imex as imex
    from cells.operators import cell_growth as cg_op
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import membrane_state as ms_op
    from cells.operators import moving_slot_division as msd_op

    c0_mM = 1000.0
    ln10 = math.log(10.0)
    cm = 0.01
    v_m0 = -0.060
    dx = 6.0e-6
    v_vox = float(1e15 * (dx**3))  # 0.216 pL (even 4 cells in 1 voxel stay < 0.06 < 0.10)

    def _rod_v_a(length_m: float) -> tuple[float, float]:
        v_m3 = math.pi * (r_rod**2) * (length_m - 2.0 * r_rod) + (4.0 / 3.0) * math.pi * (r_rod**3)
        return float(v_m3 * 1e15), float(2.0 * math.pi * r_rod * length_m)

    v_founder, a_founder = _rod_v_a(l0_m)
    v_dorm, a_dorm = _rod_v_a(l_dorm_m)

    pk_b = 7.0
    kb = c0_mM * 10.0 ** (-pk_b)
    h_cell0 = c0_mM * 10.0 ** (-7.4)
    h_out0 = c0_mM * 10.0 ** (-6.4)
    b_cell0 = 25.0
    b_out0 = 1.0
    h_tot_cell = h_cell0 + b_cell0 * h_cell0 / (h_cell0 + kb)
    h_tot_out = h_out0 + b_out0 * h_out0 / (h_out0 + kb)

    species = [
        dict(id="K", valence=1, standard_mu_RT=0.0),
        dict(id="Cl", valence=-1, standard_mu_RT=0.0),
        dict(id="H", valence=1, standard_mu_RT=0.0),
        dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-pk_b * ln10),
    ]
    valences = dict(K=1, Cl=-1, H=1, B=-1)
    cell_conc = dict(K=140.0, Cl=20.0, H=h_tot_cell, B=b_cell0)
    ext_conc = dict(K=140.0, Cl=140.0, H=h_tot_out, B=b_out0)

    n_slots = 4
    center_pos = [2.0 * dx, 1.0 * dx, 0.5 * dx]
    cells_list, ext_list, mem_list, mem_ctrls = [], [], [], []
    growth_cells, growth_ctrls = [], []
    t_pops, t_rotors, t_ctrls, r_ctrls = [], [], [], []
    buf_map = {}
    cap_single = 3.612854493341793e-5

    for i in range(n_slots):
        is_dormant = i >= 1
        cid, oid, mid = f"cell_{i}", f"port_{i}", f"mem_{i}"
        v_i, a_i = (v_dorm, a_dorm) if is_dormant else (v_founder, a_founder)
        l_i = l_dorm_m if is_dormant else l0_m
        c_i = cm * a_i
        qi = 0.0 if is_dormant else c_i * v_m0
        c_amts = {s: cell_conc[s] * v_i for s in valences}
        o_amts = {s: ext_conc[s] * v_vox for s in valences}
        fix_c = (qi / CHARGE_PER_FMOL) - sum(valences[s] * c_amts[s] for s in valences)
        fix_o = (-qi / CHARGE_PER_FMOL) - sum(valences[s] * o_amts[s] for s in valences)

        cells_list.append(
            dict(
                id=cid,
                volume_pL=v_i,
                initial_amount_fmol=c_amts,
                fixed_charge_equivalent_fmol=fix_c,
                initial_charge_C=qi,
            )
        )
        ext_list.append(
            dict(
                id=oid,
                volume_pL=v_vox,
                initial_amount_fmol=o_amts,
                fixed_charge_equivalent_fmol=fix_o,
                initial_charge_C=-qi,
                reservoir=False,
                boundary_potential_V=0.0,
            )
        )
        mem_list.append(
            dict(
                id=mid,
                inside=cid,
                outside=oid,
                area_m2=a_i,
                capacitance_F=c_i,
                permeability_m_per_s=dict.fromkeys(valences, 0.0),
                law="cells.route.constant_field@1",
                pump=None,
                calcium_pump=None,
            )
        )
        mem_ctrls.append(dict(membrane_id=mid, schedule=[dict(time=0.0, availability=1.0)]))
        growth_cells.append(
            dict(
                cell_id=cid,
                area_coupling=cg_op.AREA_COUPLING_ROD,
                radius_m=r_rod,
                initial_length_m=l_i,
                patches=[dict(membrane_id=mid, specific_capacitance_F_per_m2=cm)],
            )
        )
        growth_ctrls.append(
            dict(
                cell_id=cid,
                schedule=[dict(time=0.0, volume_rate_pL_per_s=volume_rate_pL_per_s)],
            )
        )
        n_r_i = 1 if is_dormant else 4
        t_pops.append(
            dict(
                id=f"m_{i}",
                host=mid,
                law=ion_rotary_serial.DECLARED_ID,
                orientation={"N": "a"},
                capacity_fmol_s=float(n_r_i) * cap_single,
                roles={"ion": "H"},
                parameters=dict(
                    steps_per_turn=60,
                    intermediate_energy_kT=3.2,
                    inhibition_k_mM=6.7e-4,
                ),
                held_rows=[],
                one_way=True,
            )
        )
        t_rotors.append(
            dict(
                id=f"r_{i}",
                host=mid,
                count=n_r_i,
                drag=dict(value=initial_drag_pN_nm_s_per_rad, per="rad_per_s"),
                turned_by=f"m_{i}",
            )
        )
        t_ctrls.append(dict(transporter_id=f"m_{i}", schedule=[dict(time=0.0, availability=1.0)]))
        r_ctrls.append(
            dict(
                rotor_id=f"r_{i}",
                direction=[dict(time=0.0, direction=1)],
                drag=[dict(time=0.0, drag=initial_drag_pN_nm_s_per_rad)],
            )
        )
        buf_map[cid] = ["B"]
        buf_map[oid] = ["B"]

    ops = [
        dict(law=ms_op.LAW_ID, populations=[]),
        dict(
            law=cg_op.LAW_ID,
            capacitance_accounting=cg_op.CAP_MODE_WORK,
            max_dilute_volume_fraction=0.10,
            cells=growth_cells,
        ),
        dict(
            law=msd_op.LAW_ID,
            dormant_cells=[f"cell_{i}" for i in range(1, n_slots)],
            rotor_split_mode="integer",
            allow_nonmotile_daughter=False,
        ),
        dict(
            law=cfe.LAW_ID,
            overlap_mode="volume_partitioned",
            grid=dict(
                shape=[4, 2, 1],
                storage_mode="increment",
                low_m=[0.0, 0.0, 0.0],
                spacing_m=[dx, dx, dx],
                boundaries=dict.fromkeys(
                    ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high"),
                    dict(kind="neumann"),
                ),
            ),
            electrolyte=dict(
                counter_ion="Cl",
                background_ionic_strength_mM=140.0,
                max_liquid_junction_V=1e-3,
            ),
            species=[
                dict(
                    id="H",
                    diffusivity_m2_per_s=1.6e-9,
                    initial=dict(form="uniform", concentration_mM=h_tot_out),
                    catalogue=None,
                    evidence=None,
                ),
                dict(
                    id="B",
                    diffusivity_m2_per_s=1e-10,
                    initial=dict(form="uniform", concentration_mM=b_out0),
                    catalogue=None,
                    evidence=None,
                ),
                dict(
                    id="K",
                    diffusivity_m2_per_s=1e-10,
                    initial=dict(form="uniform", concentration_mM=ext_conc["K"]),
                    catalogue=None,
                    evidence=None,
                ),
            ],
            ports=[
                dict(
                    id=f"p_{i}",
                    outside_node=f"port_{i}",
                    footprint=dict(law="trilinear"),
                    exchange_interval_steps=k_exch,
                    initial_position_m=center_pos,
                )
                for i in range(n_slots)
            ],
        ),
    ]

    n_steps = int(round(end_time / dt))
    return dict(
        schema_version=1,
        model=dict(
            id=cs.MODEL_ID,
            inner_model="cells.model.resolved_pump_tissue@3",
            operators=ops,
            temperature_K=310.15,
            standard_concentration_mM=c0_mM,
            species=species,
            cells=cells_list,
            extracellular=ext_list,
            closure=dict(
                law="cells.field_closure.resolved_capacitor_components_current_continuity@1",
                gauge_references=[f"port_{i}" for i in range(n_slots)],
            ),
            membranes=mem_list,
            channels=[],
            junctions=[],
            faces=[],
            heat_bookings={transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
            **{
                proton_buffer.MODEL_KEY: [
                    dict(
                        read_id=proton_buffer.KIND_ID,
                        proton_row="H",
                        buffers=buf_map,
                        k_on_per_mM_s={"B": 1e9},
                    )
                ],
                transporter.MODEL_KEY: dict(populations=t_pops, rotors=t_rotors),
            },
        ),
        experiment=dict(
            end_time=end_time,
            observation_times=[0.0, 0.006, 0.014, 0.020, end_time],
            membrane_controls=mem_ctrls,
            channel_controls=[],
            pump_controls=[],
            calcium_pump_controls=[],
            junction_controls=[],
            transporter_controls=t_ctrls,
            **{
                transporter.ROTOR_SCHEDULE_KEY: r_ctrls,
                cg_op.CONTROLS_KEY: growth_ctrls,
                msd_op.EVENTS_KEY: [],
                cfe.TRAJECTORIES_KEY: {
                    f"p_{i}": [dict(time=0.0, position_m=center_pos)] for i in range(n_slots)
                },
            },
        ),
        execution=dict(
            backend="cpu",
            solver=imex.ARS222_ID,
            field_solver="cells.solver.capacitive_reduction_gauged_damped_newton@2",
            precision="float64",
            dt=dt,
            max_steps=max(32, n_steps + 4),
            capacity=n_slots,
            extracellular_capacity=n_slots,
            membrane_capacity=n_slots,
            edge_capacity=0,
            face_capacity=0,
            channel_capacity=0,
            max_trace_bytes=1 << 28,
            jit=jit,
            material_balance_atol_fmol=dict.fromkeys(valences, 1e-10),
        ),
    )


def test_live_motor_session_moving_slot_division_reference5_compiled(monkeypatch, tmp_path):
    """FR-65/FR-73 Phase B2 compiled Tier-3 Reference 5 verification:
    N_max=4 (1 founder + 3 dormant) motile rods growing & dividing across 3 generations
    (1 -> 2 at t=0.004 -> 4 simultaneous at t=0.012 -> 5th trigger slots_exhausted at t=0.020)
    with dynamic GrandResistanceCoupling expansion, buffered increment-storage trilinear
    continuum, cells.kind.rapid_proton_buffer@1, WindowPolicy(window_steps=8, row_checks='device'), jit=True:
    1) compile_count == 1, row_checks_compile_count == 1, len(DEVICE_CHECKS) <= 31, 0 host failures;
    2) All ledgers closed (< 1e-12 energy/field/rotor, < 1e-14 material/growth/division, < 1e-25 charge);
    3) session.write_relations(tmp_path) passes cells.relations@2 validation with exact 7 lives
       (0:0 -> 0:1, 0:2 -> 0:3, 0:4 & 1:1, 1:2), parent_of, occupies, division_split_work_pJ
       record pointer, and status='incomplete' / incomplete_reason='slots_exhausted';
    4) export_replay_spec offline iter_windows reproduces 0-ULP bitwise-identical final state;
    5) Mid-run save_snapshot (at t=0.006 after gen-1, before gen-2) + LiveMotorSession.load_snapshot
       reproduces 0-ULP bitwise-identical continuation through simultaneous gen-2 division and
       slots_exhausted (zero D239 continuity bypass) plus byte-identical relations@2 tables."""
    import json
    import math

    from cells.definitions.specs import ConfigError
    from cells.execution import row_checks, runner
    from cells.execution.live_session import (
        LiveMotorSession,
        PropulsionMobilityCoupling,
        spherocylinder_grand_resistance,
    )
    from cells.execution.windows import WindowPolicy, iter_windows
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.records import relations as rel
    from cells.registry.models import get_model

    r_rod = 0.5e-6
    eta = 1.0e-3
    l0_m = 3.2e-6
    l_div_m = 4.0e-6

    def _make_propulsion(rid: str, length_m: float):
        # Aspect ratio p = L / (2*R) stays strictly >= 2.0 across all generations.
        assert length_m >= 2.0 * (2.0 * r_rod)
        return spherocylinder_grand_resistance(
            length_m,
            r_rod,
            eta,
            {
                "rotor_ids": (rid,),
                "R_BW": np.array([[0.0], [0.0], [-2.0e-15], [0.0], [0.0], [2.0e-21]], dtype=np.float64),
                "R_WW": np.array([[1.5e-21]], dtype=np.float64),
            },
        )

    def _prop_factory(_cid, *, volume_pL, area_m2, length_m, rotor_ids, coupling_id, is_daughter):
        return _make_propulsion(rotor_ids[0], float(length_m))

    gr0 = _make_propulsion("r_0", l0_m)
    r_eff0 = float(gr0.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0])
    v_add_per_um_pL = float(math.pi * (r_rod**2) * 1.0e-6 * 1e15)
    v_rate = 250.0 * v_add_per_um_pL  # +0.5 um per 2 ms exchange interval

    raw = _msd_reference5_world(
        l0_m=l0_m,
        l_dorm_m=2.2e-6,
        r_rod=r_rod,
        initial_drag_pN_nm_s_per_rad=r_eff0,
        volume_rate_pL_per_s=v_rate,
        dt=1e-3,
        end_time=0.024,
        k_exch=2,
        jit=True,
    )
    spec = parse_spec(raw)
    model_base = get_model(spec.model)
    assert any(
        type(o).__name__ == "DormantIncrementBufferedContinuumFieldExchange"
        for o in model_base.operators
    )
    assert len(model_base.DEVICE_CHECKS) <= 31

    counts = {"rollout_lower": 0, "checks_lower": 0}
    orig_rollout = runner._compiled_window_rollout
    orig_checks = row_checks._compiled_window_checks

    class _CountingJit:
        def __init__(self, target, key):
            self._target = target
            self._key = key

        def lower(self, *args, **kwargs):
            counts[self._key] += 1
            return self._target.lower(*args, **kwargs)

    monkeypatch.setattr(runner, "_compiled_window_rollout", _CountingJit(orig_rollout, "rollout_lower"))
    monkeypatch.setattr(
        row_checks, "_compiled_window_checks", _CountingJit(orig_checks, "checks_lower")
    )

    def _assert_same_compiled_steps(st_a, st_b):
        assert set(st_a.keys()) == set(st_b.keys())
        for bid_k in st_a:
            a, b = st_a[bid_k], st_b[bid_k]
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

    policy = WindowPolicy(window_steps=8, row_checks="device")
    snap_dir = tmp_path / "ref5_snap_006"
    rel_dir = tmp_path / "ref5_rel_full"
    rel_dir_res = tmp_path / "ref5_rel_resumed"

    with LiveMotorSession(spec, policy=policy, propulsion={"cell_0": gr0}) as sess:
        assert len(sess._model.DEVICE_CHECKS) <= 31
        assert sess.capabilities["division"] is True
        assert sess.active_cell_ids == ("cell_0",)
        assert sess.dormant_cell_ids == ("cell_1", "cell_2", "cell_3")

        sess.set_division_thresholds(
            length_m=l_div_m,
            volume_fraction=0.5,
            area_fraction=0.5,
            rotor_fraction=0.5,
            separation_axis=(1.0, 0.0, 0.0),
            propulsion_factory=_prop_factory,
            auto_trigger=True,
        )

        # Stage 1: advance to t=0.006 -> Gen-1 divides at t=0.004 (1 -> 2) and executes on [0.004, 0.006].
        seg1 = sess.advance_to(0.006, observe="end")
        assert sess.status == "active"
        assert sess.active_cell_ids == ("cell_0", "cell_1")
        assert sess.dormant_cell_ids == ("cell_2", "cell_3")
        assert len(sess.division_history) == 1
        assert abs(sess.division_history[0].time - 0.004) < 1e-15
        assert set(sess.propulsion_couplings.keys()) == {"cell_0", "cell_1"}
        pr2 = sess.propulsion_readout()
        assert set(pr2.keys()) == {"cell_0", "cell_1"}
        assert all(float(pr2[b].total_viscous_power_pJ_s) > 0.0 for b in ("cell_0", "cell_1"))
        steps2 = sess.step_propulsion(seg1)
        assert set(steps2.keys()) == {"cell_0", "cell_1"}
        # Review 3 Finding 1 (compiled CPU JAX Gen-1): equal split preserves pre-split z travel
        # identically whether starting position is omitted or passed explicitly.
        steps2_ex = sess.step_propulsion(seg1, positions={"cell_0": (12e-6, 6e-6, 3e-6)})
        assert float(steps2["cell_0"].position_m[2]) > 3e-6
        np.testing.assert_allclose(
            steps2["cell_0"].position_m[2], steps2["cell_1"].position_m[2], rtol=0.0, atol=1e-18
        )
        np.testing.assert_allclose(
            steps2["cell_0"].position_m, steps2_ex["cell_0"].position_m, rtol=0.0, atol=1e-18
        )
        np.testing.assert_allclose(
            steps2["cell_1"].position_m, steps2_ex["cell_1"].position_m, rtol=0.0, atol=1e-18
        )
        np.testing.assert_allclose(
            0.5 * (steps2["cell_0"].position_m + steps2["cell_1"].position_m)[0],
            12e-6,
            rtol=0.0,
            atol=1e-18,
        )

        # Save mid-run snapshot AFTER Gen-1 executed, BEFORE Gen-2 simultaneous division!
        sess.save_snapshot(snap_dir)
        prop_at_006 = dict(sess.propulsion_couplings)

        # Stage 2: advance to t=0.014 -> Gen-2 simultaneous division at t=0.012 (2 -> 4) & execute!
        seg2 = sess.advance_to(0.014, observe="end")
        assert sess.status == "active"
        assert sess.active_cell_ids == ("cell_0", "cell_1", "cell_2", "cell_3")
        assert sess.dormant_cell_ids == ()
        assert len(sess.division_history) == 3
        assert abs(sess.division_history[1].time - 0.012) < 1e-15
        assert abs(sess.division_history[2].time - 0.012) < 1e-15
        assert set(sess.propulsion_couplings.keys()) == {"cell_0", "cell_1", "cell_2", "cell_3"}
        pr4 = sess.propulsion_readout()
        assert set(pr4.keys()) == {"cell_0", "cell_1", "cell_2", "cell_3"}
        assert all(float(pr4[b].total_viscous_power_pJ_s) > 0.0 for b in pr4)
        steps4 = sess.step_propulsion(seg2)
        assert set(steps4.keys()) == {"cell_0", "cell_1", "cell_2", "cell_3"}
        # Review 3 Finding 1 (compiled CPU JAX Gen-2 2->4): all 4 descendants inherit pre-split z.
        steps4_chain = sess.step_propulsion(
            seg2,
            positions={
                "cell_0": steps2["cell_0"].position_m,
                "cell_1": steps2["cell_1"].position_m,
            },
            orientations={
                "cell_0": steps2["cell_0"].orientation,
                "cell_1": steps2["cell_1"].orientation,
            },
        )
        for bid_g2 in ("cell_1", "cell_2", "cell_3"):
            np.testing.assert_allclose(
                steps4["cell_0"].position_m[2],
                steps4[bid_g2].position_m[2],
                rtol=0.0,
                atol=1e-16,
            )
            np.testing.assert_allclose(
                steps4_chain["cell_0"].position_m[2],
                steps4_chain[bid_g2].position_m[2],
                rtol=0.0,
                atol=1e-16,
            )
        for bstep in steps4.values():
            assert np.allclose(bstep.orientation.T @ bstep.orientation, np.eye(3), atol=1e-12)
        # Review 4 Audit Blockers 1 & 4 (compiled CPU JAX): sparse boundary history (only 2
        # division timestamps) and 0-ULP replay of seg1 at 14 ms without Gen-2 port leaks.
        assert len(sess._boundary_snapshots) == 2
        steps2_replay = sess.step_propulsion(seg1)
        _assert_same_compiled_steps(steps2, steps2_replay)

        # Stage 3: advance toward t=0.024 -> 5th division trigger at t=0.020 hits slots_exhausted!
        seg3 = sess.advance_to(0.024, observe="end")
        assert sess.status == "incomplete"
        assert sess.incomplete_reason == "slots_exhausted"
        assert abs(sess.time - 0.020) < 1e-15
        assert sess.step_index == 20
        assert len(seg3.divisions) == 1 and seg3.divisions[0].incomplete_reason == "slots_exhausted"
        assert sess.compile_count == 1
        assert sess.row_checks_compile_count == 1
        assert counts["rollout_lower"] == 1
        assert counts["checks_lower"] == 1
        rc_rep = sess.row_checks_report
        assert rc_rep is not None and rc_rep["windows"] == 10
        assert sum(rc_rep["host_decided"].values()) == 0

        # Verify all ledgers closed at pre-division slots_exhausted boundary.
        m_full = sess._model
        p_full = sess._host_layout
        st_full = m_full.STATE_TYPE(*(np.asarray(v) for v in sess.checkpoint.state))
        bal = m_full.balances(st_full, p_full)
        assert abs(float(bal["energy"])) < 1e-12
        assert abs(float(bal["field_grid_energy"])) < 1e-12
        assert float(np.max(np.abs(bal["total"]))) < 1e-14
        assert float(np.max(np.abs(bal["charge"]))) < 1e-25
        assert float(np.max(np.abs(bal["growth_volume"]))) < 1e-14
        assert float(np.max(np.abs(bal["membrane_area_entity"]))) < 1e-24
        assert float(np.max(np.abs(bal["membrane_capacitance_entity"]))) < 1e-26
        assert float(np.max(np.abs(bal["division_material_split"]))) < 1e-14
        assert float(np.max(np.abs(bal["division_geometry_split"]))) < 1e-14
        assert float(np.max(np.abs(bal["field_material"]))) < 1e-13
        assert float(np.max(np.abs(bal["field_debit_sync"]))) < 1e-14
        assert float(np.max(np.abs(bal["rotor_turns"]))) < 1e-12
        assert float(np.max(np.abs(bal["rotor_energy"]))) < 1e-12

        view_f = m_full.view(p_full, st_full, xp=np)
        assert [int(v) for v in st_full.division_active_cell_mask] == [1, 1, 1, 1]
        assert [float(v) for v in view_f.rotor_count] == [1.0, 1.0, 1.0, 1.0]
        assert all(float(v) > 0.0 for v in st_full.rotor_angle_rad)
        z_col = np.asarray(p_full.valence, dtype=np.float64).reshape(-1, 1)
        qc_f = np.asarray(view_f.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
            z_col * np.asarray(st_full.amount_increment), axis=0
        )
        qo_f = np.asarray(view_f.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
            z_col * np.asarray(st_full.extracellular_amount_increment), axis=0
        )
        assert float(np.max(np.abs(qc_f + qo_f))) < 1e-25

        # Export cells.relations@2 and validate with relations.read(..., files=True).
        desc_full = sess.write_relations(rel_dir)
        assert desc_full["format"] == rel.FORMAT_V2
        loaded_desc, loaded_tables = rel.read(rel_dir, files=True)
        assert loaded_desc["format"] == "cells.relations@2"
        lives_by_id = {lf.id: lf for lf in loaded_tables["lives"]}
        assert set(lives_by_id.keys()) == {
            "carrier:0_0",
            "carrier:0_1",
            "carrier:0_2",
            "carrier:0_3",
            "carrier:0_4",
            "carrier:1_1",
            "carrier:1_2",
        }
        assert sum(1 for lf in loaded_tables["lives"] if lf.end_reason == "divided") == 3
        assert sum(1 for lf in loaded_tables["lives"] if lf.end_reason == "censored") == 4
        assert lives_by_id["carrier:0_0"].birth_kind == "founder"
        assert lives_by_id["carrier:0_1"].parent == "carrier:0_0"
        assert lives_by_id["carrier:0_2"].parent == "carrier:0_0"
        assert lives_by_id["carrier:0_3"].parent == "carrier:0_1"
        assert lives_by_id["carrier:0_4"].parent == "carrier:0_1"
        assert lives_by_id["carrier:1_1"].parent == "carrier:0_2"
        assert lives_by_id["carrier:1_2"].parent == "carrier:0_2"
        assert len([e for e in loaded_tables["edges"] if e.relation == "parent_of"]) == 6
        assert len([e for e in loaded_tables["edges"] if e.relation == "occupies"]) == 7
        sup_edges = [e for e in loaded_tables["edges"] if e.relation == "supplies"]
        assert len(sup_edges) == 3
        assert all(e.weight_record == "division_split_work_pJ" for e in sup_edges)
        status_doc = json.loads((rel_dir / "session_status.json").read_text())
        assert status_doc["status"] == "incomplete"
        assert status_doc["incomplete_reason"] == "slots_exhausted"
        assert len(status_doc["slot_continuations"]) == 3

        replay_spec = sess.export_replay_spec()

    # Verify offline export_replay_spec 0-ULP bitwise parity via iter_windows (compiled CPU JAX).
    replay_wins = list(iter_windows(replay_spec, policy))
    assert all(w.row_checks.decided_by == "device" and not w.row_checks.failing for w in replay_wins)
    st_rep = replay_wins[-1].final.state
    assert replay_wins[-1].final.step_index == 20
    assert same_state(st_full, st_rep)
    for fname in type(st_full)._fields:
        assert (
            np.asarray(getattr(st_full, fname)).tobytes()
            == np.asarray(getattr(st_rep, fname)).tobytes()
        ), f"Reference 5 offline replay byte mismatch in {fname}"

    # Verify mid-run save_snapshot (t=0.006) + load_snapshot 0-ULP continuation through Gen-2 &
    # slots_exhausted (zero D239 continuity bypass) + compile_count == 1 + byte-identical relations!
    counts["rollout_lower"] = 0
    counts["checks_lower"] = 0
    with LiveMotorSession.load_snapshot(snap_dir, policy=policy, propulsion=prop_at_006) as resumed:
        assert resumed.status == "active"
        assert resumed.active_cell_ids == ("cell_0", "cell_1")
        assert resumed.dormant_cell_ids == ("cell_2", "cell_3")
        assert len(resumed.division_history) == 1
        # Review 4 Audit Blocker 3 (compiled CPU JAX): pre-reload segment fails closed.
        try:
            resumed.step_propulsion(seg1)
            raise AssertionError("Expected pre-reload historical segment read to fail closed")
        except ConfigError as exc:
            assert "live_session_historical_propulsion_unavailable" in str(exc)
        resumed.set_division_thresholds(
            length_m=l_div_m,
            volume_fraction=0.5,
            area_fraction=0.5,
            rotor_fraction=0.5,
            separation_axis=(1.0, 0.0, 0.0),
            propulsion_factory=_prop_factory,
            auto_trigger=True,
        )
        resumed.advance_to(0.014, observe="end")
        assert resumed.active_cell_ids == ("cell_0", "cell_1", "cell_2", "cell_3")
        resumed.advance_to(0.024, observe="end")
        assert resumed.status == "incomplete"
        assert resumed.incomplete_reason == "slots_exhausted"
        assert resumed.step_index == 20
        assert resumed.compile_count == 1
        assert resumed.row_checks_compile_count == 1
        assert counts["rollout_lower"] == 1
        assert counts["checks_lower"] == 1
        st_res = resumed.checkpoint.state
        assert same_state(st_full, st_res)
        for fname in type(st_full)._fields:
            assert (
                np.asarray(getattr(st_full, fname)).tobytes()
                == np.asarray(getattr(st_res, fname)).tobytes()
            ), f"Reference 5 restart byte mismatch in {fname}"
        resumed.write_relations(rel_dir_res)
        assert (rel_dir / "relations.json").read_bytes() == (
            rel_dir_res / "relations.json"
        ).read_bytes()
        with (
            np.load(rel_dir / "relations.npz") as z_full,
            np.load(rel_dir_res / "relations.npz") as z_res,
        ):
            assert set(z_full.files) == set(z_res.files)
            for k_arr in z_full.files:
                assert z_full[k_arr].tobytes() == z_res[k_arr].tobytes()

    # Review 3 Finding 2 + Review 4 Finding 4 (compiled CPU JAX): propulsion first attached at
    # 4 ms division yields 0.0 displacement and 2 um separation on 0->4 ms, identical 1-call
    # (0->6 ms) vs 2-call (0->4->6 ms) travel, and 0-ULP identical repeated reads of the saved
    # 0->4 ms segment before and after advancing to 6 ms across BOTH manual and automatic paths.
    pm_nondiv_probe = PropulsionMobilityCoupling(
        rotor_ids=("r_0",),
        linear_m_per_rad=((0.0,), (0.0,), (1.0e-7,)),
        angular_per_rad=((0.0,), (0.0,), (0.1,)),
    )
    with (
        LiveMotorSession(spec, policy=policy, propulsion=None) as s_f2_one,
        LiveMotorSession(spec, policy=policy, propulsion=None) as s_f2_two,
        LiveMotorSession(spec, policy=policy, propulsion=None) as s_f4_man,
    ):
        for s_f2, auto_flag in ((s_f2_one, True), (s_f2_two, True), (s_f4_man, False)):
            s_f2.set_division_thresholds(
                length_m=l_div_m,
                volume_fraction=0.5,
                area_fraction=0.5,
                rotor_fraction=0.5,
                separation_axis=(1.0, 0.0, 0.0),
                separation_m=2.0e-6,
                propulsion_factory=_prop_factory,
                auto_trigger=auto_flag,
            )
        seg_f2_6 = s_f2_one.advance_to(0.006, observe=None)
        st_f2_6 = s_f2_one.step_propulsion(seg_f2_6)

        seg_f2_4 = s_f2_two.advance_to(0.004, observe=None)
        st_f2_4 = s_f2_two.step_propulsion(seg_f2_4)
        seg_f2_46 = s_f2_two.advance_to(0.006, observe=None)
        st_f2_4_replay = s_f2_two.step_propulsion(seg_f2_4)
        _assert_same_compiled_steps(st_f2_4, st_f2_4_replay)
        st_f2_46 = s_f2_two.step_propulsion(
            seg_f2_46,
            positions={k: v.position_m for k, v in st_f2_4.items()},
            orientations={k: v.orientation for k, v in st_f2_4.items()},
        )

        # Manual threshold division at 4 ms: first verify non-dividing late-propulsion attach
        # yields 0.0 nm on compiled CPU JAX (Blocker 2), then divide & read 0->4 ms twice.
        seg_m4 = s_f4_man.advance_to(0.004, observe=None)
        assert len(s_f4_man._boundary_snapshots) == 0
        s_f4_man.set_propulsion_couplings({"cell_0": pm_nondiv_probe})
        st_m4_nondiv = s_f4_man.step_propulsion(seg_m4)
        assert np.array_equal(st_m4_nondiv["cell_0"].displacement_lab_m, np.zeros(3))
        assert np.array_equal(st_m4_nondiv["cell_0"].rotation_body_rad, np.zeros(3))
        s_f4_man.set_propulsion_couplings({})
        divs_m4 = s_f4_man.evaluate_division_triggers()
        assert len(divs_m4) == 1 and divs_m4[0].executed is True
        st_m4_before = s_f4_man.step_propulsion(seg_m4)
        seg_m46 = s_f4_man.advance_to(0.006, observe=None)
        assert len(s_f4_man._boundary_snapshots) == 1
        st_m4_after = s_f4_man.step_propulsion(seg_m4)
        _assert_same_compiled_steps(st_m4_before, st_m4_after)
        _assert_same_compiled_steps(st_f2_4, st_m4_after)
        st_m46 = s_f4_man.step_propulsion(
            seg_m46,
            positions={k: v.position_m for k, v in st_m4_after.items()},
            orientations={k: v.orientation for k, v in st_m4_after.items()},
        )
        assert s_f4_man.compile_count == 1
        assert s_f4_man.row_checks_compile_count == 1

        for st_4_chk, st_46_chk in ((st_f2_4_replay, st_f2_46), (st_m4_after, st_m46)):
            np.testing.assert_allclose(
                float(st_4_chk["cell_1"].position_m[0] - st_4_chk["cell_0"].position_m[0]),
                2.0e-6,
                rtol=0.0,
                atol=1e-18,
            )
            for bid_f2 in ("cell_0", "cell_1"):
                assert np.array_equal(st_4_chk[bid_f2].displacement_lab_m, np.zeros(3))
                assert float(np.linalg.norm(st_f2_6[bid_f2].displacement_lab_m)) > 0.0
                np.testing.assert_allclose(
                    st_f2_6[bid_f2].displacement_lab_m,
                    st_4_chk[bid_f2].displacement_lab_m + st_46_chk[bid_f2].displacement_lab_m,
                    rtol=1e-14,
                    atol=1e-22,
                )
                np.testing.assert_allclose(
                    st_f2_6[bid_f2].position_m,
                    st_46_chk[bid_f2].position_m,
                    rtol=1e-14,
                    atol=1e-22,
                )
                np.testing.assert_allclose(
                    st_f2_6[bid_f2].orientation,
                    st_46_chk[bid_f2].orientation,
                    rtol=1e-14,
                    atol=1e-15,
                )
