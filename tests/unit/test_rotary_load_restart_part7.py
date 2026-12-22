"""Part 7 of rotary-load / coupled-rotor Tier-3 suite (sharded from test_rotary_load_restart.py):
FR-65 Phase A1 cell growth Reference 3 moving-field live session/restart and general
rapid-binding sphere vs Decimal verification.
Kept in its own Tier-3 file so every shard finishes comfortably under the 1,800 s weekly
Tier-3 per-file cap and low RAM peak.
"""

import numpy as np

from cells.definitions.specs import parse_spec
from tests.unit.test_rotary_load_runs import same_state


def _cg_tier3_moving_motile_rod_world(
    *,
    dt: float = 1e-3,
    end_time: float = 0.010,
    with_continuum: bool = True,
    initial_drag_pN_nm_s_per_rad: float = 0.85,
    volume_rate_pL_per_s: float = 0.25,
    jit: bool = True,
):
    """Rod-shaped motile growing cell (R=0.5 um, L_0=2.0 um, area_coupling='rod_constant_radius')
    with cells.kind.rapid_proton_buffer@1, FR-89
    cells.species_reaction.reversible_saturable_detailed_balance@1 reaction,
    cells.cycle.ion_rotary_serial@1 proton motor + trapezoid heat,
    cells.operator.membrane_entity_state@1 + cells.operator.cell_growth@1, and optional Phase 2b
    moving buffered 3D continuum (4x4x4, 5 um spacing)."""
    import math

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import surface_imex as imex
    from cells.operators import cell_growth as cg_op
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import membrane_state as ms_op
    from cells.operators import species_reactions as sr

    ln10 = math.log(10.0)
    c0_mM = 1000.0
    r_rod = 0.5e-6
    l0_m = 2.0e-6
    v_cell = float((10.0 / 3.0) * math.pi * (r_rod**3) * 1e15)  # exact L_0 = 2.0 um spherocylinder
    a0_m2 = float(2.0 * math.pi * r_rod * l0_m)
    c0_F = 0.01 * a0_m2
    v_m0 = -0.100
    dx = 5.0e-6
    v_vox = float(1e15 * dx**3)  # 0.125 pL -> phi_vol(0) ~ 0.0105 << 0.10

    pk_b = 7.0
    kb = c0_mM * 10.0 ** (-pk_b)
    h_free_cell = c0_mM * 10.0 ** (-7.4)
    b_cell = 25.0
    h_tot_cell = h_free_cell + b_cell * h_free_cell / (h_free_cell + kb)

    h_free_ext = c0_mM * 10.0 ** (-6.4)
    b_ext = 2.0
    h_tot_ext = h_free_ext + b_ext * h_free_ext / (h_free_ext + kb)

    species = [
        dict(id="Na", valence=1, standard_mu_RT=0.0),
        dict(id="K", valence=1, standard_mu_RT=0.0),
        dict(id="Cl", valence=-1, standard_mu_RT=0.0),
        dict(id="H", valence=1, standard_mu_RT=0.0),
        dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-pk_b * ln10),
        dict(id="S", valence=0, standard_mu_RT=0.0),
        dict(id="P", valence=0, standard_mu_RT=-0.6),
    ]
    valences = {"Na": 1, "K": 1, "Cl": -1, "H": 1, "B": -1, "S": 0, "P": 0}
    cell_conc = {"Na": 10.0, "K": 140.0, "Cl": 20.0, "H": h_tot_cell, "B": b_cell, "S": 4.0, "P": 1.0}
    ext_conc = {"Na": 145.0, "K": 5.0, "Cl": 150.0, "H": h_tot_ext, "B": b_ext, "S": 0.5, "P": 0.5}

    q0_C = c0_F * v_m0
    q0_fmol = q0_C / CHARGE_PER_FMOL
    cell_amts = {s: cell_conc[s] * v_cell for s in valences}
    ext_vol = v_vox if with_continuum else 1.0
    ext_amts = {s: ext_conc[s] * ext_vol for s in valences}
    fixed_cell = q0_fmol - sum(valences[s] * cell_amts[s] for s in valences)
    fixed_ext = (-q0_fmol if with_continuum else 0.0) - sum(valences[s] * ext_amts[s] for s in valences)

    ops = [
        dict(law=ms_op.LAW_ID, populations=[]),
        dict(
            law=cg_op.LAW_ID,
            cells=[
                dict(
                    cell_id="cell_0",
                    area_coupling="rod_constant_radius",
                    radius_m=r_rod,
                    patches=[dict(membrane_id="mem_0", specific_capacitance_F_per_m2=c0_F / a0_m2)],
                )
            ],
            capacitance_accounting="dissipated_heat",
            max_dilute_volume_fraction=0.10,
        ),
        dict(
            law=sr.LAW_ID,
            standard_concentration_mM=c0_mM,
            species=[
                dict(id="S", moieties={"M": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
                dict(id="P", moieties={"M": 1}, standard_mu_RT=-0.6, catalogue=None, evidence=None),
            ],
            reactions=[
                dict(
                    id="fr89_metab",
                    sites={"cells": ["cell_0"]},
                    reactants={"S": 1},
                    products={"P": 1},
                    law=sr.PASSIVE_SATURABLE_LAW,
                    catalyst=None,
                    max_rate_mM_per_s=2.0,
                    denominator="common_modular",
                    affinity_share=1,
                    saturation_mM={"S": 2.0, "P": 2.0},
                    factors=[],
                )
            ],
        ),
    ]

    init_pos = [1.5 * dx, 0.5 * dx, 0.5 * dx]
    exp_extra = {
        cg_op.CONTROLS_KEY: [
            dict(
                cell_id="cell_0",
                schedule=[dict(time=0.0, volume_rate_pL_per_s=volume_rate_pL_per_s)],
            )
        ],
        sr.CONTROLS_KEY: [
            dict(reaction_id="fr89_metab", site=None, schedule=[dict(time=0.0, multiplier=1.0)])
        ],
    }

    if with_continuum:
        ops.append(
            dict(
                law=cfe.LAW_ID,
                overlap_mode="volume_partitioned",
                electrolyte=dict(
                    counter_ion="Cl",
                    background_ionic_strength_mM=150.0,
                    max_liquid_junction_V=1e-3,
                ),
                grid=dict(
                    shape=[4, 2, 2],
                    low_m=[0.0, 0.0, 0.0],
                    spacing_m=[dx, dx, dx],
                    boundaries={
                        "x_low": {"kind": "neumann"},
                        "x_high": {"kind": "neumann"},
                        "y_low": {"kind": "neumann"},
                        "y_high": {"kind": "neumann"},
                        "z_low": {"kind": "neumann"},
                        "z_high": {"kind": "neumann"},
                    },
                ),
                species=[
                    dict(
                        id="H",
                        diffusivity_m2_per_s=1.6e-9,
                        initial=dict(form="uniform", concentration_mM=h_tot_ext),
                        catalogue=None,
                        evidence=None,
                    ),
                    dict(
                        id="B",
                        diffusivity_m2_per_s=1.0e-10,
                        initial=dict(form="uniform", concentration_mM=b_ext),
                        catalogue=None,
                        evidence=None,
                    ),
                ],
                ports=[
                    dict(
                        id="p_0",
                        outside_node="port_0",
                        footprint=dict(law="trilinear"),
                        exchange_interval_steps=2,
                        initial_position_m=init_pos,
                    )
                ],
            )
        )
        exp_extra[cfe.TRAJECTORIES_KEY] = {
            "p_0": [dict(time=0.0, position_m=init_pos)]
        }

    buf_map = {"cell_0": ["B"], "port_0": ["B"]} if with_continuum else {"cell_0": ["B"]}
    model = dict(
        id=cs.MODEL_ID,
        inner_model="cells.model.resolved_pump_tissue@3",
        operators=ops,
        temperature_K=310.15,
        standard_concentration_mM=c0_mM,
        species=species,
        cells=[
            dict(
                id="cell_0",
                volume_pL=v_cell,
                initial_amount_fmol=cell_amts,
                fixed_charge_equivalent_fmol=fixed_cell,
                initial_charge_C=q0_C,
            )
        ],
        extracellular=[
            dict(
                id="port_0",
                volume_pL=ext_vol,
                initial_amount_fmol=ext_amts,
                fixed_charge_equivalent_fmol=fixed_ext,
                initial_charge_C=(-q0_C if with_continuum else 0.0),
                reservoir=(not with_continuum),
                boundary_potential_V=0.0,
            )
        ],
        closure=dict(
            law="cells.field_closure.resolved_capacitor_components_current_continuity@1",
            gauge_reference=("port_0" if with_continuum else None),
        ),
        membranes=[
            dict(
                id="mem_0",
                inside="cell_0",
                outside="port_0",
                area_m2=a0_m2,
                capacitance_F=c0_F,
                permeability_m_per_s=dict.fromkeys(valences, 0.0),
                law="cells.route.constant_field@1",
                pump=None,
                calcium_pump=None,
            )
        ],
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
            passive_routes.MODEL_KEY: [
                dict(
                    id="h_leak",
                    patch="mem_0",
                    law="cells.route.proton_constant_field_leak@1",
                    species="H",
                    permeability_m_per_s=1e-9,
                )
            ],
            transporter.MODEL_KEY: dict(
                populations=[
                    dict(
                        id="m0",
                        host="mem_0",
                        law=ion_rotary_serial.DECLARED_ID,
                        orientation={"N": "a"},
                        capacity_fmol_s=3.612854493341793e-5,
                        roles={"ion": "H"},
                        parameters=dict(
                            steps_per_turn=60,
                            intermediate_energy_kT=3.2,
                            inhibition_k_mM=6.7e-4,
                        ),
                        held_rows=[],
                        one_way=True,
                    )
                ],
                rotors=[
                    dict(
                        id="r0",
                        host="mem_0",
                        count=1,
                        drag=dict(value=initial_drag_pN_nm_s_per_rad, per="rad_per_s"),
                        turned_by="m0",
                    )
                ],
            ),
        },
    )

    n_steps = int(round(end_time / dt))
    return dict(
        schema_version=1,
        model=model,
        experiment=dict(
            end_time=end_time,
            observation_times=[0.0, end_time],
            membrane_controls=[dict(membrane_id="mem_0", schedule=[dict(time=0.0, availability=1.0)])],
            channel_controls=[],
            pump_controls=[],
            calcium_pump_controls=[],
            junction_controls=[],
            transporter_controls=[dict(transporter_id="m0", schedule=[dict(time=0.0, availability=1.0)])],
            **exp_extra,
        ),
        execution=dict(
            backend="cpu",
            solver=imex.ARS222_ID,
            field_solver="cells.solver.capacitive_reduction_gauged_damped_newton@2",
            precision="float64",
            dt=dt,
            max_steps=max(32, n_steps + 4),
            capacity=1,
            extracellular_capacity=1,
            membrane_capacity=1,
            edge_capacity=0,
            face_capacity=0,
            channel_capacity=0,
            max_trace_bytes=1 << 28,
            jit=jit,
            material_balance_atol_fmol=dict.fromkeys(valences, 1e-10),
        ),
    )


def test_cell_growth_moving_field_live_session_reference3_and_restart(tmp_path, monkeypatch):
    """FR-65 Phase A1 compiled Tier-3 verification (Design §4.3 Reference 3 + moving Phase 2b
    buffered continuum + FR-89 passive saturable reaction + flagellar rotor + LiveMotorSession):
    - Verifies n_device_checks <= 31 and row_checks='device' passing with 0 failures;
    - Verifies compile_count == 1 and row_checks_compile_count == 1 across online updates to
      growth_rates, drag (from spherocylinder_grand_resistance(L(t), R, eta)), propulsion, and
      port_positions via atomic LiveMotorSession.set_controls(...);
    - Verifies analytical Stokes drag scaling: R_eff(L(t)) increases strictly, |U/omega| decreases
      strictly, and engine omega(t) & BodyPropulsionState.linear_velocity_m_per_s match closed-form
      spherocylinder Stokes mobility & motor torque balance;
    - Verifies exact energy, two-plate charge (Q_c + Q_o == 0, 0 C electrode charge), growth,
      membrane entity, FR-89 reaction, rotor, and Phase 2b continuum closure (< 1e-12);
    - Verifies 0-ULP mid-run save_snapshot/load_snapshot continuation AND 0-ULP export_replay_spec
      offline run_windowed parity."""
    import math

    from cells.execution import live_session as ls
    from cells.execution import row_checks, runner
    from cells.execution.live_session import (
        LiveMotorSession,
        spherocylinder_grand_resistance,
    )
    from cells.execution.windows import WindowPolicy, run_windowed
    from cells.laws.electrochemistry import CHARGE_PER_FMOL, F as FARADAY, R as R_GAS
    from cells.laws.reactions import rapid_proton_buffer as rpb
    from cells.models import pump_composite_adapter as adapter
    from cells.operators import cell_growth as cg_op
    from cells.registry.models import get_model
    from scipy.optimize import brentq

    r_rod = 0.5e-6
    l0_m = 2.0e-6
    eta = 1.0e-3
    flagellar_blocks = {
        "rotor_ids": ("r0",),
        "R_BW": np.array([[0.0], [0.0], [-2.0e-15], [0.0], [0.0], [2.0e-21]], dtype=np.float64),
        "R_WW": np.array([[1.5e-21]], dtype=np.float64),
    }
    gr0 = spherocylinder_grand_resistance(l0_m, r_rod, eta, flagellar_blocks)
    r_eff0 = float(gr0.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0])

    # Growth volume rate chosen so rod elongates noticeably over [0, 0.010] while phi_vol << 0.10.
    v_add_per_um_pL = float(math.pi * (r_rod**2) * 1.0e-6 * 1e15)  # ~7.854e-4 pL per um
    v_rate_init = 200.0 * v_add_per_um_pL  # +0.4 um per 2 ms interval

    raw = _cg_tier3_moving_motile_rod_world(
        dt=1e-3,
        end_time=0.010,
        with_continuum=True,
        initial_drag_pN_nm_s_per_rad=r_eff0,
        volume_rate_pL_per_s=v_rate_init,
        jit=True,
    )
    spec = parse_spec(raw)
    model = get_model(spec.model)
    n_device_checks = len(model.inner.LEDGERS) + sum(len(op.LEDGERS) for op in model.operators)
    assert n_device_checks <= 31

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

    policy = WindowPolicy(window_steps=16, row_checks="device")
    snap_dir = tmp_path / "cg_live_snap_004"
    dx = 5.0e-6
    pos_cur = np.array([1.5 * dx, 0.5 * dx, 0.5 * dx], dtype=np.float64)

    r_eff_trace = [r_eff0]
    mv_z_trace = [float(gr0.propulsion_mobility()[0][2, 0])]
    lengths_trace = [l0_m]
    actions_after_snap = []
    prop_at_snap = None
    cur_gr = gr0
    cur_r_eff = r_eff0

    with LiveMotorSession(spec, policy=policy, propulsion={"cell_0": gr0}) as sess:
        assert sess.capabilities["growth"] is True
        assert sess.capabilities["ports"] is True
        assert sess.has_cell_growth is True

        rate_schedule = {0: 150.0 * v_add_per_um_pL, 1: 100.0 * v_add_per_um_pL, 2: 220.0 * v_add_per_um_pL, 3: 180.0 * v_add_per_um_pL}
        for k in range(5):
            t_target = (k + 1) * 0.002
            seg = sess.advance_to(t_target, observe="end")
            st = sess.checkpoint.state
            p_host = sess._host_layout
            sess_model = sess._model
            hst = sess_model.STATE_TYPE(*(np.asarray(v) for v in st))
            bal = sess_model.balances(hst, p_host)

            assert abs(float(bal["energy"])) < 1e-12
            assert abs(float(bal["field_grid_energy"])) < 1e-12
            assert float(np.max(np.abs(bal["field_material"]))) < 1e-13
            assert float(np.max(np.abs(bal["field_debit_sync"]))) < 1e-14
            assert float(np.max(np.abs(bal["growth_volume"]))) < 1e-14
            assert float(np.max(np.abs(bal["membrane_area_entity"]))) < 1e-24
            assert float(np.max(np.abs(bal["membrane_capacitance_entity"]))) < 1e-26
            assert float(np.max(np.abs(bal["rotor_turns"]))) < 1e-12
            assert float(np.max(np.abs(bal["rotor_energy"]))) < 1e-12

            # Two-plate charge conservation Q_c + Q_o == 0 and zero electrode charge.
            z_all = np.asarray(p_host.valence, dtype=np.float64).reshape(-1, 1)
            qc = np.asarray(p_host.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
                z_all * np.asarray(st.amount_increment), axis=0
            )
            qo = np.asarray(p_host.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
                z_all * np.asarray(st.extracellular_amount_increment), axis=0
            )
            assert float(np.max(np.abs(qc + qo))) <= 1e-25
            assert float(np.max(np.abs(st.electrode_charge_transferred_C))) == 0.0

            # Analytical Reference 3 check: omega(t) and U_z(t) match closed-form Stokes tensor!
            bp = seg.propulsion["cell_0"]
            mv_now, mo_now = cur_gr.propulsion_mobility()
            omega_now = float(bp.rotor_speed_rad_s[0])
            assert omega_now > 0.0
            np.testing.assert_allclose(
                bp.linear_velocity_m_per_s, mv_now @ bp.rotor_speed_rad_s, rtol=1e-14, atol=1e-24
            )
            np.testing.assert_allclose(
                bp.angular_velocity_rad_per_s, mo_now @ bp.rotor_speed_rad_s, rtol=1e-14, atol=1e-24
            )
            np.testing.assert_allclose(
                bp.body_frame_integrated_displacement_m,
                mv_now @ seg.extents.delta_rotor_angle_rad,
                rtol=1e-14,
                atol=1e-24,
            )
            # Independent closed-form analytical Reference 3 check: solve exact 1D steady-state
            # motor-torque / spherocylinder Stokes resistance balance using scipy.optimize.brentq!
            view_now = sess_model.view(p_host, hst, xp=np)
            phi_now = adapter.node_potentials(hst, view_now, xp=np)
            vm_now = float(adapter.patch_voltages(phi_now, view_now, xp=np)[0])
            c0_mM = 1000.0
            kb = c0_mM * 10.0 ** (-7.0)
            v_c_now = float(view_now.volume[0])
            v_o_now = float(view_now.extracellular_volume[0])
            n_c_now = np.asarray(p_host.amount_reference[:, 0]) + np.asarray(hst.amount_increment[:, 0])
            n_o_now = np.asarray(p_host.extracellular_amount_reference[:, 0]) + np.asarray(
                hst.extracellular_amount_increment[:, 0]
            )
            c_h_cell, ok_hc = rpb.free_proton(
                np.asarray([n_c_now[3] / v_c_now]),
                np.asarray([[n_c_now[4] / v_c_now]]),
                np.asarray([[kb]]),
                xp=np,
            )
            c_h_port, ok_ho = rpb.free_proton(
                np.asarray([n_o_now[3] / v_o_now]),
                np.asarray([[n_o_now[4] / v_o_now]]),
                np.asarray([[kb]]),
                xp=np,
            )
            assert bool(ok_hc[0]) and bool(ok_ho[0])
            cn_h, cp_h = float(c_h_cell[0]), float(c_h_port[0])
            temp_K = 310.15
            theta_step = 2.0 * math.pi / 60.0
            n_per_fmol = 6.02214076e8
            kbt_pN_nm = (R_GAS * temp_K / 6.02214076e23) * 1e21
            d_kT = math.log(cp_h / cn_h) - FARADAY * vm_now / (R_GAS * temp_K)
            e_int = 3.2
            u_mot = math.exp(0.5 * (d_kT - e_int))
            k_eff = 3.612854493341793e-5 / (1.0 + cn_h / 6.7e-4)

            def _motor_res(
                om,
                _th=theta_step,
                _r=cur_r_eff,
                _kbt=kbt_pN_nm,
                _u=u_mot,
                _e=e_int,
                _ke=k_eff,
                _d=d_kT,
                _nf=n_per_fmol,
            ):
                w_kT = _th * _r * om / _kbt
                denom = _u + 1.0 / _u + 1.0 + math.exp(w_kT - _e)
                j_net = _ke * _u * (1.0 - math.exp(-_d + w_kT)) / denom
                return om - _th * _nf * j_net

            om_hi = d_kT * kbt_pN_nm / (theta_step * cur_r_eff)
            omega_ref = float(brentq(_motor_res, 0.0, om_hi, xtol=1e-14, rtol=1e-13))
            u_z_ref = float(mv_now[2, 0] * omega_ref)
            assert abs(omega_now - omega_ref) <= 1e-11 * max(1.0, abs(omega_ref))
            assert abs(float(bp.linear_velocity_m_per_s[2]) - u_z_ref) <= 1e-11 * max(
                1e-18, abs(u_z_ref)
            )
            assert abs(
                float(bp.total_viscous_power_pJ_s) - 1e-9 * cur_r_eff * omega_now**2
            ) <= 1e-12 * max(1e-12, float(bp.total_viscous_power_pJ_s))

            # Active growth + FR-89 metabolism + dilute fraction guard.
            l_now = float(cg_op.cell_lengths_m(hst, p_host, xp=np)[0])
            assert l_now > lengths_trace[-1]
            lengths_trace.append(l_now)
            assert float(np.max(np.asarray(seg.observations.max_voxel_volume_fraction))) < 0.10
            assert abs(float(hst.reaction_extent_fmol[0])) > 0.0
            assert float(hst.reaction_dissipated_energy_pJ[0]) > 0.0

            if k == 4:
                break

            # Online spherocylinder hydrodynamic drag rescaling + swimming step + growth modulation!
            next_gr = spherocylinder_grand_resistance(l_now, r_rod, eta, flagellar_blocks)
            next_r_eff = float(next_gr.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0])
            next_mv_z = float(next_gr.propulsion_mobility()[0][2, 0])
            assert next_r_eff > r_eff_trace[-1]  # longer rod -> stiffer effective shaft drag
            assert abs(next_mv_z) < abs(mv_z_trace[-1])  # longer rod -> lower U / omega mobility
            r_eff_trace.append(next_r_eff)
            mv_z_trace.append(next_mv_z)

            # Advance 3D port position using body-frame swimming displacement (reflected in box).
            disp = np.asarray(bp.body_frame_integrated_displacement_m, dtype=np.float64)
            pos_raw = pos_cur + np.array([1.2e-6, 0.5e-6, 0.0]) + disp
            mapped = sess.map_port_positions({"p_0": pos_raw}, boundary_mode="grid_reflect")
            pos_cur = np.asarray(mapped.positions_m["p_0"], dtype=np.float64)

            next_rate = rate_schedule[k]
            sess.set_controls(
                drag={"r0": next_r_eff},
                propulsion={"cell_0": next_gr},
                port_positions={"p_0": pos_raw},
                boundary_mode="grid_reflect",
                growth_rates={"cell_0": {"volume_rate_pL_per_s": next_rate}},
            )
            cur_gr = next_gr
            cur_r_eff = next_r_eff

            if k == 1:
                sess.save_snapshot(snap_dir)
                prop_at_snap = {"cell_0": next_gr}
            elif k > 1:
                actions_after_snap.append(
                    dict(
                        t_target=(k + 1) * 0.002,
                        r_eff=next_r_eff,
                        gr=next_gr,
                        pos_raw=pos_raw.copy(),
                        rate=next_rate,
                    )
                )

        assert counts["rollout_lower"] == 1 and sess.compile_count == 1
        assert counts["checks_lower"] == 1 and sess.row_checks_compile_count == 1
        assert sess.row_checks_report is not None and sess.row_checks_report["host_decided"]["failed"] == 0
        assert ls.spherocylinder_body_resistance_si(lengths_trace[-1], r_rod, eta)[2, 2] > (
            ls.spherocylinder_body_resistance_si(l0_m, r_rod, eta)[2, 2]
        )
        end_live = sess.checkpoint.state
        replay_spec = sess.export_replay_spec(exact_grid=True)

    # 0-ULP offline replay parity!
    off_res = run_windowed(replay_spec, policy=policy)
    assert same_state(end_live, off_res.final.state)

    # 0-ULP mid-run save_snapshot / load_snapshot continuation parity!
    with LiveMotorSession.load_snapshot(snap_dir, policy=policy, propulsion=prop_at_snap) as reloaded:
        assert reloaded.step_index == 4
        assert reloaded.capabilities["growth"] is True
        for act in actions_after_snap:
            reloaded.advance_to(act["t_target"], observe=None)
            reloaded.set_controls(
                drag={"r0": act["r_eff"]},
                propulsion={"cell_0": act["gr"]},
                port_positions={"p_0": act["pos_raw"]},
                boundary_mode="grid_reflect",
                growth_rates={"cell_0": {"volume_rate_pL_per_s": act["rate"]}},
            )
        reloaded.advance_to(0.010, observe=None)
        end_reloaded = reloaded.checkpoint.state
    assert same_state(end_live, end_reloaded)


def test_cell_growth_general_rapid_binding_sphere_vs_decimal():
    """FR-65 Phase A1 Design §4.3 Reference 2b (Tier 3): general multi-ligand
    cells.binding.rapid_binding@1 (H, Mg, ATP) + isotropic_sphere growing V_0 -> 2 V_0, verified
    against an independent 80-digit Decimal 2D Newton equilibrium solver (< 1e-12 rel) and
    composite energy closure (< 1e-12 pJ)."""
    import decimal
    import math

    from cells.definitions import pump_composite_spec as cs
    from cells.laws.electrochemistry import R as R_GAS
    from cells.registry.models import get_model
    from tests.unit.test_pump_composite_writers import _cg_grounded_phase2b_world

    temp_K = 310.15
    T = 0.008
    v0_sph = 2e-3
    a0_sph = float((36.0 * math.pi) ** (1.0 / 3.0) * 1e-10 * (v0_sph ** (2.0 / 3.0)))
    raw_gen = _cg_grounded_phase2b_world(
        v_cell=v0_sph,
        area_m2=a0_sph,
        cap_F=0.01 * a0_sph,
        v_m0=-0.050,
        area_coupling="isotropic_sphere",
        volume_rate=v0_sph / T,
        buffered_general=True,
        with_continuum=False,
        dt=T,
        end_time=T,
    )
    spec_gen = parse_spec(raw_gen)
    model_gen = get_model(spec_gen.model)
    st_gen0, p_gen = model_gen.initial_values(spec_gen)
    ctrl_gen = cs.control_values(spec_gen, [0.0])
    ctrl_gen0 = type(ctrl_gen)(*(np.asarray(v)[0] for v in ctrl_gen))
    st_gen, ok_gen = model_gen._half_step(model_gen.operators[1], st_gen0, T, ctrl_gen0, p_gen, xp=np)
    assert bool(ok_gen)
    model_gen.check_values(st_gen, spec_gen, steps=[1], layout=p_gen)
    bal_gen = model_gen.balances(st_gen, p_gen)
    assert abs(float(bal_gen["energy"])) < 1e-12

    da_sph_ref = float(
        (36.0 * math.pi) ** (1.0 / 3.0) * 1e-10 * ((2.0 * v0_sph) ** (2.0 / 3.0) - v0_sph ** (2.0 / 3.0))
    )
    assert abs(float(st_gen.growth_inserted_area_m2[0]) - da_sph_ref) <= 1e-14 * da_sph_ref

    with decimal.localcontext() as ctx:
        ctx.prec = 80
        D = decimal.Decimal
        dRT = D("1e-3") * D(repr(R_GAS)) * D(repr(temp_K))
        d_kh = D(1000) * (D(10) ** D("-6.5"))
        d_kmg = D(1000) * (D(10) ** D("-4.0"))
        n_ref = [D(repr(float(p_gen.amount_reference[i, 0]))) for i in range(5)]
        d_nu = n_ref[0] + n_ref[1]
        d_nh, d_nmg, d_natp = n_ref[2], n_ref[3], n_ref[4]

        def dec_gen_feq(dv_str):
            dv = D(dv_str)
            ht, mgt, bt = d_nh / dv, d_nmg / dv, d_natp / dv
            h, m = D("1e-4"), D("1.0")
            for _ in range(80):
                P = D(1) + h / d_kh + m / d_kmg
                f1 = h + bt * (h / d_kh) / P - ht
                f2 = m + bt * (m / d_kmg) / P - mgt
                j11 = D(1) + bt * (D(1) / d_kh) * (D(1) + m / d_kmg) / (P * P)
                j12 = -bt * (h / d_kh) * (D(1) / d_kmg) / (P * P)
                j21 = -bt * (m / d_kmg) * (D(1) / d_kh) / (P * P)
                j22 = D(1) + bt * (D(1) / d_kmg) * (D(1) + h / d_kh) / (P * P)
                det = j11 * j22 - j12 * j21
                dh = (j22 * f1 - j12 * f2) / det
                dm = (-j21 * f1 + j11 * f2) / det
                h -= dh
                m -= dm
                if abs(dh) <= D("1e-70") * abs(h) and abs(dm) <= D("1e-70") * abs(m):
                    break
            P = D(1) + h / d_kh + m / d_kmg
            ln = decimal.Decimal.ln
            return dRT * (
                d_nu * (ln(D(1) / dv) - D(1))
                + d_nh * ln(h)
                - dv * h
                + d_nmg * ln(m)
                - dv * m
                + d_natp * (ln(d_natp / dv) - D(1) - ln(P))
            )

        w_gen_dec = float(dec_gen_feq(repr(2.0 * v0_sph)) - dec_gen_feq(repr(v0_sph)))

    assert abs(float(st_gen.growth_volume_work_pJ[0]) - w_gen_dec) <= 1e-12 * abs(w_gen_dec)


def test_tier3_physical_contact_box_buffered_device_checks_and_live_session():
    """Change 3 Tier-3 compiled verification (~65 s cold; single buffered+rotor XLA compile reused
    by LiveMotorSession): physical 2 um cube contact across 2 um vs 1 um meshes (V_contact = 8e-3 pL,
    K_exch=2 mid-interval rows, row_checks='device' with host_decided.failed == 0), plus end-to-end
    LiveMotorSession.set_port_positions / advance_to / sample_field_at 0-ULP parity and non-periodic
    box wall-margin refusals."""
    import jax
    import pytest

    jax.config.update("jax_enable_x64", True)

    from cells.definitions import pump_composite_spec as cs
    from cells.definitions.specs import ConfigError
    from cells.execution.live_session import LiveMotorSession
    from cells.execution.windows import WindowPolicy, run_windowed
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.operators import continuum_field_exchange as cfe
    from cells.registry.models import get_model
    from tests.unit.test_species_exchange import _fr84_phase2b_raw

    def _buf_box_raw(shape_m, dx_m):
        raw_b = _fr84_phase2b_raw(
            buffered_outside=True,
            buffered_cell=False,
            n_cells=1,
            overlap_mode="volume_partitioned",
            grid_shape=shape_m,
            spacing_m=dx_m,
            d_h=0.0,
            d_b=0.0,
            leak_perm=1e-6,
            with_rotor=True,
            k_exch=2,
            dt=1e-3,
            n_steps=4,
            initial_positions=[[3e-6, 3e-6, 3e-6]],
        )
        v_c = 8e-3  # 2 um cube in pL
        v_cell_b = 1e-3
        area_b = 1e-12
        cap_b = 1e-14
        v_m0 = -0.060
        q_cell = cap_b * v_m0 / CHARGE_PER_FMOL
        val_b = {s["id"]: s["valence"] for s in raw_b["model"]["species"]}
        c_cell_node = raw_b["model"]["cells"][0]
        old_vc_b = float(c_cell_node["volume_pL"])
        c_cell_node["volume_pL"] = v_cell_b
        c_cell_node["initial_amount_fmol"] = {
            k: v * (v_cell_b / old_vc_b) for k, v in c_cell_node["initial_amount_fmol"].items()
        }
        c_cell_node["fixed_charge_equivalent_fmol"] = q_cell - sum(
            val_b[s] * c_cell_node["initial_amount_fmol"][s] for s in val_b
        )
        c_cell_node["initial_charge_C"] = cap_b * v_m0
        ext_b = raw_b["model"]["extracellular"][0]
        old_ve_b = float(ext_b["volume_pL"])
        ext_b["volume_pL"] = v_c
        ext_b["initial_amount_fmol"] = {
            k: v * (v_c / old_ve_b) for k, v in ext_b["initial_amount_fmol"].items()
        }
        ext_b["fixed_charge_equivalent_fmol"] = -q_cell - sum(
            val_b[s] * ext_b["initial_amount_fmol"][s] for s in val_b
        )
        ext_b["initial_charge_C"] = -cap_b * v_m0
        raw_b["model"]["membranes"][0]["area_m2"] = area_b
        raw_b["model"]["membranes"][0]["capacitance_F"] = cap_b
        cfe_b = next(o for o in raw_b["model"]["operators"] if o["law"] == cfe.LAW_ID)
        cfe_b["ports"][0]["footprint"] = {"law": "box", "size_m": 2e-6}
        raw_b["execution"]["jit"] = True
        return raw_b

    # Host 2 um reference trajectory
    sp_b2 = parse_spec(_buf_box_raw((3, 3, 3), (2e-6, 2e-6, 2e-6)))
    m2 = get_model(sp_b2.model)
    st2, p2 = m2.initial_values(sp_b2)
    dt_h = float(sp_b2.execution.dt)
    n_st = round(float(sp_b2.experiment.end_time) / dt_h)
    ctrls2 = cs.control_values(sp_b2, [round(k * dt_h, 10) for k in range(n_st + 1)])
    rows2 = [st2]
    for k in range(n_st):
        ctrl = m2.CONTROL_TYPE(*(np.asarray(v)[k] for v in ctrls2))
        cur = st2
        for op in m2.events:
            cur, ok_e = op.event(cur, ctrl, p2, xp=np)
            assert bool(ok_e)
        for op in m2.splits:
            cur, ok_h1 = m2._half_step(op, cur, 0.5 * dt_h, ctrl, p2, xp=np)
            assert bool(ok_h1)
        moved, ok_in = m2.inner.imex_step(
            m2.inner.inner_state(cur),
            dt_h,
            m2.control_view(ctrl, cur, p2, xp=np),
            m2.view(p2, cur, xp=np),
            xp=np,
        )
        assert bool(ok_in)
        cur = cur._replace(**moved._asdict())
        for op in reversed(m2.splits):
            cur, ok_h2 = m2._half_step(op, cur, 0.5 * dt_h, ctrl, p2, xp=np)
            assert bool(ok_h2)
        st2 = cur
        rows2.append(st2)
    hist2 = m2.STATE_TYPE(*(np.stack([getattr(r, f) for r in rows2], axis=0) for f in m2.STATE_TYPE._fields))
    diag2 = m2.check_values(hist2, sp_b2, steps=np.arange(len(rows2)), layout=p2)

    # Compiled 1 um mesh with row_checks='device' and K_exch=2 mid-interval checks
    sp_b1 = parse_spec(_buf_box_raw((6, 6, 6), (1e-6, 1e-6, 1e-6)))
    wins_b1 = []
    rw_b1 = run_windowed(sp_b1, WindowPolicy(2, "full", "device"), sink=wins_b1.append)
    assert rw_b1.resources["row_checks"]["host_decided"]["failed"] == 0
    b1_rows_amt = np.concatenate(
        [wins_b1[0].history.amount_increment, wins_b1[1].history.amount_increment[1:]], axis=0
    )
    b1_rows_samp = np.concatenate(
        [
            wins_b1[0].history.field_sampled_concentration_mM,
            wins_b1[1].history.field_sampled_concentration_mM[1:],
        ],
        axis=0,
    )
    b1_rows_deb = np.concatenate(
        [wins_b1[0].history.field_debited_fmol, wins_b1[1].history.field_debited_fmol[1:]], axis=0
    )
    b1_rows_qst = np.concatenate(
        [
            wins_b1[0].history.field_stencil_dissipated_energy_pJ,
            wins_b1[1].history.field_stencil_dissipated_energy_pJ[1:],
        ],
        axis=0,
    )
    assert np.allclose(b1_rows_amt, hist2.amount_increment, rtol=1e-12, atol=1e-15)
    assert np.allclose(b1_rows_samp, hist2.field_sampled_concentration_mM, rtol=1e-12, atol=1e-15)
    assert np.allclose(b1_rows_deb, hist2.field_debited_fmol, rtol=1e-12, atol=1e-15)
    assert float(np.max(np.abs(b1_rows_qst))) <= 1e-30
    assert float(np.max(np.abs(hist2.field_stencil_dissipated_energy_pJ))) == 0.0
    assert np.isclose(
        rw_b1.diagnostics["max_energy_balance_error_pJ"],
        diag2["max_energy_balance_error_pJ"],
        rtol=1e-10,
        atol=1e-14,
    )
    assert diag2["max_energy_balance_error_pJ"] < 2e-11
    assert rw_b1.diagnostics["max_energy_balance_error_pJ"] < 2e-11
    assert diag2["max_field_grid_energy_error_pJ"] < 1e-12
    assert rw_b1.diagnostics["max_field_grid_energy_error_pJ"] < 1e-12

    # LiveMotorSession reusing the exact compiled runner above: set_port_positions + advance_to + sample_field_at
    raw_ls = _buf_box_raw((6, 6, 6), (1e-6, 1e-6, 1e-6))
    cfe_ls = next(o for o in raw_ls["model"]["operators"] if o["law"] == cfe.LAW_ID)
    cfe_ls["species"][0]["initial"] = {
        "form": "linear_gradient",
        "base_mM": 5e-4,
        "gradient_mM_per_m": [1e2, 0.0, 0.0],
    }
    sp_ls = parse_spec(
        {
            **raw_ls,
            "model": {
                **raw_ls["model"],
                "extracellular": [
                    {
                        **raw_ls["model"]["extracellular"][0],
                        "initial_amount_fmol": {
                            **raw_ls["model"]["extracellular"][0]["initial_amount_fmol"],
                            "H": (5e-4 + 1e2 * 3e-6) * 8e-3,
                        },
                        "fixed_charge_equivalent_fmol": (
                            raw_ls["model"]["extracellular"][0]["fixed_charge_equivalent_fmol"]
                            + raw_ls["model"]["extracellular"][0]["initial_amount_fmol"]["H"]
                            - (5e-4 + 1e2 * 3e-6) * 8e-3
                        ),
                    }
                ],
            },
        }
    )
    sess = LiveMotorSession(
        sp_ls,
        policy=WindowPolicy(2, "full", "device"),
        live_direction=False,
        live_resistance=False,
        live_drag=False,
    )
    cand_pos = {"p_0": (2.5e-6, 3.0e-6, 3.0e-6)}
    prev_samp = sess.sample_field_at(cand_pos)
    sess.advance_to(2e-3, observe="end")
    sess.set_port_positions(cand_pos)
    seg_after = sess.advance_to(4e-3, observe="end")
    assert np.allclose(
        seg_after.field_readout.sampled_concentration_mM,
        prev_samp.sampled_concentration_mM,
        rtol=1e-4,
    )
    prev_at_4 = sess.sample_field_at({"p_0": (3.5e-6, 3.0e-6, 3.0e-6)})
    st_cur = type(sess._checkpoint.state)(*(np.asarray(v) for v in sess._checkpoint.state))
    ctrl_ls = sess._model.CONTROL_TYPE(
        *(
            np.asarray([[3.5e-6, 3.0e-6, 3.0e-6]])
            if f == "field_port_anchor_position_m"
            else np.asarray([[0.0, 0.0, 0.0]])
            if f == "field_port_velocity_m_per_s"
            else np.asarray([float(sess.time)])
            if f == "field_port_anchor_time_s"
            else np.asarray(v[0])
            for f, v in zip(sess._model.CONTROL_TYPE._fields, sess._base_change_controls, strict=True)
        )
    )
    st_ev, ok_ev = sess._field_op.event(st_cur, ctrl_ls, sess._host_layout, xp=np)
    assert bool(ok_ev)
    assert np.array_equal(
        prev_at_4.sampled_concentration_mM, np.asarray(st_ev.field_sampled_concentration_mM)
    )
    with pytest.raises(ConfigError, match="non-periodic physical box footprint wall margin"):
        sess.sample_field_at({"p_0": (0.4e-6, 3.0e-6, 3.0e-6)})
    with pytest.raises(ConfigError, match="non-periodic physical box footprint wall margin"):
        sess.set_port_positions({"p_0": (0.4e-6, 3.0e-6, 3.0e-6)})
