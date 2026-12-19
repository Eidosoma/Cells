"""Part 9 of rotary-load / coupled-rotor Tier-3 suite (sharded from test_rotary_load_restart.py):
FR-65/FR-73 Phase B1 moving-slot division compiled growth/buffer/FR-89 rotor symmetric and
asymmetric verification.
Kept in its own Tier-3 file so every shard finishes comfortably under the 1,800 s weekly
Tier-3 per-file cap and low RAM peak.
"""

import numpy as np

from cells.definitions.specs import parse_spec
from tests.unit.test_rotary_load_runs import same_state


def _msd_tier3_compiled_world(
    *,
    events: list[dict],
    rotor_split_mode: str = "integer",
    mismatch_carriers: list[dict] | None = None,
    port_positions: list[list[float]] | None = None,
    port_trajectories: dict | None = None,
    volume_rate_pL_per_s: float = 0.08,
    dt: float = 1e-3,
    end_time: float = 0.010,
    k_exch: int = 2,
    jit: bool = True,
):
    """Build a compiled 2-slot (1 founder + 1 dormant) Tier-3 dividing motile-rod world combining:
    - cells.operator.membrane_entity_state@1 (with @3 Kv1.5 voltage-gated channels),
    - cells.operator.cell_growth@1 (elongating_rod),
    - cells.operator.moving_slot_division@1 (RotaryMovingSlotDivision),
    - cells.operator.local_species_reactions@1 (FR-89 reversible_saturable_detailed_balance@1),
    - cells.operator.continuum_field_exchange@1 (Phase 2b buffered trilinear volume_partitioned),
    - cells.kind.rapid_proton_buffer@1 (v1),
    - cells.kind.transporter@1 (ion_rotary_serial@1, N_r = 2 on founder, trapezoid heat)."""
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
    from cells.operators import species_reactions as sr

    c0_mM = 1000.0
    ln10 = math.log(10.0)
    r_rod = 0.5e-6
    l0_m = 3.0e-6
    v_cell_m3 = math.pi * (r_rod**2) * (l0_m - 2.0 * r_rod) + (4.0 / 3.0) * math.pi * (r_rod**3)
    v_cell = float(v_cell_m3 * 1e15)  # ~2.094e-3 pL (0.4 * v_cell > hemisphere caps)
    a0_m2 = float(2.0 * math.pi * r_rod * l0_m)
    cm = 0.01
    c0_F = cm * a0_m2
    v_m0 = -0.060
    q0_C = c0_F * v_m0

    dx = 5.0e-6
    v_vox = float(1e15 * (dx**3))  # 0.125 pL (phi_vol ~ 0.01 << 0.10)

    pk_b = 7.0
    kb = c0_mM * 10.0 ** (-pk_b)
    h_cell0 = c0_mM * 10.0 ** (-7.4)
    h_out0 = c0_mM * 10.0 ** (-6.4)
    b_cell0 = 25.0
    b_out0 = 1.0
    h_tot_cell = h_cell0 + b_cell0 * h_cell0 / (h_cell0 + kb)
    h_tot_out = h_out0 + b_out0 * h_out0 / (h_out0 + kb)

    species = [
        dict(id="Na", valence=1, standard_mu_RT=0.0),
        dict(id="K", valence=1, standard_mu_RT=0.0),
        dict(id="Cl", valence=-1, standard_mu_RT=0.0),
        dict(id="H", valence=1, standard_mu_RT=0.0),
        dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-pk_b * ln10),
        dict(id="S", valence=0, standard_mu_RT=0.0),
        dict(id="P_prod", valence=0, standard_mu_RT=-1.5),
    ]
    valences = dict(Na=1, K=1, Cl=-1, H=1, B=-1, S=0, P_prod=0)
    cell_conc = dict(Na=10.0, K=140.0, Cl=20.0, H=h_tot_cell, B=b_cell0, S=2.5, P_prod=0.5)
    ext_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=h_tot_out, B=b_out0, S=2.0, P_prod=0.5)

    cells_list = []
    ext_list = []
    mem_list = []
    ch_list = []
    ch_pops = []
    ch_ctrls = []
    mem_ctrls = []
    growth_cells = []
    growth_ctrls = []
    t_pops = []
    t_rotors = []
    t_ctrls = []
    buf_map = {}

    cap_single = 3.612854493341793e-5
    for i in range(2):
        is_dormant = i == 1
        cid, oid, mid, chid = f"cell_{i}", f"port_{i}", f"mem_{i}", f"ch_k_{i}"
        qi = 0.0 if is_dormant else q0_C
        v_i = 0.5 * v_cell if is_dormant else v_cell
        a_i = 0.5 * a0_m2 if is_dormant else a0_m2
        c_i = 0.5 * c0_F if is_dormant else c0_F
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
        ch_list.append(
            dict(
                id=chid,
                membrane_id=mid,
                kinetic_law="cells.channel.kv1p5_mh@1",
                permeant_ions=[dict(species_id="K", relative_permeability=1.0)],
                max_permeability_m_per_s=1e-11,
                abundance=1.0,
                initial_gate=[0.25, 0.8] if not is_dormant else [0.0, 0.0],
            )
        )
        ch_pops.append(
            dict(
                channel_id=chid,
                functional_unit="Kv",
                catalogue=None,
                reference_density_per_m2=1e13,
            )
        )
        ch_ctrls.append(dict(channel_id=chid, schedule=[dict(time=0.0, availability=1.0)]))
        l_i = float(
            2.0 * r_rod + (v_i * 1e-15 - (4.0 / 3.0) * math.pi * (r_rod**3)) / (math.pi * (r_rod**2))
        )
        growth_cells.append(
            dict(
                cell_id=cid,
                area_coupling="rod_constant_radius",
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

        n_r_i = 1 if is_dormant else 2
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
                drag=dict(value=1.0, per="rad_per_s"),
                turned_by=f"m_{i}",
            )
        )
        t_ctrls.append(dict(transporter_id=f"m_{i}", schedule=[dict(time=0.0, availability=1.0)]))
        buf_map[cid] = ["B"]
        buf_map[oid] = ["B"]

    if port_positions is None:
        port_positions = [[1.5 * dx, 0.5 * dx, 0.5 * dx], [2.5 * dx, 0.5 * dx, 0.5 * dx]]
    if port_trajectories is None:
        port_trajectories = {
            f"p_{i}": [dict(time=0.0, position_m=port_positions[i])] for i in range(2)
        }

    div_decl = dict(
        law=msd_op.LAW_ID,
        dormant_cells=["cell_1"],
        rotor_split_mode=rotor_split_mode,
        allow_nonmotile_daughter=False,
    )
    if mismatch_carriers is not None:
        div_decl["mismatch_carriers"] = mismatch_carriers

    ops = [
        dict(law=ms_op.LAW_ID, populations=ch_pops),
        dict(
            law=cg_op.LAW_ID,
            capacitance_accounting="electromechanical_work",
            max_dilute_volume_fraction=0.10,
            cells=growth_cells,
        ),
        div_decl,
        dict(
            law=sr.LAW_ID,
            standard_concentration_mM=c0_mM,
            species=[
                dict(id="S", moieties={"M": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
                dict(
                    id="P_prod",
                    moieties={"M": 1},
                    standard_mu_RT=-1.5,
                    catalogue=None,
                    evidence=None,
                ),
            ],
            reactions=[
                dict(
                    id="fr89_metab",
                    sites={"cells": ["cell_0", "cell_1"]},
                    reactants={"S": 1},
                    products={"P_prod": 1},
                    law=sr.PASSIVE_SATURABLE_LAW,
                    catalyst=None,
                    max_rate_mM_per_s=2.0,
                    denominator="common_modular",
                    affinity_share=1,
                    saturation_mM={"S": 1.5, "P_prod": 1.0},
                    factors=[],
                )
            ],
        ),
        dict(
            law=cfe.LAW_ID,
            overlap_mode="volume_partitioned",
            grid=dict(
                shape=[4, 1, 1],
                low_m=[0.0, 0.0, 0.0],
                spacing_m=[dx, dx, dx],
                boundaries=dict.fromkeys(
                    ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high"),
                    dict(kind="neumann"),
                ),
            ),
            electrolyte=dict(
                counter_ion="Cl",
                background_ionic_strength_mM=150.0,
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
                dict(
                    id="S",
                    diffusivity_m2_per_s=5e-10,
                    initial=dict(form="uniform", concentration_mM=ext_conc["S"]),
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
                    initial_position_m=port_positions[i],
                )
                for i in range(2)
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
                gauge_references=["port_0", "port_1"],
            ),
            membranes=mem_list,
            channels=ch_list,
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
            observation_times=[0.0, 0.002, 0.004, end_time],
            membrane_controls=mem_ctrls,
            channel_controls=ch_ctrls,
            pump_controls=[],
            calcium_pump_controls=[],
            junction_controls=[],
            transporter_controls=t_ctrls,
            **{
                cg_op.CONTROLS_KEY: growth_ctrls,
                msd_op.EVENTS_KEY: events,
                sr.CONTROLS_KEY: [
                    dict(reaction_id="fr89_metab", site=None, schedule=[dict(time=0.0, multiplier=1.0)])
                ],
                cfe.TRAJECTORIES_KEY: port_trajectories,
            },
        ),
        execution=dict(
            backend="cpu",
            solver=imex.ARS222_ID,
            field_solver="cells.solver.capacitive_reduction_gauged_damped_newton@2",
            precision="float64",
            dt=dt,
            max_steps=max(32, n_steps + 4),
            capacity=2,
            extracellular_capacity=2,
            membrane_capacity=2,
            edge_capacity=0,
            face_capacity=0,
            channel_capacity=2,
            max_trace_bytes=1 << 28,
            jit=jit,
            material_balance_atol_fmol=dict.fromkeys(valences, 1e-10),
        ),
    )


def test_moving_slot_division_compiled_growth_buffer_fr89_rotor_symmetric_and_asymmetric(
    monkeypatch,
    tmp_path,
):
    """FR-65/FR-73 Phase B1 compiled Tier-3 verification:
    Full 5-operator + proton_buffer + coupled ion_rotary_serial@1 rotor stack under
    jit=True and WindowPolicy(window_steps=8, row_checks='device'):
    1) Verifies n_device_checks <= 31 and compile_count == 1 (rollout_lower == 1, checks_lower == 1);
    2) Symmetric division (f = a = 0.5, integer 2 -> (1, 1) and continuous 2 -> (1.0, 1.0) splits):
       exact energy/material/charge/growth/membrane/division/field/rotor closure (< 1e-12) AND
       post-division daughter trajectory equality (|V_m1 - V_m2| < 1e-13 V, |pH_1 - pH_2| < 1e-13,
       |omega_1 - omega_2| < 1e-12 rad/s, |L_1 - L_2| < 1e-18 m) with dormant FR-89 reaction
       strictly zero before awakening and active afterwards;
    3) Asymmetric division (f = 0.4, a = 0.6, mismatch_carriers=[K, Cl], continuous rotor_fraction=0.6):
       row_checks='device' passes with 0 failures and all ledgers close (< 1e-12)."""
    from cells.execution import row_checks, runner
    from cells.execution.windows import WindowPolicy, iter_windows
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.registry.models import get_model

    dx = 5.0e-6
    # Place founder port_0 and dormant port_1 at the exact mirror plane x=2.0*dx of the 4x1x1
    # Neumann grid before division (t in [0, 0.004]), so dormant port_1 has zero stencil leak while
    # dormant and the 3D grid stays exact mirror-symmetric; at t=0.004 both daughters awaken at
    # x=2.0*dx (sigma=0.5) and swim apart symmetrically (2.0 -> 1.2*dx vs 2.0 -> 2.8*dx)!
    sym_pos = [[2.0 * dx, 0.5 * dx, 0.5 * dx], [2.0 * dx, 0.5 * dx, 0.5 * dx]]
    sym_traj = {
        "p_0": [
            dict(time=0.0, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
            dict(time=0.004, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
            dict(time=0.010, position_m=[1.2 * dx, 0.5 * dx, 0.5 * dx]),
        ],
        "p_1": [
            dict(time=0.0, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
            dict(time=0.004, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
            dict(time=0.010, position_m=[2.8 * dx, 0.5 * dx, 0.5 * dx]),
        ],
    }
    policy = WindowPolicy(window_steps=2, row_checks="device")

    # 1. Symmetric integer rotor split 2 -> (1, 1) with compile_count == 1 verification.
    raw_sym_int = _msd_tier3_compiled_world(
        events=[
            dict(
                time=0.004,
                mother="cell_0",
                daughter="cell_1",
                volume_fraction=0.5,
                area_fraction=0.5,
                rotor_fraction=0.5,
            )
        ],
        rotor_split_mode="integer",
        port_positions=sym_pos,
        port_trajectories=sym_traj,
        volume_rate_pL_per_s=0.08,
        dt=1e-3,
        end_time=0.010,
        k_exch=2,
        jit=True,
    )
    spec_sym_int = parse_spec(raw_sym_int)
    model = get_model(spec_sym_int.model)
    assert len(model.DEVICE_CHECKS) <= 31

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

    wins_sym_int = list(iter_windows(spec_sym_int, policy))
    assert counts["rollout_lower"] == 1
    assert counts["checks_lower"] == 1
    assert all(w.row_checks.decided_by == "device" and not w.row_checks.failing for w in wins_sym_int)

    st_f = model.STATE_TYPE(*(np.asarray(v) for v in wins_sym_int[-1].final.state))
    p_f = type(wins_sym_int[-1].final.layout)(*(np.asarray(v) for v in wins_sym_int[-1].final.layout))
    bal = model.balances(st_f, p_f)
    assert abs(float(bal["energy"])) < 1e-12
    assert float(np.max(np.abs(bal["total"]))) < 1e-14
    assert float(np.max(np.abs(bal["charge"]))) < 1e-25
    assert float(np.max(np.abs(bal["growth_volume"]))) < 1e-14
    assert float(np.max(np.abs(bal["membrane_area_entity"]))) < 1e-24
    assert float(np.max(np.abs(bal["membrane_capacitance_entity"]))) < 1e-26
    assert float(np.max(np.abs(bal["population_abundance_entity"]))) < 1e-12
    assert float(np.max(np.abs(bal["division_material_split"]))) < 1e-14
    assert float(np.max(np.abs(bal["division_geometry_split"]))) < 1e-14
    assert float(np.max(np.abs(bal["field_material"]))) < 1e-13
    assert float(np.max(np.abs(bal["field_debit_sync"]))) < 1e-14
    assert abs(float(bal["field_grid_energy"])) < 1e-12
    assert float(np.max(np.abs(bal["rotor_turns"]))) < 1e-12
    assert float(np.max(np.abs(bal["rotor_energy"]))) < 1e-12

    # Dormant slot awakened at t=0.004; FR-89 reaction was 0 while dormant and non-zero afterwards.
    assert [int(v) for v in st_f.division_active_cell_mask] == [1, 1]
    assert [int(v) for v in st_f.division_event_count] == [1, 1]
    assert float(st_f.rotor_angle_rad[1]) > 0.0
    assert float(st_f.reaction_extent_fmol[1]) != 0.0
    # Check t=0.002 pre-division state & observation: dormant cell_1 has 0 reaction_extent & 0 rotor_angle/speed.
    idx_pre_hist = int(np.argmin(np.abs(np.asarray(wins_sym_int[0].times) - 0.002)))
    assert float(np.asarray(wins_sym_int[0].history.reaction_extent_fmol)[idx_pre_hist, 1]) == 0.0
    assert float(np.asarray(wins_sym_int[0].history.rotor_angle_rad)[idx_pre_hist, 1]) == 0.0
    obs_by_t = {}
    for w in wins_sym_int:
        for k, t_val in enumerate(np.asarray(w.observations.times)):
            obs_by_t[round(float(t_val), 6)] = {
                name: np.asarray(val)[k] for name, val in vars(w.observations).items()
            }
    assert float(obs_by_t[0.002]["reaction_extent_fmol"][1]) == 0.0
    assert float(obs_by_t[0.002]["rotor_speed_rad_s"][1]) == 0.0
    # Post-division symmetric daughter trajectory equality at t=0.010!
    obs_end = obs_by_t[0.010]
    assert abs(float(obs_end["membrane_voltage_V"][0]) - float(obs_end["membrane_voltage_V"][1])) < 1e-13
    assert abs(float(obs_end["pH"][0]) - float(obs_end["pH"][1])) < 1e-13
    omega_0 = float(obs_end["rotor_speed_rad_s"][0])
    omega_1 = float(obs_end["rotor_speed_rad_s"][1])
    assert abs(omega_0 - omega_1) <= 1e-12 * max(1.0, abs(omega_0))
    assert abs(float(obs_end["growth_cell_length_m"][0]) - float(obs_end["growth_cell_length_m"][1])) < 1e-18
    # Two-plate electroneutrality Q_c + Q_o == 0 on both live daughters.
    view_f = model.view(p_f, st_f, xp=np)
    z_col = np.asarray(p_f.valence, dtype=np.float64)
    qc_f = np.asarray(view_f.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_f.amount_increment), axis=0
    )
    qo_f = np.asarray(view_f.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_f.extracellular_amount_increment), axis=0
    )
    assert float(np.max(np.abs(qc_f + qo_f))) < 1e-25

    # 2. Symmetric continuous split (2.0 -> 1.0, 1.0) matches integer split bitwise on final state!
    raw_sym_cont = _msd_tier3_compiled_world(
        events=[
            dict(
                time=0.004,
                mother="cell_0",
                daughter="cell_1",
                volume_fraction=0.5,
                area_fraction=0.5,
                rotor_fraction=0.5,
            )
        ],
        rotor_split_mode="continuous",
        port_positions=sym_pos,
        port_trajectories=sym_traj,
        volume_rate_pL_per_s=0.08,
        dt=1e-3,
        end_time=0.010,
        k_exch=2,
        jit=True,
    )
    wins_sym_cont = list(iter_windows(parse_spec(raw_sym_cont), policy))
    assert all(w.row_checks.decided_by == "device" and not w.row_checks.failing for w in wins_sym_cont)
    assert same_state(wins_sym_int[-1].final.state, wins_sym_cont[-1].final.state)

    # 3. Asymmetric division (f = 0.4, a = 0.6, mismatch_carriers=[K, Cl], rotor_fraction=0.6)
    #    with moving daughter ports after division!
    raw_asym = _msd_tier3_compiled_world(
        events=[
            dict(
                time=0.004,
                mother="cell_0",
                daughter="cell_1",
                volume_fraction=0.4,
                area_fraction=0.6,
                rotor_fraction=0.6,
            )
        ],
        rotor_split_mode="continuous",
        mismatch_carriers=[{"species": "K", "weight": 0.5}, {"species": "Cl", "weight": 0.5}],
        port_positions=sym_pos,
        port_trajectories={
            "p_0": [
                dict(time=0.0, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
                dict(time=0.004, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
                dict(time=0.010, position_m=[1.1 * dx, 0.5 * dx, 0.5 * dx]),
            ],
            "p_1": [
                dict(time=0.0, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
                dict(time=0.004, position_m=[2.0 * dx, 0.5 * dx, 0.5 * dx]),
                dict(time=0.010, position_m=[2.9 * dx, 0.5 * dx, 0.5 * dx]),
            ],
        },
        volume_rate_pL_per_s=0.06,
        dt=1e-3,
        end_time=0.010,
        k_exch=2,
        jit=True,
    )
    spec_asym = parse_spec(raw_asym)
    wins_asym = list(iter_windows(spec_asym, policy))
    assert all(w.row_checks.decided_by == "device" and not w.row_checks.failing for w in wins_asym)
    st_a = model.STATE_TYPE(*(np.asarray(v) for v in wins_asym[-1].final.state))
    p_a = type(wins_asym[-1].final.layout)(*(np.asarray(v) for v in wins_asym[-1].final.layout))
    bal_a = model.balances(st_a, p_a)
    assert abs(float(bal_a["energy"])) < 1e-12
    assert float(np.max(np.abs(bal_a["total"]))) < 1e-14
    assert float(np.max(np.abs(bal_a["charge"]))) < 1e-25
    assert float(np.max(np.abs(bal_a["growth_volume"]))) < 1e-14
    assert float(np.max(np.abs(bal_a["division_material_split"]))) < 1e-14
    assert float(np.max(np.abs(bal_a["division_geometry_split"]))) < 1e-14
    assert float(np.max(np.abs(bal_a["field_material"]))) < 1e-13
    assert float(np.max(np.abs(bal_a["field_debit_sync"]))) < 1e-14
    assert abs(float(bal_a["field_grid_energy"])) < 1e-12
    assert float(np.max(np.abs(bal_a["rotor_turns"]))) < 1e-12
    assert float(np.max(np.abs(bal_a["rotor_energy"]))) < 1e-12
    assert float(st_a.division_split_work_pJ[0]) != 0.0
    view_a = model.view(p_a, st_a, xp=np)
    qc_a = np.asarray(view_a.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_a.amount_increment), axis=0
    )
    qo_a = np.asarray(view_a.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_a.extracellular_amount_increment), axis=0
    )
    assert float(np.max(np.abs(qc_a + qo_a))) < 1e-25

    # 4. Checkpoint/restart 0-ULP bitwise parity before (0.002), at (0.004), and after (0.006)
    #    the division boundary on the full 5-operator asymmetric world (0 extra XLA compiles).
    from cells.records.io import load_snapshot, write_snapshot

    whole_final = wins_asym[-1].final
    for label_ck, win_idx in (("pre_div", 0), ("at_div", 1), ("post_div", 2)):
        ck = wins_asym[win_idx].final
        snap_dir = tmp_path / label_ck
        write_snapshot(snap_dir, spec_asym, ck)
        saved_ck = load_snapshot(snap_dir)
        counts["rollout_lower"] = 0
        counts["checks_lower"] = 0
        resumed_wins = list(iter_windows(saved_ck.spec, policy, checkpoint=saved_ck.checkpoint))
        assert counts["rollout_lower"] == 1
        assert counts["checks_lower"] == 1
        assert all(w.row_checks.decided_by == "device" and not w.row_checks.failing for w in resumed_wins)
        resumed_final = resumed_wins[-1].final
        assert resumed_final.step_index == whole_final.step_index
        assert same_state(whole_final.state, resumed_final.state)
        for fname in type(whole_final.state)._fields:
            assert (
                np.asarray(getattr(whole_final.state, fname)).tobytes()
                == np.asarray(getattr(resumed_final.state, fname)).tobytes()
            ), f"{label_ck}: byte mismatch in {fname}"

    # 5. Blocker 3 compiled 4x2x2 (16-voxel) 140 mM K+ buffered trilinear grid + moving_slot_division@1
    #    under storage_mode="increment": compile_count == 1, len(DEVICE_CHECKS) <= 31,
    #    field_grid_energy < 1e-12 pJ, exact material/charge conservation.
    from cells.operators import continuum_field_exchange as cfe_op

    raw_inc = _msd_tier3_compiled_world(
        events=[
            dict(
                time=0.004,
                mother="cell_0",
                daughter="cell_1",
                volume_fraction=0.5,
                area_fraction=0.5,
                rotor_fraction=0.5,
            )
        ],
        rotor_split_mode="integer",
        port_positions=sym_pos,
        port_trajectories=sym_traj,
        volume_rate_pL_per_s=0.08,
        dt=1e-3,
        end_time=0.010,
        k_exch=2,
        jit=True,
    )
    for op in raw_inc["model"]["operators"]:
        if op["law"] == cfe_op.LAW_ID:
            op["grid"]["shape"] = [4, 2, 2]
            op["grid"]["storage_mode"] = "increment"
    spec_inc = parse_spec(raw_inc)
    model_inc = get_model(spec_inc.model)
    assert any(
        type(o).__name__ == "DormantIncrementBufferedContinuumFieldExchange"
        for o in model_inc.operators
    )
    assert len(model_inc.DEVICE_CHECKS) <= 31
    counts["rollout_lower"] = 0
    counts["checks_lower"] = 0
    wins_inc = list(iter_windows(spec_inc, WindowPolicy(window_steps=5, row_checks="device")))
    assert counts["rollout_lower"] == 1
    assert counts["checks_lower"] == 1
    assert all(w.row_checks.decided_by == "device" and not w.row_checks.failing for w in wins_inc)
    st_inc = model_inc.STATE_TYPE(*(np.asarray(v) for v in wins_inc[-1].final.state))
    p_inc = type(wins_inc[-1].final.layout)(*(np.asarray(v) for v in wins_inc[-1].final.layout))
    bal_inc = model_inc.balances(st_inc, p_inc)
    assert abs(float(bal_inc["field_grid_energy"])) < 1e-12
    assert abs(float(bal_inc["energy"])) < 1e-12
    assert float(np.max(np.abs(bal_inc["charge"]))) < 1e-25
    assert float(np.max(np.abs(bal_inc["division_material_split"]))) < 1e-14
    assert float(np.max(np.abs(bal_inc["rotor_turns"]))) < 1e-12
    view_inc = model_inc.view(p_inc, st_inc, xp=np)
    qc_inc = np.asarray(view_inc.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_inc.amount_increment), axis=0
    )
    qo_inc = np.asarray(view_inc.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_inc.extracellular_amount_increment), axis=0
    )
    assert float(np.max(np.abs(qc_inc + qo_inc))) < 1e-25
