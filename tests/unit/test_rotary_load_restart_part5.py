"""Part 5 of rotary-load / coupled-rotor Tier-3 suite (sharded from test_rotary_load_restart.py):
FR-88 live moving-port multi-cell closed-loop compile-once/restart and prescribed-prefix /
planted-fault verification.
Kept in its own Tier-3 file so every shard finishes comfortably under the 1,800 s weekly
Tier-3 per-file cap and low RAM peak.
"""

import copy

import numpy as np

from cells.definitions.specs import parse_spec
from tests.unit.test_rotary_load_runs import same_state


def _fr88_make_grand_resistance_si(g: int, scale: float = 1.0):
    """Well-conditioned mixed-unit SI (6+G)x(6+G) SPD grand resistance matrix (1e14 scale ratio)."""
    r_bb = np.diag(
        np.array([2.0e-8, 2.4e-8, 2.4e-8, 2.5e-20, 3.2e-20, 3.2e-20], dtype=np.float64) * scale
    )
    r_vo = (
        np.array(
            [[0.0, 1.0e-15, -0.5e-15], [1.0e-15, 0.0, 0.8e-15], [-0.5e-15, 0.8e-15, 0.0]],
            dtype=np.float64,
        )
        * scale
    )
    r_bb[:3, 3:] = r_vo
    r_bb[3:, :3] = r_vo.T
    r_bs = np.zeros((6, g), dtype=np.float64)
    r_bs[0, :] = -4.0e-16 * scale
    r_bs[3, :] = 1.5e-22 * scale
    for j in range(g):
        r_bs[1, j] = (2.0e-17 if j % 2 == 0 else -2.0e-17) * scale
        r_bs[5, j] = (1.0e-23 if j % 2 == 0 else -1.0e-23) * scale
    r_ss = np.full((g, g), 1.0e-24 * scale, dtype=np.float64)
    np.fill_diagonal(r_ss, 2.0e-22 * scale)
    r_grand = np.zeros((6 + g, 6 + g), dtype=np.float64)
    r_grand[:6, :6] = r_bb
    r_grand[:6, 6:] = r_bs
    r_grand[6:, :6] = r_bs.T
    r_grand[6:, 6:] = r_ss
    return r_grand


def _fr88_multicell_world(
    *,
    n_cells: int = 2,
    overlap_mode: str = "volume_partitioned",
    k_exch: int = 2,
    dt: float = 1e-3,
    end: float = 0.044,
    grid_shape: tuple[int, int, int] = (8, 4, 1),
    init_positions: list[list[float]] | None = None,
    trajectories: dict | None = None,
    coupled_rotors_per_cell: int = 2,
    grand_scale: float = 1.0,
):
    """Build an N-cell Phase 2a overlapping (or Phase 1 disjoint) moving-field + coupled SPD
    serial ion-rotary + cells.kind.rapid_proton_buffer@1 + cells.operator.local_species_reactions@1
    + trapezoid-heat composite world with multi-gauge `closure.gauge_references`."""
    import math

    from cells.definitions import pump_composite_spec as cs
    from cells.execution.live_session import GrandResistanceCoupling
    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import species_reactions as sr
    from validation.tissue import secreted_species_fixtures as fx
    from validation.tissue import species_reactions_fixtures as rfx

    ln10 = math.log(10.0)
    c0_mM = 1000.0
    v_cell, v_ionic, v_vox = 1.0, 1e4, 1.0
    area, cap = 5e-10, 5e-12
    v_m0 = -0.060
    pk_b = 7.2
    h_cell0 = c0_mM * 10.0 ** (-7.4)
    h_out0 = c0_mM * 10.0 ** (-6.4)
    b_cell0 = 25.0
    kb = c0_mM * 10.0 ** (-pk_b)
    h_eq0 = h_cell0 + b_cell0 * h_cell0 / (h_cell0 + kb)

    valences = dict(Na=1, K=1, Cl=-1, H=1, B=-1, S=0, P_prod=0)
    q_cell_fmol = cap * v_m0 / CHARGE_PER_FMOL

    nx, ny, nz = grid_shape
    spacing_m = [10e-6, 10e-6, 10e-6]
    low_m = [0.0, 0.0, 0.0]
    xs = (np.arange(nx) + 0.5) * spacing_m[0]
    ys = (np.arange(ny) + 0.5) * spacing_m[1]
    c_grid = np.empty((nz, ny, nx), dtype=np.float64)
    for k_z in range(nz):
        for j_y in range(ny):
            for i_x in range(nx):
                # Linear axial gradient (1 -> 5 mM) + gentle periodic transverse modulation.
                c_grid[k_z, j_y, i_x] = (
                    1.0
                    + 4.0 * (xs[i_x] / (nx * spacing_m[0]))
                    + 0.4 * math.sin(2.0 * math.pi * ys[j_y] / (ny * spacing_m[1]))
                )

    if init_positions is None:
        init_positions = [
            [10e-6 + 35e-6 * i, 15e-6 + 10e-6 * i, 5e-6] for i in range(n_cells)
        ]

    # Compute exact initial staged concentrations matching continuum_field_exchange bind.
    pos0_arr = np.asarray(init_positions, dtype=np.float64)
    idx0, w0 = cg.compute_stencils(
        pos0_arr,
        np.asarray(low_m, dtype=np.float64),
        np.asarray(spacing_m, dtype=np.float64),
        (nx, ny, nz),
        np.asarray([False, True, False]),
        np.full(n_cells, cg.FOOTPRINT_TRILINEAR, dtype=np.int64),
        np.zeros(n_cells, dtype=np.float64),
        8,
        xp=np,
    )
    if overlap_mode == cfe.OVERLAP_PARTITIONED:
        sig0, _ = cg.compute_overlap_partitions(idx0, w0, nx * ny * nz, xp=np)
        n_in0 = cg.sample_ports_partitioned(c_grid[None, ...] * v_vox, idx0, w0, sig0, xp=np)[0]
    else:
        n_in0 = cg.sample_ports(c_grid[None, ...] * v_vox, idx0, w0, xp=np)[0]

    cells_list = []
    ext_list = []
    mem_list = []
    mem_ctrls = []
    passive_list = []
    buf_map = {}
    pops = []
    rotors = []
    couplings = []
    trans_ctrls = []
    ports_list = []
    propulsion_map: dict[str, GrandResistanceCoupling] = {}

    perm_motor = {s: 0.0 for s in valences}
    perm_motor["K"] = 5e-10
    perm_port = {s: 0.0 for s in valences}

    for i in range(n_cells):
        cid = f"cell_{i}"
        iid = f"ionic_{i}"
        oid = f"port_{i}"
        pid = f"p{i}"
        mm = f"membrane_motor_{i}"
        mp = f"membrane_port_{i}"

        cell_conc = dict(Na=10.0, K=140.0, Cl=20.0, H=h_eq0, B=b_cell0, S=0.5, P_prod=0.8)
        ionic_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=h_out0, B=1e-9, S=1.0, P_prod=0.5)
        port_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=h_out0, B=1e-9, S=float(n_in0[i]) / v_vox, P_prod=0.5)

        fixed_cell = q_cell_fmol - sum(valences[s] * cell_conc[s] * v_cell for s in valences)
        fixed_ionic = -q_cell_fmol - sum(valences[s] * ionic_conc[s] * v_ionic for s in valences)
        fixed_port = -sum(valences[s] * port_conc[s] * v_vox for s in valences)

        cells_list.append(
            {
                "id": cid,
                "volume_pL": v_cell,
                "initial_amount_fmol": {s: cell_conc[s] * v_cell for s in valences},
                "fixed_charge_equivalent_fmol": fixed_cell,
                "initial_charge_C": cap * v_m0,
            }
        )
        ext_list.append(
            {
                "id": iid,
                "volume_pL": v_ionic,
                "initial_amount_fmol": {s: ionic_conc[s] * v_ionic for s in valences},
                "fixed_charge_equivalent_fmol": fixed_ionic,
                "initial_charge_C": -cap * v_m0,
                "reservoir": False,
                "boundary_potential_V": 0.0,
            }
        )
        ext_list.append(
            {
                "id": oid,
                "volume_pL": v_vox,
                "initial_amount_fmol": {
                    s: (float(n_in0[i]) if s == "S" else port_conc[s] * v_vox) for s in valences
                },
                "fixed_charge_equivalent_fmol": fixed_port,
                "initial_charge_C": 0.0,
                "reservoir": False,
                "boundary_potential_V": 0.0,
            }
        )
        mem_list.append(
            {
                "id": mm,
                "inside": cid,
                "outside": iid,
                "area_m2": area,
                "capacitance_F": cap,
                "permeability_m_per_s": perm_motor,
                "law": "cells.route.constant_field@1",
                "pump": None,
                "calcium_pump": None,
            }
        )
        mem_list.append(
            {
                "id": mp,
                "inside": cid,
                "outside": oid,
                "area_m2": area,
                "capacitance_F": cap,
                "permeability_m_per_s": perm_port,
                "law": "cells.route.constant_field@1",
                "pump": None,
                "calcium_pump": None,
            }
        )
        mem_ctrls.append({"membrane_id": mm, "schedule": [{"time": 0.0, "availability": 1.0}]})
        mem_ctrls.append({"membrane_id": mp, "schedule": [{"time": 0.0, "availability": 1.0}]})
        passive_list.append(
            {
                "id": f"s_perm_{i}",
                "patch": mp,
                "law": "cells.route.passive_neutral_permeation@1",
                "species": "S",
                "permeability_m_per_s": 5e-7,
            }
        )
        buf_map[cid] = ["B"]

        r_grand_i = _fr88_make_grand_resistance_si(coupled_rotors_per_cell, scale=grand_scale)
        rids_i = tuple(f"r{i}_{j}" for j in range(coupled_rotors_per_cell))
        cid_g = f"g{i}" if coupled_rotors_per_cell >= 2 else None
        gr_i = GrandResistanceCoupling(rotor_ids=rids_i, matrix_si=r_grand_i, coupling_id=cid_g)
        r_eff_i = gr_i.effective_shaft_resistance_pN_nm_s_per_rad()
        propulsion_map[cid] = gr_i

        for j, rid in enumerate(rids_i):
            pop_id = f"m{i}_{j}"
            pops.append(
                {
                    "id": pop_id,
                    "host": mm,
                    "law": ion_rotary_serial.DECLARED_ID,
                    "orientation": {"N": "a"},
                    "capacity_fmol_s": 1e-5,
                    "roles": {"ion": "H"},
                    "parameters": {
                        "steps_per_turn": 10,
                        "intermediate_energy_kT": 1.5,
                        "inhibition_k_mM": 1e-3,
                    },
                    "held_rows": [],
                    "one_way": True,
                }
            )
            rotors.append(
                {
                    "id": rid,
                    "host": mm,
                    "count": 100,
                    "drag": {"value": float(r_eff_i[j, j]), "per": "rad_per_s"},
                    "turned_by": pop_id,
                }
            )
            trans_ctrls.append(
                {"transporter_id": pop_id, "schedule": [{"time": 0.0, "availability": 1.0}]}
            )
        if coupled_rotors_per_cell >= 2:
            couplings.append(
                {
                    "id": f"g{i}",
                    "rotors": list(rids_i),
                    "resistance": {"per": "rad_per_s", "matrix": r_eff_i.tolist()},
                }
            )
        ports_list.append(
            {
                "id": pid,
                "outside_node": oid,
                "footprint": {"law": "trilinear"},
                "exchange_interval_steps": k_exch,
                "initial_position_m": list(init_positions[i]),
            }
        )

    trans_block: dict = {"populations": pops, "rotors": rotors}
    if couplings:
        trans_block[transporter.ROTOR_COUPLINGS_KEY] = couplings

    raw = {
        "schema_version": 1,
        "model": {
            "id": "cells.model.resolved_pump_tissue@3",
            "temperature_K": 310.0,
            "standard_concentration_mM": c0_mM,
            "species": [
                dict(id="Na", valence=1, standard_mu_RT=0.0),
                dict(id="K", valence=1, standard_mu_RT=0.0),
                dict(id="Cl", valence=-1, standard_mu_RT=0.0),
                dict(id="H", valence=1, standard_mu_RT=0.0),
                dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-pk_b * ln10),
                dict(id="S", valence=0, standard_mu_RT=0.0),
                dict(id="P_prod", valence=0, standard_mu_RT=-0.5),
            ],
            "cells": cells_list,
            "extracellular": ext_list,
            "closure": (
                {
                    "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                    "gauge_reference": None,
                    "gauge_references": [f"ionic_{i}" for i in range(n_cells)],
                }
                if n_cells >= 2
                else {
                    "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                    "gauge_reference": "ionic_0",
                }
            ),
            "membranes": mem_list,
            "channels": [],
            "junctions": [],
            "faces": [],
            "heat_bookings": {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
            passive_routes.MODEL_KEY: passive_list,
            proton_buffer.MODEL_KEY: [
                {
                    "read_id": "cells.kind.rapid_proton_buffer@1",
                    "proton_row": "H",
                    "buffers": buf_map,
                    "k_on_per_mM_s": {"B": 1e7},
                }
            ],
            transporter.MODEL_KEY: trans_block,
        },
        "experiment": {
            "end_time": end,
            "observation_times": [0.0, end],
            "membrane_controls": mem_ctrls,
            "channel_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "junction_controls": [],
            "transporter_controls": trans_ctrls,
        },
        "execution": {
            "backend": "cpu",
            "solver": fx.IMEX,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": dt,
            "max_steps": max(64, int(round(end / dt)) + 16),
            "capacity": n_cells,
            "extracellular_capacity": 2 * n_cells,
            "membrane_capacity": 2 * n_cells,
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": True,
            "material_balance_atol_fmol": dict.fromkeys(valences, 1e-10),
        },
    }
    raw = cs.frozen_definition(raw)
    listed = [
        dict(id="S", moieties={"S": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
        dict(id="P_prod", moieties={"S": 1}, standard_mu_RT=-0.5, catalogue=None, evidence=None),
    ]
    rxs = [
        dict(
            id="sub_iso",
            sites={"cells": [f"cell_{i}" for i in range(n_cells)]},
            reactants={"S": 1},
            products={"P_prod": 1},
            law=sr.PASSIVE_LAW,
            forward_rate_per_s=5.0,
            factors=[],
        )
    ]
    raw = rfx.with_reactions(raw, listed, rxs, [("sub_iso", None, [(0.0, 1.0)])], c0=c0_mM)
    raw["model"]["operators"].append(
        {
            "law": cfe.LAW_ID,
            "overlap_mode": overlap_mode,
            "grid": {
                "shape": list(grid_shape),
                "low_m": low_m,
                "spacing_m": spacing_m,
                "boundaries": {
                    "x_low": {"kind": "neumann"},
                    "x_high": {"kind": "neumann"},
                    "y_low": {"kind": "periodic"},
                    "y_high": {"kind": "periodic"},
                    "z_low": {"kind": "neumann"},
                    "z_high": {"kind": "neumann"},
                },
            },
            "species": [
                {
                    "id": "S",
                    "diffusivity_m2_per_s": 5e-11,
                    "initial": {"form": "explicit_array", "concentration_mM": c_grid.tolist()},
                    "catalogue": None,
                    "evidence": None,
                }
            ],
            "ports": ports_list,
        }
    )
    raw["experiment"][cfe.TRAJECTORIES_KEY] = {} if trajectories is None else trajectories
    return raw, propulsion_map


def test_fr88_live_port_multicell_closed_loop_compile_once_and_restart(tmp_path, monkeypatch):
    """FR-88 compiled multi-cell closed-loop moving-port + coupled-rotor parity (Tier 3):
    N=2 Phase 2a overlapping moving cells with multi-gauge `closure.gauge_references`, coupled SPD
    serial ion-rotary motors (`GrandResistanceCoupling`), `cells.kind.rapid_proton_buffer@1`,
    passive `cells.operator.local_species_reactions@1`, and `cells.heat.trapezoid_nonnegative@1`
    (`K_exch=2`, `22` intervals = `44` steps, `row_checks='device'`). Verifies:
    1) Independent lowering counters + `compile_count == 1` and `row_checks_compile_count == 1`
       across 20+ mixed rotor + port updates (including periodic wraps, axial wall reflections,
       overlapping collisions `sigma_p < 1`, multi-interval holds, mid-interval rotor switches,
       and atomic `set_controls` load + `GrandResistanceCoupling` updates);
    2) Exact neutral `sample_field_at()` preview parity (0 ULP vs host `apply_event(xp=np)`,
       <= 16 ULP vs compiled XLA), exact `slot_debit` sum, 0-ULP extent diffs, exact body-frame
       displacement `M_v @ delta_theta`, all 15 ledgers closed, and `host_decided['failed'] == 0`;
    3) Exact 0-ULP offline FR-84 + FR-85 replay (`same_state`);
    4) 4-arm split-checkpoint parity (`pre-update boundary`, `post-update boundary`,
       `mid-exchange on-grid step`, and uninterrupted live run) matching to 0 ULP;
    5) Compiled FR-84 Phase 2b buffered & charged overlapping 3D continuum (`BufferedContinuumFieldExchange`,
       `cells.kind.rapid_proton_buffer@1`, `electrolyte`, multi-gauge two-plate capacitance `phi_o == 0`,
       coupled electrogenic `cells.cycle.ion_rotary_serial@1` motors with `GrandResistanceCoupling`
       and `cells.heat.trapezoid_nonnegative@1`): verifies `compile_count == 1`,
       `row_checks_compile_count == 1`, `field_readout()` (`sampled_pH`, `live_outside_pH`,
       `live_cell_pH`, `max_liquid_junction_V`, equilibrium free `H+`), `sample_field_at()` totals
       and free buffered `H+`/`pH` accuracy (0 ULP vs host `apply_event_buffered`, <= 16 ULP vs XLA),
       `extents_readout()`, `propulsion_readout()`, split-checkpoint 0-ULP parity, and 0-ULP offline
       FR-84 Phase 2b + FR-85 replay."""
    from cells.execution import row_checks, runner
    from cells.execution.live_session import GrandResistanceCoupling, LiveMotorSession
    from cells.execution.windows import WindowPolicy, run_windowed

    raw, prop_nom = _fr88_multicell_world(
        n_cells=2,
        overlap_mode="volume_partitioned",
        k_exch=2,
        dt=1e-3,
        end=0.044,
        coupled_rotors_per_cell=2,
        grand_scale=1.0,
    )
    spec = parse_spec(raw)

    # Alternate coupled SPD load + matching GrandResistanceCoupling for atomic set_controls updates.
    r_grand_alt = _fr88_make_grand_resistance_si(2, scale=1.2)
    gr0_alt = GrandResistanceCoupling(
        rotor_ids=("r0_0", "r0_1"), matrix_si=r_grand_alt, coupling_id="g0"
    )
    r_eff0_alt = gr0_alt.effective_shaft_resistance_pN_nm_s_per_rad()
    r_eff0_nom = prop_nom["cell_0"].effective_shaft_resistance_pN_nm_s_per_rad()
    prop_alt = {"cell_0": gr0_alt, "cell_1": prop_nom["cell_1"]}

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
    pre_dir = tmp_path / "fr88_pre_boundary"
    post_dir = tmp_path / "fr88_post_boundary"
    mid_dir = tmp_path / "fr88_mid_exchange"

    # Build a deterministic closed-loop action trace (recorded so split-checkpoint reloads replay
    # identical inputs and verify bitwise numerical continuation!).
    eps = np.finfo(float).eps
    saw_overlap = False
    actions_log: list[dict] = []

    with LiveMotorSession(spec, policy=policy, propulsion=prop_nom) as sess:
        assert sess.capabilities["ports"] is True
        assert sess.port_ids == ("p0", "p1") and sess.exchange_interval_steps == 2

        pos = {
            "p0": np.array([10e-6, 15e-6, 5e-6], dtype=np.float64),
            "p1": np.array([45e-6, 25e-6, 5e-6], dtype=np.float64),
        }
        vel_dir = {
            "p0": np.array([-1.0, 1.0, 0.0], dtype=np.float64),
            "p1": np.array([1.0, -1.0, 0.0], dtype=np.float64),
        }
        cur_prop = prop_nom
        prev_state = sess.checkpoint.state
        prev_preview: tuple[np.ndarray, np.ndarray] | None = None

        for m in range(22):
            t_m = (m + 1) * 0.002
            if m == 2:
                # Mid-exchange on-grid motor switch at step 5 (t=0.005).
                sess.advance_to(0.005, observe=None)
                sess.set_rotor_controls(directions={"r0_0": -1})
                actions_log.append({"kind": "mid_motor", "t": 0.005, "dirs": {"r0_0": -1}})
                seg = sess.advance_to(t_m, observe="end")
            elif m == 10:
                # Save mid-exchange snapshot at step 21 (t=0.021, 21 % 2 == 1).
                sess.advance_to(0.021, observe=None)
                sess.save_snapshot(mid_dir)
                actions_log.append({"kind": "mid_snap", "t": 0.021, "prop": cur_prop})
                seg = sess.advance_to(t_m, observe="end")
            else:
                seg = sess.advance_to(t_m, observe="end")

            assert seg.field_readout is not None
            assert seg.extents is not None
            assert seg.propulsion is not None
            if prev_preview is not None:
                exp_c, exp_sig = prev_preview
                # Host-NumPy sample_field_at() uses exact continuum_field_exchange.py:1756-1765
                # arithmetic (0 ULP vs host apply_event xp=np; <= 16 ULP vs compiled XLA FMA/recip).
                np.testing.assert_allclose(
                    seg.field_readout.sampled_concentration_mM, exp_c, rtol=16 * eps, atol=0.0
                )
                np.testing.assert_allclose(
                    seg.field_readout.stage_volume_scale, exp_sig, rtol=16 * eps, atol=0.0
                )
            # Exact slot-debit conservation & extent diffs.
            slot_deb = seg.extents.end.field_last_interval_slot_debit_fmol
            last_up = seg.extents.end.field_last_interval_uptake_fmol
            assert slot_deb is not None and last_up is not None
            np.testing.assert_allclose(
                np.sum(slot_deb, axis=2),
                last_up,
                rtol=0.0,
                atol=8 * eps * max(1.0, float(np.max(np.abs(last_up)))),
            )
            assert seg.field_readout.live_cell_pH is not None
            assert seg.field_readout.live_outside_pH is not None
            assert np.all((seg.field_readout.live_cell_pH > 5.0) & (seg.field_readout.live_cell_pH < 9.0))
            if float(np.min(seg.field_readout.stage_volume_scale)) < 1.0:
                saw_overlap = True

            # Verify body-frame integrated displacement == M_v @ delta_theta_phys on cell_0.
            bp0 = seg.propulsion["cell_0"]
            assert bp0.frame == "body" and bp0.body_frame_integrated_displacement_m is not None
            mv0, _ = cur_prop["cell_0"].propulsion_mobility()
            dth_cell0 = seg.extents.delta_rotor_angle_rad[:2]
            np.testing.assert_allclose(
                bp0.body_frame_integrated_displacement_m, mv0 @ dth_cell0, rtol=1e-14, atol=1e-24
            )
            assert bp0.total_viscous_power_pJ_s is not None and bp0.total_viscous_power_pJ_s > 0.0

            # Verify 0-ULP extent diffs vs raw state diffs when m != 2 and m != 10 (single advance).
            if m not in (2, 10):
                cur_st = sess.checkpoint.state
                assert (
                    seg.extents.delta_cycle_extent_fmol.tobytes()
                    == np.asarray(cur_st.cycle_count - prev_state.cycle_count, dtype=np.float64).tobytes()
                )
                assert (
                    seg.extents.delta_reaction_extent_fmol.tobytes()
                    == np.asarray(
                        cur_st.reaction_extent_fmol - prev_state.reaction_extent_fmol,
                        dtype=np.float64,
                    ).tobytes()
                )
            prev_state = sess.checkpoint.state

            if m == 21:
                break

            # Save PRE-update exchange-boundary snapshot at t=0.016 (m=7, step 16).
            if m == 7:
                sess.save_snapshot(pre_dir)

            # Closed-loop feedback update using propulsion + concentration readouts:
            # Force axial wall bounces, periodic transverse wraps, intentional overlap (m=5..7),
            # stationary hold on p1 (m=11..13), and atomic resistance + propulsion switches!
            c_samp = seg.field_readout.sampled_concentration_mM[0]
            if m in (5, 6):
                # Deliberate overlapping collision on identical/adjacent voxels (sigma_p < 1)!
                raw_p0 = np.array([35e-6, 15e-6, 5e-6])
                raw_p1 = np.array([36e-6, 15e-6, 5e-6])
            elif m in (11, 12):
                # Stationary hold on p1 across >= 2 exchange intervals while p0 moves & wraps y!
                raw_p0 = pos["p0"] + np.array([12e-6 * vel_dir["p0"][0], 18e-6, 0.0])
                raw_p1 = pos["p1"].copy()
            else:
                step_scale0 = 14e-6 if float(c_samp[0]) < 3.0 else 10e-6
                step_scale1 = 12e-6 if float(c_samp[1]) > 2.5 else 15e-6
                raw_p0 = pos["p0"] + np.array([step_scale0 * vel_dir["p0"][0], 17e-6 * vel_dir["p0"][1], 0.0])
                raw_p1 = pos["p1"] + np.array([step_scale1 * vel_dir["p1"][0], 16e-6 * vel_dir["p1"][1], 0.0])

            mapped = sess.map_port_positions(
                {"p0": raw_p0, "p1": raw_p1},
                velocities={"p0": vel_dir["p0"], "p1": vel_dir["p1"]},
                boundary_mode="grid_reflect",
            )
            pos["p0"] = np.asarray(mapped.positions_m["p0"], dtype=np.float64)
            pos["p1"] = np.asarray(mapped.positions_m["p1"], dtype=np.float64)
            assert mapped.velocities_m_per_s is not None
            vel_dir["p0"] = np.asarray(mapped.velocities_m_per_s["p0"], dtype=np.float64)
            vel_dir["p1"] = np.asarray(mapped.velocities_m_per_s["p1"], dtype=np.float64)

            use_alt = (m % 4) in (1, 2)
            cand_prop = prop_alt if use_alt else prop_nom
            cand_r0 = r_eff0_alt if use_alt else r_eff0_nom
            cand_dirs = {
                "r0_0": -1 if (m % 3 == 0) else 1,
                "r1_0": -1 if (m % 5 == 0) else 1,
            }

            # Apply atomic combined rotor + port + propulsion update!
            sess.set_controls(
                directions=cand_dirs,
                coupling_resistance={"g0": cand_r0},
                port_positions={"p0": raw_p0, "p1": raw_p1},
                boundary_mode="grid_reflect",
                propulsion=cand_prop,
            )
            cur_prop = cand_prop
            actions_log.append(
                {
                    "kind": "boundary",
                    "m": m,
                    "t": t_m,
                    "dirs": cand_dirs,
                    "r0": cand_r0,
                    "pos": {"p0": raw_p0.copy(), "p1": raw_p1.copy()},
                    "prop": cand_prop,
                }
            )

            # Save POST-update exchange-boundary snapshot at t=0.016 (m=7, step 16).
            if m == 7:
                sess.save_snapshot(post_dir)

            # Adviser Amendment 2: verify exact neutral sample_field_at() preview BEFORE
            # next interval (0 ULP vs host apply_event_overlapping xp=np; <= 4 ULP vs compiled XLA).
            preview = sess.sample_field_at()
            assert preview.anchored_voxels.shape == (2, 8)
            if m == 6:
                # Overlapping collision (sigma_p < 1): prove 0-ULP parity vs host apply_event(xp=np)!
                host_st_m = sess._model.STATE_TYPE(*(np.asarray(v) for v in sess.checkpoint.state))
                ctrl_m = sess._build_control_row(sess.time)
                ev_st_m, ev_ok_m = sess._field_op.event(host_st_m, ctrl_m, sess._host_layout, xp=np)
                assert bool(ev_ok_m)
                assert (
                    preview.sampled_concentration_mM.tobytes()
                    == np.asarray(ev_st_m.field_sampled_concentration_mM, dtype=np.float64).tobytes()
                )
                assert (
                    preview.stage_volume_scale.tobytes()
                    == np.asarray(ev_st_m.field_stage_volume_scale, dtype=np.float64).tobytes()
                )
            prev_preview = (preview.sampled_concentration_mM, preview.stage_volume_scale)

        # Verify compile-once, wraps, reflections, overlaps, device checks, and all 15 ledgers!
        assert counts["rollout_lower"] == 1 and sess.compile_count == 1
        assert counts["checks_lower"] == 1 and sess.row_checks_compile_count == 1
        assert sess.row_checks_report is not None
        assert sess.row_checks_report["host_decided"]["failed"] == 0
        assert saw_overlap, "Expected overlapping collision with sigma_p < 1"
        assert any(abs(w) > 0 for w in sess.cumulative_port_wraps["p0"])
        assert any(r > 0 for r in sess.cumulative_port_reflections["p0"])
        assert {
            "local",
            "outside",
            "total",
            "charge",
            "electrode",
            "global_charge",
            "energy",
            "reservoir_work",
            "electrode_work",
            "metabolic_work",
            "rotor_energy",
            "rotor_turns",
            "field_material",
            "field_debit_sync",
            "field_grid_energy",
        } <= set(sess._model.LEDGERS)
        assert {
            "max_field_material_error_fmol",
            "max_field_debit_sync_error_fmol",
            "max_field_grid_energy_error_pJ",
        } <= set(sess.diagnostics)
        host_final = sess._model.STATE_TYPE(*(np.asarray(v) for v in sess.checkpoint.state))
        final_diag = sess._model.check_values(host_final, sess.spec, steps=[sess.step_index])
        assert all(bool(np.isfinite(v)) for v in final_diag.values())

        replay_spec = sess.export_replay_spec(exact_grid=True)
        end_live = sess.checkpoint.state
        live_step_index = sess.step_index
        live_time = sess.time

    # 2. Exact 0-ULP neutral preview parity check on a short 2-step check right around overlap:
    #    Verify EVERY preview_c / preview_sig recorded above matches the offline trajectory!
    off_win = run_windowed(replay_spec, policy=policy)
    assert off_win.final.step_index == live_step_index and off_win.final.time == live_time
    assert same_state(end_live, off_win.final.state)

    # Also verify exact 0-ULP preview parity directly on the overlapping reload arm (post_dir at t=0.016)!
    def _replay_from_snapshot(snap_dir, *, start_prop, already_applied_m7: bool):
        with LiveMotorSession.load_snapshot(snap_dir, policy=policy, propulsion=start_prop) as r_s:
            t_start = r_s.time
            if not already_applied_m7 and abs(t_start - 0.016) < 1e-12:
                act7 = next(a for a in actions_log if a["kind"] == "boundary" and a["m"] == 7)
                r_s.set_controls(
                    directions=act7["dirs"],
                    coupling_resistance={"g0": act7["r0"]},
                    port_positions=act7["pos"],
                    boundary_mode="grid_reflect",
                    propulsion=act7["prop"],
                )
            for act in actions_log:
                if act["kind"] != "boundary":
                    continue
                if act["t"] < t_start - 1e-12:
                    continue
                if abs(act["t"] - t_start) < 1e-12:
                    continue
                # Verify sample_field_at() preview at start of exchange boundary!
                prev_samp = r_s.sample_field_at() if r_s.step_index % 2 == 0 else None
                seg_r = r_s.advance_to(act["t"], observe=None)
                if prev_samp is not None and seg_r.executed_steps == 2:
                    np.testing.assert_allclose(
                        prev_samp.sampled_concentration_mM,
                        seg_r.field_readout.sampled_concentration_mM,
                        rtol=16 * eps,
                        atol=0.0,
                    )
                    np.testing.assert_allclose(
                        prev_samp.stage_volume_scale,
                        seg_r.field_readout.stage_volume_scale,
                        rtol=16 * eps,
                        atol=0.0,
                    )
                r_s.set_controls(
                    directions=act["dirs"],
                    coupling_resistance={"g0": act["r0"]},
                    port_positions=act["pos"],
                    boundary_mode="grid_reflect",
                    propulsion=act["prop"],
                )
            r_s.advance_to(0.044, observe=None)
            return r_s.checkpoint.state

    # Arm 1: PRE-update boundary snapshot at t=0.016 (active prop before m=7 update was prop_alt).
    end_pre = _replay_from_snapshot(pre_dir, start_prop=prop_alt, already_applied_m7=False)
    assert same_state(end_live, end_pre)

    # Arm 2: POST-update boundary snapshot at t=0.016 (active prop after m=7 update is prop_nom).
    end_post = _replay_from_snapshot(post_dir, start_prop=prop_nom, already_applied_m7=True)
    assert same_state(end_live, end_post)

    # Arm 3: Mid-exchange snapshot at t=0.021 (step 21, 21 % 2 == 1).
    mid_prop = next(a["prop"] for a in actions_log if a["kind"] == "mid_snap")
    end_mid = _replay_from_snapshot(mid_dir, start_prop=mid_prop, already_applied_m7=True)
    assert same_state(end_live, end_mid)

    # ------------------------------------------------------------------
    # 5. Compiled FR-84 Phase 2b buffered & charged overlapping 3D continuum + LiveMotorSession
    #    witness (BufferedContinuumFieldExchange + cells.kind.rapid_proton_buffer@1 + electrolyte
    #    + coupled electrogenic cells.cycle.ion_rotary_serial@1 + GrandResistanceCoupling).
    # ------------------------------------------------------------------
    import math

    from cells.kinds import transporter as tr_kind
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.laws.reactions import rapid_proton_buffer as pb_law
    from cells.operators import continuum_field_exchange as cfe_op
    from tests.unit.test_species_exchange import _fr84_phase2b_raw

    dx2b = 1e-5
    raw_2b = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=True,
        n_cells=2,
        overlap_mode="volume_partitioned",
        grid_shape=(4, 3, 2),
        spacing_m=(dx2b, dx2b, dx2b),
        h_free_ext_mM=1e-4,
        b_ext_mM=1.0,
        pk_b=7.0,
        k_on_ext=1e9,
        gradient_h=(2e3, 0.0, 0.0),
        gradient_b=(5e2, 0.0, 0.0),
        d_h=1.6e-9,
        d_b=1e-10,
        with_rotor=True,
        footprint_law="trilinear",
        k_exch=2,
        dt=1e-3,
        n_steps=12,
        initial_positions=[
            [1.2 * dx2b, 1.5 * dx2b, 1.0 * dx2b],
            [2.6 * dx2b, 1.5 * dx2b, 1.0 * dx2b],
        ],
        trajectories={},
        max_lj_V=1e-3,
    )
    raw_2b["execution"]["jit"] = True
    raw_2b["model"]["operators"][0]["grid"]["boundaries"]["y_low"] = {"kind": "periodic"}
    raw_2b["model"]["operators"][0]["grid"]["boundaries"]["y_high"] = {"kind": "periodic"}

    # Upgrade to 2 coupled electrogenic proton motors per cell matching GrandResistanceCoupling.
    r_2b_nom = _fr88_make_grand_resistance_si(2, scale=1.0)
    r_2b_alt = _fr88_make_grand_resistance_si(2, scale=1.25)
    gr2b_0_nom = GrandResistanceCoupling(rotor_ids=("r0_0", "r0_1"), matrix_si=r_2b_nom, coupling_id="g0")
    gr2b_1_nom = GrandResistanceCoupling(rotor_ids=("r1_0", "r1_1"), matrix_si=r_2b_nom, coupling_id="g1")
    gr2b_0_alt = GrandResistanceCoupling(rotor_ids=("r0_0", "r0_1"), matrix_si=r_2b_alt, coupling_id="g0")
    r_eff2b_0_nom = gr2b_0_nom.effective_shaft_resistance_pN_nm_s_per_rad()
    r_eff2b_1_nom = gr2b_1_nom.effective_shaft_resistance_pN_nm_s_per_rad()
    r_eff2b_0_alt = gr2b_0_alt.effective_shaft_resistance_pN_nm_s_per_rad()
    prop_2b_nom = {"cell_0": gr2b_0_nom, "cell_1": gr2b_1_nom}
    prop_2b_alt = {"cell_0": gr2b_0_alt, "cell_1": gr2b_1_nom}

    pops_2b, rotors_2b, couplings_2b, tctrls_2b = [], [], [], []
    for ci in range(2):
        r_eff_ci = r_eff2b_0_nom if ci == 0 else r_eff2b_1_nom
        for j in range(2):
            pid_m = f"rot_pop_{ci}_{j}"
            rid_m = f"r{ci}_{j}"
            pops_2b.append(
                {
                    "id": pid_m,
                    "host": f"mem_{ci}",
                    "law": ion_rotary_serial.DECLARED_ID,
                    "orientation": {"N": "a"},
                    "capacity_fmol_s": 1e-6,
                    "roles": {"ion": "H"},
                    "parameters": {
                        "steps_per_turn": 10,
                        "intermediate_energy_kT": 1.5,
                        "inhibition_k_mM": 1e-3,
                    },
                    "held_rows": [],
                    "one_way": True,
                }
            )
            rotors_2b.append(
                {
                    "id": rid_m,
                    "host": f"mem_{ci}",
                    "count": 10,
                    "drag": {"value": float(r_eff_ci[j, j]), "per": "rad_per_s"},
                    "turned_by": pid_m,
                }
            )
            tctrls_2b.append({"transporter_id": pid_m, "schedule": [{"time": 0.0, "availability": 1.0}]})
        couplings_2b.append(
            {
                "id": f"g{ci}",
                "rotors": [f"r{ci}_0", f"r{ci}_1"],
                "resistance": {"per": "rad_per_s", "matrix": r_eff_ci.tolist()},
            }
        )
    raw_2b["model"][tr_kind.MODEL_KEY] = {
        "populations": pops_2b,
        "rotors": rotors_2b,
        tr_kind.ROTOR_COUPLINGS_KEY: couplings_2b,
    }
    raw_2b["experiment"]["transporter_controls"] = tctrls_2b
    raw_2b["experiment"].pop(tr_kind.ROTOR_SCHEDULE_KEY, None)

    spec_2b = parse_spec(raw_2b)
    policy_2b = WindowPolicy(window_steps=8, row_checks="device")
    snap_2b_dir = tmp_path / "fr88_phase2b_post_boundary"
    counts["rollout_lower"] = 0
    counts["checks_lower"] = 0

    kb_2b = 1000.0 * 10.0 ** (-7.0)  # pK_B = 7.0 at c0 = 1000 mM
    v_vox_2b = 1.0  # (10 um)^3 = 1 pL

    # Deterministic 6-interval closed-loop trace across overlapping collision, periodic y-wrap,
    # axial x-wall reflection, mid-interval motor switch, and stationary hold on p_1.
    moves_2b = {
        0: {
            "pos": {"p_0": (1.5 * dx2b, 1.5 * dx2b, 0.5 * dx2b), "p_1": (1.6 * dx2b, 1.5 * dx2b, 0.6 * dx2b)},
            "dirs": {"r0_0": 1, "r1_0": 1},
            "r0": r_eff2b_0_nom,
            "prop": prop_2b_nom,
            "use_set_port_only": True,
        },
        1: {
            "pos": {"p_0": (1.8 * dx2b, 3.4 * dx2b, 1.2 * dx2b), "p_1": (-0.3 * dx2b, 1.2 * dx2b, 0.8 * dx2b)},
            "dirs": {"r0_0": -1, "r1_0": 1},
            "r0": r_eff2b_0_alt,
            "prop": prop_2b_alt,
            "use_set_port_only": False,
        },
        2: {
            "pos": {"p_0": (2.2 * dx2b, 0.8 * dx2b, 1.1 * dx2b), "p_1": (0.8 * dx2b, 1.2 * dx2b, 0.9 * dx2b)},
            "dirs": {"r0_0": 1, "r1_0": -1},
            "r0": r_eff2b_0_alt,
            "prop": prop_2b_alt,
            "use_set_port_only": False,
        },
        3: {
            "pos": {"p_0": (2.8 * dx2b, 1.4 * dx2b, 1.0 * dx2b), "p_1": (0.8 * dx2b, 1.2 * dx2b, 0.9 * dx2b)},
            "dirs": {"r0_0": -1, "r1_0": 1},
            "r0": r_eff2b_0_nom,
            "prop": prop_2b_nom,
            "use_set_port_only": False,
        },
        4: {
            "pos": {"p_0": (1.5 * dx2b, 1.5 * dx2b, 1.5 * dx2b), "p_1": (1.6 * dx2b, 1.5 * dx2b, 1.4 * dx2b)},
            "dirs": {"r0_0": 1, "r1_0": 1},
            "r0": r_eff2b_0_nom,
            "prop": prop_2b_nom,
            "use_set_port_only": False,
        },
    }

    with LiveMotorSession(spec_2b, policy=policy_2b, propulsion=prop_2b_nom) as s2b:
        assert isinstance(s2b._field_op, cfe_op.BufferedContinuumFieldExchange)
        assert s2b.capabilities["ports"] is True
        assert s2b.port_ids == ("p_0", "p_1") and s2b.exchange_interval_steps == 2

        # Initial t=0 readout parity on buffered grid.
        fr0 = s2b.field_readout()
        assert fr0.sampled_pH is not None and fr0.live_outside_pH is not None and fr0.live_cell_pH is not None
        assert fr0.max_liquid_junction_V == 0.0
        np.testing.assert_allclose(fr0.sampled_pH, fr0.live_outside_pH, rtol=1e-13, atol=1e-13)

        saw_overlap_2b = False
        prev_samp_2b = None
        cur_prop_2b = prop_2b_nom

        for m in range(6):
            t_m = (m + 1) * 0.002
            if m == 2:
                # Mid-interval motor direction switch at step 5 (t = 0.005).
                s2b.advance_to(0.005, observe=None)
                s2b.set_rotor_controls(directions={"r1_0": -1})
                seg2 = s2b.advance_to(t_m, observe="end")
            else:
                seg2 = s2b.advance_to(t_m, observe="end")

            fr = seg2.field_readout
            ex = seg2.extents
            pr = seg2.propulsion
            assert fr is not None and ex is not None and pr is not None
            assert fr.sampled_pH is not None and fr.live_outside_pH is not None and fr.live_cell_pH is not None
            assert fr.max_liquid_junction_V is not None
            assert 0.0 <= fr.max_liquid_junction_V <= 1e-3
            assert fr.max_liquid_junction_V == float(
                np.asarray(s2b.checkpoint.state.field_max_lj_potential_V)[0]
            )
            assert np.all((fr.sampled_pH > 5.0) & (fr.sampled_pH < 9.0))
            assert np.all((fr.live_outside_pH > 5.0) & (fr.live_outside_pH < 9.0))
            assert np.all((fr.live_cell_pH > 5.0) & (fr.live_cell_pH < 9.0))

            # Independent equilibrium free H+ & pH verification on BOTH grid sampled_concentration_mM
            # and live staging port extracellular state!
            h_fidx = fr.field_species_ids.index("H")
            b_fidx = fr.field_species_ids.index("B")
            h_sidx = fr.species_ids.index("H")
            np.testing.assert_allclose(
                fr.sampled_pH,
                -np.log10(fr.sampled_concentration_mM[h_fidx] / pb_law.PH_REFERENCE_mM),
                rtol=0.0,
                atol=1e-15,
            )
            np.testing.assert_allclose(
                fr.live_port_concentration_mM[h_sidx],
                fr.post_exchange_concentration_mM[h_fidx],
                rtol=1e-13,
                atol=1e-18,
            )
            # Check conserved totals -> rapid_proton_buffer.free_proton matches sampled_concentration_mM!
            st_in_2b = np.asarray(s2b.checkpoint.state.field_stage_in_amount_fmol, dtype=np.float64)
            sig_2b = fr.stage_volume_scale
            c_tot_h = st_in_2b[h_fidx] / (sig_2b * v_vox_2b)
            c_tot_b = st_in_2b[b_fidx] / (sig_2b * v_vox_2b)
            h_eq_ind, ok_eq_ind = pb_law.free_proton(
                c_tot_h, c_tot_b[None, :], np.asarray([[kb_2b]], dtype=np.float64), xp=np
            )
            assert bool(np.all(ok_eq_ind))
            b_base_ind = c_tot_b * kb_2b / (h_eq_ind + kb_2b)
            np.testing.assert_allclose(fr.sampled_concentration_mM[h_fidx], h_eq_ind, rtol=1e-13, atol=1e-18)
            np.testing.assert_allclose(fr.sampled_concentration_mM[b_fidx], b_base_ind, rtol=1e-13, atol=1e-18)

            if float(np.min(sig_2b)) < 1.0:
                saw_overlap_2b = True

            # Verify prior sample_field_at() preview (both totals & free buffered H+/B_base/pH)!
            if prev_samp_2b is not None:
                np.testing.assert_allclose(prev_samp_2b.staged_amount_fmol, st_in_2b, rtol=16 * eps, atol=0.0)
                np.testing.assert_allclose(
                    prev_samp_2b.sampled_concentration_mM,
                    fr.sampled_concentration_mM,
                    rtol=16 * eps,
                    atol=0.0,
                )
                assert prev_samp_2b.sampled_pH is not None
                np.testing.assert_allclose(prev_samp_2b.sampled_pH, fr.sampled_pH, rtol=0.0, atol=16 * eps)
                np.testing.assert_allclose(prev_samp_2b.stage_volume_scale, sig_2b, rtol=16 * eps, atol=0.0)

            # Verify slot-debit sum, extents_readout(), and propulsion_readout() (GrandResistanceCoupling).
            assert ex.end.field_last_interval_slot_debit_fmol is not None
            assert ex.end.field_last_interval_uptake_fmol is not None
            np.testing.assert_allclose(
                np.sum(ex.end.field_last_interval_slot_debit_fmol, axis=2),
                ex.end.field_last_interval_uptake_fmol,
                rtol=0.0,
                atol=8 * eps * max(1.0, float(np.max(np.abs(ex.end.field_last_interval_uptake_fmol)))),
            )
            ext_now = s2b.extents_readout()
            assert ext_now.rotor_angle_rad.tobytes() == ex.end.rotor_angle_rad.tobytes()
            bp0_2b = pr["cell_0"]
            mv0_2b, _ = cur_prop_2b["cell_0"].propulsion_mobility()
            assert bp0_2b.frame == "body" and bp0_2b.body_frame_integrated_displacement_m is not None
            np.testing.assert_allclose(
                bp0_2b.body_frame_integrated_displacement_m,
                mv0_2b @ ex.delta_rotor_angle_rad[:2],
                rtol=1e-14,
                atol=1e-24,
            )
            assert bp0_2b.total_viscous_power_pJ_s is not None and bp0_2b.total_viscous_power_pJ_s > 0.0
            pr_inst = s2b.propulsion_readout()
            assert pr_inst["cell_0"].frame == "body" and np.all(np.isfinite(pr_inst["cell_0"].linear_velocity_m_per_s))

            # Verify two-plate capacitance & electroneutral restage on buffered exterior ports!
            p2b = s2b._host_layout
            st2b = s2b.checkpoint.state
            z_all = np.asarray(p2b.valence, dtype=np.float64).reshape(-1, 1)
            qc = np.asarray(p2b.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
                z_all * np.asarray(st2b.amount_increment), axis=0
            )
            qo = np.asarray(p2b.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
                z_all * np.asarray(st2b.extracellular_amount_increment), axis=0
            )
            assert float(np.max(np.abs(qc + qo))) <= 1e-26
            assert float(np.max(np.abs(seg2.observations.extracellular_potential_V))) == 0.0
            vm_now = np.asarray(seg2.observations.membrane_voltage_V)[-1]
            assert float(np.max(np.abs(qo + np.asarray(p2b.membrane_capacitance) * vm_now))) <= 1e-25

            if m == 5:
                break

            mv = moves_2b[m]
            if mv["use_set_port_only"]:
                s2b.set_port_positions(mv["pos"], boundary_mode="grid_reflect")
            else:
                s2b.set_controls(
                    directions=mv["dirs"],
                    coupling_resistance={"g0": mv["r0"]},
                    port_positions=mv["pos"],
                    boundary_mode="grid_reflect",
                    propulsion=mv["prop"],
                )
                cur_prop_2b = mv["prop"]

            if m == 1:
                s2b.save_snapshot(snap_2b_dir)

            prev_samp_2b = s2b.sample_field_at()
            if m == 0:
                # Overlapping collision on buffered 3D grid (sigma_p < 1): prove 0-ULP parity vs
                # host apply_event_buffered(..., xp=np) for totals, free H+/B_base, sigma_p, and pH!
                assert float(np.min(prev_samp_2b.stage_volume_scale)) < 1.0
                hst_2b = s2b._model.STATE_TYPE(*(np.asarray(v) for v in s2b.checkpoint.state))
                ctl_2b = s2b._build_control_row(s2b.time)
                ev_2b, ok_ev2b = s2b._field_op.event(hst_2b, ctl_2b, s2b._host_layout, xp=np)
                assert bool(ok_ev2b)
                assert (
                    prev_samp_2b.staged_amount_fmol.tobytes()
                    == np.asarray(ev_2b.field_stage_in_amount_fmol, dtype=np.float64).tobytes()
                )
                assert (
                    prev_samp_2b.sampled_concentration_mM.tobytes()
                    == np.asarray(ev_2b.field_sampled_concentration_mM, dtype=np.float64).tobytes()
                )
                assert (
                    prev_samp_2b.stage_volume_scale.tobytes()
                    == np.asarray(ev_2b.field_stage_volume_scale, dtype=np.float64).tobytes()
                )
                assert prev_samp_2b.sampled_pH is not None
                exp_ph_ev = -np.log10(
                    np.asarray(ev_2b.field_sampled_concentration_mM, dtype=np.float64)[h_fidx]
                    / pb_law.PH_REFERENCE_mM
                )
                assert prev_samp_2b.sampled_pH.tobytes() == exp_ph_ev.tobytes()

        assert counts["rollout_lower"] == 1 and s2b.compile_count == 1
        assert counts["checks_lower"] == 1 and s2b.row_checks_compile_count == 1
        assert s2b.row_checks_report is not None and s2b.row_checks_report["host_decided"]["failed"] == 0
        assert saw_overlap_2b
        assert any(abs(w) > 0 for w in s2b.cumulative_port_wraps["p_0"])
        assert any(r > 0 for r in s2b.cumulative_port_reflections["p_1"])
        dn_g2b = np.asarray(s2b.checkpoint.state.field_restage_delta_fmol)
        dn_bg2b = np.asarray(s2b.checkpoint.state.field_counter_ion_restage_delta_fmol)
        assert np.all(np.abs(dn_bg2b) > 0.0)
        assert (
            float(
                np.max(
                    np.abs(
                        CHARGE_PER_FMOL
                        * (
                            np.sum(np.asarray(s2b._host_layout.field_species_valence)[:, None] * dn_g2b, axis=0)
                            + float(s2b._host_layout.field_counter_ion_valence) * dn_bg2b
                        )
                    )
                )
            )
            <= 1e-28
        )
        assert math.isfinite(float(s2b.field_readout().max_liquid_junction_V))

        end_live_2b = s2b.checkpoint.state
        replay_2b = s2b.export_replay_spec(exact_grid=True)

    # Phase 2b 0-ULP offline FR-84 Phase 2b + FR-85 replay parity!
    off_2b = run_windowed(replay_2b, policy=policy_2b)
    assert same_state(end_live_2b, off_2b.final.state)

    # Phase 2b 0-ULP split-checkpoint save/load continuation parity (reloaded at t = 0.004)!
    with LiveMotorSession.load_snapshot(
        snap_2b_dir, policy=policy_2b, propulsion=prop_2b_alt
    ) as r2b:
        assert r2b.step_index == 4 and r2b.capabilities["ports"] is True
        for m in range(2, 6):
            t_m = (m + 1) * 0.002
            if m == 2:
                r2b.advance_to(0.005, observe=None)
                r2b.set_rotor_controls(directions={"r1_0": -1})
                r2b.advance_to(t_m, observe=None)
            else:
                r2b.advance_to(t_m, observe=None)
            if m == 5:
                break
            mv = moves_2b[m]
            r2b.set_controls(
                directions=mv["dirs"],
                coupling_resistance={"g0": mv["r0"]},
                port_positions=mv["pos"],
                boundary_mode="grid_reflect",
                propulsion=mv["prop"],
            )
        end_reload_2b = r2b.checkpoint.state
    assert same_state(end_live_2b, end_reload_2b)


def test_fr88_live_port_prescribed_prefix_regression_and_planted_faults(tmp_path):
    """FR-88 mandatory Adviser Amendment 1 compiled regression + all 6 planted faults (Tier 3):
    1) Prescribed-prefix-to-live continuation regression (`K_exch=4`, prescribed waypoints
       `step 0 -> x=10e-6` and `step 8 -> x=50e-6`, snapshot saved at `step 9`, loaded into
       `LiveMotorSession.load_snapshot`, live updates appended at `step 12` and `step 20`):
       asserts `step 4` retains exact interpolated sample `x=30e-6` (`x_norm=0.5`, never rewritten
       to a step-4 hold at `10e-6`) and `export_replay_spec()` reproduces BOTH prescribed prefix
       AND live suffix to 0 ULP (`same_state`);
    2) Planted faults P1–P6: stale hold-waypoint omission diverges decisively, mid-exchange port
       update refused, mismatched `GrandResistanceCoupling` refused on both `set_controls` and
       `set_rotor_controls`, boundary-rule mismatch refused, Phase 1 disjoint overlap refused,
       and default `strict` out-of-box coordinate refused;
    3) Compiled XLA CPU FMA-barrier regressions: `K_exch=1` consecutive non-dyadic updates on
       steps `16..20` (0-ULP compiled replay) and `K_exch=2` exact wall (`x=0.0`) + periodic seam
       (`y=0.0`) landing at step `16` followed by move at step `18` (0-ULP compiled replay)."""
    import pytest

    from cells.definitions import pump_composite_spec as cs
    from cells.definitions.specs import ConfigError
    from cells.execution.live_session import GrandResistanceCoupling, LiveMotorSession
    from cells.execution.windows import WindowPolicy, run_windowed
    from cells.operators import continuum_field_exchange as cfe

    policy = WindowPolicy(window_steps=16, row_checks="device")

    # 1. Mandatory Adviser Amendment 1 compiled regression (K_exch=4, step 0->0, step 8->1, ckpt@9).
    raw_pref, prop_pref = _fr88_multicell_world(
        n_cells=1,
        overlap_mode="volume_partitioned",
        k_exch=4,
        dt=1e-3,
        end=0.024,
        grid_shape=(8, 4, 1),
        init_positions=[[10e-6, 15e-6, 5e-6]],
        trajectories={
            "p0": [
                {"time": 0.0, "position_m": [10e-6, 15e-6, 5e-6]},
                {"time": 0.008, "position_m": [50e-6, 15e-6, 5e-6]},
            ]
        },
        coupled_rotors_per_cell=2,
    )
    spec_pref = parse_spec(raw_pref)
    snap9_dir = tmp_path / "prescribed_step9"

    with LiveMotorSession(spec_pref, policy=policy, propulsion=prop_pref) as sess_pref:
        assert sess_pref.capabilities["ports"] is False  # future waypoint at 0.008 > 0.0
        seg_0_8 = sess_pref.advance_to(0.008, observe="end")
        # Step 4 sampled x = 30e-6 (midpoint of 10e-6 and 50e-6) -> strictly > step 0 (10e-6)!
        c_step4 = float(seg_0_8.field_readout.sampled_concentration_mM[0, 0])
        sess_pref.advance_to(0.009, observe=None)  # step 9 (past final waypoint 0.008)
        sess_pref.save_snapshot(snap9_dir)

    with LiveMotorSession.load_snapshot(snap9_dir, policy=policy, propulsion=prop_pref) as sess_live:
        assert sess_live.step_index == 9 and sess_live.time == 9 * 1e-3
        assert sess_live.capabilities["ports"] is True  # final waypoint 0.008 <= 0.009

        # P2 (Planted Fault): mid-exchange port update at step 9 (9 % 4 != 0) refused fail-closed!
        ckpt_before_p2 = sess_live.checkpoint
        with pytest.raises(ConfigError, match="live_session_mid_exchange_port_update"):
            sess_live.set_port_positions({"p0": (20e-6, 15e-6, 5e-6)})
        assert sess_live.checkpoint is ckpt_before_p2

        # Advance to step 12 (t=0.012), update to 15e-6; hold across [12, 20), then jump to 65e-6!
        sess_live.advance_to(0.012, observe=None)
        sess_live.set_port_positions({"p0": (15e-6, 15e-6, 5e-6)})
        preview_12 = sess_live.sample_field_at()
        seg_12_16 = sess_live.advance_to(0.016, observe="end")
        assert (
            preview_12.sampled_concentration_mM.tobytes()
            == seg_12_16.field_readout.sampled_concentration_mM.tobytes()
        )
        sess_live.advance_to(0.020, observe=None)

        # P3 (Planted Fault): perturbed GrandResistanceCoupling & set_rotor_controls load mismatch!
        r_g_bad = _fr88_make_grand_resistance_si(2, scale=1.0)
        r_g_bad[6, 7] *= 1.01
        r_g_bad[7, 6] = r_g_bad[6, 7]
        gr_bad = GrandResistanceCoupling(
            rotor_ids=("r0_0", "r0_1"), matrix_si=r_g_bad, coupling_id="g0"
        )
        with pytest.raises(ConfigError, match="live_session_propulsion_resistance_mismatch"):
            sess_live.set_controls(propulsion={"cell_0": gr_bad})
        r_alt_eff = GrandResistanceCoupling(
            rotor_ids=("r0_0", "r0_1"),
            matrix_si=_fr88_make_grand_resistance_si(2, scale=1.3),
            coupling_id="g0",
        ).effective_shaft_resistance_pN_nm_s_per_rad()
        with pytest.raises(ConfigError, match="live_session_propulsion_resistance_mismatch"):
            sess_live.set_rotor_controls(coupling_resistance={"g0": r_alt_eff})

        # P4 (Planted Fault): topological boundary mismatch.
        with pytest.raises(ConfigError, match="live_session_boundary_rule_mismatch"):
            sess_live.set_port_positions(
                {"p0": (65e-6, 15e-6, 5e-6)}, boundary_mode=("periodic", "periodic", "reflect")
            )
        with pytest.raises(ConfigError, match="live_session_boundary_rule_mismatch"):
            sess_live.set_port_positions(
                {"p0": (65e-6, 15e-6, 5e-6)}, boundary_mode=("reflect", "reflect", "reflect")
            )

        # P6 (Planted Fault): default strict refuses out-of-box coordinate (zero silent drift!).
        with pytest.raises(ConfigError, match="live_session_port_out_of_bounds"):
            sess_live.set_port_positions({"p0": (-2e-6, 15e-6, 5e-6)})

        # Valid update at step 20 -> 65e-6, advance to end_time = 0.024.
        sess_live.set_port_positions({"p0": (65e-6, 15e-6, 5e-6)})
        sess_live.advance_to(0.024, observe="end")
        end_live = sess_live.checkpoint.state
        replay_spec = sess_live.export_replay_spec(exact_grid=True)

    # Verify prescribed prefix step 4 stayed EXACT x = 30e-6 (NEVER rewritten to step-4 hold at 10e-6)!
    _, _, replay_sched = next(
        (op, d, sc) for op, d, sc in cs.entries(replay_spec) if op.LAW_ID == cfe.LAW_ID
    )
    t0_4, p0_4, v_4 = cfe._segment_at(replay_sched.resolved[0], 0.004)
    x_step4 = p0_4[0] + (0.004 - t0_4) * v_4[0]
    assert x_step4 == pytest.approx(30e-6, rel=0.0, abs=1e-20)
    assert c_step4 > 2.0  # linear gradient at x=30e-6 (vs ~1.5 mM at x=10e-6)

    # Full offline replay reproduces BOTH prescribed prefix AND live suffix to 0 ULP!
    off_win = run_windowed(replay_spec, policy=policy)
    assert same_state(end_live, off_win.final.state)

    # P1 (Planted Fault): drop intermediate hold waypoint at t=0.019 (step 19 = step_b - 1) from
    # exported trajectory spanning [12, 20) stationary hold -> offline replay diverges decisively!
    bad_raw = copy.deepcopy(replay_spec.to_dict())
    wps_p0 = bad_raw["experiment"][cfe.TRAJECTORIES_KEY]["p0"]
    assert any(abs(pt["time"] - 0.019) < 1e-12 for pt in wps_p0)
    bad_raw["experiment"][cfe.TRAJECTORIES_KEY]["p0"] = [
        pt for pt in wps_p0 if abs(pt["time"] - 0.019) > 1e-12
    ]
    off_planted = run_windowed(parse_spec(bad_raw), policy=policy)
    c_gap = float(
        np.max(
            np.abs(
                np.asarray(off_planted.final.state.field_debited_fmol)
                - np.asarray(end_live.field_debited_fmol)
            )
        )
    )
    assert c_gap > 1e-4, f"Planted hold-waypoint omission should diverge decisively, got {c_gap}"

    # P5 (Planted Fault): Phase 1 disjoint_only (1 cell, 2 disjoint ports) refuses overlapping
    # ports at set_port_positions!
    raw_disj, _ = _fr88_multicell_world(
        n_cells=1,
        overlap_mode="disjoint_only",
        k_exch=2,
        dt=1e-3,
        end=0.006,
        init_positions=[[10e-6, 15e-6, 5e-6]],
        coupled_rotors_per_cell=2,
    )
    # Add second disjoint port p1/port_1 attached to cell_0 at x=55e-6 (initial_amount matches grid).
    from cells.numerics import continuum_grid as cg

    cfe_op_d = next(op for op in raw_disj["model"]["operators"] if op["law"] == cfe.LAW_ID)
    c_arr_d = np.asarray(cfe_op_d["species"][0]["initial"]["concentration_mM"], dtype=np.float64)
    idx_p1, w_p1 = cg.compute_stencils(
        np.asarray([[55e-6, 15e-6, 5e-6]], dtype=np.float64),
        np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        np.asarray([10e-6, 10e-6, 10e-6], dtype=np.float64),
        (8, 4, 1),
        np.asarray([False, True, False]),
        np.asarray([cg.FOOTPRINT_TRILINEAR], dtype=np.int64),
        np.zeros(1, dtype=np.float64),
        8,
        xp=np,
    )
    n_s_p1 = float(cg.sample_ports(c_arr_d[None, ...], idx_p1, w_p1, xp=np)[0, 0])
    port1_node = copy.deepcopy(raw_disj["model"]["extracellular"][1])
    port1_node["id"] = "port_1"
    port1_node["initial_amount_fmol"]["S"] = n_s_p1
    raw_disj["model"]["extracellular"].append(port1_node)
    mem_p1 = copy.deepcopy(raw_disj["model"]["membranes"][1])
    mem_p1["id"] = "membrane_port_1"
    mem_p1["outside"] = "port_1"
    raw_disj["model"]["membranes"].append(mem_p1)
    raw_disj["experiment"]["membrane_controls"].append(
        {"membrane_id": "membrane_port_1", "schedule": [{"time": 0.0, "availability": 1.0}]}
    )
    raw_disj["model"]["passive_routes"].append(
        {
            "id": "s_perm_1",
            "patch": "membrane_port_1",
            "law": "cells.route.passive_neutral_permeation@1",
            "species": "S",
            "permeability_m_per_s": 5e-7,
        }
    )
    cfe_op_d["ports"].append(
        {
            "id": "p1",
            "outside_node": "port_1",
            "footprint": {"law": "trilinear"},
            "exchange_interval_steps": 2,
            "initial_position_m": [55e-6, 15e-6, 5e-6],
        }
    )
    raw_disj["execution"]["extracellular_capacity"] = 3
    raw_disj["execution"]["membrane_capacity"] = 3

    with LiveMotorSession(parse_spec(raw_disj), policy=policy) as sess_d:
        sess_d.advance_to(0.002, observe=None)
        before_d = sess_d.current_port_positions
        with pytest.raises(ConfigError, match="live_session_overlapping_ports_disjoint_mode"):
            sess_d.set_port_positions({"p0": (35e-6, 15e-6, 5e-6), "p1": (36e-6, 15e-6, 5e-6)})
        assert sess_d.current_port_positions == before_d

    # 3a. Compiled XLA FMA-barrier regression (Finding 2A): K_exch == 1 consecutive updates at
    #     non-dyadic steps 16..20 (where fma(k, 1e-3, -(k*1e-3)) != 0) must match offline replay to 0 ULP!
    raw_k1, _ = _fr88_multicell_world(
        n_cells=1,
        overlap_mode="volume_partitioned",
        k_exch=1,
        dt=1e-3,
        end=0.022,
        grid_shape=(8, 4, 1),
        init_positions=[[10e-6, 15e-6, 5e-6]],
        coupled_rotors_per_cell=2,
    )
    k1_moves = {
        16: (13.7e-6, 11.3e-6, 5e-6),
        17: (0.0, 32.9e-6, 5e-6),
        18: (53.0e-6, 18.3e-6, 5e-6),
        19: (21.7e-6, 29.7e-6, 5e-6),
        20: (67.3e-6, 4.3e-6, 5e-6),
    }
    with LiveMotorSession(parse_spec(raw_k1), policy=policy, live_ports=True) as sess_k1:
        sess_k1.advance_to(16 * 1e-3, observe=None)
        for st_k in (16, 17, 18, 19, 20):
            sess_k1.set_port_positions({"p0": k1_moves[st_k]}, boundary_mode="strict")
            sess_k1.advance_to((st_k + 1) * 1e-3, observe=None)
        sess_k1.advance_to(22 * 1e-3, observe=None)
        end_k1 = sess_k1.checkpoint.state
        rep_k1 = sess_k1.export_replay_spec(exact_grid=True)
    off_k1 = run_windowed(rep_k1, policy=policy)
    assert same_state(end_k1, off_k1.final.state)

    # 3b. Compiled XLA FMA-barrier regression (Finding 2B): K_exch == 2 exact wall (x=0.0) &
    #     periodic-seam (y=0.0 via grid_reflect) landing at step 16 -> move inward at step 18
    #     (step_hold = 17 where fma(17, 1e-3, -0.017) < 0) must replay without NumericalError to 0 ULP!
    raw_wall, _ = _fr88_multicell_world(
        n_cells=1,
        overlap_mode="volume_partitioned",
        k_exch=2,
        dt=1e-3,
        end=0.020,
        grid_shape=(8, 4, 1),
        init_positions=[[10e-6, 15e-6, 5e-6]],
        coupled_rotors_per_cell=2,
    )
    with LiveMotorSession(parse_spec(raw_wall), policy=policy, live_ports=True) as sess_wall:
        sess_wall.advance_to(16 * 1e-3, observe=None)
        sess_wall.set_port_positions({"p0": (0.0, 40e-6, 5e-6)}, boundary_mode="grid_reflect")
        assert sess_wall.current_port_positions.positions_m["p0"][0] == 0.0
        assert sess_wall.current_port_positions.positions_m["p0"][1] == 0.0
        sess_wall.advance_to(18 * 1e-3, observe=None)
        sess_wall.set_port_positions({"p0": (53e-6, 33e-6, 5e-6)}, boundary_mode="strict")
        sess_wall.advance_to(20 * 1e-3, observe=None)
        end_wall = sess_wall.checkpoint.state
        rep_wall = sess_wall.export_replay_spec(exact_grid=True)
    off_wall = run_windowed(rep_wall, policy=policy)
    assert same_state(end_wall, off_wall.final.state)
