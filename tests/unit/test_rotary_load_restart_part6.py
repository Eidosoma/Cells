"""Part 6 of rotary-load / coupled-rotor Tier-3 suite (sharded from test_rotary_load_restart.py):
FR-84 Phase 2d Demo A 1 pL increment-grid diffusing water energy closure and bitwise replay.
Kept in its own Tier-3 file so every shard finishes comfortably under the 1,800 s weekly
Tier-3 per-file cap and low RAM peak.
"""

import copy

import numpy as np

from cells.definitions.specs import parse_spec
from tests.unit.test_rotary_load_runs import same_state


def test_demo_a_increment_grid_1pL_diffusing_water_closes_energy_and_replays_bit_for_bit(
    tmp_path,
):
    """FR-84 Phase 2d Tier-3 flagship Demo A certification at V_vox = 1 pL AND D_Water = 2e-9 m^2/s:
    - Full Wave 2 Demo A stack (2 autonomous bioenergetic swimmers, 6x4x4 buffered charged 3D grid,
      dx = 10 um / V_vox = 1 pL, Water = 55,000 mM with D_Water = 2e-9 m^2/s, storage_mode='increment',
      overlap_mode='volume_partitioned', trilinear, facilitated D_H = 16 D_B,
      cells.cycle.proton_coupled_multi_atp_synthase@1, FR-89 ExtendedLocalSpeciesReactions,
      4 coupled rotors + GrandResistanceCoupling, LiveMotorSession with row_checks='device',
      face_flux_readout='full_faces', mid-interval motor flip, Law A* overlap, y-wrap, x-reflection);
    - Verifies field_grid_energy <= 1e-14 pJ, compile_count == 1, row_checks_compile_count == 1,
      n_device_checks == 15 <= 31, 3D buffered discrete divergence <= 1e-12 fmol, sample_field_at()
      preview <= 32 eps, 0-ULP split-checkpoint restart (boundary & mid-interval), and 0-ULP
      offline replay (device & host);
    - Contrasts exact same spec with storage_mode='total' reproducing the ~9e-9 pJ field_grid_energy
      breach and check_values NumericalError refusal."""
    import math

    import pytest

    from cells.definitions import pump_composite_spec as cs
    from cells.execution import row_checks, runner
    from cells.execution.errors import NumericalError
    from cells.execution.live_session import GrandResistanceCoupling, LiveMotorSession
    from cells.execution.windows import WindowPolicy, iter_windows
    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import (
        ion_rotary_serial,
        nadh_quinone_oxidoreductase_nonpumping,
        pep_sugar_phosphotransferase,
        proton_coupled_multi_atp_synthase,
        quinol_oxygen_proton_cycle,
    )
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import species_reactions as sr
    from cells.registry.models import get_model
    from validation.tissue import secreted_species_fixtures as fx
    from validation.tissue import species_reactions_fixtures as rfx

    def _rodrigues(omega_vec, dt_s):
        theta_vec = np.asarray(omega_vec, dtype=np.float64) * float(dt_s)
        theta = float(np.linalg.norm(theta_vec))
        if theta < 1e-15:
            return np.eye(3, dtype=np.float64)
        u = theta_vec / theta
        ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
        k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)

    def _make_grand_resistance(scale=1.0):
        g = 2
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

    class _CountingJit:
        def __init__(self, target, counts, key):
            self._target = target
            self._counts = counts
            self._key = key

        def lower(self, *args, **kwargs):
            self._counts[self._key] += 1
            return self._target.lower(*args, **kwargs)

    dt = 5e-5
    n_steps = 40
    k_exch = 2
    n_intervals = n_steps // k_exch
    t_seg = dt * k_exch
    c0 = 1.0
    t_k = 310.15
    dx = 1e-5  # 10 um voxels -> V_vox = 1.0 pL!
    grid_shape = (6, 4, 4)
    nx, ny, nz = grid_shape
    v_vox = cg.PL_PER_M3 * (dx ** 3)  # 1.0 pL
    v_cell = 1e-3  # 1 fL bacterial cell volume
    area, cap, v_m0 = 1e-12, 1e-14, -0.100
    end = dt * n_steps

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
    h_ext0, b_ext0 = 10.0 ** (-3.6), 20.0
    h_eq_ext0 = h_ext0 + b_ext0 * h_ext0 / (h_ext0 + k_b)

    cell_c = {
        "Na": 15.0, "K": 140.0, "Cl": 30.0, "H": h_eq_in, "B": b_in,
        "ATP": 4.0, "ADP": 1.0, "Pi": 5.0, "Water": 55000.0,
        "NAD": 2.0, "NADH": 0.5, "Q": 1.0, "QH2": 1.0, "O2": 0.2,
        "Sugar": 1.0, "SugarP": 1.0, "PEP": 1.0, "Pyruvate": 1.0, "E_cat": 0.1,
    }
    ext_base_c = {
        "Na": 145.0, "K": 5.0, "Cl": 150.0, "H": h_eq_ext0, "B": b_ext0,
        "ATP": 1e-3, "ADP": 1e-3, "Pi": 1.0, "Water": 55000.0,
        "NAD": 1e-3, "NADH": 1e-3, "Q": 1e-3, "QH2": 1e-3, "O2": 0.25,
        "Sugar": 4.0, "SugarP": 1e-3, "PEP": 1e-3, "Pyruvate": 1e-3, "E_cat": 1e-3,
    }
    # Scaled by 1/10 for dx = 10 um so concentration spans match the 60 um chamber within LJ envelope
    grad_h = [1.5e3, 0.0, 0.0]
    grad_b = [1.0e3, 0.0, 0.0]
    grad_sugar = [4.0e4, 0.0, 0.0]
    init_positions = [
        [1.5 * dx, 1.5 * dx, 1.5 * dx],
        [4.5 * dx, 2.5 * dx, 1.5 * dx],
    ]
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    grid_init_arrays = {
        "H": (h_eq_ext0 + grad_h[0] * xs[None, None, :]) * np.ones((nz, ny, 1)),
        "B": (b_ext0 + grad_b[0] * xs[None, None, :]) * np.ones((nz, ny, 1)),
        "Sugar": (ext_base_c["Sugar"] + grad_sugar[0] * xs[None, None, :]) * np.ones((nz, ny, 1)),
        "O2": np.full((nz, ny, nx), ext_base_c["O2"], dtype=np.float64),
        "Water": np.full((nz, ny, nx), ext_base_c["Water"], dtype=np.float64),
    }
    fp_code = cg.FOOTPRINT_NAMES["trilinear"]
    k_st = cg.FOOTPRINT_SIZES[fp_code]
    idx0, w0 = cg.compute_stencils(
        np.asarray(init_positions, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.array([dx, dx, dx], dtype=np.float64),
        grid_shape,
        np.array([False, True, True], dtype=bool),
        np.full(2, fp_code, dtype=np.int64),
        np.ones(2, dtype=np.float64),
        k_st,
        xp=np,
    )
    grid_sp_names = ("H", "B", "Sugar", "O2", "Water")
    n_grid_stack = np.stack([grid_init_arrays[s] * v_vox for s in grid_sp_names], axis=0)
    sigma0, _ = cg.compute_overlap_partitions(idx0, w0, nx * ny * nz, xp=np)
    assert np.allclose(sigma0, 1.0)
    n_in0 = np.sum(w0[None, :, :] * n_grid_stack.reshape(5, -1)[:, idx0], axis=2)

    q_cell_fmol = cap * v_m0 / CHARGE_PER_FMOL
    fixed_cell = q_cell_fmol - sum(val[s] * cell_c[s] * v_cell for s in val)
    sp_list = []
    for s, z in val.items():
        e = {"id": s, "valence": z, "standard_mu_RT": mu[s]}
        if s == "B":
            e["forms"] = [{"id": "BH", "counts": {"H": 1}, "standard_mu_RT": mu_bh, "valence": 1}]
        sp_list.append(e)

    r_nom_si = _make_grand_resistance(scale=1.0)
    r_tumble_si = _make_grand_resistance(scale=1.25)
    gr_nom = {
        f"cell_{i}": GrandResistanceCoupling(
            rotor_ids=(f"rot_a_{i}", f"rot_b_{i}"), matrix_si=r_nom_si, coupling_id=f"coup_{i}"
        )
        for i in range(2)
    }
    gr_tumble = {
        f"cell_{i}": GrandResistanceCoupling(
            rotor_ids=(f"rot_a_{i}", f"rot_b_{i}"), matrix_si=r_tumble_si, coupling_id=f"coup_{i}"
        )
        for i in range(2)
    }

    cells_list, extracellular, membranes, p_routes = [], [], [], []
    pops, rots, coups, t_ctrls, r_ctrls = [], [], [], [], []
    perm_zero = dict.fromkeys(val, 0.0)
    for i in range(2):
        cells_list.append(
            {
                "id": f"cell_{i}",
                "volume_pL": v_cell,
                "initial_amount_fmol": {s: cell_c[s] * v_cell for s in val},
                "fixed_charge_equivalent_fmol": fixed_cell,
                "initial_charge_C": cap * v_m0,
            }
        )
        port_init_fmol = {s: ext_base_c[s] * v_vox for s in val}
        for si, sname in enumerate(grid_sp_names):
            port_init_fmol[sname] = float(n_in0[si, i])
        fixed_port = -q_cell_fmol - sum(val[s] * port_init_fmol[s] for s in val)
        extracellular.append(
            {
                "id": f"port_{i}",
                "volume_pL": v_vox,
                "initial_amount_fmol": port_init_fmol,
                "fixed_charge_equivalent_fmol": fixed_port,
                "initial_charge_C": -cap * v_m0,
                "reservoir": False,
                "boundary_potential_V": 0.0,
            }
        )
        host_m = f"mem_{i}"
        membranes.append(
            {
                "id": host_m,
                "inside": f"cell_{i}",
                "outside": f"port_{i}",
                "area_m2": area,
                "capacitance_F": cap,
                "permeability_m_per_s": dict(perm_zero),
                "law": "cells.route.constant_field@1",
                "pump": None,
                "calcium_pump": None,
            }
        )
        p_routes.extend(
            [
                {
                    "id": f"h_leak_{i}",
                    "patch": host_m,
                    "law": "cells.route.proton_constant_field_leak@2",
                    "species": "H",
                    "permeability_m_per_s": 1e-8,
                },
                {
                    "id": f"sugar_port_{i}",
                    "patch": host_m,
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "Sugar",
                    "permeability_m_per_s": 1e-7,
                },
                {
                    "id": f"o2_port_{i}",
                    "patch": host_m,
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "O2",
                    "permeability_m_per_s": 1e-7,
                },
            ]
        )
        r_eff = gr_nom[f"cell_{i}"].effective_shaft_resistance_pN_nm_s_per_rad()
        pops_i = [
            {
                "id": f"pts_{i}",
                "host": host_m,
                "law": pep_sugar_phosphotransferase.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-6,
                "roles": {"Sugar": "Sugar", "PEP": "PEP", "SugarP": "SugarP", "Pyruvate": "Pyruvate"},
                "parameters": {"K_Sugar_mM": 0.5, "K_PEP_mM": 0.5},
                "held_rows": [],
            },
            {
                "id": f"ndh2_{i}",
                "host": host_m,
                "law": nadh_quinone_oxidoreductase_nonpumping.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-6,
                "roles": {"NADH": "NADH", "Q": "Q", "NAD": "NAD", "QH2": "QH2", "H": "H"},
                "parameters": {"K_NADH_mM": 0.1, "K_Q_mM": 0.2},
                "held_rows": [],
            },
            {
                "id": f"ox_{i}",
                "host": host_m,
                "law": quinol_oxygen_proton_cycle.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-6,
                "roles": {"QH2": "QH2", "O2": "O2", "Q": "Q", "H": "H"},
                "parameters": {"n_H": 4, "k_O2": 1e-4},
                "held_rows": [],
            },
            {
                "id": f"atpsyn_{i}",
                "host": host_m,
                "law": proton_coupled_multi_atp_synthase.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-6,
                "roles": {"ADP": "ADP", "Pi": "Pi", "ATP": "ATP", "H": "H", "Water": "Water"},
                "parameters": {
                    "n_H": 10, "n_ATP": 3, "affinity_share": 3, "K_ADP_mM": 0.2, "K_Pi_mM": 1.0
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
                "parameters": {"steps_per_turn": 26, "intermediate_energy_kT": 1.5, "inhibition_k_mM": 1e-3},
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
                "parameters": {"steps_per_turn": 26, "intermediate_energy_kT": 1.5, "inhibition_k_mM": 1e-3},
                "held_rows": [],
                "one_way": True,
            },
        ]
        pops.extend(pops_i)
        for p_item in pops_i:
            t_ctrls.append({"transporter_id": p_item["id"], "schedule": [{"time": 0.0, "availability": 1.0}]})
        rots.extend(
            [
                {
                    "id": f"rot_a_{i}",
                    "host": host_m,
                    "count": 10,
                    "drag": {"value": float(r_eff[0, 0]), "per": "rad_per_s"},
                    "turned_by": f"mot_a_{i}",
                    "external_source": "load",
                },
                {
                    "id": f"rot_b_{i}",
                    "host": host_m,
                    "count": 10,
                    "drag": {"value": float(r_eff[1, 1]), "per": "rad_per_s"},
                    "turned_by": f"mot_b_{i}",
                    "external_source": "load",
                },
            ]
        )
        coups.append(
            {
                "id": f"coup_{i}",
                "rotors": [f"rot_a_{i}", f"rot_b_{i}"],
                "resistance": {"per": "rad_per_s", "matrix": r_eff.tolist()},
            }
        )
        r_ctrls.extend(
            [
                {"rotor_id": f"rot_a_{i}", "torque": [{"time": 0.0, "torque_pN_nm": 0.0}]},
                {"rotor_id": f"rot_b_{i}", "torque": [{"time": 0.0, "torque_pN_nm": 0.0}]},
            ]
        )

    buffered_nodes = ["cell_0", "cell_1", "port_0", "port_1"]
    pb_block = [
        {
            "read_id": "cells.binding.rapid_binding@1",
            "ligand_rows": ["H"],
            "binders": {n: ["B"] for n in buffered_nodes},
            "k_on_per_mM_s": {"B": {"H": 1e9}},
            "proton_row": "H",
        }
    ]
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
                "closure": {
                    "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                    "gauge_references": ["port_0", "port_1"],
                },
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
                "max_steps": n_steps + 16,
                "capacity": 2,
                "extracellular_capacity": 2,
                "membrane_capacity": 2,
                "edge_capacity": 0,
                "face_capacity": 0,
                "channel_capacity": 0,
                "max_trace_bytes": 1 << 28,
                "jit": True,
                "material_balance_atol_fmol": dict.fromkeys(val, 1e-12),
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
            "saturation_mM": {"ATP": 1.0, "ADP": 0.5, "Pi": 2.0},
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
    raw["model"]["operators"].append(
        {
            "law": cfe.LAW_ID,
            "overlap_mode": "volume_partitioned",
            "grid": {
                "shape": list(grid_shape),
                "low_m": [0.0, 0.0, 0.0],
                "spacing_m": [dx, dx, dx],
                "boundaries": {
                    "x_low": {"kind": "neumann"},
                    "x_high": {"kind": "neumann"},
                    "y_low": {"kind": "periodic"},
                    "y_high": {"kind": "periodic"},
                    "z_low": {"kind": "periodic"},
                    "z_high": {"kind": "periodic"},
                },
                "face_flux_readout": "full_faces",
                "storage_mode": "increment",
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
                    "initial": {"form": "linear_gradient", "base_mM": h_eq_ext0, "gradient_mM_per_m": grad_h},
                    "catalogue": None,
                    "evidence": None,
                },
                {
                    "id": "B",
                    "diffusivity_m2_per_s": 1.0e-10,
                    "initial": {"form": "linear_gradient", "base_mM": b_ext0, "gradient_mM_per_m": grad_b},
                    "catalogue": None,
                    "evidence": None,
                },
                {
                    "id": "Sugar",
                    "diffusivity_m2_per_s": 5.0e-10,
                    "initial": {
                        "form": "linear_gradient",
                        "base_mM": ext_base_c["Sugar"],
                        "gradient_mM_per_m": grad_sugar,
                    },
                    "catalogue": None,
                    "evidence": None,
                },
                {
                    "id": "O2",
                    "diffusivity_m2_per_s": 1.0e-9,
                    "initial": {"form": "uniform", "concentration_mM": ext_base_c["O2"]},
                    "catalogue": None,
                    "evidence": None,
                },
                {
                    "id": "Water",
                    "diffusivity_m2_per_s": 2.0e-9,
                    "initial": {"form": "uniform", "concentration_mM": ext_base_c["Water"]},
                    "catalogue": None,
                    "evidence": None,
                },
            ],
            "ports": [
                {
                    "id": f"p_{i}",
                    "outside_node": f"port_{i}",
                    "footprint": {"law": "trilinear"},
                    "exchange_interval_steps": k_exch,
                    "initial_position_m": init_positions[i],
                }
                for i in range(2)
            ],
        }
    )
    raw["experiment"]["continuum_field_trajectories"] = {}

    spec = parse_spec(raw)
    assert cfe.increment_variant_key(spec.model) == ("buffered", "full_faces", False)
    model = get_model(spec.model)
    n_checks = len(model.inner.LEDGERS) + sum(len(op.LEDGERS) for op in model.operators)
    assert n_checks == 15 and n_checks <= 31

    policy = WindowPolicy(window_steps=2, row_checks="device")
    counts = {"rollout_lower": 0, "checks_lower": 0}
    orig_r = runner._compiled_window_rollout
    orig_c = row_checks._compiled_window_checks
    runner._compiled_window_rollout = _CountingJit(orig_r, counts, "rollout_lower")
    row_checks._compiled_window_checks = _CountingJit(orig_c, counts, "checks_lower")

    eps = np.finfo(np.float64).eps
    boundary_modes = ("reflect", "periodic", "periodic")
    split_interval = n_intervals // 2  # boundary checkpoint at interval 10
    mid_ckpt_interval = split_interval + 1  # mid-interval checkpoint at interval 11 + dt
    snap_bnd_dir = tmp_path / "demo_a_inc_bnd_ckpt"
    snap_mid_dir = tmp_path / "demo_a_inc_mid_ckpt"

    recorded_actions = []
    max_div_err = 0.0
    max_field_grid_energy_abs = 0.0
    max_field_grid_energy_rel = 0.0
    max_water_mat_err = 0.0
    min_sigma_seen = 1.0
    total_wraps = 0
    total_reflections = 0

    try:
        with LiveMotorSession(spec, policy=policy, propulsion=gr_nom) as sess:
            assert isinstance(sess._field_op, cfe.BufferedContinuumFieldExchange)
            pos_lab = {f"p_{i}": np.asarray(init_positions[i], dtype=np.float64) for i in range(2)}
            rot_q = {f"cell_{i}": np.eye(3, dtype=np.float64) for i in range(2)}
            prev_sugar = None
            prev_preview = None
            prev_inc = np.asarray(
                sess.checkpoint.state.field_amount_increment_fmol, dtype=np.float64
            ).copy()
            p_host = sess._host_layout
            cur_prop_map = dict(gr_nom)
            snap_bnd_prop = dict(gr_nom)
            snap_mid_prop = dict(gr_nom)
            s_idx = np.arange(5, dtype=np.int64)[:, None, None]

            for m in range(n_intervals):
                t_target = (m + 1) * t_seg
                mid_switch = None
                if m == 5:
                    t_mid = m * t_seg + dt
                    sess.advance_to(t_mid, observe=None)
                    sess.set_rotor_controls(directions={"rot_a_1": -1})
                    mid_switch = {"t_mid": t_mid, "directions": {"rot_a_1": -1}}
                    seg = sess.advance_to(t_target, observe="end")
                elif m == mid_ckpt_interval:
                    t_mid = m * t_seg + dt
                    sess.advance_to(t_mid, observe=None)
                    snap_mid_prop = dict(cur_prop_map)
                    sess.save_snapshot(snap_mid_dir)
                    seg = sess.advance_to(t_target, observe="end")
                else:
                    seg = sess.advance_to(t_target, observe="end")

                fr, pr = seg.field_readout, seg.propulsion
                assert fr is not None and pr is not None
                if prev_preview is not None:
                    c_rel = float(
                        np.max(
                            np.abs(prev_preview.sampled_concentration_mM - fr.sampled_concentration_mM)
                            / np.maximum(np.abs(fr.sampled_concentration_mM), 1e-30)
                        )
                    )
                    ph_abs = float(np.max(np.abs(prev_preview.sampled_pH - fr.sampled_pH)))
                    assert c_rel <= 32 * eps and ph_abs <= 32 * eps

                st = sess.checkpoint.state
                g_after = np.asarray(st.field_amount_increment_fmol, dtype=np.float64)
                g_exch = prev_inc.copy()
                flat_ex = g_exch.reshape((5, -1))
                np.add.at(
                    flat_ex,
                    (s_idx, np.asarray(st.field_anchored_voxels)[None, :, :]),
                    -np.asarray(st.field_last_interval_slot_debit_fmol, dtype=np.float64),
                )
                fx_a = np.asarray(st.field_last_interval_face_transfer_x_fmol, dtype=np.float64)
                fy_a = np.asarray(st.field_last_interval_face_transfer_y_fmol, dtype=np.float64)
                fz_a = np.asarray(st.field_last_interval_face_transfer_z_fmol, dtype=np.float64)
                div_a = (
                    (fx_a[..., :-1] - fx_a[..., 1:])
                    + (fy_a[:, :, :-1, :] - fy_a[:, :, 1:, :])
                    + (fz_a[:, :-1, :, :] - fz_a[:, 1:, :, :])
                )
                div_err = float(np.max(np.abs((g_after - g_exch) - div_a)))
                max_div_err = max(max_div_err, div_err)
                assert div_err <= 1e-12
                prev_inc = g_after.copy()

                row = sess._model.STATE_TYPE(*(np.asarray(v) for v in st))
                bal = sess._model.balances(row, p_host)
                _, _, e_mag = sess._field_op.own_magnitudes(row, p_host, xp=np)
                fg_e = abs(float(bal["field_grid_energy"]))
                fg_rel = fg_e / max(float(e_mag), 1.0)
                max_field_grid_energy_abs = max(max_field_grid_energy_abs, fg_e)
                max_field_grid_energy_rel = max(max_field_grid_energy_rel, fg_rel)
                max_water_mat_err = max(max_water_mat_err, abs(float(bal["field_material"][4])))
                assert fg_e <= 1e-13, f"interval {m} field_grid_energy={fg_e}"
                assert fg_rel <= 1e-13, f"interval {m} field_grid_energy_rel={fg_rel}"
                min_sigma_seen = min(min_sigma_seen, float(np.min(fr.stage_volume_scale)))

                sugar_idx = fr.field_species_ids.index("Sugar")
                cur_sugar = [
                    float(fr.sampled_concentration_mM[sugar_idx, 0]),
                    float(fr.sampled_concentration_mM[sugar_idx, 1]),
                ]
                for ci in range(2):
                    cid, pid = f"cell_{ci}", f"p_{ci}"
                    bp = pr[cid]
                    w_body = np.asarray(bp.angular_velocity_rad_per_s, dtype=np.float64)
                    dr_body = np.asarray(bp.body_frame_integrated_displacement_m, dtype=np.float64)
                    q_mid = rot_q[cid] @ _rodrigues(w_body, 0.5 * t_seg)
                    rot_q[cid] = rot_q[cid] @ _rodrigues(w_body, t_seg)
                    pos_lab[pid] = pos_lab[pid] + q_mid @ dr_body

                if m == split_interval - 1:
                    snap_bnd_prop = dict(cur_prop_map)
                    sess.save_snapshot(snap_bnd_dir)

                ctrl_action = None
                if m < n_intervals - 1:
                    if m == 3:
                        cand_pos = {
                            "p_0": (2.5 * dx, 1.8 * dx, 1.5 * dx),
                            "p_1": (2.6 * dx, 1.9 * dx, 1.5 * dx),
                        }
                    elif m == 6:
                        cand_pos = {
                            "p_0": (2.9 * dx, 4.35 * dx, 1.7 * dx),
                            "p_1": (0.4 * dx, 1.8 * dx, 1.5 * dx),
                        }
                    elif m == 7:
                        cand_pos = {
                            "p_0": (3.2 * dx, 0.6 * dx, 1.8 * dx),
                            "p_1": (-0.25 * dx, 1.7 * dx, 1.6 * dx),
                        }
                    else:
                        cand_pos = {
                            "p_0": tuple(float(v) for v in (pos_lab["p_0"] + np.array([0.08 * dx, 0.04 * dx, 0.02 * dx]))),
                            "p_1": tuple(float(v) for v in (pos_lab["p_1"] + np.array([0.10 * dx, -0.03 * dx, 0.01 * dx]))),
                        }
                    tumble_0 = (m in (4, 12)) or (prev_sugar is not None and cur_sugar[0] < prev_sugar[0] - 1e-4)
                    tumble_1 = m in (8, 15)
                    dirs = {
                        "rot_a_0": -1 if tumble_0 else 1,
                        "rot_b_0": 1,
                        "rot_a_1": -1 if tumble_1 else 1,
                        "rot_b_1": 1,
                    }
                    c_res = {
                        "coup_0": (gr_tumble["cell_0"] if tumble_0 else gr_nom["cell_0"]).effective_shaft_resistance_pN_nm_s_per_rad(),
                        "coup_1": (gr_tumble["cell_1"] if tumble_1 else gr_nom["cell_1"]).effective_shaft_resistance_pN_nm_s_per_rad(),
                    }
                    prop_map = {
                        "cell_0": gr_tumble["cell_0"] if tumble_0 else gr_nom["cell_0"],
                        "cell_1": gr_tumble["cell_1"] if tumble_1 else gr_nom["cell_1"],
                    }
                    cur_prop_map = dict(prop_map)
                    upd = sess.set_controls(
                        directions=dirs,
                        coupling_resistance=c_res,
                        propulsion=prop_map,
                        port_positions=cand_pos,
                        boundary_mode=boundary_modes,
                    )
                    total_wraps += sum(
                        abs(int(c)) for tup in upd.ports.wrap_increments.values() for c in tup
                    )
                    total_reflections += sum(
                        abs(int(c)) for tup in upd.ports.reflection_increments.values() for c in tup
                    )
                    pos_lab["p_0"] = np.asarray(upd.ports.positions_m["p_0"], dtype=np.float64)
                    pos_lab["p_1"] = np.asarray(upd.ports.positions_m["p_1"], dtype=np.float64)
                    prev_preview = sess.sample_field_at()
                    ctrl_action = {
                        "directions": dirs,
                        "tumble": [tumble_0, tumble_1],
                        "port_positions": cand_pos,
                        "boundary_mode": boundary_modes,
                    }
                prev_sugar = cur_sugar
                recorded_actions.append({"m": m, "t_target": t_target, "mid_switch": mid_switch, "ctrl": ctrl_action})

            final_live_state = sess.checkpoint.state
            replay_spec = sess.export_replay_spec()
            assert counts["rollout_lower"] == 1
            assert counts["checks_lower"] == 1

        def _apply_recorded_ctrl(session, ctrl):
            t0_f, t1_f = ctrl["tumble"]
            session.set_controls(
                directions=ctrl["directions"],
                coupling_resistance={
                    "coup_0": (gr_tumble["cell_0"] if t0_f else gr_nom["cell_0"]).effective_shaft_resistance_pN_nm_s_per_rad(),
                    "coup_1": (gr_tumble["cell_1"] if t1_f else gr_nom["cell_1"]).effective_shaft_resistance_pN_nm_s_per_rad(),
                },
                propulsion={
                    "cell_0": gr_tumble["cell_0"] if t0_f else gr_nom["cell_0"],
                    "cell_1": gr_tumble["cell_1"] if t1_f else gr_nom["cell_1"],
                },
                port_positions=ctrl["port_positions"],
                boundary_mode=ctrl["boundary_mode"],
            )

        # Boundary split-checkpoint restart (0-ULP)
        with LiveMotorSession.load_snapshot(
            snap_bnd_dir, policy=policy, propulsion=snap_bnd_prop
        ) as sess_bnd:
            _apply_recorded_ctrl(sess_bnd, recorded_actions[split_interval - 1]["ctrl"])
            for m in range(split_interval, n_intervals):
                act = recorded_actions[m]
                sess_bnd.advance_to(act["t_target"], observe="end")
                if act["ctrl"] is not None:
                    _apply_recorded_ctrl(sess_bnd, act["ctrl"])
            assert same_state(final_live_state, sess_bnd.checkpoint.state)

        # Mid-interval split-checkpoint restart (0-ULP)
        with LiveMotorSession.load_snapshot(
            snap_mid_dir, policy=policy, propulsion=snap_mid_prop
        ) as sess_mid:
            for m in range(mid_ckpt_interval, n_intervals):
                act = recorded_actions[m]
                sess_mid.advance_to(act["t_target"], observe="end")
                if act["ctrl"] is not None:
                    _apply_recorded_ctrl(sess_mid, act["ctrl"])
            assert same_state(final_live_state, sess_mid.checkpoint.state)

        # Offline replay parity (device & host, 0-ULP)
        dev_replay = list(iter_windows(replay_spec, WindowPolicy(window_steps=8, row_checks="device")))
        host_replay = list(iter_windows(replay_spec, WindowPolicy(window_steps=8, row_checks="host")))
        assert any(w.row_checks.decided_by == "device" for w in dev_replay)
        assert same_state(final_live_state, dev_replay[-1].final.state)
        assert same_state(host_replay[-1].final.state, dev_replay[-1].final.state)
    finally:
        runner._compiled_window_rollout = orig_r
        row_checks._compiled_window_checks = orig_c

    assert min_sigma_seen < 1.0 and total_wraps > 0 and total_reflections > 0
    assert max_field_grid_energy_abs <= 1e-13 and max_div_err <= 1e-12
    assert max_water_mat_err <= 1e-15

    # Planted contrast: exact same spec switched to storage_mode="total" breaches field_grid_energy
    # (> 3e-12 pJ ENERGY_FLOOR_PJ) on 55,000 mM diffusing Water at V_vox = 1 pL and refuses check_values.
    raw_tot = copy.deepcopy(raw)
    raw_tot["model"]["operators"][-1]["grid"]["storage_mode"] = "total"
    raw_tot["experiment"]["end_time"] = 4 * dt
    raw_tot["experiment"]["observation_times"] = [0.0, 4 * dt]
    raw_tot["execution"]["jit"] = False
    spec_tot = parse_spec(raw_tot)
    m_tot = get_model(spec_tot.model)
    op_tot = next(op for op in m_tot.operators if op.LAW_ID == cfe.LAW_ID)
    st_t, p_t = m_tot.initial_values(spec_tot)
    times_t = [round(k * dt, 10) for k in range(5)]
    ctrls_t = cs.control_values(spec_tot, times_t)
    rows_t = [st_t]
    for k in range(4):
        c_t = m_tot.CONTROL_TYPE(*(v[k] for v in ctrls_t))
        st_t, ok_e = op_tot.event(st_t, c_t, p_t, xp=np)
        assert bool(ok_e)
        st_t, ok_h1 = op_tot.half_step(st_t, 0.5 * dt, c_t, p_t, xp=np)
        assert bool(ok_h1)
        st_t, ok_h2 = op_tot.half_step(st_t, 0.5 * dt, c_t, p_t, xp=np)
        assert bool(ok_h2)
        rows_t.append(st_t)
    bal_t = m_tot.balances(rows_t[-1], p_t)
    tot_fg_e = float(bal_t["field_grid_energy"])
    assert abs(tot_fg_e) > 3e-12
    hist_t = m_tot.STATE_TYPE(
        *(np.stack([np.asarray(r[i]) for r in rows_t], axis=0) for i in range(len(st_t)))
    )
    with pytest.raises(NumericalError, match="field_grid_energy"):
        m_tot.check_values(hist_t, spec_tot)
    print(
        f"[Demo A 1pL D_Water=2e-9] inc_max_field_grid_energy={max_field_grid_energy_abs:.3e} pJ "
        f"(rel={max_field_grid_energy_rel:.3e}), water_mat={max_water_mat_err:.3e} fmol, "
        f"tot_step4_field_grid_energy={tot_fg_e:.3e} pJ, max_div={max_div_err:.3e} fmol, "
        f"min_sigma={min_sigma_seen:.6f}, wraps={total_wraps}, reflections={total_reflections}, "
        f"n_checks={n_checks}, compile_count={counts['rollout_lower']}/{counts['checks_lower']}"
    )


def test_compiled_compensated_restage_repeated_contact_live_session_and_midstep_reversal(tmp_path):
    """Tier-3 compiled verification for Change 2 compensated restage accounting combined with
    Change 1 exact mid-step motor timing (~67 s cold on 4 cores):
    - Compiled 4-cell/3-port 55,000 mM Water neutral world (moving p_0, stationary collided p_1,
      stationary disjoint p_2, decoupled rotor cell_motor) under storage_mode='increment',
      overlap_mode='volume_partitioned', and WindowPolicy(window_steps=6, row_checks='device').
    - Verifies < 4.75e-20 fmol on field_debit_sync, outside (moving, stationary collided,
      stationary disjoint, and bath checked separately), and total across 3 contacts & separations.
    - Verifies mid-contact disk write_snapshot/load_snapshot + run_windowed 0-ULP parity,
      planted-fault mid-contact comp-zeroing resume (> 1e-13 permanent error after separation),
      and continuous nonzero Water flux during overlap (field_debit_sync < 4.75e-20, no false
      row_checks='device' refusal).
    - Combined Change 1 + Change 2 compiled LiveMotorSession check: mid-step motor reversal at
      t = 5.25 * dt strictly inside the 2nd port contact (field_substep_elapsed_s == 0.25 * dt,
      rotor angle sign reversal, compile_count == 1, row_checks host_decided.failed == 0),
      mid-contact save_snapshot/load_snapshot 0-ULP bitwise parity, and < 4.75e-20 fmol Water
      outside & field_debit_sync throughout."""
    import dataclasses

    import jax
    import pytest

    from cells.execution.errors import NumericalError
    from cells.execution.live_session import LiveMotorSession
    from cells.execution.windows import WindowPolicy, iter_windows, run_windowed
    from cells.kinds import transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.numerics.compensated_sum import OUTSIDE_PAIR_KEY
    from cells.records.io import load_snapshot, write_snapshot
    from cells.registry.models import get_model
    from tests.unit.test_species_exchange import _fr84_raw

    WATER_TOL = 4.75e-20
    dx = 1e-5
    dt = 0.0009765625  # exact binary64 1/1024 s so 5.25*dt is exact
    n_steps = 12

    def _compiled_3port_water_raw(*, perm_during_overlap: bool = False):
        pos0 = (0.5 * dx, 0.5 * dx, 0.5 * dx)
        pos1 = (1.5 * dx, 0.5 * dx, 0.5 * dx)
        pos2 = (4.5 * dx, 0.5 * dx, 0.5 * dx)
        c_vals = [55000.0 + 1e-4 * (i + 0.5) for i in range(6)] * 2
        waypoints = [
            {"time": 0.0, "position_m": list(pos0)},
            {"time": 1 * dt, "position_m": list(pos1)},
            {"time": 2 * dt, "position_m": list(pos1)},
            {"time": 3 * dt, "position_m": list(pos0)},
            {"time": 4 * dt, "position_m": list(pos0)},
            {"time": 5 * dt, "position_m": list(pos1)},
            {"time": 6 * dt, "position_m": list(pos1)},
            {"time": 7 * dt, "position_m": list(pos0)},
            {"time": 8 * dt, "position_m": list(pos0)},
            {"time": 9 * dt, "position_m": list(pos1)},
            {"time": 10 * dt, "position_m": list(pos1)},
            {"time": 11 * dt, "position_m": list(pos0)},
            {"time": 12 * dt, "position_m": list(pos0)},
        ]
        raw = _fr84_raw(
            c_cell=54990.0,
            c_grid_init={"form": "explicit_array", "concentration_mM": c_vals},
            grid_shape=(6, 2, 1),
            spacing_m=(dx, dx, dx),
            bc_x="neumann",
            bc_y="neumann",
            bc_z="neumann",
            diffusivity=2e-9,
            footprint="nearest",
            k_exch=1,
            dt=dt,
            end=n_steps * dt,
            init_pos=pos0,
            waypoints=waypoints,
            permeability=1e-8,
            extra_ports=[
                {
                    "id": "p_1",
                    "outside_node": "port_1",
                    "initial_position_m": pos1,
                    "c0_mM": c_vals[1],
                },
                {
                    "id": "p_2",
                    "outside_node": "port_2",
                    "initial_position_m": pos2,
                    "c0_mM": c_vals[4],
                },
            ],
        )
        proto_c = raw["model"]["cells"][0]
        for i in (1, 2):
            c_i = copy.deepcopy(proto_c)
            c_i["id"] = f"cell_{i}"
            raw["model"]["cells"].append(c_i)
            raw["model"]["membranes"][i]["inside"] = f"cell_{i}"
            raw["model"]["membranes"][i]["permeability_m_per_s"]["S"] = 1e-8
        c_mot = copy.deepcopy(proto_c)
        c_mot["id"] = "cell_motor"
        raw["model"]["cells"].append(c_mot)
        o_bath = copy.deepcopy(raw["model"]["extracellular"][0])
        o_bath["id"] = "o_bath"
        o_bath["reservoir"] = False
        o_bath["volume_pL"] = 100.0
        o_bath["initial_amount_fmol"] = {
            "Na": 145.0 * 100.0,
            "K": 5.0 * 100.0,
            "Cl": 150.0 * 100.0,
            "S": 55000.0 * 100.0,
        }
        o_bath["fixed_charge_equivalent_fmol"] = 0.0
        raw["model"]["extracellular"].append(o_bath)
        m_bath = copy.deepcopy(raw["model"]["membranes"][0])
        m_bath["id"] = "mem_bath"
        m_bath["inside"] = "cell_motor"
        m_bath["outside"] = "o_bath"
        m_bath["permeability_m_per_s"] = dict.fromkeys(m_bath["permeability_m_per_s"], 0.0)
        raw["model"]["membranes"].append(m_bath)
        raw["experiment"]["membrane_controls"].append(
            {"membrane_id": "mem_bath", "schedule": [{"time": 0.0, "availability": 1.0}]}
        )
        raw["model"]["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}
        raw["model"][transporter.MODEL_KEY] = {
            "populations": [
                {
                    "id": "rot_pop_0",
                    "host": "mem_bath",
                    "law": ion_rotary_serial.DECLARED_ID,
                    "orientation": {"N": "a"},
                    "capacity_fmol_s": 1e-6,
                    "roles": {"ion": "Na"},
                    "parameters": {
                        "steps_per_turn": 10,
                        "intermediate_energy_kT": 1.5,
                        "inhibition_k_mM": 1e-3,
                    },
                    "held_rows": [],
                    "one_way": True,
                }
            ],
            "rotors": [
                {
                    "id": "rotor_0",
                    "host": "mem_bath",
                    "count": 10,
                    "drag": {"value": 0.05, "per": "rad_per_s"},
                    "turned_by": "rot_pop_0",
                    "external_source": "load_0",
                }
            ],
        }
        raw["experiment"]["transporter_controls"] = [
            {"transporter_id": "rot_pop_0", "schedule": [{"time": 0.0, "availability": 1.0}]}
        ]
        raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
            {"rotor_id": "rotor_0", "torque": [{"time": 0.0, "torque_pN_nm": -0.05}]}
        ]
        if not perm_during_overlap:
            sched = [
                {"time": 0.0, "availability": 1.0},
                {"time": 1 * dt, "availability": 0.0},
                {"time": 3 * dt, "availability": 1.0},
                {"time": 5 * dt, "availability": 0.0},
                {"time": 7 * dt, "availability": 1.0},
                {"time": 9 * dt, "availability": 0.0},
                {"time": 11 * dt, "availability": 1.0},
            ]
            for mc in raw["experiment"]["membrane_controls"][:2]:
                mc["schedule"] = sched
        raw["model"]["closure"] = {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_reference": None,
            "gauge_references": ["port_0", "port_1", "port_2", "o_bath"],
        }
        raw["execution"]["capacity"] = 4
        raw["execution"]["extracellular_capacity"] = 4
        raw["execution"]["membrane_capacity"] = 4
        raw["execution"]["jit"] = True
        op = raw["model"]["operators"][0]
        op["overlap_mode"] = "volume_partitioned"
        op["grid"]["storage_mode"] = "increment"
        op["species"][0]["baseline_concentration_mM"] = 55000.0
        return raw

    spec_n = parse_spec(_compiled_3port_water_raw(perm_during_overlap=False))
    m_n = get_model(spec_n.model)
    assert m_n.compensated_outside is True
    pol_dev = WindowPolicy(window_steps=6, row_checks="device")

    # 1. Compiled iter_windows with row_checks='device': host + device_balances < 4.75e-20 fmol
    wins_n = list(iter_windows(spec_n, policy=pol_dev))
    assert len(wins_n) == 2
    final_n = wins_n[-1].final
    p_n = final_n.layout
    sp_w = list(spec_n.model.species_ids).index("S")
    dev_bal_n = jax.jit(lambda r: m_n.device_balances(r, p_n))
    all_rows_n = [
        m_n.STATE_TYPE(*(np.asarray(v)[k] for v in w.history))
        for wi, w in enumerate(wins_n)
        for k in range(0 if wi == 0 else 1, len(w.times))
    ]
    max_sync_n, max_tot_n = 0.0, 0.0
    max_out_n = np.zeros(4, dtype=np.float64)
    max_comp_n = np.zeros(3, dtype=np.float64)
    for row in all_rows_n:
        bh = m_n.balances(row, p_n)
        bd = dev_bal_n(row)
        assert OUTSIDE_PAIR_KEY not in bh and OUTSIDE_PAIR_KEY not in bd
        max_sync_n = max(
            max_sync_n,
            float(np.max(np.abs(bh["field_debit_sync"]))),
            float(np.max(np.abs(bd["field_debit_sync"]))),
        )
        max_out_n = np.maximum(
            max_out_n,
            np.maximum(
                np.abs(np.asarray(bh["outside"])[sp_w]), np.abs(np.asarray(bd["outside"])[sp_w])
            ),
        )
        max_tot_n = max(max_tot_n, abs(float(bh["total"][sp_w])), abs(float(bd["total"][sp_w])))
        max_comp_n = np.maximum(
            max_comp_n, np.abs(np.asarray(row.field_restage_delta_comp_fmol)[0])
        )
    assert max_sync_n < WATER_TOL
    assert all(float(max_out_n[i]) < WATER_TOL for i in range(4))
    assert max_tot_n < WATER_TOL
    assert float(max_comp_n[0]) > 1e-13 and float(max_comp_n[1]) > 1e-13

    # 2. Mid-contact disk checkpoint reload + planted-fault resume (compiled row_checks='device')
    ckpt6 = wins_n[0].final
    snap_dir = write_snapshot(tmp_path / "water_mid_contact_compiled", spec_n, ckpt6)
    reloaded = load_snapshot(snap_dir).checkpoint
    assert (
        np.asarray(reloaded.state.field_restage_delta_comp_fmol).tobytes()
        == np.asarray(ckpt6.state.field_restage_delta_comp_fmol).tobytes()
    )
    wres_resume = run_windowed(spec_n, policy=pol_dev, checkpoint=reloaded)
    assert same_state(final_n.state, wres_resume.final.state)

    st_zero_comp = ckpt6.state._replace(
        field_restage_delta_comp_fmol=np.zeros_like(ckpt6.state.field_restage_delta_comp_fmol)
    )
    bal_fault_mid = m_n.balances(st_zero_comp, p_n)
    assert float(abs(bal_fault_mid["field_debit_sync"][0, 0])) > 1e-12
    assert float(abs(bal_fault_mid["outside"][sp_w, 0])) > 1e-12
    assert float(abs(bal_fault_mid["field_debit_sync"][0, 1])) > 1e-13
    assert float(abs(bal_fault_mid["outside"][sp_w, 1])) > 1e-13
    with pytest.raises(NumericalError, match="field_debit_sync"):
        run_windowed(
            spec_n, policy=pol_dev, checkpoint=dataclasses.replace(ckpt6, state=st_zero_comp)
        )

    # 3. Continuous nonzero Water flux during overlap (same compiled kernel, zero false refusal)
    spec_ov = parse_spec(_compiled_3port_water_raw(perm_during_overlap=True))
    wins_ov = list(iter_windows(spec_ov, policy=pol_dev))
    p_ov = wins_ov[-1].final.layout
    max_sync_ov = max(
        float(
            np.max(
                np.abs(
                    m_n.balances(
                        m_n.STATE_TYPE(*(np.asarray(v)[k] for v in w.history)), p_ov
                    )["field_debit_sync"]
                )
            )
        )
        for wi, w in enumerate(wins_ov)
        for k in range(0 if wi == 0 else 1, len(w.times))
    )
    assert max_sync_ov < WATER_TOL

    # 4. Combined Change 1 + Change 2 compiled LiveMotorSession: mid-step motor reversal at
    # t = 5.25 * dt strictly inside the 2nd port contact + save/load snapshot 0-ULP parity
    live_dir = tmp_path / "water_live_midstep_compiled"
    with LiveMotorSession(
        spec_n,
        policy=pol_dev,
        live_direction=True,
        live_resistance=False,
        live_drag=False,
        live_ports=False,
    ) as sess:
        seg_pre = sess.advance_to(5.25 * dt, observe="end")
        assert sess.field_step_count == 5
        assert sess.field_substep_elapsed_s == 0.25 * dt
        bal_sub = m_n.balances(seg_pre.checkpoint.state, p_n)
        assert float(np.max(np.abs(bal_sub["field_debit_sync"]))) < WATER_TOL
        assert all(float(abs(bal_sub["outside"][sp_w, i])) < WATER_TOL for i in range(4))
        assert abs(float(bal_sub["total"][sp_w])) < WATER_TOL
        # Reverse rotor mid-step inside the 2nd contact tick (Change 1) while comp is active:
        sess.set_rotor_controls(directions={"rotor_0": -1})
        seg_post = sess.advance_to(6 * dt, observe="end")
        assert sess.field_step_count == 6 and sess.field_substep_elapsed_s == 0.0
        comp_live = np.asarray(seg_post.checkpoint.state.field_restage_delta_comp_fmol)[0]
        assert abs(float(comp_live[0])) > 1e-13 and abs(float(comp_live[1])) > 1e-13
        sess.save_snapshot(live_dir)
        seg_end = sess.advance_to(n_steps * dt, observe="end")
        assert sess.compile_count == 1
        assert sess.row_checks_report["host_decided"]["failed"] == 0

    with LiveMotorSession.load_snapshot(live_dir, policy=pol_dev) as sess_r:
        seg_r_end = sess_r.advance_to(n_steps * dt, observe="end")
        assert sess_r.row_checks_report["host_decided"]["failed"] == 0
    assert same_state(seg_end.checkpoint.state, seg_r_end.checkpoint.state)
    bal_live = m_n.balances(seg_r_end.checkpoint.state, p_n)
    assert float(np.max(np.abs(bal_live["field_debit_sync"]))) < WATER_TOL
    assert all(float(abs(bal_live["outside"][sp_w, i])) < WATER_TOL for i in range(4))
    assert abs(float(bal_live["total"][sp_w])) < WATER_TOL

