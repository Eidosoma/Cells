"""Spatial Replay v2 (@3 / 0.4.0) driver: two coupled bioenergetic swimmers in a 3D buffered field.

Engine models run (AGENTS.md): ``cells.model.resolved_pump_composite@1`` wrapping
``cells.model.resolved_pump_tissue@3`` with ``cells.operator.continuum_field_exchange@1``
(buffered, overlapping Phase 2b + ``full_faces`` Phase 2c),
``cells.operator.local_species_reactions@1`` (extended reversible saturable kinetics),
``cells.binding.rapid_binding@1``, ``cells.kind.passive_routes@1``, and
``cells.kind.transporter@1`` (coupled two-shaft ``cells.cycle.ion_rotary_serial@1`` rotors with
``cells.heat.trapezoid_nonnegative@1`` heat booking), advanced via ``LiveMotorSession`` with
an 8x8 SI ``GrandResistanceCoupling`` and exported incrementally via
``cells.records.continuum_replay``.

Usage:
    PYTHONPATH=src python -m validation.spatial_replay.wave2_coupled_swimmers OUT \\
        [--no-jit] [--created-utc T] [--n-steps 40] [--field-dtype float64]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import parse_spec
from cells.execution.live_session import GrandResistanceCoupling, LiveMotorSession
from cells.execution.windows import WindowPolicy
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
from cells.records import continuum_replay as crep
from cells.records import spatial_replay as rec

SOLVER = "cells.solver.imex_ars222_face_electromigration@1"
FIELD_SOLVER = "cells.solver.capacitive_reduction_gauged_damped_newton@2"
CLOSURE = "cells.field_closure.resolved_capacitor_components_current_continuity@1"
VISIBILITY = "public"
LICENCE = "MIT"
ECOLI_TAXON = 83333


def _grid_divergence_state_fmol(state: Any) -> np.ndarray:
    """Return voxel inventory array for interval divergence closure without bulk cancellation.

    Uses ``field_amount_increment_fmol`` directly when present (increment storage mode)
    and falls back to ``field_amount_fmol`` in ``total`` mode.
    """
    if hasattr(state, "field_amount_increment_fmol"):
        return np.asarray(state.field_amount_increment_fmol, dtype=np.float64)
    return np.asarray(state.field_amount_fmol, dtype=np.float64)


def _rodrigues(omega_vec: np.ndarray, dt_s: float) -> np.ndarray:
    """Exact SO(3) rotation matrix exp([omega]x * dt)."""
    theta_vec = np.asarray(omega_vec, dtype=np.float64) * float(dt_s)
    theta = float(np.linalg.norm(theta_vec))
    if theta < 1e-15:
        return np.eye(3, dtype=np.float64)
    u = theta_vec / theta
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    skew = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * skew + (1.0 - math.cos(theta)) * (
        skew @ skew
    )


def _make_grand_resistance_si(g: int = 2, scale: float = 1.0) -> np.ndarray:
    """Well-conditioned mixed-unit SI (6+G)x(6+G) SPD grand resistance matrix."""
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


def _rxn_species(name: str, *, moieties: dict[str, int], mu: float) -> dict[str, Any]:
    return {
        "id": name,
        "moieties": dict(moieties),
        "standard_mu_RT": float(mu),
        "catalogue": None,
        "evidence": None,
    }


def _attach_reactions(
    raw: dict[str, Any],
    species_list: list[dict[str, Any]],
    reactions: list[dict[str, Any]],
    *,
    c0: float = 1.0,
) -> dict[str, Any]:
    out = copy.deepcopy(raw)
    out["model"]["operators"].append(
        {
            "law": sr.LAW_ID,
            "standard_concentration_mM": c0,
            "species": copy.deepcopy(species_list),
            "reactions": copy.deepcopy(reactions),
        }
    )
    out["experiment"]["reaction_controls"] = [
        {
            "reaction_id": rxn["id"],
            "site": None,
            "schedule": [{"time": 0.0, "multiplier": 1.0}],
        }
        for rxn in reactions
    ]
    return out


def build_swimmers_world(
    *, dt: float = 5e-5, n_steps: int = 40, k_exch: int = 2, jit: bool = True
) -> tuple[
    dict[str, Any],
    dict[str, GrandResistanceCoupling],
    dict[str, GrandResistanceCoupling],
    float,
    list[list[float]],
]:
    """Build the coupled two-swimmer buffered 3D continuum world at 1 fL bacterial scale."""
    c0 = 1.0
    t_k = 310.15
    dx = 1e-6  # 1 um voxels (1 fL volume)
    grid_shape = (6, 4, 4)
    nx, ny, nz = grid_shape
    v_vox = cg.PL_PER_M3 * (dx**3)  # 1e-3 pL = 1 fL
    v_cell = 1e-3
    area, cap, v_m0 = 1e-12, 1e-14, -0.100
    end = dt * n_steps

    val = {
        "Na": 1,
        "K": 1,
        "Cl": -1,
        "H": 1,
        "B": 0,
        "ATP": -4,
        "ADP": -3,
        "Pi": -2,
        "Water": 0,
        "NAD": -1,
        "NADH": -2,
        "Q": 0,
        "QH2": 0,
        "O2": 0,
        "Sugar": 0,
        "SugarP": -2,
        "PEP": -3,
        "Pyruvate": -1,
        "E_cat": 0,
    }
    mu = {
        "Na": 0.0,
        "K": 0.0,
        "Cl": 0.0,
        "H": 0.0,
        "B": 0.0,
        "ATP": 12.0,
        "ADP": 0.0,
        "Pi": 0.0,
        "Water": -math.log(55000.0),
        "NAD": 0.0,
        "NADH": 8.0,
        "Q": 0.0,
        "QH2": 4.0,
        "O2": 10.0,
        "Sugar": 5.0,
        "SugarP": 2.0,
        "PEP": 10.0,
        "Pyruvate": 0.0,
        "E_cat": 0.0,
    }
    k_b = 1e-4  # pK 7.0 at c0 = 1 mM
    mu_bh = math.log(k_b / c0)
    h_in, b_in = 10.0 ** (-4.4), 25.0  # intracellular pH 7.4
    h_eq_in = h_in + b_in * h_in / (h_in + k_b)
    h_ext0, b_ext0 = 10.0 ** (-3.6), 20.0  # base extracellular pH 6.6
    h_eq_ext0 = h_ext0 + b_ext0 * h_ext0 / (h_ext0 + k_b)

    cell_c = {
        "Na": 15.0,
        "K": 140.0,
        "Cl": 30.0,
        "H": h_eq_in,
        "B": b_in,
        "ATP": 4.0,
        "ADP": 1.0,
        "Pi": 5.0,
        "Water": 55000.0,
        "NAD": 2.0,
        "NADH": 0.5,
        "Q": 1.0,
        "QH2": 1.0,
        "O2": 0.2,
        "Sugar": 1.0,
        "SugarP": 1.0,
        "PEP": 1.0,
        "Pyruvate": 1.0,
        "E_cat": 0.1,
    }
    ext_base_c = {
        "Na": 145.0,
        "K": 5.0,
        "Cl": 150.0,
        "H": h_eq_ext0,
        "B": b_ext0,
        "ATP": 1e-3,
        "ADP": 1e-3,
        "Pi": 1.0,
        "Water": 55000.0,
        "NAD": 1e-3,
        "NADH": 1e-3,
        "Q": 1e-3,
        "QH2": 1e-3,
        "O2": 0.25,
        "Sugar": 4.0,
        "SugarP": 1e-3,
        "PEP": 1e-3,
        "Pyruvate": 1e-3,
        "E_cat": 1e-3,
    }

    grad_h = [1.5e4, 0.0, 0.0]
    grad_b = [1.0e4, 0.0, 0.0]
    grad_sugar = [4.0e5, 0.0, 0.0]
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
    n_in0 = np.sum(w0[None, :, :] * n_grid_stack.reshape(5, -1)[:, idx0], axis=2)

    q_cell_fmol = cap * v_m0 / CHARGE_PER_FMOL
    fixed_cell = q_cell_fmol - sum(val[s] * cell_c[s] * v_cell for s in val)

    sp_list = []
    for s, z in val.items():
        entry: dict[str, Any] = {"id": s, "valence": z, "standard_mu_RT": mu[s]}
        if s == "B":
            entry["forms"] = [
                {"id": "BH", "counts": {"H": 1}, "standard_mu_RT": mu_bh, "valence": 1}
            ]
        sp_list.append(entry)

    r_nom_si = _make_grand_resistance_si(2, scale=1.0)
    r_tumble_si = _make_grand_resistance_si(2, scale=1.25)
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
                "roles": {
                    "Sugar": "Sugar",
                    "PEP": "PEP",
                    "SugarP": "SugarP",
                    "Pyruvate": "Pyruvate",
                },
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
                "closure": {"law": CLOSURE, "gauge_references": ["port_0", "port_1"]},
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
                    {
                        "id": "Phosphate",
                        "weights": {"ATP": 3, "ADP": 2, "Pi": 1, "SugarP": 1, "PEP": 1},
                    },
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
                "solver": SOLVER,
                "field_solver": FIELD_SOLVER,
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
                "jit": jit,
                "material_balance_atol_fmol": dict.fromkeys(val, 1e-12),
            },
        }
    )

    listed = [
        _rxn_species("H", moieties={"H_el": 1}, mu=mu["H"]),
        _rxn_species("ATP", moieties={"Ad": 1, "P": 3, "O": 13, "H_el": 12}, mu=mu["ATP"]),
        _rxn_species("ADP", moieties={"Ad": 1, "P": 2, "O": 10, "H_el": 12}, mu=mu["ADP"]),
        _rxn_species("Pi", moieties={"P": 1, "O": 4, "H_el": 1}, mu=mu["Pi"]),
        _rxn_species("Water", moieties={"O": 1, "H_el": 2}, mu=mu["Water"]),
        _rxn_species("PEP", moieties={"C3": 1, "P": 1, "O": 6, "H_el": 2}, mu=mu["PEP"]),
        _rxn_species("Pyruvate", moieties={"C3": 1, "O": 3, "H_el": 3}, mu=mu["Pyruvate"]),
        _rxn_species("SugarP", moieties={"Hex": 1, "P": 1, "O": 9, "H_el": 11}, mu=mu["SugarP"]),
        _rxn_species("E_cat", moieties={"E": 1}, mu=mu["E_cat"]),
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
            "saturation_mM": {
                "PEP": 0.4,
                "ADP": 0.5,
                "H": 1e-4,
                "Pyruvate": 1.0,
                "ATP": 2.0,
            },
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
    raw = _attach_reactions(raw, listed, rxs, c0=c0)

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
                    "initial": {
                        "form": "linear_gradient",
                        "base_mM": h_eq_ext0,
                        "gradient_mM_per_m": grad_h,
                    },
                    "catalogue": None,
                    "evidence": None,
                },
                {
                    "id": "B",
                    "diffusivity_m2_per_s": 1.0e-10,
                    "initial": {
                        "form": "linear_gradient",
                        "base_mM": b_ext0,
                        "gradient_mM_per_m": grad_b,
                    },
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
                    "diffusivity_m2_per_s": 0.0,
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
    return raw, gr_nom, gr_tumble, dx, init_positions


def run_and_record(
    out_dir: str | Path,
    *,
    dt: float = 5e-5,
    n_steps: int = 40,
    k_exch: int = 2,
    jit: bool = True,
    field_dtype: str = "float64",
    created_utc: str | None = None,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the coupled bioenergetic swimmers live session and export a checked @3 package."""
    import jax

    jax.config.update("jax_enable_x64", True)
    out = Path(out_dir)
    if created_utc is None:
        created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if source is None:
        source = rec.engine_source()

    raw, gr_nom, gr_tumble, dx, init_positions = build_swimmers_world(
        dt=dt, n_steps=n_steps, k_exch=k_exch, jit=jit
    )
    spec = parse_spec(raw)
    n_intervals = n_steps // k_exch
    t_seg = dt * k_exch
    boundary_modes = ("reflect", "periodic", "periodic")

    geometries = {
        f"cell_{i}": crep.BodyGeometrySpec(
            cell_id=f"cell_{i}",
            shape_kind="capsule",
            radius_m=0.35e-6,
            length_m=1.1e-6,
            axis=(1.0, 0.0, 0.0),
            origin_kind="illustrative",
            origin_says=(
                "Illustrative rod-shaped bacterial geometry at 1 fL microbial scale "
                "for spatial replay visualization."
            ),
            body_model_kind="rod_bacterium",
            taxon=ECOLI_TAXON,
            stands_for="cell_membrane",
            envelope_track_species="Sugar",
            cytoplasm_track_species="ATP",
        )
        for i in range(2)
    }
    options = crep.ContinuumReplayOptions(
        run_id="coupled-swimmers",
        case_id="coupled-swimmers",
        run_label="Two bioenergetic swimmers in a buffered 3D continuum",
        length_unit="um",
        field_dtype=field_dtype,  # type: ignore[arg-type]
        field_layout="per_species",
        include_derived_free_species=True,
        include_derived_pH=True,
        include_exchange=True,
        include_intracellular_species=("ATP", "SugarP", "PEP", "Pyruvate", "Sugar"),
        include_membrane_voltage=True,
        include_rotors=True,
        include_propulsion=True,
        include_reservoirs_and_fluxes=True,
        emit_presentation=True,
        primary_field_species="Sugar",
        focal_cell_id="cell_0",
        body_geometry=geometries,
        run_parameters={
            "dt_s": dt,
            "exchange_interval_steps": k_exch,
            "end_s": dt * n_steps,
            "grid_spacing_um": dx * 1e6,
        },
    )
    metadata = crep.ContinuumPackageMetadata(
        experiment={
            "id": "coupled-bioenergetic-swimmers",
            "title": "Coupled bioenergetic swimmers in a buffered 3D field",
            "question": (
                "How do two autonomous bioenergetic swimmers with coupled rotary motors "
                "exchange solutes and propel through a shared buffered 3D continuum?"
            ),
            "description": (
                "Two 1 fL bioenergetic cells with membrane transport cycles, reversible "
                "intracellular saturable metabolism, coupled two-shaft overdamped rotary "
                "motors, and low-Reynolds rigid-body propulsion swim through a 6x4x4 "
                "buffered 3D continuum with periodic y/z walls, reflecting x walls, "
                "overlapping trilinear footprints, and mid-interval motor reversal."
            ),
            "status": "Development spatial replay run of coupled continuum swimmers: not judged",
            "judgement": {"judged": False},
        },
        subjects=[
            {
                "id": "bioenergetic-swimmers",
                "label": "Two coupled motile cells in a buffered 3D continuum",
                "taxon": ECOLI_TAXON,
            }
        ],
        provenance={
            "says": (
                "Recorded directly from LiveMotorSession by "
                "validation/spatial_replay/wave2_coupled_swimmers.py."
            ),
            "model": "cells.model.resolved_pump_composite@1",
            "inner_model": "cells.model.resolved_pump_tissue@3",
            "operator": cfe.LAW_ID,
        },
        visibility=VISIBILITY,
        licence=LICENCE,
        created_utc=created_utc,
        source=source,
        parameters=[
            {"parameter_id": "dt_s", "label": "Inner integration step", "unit": "s"},
            {"parameter_id": "exchange_interval_steps", "label": "Exchange cadence", "unit": "1"},
            {"parameter_id": "end_s", "label": "Simulation horizon", "unit": "s"},
            {"parameter_id": "grid_spacing_um", "label": "Voxel edge length", "unit": "um"},
        ],
    )

    policy = WindowPolicy(window_steps=8, row_checks="device" if jit else "host")
    total_wraps = 0
    total_reflections = 0
    min_sigma = 1.0
    max_div_err = 0.0
    t_start = time.perf_counter()

    with (
        LiveMotorSession(spec, policy=policy, propulsion=gr_nom) as sess,
        crep.ContinuumReplayRecorder(out, spec, metadata=metadata, options=options) as recorder,
    ):
        pos_lab = {f"p_{i}": np.asarray(init_positions[i], dtype=np.float64) for i in range(2)}
        rot_q = {f"cell_{i}": np.eye(3, dtype=np.float64) for i in range(2)}
        prev_sugar: list[float] | None = None
        prev_grid = _grid_divergence_state_fmol(sess.checkpoint.state).copy()
        s_idx = np.arange(5, dtype=np.int64)[:, None, None]

        recorder.record_initial(
            0.0,
            sess.checkpoint.state,
            context=crep.LiveStepContext(
                port_positions_m=pos_lab,
                cell_orientations_so3=rot_q,
                propulsion=sess.propulsion_readout(),
            ),
            field_readout=sess.field_readout(),
            observations=sess.observe(),
            controls=sess.current_controls,
        )

        for m in range(n_intervals):
            t_target = (m + 1) * t_seg
            if m == 5:
                # Mid-interval motor direction reversal at step 11
                t_mid = m * t_seg + dt
                seg_mid = sess.advance_to(t_mid, observe="end")
                pr_mid = seg_mid.propulsion
                assert pr_mid is not None
                for ci in range(2):
                    cid, pid = f"cell_{ci}", f"p_{ci}"
                    bp = pr_mid[cid]
                    w_b = np.asarray(bp.angular_velocity_rad_per_s, dtype=np.float64)
                    dr_b = np.asarray(bp.body_frame_integrated_displacement_m, dtype=np.float64)
                    q_mid = rot_q[cid] @ _rodrigues(w_b, 0.5 * dt)
                    rot_q[cid] = rot_q[cid] @ _rodrigues(w_b, dt)
                    pos_lab[pid] = pos_lab[pid] + q_mid @ dr_b
                recorder.record_live_segment(
                    seg_mid,
                    context=crep.LiveStepContext(
                        port_positions_m=pos_lab,
                        cell_orientations_so3=rot_q,
                        propulsion=pr_mid,
                    ),
                )
                ctrl_mid = sess.set_rotor_controls(directions={"rot_a_1": -1})
                recorder.record_live_control_event(
                    sess.time,
                    control_snapshot=ctrl_mid,
                    cell_orientations_so3=rot_q,
                    propulsion=sess.propulsion_readout(),
                )
                seg = sess.advance_to(t_target, observe="end")
                dt_prop = dt
            else:
                seg = sess.advance_to(t_target, observe="end")
                dt_prop = t_seg

            fr = seg.field_readout
            pr = seg.propulsion
            assert fr is not None and pr is not None
            min_sigma = min(min_sigma, float(np.min(fr.stage_volume_scale)))

            # Check Phase 2c 3D buffered discrete divergence closure across interval
            st = sess.checkpoint.state
            g_after = _grid_divergence_state_fmol(st)
            g_exch = prev_grid.copy()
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
            max_div_err = max(max_div_err, float(np.max(np.abs((g_after - g_exch) - div_a))))
            prev_grid = g_after.copy()

            for ci in range(2):
                cid, pid = f"cell_{ci}", f"p_{ci}"
                bp = pr[cid]
                w_b = np.asarray(bp.angular_velocity_rad_per_s, dtype=np.float64)
                dr_b = np.asarray(bp.body_frame_integrated_displacement_m, dtype=np.float64)
                q_mid = rot_q[cid] @ _rodrigues(w_b, 0.5 * dt_prop)
                rot_q[cid] = rot_q[cid] @ _rodrigues(w_b, dt_prop)
                pos_lab[pid] = pos_lab[pid] + q_mid @ dr_b

            recorder.record_live_segment(
                seg,
                context=crep.LiveStepContext(
                    port_positions_m=pos_lab,
                    cell_orientations_so3=rot_q,
                    propulsion=pr,
                ),
            )

            sugar_idx = fr.field_species_ids.index("Sugar")
            cur_sugar = [
                float(fr.sampled_concentration_mM[sugar_idx, 0]),
                float(fr.sampled_concentration_mM[sugar_idx, 1]),
            ]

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
                    drift_0 = np.array([0.08 * dx, 0.04 * dx, 0.02 * dx])
                    drift_1 = np.array([0.10 * dx, -0.03 * dx, 0.01 * dx])
                    cand_pos = {
                        "p_0": tuple(float(v) for v in (pos_lab["p_0"] + drift_0)),
                        "p_1": tuple(float(v) for v in (pos_lab["p_1"] + drift_1)),
                    }

                tumble_0 = (m in (4, 12)) or (
                    prev_sugar is not None and cur_sugar[0] < prev_sugar[0] - 1e-4
                )
                tumble_1 = m in (8, 15)
                dirs = {
                    "rot_a_0": -1 if tumble_0 else 1,
                    "rot_b_0": 1,
                    "rot_a_1": -1 if tumble_1 else 1,
                    "rot_b_1": 1,
                }
                c_res = {
                    "coup_0": (
                        gr_tumble["cell_0"] if tumble_0 else gr_nom["cell_0"]
                    ).effective_shaft_resistance_pN_nm_s_per_rad(),
                    "coup_1": (
                        gr_tumble["cell_1"] if tumble_1 else gr_nom["cell_1"]
                    ).effective_shaft_resistance_pN_nm_s_per_rad(),
                }
                prop_map = {
                    "cell_0": gr_tumble["cell_0"] if tumble_0 else gr_nom["cell_0"],
                    "cell_1": gr_tumble["cell_1"] if tumble_1 else gr_nom["cell_1"],
                }
                upd = sess.set_controls(
                    directions=dirs,
                    coupling_resistance=c_res,
                    propulsion=prop_map,
                    port_positions=cand_pos,
                    boundary_mode=boundary_modes,
                )
                assert upd.ports is not None
                total_wraps += sum(
                    abs(int(c)) for tup in upd.ports.wrap_increments.values() for c in tup
                )
                total_reflections += sum(
                    abs(int(c)) for tup in upd.ports.reflection_increments.values() for c in tup
                )
                pos_lab["p_0"] = np.asarray(upd.ports.positions_m["p_0"], dtype=np.float64)
                pos_lab["p_1"] = np.asarray(upd.ports.positions_m["p_1"], dtype=np.float64)
                recorder.record_live_control_event(
                    sess.time,
                    control_snapshot=upd.rotors,
                    port_snapshot=upd.ports,
                    cell_orientations_so3=rot_q,
                    propulsion=sess.propulsion_readout(),
                )
            prev_sugar = cur_sugar

        report = recorder.finalize()

    wall_s = time.perf_counter() - t_start
    pkg_bytes = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return {
        "readable": report["readable"],
        "problems": report["problems"],
        "notes": report["notes"],
        "wall_seconds": round(wall_s, 3),
        "package_bytes": pkg_bytes,
        "min_overlap_sigma": round(min_sigma, 6),
        "periodic_wraps": total_wraps,
        "axial_reflections": total_reflections,
        "max_3d_divergence_fmol": max_div_err,
        "frozen_snapshot": source is not None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path, help="output @3 source package folder (must not exist)")
    parser.add_argument("--no-jit", action="store_true", help="disable JAX JIT compilation")
    parser.add_argument("--created-utc", help="override created_utc (YYYY-MM-DDTHH:MM:SSZ)")
    parser.add_argument("--n-steps", type=int, default=40, help="total inner steps (even, >= 16)")
    parser.add_argument(
        "--field-dtype",
        choices=("float64", "float32"),
        default="float64",
        help="storage dtype for 3D field arrays",
    )
    args = parser.parse_args(argv)
    if args.out.exists():
        print(f"{args.out} is there already: nothing is written over", file=sys.stderr)
        return 2
    summary = run_and_record(
        args.out,
        n_steps=args.n_steps,
        jit=not args.no_jit,
        field_dtype=args.field_dtype,
        created_utc=args.created_utc,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
