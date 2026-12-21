"""Part 4 of B4 / rapid-buffer Tier-3 suite (sharded from test_proton_buffer_kind.py):
FR-89 full bioenergetic composition worlds A-D.
"""

import copy
import math

import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.runner import run
from cells.kinds import proton_buffer
from cells.laws.electrochemistry import CHARGE_PER_FMOL
from cells.registry.models import get_model

# ------------------------------------------------------------------ FR-89 full bioenergetic composition


def _fr89_bioenergetic_world(
    *,
    with_bath_schedule=False,
    with_continuum_phase2a=False,
    with_continuum_phase2b=False,
    swap_cells=False,
    dt=5e-4,
    end=2e-3,
):
    """Build a full Frame-B bioenergetic world combining monoprotic cells.binding.rapid_binding@1,
    all four FR-82/FR-86 membrane cycles, coupled 2-shaft cells.cycle.ion_rotary_serial@1 rotors,
    cells.route.proton_constant_field_leak@2, cells.heat.trapezoid_nonnegative@1, and an FR-89
    passive saturable metabolic network (common_modular + independent, catalyst, Hill & basal-Hill
    factors, affinity_share=2, unsaturated Water), optionally with FR-83 buffered bath switch,
    FR-84 Phase 2a 2-cell overlapping neutral continuum field, or FR-84 Phase 2b 2-cell overlapping
    buffered & charged exterior continuum field."""
    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import passive_routes, transporter
    from cells.laws.cycles import (
        ion_rotary_serial,
        nadh_quinone_oxidoreductase_nonpumping,
        pep_sugar_phosphotransferase,
        proton_coupled_multi_atp_synthase,
        quinol_oxygen_proton_cycle,
    )
    from cells.operators import continuum_field_exchange
    from cells.operators import species_reactions as sr
    from validation.tissue import bath_schedule_fixtures as bfx
    from validation.tissue import secreted_species_fixtures as fx
    from validation.tissue import species_reactions_fixtures as rfx

    c0 = 1.0
    t_k = 310.15
    v_cell, v_bath = 1.0, 1e6
    area, cap, v_m0 = 1e-10, 1e-12, -0.100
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
    h_bath, b_bath = 10.0 ** (-3.6), 20.0
    h_eq_bath = h_bath + b_bath * h_bath / (h_bath + k_b)

    cell_c = {
        "Na": 15.0, "K": 140.0, "Cl": 30.0, "H": h_eq_in, "B": b_in,
        "ATP": 4.0, "ADP": 1.0, "Pi": 5.0, "Water": 55000.0,
        "NAD": 2.0, "NADH": 0.5, "Q": 1.0, "QH2": 1.0, "O2": 0.2,
        "Sugar": 1.0, "SugarP": 1.0, "PEP": 1.0, "Pyruvate": 1.0, "E_cat": 0.1,
    }
    bath_c = {
        "Na": 145.0, "K": 5.0, "Cl": 150.0, "H": h_eq_bath, "B": b_bath,
        "ATP": 1e-3, "ADP": 1e-3, "Pi": 1.0, "Water": 55000.0,
        "NAD": 1e-3, "NADH": 1e-3, "Q": 1e-3, "QH2": 1e-3, "O2": 0.25,
        "Sugar": 5.0, "SugarP": 1e-3, "PEP": 1e-3, "Pyruvate": 1e-3, "E_cat": 1e-3,
    }
    q_cell_fmol = cap * v_m0 / CHARGE_PER_FMOL
    fixed_cell = q_cell_fmol - sum(val[s] * cell_c[s] * v_cell for s in val)
    fixed_bath = -sum(val[s] * bath_c[s] * v_bath for s in val)

    sp_list = []
    for s, z in val.items():
        e = {"id": s, "valence": z, "standard_mu_RT": mu[s]}
        if s == "B":
            e["forms"] = [{"id": "BH", "counts": {"H": 1}, "standard_mu_RT": mu_bh, "valence": 1}]
        sp_list.append(e)

    n_cells = 2 if (with_continuum_phase2a or with_continuum_phase2b) else 1
    order = (
        [1, 0] if ((with_continuum_phase2a or with_continuum_phase2b) and swap_cells) else list(range(n_cells))
    )
    cells_list = [
        {
            "id": f"cell_{i}",
            "volume_pL": v_cell,
            "initial_amount_fmol": {s: cell_c[s] * v_cell for s in val},
            "fixed_charge_equivalent_fmol": fixed_cell,
            "initial_charge_C": cap * v_m0,
        }
        for i in order
    ]
    perm_zero = dict.fromkeys(val, 0.0)
    perm_mem = dict(perm_zero) if with_continuum_phase2b else dict(perm_zero, K=1e-10)
    membranes = []
    p_routes = []
    if with_continuum_phase2b:
        v_port = 1.0
        fixed_port = -q_cell_fmol - sum(val[s] * bath_c[s] * v_port for s in val)
        extracellular = [
            {
                "id": f"port_{i}",
                "volume_pL": v_port,
                "initial_amount_fmol": {s: bath_c[s] * v_port for s in val},
                "fixed_charge_equivalent_fmol": fixed_port,
                "initial_charge_C": -cap * v_m0,
                "reservoir": False,
                "boundary_potential_V": 0.0,
            }
            for i in order
        ]
        for i in order:
            membranes.append(
                {
                    "id": f"mem_{i}",
                    "inside": f"cell_{i}",
                    "outside": f"port_{i}",
                    "area_m2": area,
                    "capacitance_F": cap,
                    "permeability_m_per_s": dict(perm_mem),
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                }
            )
            p_routes.extend(
                [
                    {
                        "id": f"h_leak_{i}",
                        "patch": f"mem_{i}",
                        "law": "cells.route.proton_constant_field_leak@2",
                        "species": "H",
                        "permeability_m_per_s": 1e-8,
                    },
                    {
                        "id": f"sugar_port_{i}",
                        "patch": f"mem_{i}",
                        "law": "cells.route.passive_neutral_permeation@1",
                        "species": "Sugar",
                        "permeability_m_per_s": 1e-7,
                    },
                    {
                        "id": f"o2_port_{i}",
                        "patch": f"mem_{i}",
                        "law": "cells.route.passive_neutral_permeation@1",
                        "species": "O2",
                        "permeability_m_per_s": 1e-7,
                    },
                ]
            )
        buffered_nodes = [f"cell_{i}" for i in order] + [f"port_{i}" for i in order]
        closure_cfg = {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_references": [f"port_{i}" for i in order],
        }
    else:
        extracellular = [
            {
                "id": "bath_0",
                "volume_pL": v_bath,
                "initial_amount_fmol": {s: bath_c[s] * v_bath for s in val},
                "fixed_charge_equivalent_fmol": fixed_bath,
                "initial_charge_C": 0.0,
                "reservoir": True,
                "boundary_potential_V": 0.0,
            }
        ]
        for i in order:
            membranes.append(
                {
                    "id": f"mem_{i}",
                    "inside": f"cell_{i}",
                    "outside": "bath_0",
                    "area_m2": area,
                    "capacitance_F": cap,
                    "permeability_m_per_s": dict(perm_mem),
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                }
            )
            p_routes.append(
                {
                    "id": f"h_leak_{i}",
                    "patch": f"mem_{i}",
                    "law": "cells.route.proton_constant_field_leak@2",
                    "species": "H",
                    "permeability_m_per_s": 1e-8,
                }
            )
        if with_continuum_phase2a:
            v_port = 1.0
            fixed_port = -sum(val[s] * bath_c[s] * v_port for s in val)
            for i in order:
                extracellular.append(
                    {
                        "id": f"port_{i}",
                        "volume_pL": v_port,
                        "initial_amount_fmol": {s: bath_c[s] * v_port for s in val},
                        "fixed_charge_equivalent_fmol": fixed_port,
                        "initial_charge_C": 0.0,
                        "reservoir": False,
                        "boundary_potential_V": 0.0,
                    }
                )
                membranes.append(
                    {
                        "id": f"port_mem_{i}",
                        "inside": f"cell_{i}",
                        "outside": f"port_{i}",
                        "area_m2": area,
                        "capacitance_F": 1e-15,
                        "permeability_m_per_s": dict(perm_zero),
                        "law": "cells.route.constant_field@1",
                        "pump": None,
                        "calcium_pump": None,
                    }
                )
                p_routes.extend(
                    [
                        {
                            "id": f"sugar_port_{i}",
                            "patch": f"port_mem_{i}",
                            "law": "cells.route.passive_neutral_permeation@1",
                            "species": "Sugar",
                            "permeability_m_per_s": 1e-7,
                        },
                        {
                            "id": f"o2_port_{i}",
                            "patch": f"port_mem_{i}",
                            "law": "cells.route.passive_neutral_permeation@1",
                            "species": "O2",
                            "permeability_m_per_s": 1e-7,
                        },
                    ]
                )
        buffered_nodes = [f"cell_{i}" for i in order] + ["bath_0"]
        closure_cfg = {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_reference": None,
        }
    pb_block = [
        {
            "read_id": "cells.binding.rapid_binding@1",
            "ligand_rows": ["H"],
            "binders": {n: ["B"] for n in buffered_nodes},
            "k_on_per_mM_s": {"B": {"H": 1e9 if with_continuum_phase2b else 1e7}},
            "proton_row": "H",
        }
    ]
    pops, rots, coups, t_ctrls, r_ctrls = [], [], [], [], []
    for i in order:
        host_m = f"mem_{i}"
        pops_i = [
            {
                "id": f"pts_{i}",
                "host": host_m,
                "law": pep_sugar_phosphotransferase.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-4,
                "roles": {"Sugar": "Sugar", "PEP": "PEP", "SugarP": "SugarP", "Pyruvate": "Pyruvate"},
                "parameters": {"K_Sugar_mM": 0.5, "K_PEP_mM": 0.5},
                "held_rows": [],
            },
            {
                "id": f"ndh2_{i}",
                "host": host_m,
                "law": nadh_quinone_oxidoreductase_nonpumping.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-4,
                "roles": {"NADH": "NADH", "Q": "Q", "NAD": "NAD", "QH2": "QH2", "H": "H"},
                "parameters": {"K_NADH_mM": 0.1, "K_Q_mM": 0.2},
                "held_rows": [],
            },
            {
                "id": f"ox_{i}",
                "host": host_m,
                "law": quinol_oxygen_proton_cycle.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-4,
                "roles": {"QH2": "QH2", "O2": "O2", "Q": "Q", "H": "H"},
                "parameters": {"n_H": 4, "k_O2": 1e-4},
                "held_rows": [],
            },
            {
                "id": f"atpsyn_{i}",
                "host": host_m,
                "law": proton_coupled_multi_atp_synthase.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-4,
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
                    "count": 100,
                    "drag": {"value": 0.05, "per": "rad_per_s"},
                    "turned_by": f"mot_a_{i}",
                    "external_source": "load",
                },
                {
                    "id": f"rot_b_{i}",
                    "host": host_m,
                    "count": 100,
                    "drag": {"value": 0.05, "per": "rad_per_s"},
                    "turned_by": f"mot_b_{i}",
                    "external_source": "load",
                },
            ]
        )
        coups.append(
            {
                "id": f"coup_{i}",
                "rotors": [f"rot_a_{i}", f"rot_b_{i}"],
                "resistance": {"per": "rad_per_s", "matrix": [[0.05, 0.01], [0.01, 0.05]]},
            }
        )
        r_ctrls.extend(
            [
                {"rotor_id": f"rot_a_{i}", "torque": [{"time": 0.0, "torque_pN_nm": 0.0}]},
                {"rotor_id": f"rot_b_{i}", "torque": [{"time": 0.0, "torque_pN_nm": 0.0}]},
            ]
        )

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
                "closure": closure_cfg,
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
                "max_steps": int(round(end / dt)) + 8,
                "capacity": n_cells,
                "extracellular_capacity": len(extracellular),
                "membrane_capacity": len(membranes),
                "edge_capacity": 0,
                "face_capacity": 0,
                "channel_capacity": 0,
                "max_trace_bytes": 1 << 28,
                "jit": True,
                "material_balance_atol_fmol": dict.fromkeys(val, 1e-10),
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
            "saturation_mM": {"ATP": 1.0, "ADP": 0.5, "Pi": 2.0},  # Water & H unsaturated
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

    if with_bath_schedule:
        raw = bfx.with_bath_schedule(
            raw, ["bath_0"], {"hcl": {"H": 1, "Cl": 1}}, [(end / 2, ["bath_0"], {"hcl": 0.5})]
        )

    if with_continuum_phase2a:
        positions = {0: [1.5e-5, 1.5e-5, 1.5e-5], 1: [1.7e-5, 1.5e-5, 1.5e-5]}
        end_pos = {0: [1.6e-5, 1.5e-5, 1.5e-5], 1: [1.8e-5, 1.5e-5, 1.5e-5]}
        raw["model"]["operators"].append(
            {
                "law": continuum_field_exchange.LAW_ID,
                "overlap_mode": "volume_partitioned",
                "grid": {
                    "shape": [4, 4, 4],
                    "low_m": [0.0, 0.0, 0.0],
                    "spacing_m": [1e-5, 1e-5, 1e-5],
                    "boundaries": dict.fromkeys(
                        ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high"),
                        {"kind": "neumann"},
                    ),
                },
                "species": [
                    {
                        "id": "Sugar",
                        "diffusivity_m2_per_s": [1e-10, 1e-10, 1e-10],
                        "initial": {"form": "uniform", "concentration_mM": 5.0},
                        "catalogue": None,
                        "evidence": None,
                    },
                    {
                        "id": "O2",
                        "diffusivity_m2_per_s": [1e-9, 1e-9, 1e-9],
                        "initial": {"form": "uniform", "concentration_mM": 0.25},
                        "catalogue": None,
                        "evidence": None,
                    },
                ],
                "ports": [
                    {
                        "id": f"p_{i}",
                        "outside_node": f"port_{i}",
                        "footprint": {"law": "trilinear"},
                        "exchange_interval_steps": 2,
                        "initial_position_m": positions[i],
                    }
                    for i in order
                ],
            }
        )
        raw["experiment"]["continuum_field_trajectories"] = {
            f"p_{i}": [
                {"time": 0.0, "position_m": positions[i]},
                {"time": end, "position_m": end_pos[i]},
            ]
            for i in order
        }

    if with_continuum_phase2b:
        dx = 1e-5
        positions = {0: [1.5 * dx, 0.5 * dx, 0.5 * dx], 1: [1.5 * dx, 0.5 * dx, 0.5 * dx]}
        end_pos = {0: [1.8 * dx, 0.5 * dx, 0.5 * dx], 1: [1.2 * dx, 0.5 * dx, 0.5 * dx]}
        raw["model"]["operators"].append(
            {
                "law": continuum_field_exchange.LAW_ID,
                "overlap_mode": "volume_partitioned",
                "grid": {
                    "shape": [4, 1, 1],
                    "low_m": [0.0, 0.0, 0.0],
                    "spacing_m": [dx, dx, dx],
                    "boundaries": dict.fromkeys(
                        ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high"),
                        {"kind": "neumann"},
                    ),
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
                        "initial": {"form": "uniform", "concentration_mM": bath_c["H"]},
                        "catalogue": None,
                        "evidence": None,
                    },
                    {
                        "id": "B",
                        "diffusivity_m2_per_s": 1e-10,
                        "initial": {"form": "uniform", "concentration_mM": bath_c["B"]},
                        "catalogue": None,
                        "evidence": None,
                    },
                    {
                        "id": "Sugar",
                        "diffusivity_m2_per_s": 5e-10,
                        "initial": {"form": "uniform", "concentration_mM": bath_c["Sugar"]},
                        "catalogue": None,
                        "evidence": None,
                    },
                    {
                        "id": "O2",
                        "diffusivity_m2_per_s": 1e-9,
                        "initial": {"form": "uniform", "concentration_mM": bath_c["O2"]},
                        "catalogue": None,
                        "evidence": None,
                    },
                    {
                        "id": "Water",
                        "diffusivity_m2_per_s": 2e-9,
                        "initial": {"form": "uniform", "concentration_mM": bath_c["Water"]},
                        "catalogue": None,
                        "evidence": None,
                    },
                ],
                "ports": [
                    {
                        "id": f"p_{i}",
                        "outside_node": f"port_{i}",
                        "footprint": {"law": "nearest"},
                        "exchange_interval_steps": 2,
                        "initial_position_m": positions[i],
                    }
                    for i in order
                ],
            }
        )
        raw["experiment"]["continuum_field_trajectories"] = {
            f"p_{i}": [
                {"time": 0.0, "position_m": positions[i]},
                {"time": end, "position_m": end_pos[i]},
            ]
            for i in order
        }
    return raw


def test_fr89_full_bioenergetic_composition_worlds_a_b_c(tmp_path):
    """FR-89 Tier-3 end-to-end multi-physics composition verification (D224 landing note: 4
    compiled bioenergetic composite worlds — World A + offline X2, World B Phase 2a 2-cell
    overlap, World C LiveMotorSession X2-off, and World D FR-84 Phase 2b buffered/charged
    exterior continuum + FR-89 combined witness; placed in Tier 3 test_proton_buffer_kind.py to
    stay clear of Tier 2's 90 s cap):
    - World A: all 4 FR-82/FR-86 membrane cycles + coupled 2-shaft rotors + monoprotic
      cells.binding.rapid_binding@1 + FR-89 passive saturable network + FR-83 buffered held-bath
      pH jump, plus FR-68 audit_spec and separate offline X2 energy check;
    - World B: FR-84 Phase 2a 2-cell overlapping continuum field + full bioenergetic + rotors +
      FR-89 passive saturable network, verifying closed ledgers and 0-ULP cell-permutation parity;
    - World C: LiveMotorSession (strictly X2-off, Adviser Amendment 5) over World A verifying
      compile_count == 1, row_checks_compile_count == 1, split-checkpoint save/load 0-ULP parity,
      and export_replay_spec() offline 0-ULP parity;
    - World D: FR-84 Phase 2b buffered & charged 3D exterior continuum (uniform phi_o == 0,
      two-plate capacitance, electrolyte, facilitated monoprotic cells.binding.rapid_binding@1)
      coupled to 2 overlapping cells running FR-89 intracellular metabolism, all 4 FR-82/FR-86
      electrogenic membrane cycles, and coupled cells.cycle.ion_rotary_serial@1 rotors, verifying
      reaction-on-port refusal, row_checks='device' bitwise parity, full material/charge/energy/
      work/heat closure, and 0-ULP split-checkpoint save/load restart."""
    from cells.execution.live_session import LiveMotorSession
    from cells.execution.windows import WindowPolicy, run_windowed
    from cells.registry import thermodynamic_consistency as tc

    # ---- World A: Full Bioenergetic + Coupled Rotors + FR-89 + FR-83 Buffered Bath Switch ----
    raw_a = _fr89_bioenergetic_world(with_bath_schedule=True, dt=5e-4, end=2e-3)
    spec_a = parse_spec(raw_a)
    audit_a = tc.audit_spec(spec_a)
    assert audit_a["ok"] and audit_a["joint_feasible"]
    res_a = run(spec_a)
    h_a = res_a.history
    assert float(np.max(np.abs(h_a.reaction_work_pJ))) == 0.0
    assert float(h_a.reaction_dissipated_energy_pJ[-1, 0]) > 0.0
    assert np.all(np.asarray(h_a.reaction_route_heat_pJ[-1]) > 0.0)
    assert (
        abs(
            float(np.sum(h_a.reaction_route_heat_pJ[-1]))
            - float(h_a.reaction_dissipated_energy_pJ[-1, 0])
        )
        <= 1e-14
    )
    assert np.all(np.asarray(res_a.observations.reaction_dissipation_rate_pJ_per_s) >= 0.0)

    # Separate offline X2 energy check on World A (Adviser Amendment 5):
    raw_a_x2 = copy.deepcopy(raw_a)
    raw_a_x2["execution"]["energy_check"] = dict(
        check="cells.execution.step_doubled_energy@1",
        integration_error_cap=2e-3,
    )
    res_a_x2 = run(parse_spec(raw_a_x2))
    ec_a = res_a_x2.final.energy_check
    assert ec_a is not None and ec_a.max_integration_error <= 2e-3

    # ---- World B: FR-84 Phase 2a 2-Cell Overlapping Continuum Field + FR-89 + Rotors ----
    raw_b = _fr89_bioenergetic_world(with_continuum_phase2a=True, dt=5e-4, end=2e-3)
    spec_b = parse_spec(raw_b)
    res_b = run(spec_b)
    h_b = res_b.history
    assert float(np.max(np.abs(h_b.reaction_work_pJ))) == 0.0
    assert np.all(np.asarray(h_b.reaction_dissipated_energy_pJ[-1]) > 0.0)
    # 2 reactions x 2 cells = 4 routes (reaction-major: [r0:c0, r0:c1, r1:c0, r1:c1]).
    r_heat_b = np.asarray(h_b.reaction_route_heat_pJ[-1])
    assert abs((r_heat_b[0] + r_heat_b[2]) - float(h_b.reaction_dissipated_energy_pJ[-1, 0])) <= 1e-14
    assert abs((r_heat_b[1] + r_heat_b[3]) - float(h_b.reaction_dissipated_energy_pJ[-1, 1])) <= 1e-14
    # 0-ULP cell-permutation invariance on World B:
    spec_b_swap = parse_spec(
        _fr89_bioenergetic_world(with_continuum_phase2a=True, swap_cells=True, dt=5e-4, end=2e-3)
    )
    res_b_swap = run(spec_b_swap)
    np.testing.assert_array_equal(
        np.asarray(res_b.final.state.reaction_dissipated_energy_pJ),
        np.asarray(res_b_swap.final.state.reaction_dissipated_energy_pJ)[::-1],
    )

    # ---- World C: LiveMotorSession (strictly X2-off!) over World A ----
    raw_c = _fr89_bioenergetic_world(with_bath_schedule=True, dt=5e-4, end=4e-3)
    spec_c = parse_spec(raw_c)
    policy = WindowPolicy(window_steps=4, row_checks="device")
    r_rev = [[0.055, 0.008], [0.008, 0.052]]
    with LiveMotorSession(spec_c, policy=policy) as session:
        session.advance_to(2e-3, observe="end")
        session.set_rotor_controls(directions={"rot_a_0": -1}, coupling_resistance=r_rev)
        ckpt_dir = session.save_snapshot(tmp_path / "fr89_world_c_ckpt")
        seg_end = session.advance_to(4e-3, observe="end")
        st_end = seg_end.checkpoint.state
        assert session.compile_count == 1
        assert session.row_checks_compile_count == 1
        assert session.row_checks_report["host_decided"]["failed"] == 0
        replay_spec = session.export_replay_spec()

    # Split-checkpoint reload 0-ULP bitwise parity:
    with LiveMotorSession.load_snapshot(ckpt_dir, policy=policy) as resumed:
        res_seg = resumed.advance_to(4e-3, observe="end")
        for a, b in zip(st_end, res_seg.checkpoint.state, strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

    # Offline export_replay_spec() 0-ULP bitwise parity:
    off_res = run_windowed(replay_spec, policy=policy)
    for a, b in zip(st_end, off_res.final.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

    # ---- World D: FR-84 Phase 2b (Buffered & Charged Exterior Continuum) + FR-89 Combined ----
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import species_reactions as sr
    from cells.records.io import load_snapshot, write_snapshot
    from tests.window_row_check_fixtures import assert_same_windows, windows

    raw_d = _fr89_bioenergetic_world(with_continuum_phase2b=True, dt=5e-4, end=2e-3)
    # Fail-closed check: reaction routes directly on buffered continuum ports stay strictly refused.
    raw_d_port_rxn = copy.deepcopy(raw_d)
    for op_entry in raw_d_port_rxn["model"]["operators"]:
        if op_entry["law"] == sr.LAW_ID:
            op_entry["reactions"][0]["sites"] = {"cells": ["cell_0"], "outside": ["port_0"]}
    with pytest.raises(ConfigError):
        parse_spec(raw_d_port_rxn)

    spec_d = parse_spec(raw_d)
    assert cfe.uses_buffered_staging(spec_d.model)
    assert sr.uses_extended_passive_kinetics(spec_d.model)
    model_d = get_model(spec_d.model)
    n_checks_d = len(model_d.inner.LEDGERS) + sum(len(op.LEDGERS) for op in model_d.operators)
    assert n_checks_d <= 31

    dev_d = windows(spec_d, 2, "device")
    host_d = windows(spec_d, 2, "host")
    assert any(w.row_checks.decided_by == "device" for w in dev_d)
    assert_same_windows(host_d, dev_d)

    _, p_d = model_d.initial_values(spec_d)
    z_d = np.asarray(p_d.valence).reshape(-1, 1)
    cap_d = np.asarray(p_d.membrane_capacitance)
    for w in dev_d:
        assert np.all(np.asarray(w.observations.reaction_dissipation_rate_pJ_per_s) >= 0.0)
        vm_by_t = {
            round(float(t), 10): v
            for t, v in zip(
                w.observations.times, np.asarray(w.observations.membrane_voltage_V), strict=True
            )
        }
        for k in range(len(w.times)):
            row = model_d.STATE_TYPE(*(np.asarray(v)[k] for v in w.history))
            bal = model_d.balances(row, p_d)
            assert abs(float(bal["energy"])) < 1e-5
            assert abs(float(bal["field_grid_energy"])) < 1e-9
            assert float(np.max(np.abs(bal["field_debit_sync"]))) <= 1e-14
            # 1 ULP of 55,000 fmol Water on a continuum voxel/port is 2^-37 ≈ 7.28e-12 fmol.
            assert float(np.max(np.abs(bal["field_material"]))) <= 1e-11
            assert float(np.max(np.abs(bal["local"]))) <= 1e-14
            assert float(np.max(np.abs(bal["outside"]))) <= 1e-11
            assert float(np.max(np.abs(bal["global_charge"]))) <= 1e-26
            assert float(np.max(np.abs(row.reaction_work_pJ))) == 0.0
            assert float(np.max(np.abs(row.electrode_charge_transferred_C))) == 0.0
            assert float(np.max(np.abs(row.electrode_work_pJ))) == 0.0
            qc = np.asarray(p_d.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
                z_d * np.asarray(row.amount_increment), axis=0
            )
            qo = np.asarray(p_d.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
                z_d * np.asarray(row.extracellular_amount_increment), axis=0
            )
            assert float(np.max(np.abs(qc + qo))) <= 1e-24
            tk = round(float(w.times[k]), 10)
            if tk in vm_by_t:
                assert float(np.max(np.abs(qo + cap_d * vm_by_t[tk]))) <= 1e-24

    f_d = dev_d[-1].final.state
    f_row = model_d.STATE_TYPE(*(np.asarray(v) for v in f_d))
    bal_f = model_d.balances(f_row, p_d)
    cfe_op_d = next(o for o in model_d.operators if o.LAW_ID == cfe.LAW_ID)
    _, _, e_mag_f = cfe_op_d.own_magnitudes(f_row, p_d, xp=np)
    assert abs(float(bal_f["field_grid_energy"])) <= 1e-14 * max(float(e_mag_f), 1.0)
    assert np.all(np.asarray(f_d.reaction_dissipated_energy_pJ) > 0.0)
    r_heat_d = np.asarray(f_d.reaction_route_heat_pJ)
    assert np.all(r_heat_d > 0.0)
    assert abs((r_heat_d[0] + r_heat_d[2]) - float(f_d.reaction_dissipated_energy_pJ[0])) <= 1e-14
    assert abs((r_heat_d[1] + r_heat_d[3]) - float(f_d.reaction_dissipated_energy_pJ[1])) <= 1e-14

    # Clean split-checkpoint save/load restart 0-ULP bitwise parity on World D:
    ckpt_d_dir = write_snapshot(tmp_path / "fr89_world_d_phase2b_ckpt", spec_d, dev_d[0].final)
    snap_d = load_snapshot(ckpt_d_dir)
    rest_d = windows(spec_d, 2, "device", snap_d.checkpoint)
    for a, b in zip(f_d, rest_d[-1].final.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
