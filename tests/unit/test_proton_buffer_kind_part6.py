"""Part 6 of B4 / rapid-buffer Tier-3 suite (sharded from test_proton_buffer_kind_part2.py):
FR-84 Phase 2b buffered 3D continuum field exchange end-to-end suite.
"""

import math

import numpy as np

from cells.definitions.specs import parse_spec
from cells.kinds import proton_buffer
from cells.registry.models import get_model


def test_continuum_field_exchange_phase2b_buffered_equivalence_deep_depletion_general_and_hybrid():
    """FR-84 Phase 2b compiled end-to-end buffered continuum suite (Tier 3, ~150 s cold on 1 core):
    (1) buffered exterior continuum (h = 1e-4 mM, 1 mM buffer, pKa = 7.0) with
        cells.route.proton_constant_field_leak@1 + cells.cycle.ion_rotary_serial@1 +
        cells.heat.trapezoid_nonnegative@1, exact free-H readout, two-plate capacitance, and
        < 1e-12 pJ closure;
    (2) deep depletion through the buffer equivalence point (h/h_0 < 1e-5) with exact
        field_grid_energy < 1e-12 pJ;
    (3) general multi-ligand cells.binding.rapid_binding@1 (H + Mg + immobile ATP) with
        cells.route.proton_constant_field_leak@2, row_checks='device' bitwise parity, and
        < 1e-12 pJ closure;
    (4) hybrid world combining a facilitated (D_H = 16 D_B) buffered continuum port with passive
        cytosolic cells.operator.local_species_reactions@1 and cells.cycle.ion_rotary_serial@1."""
    from cells.definitions import pump_composite_spec as cs
    from cells.execution.runner import run as run_sim
    from cells.kinds import passive_routes, transporter
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import species_reactions as sr
    from tests.unit.test_species_exchange import _fr84_phase2b_raw
    from tests.window_row_check_fixtures import assert_same_windows, windows
    from validation.tissue import secreted_species_fixtures as fx
    from validation.tissue import species_reactions_fixtures as rfx

    def _max_err(res, spec):
        m = get_model(spec.model)
        _, p = m.initial_values(spec)
        e_max, ge_max = 0.0, 0.0
        for k in range(len(res.times)):
            row = m.STATE_TYPE(*(np.asarray(v)[k] for v in res.history))
            bal = m.balances(row, p)
            e_max = max(e_max, abs(float(bal["energy"])))
            ge_max = max(ge_max, abs(float(bal["field_grid_energy"])))
        return e_max, ge_max, m, p

    # (1) Buffered exterior equivalence + single-cell gauge_reference two-plate capacitance
    raw_eq = _fr84_phase2b_raw(buffered_outside=True, with_rotor=True, k_exch=1, dt=1e-4, n_steps=4)
    raw_eq["execution"]["jit"] = True
    spec_eq = parse_spec(raw_eq)
    res_eq = run_sim(spec_eq)
    e_eq, ge_eq, _, p_eq = _max_err(res_eq, spec_eq)
    assert abs(float(res_eq.history.field_sampled_concentration_mM[0, 0, 0]) - 1e-4) <= 1e-15
    assert e_eq < 1e-12 and ge_eq < 1e-12
    z_eq = np.asarray(p_eq.valence)
    qc = np.asarray(p_eq.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_eq * np.asarray(res_eq.history.amount_increment[-1]), axis=0
    )
    qo = np.asarray(p_eq.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_eq * np.asarray(res_eq.history.extracellular_amount_increment[-1]), axis=0
    )
    assert float(np.max(np.abs(qc + qo))) <= 1e-26
    assert float(np.max(np.abs(qo + np.asarray(p_eq.membrane_capacitance) * np.asarray(res_eq.observations.membrane_voltage_V[-1])))) <= 1e-25

    # (2) Deep depletion h/h_0 < 1e-5 through buffer equivalence point
    raw_dep = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=True,
        grid_shape=(2, 1, 1),
        spacing_m=(1e-6, 1e-6, 1e-6),
        h_free_ext_mM=1e-4,
        b_ext_mM=0.002,
        pk_b=7.0,
        k_on_ext=1e12,
        h_free_cell_mM=1e-10,
        b_cell_mM=5.0,
        v_m0=-0.060,
        leak_perm=2e-4,
        with_rotor=True,
        d_h=0.0,
        d_b=0.0,
        k_exch=1,
        dt=2.5e-4,
        n_steps=200,
        max_lj_V=1e-2,
    )
    raw_dep["execution"]["jit"] = True
    raw_dep["model"]["membranes"][0]["area_m2"] = 1e-11
    raw_dep["model"]["membranes"][0]["capacitance_F"] = 5e-11
    q_dep_c = 5e-11 * (-0.060)
    raw_dep["model"]["cells"][0]["initial_charge_C"] = q_dep_c
    raw_dep["model"]["extracellular"][0]["initial_charge_C"] = -q_dep_c
    val_dep = {s["id"]: s["valence"] for s in raw_dep["model"]["species"]}
    raw_dep["model"]["cells"][0]["fixed_charge_equivalent_fmol"] = q_dep_c / CHARGE_PER_FMOL - sum(
        val_dep[s] * a for s, a in raw_dep["model"]["cells"][0]["initial_amount_fmol"].items()
    )
    raw_dep["model"]["extracellular"][0]["fixed_charge_equivalent_fmol"] = -q_dep_c / CHARGE_PER_FMOL - sum(
        val_dep[s] * a for s, a in raw_dep["model"]["extracellular"][0]["initial_amount_fmol"].items()
    )
    raw_dep["model"][transporter.MODEL_KEY]["populations"][0]["capacity_fmol_s"] = 1e-9
    raw_dep["model"][transporter.MODEL_KEY]["populations"][0]["parameters"]["steps_per_turn"] = 3
    raw_dep["experiment"][transporter.ROTOR_SCHEDULE_KEY][0]["torque"][0]["torque_pN_nm"] = 0.0
    spec_dep = parse_spec(raw_dep)
    res_dep = run_sim(spec_dep)
    _, ge_dep, _, _ = _max_err(res_dep, spec_dep)
    h_post = np.asarray(res_dep.history.field_post_exchange_concentration_mM)[:, 0, 0]
    assert float(h_post[-1] / h_post[0]) < 1e-5
    assert ge_dep < 1e-12

    # (3) General multi-ligand cells.binding.rapid_binding@1 (H + Mg + immobile ATP) with device checks
    ln10 = math.log(10.0)
    cap_F, v_m0 = 1e-12, -0.050
    q_c = cap_F * v_m0 / CHARGE_PER_FMOL
    val_g = dict(Na=1, Cl=-1, H=1, Mg=2, ATP=-4)
    cc_g = dict(Na=10.0, Cl=20.0, H=0.5, Mg=1.0, ATP=2.0)
    oc_g = dict(Na=145.0, Cl=150.0, H=0.8, Mg=1.2, ATP=2.0)
    base_g = {
        "schema_version": 1,
        "model": {
            "id": "cells.model.resolved_pump_tissue@3",
            "temperature_K": 310.0,
            "standard_concentration_mM": 1000.0,
            "species": [
                dict(id="Na", valence=1, standard_mu_RT=0.0),
                dict(id="Cl", valence=-1, standard_mu_RT=0.0),
                dict(id="H", valence=1, standard_mu_RT=0.0),
                dict(id="Mg", valence=2, standard_mu_RT=0.0),
                dict(
                    id="ATP",
                    valence=-4,
                    standard_mu_RT=0.0,
                    forms=[
                        dict(id="HATP", counts={"H": 1}, valence=-3, standard_mu_RT=-6.5 * ln10),
                        dict(id="MgATP", counts={"Mg": 1}, valence=-2, standard_mu_RT=-4.0 * ln10),
                    ],
                ),
            ],
            "cells": [
                {
                    "id": "cell_0",
                    "volume_pL": 1.0,
                    "initial_amount_fmol": dict(cc_g),
                    "fixed_charge_equivalent_fmol": q_c - sum(val_g[s] * cc_g[s] for s in val_g),
                    "initial_charge_C": cap_F * v_m0,
                }
            ],
            "extracellular": [
                {
                    "id": "port_0",
                    "volume_pL": 1.0,
                    "initial_amount_fmol": dict(oc_g),
                    "fixed_charge_equivalent_fmol": -q_c - sum(val_g[s] * oc_g[s] for s in val_g),
                    "initial_charge_C": -cap_F * v_m0,
                    "reservoir": False,
                    "boundary_potential_V": 0.0,
                }
            ],
            "closure": {
                "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                "gauge_reference": "port_0",
            },
            "membranes": [
                {
                    "id": "mem_0",
                    "inside": "cell_0",
                    "outside": "port_0",
                    "area_m2": 1e-10,
                    "capacitance_F": cap_F,
                    "permeability_m_per_s": dict.fromkeys(val_g, 0.0),
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                }
            ],
            "channels": [],
            "junctions": [],
            "faces": [],
            passive_routes.MODEL_KEY: [
                {
                    "id": "h_leak_v2",
                    "patch": "mem_0",
                    "law": "cells.route.proton_constant_field_leak@2",
                    "species": "H",
                    "permeability_m_per_s": 1e-6,
                }
            ],
            proton_buffer.MODEL_KEY: [
                {
                    "read_id": proton_buffer.GENERAL_READ_ID,
                    "ligand_rows": ["H", "Mg"],
                    "binders": {"cell_0": ["ATP"], "port_0": ["ATP"]},
                    "k_on_per_mM_s": {"ATP": {"H": 1e9, "Mg": 1e8}},
                    "proton_row": "H",
                }
            ],
        },
        "experiment": {
            "end_time": 0.004,
            "observation_times": [0.0, 0.001, 0.002, 0.003, 0.004],
            "membrane_controls": [{"membrane_id": "mem_0", "schedule": [{"time": 0.0, "availability": 1.0}]}],
            "channel_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "junction_controls": [],
        },
        "execution": {
            "backend": "cpu",
            "solver": fx.IMEX,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": 1e-3,
            "max_steps": 8,
            "capacity": 1,
            "extracellular_capacity": 1,
            "membrane_capacity": 1,
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": True,
            "material_balance_atol_fmol": dict.fromkeys(val_g, 1e-10),
        },
    }
    raw_g = cs.frozen_definition(base_g)
    raw_g["model"]["operators"] = [
        {
            "law": cfe.LAW_ID,
            "grid": {
                "shape": [4, 1, 1],
                "low_m": [0.0, 0.0, 0.0],
                "spacing_m": [1e-5, 1e-5, 1e-5],
                "boundaries": {k: {"kind": "neumann"} for k in cfe.FACE_KEYS},
            },
            "electrolyte": {
                "counter_ion": "Cl",
                "background_ionic_strength_mM": 150.0,
                "max_liquid_junction_V": 1e-3,
            },
            "species": [
                {"id": "H", "diffusivity_m2_per_s": 1e-9, "initial": {"form": "uniform", "concentration_mM": oc_g["H"]}, "catalogue": None, "evidence": None},
                {"id": "Mg", "diffusivity_m2_per_s": 5e-10, "initial": {"form": "uniform", "concentration_mM": oc_g["Mg"]}, "catalogue": None, "evidence": None},
                {"id": "ATP", "diffusivity_m2_per_s": 0.0, "initial": {"form": "uniform", "concentration_mM": oc_g["ATP"]}, "catalogue": None, "evidence": None},
            ],
            "ports": [
                {"id": "p_0", "outside_node": "port_0", "footprint": {"law": "nearest"}, "exchange_interval_steps": 2, "initial_position_m": [5e-6, 5e-6, 5e-6]}
            ],
        }
    ]
    raw_g["experiment"][cfe.TRAJECTORIES_KEY] = {}
    spec_g = parse_spec(raw_g)
    assert_same_windows(windows(spec_g, 2, "host"), windows(spec_g, 2, "device"))
    e_g, ge_g, _, _ = _max_err(run_sim(spec_g), spec_g)
    assert e_g < 1e-12 and ge_g < 1e-12

    # (4) Hybrid world: facilitated buffered continuum + cytosolic passive reactions + rotor
    raw_hyb = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=True,
        d_h=1.6e-9,
        d_b=1e-10,
        with_rotor=True,
        k_exch=2,
        dt=1e-3,
        n_steps=4,
    )
    raw_hyb["execution"]["jit"] = True
    for sid, mu in (("S", 0.0), ("P_prod", -0.5)):
        raw_hyb["model"]["species"].append(dict(id=sid, valence=0, standard_mu_RT=mu))
        for n in (*raw_hyb["model"]["cells"], *raw_hyb["model"]["extracellular"]):
            n["initial_amount_fmol"][sid] = (2.0 if sid == "S" and n["id"] == "port_0" else 0.5) * n["volume_pL"]
        for m in raw_hyb["model"]["membranes"]:
            m["permeability_m_per_s"][sid] = 0.0
        raw_hyb["execution"]["material_balance_atol_fmol"][sid] = 1e-10
    raw_hyb["model"][passive_routes.MODEL_KEY].append(
        {"id": "s_perm", "patch": "mem_0", "law": "cells.route.passive_neutral_permeation@1", "species": "S", "permeability_m_per_s": 5e-7}
    )
    op_hyb = raw_hyb["model"]["operators"][0]
    op_hyb["species"].append(
        {"id": "S", "diffusivity_m2_per_s": 5e-10, "initial": {"form": "uniform", "concentration_mM": 2.0}, "catalogue": None, "evidence": None}
    )
    traj_hyb = raw_hyb["experiment"].pop(cfe.TRAJECTORIES_KEY)
    raw_hyb["model"]["operators"] = []
    raw_hyb = rfx.with_reactions(
        raw_hyb,
        [
            dict(id="S", moieties={"S": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
            dict(id="P_prod", moieties={"S": 1}, standard_mu_RT=-0.5, catalogue=None, evidence=None),
        ],
        [dict(id="iso", sites={"cells": ["cell_0"]}, reactants={"S": 1}, products={"P_prod": 1}, law=sr.PASSIVE_LAW, forward_rate_per_s=2.0, factors=[])],
        [("iso", None, [(0.0, 1.0)])],
        c0=1000.0,
    )
    raw_hyb["model"]["operators"].append(op_hyb)
    raw_hyb["experiment"][cfe.TRAJECTORIES_KEY] = traj_hyb
    spec_hyb = parse_spec(raw_hyb)
    e_h, ge_h, _, _ = _max_err(run_sim(spec_hyb), spec_hyb)
    assert e_h < 1e-12 and ge_h < 1e-12
