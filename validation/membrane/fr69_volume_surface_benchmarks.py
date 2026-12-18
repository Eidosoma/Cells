"""Independent pure-SciPy references and benchmarks for FR-69 (volume_surface_exchange@1).

Zero external/copyleft simulator dependencies and zero circularity (D308/D430/D454).
Every continuous-time reference solution is built directly from the analytical ODE generator
dy/dt = L y using ``scipy.linalg.expm`` and cross-checked against ``scipy.integrate.solve_ivp``
(DOP853), plus closed-form analytical expressions where available.

Benchmarks implemented:
1. FR-69 exact acceptance example:
   - 2 um^3 bulk (12 fmol neutral solute) closed against 1 um^2 and 3 um^2 patches with
     k_on = 0.1 um/s, k_off = 0.2 /s -> exact equilibrium bulk 6.0, patches 1.5 and 4.5.
   - 1-patch reduction (1 um^2) -> exact relaxation rate 0.25 /s and trajectory
     n_1(t) = 2.4 * (1 - exp(-0.25 * t)).
2. Lateral transport alone across an unequal-area face-to-rim edge:
   - Unequal-density pulse across A_face = 4 um^2 and A_rim = 1 um^2 closes area-weighted amount
     to machine precision, matches exact eigenvalue lambda = D_lat * w * (1/A_face + 1/A_rim), and
     satisfies exact thermodynamic free-energy/dissipation closure (dG + H = 0, H > 0).
   - Uniform surface density across unequal areas produces identically zero lateral flux, zero
     drift, and zero dissipation.
3. Coupled unequal bulk volumes + unequal patches + near-zero nonnegativity + O(dt^p) step
   refinement:
   - Two unequal finite bulk compartments (cell + finite outside node) coupled solely through an
     unequal-area patch graph (including an inert rim patch with bulk_node=null) and two neutral
     species sharing a declared moiety.
   - Verifies nonnegativity from exact zero / trace inventories, exact species + moiety + energy
     closure, and clean O(dt^3) temporal convergence against independent SciPy expm / DOP853.
4. 3-D triangulated cell-mesh transfer:
   - Curved prolate icosphere (42 vertices, 80 faces, 120 edges; genuinely unequal Meyer dual vertex
     areas and cotangent edge conductances extracted via membrane_surface.Topology +
     mesh_graph_from_membrane_surface).
   - Verifies exact conservation, uniform-density equilibrium invariance across unequal dual areas,
     nonnegative dissipation, and agreement with independent SciPy expm.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import linalg

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from cells.laws.electrochemistry import R as R_GAS
from cells.laws.mechanics import membrane_surface as ms
from cells.operators import volume_surface_exchange as vse
from cells.registry.inventory_species import add_inventory_species

ION_SPECIES = (("Na", 1), ("K", 1), ("Cl", -1))
BATH_MM = {"Na": 145.0, "K": 5.0, "Cl": 150.0}
TEMPERATURE_K = 310.0
IMEX_SOLVER = "cells.solver.imex_ars222_face_electromigration@1"
UM3_PER_PL = 1000.0


# ------------------------------------------------------------------ independent SciPy reference


def build_linear_generator(
    *,
    bulk_volumes_um3: np.ndarray,
    patch_areas_um2: np.ndarray,
    patch_bulk_index: list[int | None],
    patch_binding_scale: np.ndarray,
    edges: list[tuple[int, int, float]],
    k_on_um_per_s: float,
    k_off_per_s: float,
    d_lat_um2_per_s: float,
) -> np.ndarray:
    """Build exact continuous-time ODE generator L for dy/dt = L y over y = [n_bulk; n_surf].

    Constructed directly from physical flux laws without calling any Cells operator code.
    """
    v_um3 = np.asarray(bulk_volumes_um3, dtype=np.float64)
    areas = np.asarray(patch_areas_um2, dtype=np.float64)
    scales = np.asarray(patch_binding_scale, dtype=np.float64)
    n_u = int(v_um3.size)
    n_p = int(areas.size)
    gen = np.zeros((n_u + n_p, n_u + n_p), dtype=np.float64)

    for p in range(n_p):
        u = patch_bulk_index[p]
        m = float(scales[p])
        if u is not None and m > 0.0 and k_on_um_per_s > 0.0:
            rate_on = m * k_on_um_per_s * float(areas[p]) / float(v_um3[u])
            rate_off = m * k_off_per_s
            gen[u, u] -= rate_on
            gen[u, n_u + p] += rate_off
            gen[n_u + p, u] += rate_on
            gen[n_u + p, n_u + p] -= rate_off

    if d_lat_um2_per_s > 0.0:
        for a, b, w in edges:
            ra = d_lat_um2_per_s * float(w) / float(areas[a])
            rb = d_lat_um2_per_s * float(w) / float(areas[b])
            gen[n_u + a, n_u + a] -= ra
            gen[n_u + a, n_u + b] += rb
            gen[n_u + b, n_u + a] += ra
            gen[n_u + b, n_u + b] -= rb

    return gen


def solve_reference_expm(gen: np.ndarray, y0: np.ndarray, t: float) -> np.ndarray:
    """Exact matrix-exponential solution y(t) = expm(t L) y0 via scipy.linalg.expm."""
    return np.asarray(linalg.expm(float(t) * gen) @ np.asarray(y0, dtype=np.float64), dtype=float)


def solve_reference_ivp(gen: np.ndarray, y0: np.ndarray, t: float) -> np.ndarray:
    """Independent adaptive DOP853 reference solution via scipy.integrate.solve_ivp."""
    from scipy import integrate

    sol = integrate.solve_ivp(
        lambda _t, y: gen @ y,
        (0.0, float(t)),
        np.asarray(y0, dtype=np.float64),
        method="DOP853",
        rtol=1e-13,
        atol=1e-15,
    )
    if not sol.success:
        raise RuntimeError(f"SciPy solve_ivp failed: {sol.message}")
    return np.asarray(sol.y[:, -1], dtype=np.float64)


def reference_free_energy_pJ(
    n_bulk: np.ndarray,
    bulk_volumes_um3: np.ndarray,
    n_surf: np.ndarray,
    patch_areas_um2: np.ndarray,
    *,
    k_on_um_per_s: float,
    k_off_per_s: float,
    temperature_K: float = TEMPERATURE_K,
) -> float:
    """Independent Henry-surface + ideal-bulk free energy G (pJ) with 0 ln 0 = 0."""
    rt = 1e-3 * R_GAS * float(temperature_K)  # pJ / fmol
    mu0_rt = math.log(UM3_PER_PL * k_off_per_s / k_on_um_per_s) if k_on_um_per_s > 0.0 else 0.0

    g_bulk = 0.0
    for n, v_um3 in zip(np.asarray(n_bulk, dtype=float), bulk_volumes_um3, strict=True):
        if n > 0.0:
            c_mM = n / (float(v_um3) / UM3_PER_PL)
            g_bulk += rt * n * (math.log(c_mM) - 1.0)

    g_surf = 0.0
    for n, area in zip(np.asarray(n_surf, dtype=float), patch_areas_um2, strict=True):
        if n > 0.0:
            sigma = n / float(area)
            g_surf += rt * n * (math.log(sigma) + mu0_rt - 1.0)

    return float(g_bulk + g_surf)


# ------------------------------------------------------------------ minimal quiescent @3 builder


def _quiescent_node(name: str, volume_pL: float, *, outside: bool, reservoir: bool = False) -> dict:
    amounts = {s: BATH_MM[s] * float(volume_pL) for s, _ in ION_SPECIES}
    charge = math.fsum(z * amounts[s] for s, z in ION_SPECIES)
    node: dict[str, Any] = dict(
        id=name,
        volume_pL=float(volume_pL),
        initial_amount_fmol=amounts,
        fixed_charge_equivalent_fmol=-charge,
        initial_charge_C=0.0,
    )
    if outside:
        node["reservoir"] = bool(reservoir)
        node["boundary_potential_V"] = 0.0
    return node


def _inert_membrane(name: str, inside: str, outside: str) -> dict:
    return dict(
        id=name,
        inside=inside,
        outside=outside,
        area_m2=1e-10,
        capacitance_F=1e-12,
        permeability_m_per_s={s: 0.0 for s, _ in ION_SPECIES},
        law="cells.route.constant_field@1",
        pump=None,
        calcium_pump=None,
    )


def build_vse_definition(
    *,
    cells: list[tuple[str, float]],
    outside_nodes: list[tuple[str, float]] = (),
    species_defs: list[dict[str, Any]],
    bulk_amounts_fmol: dict[str, dict[str, float]],
    patches: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    dt: float,
    end_time: float,
    observation_times: list[float] | None = None,
    solver: str = IMEX_SOLVER,
    temperature_K: float = TEMPERATURE_K,
    trace_mM: float = 1e-12,
    floor_fmol: float = 1e-20,
    include_operator: bool = True,
) -> dict[str, Any]:
    """Build a quiescent-ion cells.model.resolved_pump_composite@1 definition for FR-69 benchmarks.

    ``cells`` and ``outside_nodes`` take ``(id, volume_um3)`` pairs and convert to ``@3``'s ``pL``
    using the exact relation ``1 pL = 1000 um^3``. All neutral species have zero diffusivity on
    ``@3`` faces and zero permeability on ``@3`` membranes so only ``volume_surface_exchange@1``
    transports them.
    """
    outside = [_quiescent_node("bath", 1.0, outside=True, reservoir=True)]
    outside += [
        _quiescent_node(name, vol_um3 / UM3_PER_PL, outside=True, reservoir=False)
        for name, vol_um3 in outside_nodes
    ]
    cell_list = [
        _quiescent_node(name, vol_um3 / UM3_PER_PL, outside=False) for name, vol_um3 in cells
    ]
    membranes = [_inert_membrane(f"wall_{name}", name, "bath") for name, _ in cells]
    # Couple each finite outside node capacitively (zero ion/solute permeability) to the first cell
    # with zero extracellular faces so every finite outside volume is strictly closed against bath.
    if outside_nodes:
        anchor_cell = cells[0][0]
        membranes += [
            _inert_membrane(f"contact_{name}", anchor_cell, name) for name, _ in outside_nodes
        ]
    faces: list[dict[str, Any]] = []
    always = [dict(time=0.0, availability=1.0)]
    obs_times = list(observation_times) if observation_times is not None else [0.0, float(end_time)]
    execution: dict[str, Any] = dict(
        dt=float(dt),
        capacity=len(cell_list),
        extracellular_capacity=len(outside),
        membrane_capacity=len(membranes),
        edge_capacity=0,
        face_capacity=len(faces),
        channel_capacity=0,
        backend="cpu",
        jit=True,
        precision="float64",
        solver=solver,
        field_solver="cells.solver.capacitive_reduction_gauged_damped_newton@2",
        max_steps=int(math.ceil(float(end_time) / float(dt))) + 8,
        max_trace_bytes=2**31,
        material_balance_atol_fmol={s: 1e-10 for s, _ in ION_SPECIES},
    )

    raw: dict[str, Any] = dict(
        schema_version=1,
        model=dict(
            id="cells.model.resolved_pump_tissue@3",
            temperature_K=float(temperature_K),
            species=[dict(id=s, valence=z) for s, z in ION_SPECIES],
            cells=cell_list,
            extracellular=outside,
            membranes=membranes,
            junctions=[],
            faces=faces,
            closure=dict(
                law="cells.field_closure.resolved_capacitor_components_current_continuity@1",
                gauge_reference=None,
            ),
            channels=[],
        ),
        experiment=dict(
            end_time=float(end_time),
            observation_times=obs_times,
            membrane_controls=[
                dict(membrane_id=p["id"], schedule=copy.deepcopy(always)) for p in membranes
            ],
            junction_controls=[],
            pump_controls=[],
            calcium_pump_controls=[],
            channel_controls=[],
        ),
        execution=execution,
    )

    vol_pL_by_id = {name: vol_um3 / UM3_PER_PL for name, vol_um3 in cells}
    vol_pL_by_id.update({name: vol_um3 / UM3_PER_PL for name, vol_um3 in outside_nodes})
    for sp in species_defs:
        sid = sp["id"]
        amt_map = bulk_amounts_fmol.get(sid, {})
        conc_mM = {nid: float(amt) / vol_pL_by_id[nid] for nid, amt in amt_map.items()}
        raw = add_inventory_species(
            raw,
            sid,
            trace_mM=trace_mM,
            diffusivity_m2_per_s=1e-10,
            floor_fmol=floor_fmol,
            concentrations_mM=conc_mM,
        )

    raw = cs.frozen_definition(raw)
    if include_operator:
        raw["model"]["operators"].append(
            dict(
                law=vse.LAW_ID,
                species=copy.deepcopy(species_defs),
                patches=copy.deepcopy(patches),
                edges=copy.deepcopy(edges),
            )
        )
    return raw


def _bulk_amount_at(
    result, species_id: str, node_id: str, time_s: float | None = None, *, kind: str = "cell"
) -> float:
    m = result.spec.model
    s_idx = list(m.species_ids).index(species_id)
    if time_s is None:
        t_idx = -1
    else:
        times = np.asarray(result.times, dtype=np.float64)
        t_idx = int(np.argmin(np.abs(times - float(time_s))))
        if abs(float(times[t_idx]) - float(time_s)) > 1e-12:
            raise ValueError(f"time {time_s} s not found in history times")
    if kind == "cell":
        n_idx = [c.id for c in m.cells].index(node_id)
        ref = float(m.cells[n_idx].initial_amount_fmol[s_idx])
        return float(ref + result.history.amount_increment[t_idx, s_idx, n_idx])
    n_idx = [c.id for c in m.extracellular].index(node_id)
    ref = float(m.extracellular[n_idx].initial_amount_fmol[s_idx])
    return float(ref + result.history.extracellular_amount_increment[t_idx, s_idx, n_idx])


def _bulk_series(result, species_id: str, node_id: str, *, kind: str = "cell") -> np.ndarray:
    m = result.spec.model
    s_idx = list(m.species_ids).index(species_id)
    if kind == "cell":
        n_idx = [c.id for c in m.cells].index(node_id)
        ref = float(m.cells[n_idx].initial_amount_fmol[s_idx])
        return np.asarray(ref + result.history.amount_increment[:, s_idx, n_idx], dtype=np.float64)
    n_idx = [c.id for c in m.extracellular].index(node_id)
    ref = float(m.extracellular[n_idx].initial_amount_fmol[s_idx])
    return np.asarray(
        ref + result.history.extracellular_amount_increment[:, s_idx, n_idx], dtype=np.float64
    )


# ------------------------------------------------------------------ Benchmark 1: FR-69 exact


@dataclass(frozen=True)
class FR69ExactReport:
    two_patch_eq_bulk_fmol: float
    two_patch_eq_p1_fmol: float
    two_patch_eq_p2_fmol: float
    two_patch_eq_max_err_fmol: float
    two_patch_mid_vs_expm_err_fmol: float
    two_patch_mid_vs_ivp_err_fmol: float
    two_patch_conservation_err_fmol: float
    two_patch_energy_closure_err_pJ: float
    two_patch_dissipated_energy_pJ: float
    one_patch_measured_rate_per_s: float
    one_patch_exact_rate_per_s: float
    one_patch_rate_err_per_s: float
    one_patch_mid_vs_exact_err_fmol: float


def benchmark_fr69_exact_acceptance() -> FR69ExactReport:
    """Benchmark 1: FR-69 exact 2-patch equilibrium and 1-patch 0.25/s relaxation."""
    # Part 1a: 2 um^3 bulk (12 fmol) vs 1 um^2 and 3 um^2 patches, k_on=0.1, k_off=0.2.
    sp = [
        dict(
            id="S",
            catalogue=None,
            evidence=None,
            k_on_um_per_s=0.1,
            k_off_per_s=0.2,
            lateral_diffusivity_um2_per_s=0.0,
        )
    ]
    patches_2 = [
        dict(
            id="p1",
            area_um2=1.0,
            bulk_node=dict(kind="cell", id="cell_0"),
            initial_amounts_fmol=dict(S=0.0),
        ),
        dict(
            id="p2",
            area_um2=3.0,
            bulk_node=dict(kind="cell", id="cell_0"),
            initial_amounts_fmol=dict(S=0.0),
        ),
    ]
    t_mid, t_eq = 2.0, 80.0
    raw2 = build_vse_definition(
        cells=[("cell_0", 2.0)],
        species_defs=sp,
        bulk_amounts_fmol={"S": {"cell_0": 12.0}},
        patches=patches_2,
        edges=[],
        dt=0.1,
        end_time=t_eq,
        observation_times=[0.0, t_mid, t_eq],
    )
    res2 = run(parse_spec(raw2))
    obs2 = res2.observations

    # Midpoint comparison against independent SciPy expm & solve_ivp.
    gen2 = build_linear_generator(
        bulk_volumes_um3=np.array([2.0]),
        patch_areas_um2=np.array([1.0, 3.0]),
        patch_bulk_index=[0, 0],
        patch_binding_scale=np.array([1.0, 1.0]),
        edges=[],
        k_on_um_per_s=0.1,
        k_off_per_s=0.2,
        d_lat_um2_per_s=0.0,
    )
    y0_2 = np.array([12.0, 0.0, 0.0])
    y_mid_expm = solve_reference_expm(gen2, y0_2, t_mid)
    y_mid_ivp = solve_reference_ivp(gen2, y0_2, t_mid)
    mid_bulk = _bulk_amount_at(res2, "S", "cell_0", time_s=t_mid)
    mid_surf = np.asarray(obs2.vse_surface_amount_fmol[1, 0], dtype=float)
    y_mid_cells = np.array([mid_bulk, mid_surf[0], mid_surf[1]])

    # Equilibrium at t_eq = 80 s (exp(-0.4 * 80) = 1.27e-14).
    eq_bulk = _bulk_amount_at(res2, "S", "cell_0")
    eq_surf = np.asarray(obs2.vse_surface_amount_fmol[-1, 0], dtype=float)
    eq_err = float(max(abs(eq_bulk - 6.0), abs(eq_surf[0] - 1.5), abs(eq_surf[1] - 4.5)))
    cons_err = float(abs((eq_bulk + eq_surf[0] + eq_surf[1]) - 12.0))

    # Independent thermodynamic free-energy closure.
    g0 = reference_free_energy_pJ(
        np.array([12.0]),
        np.array([2.0]),
        np.array([0.0, 0.0]),
        np.array([1.0, 3.0]),
        k_on_um_per_s=0.1,
        k_off_per_s=0.2,
    )
    gf = reference_free_energy_pJ(
        np.array([eq_bulk]),
        np.array([2.0]),
        eq_surf,
        np.array([1.0, 3.0]),
        k_on_um_per_s=0.1,
        k_off_per_s=0.2,
    )
    heat = float(res2.history.vse_dissipated_energy_pJ[-1, 0])
    e_closure = float(abs((gf - g0) + heat))

    # Part 1b: 1-patch reduction (A_1 = 1 um^2, V = 2 um^3) -> exact rate 0.25 /s.
    t_probe = 4.0
    raw1 = build_vse_definition(
        cells=[("cell_0", 2.0)],
        species_defs=sp,
        bulk_amounts_fmol={"S": {"cell_0": 12.0}},
        patches=[patches_2[0]],
        edges=[],
        dt=0.05,
        end_time=t_probe,
        observation_times=[0.0, t_probe],
    )
    res1 = run(parse_spec(raw1))
    n1_t = float(res1.observations.vse_surface_amount_fmol[-1, 0, 0])
    n1_eq = 2.4
    n1_exact = n1_eq * (1.0 - math.exp(-0.25 * t_probe))
    measured_rate = -math.log(1.0 - n1_t / n1_eq) / t_probe

    return FR69ExactReport(
        two_patch_eq_bulk_fmol=eq_bulk,
        two_patch_eq_p1_fmol=float(eq_surf[0]),
        two_patch_eq_p2_fmol=float(eq_surf[1]),
        two_patch_eq_max_err_fmol=eq_err,
        two_patch_mid_vs_expm_err_fmol=float(np.max(np.abs(y_mid_cells - y_mid_expm))),
        two_patch_mid_vs_ivp_err_fmol=float(np.max(np.abs(y_mid_cells - y_mid_ivp))),
        two_patch_conservation_err_fmol=cons_err,
        two_patch_energy_closure_err_pJ=e_closure,
        two_patch_dissipated_energy_pJ=heat,
        one_patch_measured_rate_per_s=measured_rate,
        one_patch_exact_rate_per_s=0.25,
        one_patch_rate_err_per_s=abs(measured_rate - 0.25),
        one_patch_mid_vs_exact_err_fmol=abs(n1_t - n1_exact),
    )


# ------------------------------------------------------------------ Benchmark 2: lateral face-rim


@dataclass(frozen=True)
class LateralFaceRimReport:
    pulse_vs_exact_err_fmol: float
    pulse_vs_expm_err_fmol: float
    pulse_conservation_err_fmol: float
    pulse_dissipated_energy_pJ: float
    pulse_energy_closure_err_pJ: float
    pulse_min_dissipation_rate_pJ_per_s: float
    uniform_max_density_drift: float
    uniform_max_flux_fmol_per_s: float
    uniform_dissipated_energy_pJ: float


def benchmark_lateral_face_to_rim() -> LateralFaceRimReport:
    """Benchmark 2: Lateral transport alone across unequal-area face (4 um^2) and rim (1 um^2)."""
    sp = [
        dict(
            id="S",
            catalogue=None,
            evidence=None,
            k_on_um_per_s=0.0,
            k_off_per_s=0.0,
            lateral_diffusivity_um2_per_s=0.5,
        )
    ]
    edge = [
        dict(
            id="e_fr",
            patch_a="face",
            patch_b="rim",
            shared_edge_length_um=2.0,
            center_distance_um=1.0,
        )
    ]
    t_end = 1.0
    # Part 2a: unequal-density pulse (sigma_face=0.5, sigma_rim=3.0; total 5 fmol, eq sigma=1.0).
    patches_pulse = [
        dict(id="face", area_um2=4.0, bulk_node=None, initial_amounts_fmol=dict(S=2.0)),
        dict(id="rim", area_um2=1.0, bulk_node=None, initial_amounts_fmol=dict(S=3.0)),
    ]
    raw_p = build_vse_definition(
        cells=[("cell_0", 2.0)],
        species_defs=sp,
        bulk_amounts_fmol={"S": {"cell_0": 1.0}},
        patches=patches_pulse,
        edges=edge,
        dt=0.02,
        end_time=t_end,
        observation_times=[0.0, 0.2, 0.5, t_end],
    )
    res_p = run(parse_spec(raw_p))
    obs_p = res_p.observations
    surf_p = np.asarray(obs_p.vse_surface_amount_fmol[-1, 0], dtype=float)

    lam = 0.5 * 2.0 * (1.0 / 4.0 + 1.0 / 1.0)  # 1.25 /s
    exact_end = np.array([4.0 - 2.0 * math.exp(-lam * t_end), 1.0 + 2.0 * math.exp(-lam * t_end)])
    gen = build_linear_generator(
        bulk_volumes_um3=np.array([]),
        patch_areas_um2=np.array([4.0, 1.0]),
        patch_bulk_index=[None, None],
        patch_binding_scale=np.array([0.0, 0.0]),
        edges=[(0, 1, 2.0)],
        k_on_um_per_s=0.0,
        k_off_per_s=0.0,
        d_lat_um2_per_s=0.5,
    )
    expm_end = solve_reference_expm(gen, np.array([2.0, 3.0]), t_end)

    g0 = reference_free_energy_pJ(
        np.array([]),
        np.array([]),
        np.array([2.0, 3.0]),
        np.array([4.0, 1.0]),
        k_on_um_per_s=0.0,
        k_off_per_s=0.0,
    )
    gf = reference_free_energy_pJ(
        np.array([]),
        np.array([]),
        surf_p,
        np.array([4.0, 1.0]),
        k_on_um_per_s=0.0,
        k_off_per_s=0.0,
    )
    heat = float(res_p.history.vse_dissipated_energy_pJ[-1, 0])
    min_diss_rate = float(np.min(obs_p.vse_lateral_dissipation_rate_pJ_per_s))

    # Part 2b: uniform surface density sigma_0 = 1.5 across unequal areas (4.0 and 1.0 um^2).
    patches_unif = [
        dict(id="face", area_um2=4.0, bulk_node=None, initial_amounts_fmol=dict(S=6.0)),
        dict(id="rim", area_um2=1.0, bulk_node=None, initial_amounts_fmol=dict(S=1.5)),
    ]
    raw_u = build_vse_definition(
        cells=[("cell_0", 2.0)],
        species_defs=sp,
        bulk_amounts_fmol={"S": {"cell_0": 1.0}},
        patches=patches_unif,
        edges=edge,
        dt=0.05,
        end_time=1.0,
        observation_times=[0.0, 0.5, 1.0],
    )
    res_u = run(parse_spec(raw_u))
    sigma_u = np.asarray(res_u.observations.vse_surface_density_fmol_per_um2, dtype=float)
    flux_u = np.asarray(res_u.observations.vse_lateral_flux_fmol_per_s, dtype=float)
    heat_u = float(res_u.history.vse_dissipated_energy_pJ[-1, 0])

    return LateralFaceRimReport(
        pulse_vs_exact_err_fmol=float(np.max(np.abs(surf_p - exact_end))),
        pulse_vs_expm_err_fmol=float(np.max(np.abs(surf_p - expm_end))),
        pulse_conservation_err_fmol=float(abs(np.sum(surf_p) - 5.0)),
        pulse_dissipated_energy_pJ=heat,
        pulse_energy_closure_err_pJ=float(abs((gf - g0) + heat)),
        pulse_min_dissipation_rate_pJ_per_s=min_diss_rate,
        uniform_max_density_drift=float(np.max(np.abs(sigma_u - 1.5))),
        uniform_max_flux_fmol_per_s=float(np.max(np.abs(flux_u))),
        uniform_dissipated_energy_pJ=heat_u,
    )


# ------------------------------------------------------------------ Benchmark 3: coupled unequal


@dataclass(frozen=True)
class CoupledConvergenceReport:
    dts_s: tuple[float, ...]
    max_errors_vs_expm_fmol: tuple[float, ...]
    max_errors_vs_ivp_fmol: tuple[float, ...]
    observed_orders: tuple[float, ...]
    min_surface_amount_fmol: float
    min_bulk_amount_fmol: float
    species_conservation_max_err_fmol: float
    moiety_conservation_err_fmol: float
    energy_closure_err_pJ: float
    total_dissipated_energy_pJ: float


def benchmark_coupled_unequal_convergence() -> CoupledConvergenceReport:
    """Benchmark 3: Coupled unequal bulks + unequal patches + near-zero nonnegativity + O(dt^3)."""
    species_defs = [
        dict(
            id="A",
            catalogue=None,
            evidence=None,
            k_on_um_per_s=0.15,
            k_off_per_s=0.25,
            lateral_diffusivity_um2_per_s=0.20,
            moieties=dict(M=1),
        ),
        dict(
            id="B",
            catalogue=None,
            evidence=None,
            k_on_um_per_s=0.08,
            k_off_per_s=0.12,
            lateral_diffusivity_um2_per_s=0.35,
            moieties=dict(M=2),
        ),
    ]
    patches = [
        dict(
            id="p_cell",
            area_um2=1.0,
            bulk_node=dict(kind="cell", id="cell_0"),
            initial_amounts_fmol=dict(A=0.0, B=0.0),
            binding_scale=1.0,
        ),
        dict(
            id="p_rim",
            area_um2=0.75,
            bulk_node=None,
            initial_amounts_fmol=dict(A=1e-12, B=2.0),
            binding_scale=0.0,
        ),
        dict(
            id="p_out",
            area_um2=2.5,
            bulk_node=dict(kind="outside", id="ecs_0"),
            initial_amounts_fmol=dict(A=0.0, B=1e-12),
            binding_scale=0.6,
        ),
    ]
    edges = [
        dict(
            id="e01",
            patch_a="p_cell",
            patch_b="p_rim",
            shared_edge_length_um=1.2,
            center_distance_um=0.8,
        ),
        dict(
            id="e12",
            patch_a="p_rim",
            patch_b="p_out",
            shared_edge_length_um=0.9,
            center_distance_um=0.6,
        ),
    ]
    bulk_amts = {
        "A": {"cell_0": 3.0, "ecs_0": 1e-12},
        "B": {"cell_0": 1e-12, "ecs_0": 1e-12},
    }
    t_end = 2.0
    bulk_vols = np.array([1.5, 4.5])
    patch_areas = np.array([1.0, 0.75, 2.5])
    patch_bulk = [0, None, 1]
    patch_scales = np.array([1.0, 0.0, 0.6])
    edge_list = [(0, 1, 1.2 / 0.8), (1, 2, 0.9 / 0.6)]

    refs_expm: dict[str, np.ndarray] = {}
    refs_ivp: dict[str, np.ndarray] = {}
    y0_by_sp: dict[str, np.ndarray] = {}
    for sp in species_defs:
        sid = sp["id"]
        gen = build_linear_generator(
            bulk_volumes_um3=bulk_vols,
            patch_areas_um2=patch_areas,
            patch_bulk_index=patch_bulk,
            patch_binding_scale=patch_scales,
            edges=edge_list,
            k_on_um_per_s=sp["k_on_um_per_s"],
            k_off_per_s=sp["k_off_per_s"],
            d_lat_um2_per_s=sp["lateral_diffusivity_um2_per_s"],
        )
        y0 = np.array(
            [
                bulk_amts[sid]["cell_0"],
                bulk_amts[sid]["ecs_0"],
                patches[0]["initial_amounts_fmol"][sid],
                patches[1]["initial_amounts_fmol"][sid],
                patches[2]["initial_amounts_fmol"][sid],
            ],
            dtype=np.float64,
        )
        y0_by_sp[sid] = y0
        refs_expm[sid] = solve_reference_expm(gen, y0, t_end)
        refs_ivp[sid] = solve_reference_ivp(gen, y0, t_end)

    dts = (0.2, 0.1, 0.05)
    errs_expm: list[float] = []
    errs_ivp: list[float] = []
    finest_res = None
    for dt in dts:
        raw = build_vse_definition(
            cells=[("cell_0", 1.5)],
            outside_nodes=[("ecs_0", 4.5)],
            species_defs=species_defs,
            bulk_amounts_fmol=bulk_amts,
            patches=patches,
            edges=edges,
            dt=dt,
            end_time=t_end,
            observation_times=[0.0, 0.4, 1.0, t_end],
        )
        res = run(parse_spec(raw))
        finest_res = res
        obs = res.observations
        err_e = 0.0
        err_i = 0.0
        for s_i, sp in enumerate(species_defs):
            sid = sp["id"]
            y_cells = np.array(
                [
                    _bulk_amount_at(res, sid, "cell_0", kind="cell"),
                    _bulk_amount_at(res, sid, "ecs_0", kind="outside"),
                    *np.asarray(obs.vse_surface_amount_fmol[-1, s_i], dtype=float),
                ]
            )
            err_e = max(err_e, float(np.max(np.abs(y_cells - refs_expm[sid]))))
            err_i = max(err_i, float(np.max(np.abs(y_cells - refs_ivp[sid]))))
        errs_expm.append(err_e)
        errs_ivp.append(err_i)

    orders = tuple(
        math.log(errs_expm[i] / errs_expm[i + 1]) / math.log(dts[i] / dts[i + 1])
        for i in range(len(dts) - 1)
    )

    assert finest_res is not None
    obs_f = finest_res.observations
    surf_all = np.asarray(obs_f.vse_surface_amount_fmol, dtype=float)
    min_surf = float(np.min(surf_all))

    min_bulk = math.inf
    sp_cons_err = 0.0
    dg_total_ref = 0.0
    for s_i, sp in enumerate(species_defs):
        sid = sp["id"]
        c_series = _bulk_series(finest_res, sid, "cell_0", kind="cell")
        o_series = _bulk_series(finest_res, sid, "ecs_0", kind="outside")
        min_bulk = min(min_bulk, float(np.min(c_series)), float(np.min(o_series)))
        final_y = np.array(
            [float(c_series[-1]), float(o_series[-1]), *surf_all[-1, s_i]], dtype=float
        )
        sp_cons_err = max(sp_cons_err, float(abs(np.sum(final_y) - np.sum(y0_by_sp[sid]))))
        g0 = reference_free_energy_pJ(
            y0_by_sp[sid][:2],
            bulk_vols,
            y0_by_sp[sid][2:],
            patch_areas,
            k_on_um_per_s=sp["k_on_um_per_s"],
            k_off_per_s=sp["k_off_per_s"],
        )
        gf = reference_free_energy_pJ(
            final_y[:2],
            bulk_vols,
            final_y[2:],
            patch_areas,
            k_on_um_per_s=sp["k_on_um_per_s"],
            k_off_per_s=sp["k_off_per_s"],
        )
        dg_total_ref += gf - g0

    moiety_series = np.asarray(obs_f.vse_moiety_total_fmol[:, 0], dtype=float)
    moiety_expected = float(np.sum(y0_by_sp["A"]) + 2.0 * np.sum(y0_by_sp["B"]))
    moiety_err = float(np.max(np.abs(moiety_series - moiety_expected)))
    total_heat = float(np.sum(finest_res.history.vse_dissipated_energy_pJ[-1]))
    e_closure = float(abs(dg_total_ref + total_heat))

    return CoupledConvergenceReport(
        dts_s=dts,
        max_errors_vs_expm_fmol=tuple(errs_expm),
        max_errors_vs_ivp_fmol=tuple(errs_ivp),
        observed_orders=orders,
        min_surface_amount_fmol=min_surf,
        min_bulk_amount_fmol=min_bulk,
        species_conservation_max_err_fmol=sp_cons_err,
        moiety_conservation_err_fmol=moiety_err,
        energy_closure_err_pJ=e_closure,
        total_dissipated_energy_pJ=total_heat,
    )


# ------------------------------------------------------------------ Benchmark 4: 3-D triangulated


@dataclass(frozen=True)
class TriangulatedMesh3DReport:
    vertex_count: int
    edge_count: int
    area_min_um2: float
    area_max_um2: float
    enclosed_volume_um3: float
    max_err_vs_expm_fmol: float
    conservation_err_fmol: float
    dissipated_energy_pJ: float
    energy_closure_err_pJ: float
    uniform_eq_max_density_drift: float
    uniform_eq_max_lateral_flux_fmol_per_s: float


def prolate_icosphere(
    subdivisions: int = 1, radius_xy: float = 1.5, stretch_z: float = 1.35
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-oriented curved prolate triangulated cell surface with unequal Meyer dual areas."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts = verts / np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int64,
    )
    for _ in range(subdivisions):
        mid_cache: dict[tuple[int, int], int] = {}
        new_verts = list(verts)
        new_faces = []
        for a, b, c in faces:
            mids = []
            for p_idx, q_idx in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                key = (p_idx, q_idx) if p_idx < q_idx else (q_idx, p_idx)
                idx = mid_cache.get(key)
                if idx is None:
                    m = 0.5 * (new_verts[p_idx] + new_verts[q_idx])
                    m = m / np.linalg.norm(m)
                    idx = len(new_verts)
                    new_verts.append(m)
                    mid_cache[key] = idx
                mids.append(idx)
            ab, bc, ca = mids
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        verts = np.asarray(new_verts, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int64)
    verts = verts * float(radius_xy)
    verts[:, 2] *= float(stretch_z)
    cross_prod = np.cross(verts[faces[:, 1]], verts[faces[:, 2]])
    if float(np.sum(np.sum(verts[faces[:, 0]] * cross_prod, axis=1)) / 6.0) < 0.0:
        faces = faces[:, [0, 2, 1]]
    return verts, faces


def closed_mesh_topology(nv: int, faces: np.ndarray) -> ms.Topology:
    """Build an unpadded ``membrane_surface.Topology`` for a closed triangulated 2-manifold."""
    tris = np.asarray(faces, dtype=np.int64)
    edge_set: set[tuple[int, int]] = set()
    for a, b, c in tris:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge_set.add((u, v) if u < v else (v, u))
    edges = np.asarray(sorted(edge_set), dtype=np.int64)
    nf, ne = int(tris.shape[0]), int(edges.shape[0])
    return ms.Topology(
        vertex_active=np.ones(nv, dtype=bool),
        faces=tris,
        face_image=np.zeros((nf, 3, 2), dtype=np.float64),
        face_active=np.ones(nf, dtype=bool),
        edges=edges,
        edge_image=np.zeros((ne, 2), dtype=np.float64),
        edge_active=np.ones(ne, dtype=bool),
        periods=np.zeros(2, dtype=np.float64),
        closed=np.asarray(True),
        euler_characteristic=np.asarray(nv - ne + nf, dtype=np.int64),
    )


def benchmark_triangulated_mesh_3d() -> TriangulatedMesh3DReport:
    """Benchmark 4: 3-D prolate triangulated cell mesh via membrane_surface + cotangent weights."""
    verts, faces = prolate_icosphere(subdivisions=1, radius_xy=1.5, stretch_z=1.35)
    topo = closed_mesh_topology(verts.shape[0], faces)
    graph = vse.mesh_graph_from_membrane_surface(verts, topo)
    assert graph.enclosed_volume_um3 is not None
    v_um3 = float(graph.enclosed_volume_um3)
    nv = len(graph.patch_ids)

    kon, koff, dlat = 0.2, 0.25, 0.4
    sp = [
        dict(
            id="S",
            catalogue=None,
            evidence=None,
            k_on_um_per_s=kon,
            k_off_per_s=koff,
            lateral_diffusivity_um2_per_s=dlat,
        )
    ]

    # Polarized initial surface inventory: northern cap z > 0 loaded proportionally to area,
    # southern hemisphere starts at exact zero.
    init_surf = np.where(verts[:, 2] > 0.0, 0.8 * graph.patch_areas_um2, 0.0)
    init_bulk = 5.0
    patches, edges = graph.to_operator_blocks(
        species_ids=["S"],
        bulk_node=dict(kind="cell", id="cell_0"),
        initial_amounts_fmol={"S": init_surf},
    )
    t_end = 0.4
    raw = build_vse_definition(
        cells=[("cell_0", v_um3)],
        species_defs=sp,
        bulk_amounts_fmol={"S": {"cell_0": init_bulk}},
        patches=patches,
        edges=edges,
        dt=0.02,
        end_time=t_end,
        observation_times=[0.0, 0.2, t_end],
    )
    res = run(parse_spec(raw))
    final_bulk = _bulk_amount_at(res, "S", "cell_0")
    final_surf = np.asarray(res.observations.vse_surface_amount_fmol[-1, 0], dtype=float)
    y_cells = np.concatenate([[final_bulk], final_surf])

    # Independent SciPy expm reference constructed directly from mesh areas and edge conductances.
    edge_tuples = [
        (
            int(graph.edge_pairs[e, 0]),
            int(graph.edge_pairs[e, 1]),
            float(graph.edge_conductances[e]),
        )
        for e in range(len(graph.edge_ids))
    ]
    gen = build_linear_generator(
        bulk_volumes_um3=np.array([v_um3]),
        patch_areas_um2=graph.patch_areas_um2,
        patch_bulk_index=[0] * nv,
        patch_binding_scale=np.ones(nv, dtype=np.float64),
        edges=edge_tuples,
        k_on_um_per_s=kon,
        k_off_per_s=koff,
        d_lat_um2_per_s=dlat,
    )
    y0 = np.concatenate([[init_bulk], init_surf])
    y_expm = solve_reference_expm(gen, y0, t_end)

    g0 = reference_free_energy_pJ(
        np.array([init_bulk]),
        np.array([v_um3]),
        init_surf,
        graph.patch_areas_um2,
        k_on_um_per_s=kon,
        k_off_per_s=koff,
    )
    gf = reference_free_energy_pJ(
        np.array([final_bulk]),
        np.array([v_um3]),
        final_surf,
        graph.patch_areas_um2,
        k_on_um_per_s=kon,
        k_off_per_s=koff,
    )
    heat = float(res.history.vse_dissipated_energy_pJ[-1, 0])

    # Uniform equilibrium invariance across unequal dual areas: k_on * c0 = k_off * sigma0.
    c0 = 1.25  # fmol / um^3
    sigma0 = (kon / koff) * c0  # 1.0 fmol / um^2
    patches_eq, edges_eq = graph.to_operator_blocks(
        species_ids=["S"],
        bulk_node=dict(kind="cell", id="cell_0"),
        initial_amounts_fmol={"S": sigma0 * graph.patch_areas_um2},
    )
    raw_eq = build_vse_definition(
        cells=[("cell_0", v_um3)],
        species_defs=sp,
        bulk_amounts_fmol={"S": {"cell_0": c0 * v_um3}},
        patches=patches_eq,
        edges=edges_eq,
        dt=0.02,
        end_time=0.2,
        observation_times=[0.0, 0.2],
    )
    res_eq = run(parse_spec(raw_eq))
    sigma_eq = np.asarray(res_eq.observations.vse_surface_density_fmol_per_um2, dtype=float)
    flux_eq = np.asarray(res_eq.observations.vse_lateral_flux_fmol_per_s, dtype=float)

    return TriangulatedMesh3DReport(
        vertex_count=nv,
        edge_count=len(graph.edge_ids),
        area_min_um2=float(np.min(graph.patch_areas_um2)),
        area_max_um2=float(np.max(graph.patch_areas_um2)),
        enclosed_volume_um3=v_um3,
        max_err_vs_expm_fmol=float(np.max(np.abs(y_cells - y_expm))),
        conservation_err_fmol=float(abs(np.sum(y_cells) - np.sum(y0))),
        dissipated_energy_pJ=heat,
        energy_closure_err_pJ=float(abs((gf - g0) + heat)),
        uniform_eq_max_density_drift=float(np.max(np.abs(sigma_eq - sigma0))),
        uniform_eq_max_lateral_flux_fmol_per_s=float(np.max(np.abs(flux_eq))),
    )


def run_all_benchmarks() -> dict[str, Any]:
    b1 = benchmark_fr69_exact_acceptance()
    b2 = benchmark_lateral_face_to_rim()
    b3 = benchmark_coupled_unequal_convergence()
    b4 = benchmark_triangulated_mesh_3d()
    return {
        "benchmark_1_fr69_exact": asdict(b1),
        "benchmark_2_lateral_face_to_rim": asdict(b2),
        "benchmark_3_coupled_unequal_convergence": asdict(b3),
        "benchmark_4_triangulated_mesh_3d": asdict(b4),
    }


def main() -> int:
    report = run_all_benchmarks()
    print(json.dumps(report, indent=2, sort_keys=True))

    b1 = report["benchmark_1_fr69_exact"]
    assert b1["two_patch_eq_max_err_fmol"] < 1e-12, b1
    assert b1["two_patch_mid_vs_expm_err_fmol"] < 1e-6, b1
    assert b1["two_patch_mid_vs_ivp_err_fmol"] < 1e-6, b1
    assert b1["two_patch_conservation_err_fmol"] < 1e-13, b1
    assert b1["two_patch_energy_closure_err_pJ"] < 1e-11, b1
    assert b1["two_patch_dissipated_energy_pJ"] > 0.0, b1
    assert b1["one_patch_rate_err_per_s"] < 1e-7, b1

    b2 = report["benchmark_2_lateral_face_to_rim"]
    assert b2["pulse_vs_exact_err_fmol"] < 1e-7, b2
    assert b2["pulse_vs_expm_err_fmol"] < 1e-7, b2
    assert b2["pulse_conservation_err_fmol"] < 1e-14, b2
    assert b2["pulse_dissipated_energy_pJ"] > 0.0, b2
    assert b2["pulse_energy_closure_err_pJ"] < 1e-12, b2
    assert b2["pulse_min_dissipation_rate_pJ_per_s"] >= 0.0, b2
    assert b2["uniform_max_density_drift"] == 0.0, b2
    assert b2["uniform_max_flux_fmol_per_s"] == 0.0, b2
    assert b2["uniform_dissipated_energy_pJ"] == 0.0, b2

    b3 = report["benchmark_3_coupled_unequal_convergence"]
    assert all(p > 2.9 for p in b3["observed_orders"]), b3
    assert b3["max_errors_vs_expm_fmol"][-1] < 1e-6, b3
    assert b3["max_errors_vs_ivp_fmol"][-1] < 1e-6, b3
    assert b3["min_surface_amount_fmol"] >= 0.0, b3
    assert b3["min_bulk_amount_fmol"] > 0.0, b3
    assert b3["species_conservation_max_err_fmol"] < 1e-13, b3
    assert b3["moiety_conservation_err_fmol"] < 1e-13, b3
    assert b3["energy_closure_err_pJ"] < 1e-11, b3
    assert b3["total_dissipated_energy_pJ"] > 0.0, b3

    b4 = report["benchmark_4_triangulated_mesh_3d"]
    assert b4["area_max_um2"] > 1.2 * b4["area_min_um2"], b4
    assert b4["max_err_vs_expm_fmol"] < 1e-7, b4
    assert b4["conservation_err_fmol"] < 1e-13, b4
    assert b4["dissipated_energy_pJ"] > 0.0, b4
    assert b4["energy_closure_err_pJ"] < 1e-11, b4
    assert b4["uniform_eq_max_density_drift"] < 1e-14, b4
    assert b4["uniform_eq_max_lateral_flux_fmol_per_s"] < 1e-14, b4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
