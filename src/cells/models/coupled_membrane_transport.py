"""cells.model.coupled_membrane_transport@1: coupled moving 3-D membrane + volume-surface exchange.

Design note: docs/COUPLED_MEMBRANE_TRANSPORT_M2_DESIGN.md.

Couples overdamped 3-D Helfrich triangulated membrane mechanics (fixed-topology closed orientable
manifolds or periodic rectangular planar sheets) with conservative neutral-solute bulk-surface
binding/unbinding and Delaunay cotangent lateral surface diffusion under a single exact total
variational free energy in unified physical units (um, s, fmol, pJ, K):

    F(x, n; theta) = E_mech(x; theta) + G_chem(n, x),

where E_mech is discrete Helfrich bending + Gaussian + area + volume/pressure energy and G_chem
is ideal bulk + Henry-surface chemical free energy (mu0_surf / RT = ln(k_off / k_on) when binding
is active). Vertex forces F_v = -grad_{x_v} F(x, n; theta) include exact 3-D van 't Hoff osmotic
pressure Pi_bulk = RT (sum_s n_{s,b}) / V(x) (closed manifolds) and exact 2-D ideal surface
pressure pi_w = RT (sum_s n_{s,w}) / A_w(x), preserving exact translation invariance
(sum_v F_v = 0, sum_v eta_v x_v = const).

Time stepping uses symmetric Strang splitting:
    transport(dt/2, fixed x) -> mechanics(dt, fixed n_mid) -> transport(dt/2, fixed x_next),
with SSPRK(3,3) (SSP guard h * L_max(x) <= 0.5, exact passive heat dH_chem = -dG_chem >= 0,
Knuth TwoSum material & moiety conservation) for transport and RK4 or Euler (Loewner coupled
stiffness bound dt * rho_coupled <= B_solver, Delaunay w_e >= 0, NORMAL_CONDITION_FLOOR = 1e-8)
for mechanics. Every accepted row and checkpoint closes:

    F(x_k, n_k; theta_k) + sum_v D_mech,v + sum_s H_chem,s - W_ctrl = F(x_0, n_0; theta_0)

within the mechanical discretization allowance plus floating-point rounding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.coupled_membrane_spec import (
    MODEL_ID,
    control_values,
    extract_edges_with_opposites,
    held_parameters,
    moiety_table,
)
from cells.definitions.specs import ConfigError
from cells.execution.errors import NumericalError
from cells.laws.mechanics import coupled_membrane_surface as cms
from cells.laws.mechanics import membrane_surface as ms

OBSERVER_ID = "coupled_membrane_transport_rows@1"
OBSERVATION_SAMPLING = "accepted_rows_only"
STEP_BOUNDS = {1: 1.0, 4: 2.0}
TABLEAUX = {"euler": (1.0,), "rk4": (1 / 6, 1 / 3, 1 / 3, 1 / 6)}
ENERGY_ROUNDING = 64.0
STEP_ROUNDING = 2.5
EPS = float(np.finfo(np.float64).eps)

STATE_AXES = {
    "position": ["vertex_slot", "xyz"],
    "dissipated_mech": ["vertex_slot"],
    "bulk_increment": ["species"],
    "surface_increment": ["species", "vertex_slot"],
    "binding_net": ["species", "vertex_slot"],
    "lateral_net": ["species", "edge_slot"],
    "dissipated_chem": ["species"],
    "chem_energy_magnitude": ["species"],
    "bending_modulus": ["vertex_slot"],
    "gaussian_modulus": ["vertex_slot"],
    "spontaneous_curvature": ["vertex_slot"],
    "area_modulus": ["scalar"],
    "preferred_area": ["scalar"],
    "volume_modulus": ["scalar"],
    "preferred_volume": ["scalar"],
    "pressure_difference": ["scalar"],
    "control_work": ["scalar"],
    "energy_allowance": ["scalar"],
}


class CoupledMembraneState(NamedTuple):
    position: object  # [V, 3] um
    dissipated_mech: object  # [V] pJ
    bulk_increment: object  # [S] fmol
    surface_increment: object  # [S, V] fmol
    binding_net: object  # [S, V] fmol
    lateral_net: object  # [S, E] fmol
    dissipated_chem: object  # [S] pJ
    chem_energy_magnitude: object  # [S] pJ
    bending_modulus: object  # [V] pJ
    gaussian_modulus: object  # [V] pJ
    spontaneous_curvature: object  # [V] 1/um
    area_modulus: object  # [1] pJ/um^2
    preferred_area: object  # [1] um^2
    volume_modulus: object  # [1] pJ/um^3
    preferred_volume: object  # [1] um^3
    pressure_difference: object  # [1] pJ/um^3
    control_work: object  # [1] pJ
    energy_allowance: object  # [1] pJ


class CoupledMembraneLayout(NamedTuple):
    active: object  # [F] bool face mask (the runner's `active`)
    ids: object  # [F] int64
    vertex_active: object  # [V] bool
    vertex_ids: object  # [V] int64
    friction: object  # [V] float64 pJ*s/um^2
    binding_scale: object  # [V] float64
    faces: object  # [F, 3] int64
    face_image: object  # [F, 3, 2] float64
    edge_active: object  # [E] bool
    edge_ids: object  # [E] int64
    edges: object  # [E, 2] int64
    edge_image: object  # [E, 2] float64
    edge_opp_face: object  # [E, 2] int64
    edge_opp_corner: object  # [E, 2] int64
    periods: object  # [2] float64
    closed: object  # [1] bool
    has_bulk: object  # [1] bool
    fixed_bulk_volume: object  # [1] float64
    euler_characteristic: object  # [1] int64
    length_floor: object  # [1] float64
    angle_floor: object  # [1] float64
    temperature_K: object  # [1] float64
    species_kon: object  # [S] float64
    species_koff: object  # [S] float64
    species_dlat: object  # [S] float64
    species_mu0_rt: object  # [S] float64
    initial_bulk_amount: object  # [S] float64
    initial_surface_amount: object  # [S, V] float64
    moiety_matrix: object  # [S, M] float64


class Control(NamedTuple):
    bending_modulus: object
    gaussian_modulus: object
    spontaneous_curvature: object
    area_modulus: object
    preferred_area: object
    volume_modulus: object
    preferred_volume: object
    pressure_difference: object


class Parameters(NamedTuple):
    topology: cms.CoupledTopology
    species: cms.SpeciesParameters
    initial_bulk_amount: object
    initial_surface_amount: object
    length_floor: object
    angle_floor: object
    friction: object
    rt: object  # scalar float64 RT in pJ/fmol
    stage_factors: object  # shape (4,) float64
    stage_weights: object  # shape (4,) float64
    stage_count: object  # scalar int64 (1 Euler, 4 RK4)
    step_bound: object  # scalar float64 (1.0 Euler, 2.0 RK4)


STATE_TYPE = CoupledMembraneState
LAYOUT_TYPE = CoupledMembraneLayout


def _refuse_attached(spec):
    for attr, label in (
        ("energy_check", "execution.energy_check (X2)"),
        ("projective", "execution.projective"),
        ("fine_windows", "execution.fine_windows"),
    ):
        if getattr(spec, attr, None) is not None:
            raise ConfigError(f"{MODEL_ID}: {label} is refused in version 1")


def initial_values(spec):
    _refuse_attached(spec)
    m, x = spec.model, spec.execution
    V, F, E = x.vertex_capacity, x.capacity, x.edge_capacity
    S = len(m.species)
    slot = {v.id: i for i, v in enumerate(m.vertices)}
    nv, nf = len(m.vertices), len(m.faces)
    extracted, opposites, chi = extract_edges_with_opposites(m)
    ne = len(extracted)

    position = np.zeros((V, 3), dtype=np.float64)
    position[:nv] = [v.position for v in m.vertices]
    friction = np.ones(V, dtype=np.float64)
    friction[:nv] = [v.friction for v in m.vertices]
    binding_scale = np.zeros(V, dtype=np.float64)
    binding_scale[:nv] = [v.binding_scale for v in m.vertices]

    faces = np.zeros((F, 3), dtype=np.int64)
    face_image = np.zeros((F, 3, 2), dtype=np.float64)
    for i, f in enumerate(m.faces):
        faces[i] = [slot[vid] for vid in f.vertices]
        face_image[i] = f.image

    edges = np.zeros((E, 2), dtype=np.int64)
    edge_image = np.zeros((E, 2), dtype=np.float64)
    edge_opp_face = np.zeros((E, 2), dtype=np.int64)
    edge_opp_corner = np.zeros((E, 2), dtype=np.int64)
    for i, ((a, b, img), ((f0, c0), (f1, c1))) in enumerate(
        zip(extracted, opposites, strict=True)
    ):
        edges[i] = (a, b)
        edge_image[i] = img
        edge_opp_face[i] = (f0, f1)
        edge_opp_corner[i] = (c0, c1)

    kon = np.asarray([s.k_on_um_per_s for s in m.species], dtype=np.float64)
    koff = np.asarray([s.k_off_per_s for s in m.species], dtype=np.float64)
    dlat = np.asarray([s.lateral_diffusivity_um2_per_s for s in m.species], dtype=np.float64)
    mu0_rt = np.asarray(
        [
            (math.log(s.k_off_per_s) - math.log(s.k_on_um_per_s)) if s.k_on_um_per_s > 0.0 else 0.0
            for s in m.species
        ],
        dtype=np.float64,
    )
    sp_slot = {s.id: i for i, s in enumerate(m.species)}
    init_bulk = np.asarray([s.initial_bulk_amount_fmol for s in m.species], dtype=np.float64)
    init_surf = np.zeros((S, V), dtype=np.float64)
    for v_i, v in enumerate(m.vertices):
        for sid, amt in v.initial_surface_amounts_fmol:
            init_surf[sp_slot[sid], v_i] = amt
    _, moi_mat = moiety_table(m)

    held = held_parameters(spec, spec.experiment.changes[0])
    state = CoupledMembraneState(
        position=position,
        dissipated_mech=np.zeros(V, dtype=np.float64),
        bulk_increment=np.zeros(S, dtype=np.float64),
        surface_increment=np.zeros((S, V), dtype=np.float64),
        binding_net=np.zeros((S, V), dtype=np.float64),
        lateral_net=np.zeros((S, E), dtype=np.float64),
        dissipated_chem=np.zeros(S, dtype=np.float64),
        chem_energy_magnitude=np.zeros(S, dtype=np.float64),
        bending_modulus=held["bending_modulus"],
        gaussian_modulus=held["gaussian_modulus"],
        spontaneous_curvature=held["spontaneous_curvature"],
        area_modulus=held["area_modulus"],
        preferred_area=held["preferred_area"],
        volume_modulus=held["volume_modulus"],
        preferred_volume=held["preferred_volume"],
        pressure_difference=held["pressure_difference"],
        control_work=np.zeros(1, dtype=np.float64),
        energy_allowance=np.zeros(1, dtype=np.float64),
    )

    is_closed = m.boundary_mode == "closed"
    has_bulk = is_closed or (m.bulk_volume_um3 is not None)
    periods = np.array(m.periods if m.periods is not None else (0.0, 0.0), dtype=np.float64)
    layout = CoupledMembraneLayout(
        active=np.arange(F) < nf,
        ids=np.where(np.arange(F) < nf, np.arange(1, F + 1), -1),
        vertex_active=np.arange(V) < nv,
        vertex_ids=np.where(np.arange(V) < nv, np.arange(1, V + 1), -1),
        friction=friction,
        binding_scale=binding_scale,
        faces=faces,
        face_image=face_image,
        edge_active=np.arange(E) < ne,
        edge_ids=np.where(np.arange(E) < ne, np.arange(1, E + 1), -1),
        edges=edges,
        edge_image=edge_image,
        edge_opp_face=edge_opp_face,
        edge_opp_corner=edge_opp_corner,
        periods=periods,
        closed=np.array([is_closed], dtype=bool),
        has_bulk=np.array([has_bulk], dtype=bool),
        fixed_bulk_volume=np.array(
            [0.0 if m.bulk_volume_um3 is None else float(m.bulk_volume_um3)], dtype=np.float64
        ),
        euler_characteristic=np.array([chi], dtype=np.int64),
        length_floor=np.array([m.length_floor], dtype=np.float64),
        angle_floor=np.array([m.angle_floor], dtype=np.float64),
        temperature_K=np.array([m.temperature_K], dtype=np.float64),
        species_kon=kon,
        species_koff=koff,
        species_dlat=dlat,
        species_mu0_rt=mu0_rt,
        initial_bulk_amount=init_bulk,
        initial_surface_amount=init_surf,
        moiety_matrix=moi_mat,
    )
    return state, layout


def coupled_topology(layout) -> cms.CoupledTopology:
    base = ms.Topology(
        vertex_active=layout.vertex_active,
        faces=layout.faces,
        face_image=layout.face_image,
        face_active=layout.active,
        edges=layout.edges,
        edge_image=layout.edge_image,
        edge_active=layout.edge_active,
        periods=layout.periods,
        closed=layout.closed[0],
        euler_characteristic=layout.euler_characteristic[0],
    )
    return cms.CoupledTopology(
        base=base,
        edge_opp_face=layout.edge_opp_face,
        edge_opp_corner=layout.edge_opp_corner,
        has_bulk=layout.has_bulk[0],
        fixed_bulk_volume=layout.fixed_bulk_volume[0],
    )


def species_parameters(layout) -> cms.SpeciesParameters:
    return cms.SpeciesParameters(
        kon=layout.species_kon,
        koff=layout.species_koff,
        dlat=layout.species_dlat,
        mu0_rt=layout.species_mu0_rt,
        binding_scale=layout.binding_scale,
        moiety_matrix=layout.moiety_matrix,
        temperature_K=layout.temperature_K[0],
    )


def parameters(spec, layout) -> Parameters:
    is_euler = spec.execution.solver == "euler"
    factors = np.array(
        [0.0, 0.0, 0.0, 0.0] if is_euler else [0.5, 0.5, 1.0, 0.0], dtype=np.float64
    )
    weights = np.array(
        [1.0, 0.0, 0.0, 0.0] if is_euler else [1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0],
        dtype=np.float64,
    )
    stages = 1 if is_euler else 4
    temp_k = layout.temperature_K[0]
    return Parameters(
        topology=coupled_topology(layout),
        species=species_parameters(layout),
        initial_bulk_amount=layout.initial_bulk_amount,
        initial_surface_amount=layout.initial_surface_amount,
        length_floor=layout.length_floor[0],
        angle_floor=layout.angle_floor[0],
        friction=layout.friction,
        rt=cms.R_PJ_PER_FMOL_K * temp_k,
        stage_factors=factors,
        stage_weights=weights,
        stage_count=np.int64(stages),
        step_bound=np.float64(STEP_BOUNDS[stages]),
    )


def mechanics(state) -> ms.Mechanics:
    return ms.Mechanics(
        bending_modulus=state.bending_modulus,
        gaussian_modulus=state.gaussian_modulus,
        spontaneous_curvature=state.spontaneous_curvature,
        area_modulus=state.area_modulus,
        preferred_area=state.preferred_area,
        volume_modulus=state.volume_modulus,
        preferred_volume=state.preferred_volume,
        pressure_difference=state.pressure_difference,
    )


def _finite_state(state):
    ok = jnp.array(True)
    for value in state:
        ok = ok & jnp.all(jnp.isfinite(value))
    return ok


def _eval_coupled_stage(pos, mech, n_bulk_total, n_surf_total, p: Parameters):
    """Single-geometry pass returning (valid, rate_coupled, edge_weights, g)."""
    g = ms.geometry(pos, p.topology.base)
    ok, weights = cms.coupled_domain_valid_from_geometry(
        g, pos, p.topology, p.length_floor, p.angle_floor
    )
    rate = cms.coupled_step_rate_bound_from_geometry(
        g, p.topology, mech, p.friction, n_bulk_total, n_surf_total, p.rt
    )
    return ok, rate, weights, g


def _pos_dissipated_rhs(pos, mech, n_bulk_total, n_surf_total, p: Parameters):
    """(dx/dt, dD_mech/dt) from a single jax.grad pass of coupled_position_potential."""
    force = cms.coupled_forces(pos, p.topology, mech, n_bulk_total, n_surf_total, p.rt)
    active = p.topology.base.vertex_active
    eta = jnp.where(active, p.friction, 1.0)
    dx = jnp.where(active[:, None], force / eta[:, None], 0.0)
    dd = jnp.where(active, jnp.sum(force * force, axis=1) / eta, 0.0)
    return dx, dd


def _apply_transport_updates(
    bulk_inc, surf_inc, bind_net, lat_net, diss_chem, chem_mag, tr: cms.TransportHalfStepResult, va
):
    new_bulk, ok_b = cms.scaled_add_masked(bulk_inc, tr.dn_bulk, tr.dn_bulk != 0.0, xp=jnp)
    new_surf, ok_s = cms.scaled_add_masked(
        surf_inc, tr.dn_surf, va[None, :] & (tr.dn_surf != 0.0), xp=jnp
    )
    new_bind, ok_bn = cms.scaled_add_masked(
        bind_net, tr.dq_bind, va[None, :] & (tr.dq_bind != 0.0), xp=jnp
    )
    new_lat, ok_ln = cms.scaled_add_masked(lat_net, tr.dq_lat, tr.dq_lat != 0.0, xp=jnp)
    moved_s = (
        (tr.dn_bulk != 0.0)
        | jnp.any(tr.dn_surf != 0.0, axis=1)
        | jnp.any(tr.dq_bind != 0.0, axis=1)
        | jnp.any(tr.dq_lat != 0.0, axis=1)
    )
    new_heat, ok_ht = cms.scaled_add_no_ovf_masked(diss_chem, tr.heat_pJ, moved_s, xp=jnp)
    new_emag, ok_em = cms.scaled_add_no_ovf_masked(chem_mag, tr.energy_mag_pJ, moved_s, xp=jnp)
    upd_ok = ok_b & ok_s & ok_bn & ok_ln & ok_ht & ok_em
    return new_bulk, new_surf, new_bind, new_lat, new_heat, new_emag, upd_ok


def checked_step(state: CoupledMembraneState, dt, control: Control, p: Parameters, active):
    """Symmetric Strang step: transport(dt/2) -> mechanics(dt) -> transport(dt/2), fail-closed."""
    del active  # Masks live in p.topology.
    x = state.position
    ctopo = p.topology
    topo = ctopo.base
    va = topo.vertex_active

    # 0. Control work booking at step start.
    old, new = mechanics(state), ms.Mechanics(*control)
    changed = jnp.array(False)
    for a, b in zip(old, new, strict=True):
        changed = changed | jnp.any(a != b)

    g0 = ms.geometry(x, topo)
    ok0, w0 = cms.coupled_domain_valid_from_geometry(g0, x, ctopo, p.length_floor, p.angle_floor)
    b_new, gs_new, a_new, v_new = ms.energy_terms_from_geometry(g0, topo, new)
    e_mech_new = jnp.sum(b_new) + jnp.sum(gs_new) + a_new + v_new
    b_old, gs_old, a_old, v_old = ms.energy_terms_from_geometry(g0, topo, old)
    e_mech_old = jnp.sum(b_old) + jnp.sum(gs_old) + a_old + v_old
    work = jnp.where(changed, e_mech_new - e_mech_old, 0.0)
    start = state._replace(
        bending_modulus=control.bending_modulus,
        gaussian_modulus=control.gaussian_modulus,
        spontaneous_curvature=control.spontaneous_curvature,
        area_modulus=control.area_modulus,
        preferred_area=control.preferred_area,
        volume_modulus=control.volume_modulus,
        preferred_volume=control.preferred_volume,
        pressure_difference=control.pressure_difference,
        control_work=state.control_work + work,
    )
    ok = (
        ok0
        & _finite_state(start)
        & jnp.isfinite(e_mech_new)
        & jnp.isfinite(e_mech_old)
        & jnp.isfinite(dt)
        & (dt >= 0.0)
    )
    h = 0.5 * dt

    # 1. First transport half-step at fixed x (reusing g0, w0).
    v_bulk0 = cms.effective_bulk_volume(g0, ctopo)
    tr1 = cms.transport_half_step(
        start.bulk_increment,
        start.surface_increment,
        p.initial_bulk_amount,
        p.initial_surface_amount,
        v_bulk0,
        g0.vertex_area,
        w0,
        h,
        ctopo,
        p.species,
        xp=jnp,
    )
    b_mid, s_mid, bind_mid, lat_mid, heat_mid, emag_mid, upd1_ok = _apply_transport_updates(
        start.bulk_increment,
        start.surface_increment,
        start.binding_net,
        start.lateral_net,
        start.dissipated_chem,
        start.chem_energy_magnitude,
        tr1,
        va,
    )
    ok = ok & tr1.valid & upd1_ok

    # Mid-step total species sums held constant during the mechanical substep.
    n_bulk_mid_s, nb_mid_ok = cms.scaled_add(p.initial_bulk_amount, b_mid, xp=jnp)
    n_surf_mid_sv, ns_mid_ok = cms.scaled_add(p.initial_surface_amount, s_mid, xp=jnp)
    n_bulk_mid_s = jnp.where(ctopo.has_bulk, n_bulk_mid_s, 0.0)
    n_surf_mid_sv = jnp.where(va[None, :], n_surf_mid_sv, 0.0)
    ok = ok & jnp.all(nb_mid_ok) & jnp.all(ns_mid_ok)
    n_bulk_total = jnp.where(ok, jnp.sum(jnp.maximum(n_bulk_mid_s, 0.0)), 0.0)
    n_surf_total = jnp.where(
        ok & va, jnp.sum(jnp.maximum(n_surf_mid_sv, 0.0), axis=0), 0.0
    )

    # 2. Mechanical RK4 / Euler step over dt at fixed n_mid.
    e_mech_mag0 = ms.energy_magnitude_from_geometry(g0, topo, new)
    g_chem_mag0 = cms.chemical_geom_magnitude_from_geometry(
        g0, ctopo, n_bulk_total, n_surf_total, p.rt
    )

    stage_factors = jnp.asarray(p.stage_factors, dtype=jnp.float64)
    stage_weights = jnp.asarray(p.stage_weights, dtype=jnp.float64)

    def stage_slope(pos, valid):
        return jax.lax.cond(
            valid,
            lambda pos_: _pos_dissipated_rhs(pos_, new, n_bulk_total, n_surf_total, p),
            lambda pos_: (jnp.zeros_like(pos_), jnp.zeros(pos_.shape[0], dtype=pos_.dtype)),
            pos,
        )

    def rk_body(idx, carry):
        pos_trial, acc_dx, acc_dd, ok_all, rate_max = carry
        factor = stage_factors[idx]
        weight = stage_weights[idx]
        ok_s, r_s, _, _ = _eval_coupled_stage(pos_trial, new, n_bulk_total, n_surf_total, p)
        ok_stage = ok_all & ok_s
        dx_s, dd_s = stage_slope(pos_trial, ok_stage)
        pos_next = x + factor * dt * dx_s
        return (
            pos_next,
            acc_dx + weight * dx_s,
            acc_dd + weight * dd_s,
            ok_stage,
            jnp.maximum(rate_max, r_s),
        )

    init_carry = (x, jnp.zeros_like(x), jnp.zeros_like(start.dissipated_mech), ok, jnp.float64(0.0))
    _, acc_dx, acc_dd, ok, rate = jax.lax.fori_loop(0, p.stage_count, rk_body, init_carry)
    x_next = x + dt * acc_dx
    d_mech_next = start.dissipated_mech + dt * acc_dd

    ok_end, r_end, w_end, g_end = _eval_coupled_stage(
        x_next, new, n_bulk_total, n_surf_total, p
    )
    ok = ok & ok_end & jnp.all(jnp.isfinite(d_mech_next))
    rate = jnp.maximum(rate, r_end)
    ok = ok & jnp.isfinite(rate) & (dt * rate <= p.step_bound)

    b_end, gs_end, a_end, v_end = ms.energy_terms_from_geometry(g_end, topo, new)
    e_mech_end = jnp.sum(b_end) + jnp.sum(gs_end) + a_end + v_end
    e_mech_mag_end = ms.energy_magnitude_from_geometry(g_end, topo, new)
    g_chem_mag_end = cms.chemical_geom_magnitude_from_geometry(
        g_end, ctopo, n_bulk_total, n_surf_total, p.rt
    )
    df_chem_geom = cms.chemical_geom_delta_from_geometry(
        g0, g_end, ctopo, n_bulk_total, n_surf_total, p.rt
    )
    df_pos = (e_mech_end - e_mech_new) + df_chem_geom
    pos_mag = jnp.maximum(e_mech_mag0 + g_chem_mag0, e_mech_mag_end + g_chem_mag_end)
    ok = (
        ok
        & jnp.isfinite(e_mech_end)
        & jnp.isfinite(pos_mag)
        & jnp.isfinite(df_pos)
        & (df_pos <= ENERGY_ROUNDING * EPS * pos_mag)
    )

    d_mech_step = jnp.sum(d_mech_next) - jnp.sum(start.dissipated_mech)
    allowance = start.energy_allowance + dt * rate * d_mech_step
    ok = ok & jnp.all(jnp.isfinite(allowance))

    # 3. Second transport half-step at fixed x_next (reusing g_end, w_end).
    v_bulk_end = cms.effective_bulk_volume(g_end, ctopo)
    v_bulk_end_safe = jnp.where(ok, v_bulk_end, v_bulk0)
    va_end_safe = jnp.where(ok, g_end.vertex_area, g0.vertex_area)
    w_end_safe = jnp.where(ok, w_end, w0)
    tr2 = cms.transport_half_step(
        b_mid,
        s_mid,
        p.initial_bulk_amount,
        p.initial_surface_amount,
        v_bulk_end_safe,
        va_end_safe,
        w_end_safe,
        h,
        ctopo,
        p.species,
        xp=jnp,
    )
    b_next, s_next, bind_next, lat_next, heat_next, emag_next, upd2_ok = _apply_transport_updates(
        b_mid, s_mid, bind_mid, lat_mid, heat_mid, emag_mid, tr2, va
    )
    ok = ok & tr2.valid & upd2_ok

    updated = start._replace(
        position=x_next,
        dissipated_mech=d_mech_next,
        bulk_increment=b_next,
        surface_increment=s_next,
        binding_net=bind_next,
        lateral_net=lat_next,
        dissipated_chem=heat_next,
        chem_energy_magnitude=emag_next,
        energy_allowance=allowance,
    )
    return jax.tree.map(lambda old_v, new_v: jnp.where(ok, new_v, old_v), state, updated), ok


def check_definition(spec):
    """Validate initial 3-D mesh geometry, outward orientation, Delaunay positivity, and floors."""
    _refuse_attached(spec)
    state, layout = initial_values(spec)
    ctopo = coupled_topology(layout)
    topo = ctopo.base
    g = ms.geometry(state.position, topo, xp=np)
    if not np.all(g.face_area[layout.active] > 0.0):
        raise ConfigError("Every active triangle must have positive initial area")
    if bool(layout.closed[0]):
        if not float(g.volume) > 0.0:
            raise ConfigError(
                "Closed surface must be outward-oriented with strictly positive initial volume"
            )
    else:
        box_area = float(layout.periods[0] * layout.periods[1])
        proj_xy_area = float(np.sum(g.face_area[layout.active] * g.face_normal[layout.active, 2]))
        if abs(abs(proj_xy_area) - box_area) > 1e-6 * box_area:
            raise ConfigError(
                f"periodic_planar Stokes projected xy area |{proj_xy_area:.6g}| does not match "
                f"Lx * Ly = {box_area:.6g} (surface is not a single-sheet periodic tile)"
            )
    _, raw_w, delaunay_ok = cms.edge_cotangent_weights(g, ctopo, xp=np)
    if not bool(delaunay_ok):
        ea = layout.edge_active
        min_w = float(np.min(raw_w[ea])) if np.any(ea) else 0.0
        raise ConfigError(
            f"Initial coupled membrane mesh violates Delaunay nonnegative cotangent conductance "
            f"(min w_e = {min_w:.6g} < -{cms.COTANGENT_ROUNDING_TOL:.1e})"
        )
    ok_geom, _ = cms.coupled_domain_valid_from_geometry(
        g, state.position, ctopo, layout.length_floor[0], layout.angle_floor[0], xp=np
    )
    if not bool(ok_geom):
        raise ConfigError(
            "Initial coupled membrane geometry is outside the declared model domain "
            "(edge length floor, angle floor/obtuseness, normal conditioning, volume, "
            "Delaunay cotangent positivity, or Gauss-Bonnet)"
        )
    with np.errstate(over="ignore", invalid="ignore"):
        f0, _, _, f0_mag, _, _, _, _, _ = _total_free_energy_host(
            state.position,
            mechanics(state),
            state.bulk_increment,
            state.surface_increment,
            layout,
            ctopo,
        )
    if not (math.isfinite(f0) and math.isfinite(f0_mag)):
        raise ConfigError(
            "Initial coupled membrane free energy or rounding magnitude overflows float64"
        )


def check_steps(spec, steps, controls):
    """Observations on accepted boundaries; coupled mechanical & transport SSP bounds at t=0."""
    from cells.execution.grid import EventGrid

    _refuse_attached(spec)
    grid = EventGrid(spec)
    for t in spec.experiment.observation_times:
        try:
            grid.exact_index(t)
        except ConfigError as error:
            raise ConfigError(
                "Coupled membrane observations must lie on accepted step boundaries"
            ) from error
    del controls
    if len(steps) == 0:
        return
    state, layout = initial_values(spec)
    ctopo = coupled_topology(layout)
    sp = species_parameters(layout)
    g0 = ms.geometry(state.position, ctopo.base, xp=np)
    _, weights = cms.coupled_domain_valid_from_geometry(
        g0, state.position, ctopo, layout.length_floor[0], layout.angle_floor[0], xp=np
    )
    v_bulk0 = cms.effective_bulk_volume(g0, ctopo, xp=np)
    rt = cms.R_PJ_PER_FMOL_K * float(layout.temperature_K[0])

    n_bulk_tot = float(np.sum(layout.initial_bulk_amount)) if bool(layout.has_bulk[0]) else 0.0
    n_surf_tot = np.where(layout.vertex_active, np.sum(layout.initial_surface_amount, axis=0), 0.0)

    steps_arr = np.asarray(steps, dtype=np.float64)
    if not np.all(np.isfinite(steps_arr)) or np.any(steps_arr <= 0.0):
        raise ConfigError("Coupled membrane step sizes must be finite and strictly positive")
    smallest = float(np.min(steps_arr))
    largest = float(np.max(steps_arr))
    h_min = 0.5 * smallest
    h_max = 0.5 * largest
    if not (math.isfinite(h_min) and math.isfinite(h_max)) or h_min < cms._NORMAL_MIN:
        raise ConfigError(
            f"Half-step range [{h_min:.6g}, {h_max:.6g}] s is outside float64 normal range"
        )

    # 1. Explicit transport SSP stability check at initial geometry.
    l_max = float(
        cms.max_transport_exit_rate(v_bulk0, g0.vertex_area, weights, ctopo, sp, xp=np)
    )
    factors, ssp_ok = cms._prepare_transport_factors(
        h_max, v_bulk0, g0.vertex_area, weights, ctopo, sp, xp=np
    )
    if not bool(ssp_ok):
        admissible = (
            (2.0 * cms.SSP_THETA) / l_max if (math.isfinite(l_max) and l_max > 0.0) else 0.0
        )
        raise ConfigError(
            f"Step {largest:.6g} s exceeds explicit transport SSP bound h * L_max <= "
            f"{cms.SSP_THETA:g} at the initial geometry (L_max={l_max:.6g} /s, "
            f"h * L_max={float(factors.step_frac):.6g}; require dt <= {admissible:.6g} s)"
        )

    # 2. Coupled mechanical stiffness bound at initial state across all scheduled controls.
    bound = STEP_BOUNDS[len(TABLEAUX[spec.execution.solver])]
    for change in spec.experiment.changes:
        held = held_parameters(spec, change)
        mech = ms.Mechanics(*(held[k] for k in Control._fields))
        with np.errstate(over="ignore", invalid="ignore"):
            rate = float(
                cms.coupled_step_rate_bound_from_geometry(
                    g0, ctopo, mech, layout.friction, n_bulk_tot, n_surf_tot, rt, xp=np
                )
            )
        if not np.isfinite(rate) or largest * rate > bound:
            raise ConfigError(
                f"Step {largest:.6g} s exceeds the coupled {spec.execution.solver} stiffness bound "
                f"at the initial state (dt * rho_coupled = {largest * rate:.3g} > {bound})"
            )


def _total_free_energy_host(pos, mech, bulk_inc, surf_inc, layout, ctopo):
    """Evaluate (F_total, E_mech, G_chem, F_mag, valid, gb_err, min_w, min_e, min_f) on host."""
    topo = ctopo.base
    g = ms.geometry(pos, topo, xp=np)
    ok_geom, _ = cms.coupled_domain_valid_from_geometry(
        g, pos, ctopo, float(layout.length_floor[0]), float(layout.angle_floor[0]), xp=np
    )
    _, raw_w, _ = cms.edge_cotangent_weights(g, ctopo, xp=np)
    b, gs, a, v = ms.energy_terms_from_geometry(g, topo, mech, xp=np)
    e_mech = float(np.sum(b) + np.sum(gs) + a + v)
    e_mech_mag = float(ms.energy_magnitude_from_geometry(g, topo, mech, xp=np))

    n_bulk_raw, _ = cms.scaled_add(layout.initial_bulk_amount, bulk_inc, xp=np)
    n_surf_raw, _ = cms.scaled_add(layout.initial_surface_amount, surf_inc, xp=np)
    n_bulk = np.where(bool(layout.has_bulk[0]), n_bulk_raw, 0.0)
    n_surf = np.where(layout.vertex_active[None, :], n_surf_raw, 0.0)
    v_bulk = cms.effective_bulk_volume(g, ctopo, xp=np)
    g_chem, _, _, g_chem_mag = cms.chemical_free_energy_pJ(
        n_bulk,
        n_surf,
        v_bulk,
        g.vertex_area,
        layout.vertex_active,
        bool(layout.has_bulk[0]),
        layout.species_mu0_rt,
        float(layout.temperature_K[0]),
        xp=np,
    )
    gb_target = ms.TWO_PI * float(topo.euler_characteristic)
    gb_err = abs(float(np.sum(g.angle_deficit)) - gb_target)
    min_w = float(np.min(raw_w[topo.edge_active])) if np.any(topo.edge_active) else 0.0
    min_e = float(np.min(np.where(topo.edge_active, g.edge_length, np.inf)))
    min_f = float(np.min(np.where(topo.face_active, g.face_area, np.inf)))
    return (
        e_mech + float(g_chem),
        e_mech,
        float(g_chem),
        e_mech_mag + float(g_chem_mag),
        bool(ok_geom),
        gb_err,
        min_w,
        min_e,
        min_f,
    )


def _row_check_values(
    pos,
    mech,
    bulk_inc,
    surf_inc,
    ctopo,
    init_bulk,
    init_surf,
    mu0_rt,
    moi_mat,
    temp_k,
    lfloor,
    afloor,
):
    topo = ctopo.base
    va = topo.vertex_active
    g = ms.geometry(pos, topo)
    ok_geom, _ = cms.coupled_domain_valid_from_geometry(g, pos, ctopo, lfloor, afloor)
    _, raw_w, _ = cms.edge_cotangent_weights(g, ctopo)
    b, gs, a, v = ms.energy_terms_from_geometry(g, topo, mech)
    e_mech = jnp.sum(b) + jnp.sum(gs) + a + v
    e_mech_mag = ms.energy_magnitude_from_geometry(g, topo, mech)

    n_bulk_raw, nb_ok = cms.scaled_add(init_bulk, bulk_inc, xp=jnp)
    n_surf_raw, ns_ok = cms.scaled_add(init_surf, surf_inc, xp=jnp)
    n_bulk = jnp.where(ctopo.has_bulk, n_bulk_raw, 0.0)
    n_surf = jnp.where(va[None, :], n_surf_raw, 0.0)
    inv_ok = (
        jnp.where(ctopo.has_bulk, jnp.all(nb_ok), jnp.all(bulk_inc == 0.0))
        & jnp.all(jnp.where(va[None, :], ns_ok, True))
        & jnp.all(jnp.isfinite(n_bulk) & (n_bulk >= 0.0))
        & jnp.all(jnp.isfinite(n_surf) & (n_surf >= 0.0))
        & (~cms.has_subnormal(n_bulk, xp=jnp))
        & (~cms.has_subnormal(n_surf, xp=jnp))
    )
    v_bulk = cms.effective_bulk_volume(g, ctopo)
    g_chem, _, _, g_chem_mag = cms.chemical_free_energy_pJ(
        n_bulk, n_surf, v_bulk, g.vertex_area, va, ctopo.has_bulk, mu0_rt, temp_k, xp=jnp
    )
    mat_res, moi_res, mat_mag, moi_mag = cms.material_residuals_and_magnitudes(
        bulk_inc, surf_inc, init_bulk, init_surf, va, ctopo.has_bulk, moi_mat, xp=jnp
    )
    gb_target = ms.TWO_PI * jnp.asarray(topo.euler_characteristic, dtype=jnp.float64)
    gb_err = jnp.abs(jnp.sum(g.angle_deficit) - gb_target)
    min_w = jnp.min(jnp.where(topo.edge_active, raw_w, jnp.inf))
    min_e = jnp.min(jnp.where(topo.edge_active, g.edge_length, jnp.inf))
    min_f = jnp.min(jnp.where(topo.face_active, g.face_area, jnp.inf))
    return (
        e_mech + g_chem,
        e_mech_mag + g_chem_mag,
        ok_geom,
        inv_ok,
        gb_err,
        min_w,
        min_e,
        min_f,
        mat_res,
        moi_res,
        mat_mag,
        moi_mag,
    )


_rows_check = jax.jit(
    jax.vmap(
        _row_check_values,
        in_axes=(0, 0, 0, 0, None, None, None, None, None, None, None, None),
    )
)


def check_values(state, spec, steps=None):
    """Host verification of every accepted row (or checkpoint): domain, padding, ledgers."""
    initial, layout = initial_values(spec)
    if np.asarray(state.position).ndim == 2:
        state = CoupledMembraneState(*(np.asarray(v)[None] for v in state))
    state = CoupledMembraneState(*(np.asarray(v) for v in state))
    rows = state.position.shape[0]

    if not all(np.isfinite(np.asarray(v)).all() for v in state):
        raise NumericalError("Non-finite coupled membrane state; refused without repair")
    for name in CoupledMembraneState._fields:
        if np.asarray(getattr(state, name)).shape[1:] != np.asarray(getattr(initial, name)).shape:
            raise NumericalError(f"Coupled membrane state {name} has the wrong shape")

    va = layout.vertex_active
    ea = layout.edge_active
    has_bulk = bool(layout.has_bulk[0])
    if (
        np.any(state.position[:, ~va] != 0.0)
        or np.any(state.dissipated_mech[:, ~va] != 0.0)
        or np.any(state.surface_increment[:, :, ~va] != 0.0)
        or np.any(state.binding_net[:, :, ~va] != 0.0)
        or np.any(state.lateral_net[:, :, ~ea] != 0.0)
        or np.any(state.bending_modulus[:, ~va] != 0.0)
        or np.any(state.gaussian_modulus[:, ~va] != 0.0)
        or np.any(state.spontaneous_curvature[:, ~va] != 0.0)
    ):
        raise NumericalError("Inactive vertex or edge storage changed")
    if not has_bulk and np.any(state.bulk_increment != 0.0):
        raise NumericalError("Bulk increment changed on bulkless periodic_planar sheet")

    ctopo = coupled_topology(layout)
    f0, _, _, f0_mag, _, _, _, _, _ = _total_free_energy_host(
        initial.position,
        mechanics(initial),
        initial.bulk_increment,
        initial.surface_increment,
        layout,
        ctopo,
    )

    count = np.zeros(rows) if steps is None else np.asarray(steps, dtype=np.float64)
    tol_factor = (512.0 + STEP_ROUNDING * count) * EPS

    if rows <= 256:
        total_f = np.empty(rows, dtype=np.float64)
        magnitude = np.empty(rows, dtype=np.float64)
        valid = np.empty(rows, dtype=bool)
        inv_ok = np.empty(rows, dtype=bool)
        gb_err = np.empty(rows, dtype=np.float64)
        min_w = np.empty(rows, dtype=np.float64)
        min_edge = np.empty(rows, dtype=np.float64)
        min_face = np.empty(rows, dtype=np.float64)
        mat_res_all = np.empty((rows, layout.initial_bulk_amount.shape[0]), dtype=np.float64)
        moi_res_all = np.empty((rows, layout.moiety_matrix.shape[1]), dtype=np.float64)
        mat_mag_all = np.empty_like(mat_res_all)
        moi_mag_all = np.empty_like(moi_res_all)
        for i in range(rows):
            pos_i = state.position[i]
            mech_i = ms.Mechanics(
                *(getattr(state, k)[i] for k in CoupledMembraneState._fields[8:16])
            )
            b_inc_i = state.bulk_increment[i]
            s_inc_i = state.surface_increment[i]

            n_bulk_raw, nb_ok = cms.scaled_add(layout.initial_bulk_amount, b_inc_i, xp=np)
            n_surf_raw, ns_ok = cms.scaled_add(layout.initial_surface_amount, s_inc_i, xp=np)
            n_bulk_i = np.where(has_bulk, n_bulk_raw, 0.0)
            n_surf_i = np.where(va[None, :], n_surf_raw, 0.0)
            inv_ok[i] = (
                (bool(np.all(nb_ok)) if has_bulk else bool(np.all(b_inc_i == 0.0)))
                and bool(np.all(np.where(va[None, :], ns_ok, True)))
                and bool(np.all(np.isfinite(n_bulk_i) & (n_bulk_i >= 0.0)))
                and bool(np.all(np.isfinite(n_surf_i) & (n_surf_i >= 0.0)))
                and (not bool(cms.has_subnormal(n_bulk_i, xp=np)))
                and (not bool(cms.has_subnormal(n_surf_i, xp=np)))
            )
            fi, _, _, mag_i, ok_i, gb_i, mw_i, me_i, mf_i = _total_free_energy_host(
                pos_i, mech_i, b_inc_i, s_inc_i, layout, ctopo
            )
            total_f[i] = fi
            magnitude[i] = mag_i
            valid[i] = ok_i
            gb_err[i] = gb_i
            min_w[i] = mw_i
            min_edge[i] = me_i
            min_face[i] = mf_i
            mr, moir, mm, moim = cms.material_residuals_and_magnitudes(
                b_inc_i,
                s_inc_i,
                layout.initial_bulk_amount,
                layout.initial_surface_amount,
                va,
                has_bulk,
                layout.moiety_matrix,
                xp=np,
            )
            mat_res_all[i] = mr
            moi_res_all[i] = moir
            mat_mag_all[i] = mm
            moi_mag_all[i] = moim
    else:
        with jax.default_device(jax.devices("cpu")[0]):
            mech_batched = ms.Mechanics(
                *(
                    _on_cpu(np.asarray(getattr(state, k)))
                    for k in CoupledMembraneState._fields[8:16]
                )
            )
            out = _rows_check(
                _on_cpu(np.asarray(state.position)),
                mech_batched,
                _on_cpu(np.asarray(state.bulk_increment)),
                _on_cpu(np.asarray(state.surface_increment)),
                _on_cpu(ctopo),
                _on_cpu(layout.initial_bulk_amount),
                _on_cpu(layout.initial_surface_amount),
                _on_cpu(layout.species_mu0_rt),
                _on_cpu(layout.moiety_matrix),
                _on_cpu(layout.temperature_K[0]),
                _on_cpu(layout.length_floor[0]),
                _on_cpu(layout.angle_floor[0]),
            )
        (
            total_f,
            magnitude,
            valid,
            inv_ok,
            gb_err,
            min_w,
            min_edge,
            min_face,
            mat_res_all,
            moi_res_all,
            mat_mag_all,
            moi_mag_all,
        ) = (np.asarray(a) for a in out)

    if not np.all(inv_ok):
        raise NumericalError("Negative, non-finite, or subnormal bulk or surface species inventory")
    mat_bound = cms.MATERIAL_FLOOR_FMOL + tol_factor[:, None] * mat_mag_all
    if not np.all(
        np.isfinite(mat_res_all)
        & np.isfinite(mat_mag_all)
        & np.isfinite(mat_bound)
        & (np.abs(mat_res_all) <= mat_bound)
    ):
        raise NumericalError("Coupled bulk+surface species material conservation failed")
    moi_bound = cms.MATERIAL_FLOOR_FMOL + tol_factor[:, None] * moi_mag_all
    if not np.all(
        np.isfinite(moi_res_all)
        & np.isfinite(moi_mag_all)
        & np.isfinite(moi_bound)
        & (np.abs(moi_res_all) <= moi_bound)
    ):
        raise NumericalError("Coupled bulk+surface moiety conservation failed")
    max_mat_res = float(np.max(np.abs(mat_res_all)))
    max_moi_res = float(np.max(np.abs(moi_res_all)))

    # Cumulative transport route checks: no subnormals, strict zero on disabled routes, and
    # exact bulk-binding + per-vertex surface-route divergence reconciliation.
    if bool(cms.has_subnormal(state.binding_net, xp=np)) or bool(
        cms.has_subnormal(state.lateral_net, xp=np)
    ):
        raise NumericalError("Subnormal cumulative transport route total; refused without repair")

    bind_enabled = (
        has_bulk
        & va[None, :]
        & (layout.binding_scale[None, :] > 0.0)
        & (layout.species_kon[:, None] > 0.0)
        & (layout.species_koff[:, None] > 0.0)
    )
    lat_enabled = ea[None, :] & (layout.species_dlat[:, None] > 0.0)
    any_bind_s = np.any(bind_enabled, axis=1)
    any_lat_s = np.any(lat_enabled, axis=1)
    any_transport_s = any_bind_s | any_lat_s

    if np.any(state.binding_net[:, ~bind_enabled] != 0.0):
        raise NumericalError("Cumulative binding total is non-zero on a disabled binding route")
    if np.any(state.bulk_increment[:, ~any_bind_s] != 0.0):
        raise NumericalError("Bulk increment is non-zero for a species with binding disabled")
    if np.any(state.lateral_net[:, ~lat_enabled] != 0.0):
        raise NumericalError("Cumulative lateral diffusion total is non-zero on a disabled route")
    if np.any(state.surface_increment[:, ~any_transport_s, :] != 0.0):
        raise NumericalError("Surface increment is non-zero for a species with transport disabled")
    if np.any(state.dissipated_chem[:, ~any_transport_s] != 0.0) or np.any(
        state.chem_energy_magnitude[:, ~any_transport_s] != 0.0
    ):
        raise NumericalError(
            "Chemical dissipation ledger is non-zero for a species with transport disabled"
        )

    n_s = layout.initial_bulk_amount.shape[0]
    nv_cap = va.shape[0]
    bind_active = np.where(va[None, None, :], state.binding_net, 0.0)
    bulk_active = np.where(has_bulk, state.bulk_increment, 0.0)
    init_bulk_act = np.where(has_bulk, layout.initial_bulk_amount, 0.0)
    init_surf_act = np.where(va[None, :], layout.initial_surface_amount, 0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        bind_pair = cms._compensated_axis_pair(bind_active, axis=2, xp=np)
        bulk_pair = (bulk_active, np.zeros_like(bulk_active))
        bb_pair = cms._pair_add(bind_pair, bulk_pair, xp=np)
        bb_res = bb_pair[0] + bb_pair[1]
        bb_mag = (
            np.sum(np.abs(bind_active) + np.abs(init_surf_act)[None, :, :], axis=2)
            + np.abs(bulk_active)
            + np.abs(init_bulk_act)[None, :]
        )
        bb_bound = cms.MATERIAL_FLOOR_FMOL + tol_factor[:, None] * bb_mag
    if not np.all(
        np.isfinite(bb_res)
        & np.isfinite(bb_mag)
        & np.isfinite(bb_bound)
        & (np.abs(bb_res) <= bb_bound)
    ):
        raise NumericalError(
            "Cumulative binding total does not reconcile with bulk inventory change"
        )

    lat_active = np.where(ea[None, None, :], state.lateral_net, 0.0)
    in_lat = np.zeros((rows, n_s, nv_cap), dtype=np.float64)
    out_lat = np.zeros((rows, n_s, nv_cap), dtype=np.float64)
    abs_lat_v = np.zeros((rows, n_s, nv_cap), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        if np.any(ea):
            act_e_idx = np.flatnonzero(ea)
            ea_act = layout.edges[act_e_idx, 0]
            eb_act = layout.edges[act_e_idx, 1]
            lat_e = lat_active[:, :, act_e_idx]
            abs_lat_e = np.abs(lat_e)
            np.add.at(in_lat, (slice(None), slice(None), eb_act), lat_e)
            np.add.at(out_lat, (slice(None), slice(None), ea_act), lat_e)
            np.add.at(abs_lat_v, (slice(None), slice(None), ea_act), abs_lat_e)
            np.add.at(abs_lat_v, (slice(None), slice(None), eb_act), abs_lat_e)
        lat_div = np.where(va[None, None, :], in_lat - out_lat, 0.0)
        surf_inc_act = np.where(va[None, None, :], state.surface_increment, 0.0)
        sr_res = surf_inc_act - (bind_active + lat_div)
        sr_mag = (
            np.abs(surf_inc_act)
            + np.abs(init_surf_act)[None, :, :]
            + np.abs(bind_active)
            + np.where(va[None, None, :], abs_lat_v, 0.0)
        )
        sr_bound = cms.MATERIAL_FLOOR_FMOL + tol_factor[:, None, None] * sr_mag
    if not np.all(
        np.isfinite(sr_res)
        & np.isfinite(sr_mag)
        & np.isfinite(sr_bound)
        & (np.abs(sr_res) <= sr_bound)
    ):
        raise NumericalError(
            "Cumulative binding and lateral route totals do not reconcile with surface "
            "inventory changes"
        )

    if not np.all(valid):
        raise NumericalError(
            "Coupled membrane row outside the domain (edge/angle floor, area, normal conditioning, "
            "Delaunay cotangent weight, volume, or Gauss-Bonnet)"
        )
    if np.any(state.dissipated_mech < 0.0) or np.any(np.diff(state.dissipated_mech, axis=0) < 0.0):
        raise NumericalError("Mechanical dissipation ledger negative or decreasing")
    if np.any(state.dissipated_chem < -cms.PASSIVE_HEAT_TOL_PJ) or np.any(
        np.diff(state.dissipated_chem, axis=0) < -2.0 * cms.PASSIVE_HEAT_TOL_PJ
    ):
        raise NumericalError("Chemical dissipation ledger violated passive 2nd-law bound")
    if np.any(state.chem_energy_magnitude < 0.0) or np.any(
        np.diff(state.chem_energy_magnitude, axis=0) < 0.0
    ):
        raise NumericalError("Chemical energy magnitude ledger negative or decreasing")
    if np.any(
        np.abs(state.dissipated_chem)
        > state.chem_energy_magnitude * (1.0 + tol_factor[:, None]) + cms.PASSIVE_HEAT_TOL_PJ
    ):
        raise NumericalError(
            "Chemical dissipation ledger exceeds cumulative chemical energy magnitude"
        )
    if np.any(state.energy_allowance < 0.0) or np.any(
        np.diff(state.energy_allowance, axis=0) < 0.0
    ):
        raise NumericalError("Energy allowance negative or decreasing")

    diss_mech = state.dissipated_mech.sum(axis=1)
    step_bound = float(STEP_BOUNDS[len(TABLEAUX[spec.execution.solver])])
    n_active_v = max(1.0, float(np.count_nonzero(va)))
    allow_tol = (512.0 + max(STEP_ROUNDING, n_active_v) * count) * EPS
    allow_floor = np.where(diss_mech > 0.0, 64.0 * cms._NORMAL_MIN, 0.0)
    with np.errstate(over="ignore"):
        allow_exceeded = np.any(
            state.energy_allowance[:, 0] > step_bound * diss_mech * (1.0 + allow_tol) + allow_floor
        )
    if allow_exceeded:
        raise NumericalError(
            "Energy allowance exceeds solver step-bound ceiling on mechanical dissipation"
        )
    diss_chem = state.dissipated_chem.sum(axis=1)
    chem_mag_cum = state.chem_energy_magnitude.sum(axis=1)
    work = state.control_work[:, 0]
    with np.errstate(over="ignore", invalid="ignore"):
        residual = total_f + diss_mech + diss_chem - work - f0
        scale = (
            abs(f0)
            + np.abs(total_f)
            + magnitude
            + diss_mech
            + np.abs(diss_chem)
            + chem_mag_cum
            + np.abs(work)
        )
        rounding = (512.0 + STEP_ROUNDING * count) * EPS * scale
        energy_bound = state.energy_allowance[:, 0] + rounding
    if not (
        math.isfinite(f0)
        and math.isfinite(f0_mag)
        and np.all(np.isfinite(total_f))
        and np.all(np.isfinite(magnitude))
        and np.all(np.isfinite(residual))
        and np.all(np.isfinite(scale))
        and np.all(np.isfinite(energy_bound))
        and np.all(np.abs(residual) <= energy_bound)
    ):
        raise NumericalError(
            "Coupled energy balance F + D_mech + H_chem - W = F0 failed beyond its allowance"
        )

    eta_safe = np.where(va, layout.friction, 1.0)
    if not np.all(np.isfinite(eta_safe) & (eta_safe > 0.0)):
        raise NumericalError(
            "Non-finite or non-positive vertex friction; refused without repair"
        )

    eta = layout.friction[:, None] * va[:, None]
    momentum = np.sum(eta * state.position, axis=1) - np.sum(eta * initial.position, axis=0)
    momentum_scale = np.maximum(np.sum(eta * np.abs(state.position), axis=1), 1.0)
    mom_bound = (512.0 + STEP_ROUNDING * count[:, None]) * EPS * momentum_scale
    if not np.all(
        np.isfinite(momentum)
        & np.isfinite(momentum_scale)
        & np.isfinite(mom_bound)
        & (np.abs(momentum) <= mom_bound)
    ):
        raise NumericalError("Friction-weighted vertex sum changed: net coupled force not zero")

    denom = state.energy_allowance[:, 0] + rounding
    allowance_used = np.where(
        denom > 0.0, np.abs(residual) / np.where(denom > 0.0, denom, 1.0), 0.0
    )
    max_energy_res = float(np.max(np.abs(residual)))
    max_allow_used = float(np.max(allowance_used))

    # Right-continuous scheduled control verification at event rows (including changes[0] and
    # terminal end_time) and at the final row: accepted rows and checkpoints retain pre-event
    # parameters/work so restarts never double-count a jump, so verify finiteness of energies,
    # ledger closure, forces, and overdamped dissipation rates under the active control here too.
    is_closed = bool(layout.closed[0])
    rt = cms.R_PJ_PER_FMOL_K * float(layout.temperature_K[0])
    ctopo_dev = None
    rt_dev = None

    def _verify_row_under_control(i: int, active_mech: ms.Mechanics) -> None:
        nonlocal ctopo_dev, rt_dev, max_energy_res, max_allow_used
        stored_mech_i = ms.Mechanics(
            *(getattr(state, k)[i] for k in CoupledMembraneState._fields[8:16])
        )
        ctrl_changed = any(
            not np.array_equal(a, b) for a, b in zip(stored_mech_i, active_mech, strict=True)
        )
        pos_i = state.position[i]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            nb_raw, _ = cms.scaled_add(
                layout.initial_bulk_amount, state.bulk_increment[i], xp=np
            )
            ns_raw, _ = cms.scaled_add(
                layout.initial_surface_amount, state.surface_increment[i], xp=np
            )
            nb_ev = np.where(has_bulk, nb_raw, 0.0)
            ns_ev = np.where(va[None, :], ns_raw, 0.0)
        if ctrl_changed:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                g_i = ms.geometry(pos_i, ctopo.base, xp=np)
                b_old, gs_old, a_old, v_old = ms.energy_terms_from_geometry(
                    g_i, ctopo.base, stored_mech_i, xp=np
                )
                e_mech_old = (
                    float(np.sum(b_old))
                    + float(np.sum(gs_old))
                    + float(a_old)
                    + float(v_old)
                )
                b_new, gs_new, a_new, v_new = ms.energy_terms_from_geometry(
                    g_i, ctopo.base, active_mech, xp=np
                )
                e_mech_new = (
                    float(np.sum(b_new))
                    + float(np.sum(gs_new))
                    + float(a_new)
                    + float(v_new)
                )
                e_mech_mag_new = float(
                    ms.energy_magnitude_from_geometry(g_i, ctopo.base, active_mech, xp=np)
                )
                v_bulk_ev = cms.effective_bulk_volume(g_i, ctopo, xp=np)
                gc_ev, _, _, gcm_ev = cms.chemical_free_energy_pJ(
                    nb_ev,
                    ns_ev,
                    v_bulk_ev,
                    g_i.vertex_area,
                    va,
                    has_bulk,
                    layout.species_mu0_rt,
                    float(layout.temperature_K[0]),
                    xp=np,
                )
                total_f_new = e_mech_new + float(gc_ev)
                mag_new = e_mech_mag_new + float(gcm_ev)
                delta_work = e_mech_new - e_mech_old
                work_new = float(work[i]) + delta_work
                residual_new = (
                    total_f_new
                    + float(diss_mech[i])
                    + float(diss_chem[i])
                    - work_new
                    - f0
                )
                scale_new = (
                    abs(f0)
                    + abs(total_f_new)
                    + mag_new
                    + float(diss_mech[i])
                    + abs(float(diss_chem[i]))
                    + float(chem_mag_cum[i])
                    + abs(work_new)
                )
                rounding_new = (512.0 + STEP_ROUNDING * float(count[i])) * EPS * scale_new
                bound_new = float(state.energy_allowance[i, 0]) + rounding_new
            if not (
                np.all(np.isfinite(b_old))
                and np.all(np.isfinite(gs_old))
                and math.isfinite(float(a_old))
                and math.isfinite(float(v_old))
                and math.isfinite(e_mech_old)
                and np.all(np.isfinite(b_new))
                and np.all(np.isfinite(gs_new))
                and math.isfinite(float(a_new))
                and math.isfinite(float(v_new))
                and math.isfinite(e_mech_new)
                and math.isfinite(e_mech_mag_new)
                and math.isfinite(float(gc_ev))
                and math.isfinite(float(gcm_ev))
                and math.isfinite(total_f_new)
                and math.isfinite(mag_new)
                and math.isfinite(delta_work)
                and math.isfinite(work_new)
                and math.isfinite(residual_new)
                and math.isfinite(scale_new)
                and math.isfinite(bound_new)
                and abs(residual_new) <= bound_new
            ):
                raise NumericalError(
                    "Coupled energy balance F + D_mech + H_chem - W = F0 failed or "
                    "overflowed under scheduled event-time control"
                )
            max_energy_res = max(max_energy_res, abs(residual_new))
            if bound_new > 0.0:
                max_allow_used = max(max_allow_used, abs(residual_new) / bound_new)

        nb_tot_ev = float(np.sum(nb_ev)) if is_closed else 0.0
        n_surf_tot_ev = np.where(va, np.sum(ns_ev, axis=0), 0.0)
        with jax.default_device(jax.devices("cpu")[0]):
            if ctopo_dev is None:
                ctopo_dev = _on_cpu(ctopo)
                rt_dev = _on_cpu(np.float64(rt))
            f_ev = np.asarray(
                _coupled_forces_jit(
                    _on_cpu(pos_i),
                    ctopo_dev,
                    _on_cpu(active_mech),
                    _on_cpu(np.float64(nb_tot_ev)),
                    _on_cpu(n_surf_tot_ev),
                    rt_dev,
                )
            )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            f_ev_norm = np.linalg.norm(f_ev, axis=1)
            dd_ev = np.where(va, np.sum(f_ev * f_ev, axis=1) / eta_safe, 0.0)
        if not (
            np.all(np.isfinite(f_ev))
            and np.all(np.isfinite(f_ev_norm))
            and np.all(np.isfinite(dd_ev))
        ):
            raise NumericalError(
                "Non-finite coupled membrane force or dissipation rate under scheduled "
                "event-time control; refused without repair"
            )

    if steps is not None:
        from cells.execution.grid import EventGrid

        grid = EventGrid(spec)
        steps_int = np.asarray(steps, dtype=np.int64)
        checked_rows: set[int] = set()
        for change in spec.experiment.changes:
            ev_step = grid.exact_index(change.time)
            matches = np.flatnonzero(steps_int == ev_step)
            if not len(matches):
                continue
            held = held_parameters(spec, change)
            active_mech = ms.Mechanics(*(held[k] for k in Control._fields))
            for idx in matches:
                i = int(idx)
                _verify_row_under_control(i, active_mech)
                checked_rows.add(i)
        if rows > 0 and (rows - 1) not in checked_rows:
            last_i = rows - 1
            last_step = int(steps_int[last_i])
            if 0 <= last_step < len(grid):
                ctrl_last = control_values(spec, [grid[last_step]])
                last_mech = ms.Mechanics(
                    *(getattr(ctrl_last, k)[0] for k in Control._fields)
                )
            else:
                last_mech = ms.Mechanics(
                    *(getattr(state, k)[last_i] for k in CoupledMembraneState._fields[8:16])
                )
            _verify_row_under_control(last_i, last_mech)
    elif rows > 0:
        for i in sorted({0, rows - 1}):
            stored_mech_i = ms.Mechanics(
                *(getattr(state, k)[i] for k in CoupledMembraneState._fields[8:16])
            )
            _verify_row_under_control(i, stored_mech_i)

    return {
        "max_energy_balance_residual_pJ": max_energy_res,
        "max_energy_balance_allowance_used": max_allow_used,
        "max_material_residual_fmol": max_mat_res,
        "max_moiety_residual_fmol": max_moi_res,
        "max_momentum_drift_um": float(np.max(np.abs(momentum))),
        "max_gauss_bonnet_error": float(np.max(gb_err)),
        "min_cotangent_weight": float(np.min(min_w)),
        "max_inverse_min_edge_length": float(1.0 / np.min(min_edge)),
        "max_inverse_min_face_area": float(1.0 / np.min(min_face)),
    }


def working_size(spec):
    x = spec.execution
    n_s = len(spec.model.species)
    return (
        (7 + 3 * n_s) * x.vertex_capacity
        + 3 * x.capacity
        + (2 + n_s) * x.edge_capacity
        + 6 * n_s
        + 48
    )


@dataclass(frozen=True)
class Observations:
    """Accepted rows: raw coupled state plus derived geometry, chemistry, and energy readouts."""

    times: np.ndarray
    species_ids: tuple[str, ...]
    moiety_ids: tuple[str, ...]
    position: np.ndarray
    dissipated_mech: np.ndarray
    bulk_increment: np.ndarray
    surface_increment: np.ndarray
    binding_net: np.ndarray
    lateral_net: np.ndarray
    dissipated_chem: np.ndarray
    chem_energy_magnitude: np.ndarray
    bending_modulus: np.ndarray
    gaussian_modulus: np.ndarray
    spontaneous_curvature: np.ndarray
    area_modulus: np.ndarray
    preferred_area: np.ndarray
    volume_modulus: np.ndarray
    preferred_volume: np.ndarray
    pressure_difference: np.ndarray
    control_work: np.ndarray
    energy_allowance: np.ndarray
    vertex_area: np.ndarray
    mean_curvature: np.ndarray
    gaussian_curvature: np.ndarray
    total_area: np.ndarray
    volume: np.ndarray
    reduced_volume: np.ndarray
    bulk_amount: np.ndarray
    bulk_concentration: np.ndarray
    bulk_concentration_mM: np.ndarray
    surface_amount: np.ndarray
    surface_density: np.ndarray
    osmotic_pressure: np.ndarray
    surface_pressure: np.ndarray
    moiety_total: np.ndarray
    mechanical_energy: np.ndarray
    bending_energy: np.ndarray
    gaussian_energy: np.ndarray
    area_energy: np.ndarray
    volume_energy: np.ndarray
    chemical_free_energy: np.ndarray
    bulk_free_energy: np.ndarray
    surface_free_energy: np.ndarray
    total_free_energy: np.ndarray
    dissipated_mech_energy: np.ndarray
    dissipated_chem_energy: np.ndarray
    total_dissipated_energy: np.ndarray
    total_control_work: np.ndarray
    energy_residual: np.ndarray
    material_residual: np.ndarray
    moiety_residual: np.ndarray
    max_force: np.ndarray


def _on_cpu(values):
    return jax.device_put(values, jax.devices("cpu")[0])


_coupled_forces_jit = jax.jit(cms.coupled_forces)


def observe_history(times, history, layout, requested, spec) -> Observations:
    times, requested = np.asarray(times), np.asarray(requested, dtype=np.float64)
    index = np.searchsorted(times, requested)
    if np.any(index >= len(times)) or np.any(times[np.minimum(index, len(times) - 1)] != requested):
        raise ConfigError("Coupled membrane observations are read only at accepted rows")
    rows = CoupledMembraneState(*(np.asarray(v)[index] for v in history))
    layout = CoupledMembraneLayout(*(np.asarray(v) for v in layout))
    n_req = len(requested)
    active_ctrl = control_values(spec, requested)
    if not all(np.all(np.isfinite(v)) for v in rows):
        raise NumericalError("Non-finite coupled membrane state in observe_history")
    if not all(np.all(np.isfinite(v)) for v in active_ctrl):
        raise NumericalError("Non-finite scheduled control in observe_history")
    obs_control_work = np.array(rows.control_work, dtype=np.float64, copy=True)
    species_ids = tuple(s.id for s in spec.model.species)
    moiety_ids, _ = moiety_table(spec.model)
    n_s = len(species_ids)
    n_m = len(moiety_ids)
    nv = layout.vertex_active.shape[0]
    va = layout.vertex_active
    has_bulk = bool(layout.has_bulk[0])
    is_closed = bool(layout.closed[0])
    rt = cms.R_PJ_PER_FMOL_K * float(layout.temperature_K[0])
    eta_safe = np.where(va, layout.friction, 1.0)
    if not np.all(np.isfinite(eta_safe) & (eta_safe > 0.0)):
        raise NumericalError(
            "Non-finite or non-positive vertex friction; refused without repair"
        )

    ctopo = coupled_topology(layout)
    initial, _ = initial_values(spec)
    with np.errstate(over="ignore", invalid="ignore"):
        f0, _, _, f0_mag, _, _, _, _, _ = _total_free_energy_host(
            initial.position,
            mechanics(initial),
            initial.bulk_increment,
            initial.surface_increment,
            layout,
            ctopo,
        )
    if not (math.isfinite(f0) and math.isfinite(f0_mag)):
        raise NumericalError(
            "Non-finite initial coupled membrane free energy in observe_history"
        )

    vertex_area = np.zeros((n_req, nv), dtype=np.float64)
    mean_curvature = np.zeros((n_req, nv), dtype=np.float64)
    gaussian_curvature = np.zeros((n_req, nv), dtype=np.float64)
    total_area = np.zeros(n_req, dtype=np.float64)
    volume = np.zeros(n_req, dtype=np.float64)
    reduced_volume = np.zeros(n_req, dtype=np.float64)
    bulk_amount = np.zeros((n_req, n_s), dtype=np.float64)
    bulk_conc = np.zeros((n_req, n_s), dtype=np.float64)
    surface_amount = np.zeros((n_req, n_s, nv), dtype=np.float64)
    surface_density = np.zeros((n_req, n_s, nv), dtype=np.float64)
    osmotic_p = np.zeros(n_req, dtype=np.float64)
    surface_p = np.zeros((n_req, nv), dtype=np.float64)
    moiety_total = np.zeros((n_req, n_m), dtype=np.float64)
    e_bend = np.zeros(n_req, dtype=np.float64)
    e_gauss = np.zeros(n_req, dtype=np.float64)
    e_area = np.zeros(n_req, dtype=np.float64)
    e_vol = np.zeros(n_req, dtype=np.float64)
    e_mech_mag = np.zeros(n_req, dtype=np.float64)
    g_chem = np.zeros(n_req, dtype=np.float64)
    g_bulk = np.zeros(n_req, dtype=np.float64)
    g_surf = np.zeros(n_req, dtype=np.float64)
    g_chem_mag = np.zeros(n_req, dtype=np.float64)
    mat_res_all = np.zeros((n_req, n_s), dtype=np.float64)
    moi_res_all = np.zeros((n_req, n_m), dtype=np.float64)
    max_force = np.zeros(n_req, dtype=np.float64)

    with jax.default_device(jax.devices("cpu")[0]):
        ctopo_dev = _on_cpu(ctopo)
        rt_dev = _on_cpu(np.float64(rt))
        for i in range(n_req):
            pos_i = rows.position[i]
            stored_mech_i = ms.Mechanics(
                *(getattr(rows, k)[i] for k in CoupledMembraneState._fields[8:16])
            )
            active_mech_i = ms.Mechanics(
                *(getattr(active_ctrl, k)[i] for k in Control._fields)
            )
            ctrl_changed = any(
                not np.array_equal(a, b)
                for a, b in zip(stored_mech_i, active_mech_i, strict=True)
            )
            with np.errstate(over="ignore", invalid="ignore"):
                g_i = ms.geometry(pos_i, ctopo.base, xp=np)
                b_i, gs_i, a_i, v_i = ms.energy_terms_from_geometry(
                    g_i, ctopo.base, active_mech_i, xp=np
                )
                e_mech_mag_i = float(
                    ms.energy_magnitude_from_geometry(g_i, ctopo.base, active_mech_i, xp=np)
                )
                safe_va = np.where(va & (g_i.vertex_area > 0.0), g_i.vertex_area, 1.0)
                vertex_area[i] = g_i.vertex_area
                mean_curvature[i] = 0.5 * g_i.twice_mean_curvature
                gaussian_curvature[i] = g_i.gaussian_curvature
                total_area[i] = float(g_i.total_area)
                v_eff = float(cms.effective_bulk_volume(g_i, ctopo, xp=np))
                volume[i] = v_eff
                reduced_volume[i] = (
                    float(3.0 * np.sqrt(4.0 * np.pi) * g_i.volume / (g_i.total_area**1.5))
                    if is_closed
                    else np.nan
                )

                nb_i = np.where(has_bulk, layout.initial_bulk_amount + rows.bulk_increment[i], 0.0)
                ns_i = np.where(
                    va[None, :], layout.initial_surface_amount + rows.surface_increment[i], 0.0
                )
                bulk_amount[i] = nb_i
                bulk_conc[i] = nb_i / v_eff if (has_bulk and v_eff > 0.0) else 0.0
                surface_amount[i] = ns_i
                surface_density[i] = np.where(va[None, :], ns_i / safe_va[None, :], 0.0)
                osmotic_p[i] = (
                    rt * float(np.sum(nb_i)) / v_eff if (has_bulk and v_eff > 0.0) else 0.0
                )
                n_surf_tot_i = np.where(va, np.sum(ns_i, axis=0), 0.0)
                surface_p[i] = np.where(va, rt * n_surf_tot_i / safe_va, 0.0)

                tot_sp = nb_i + np.sum(ns_i, axis=1)
                moiety_total[i] = np.sum(layout.moiety_matrix * tot_sp[:, None], axis=0)

                e_bend[i] = float(np.sum(b_i))
                e_gauss[i] = float(np.sum(gs_i))
                e_area[i] = float(a_i)
                e_vol[i] = float(v_i)
                e_mech_new = e_bend[i] + e_gauss[i] + e_area[i] + e_vol[i]
                e_mech_mag[i] = e_mech_mag_i
            if not (
                np.all(np.isfinite(b_i))
                and np.all(np.isfinite(gs_i))
                and math.isfinite(e_bend[i])
                and math.isfinite(e_gauss[i])
                and math.isfinite(e_area[i])
                and math.isfinite(e_vol[i])
                and math.isfinite(e_mech_new)
                and math.isfinite(e_mech_mag_i)
            ):
                raise NumericalError(
                    f"Non-finite coupled membrane mechanical energy at observation time "
                    f"t={float(requested[i]):.17g}; refused without repair"
                )
            if ctrl_changed:
                with np.errstate(over="ignore", invalid="ignore"):
                    b_old, gs_old, a_old, v_old = ms.energy_terms_from_geometry(
                        g_i, ctopo.base, stored_mech_i, xp=np
                    )
                    e_mech_old = (
                        float(np.sum(b_old))
                        + float(np.sum(gs_old))
                        + float(a_old)
                        + float(v_old)
                    )
                    delta_work = e_mech_new - e_mech_old
                    work_i = float(rows.control_work[i, 0]) + delta_work
                if not (
                    np.all(np.isfinite(b_old))
                    and np.all(np.isfinite(gs_old))
                    and math.isfinite(float(a_old))
                    and math.isfinite(float(v_old))
                    and math.isfinite(e_mech_old)
                    and math.isfinite(delta_work)
                    and math.isfinite(work_i)
                ):
                    raise NumericalError(
                        f"Non-finite event-time control work at observation time "
                        f"t={float(requested[i]):.17g}; refused without repair"
                    )
                obs_control_work[i, 0] = work_i

            with np.errstate(over="ignore", invalid="ignore"):
                gc, gb, gs_c, gcm = cms.chemical_free_energy_pJ(
                    nb_i,
                    ns_i,
                    v_eff,
                    g_i.vertex_area,
                    va,
                    has_bulk,
                    layout.species_mu0_rt,
                    float(layout.temperature_K[0]),
                    xp=np,
                )
            g_chem[i] = float(gc)
            g_bulk[i] = float(gb)
            g_surf[i] = float(gs_c)
            g_chem_mag[i] = float(gcm)
            if not (
                math.isfinite(g_chem[i])
                and math.isfinite(g_bulk[i])
                and math.isfinite(g_surf[i])
                and math.isfinite(g_chem_mag[i])
            ):
                raise NumericalError(
                    f"Non-finite chemical free energy at observation time "
                    f"t={float(requested[i]):.17g}; refused without repair"
                )

            with np.errstate(over="ignore", invalid="ignore"):
                mr, moir, _, _ = cms.material_residuals_and_magnitudes(
                    rows.bulk_increment[i],
                    rows.surface_increment[i],
                    layout.initial_bulk_amount,
                    layout.initial_surface_amount,
                    va,
                    has_bulk,
                    layout.moiety_matrix,
                    xp=np,
                )
            mat_res_all[i] = mr
            moi_res_all[i] = moir

            nb_tot_i = float(np.sum(nb_i)) if is_closed else 0.0
            f_i = np.asarray(
                _coupled_forces_jit(
                    _on_cpu(pos_i),
                    ctopo_dev,
                    _on_cpu(active_mech_i),
                    _on_cpu(np.float64(nb_tot_i)),
                    _on_cpu(n_surf_tot_i),
                    rt_dev,
                )
            )
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                f_norm = np.linalg.norm(f_i, axis=1)
                dd_i = np.where(va, np.sum(f_i * f_i, axis=1) / eta_safe, 0.0)
            max_f_i = float(np.max(f_norm)) if f_norm.size else 0.0
            if not (
                np.all(np.isfinite(f_i))
                and np.all(np.isfinite(f_norm))
                and math.isfinite(max_f_i)
                and np.all(np.isfinite(dd_i))
            ):
                raise NumericalError(
                    f"Non-finite coupled membrane force or dissipation rate at observation time "
                    f"t={float(requested[i]):.17g}; refused without repair"
                )
            max_force[i] = max_f_i

    with np.errstate(over="ignore", invalid="ignore"):
        e_mech = e_bend + e_gauss + e_area + e_vol
        total_f = e_mech + g_chem
        d_mech = rows.dissipated_mech.sum(axis=1)
        d_chem = rows.dissipated_chem.sum(axis=1)
        d_tot = d_mech + d_chem
        work = obs_control_work[:, 0]
        bulk_conc_mM = 1000.0 * bulk_conc
        energy_residual = total_f + d_tot - work - f0
        obs_scale = (
            abs(f0)
            + np.abs(total_f)
            + e_mech_mag
            + g_chem_mag
            + d_mech
            + np.abs(d_chem)
            + rows.chem_energy_magnitude.sum(axis=1)
            + np.abs(work)
        )
    if not np.all(np.isfinite(obs_scale)):
        raise NumericalError(
            "Non-finite coupled membrane energy-balance rounding scale in observe_history; "
            "refused without repair"
        )

    obs = Observations(
        times=requested,
        species_ids=species_ids,
        moiety_ids=moiety_ids,
        position=rows.position,
        dissipated_mech=rows.dissipated_mech,
        bulk_increment=rows.bulk_increment,
        surface_increment=rows.surface_increment,
        binding_net=rows.binding_net,
        lateral_net=rows.lateral_net,
        dissipated_chem=rows.dissipated_chem,
        chem_energy_magnitude=rows.chem_energy_magnitude,
        bending_modulus=active_ctrl.bending_modulus,
        gaussian_modulus=active_ctrl.gaussian_modulus,
        spontaneous_curvature=active_ctrl.spontaneous_curvature,
        area_modulus=active_ctrl.area_modulus,
        preferred_area=active_ctrl.preferred_area,
        volume_modulus=active_ctrl.volume_modulus,
        preferred_volume=active_ctrl.preferred_volume,
        pressure_difference=active_ctrl.pressure_difference,
        control_work=obs_control_work,
        energy_allowance=rows.energy_allowance,
        vertex_area=vertex_area,
        mean_curvature=mean_curvature,
        gaussian_curvature=gaussian_curvature,
        total_area=total_area,
        volume=volume,
        reduced_volume=reduced_volume,
        bulk_amount=bulk_amount,
        bulk_concentration=bulk_conc,
        bulk_concentration_mM=bulk_conc_mM,
        surface_amount=surface_amount,
        surface_density=surface_density,
        osmotic_pressure=osmotic_p,
        surface_pressure=surface_p,
        moiety_total=moiety_total,
        mechanical_energy=e_mech,
        bending_energy=e_bend,
        gaussian_energy=e_gauss,
        area_energy=e_area,
        volume_energy=e_vol,
        chemical_free_energy=g_chem,
        bulk_free_energy=g_bulk,
        surface_free_energy=g_surf,
        total_free_energy=total_f,
        dissipated_mech_energy=d_mech,
        dissipated_chem_energy=d_chem,
        total_dissipated_energy=d_tot,
        total_control_work=work,
        energy_residual=energy_residual,
        material_residual=mat_res_all,
        moiety_residual=moi_res_all,
        max_force=max_force,
    )
    for field_name in obs.__dataclass_fields__:
        if field_name in ("species_ids", "moiety_ids"):
            continue
        if field_name == "reduced_volume" and not is_closed:
            continue
        if not np.all(np.isfinite(np.asarray(getattr(obs, field_name)))):
            raise NumericalError(
                f"Non-finite coupled membrane observation '{field_name}'; refused without repair"
            )
    return obs


def summarize(history, diagnostics, spec):
    del history
    m = spec.model
    edges, _, chi = extract_edges_with_opposites(m)
    moiety_ids, _ = moiety_table(m)
    return {
        "claim_scope": (
            "coupled moving 3-D Helfrich triangulated membrane mechanics and conservative neutral "
            "bulk-surface binding/unbinding + Delaunay cotangent lateral diffusion in physical "
            "units (um, s, fmol, pJ, K; CPU float64 only); fixed topology (no edge flips, fission, "
            "fusion, or pores); no charged electrostatics, noise, or pre-registered comparison; "
            "development scope"
        ),
        "model_id": MODEL_ID,
        "units": m.units,
        "temperature_K": m.temperature_K,
        "boundary_mode": m.boundary_mode,
        "solver": spec.execution.solver,
        "state_axes": STATE_AXES,
        "species": [s.id for s in m.species],
        "moieties": list(moiety_ids),
        "vertices": len(m.vertices),
        "edges": len(edges),
        "faces": len(m.faces),
        "euler_characteristic": chi,
        **diagnostics,
    }
