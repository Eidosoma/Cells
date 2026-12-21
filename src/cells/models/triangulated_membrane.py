"""cells.model.triangulated_membrane_mechanics@1: overdamped 3-D Helfrich triangulated membrane.

Design note: docs/TRIANGULATED_MEMBRANE_MECHANICS_DESIGN.md.

Dynamics. Each active vertex moves by eta_v dx_v/dt = F_v = -dE/dx_v (forces from jax.grad of
laws/mechanics/membrane_surface.energy), where E is the discrete Helfrich bending + global
area-stretch + closed-surface volume/pressure energy. Topology is fixed (no edge flips, fission,
fusion, or pore nucleation). Controls (per-vertex bending/Gaussian modulus and spontaneous
curvature, plus global area/volume/pressure parameters) are right-continuous.

State. 3-D vertex positions; per-vertex dissipation ledger D_v = int |F_v|^2 / eta_v dt;
parameters in effect; scheduled control work W += E(x; new) - E(x; old) booked at control
transitions; and conservative energy-balance allowance. Every accepted row and checkpoint
satisfies E(x; applied) + sum_v D_v - W = E(x_0; theta_0) within its allowance, friction-weighted
translation momentum sum_v eta_v x_v = const, and discrete Gauss-Bonnet sum_v Theta_v = 2 pi chi.

Solvers. "rk4" and "euler", CPU float64 only in M1. Each step refuses itself without repair if
any trial or end state leaves membrane_surface.domain_valid, if dt * rho exceeds the solver
bound (1 for Euler, 2 for RK4), or if total energy rises beyond floating-point rounding.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.specs import ConfigError
from cells.definitions.triangulated_membrane_spec import (
    MODEL_ID,
    extract_edges,
    held_parameters,
)
from cells.execution.errors import NumericalError
from cells.laws.mechanics import membrane_surface as ms

OBSERVER_ID = "triangulated_membrane_rows@1"
OBSERVATION_SAMPLING = "accepted_rows_only"
STEP_BOUNDS = {1: 1.0, 4: 2.0}
TABLEAUX = {"euler": (1.0,), "rk4": (1 / 6, 1 / 3, 1 / 3, 1 / 6)}
ENERGY_ROUNDING = 64.0
STEP_ROUNDING = 2.5
EPS = float(np.finfo(np.float64).eps)

STATE_AXES = {
    "position": ["vertex_slot", "xyz"],
    "dissipated": ["vertex_slot"],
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


class MembraneState(NamedTuple):
    position: object
    dissipated: object
    bending_modulus: object
    gaussian_modulus: object
    spontaneous_curvature: object
    area_modulus: object
    preferred_area: object
    volume_modulus: object
    preferred_volume: object
    pressure_difference: object
    control_work: object
    energy_allowance: object


class MembraneLayout(NamedTuple):
    active: object  # [F] face mask (the runner's `active`)
    ids: object  # [F] positive local face codes
    vertex_active: object  # [V] bool
    vertex_ids: object  # [V] int64
    friction: object  # [V] float64
    faces: object  # [F, 3] int64
    face_image: object  # [F, 3, 2] float64
    edge_active: object  # [E] bool
    edge_ids: object  # [E] int64
    edges: object  # [E, 2] int64
    edge_image: object  # [E, 2] float64
    periods: object  # [2] float64
    closed: object  # [1] bool
    euler_characteristic: object  # [1] int64
    length_floor: object  # [1] float64
    angle_floor: object  # [1] float64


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
    topology: ms.Topology
    length_floor: object
    angle_floor: object
    friction: object
    stage_factors: object  # shape (4,) float64
    stage_weights: object  # shape (4,) float64
    stage_count: object  # scalar int64 (1 Euler, 4 RK4)
    step_bound: object  # scalar float64 (1.0 Euler, 2.0 RK4)


STATE_TYPE = MembraneState
LAYOUT_TYPE = MembraneLayout


def initial_values(spec):
    m, x = spec.model, spec.execution
    V, F, E = x.vertex_capacity, x.capacity, x.edge_capacity
    slot = {v.id: i for i, v in enumerate(m.vertices)}
    nv, nf = len(m.vertices), len(m.faces)
    extracted, chi = extract_edges(m)
    ne = len(extracted)

    position = np.zeros((V, 3), dtype=np.float64)
    position[:nv] = [v.position for v in m.vertices]
    friction = np.ones(V, dtype=np.float64)
    friction[:nv] = [v.friction for v in m.vertices]

    faces = np.zeros((F, 3), dtype=np.int64)
    face_image = np.zeros((F, 3, 2), dtype=np.float64)
    for i, f in enumerate(m.faces):
        faces[i] = [slot[vid] for vid in f.vertices]
        face_image[i] = f.image

    edges = np.zeros((E, 2), dtype=np.int64)
    edge_image = np.zeros((E, 2), dtype=np.float64)
    for i, (a, b, img) in enumerate(extracted):
        edges[i] = (a, b)
        edge_image[i] = img

    held = held_parameters(spec, spec.experiment.changes[0])
    state = MembraneState(
        position=position,
        dissipated=np.zeros(V, dtype=np.float64),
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
    periods = np.array(m.periods if m.periods is not None else (0.0, 0.0), dtype=np.float64)
    layout = MembraneLayout(
        active=np.arange(F) < nf,
        ids=np.where(np.arange(F) < nf, np.arange(1, F + 1), -1),
        vertex_active=np.arange(V) < nv,
        vertex_ids=np.where(np.arange(V) < nv, np.arange(1, V + 1), -1),
        friction=friction,
        faces=faces,
        face_image=face_image,
        edge_active=np.arange(E) < ne,
        edge_ids=np.where(np.arange(E) < ne, np.arange(1, E + 1), -1),
        edges=edges,
        edge_image=edge_image,
        periods=periods,
        closed=np.array([m.boundary_mode == "closed"], dtype=bool),
        euler_characteristic=np.array([chi], dtype=np.int64),
        length_floor=np.array([m.length_floor], dtype=np.float64),
        angle_floor=np.array([m.angle_floor], dtype=np.float64),
    )
    return state, layout


def topology(layout):
    return ms.Topology(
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


def parameters(spec, layout):
    is_euler = spec.execution.solver == "euler"
    factors = np.array(
        [0.0, 0.0, 0.0, 0.0] if is_euler else [0.5, 0.5, 1.0, 0.0], dtype=np.float64
    )
    weights = np.array(
        [1.0, 0.0, 0.0, 0.0] if is_euler else [1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0],
        dtype=np.float64,
    )
    stages = 1 if is_euler else 4
    return Parameters(
        topology=topology(layout),
        length_floor=layout.length_floor[0],
        angle_floor=layout.angle_floor[0],
        friction=layout.friction,
        stage_factors=factors,
        stage_weights=weights,
        stage_count=np.int64(stages),
        step_bound=np.float64(STEP_BOUNDS[stages]),
    )


def mechanics(state):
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


def rhs(state, p):
    """x' = F / eta and D_v' = |F_v|^2 / eta_v; parameters and ledgers are constant."""
    force = ms.forces(state.position, p.topology, mechanics(state))
    active = p.topology.vertex_active
    eta = jnp.where(active, p.friction, 1.0)
    zeros = jax.tree.map(jnp.zeros_like, state)
    return zeros._replace(
        position=jnp.where(active[:, None], force / eta[:, None], 0.0),
        dissipated=jnp.where(active, jnp.sum(force * force, axis=1) / eta, 0.0),
    )


def _finite_state(state):
    ok = jnp.array(True)
    for value in state:
        ok = ok & jnp.all(jnp.isfinite(value))
    return ok


def _eval_stage(pos, mech, p):
    """Single-geometry pass returning (valid, rate) for one trial configuration."""
    g = ms.geometry(pos, p.topology)
    ok = ms.domain_valid_from_geometry(g, pos, p.topology, p.length_floor, p.angle_floor)
    rate = ms.step_rate_bound_from_geometry(g, p.topology, mech, p.friction)
    return ok, rate, g


def _pos_dissipated_rhs(pos, mech, p):
    """(dx/dt, dD/dt) from a single jax.grad pass without building a full state tree."""
    force = ms.forces(pos, p.topology, mech)
    active = p.topology.vertex_active
    eta = jnp.where(active, p.friction, 1.0)
    dx = jnp.where(active[:, None], force / eta[:, None], 0.0)
    dd = jnp.where(active, jnp.sum(force * force, axis=1) / eta, 0.0)
    return dx, dd


def checked_step(state, dt, control, p, active):
    """One Euler or RK4 step with exact control-work booking and fail-closed refusal."""
    del active  # Masks come from p.topology.
    x, topo = state.position, p.topology
    old, new = mechanics(state), ms.Mechanics(*control)
    changed = jnp.array(False)
    for a, b in zip(old, new, strict=True):
        changed = changed | jnp.any(a != b)

    # Single start geometry reused across e_old, e_new, magnitude, domain_valid, and rate.
    ok0, r0, g0 = _eval_stage(x, new, p)
    b_new, g_new, a_new, v_new = ms.energy_terms_from_geometry(g0, topo, new)
    e_new = jnp.sum(b_new) + jnp.sum(g_new) + a_new + v_new
    b_old, g_old, a_old, v_old = ms.energy_terms_from_geometry(g0, topo, old)
    e_old = jnp.sum(b_old) + jnp.sum(g_old) + a_old + v_old
    magnitude = ms.energy_magnitude_from_geometry(g0, topo, new)
    work = jnp.where(changed, e_new - e_old, 0.0)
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
    ok = ok0 & _finite_state(start)

    stage_factors = jnp.asarray(p.stage_factors, dtype=jnp.float64)
    stage_weights = jnp.asarray(p.stage_weights, dtype=jnp.float64)

    def stage_slope(pos, valid):
        return jax.lax.cond(
            valid,
            lambda pos_: _pos_dissipated_rhs(pos_, new, p),
            lambda pos_: (jnp.zeros_like(pos_), jnp.zeros(pos_.shape[0], dtype=pos_.dtype)),
            pos,
        )

    def rk_body(idx, carry):
        pos_trial, acc_dx, acc_dd, ok_all, rate_max = carry
        factor = stage_factors[idx]
        weight = stage_weights[idx]
        ok_s, r_s = jax.lax.cond(
            idx == 0,
            lambda _: (ok0, r0),
            lambda pos_: _eval_stage(pos_, new, p)[:2],
            pos_trial,
        )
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

    init_carry = (
        x,
        jnp.zeros_like(x),
        jnp.zeros_like(start.dissipated),
        ok,
        r0,
    )
    _, acc_dx, acc_dd, ok, rate = jax.lax.fori_loop(0, p.stage_count, rk_body, init_carry)
    x_next = x + dt * acc_dx
    d_next = start.dissipated + dt * acc_dd

    ok_end, r_end, g_end = _eval_stage(x_next, new, p)
    ok = ok & ok_end & jnp.all(jnp.isfinite(d_next))
    rate = jnp.maximum(rate, r_end)
    ok = ok & (dt * rate <= p.step_bound)
    b_end, gs_end, a_end, v_end = ms.energy_terms_from_geometry(g_end, topo, new)
    e_end = jnp.sum(b_end) + jnp.sum(gs_end) + a_end + v_end
    ok = ok & (e_end <= e_new + ENERGY_ROUNDING * EPS * magnitude)
    dissipated = jnp.sum(d_next) - jnp.sum(start.dissipated)
    allowance = start.energy_allowance + dt * rate * dissipated
    ok = ok & jnp.all(jnp.isfinite(allowance))
    updated = start._replace(position=x_next, dissipated=d_next, energy_allowance=allowance)
    return jax.tree.map(lambda old_v, new_v: jnp.where(ok, new_v, old_v), state, updated), ok


def check_definition(spec):
    """Validate initial 3-D mesh geometry, outward orientation, angles, floors and Gauss-Bonnet."""
    state, layout = initial_values(spec)
    topo = topology(layout)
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
    if not ms.domain_valid(
        state.position, topo, layout.length_floor[0], layout.angle_floor[0], xp=np
    ):
        raise ConfigError(
            "Initial triangulated membrane geometry is outside the declared model domain "
            "(edge length floor, angle floor/obtuseness, normal conditioning, volume, or "
            "Gauss-Bonnet)"
        )


def check_steps(spec, steps, controls):
    """Observations on accepted boundaries; explicit step bound at the initial state."""
    from cells.execution.grid import EventGrid

    grid = EventGrid(spec)
    for t in spec.experiment.observation_times:
        try:
            grid.exact_index(t)
        except ConfigError as error:
            raise ConfigError(
                "Triangulated membrane observations must lie on accepted step boundaries"
            ) from error
    del controls
    if len(steps) == 0:
        return
    state, layout = initial_values(spec)
    topo = topology(layout)
    bound = STEP_BOUNDS[len(TABLEAUX[spec.execution.solver])]
    largest = float(np.max(steps))
    for change in spec.experiment.changes:
        held = held_parameters(spec, change)
        mech = ms.Mechanics(*(held[k] for k in Control._fields))
        rate = float(ms.step_rate_bound(state.position, topo, mech, layout.friction, xp=np))
        if not np.isfinite(rate) or largest * rate > bound:
            raise ConfigError(
                f"Step {largest} exceeds the {spec.execution.solver} bound at the initial state "
                f"(dt * rho = {largest * rate:.3g} > {bound})"
            )


def _row_values(position, mech, topo, length_floor, angle_floor):
    g = ms.geometry(position, topo)
    gb_target = ms.TWO_PI * jnp.asarray(topo.euler_characteristic, dtype=jnp.float64)
    return (
        ms.energy(position, topo, mech),
        ms.energy_magnitude(position, topo, mech),
        ms.domain_valid(position, topo, length_floor, angle_floor),
        jnp.abs(jnp.sum(g.angle_deficit) - gb_target),
        jnp.min(jnp.where(topo.edge_active, g.edge_length, jnp.inf)),
        jnp.min(jnp.where(topo.face_active, g.face_area, jnp.inf)),
    )


_rows = jax.jit(jax.vmap(_row_values, in_axes=(0, 0, None, None, None)))


def _on_cpu(values):
    return jax.device_put(values, jax.devices("cpu")[0])


def check_values(state, spec, steps=None):
    """Host checks of accepted rows (or one checkpoint): domain, padding, ledgers, invariants."""
    initial, layout = initial_values(spec)
    if np.asarray(state.position).ndim == 2:
        state = MembraneState(*(np.asarray(v)[None] for v in state))
    state = MembraneState(*(np.asarray(v) for v in state))
    rows = state.position.shape[0]
    if not all(np.isfinite(np.asarray(v)).all() for v in state):
        raise NumericalError("Non-finite membrane state; refused without repair")
    for name in MembraneState._fields:
        if np.asarray(getattr(state, name)).shape[1:] != np.asarray(getattr(initial, name)).shape:
            raise NumericalError(f"Membrane state {name} has the wrong shape")
    v = layout.vertex_active
    if (
        np.any(state.position[:, ~v] != 0.0)
        or np.any(state.dissipated[:, ~v] != 0.0)
        or np.any(state.bending_modulus[:, ~v] != 0.0)
        or np.any(state.gaussian_modulus[:, ~v] != 0.0)
        or np.any(state.spontaneous_curvature[:, ~v] != 0.0)
    ):
        raise NumericalError("Inactive vertex storage changed")

    topo = topology(layout)
    energy0 = float(ms.energy(initial.position, topo, mechanics(initial), xp=np))
    if rows <= 256:
        gb_target = ms.TWO_PI * float(topo.euler_characteristic)
        energy = np.empty(rows, dtype=np.float64)
        magnitude = np.empty(rows, dtype=np.float64)
        valid = np.empty(rows, dtype=bool)
        gb_err = np.empty(rows, dtype=np.float64)
        min_edge = np.empty(rows, dtype=np.float64)
        min_face = np.empty(rows, dtype=np.float64)
        lfloor, afloor = float(layout.length_floor[0]), float(layout.angle_floor[0])
        for i in range(rows):
            pos_i = state.position[i]
            mech_i = ms.Mechanics(*(getattr(state, k)[i] for k in MembraneState._fields[2:10]))
            g_i = ms.geometry(pos_i, topo, xp=np)
            b_i, gs_i, a_i, v_i = ms.energy_terms_from_geometry(g_i, topo, mech_i, xp=np)
            energy[i] = float(np.sum(b_i) + np.sum(gs_i) + a_i + v_i)
            magnitude[i] = float(ms.energy_magnitude_from_geometry(g_i, topo, mech_i, xp=np))
            valid[i] = bool(
                ms.domain_valid_from_geometry(g_i, pos_i, topo, lfloor, afloor, xp=np)
            )
            gb_err[i] = abs(float(np.sum(g_i.angle_deficit)) - gb_target)
            min_edge[i] = float(np.min(np.where(topo.edge_active, g_i.edge_length, np.inf)))
            min_face[i] = float(np.min(np.where(topo.face_active, g_i.face_area, np.inf)))
    else:
        with jax.default_device(jax.devices("cpu")[0]):
            mech = ms.Mechanics(
                *(_on_cpu(np.asarray(getattr(state, k))) for k in MembraneState._fields[2:10])
            )
            values = _rows(
                _on_cpu(np.asarray(state.position)),
                mech,
                _on_cpu(topo),
                _on_cpu(layout.length_floor[0]),
                _on_cpu(layout.angle_floor[0]),
            )
        energy, magnitude, valid, gb_err, min_edge, min_face = (np.asarray(a) for a in values)
    if not np.all(valid):
        raise NumericalError(
            "Membrane row outside the domain (edge/angle floor, area, normal conditioning, "
            "volume, or Gauss-Bonnet)"
        )
    if np.any(state.dissipated < 0.0) or np.any(np.diff(state.dissipated, axis=0) < 0.0):
        raise NumericalError("Dissipation ledger negative or decreasing")
    if np.any(state.energy_allowance < 0.0) or np.any(
        np.diff(state.energy_allowance, axis=0) < 0.0
    ):
        raise NumericalError("Energy allowance negative or decreasing")

    count = np.zeros(rows) if steps is None else np.asarray(steps, dtype=np.float64)
    dissipated = state.dissipated.sum(axis=1)
    work = state.control_work[:, 0]
    residual = energy + dissipated - work - energy0
    scale = abs(energy0) + np.abs(energy) + dissipated + np.abs(work) + magnitude
    rounding = (512.0 + STEP_ROUNDING * count) * EPS * scale
    if np.any(np.abs(residual) > state.energy_allowance[:, 0] + rounding):
        raise NumericalError("Energy balance E + D - W = E0 failed beyond its allowance")

    eta = layout.friction[:, None] * v[:, None]
    momentum = np.sum(eta * state.position, axis=1) - np.sum(eta * initial.position, axis=0)
    momentum_scale = np.maximum(np.sum(eta * np.abs(state.position), axis=1), 1.0)
    if np.any(
        np.abs(momentum) > (512.0 + STEP_ROUNDING * count[:, None]) * EPS * momentum_scale
    ):
        raise NumericalError("Friction-weighted vertex sum changed: net force not zero")

    denom = state.energy_allowance[:, 0] + rounding
    allowance_used = np.where(
        denom > 0.0, np.abs(residual) / np.where(denom > 0.0, denom, 1.0), 0.0
    )
    return {
        "max_energy_balance_residual": float(np.max(np.abs(residual))),
        "max_energy_balance_allowance_used": float(np.max(allowance_used)),
        "max_momentum_drift": float(np.max(np.abs(momentum))),
        "max_gauss_bonnet_error": float(np.max(gb_err)),
        "max_inverse_min_edge_length": float(1.0 / np.min(min_edge)),
        "max_inverse_min_face_area": float(1.0 / np.min(min_face)),
    }


def working_size(spec):
    x = spec.execution
    return 7 * x.vertex_capacity + 3 * x.capacity + 2 * x.edge_capacity + 32


@dataclass(frozen=True)
class Observations:
    """Accepted rows: raw state fields plus derived curvature, area, volume and energy readouts."""

    times: np.ndarray
    position: np.ndarray
    dissipated: np.ndarray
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
    bending_energy_density: np.ndarray
    total_area: np.ndarray
    volume: np.ndarray
    reduced_volume: np.ndarray
    energy: np.ndarray
    bending_energy: np.ndarray
    gaussian_energy: np.ndarray
    area_energy: np.ndarray
    volume_energy: np.ndarray
    max_force: np.ndarray
    dissipated_energy: np.ndarray
    total_control_work: np.ndarray
    energy_residual: np.ndarray


def _observe_row(position, mech, topo):
    g = ms.geometry(position, topo)
    bending, gaussian, area_e, volume_e = ms.energy_terms(position, topo, mech)
    force = ms.forces(position, topo, mech)
    va = topo.vertex_active
    safe_va = jnp.where(va & (g.vertex_area > 0.0), g.vertex_area, 1.0)
    bend_density = jnp.where(va, bending / safe_va, 0.0)
    red_vol = jnp.where(
        topo.closed,
        3.0 * jnp.sqrt(4.0 * jnp.pi) * g.volume / (g.total_area**1.5),
        jnp.nan,
    )
    return (
        g.vertex_area,
        0.5 * g.twice_mean_curvature,
        g.gaussian_curvature,
        bend_density,
        g.total_area,
        g.volume,
        red_vol,
        jnp.sum(bending),
        jnp.sum(gaussian),
        area_e,
        volume_e,
        jnp.max(jnp.linalg.norm(force, axis=1)),
    )


_observe = jax.jit(jax.vmap(_observe_row, in_axes=(0, 0, None)))


_forces_jit = jax.jit(ms.forces)


def observe_history(times, history, layout, requested, spec):
    times, requested = np.asarray(times), np.asarray(requested, dtype=np.float64)
    index = np.searchsorted(times, requested)
    if np.any(index >= len(times)) or np.any(times[np.minimum(index, len(times) - 1)] != requested):
        raise ConfigError("Triangulated membrane observations are read only at accepted rows")
    rows = MembraneState(*(np.asarray(v)[index] for v in history))
    layout = MembraneLayout(*(np.asarray(v) for v in layout))
    n_req = len(requested)
    if n_req == 0:
        x = spec.execution
        empty = np.zeros((0,), dtype=np.float64)
        empty_v = np.zeros((0, x.vertex_capacity), dtype=np.float64)
        return Observations(
            requested,
            *rows,
            empty_v,
            empty_v,
            empty_v,
            empty_v,
            *(empty for _ in range(12)),
        )
    topo = topology(layout)
    initial, _ = initial_values(spec)
    energy0 = float(ms.energy(initial.position, topo, mechanics(initial), xp=np))
    if n_req <= 32:
        nv = layout.vertex_active.shape[0]
        vertex_area = np.zeros((n_req, nv), dtype=np.float64)
        mean_curvature = np.zeros((n_req, nv), dtype=np.float64)
        gaussian_curvature = np.zeros((n_req, nv), dtype=np.float64)
        bend_density = np.zeros((n_req, nv), dtype=np.float64)
        total_area = np.zeros(n_req, dtype=np.float64)
        volume = np.zeros(n_req, dtype=np.float64)
        reduced_volume = np.zeros(n_req, dtype=np.float64)
        e_bend = np.zeros(n_req, dtype=np.float64)
        e_gauss = np.zeros(n_req, dtype=np.float64)
        e_area = np.zeros(n_req, dtype=np.float64)
        e_vol = np.zeros(n_req, dtype=np.float64)
        max_force = np.zeros(n_req, dtype=np.float64)
        va = topo.vertex_active
        with jax.default_device(jax.devices("cpu")[0]):
            topo_dev = _on_cpu(topo)
            for i in range(n_req):
                pos_i = rows.position[i]
                mech_i = ms.Mechanics(*(getattr(rows, k)[i] for k in MembraneState._fields[2:10]))
                g_i = ms.geometry(pos_i, topo, xp=np)
                b_i, gs_i, a_i, v_i = ms.energy_terms_from_geometry(g_i, topo, mech_i, xp=np)
                safe_va = np.where(va & (g_i.vertex_area > 0.0), g_i.vertex_area, 1.0)
                vertex_area[i] = g_i.vertex_area
                mean_curvature[i] = 0.5 * g_i.twice_mean_curvature
                gaussian_curvature[i] = g_i.gaussian_curvature
                bend_density[i] = np.where(va, b_i / safe_va, 0.0)
                total_area[i] = float(g_i.total_area)
                volume[i] = float(g_i.volume)
                reduced_volume[i] = (
                    float(3.0 * np.sqrt(4.0 * np.pi) * g_i.volume / (g_i.total_area**1.5))
                    if bool(topo.closed)
                    else np.nan
                )
                e_bend[i] = float(np.sum(b_i))
                e_gauss[i] = float(np.sum(gs_i))
                e_area[i] = float(a_i)
                e_vol[i] = float(v_i)
                f_i = np.asarray(_forces_jit(_on_cpu(pos_i), topo_dev, _on_cpu(mech_i)))
                max_force[i] = float(np.max(np.linalg.norm(f_i, axis=1)))
    else:
        with jax.default_device(jax.devices("cpu")[0]):
            mech = ms.Mechanics(*(_on_cpu(getattr(rows, k)) for k in MembraneState._fields[2:10]))
            values = [np.asarray(v) for v in _observe(_on_cpu(rows.position), mech, _on_cpu(topo))]
        (
            vertex_area,
            mean_curvature,
            gaussian_curvature,
            bend_density,
            total_area,
            volume,
            reduced_volume,
            e_bend,
            e_gauss,
            e_area,
            e_vol,
            max_force,
        ) = values
    energy = e_bend + e_gauss + e_area + e_vol
    dissipated = rows.dissipated.sum(axis=1)
    work = rows.control_work[:, 0]
    return Observations(
        times=requested,
        position=rows.position,
        dissipated=rows.dissipated,
        bending_modulus=rows.bending_modulus,
        gaussian_modulus=rows.gaussian_modulus,
        spontaneous_curvature=rows.spontaneous_curvature,
        area_modulus=rows.area_modulus,
        preferred_area=rows.preferred_area,
        volume_modulus=rows.volume_modulus,
        preferred_volume=rows.preferred_volume,
        pressure_difference=rows.pressure_difference,
        control_work=rows.control_work,
        energy_allowance=rows.energy_allowance,
        vertex_area=vertex_area,
        mean_curvature=mean_curvature,
        gaussian_curvature=gaussian_curvature,
        bending_energy_density=bend_density,
        total_area=total_area,
        volume=volume,
        reduced_volume=reduced_volume,
        energy=energy,
        bending_energy=e_bend,
        gaussian_energy=e_gauss,
        area_energy=e_area,
        volume_energy=e_vol,
        max_force=max_force,
        dissipated_energy=dissipated,
        total_control_work=work,
        energy_residual=energy + dissipated - work - energy0,
    )


def summarize(history, diagnostics, spec):
    del history
    m = spec.model
    edges, chi = extract_edges(m)
    return {
        "claim_scope": (
            "overdamped 3-D Helfrich triangulated membrane mechanics on a fixed topology in "
            "reduced units (CPU float64 only); no edge flips, fission, fusion, noise, or "
            "electrophysiology coupling; development scope"
        ),
        "model_id": MODEL_ID,
        "boundary_mode": m.boundary_mode,
        "solver": spec.execution.solver,
        "state_axes": STATE_AXES,
        "vertices": len(m.vertices),
        "edges": len(edges),
        "faces": len(m.faces),
        "euler_characteristic": chi,
        **diagnostics,
    }
