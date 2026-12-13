"""Operator cells.operator.ideal_osmosis_linear_compliance_water@1: osmotic water and compliant volumes.

The law, its Heun half-steps at frozen amounts and its ledgers, moved here unchanged
from cells.model.resolved_pump_water@1 (models/surface_pump_water.py, now a thin composition;
docs/PUMP_WATER_MODEL.md). Water is numerics/osmotic_water.LAW_ID on the
membranes: the flow across a patch is Q = 1e15 A Lp a (psi_cell - psi_outside) pL/s
with psi = P - Pi, Pi = R T (sum of declared amounts + neutral impermeants) / V and
P = K (V / Vref - 1) + P0. Finite nodes change volume; a held bath keeps its volume
and composition, so its water potential is fixed and the water it exchanges is
booked as supply, with the work 1e-3 psi_b dS. W_h advances the volumes at frozen
amounts by Heun's method (explicit trapezoid); each water step refuses itself if
dt times the water relaxation rate at its actual state exceeds
MAX_WATER_RELAXATION_PER_STEP.

Contract (operators/contract.py):
* owned state: the volume increments, water transfers, water heat, bath supply and
  bath water work;
* view: the current cell and outside volumes as @3's ``volume`` and
  ``extracellular_volume``; the view follows the split, so @3's domain is evaluated
  at the current volumes and re-checked at the step end. ``membrane_area`` is a current
  split read (door S): when no operator changes it the bound conductance ``1e15 A0 Lp``
  runs unchanged; when ``cells.operator.membrane_entity_state@1`` provides a live area
  the conductance scales dynamically as ``1e15 A(t) Lp``;
* buffered osmolarity (FR-65/FR-73 Phase A2, opt-in ``buffered_osmolarity: true``):
  beside ``cells.kind.rapid_proton_buffer@1`` or ``cells.binding.rapid_binding@1``,
  computes exact envelope-theorem ``Pi_buf`` and volume-gauge ``Psi_cell(n; V0 -> V)``
  via ``cells.numerics.buffered_volume_gauge`` without double-counting bound complexes;
* accepted writes: the cell volume increments, which a later operator may set at its
  events (cells.operator.scheduled_cell_replacement@2) with removed and supplied volumes booked in the
  local and total water ledgers; node_free_energy_pJ is water's endpoint free energy per
  node, whose change such a writer books (docs/PUMP_COMPOSITE_V2_DESIGN.md §2);
* parts: a split process (Heun half-steps, heun_frozen_amount_water@1); under RK4
  its rates join the coupled right-hand side;
* ledgers: its four water ledgers (cell, outside and total water, bath work) with
  their floors and rounding allowances, and the dilution, elastic, heat and bath
  work terms of the energy ledger;
* refusal: a volume at its bound at any water stage or step end, dt x the water
  relaxation rate above 0.05, a water availability outside [0, 1], and @3's
  explicit bounds at the declared minimum volumes.
"""

from bisect import bisect_right
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from types import MappingProxyType
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from cells.definitions import pump_composite_spec as composite_spec
from cells.definitions import surface_pump_spec as first_spec
from cells.definitions import surface_pump_v3_spec as ionic_spec
from cells.definitions import surface_pump_water_spec as water_spec
from cells.definitions.specs import ConfigError
from cells.laws.electrochemistry import R
from cells.models import surface_pump as first
from cells.models import surface_pump_v2 as second
from cells.models import surface_pump_v3 as ionic
from cells.numerics import buffered_volume_gauge as bvg
from cells.numerics import osmotic_water as water
from cells.numerics.extracellular_field import scatter
from cells.numerics.species_sums import entity_sum, species_sum
from cells.operators.contract import Operator, Read

LAW_ID = water.LAW_ID
EXPLICIT_STEP_BOUND = ionic.EXPLICIT_STEP_BOUND
physical_amounts = ionic.physical_amounts

# ------------------------------------------------------------------ the water law
WATER_STEP_ID = "heun_frozen_amount_water@1"


# dt x (water relaxation rate) per step; physiological values give 1e-5-2e-3 at 1 ms.
MAX_WATER_RELAXATION_PER_STEP = 0.05


VOLUME_ATOL_PL = 2e-12  # Fixed floor of the water ledgers (plus the per-step rounding).


WORK_ATOL_PJ = 3e-12  # Fixed floor of the bath water-work ledger (the family's work floor).


WATER_STATE_AXES = {
    "volume_increment_pL": ["cell_slot"],
    "extracellular_volume_increment_pL": ["extracellular_slot"],  # Finite nodes only.
    "water_transferred_pL": ["membrane_slot"],  # Cell to outside positive.
    "water_dissipated_energy_pJ": ["membrane_slot"],
    "bath_water_supplied_pL": ["extracellular_slot"],  # Into the system; baths only.
    "bath_water_work_pJ": ["extracellular_slot"],
}


WATER_LAYOUT_FIELDS = (
    *("water_" + k for k in water.Parameters._fields),
    "water_bath",
    "water_bath_potential_Pa",
)


@dataclass(frozen=True)
class BufferedWater(water_spec.Water):
    """Opt-in buffered-osmolarity water declaration (FR-65/FR-73 Phase A2).

    Default definitions without ``buffered_osmolarity: true`` remain plain ``water_spec.Water``
    instances so existing refusal tests and D148 static-absence guarantees stay untouched.
    """

    buffered_osmolarity: bool = True


def _has_v1_buffer(p):
    """Static: layout carries monoprotic ``cells.kind.rapid_proton_buffer@1`` fields."""
    return "proton_buffer_rows" in type(p)._fields


def _has_general_buffer(p):
    """Static: layout carries general ``cells.binding.rapid_binding@1`` fields."""
    return "binding_rows" in type(p)._fields


def _has_buffer(p):
    """Static: layout carries any rapid-binding buffer closure."""
    return _has_v1_buffer(p) or _has_general_buffer(p)


def _has_dynamic_area(p, view):
    """Static/identity dispatch: True only when ``view`` provides a dynamic ``membrane_area``."""
    return view is not None and view.membrane_area is not p.membrane_area


def water_parameters(p):
    return water.Parameters(*(getattr(p, "water_" + k) for k in water.Parameters._fields))


def _water_parameters(p, view=None, *, xp=jnp):
    """Bound water parameters, with conductance rescaled to ``view.membrane_area`` when dynamic."""
    q = water_parameters(p)
    if not _has_dynamic_area(p, view):
        return q
    safe_a0 = xp.where(p.membrane_active, p.membrane_area, 1.0)
    scale = xp.where(p.membrane_active, view.membrane_area / safe_a0, 0.0)
    return q._replace(conductance_pL_per_Pa_s=q.conductance_pL_per_Pa_s * scale)


def _buffered_setup(amount_fmol, imperm_fmol, active_mask, p, *, xp):
    """Build ``(bp, n_eff, n_imp_eff, buffered_mask, nonmember_ok)`` from ``p``'s closure layout.

    Supports arbitrary per-node binder membership masks (``proton_buffer_member`` /
    ``binding_member``): binder rows that are inactive traces at a buffered node are zeroed in
    ``n_eff[bind_idx]`` and moved into ``n_imp_eff`` so they contribute once as unheld ideal
    solutes to both ``Pi_buf`` and ``Psi_cell`` without spurious binding.
    """
    n_arr = xp.asarray(amount_fmol, dtype=xp.float64)
    n_imp = xp.asarray(imperm_fmol, dtype=xp.float64)
    active = xp.asarray(active_mask, dtype=bool)
    s_cnt = n_arr.shape[0]
    species = xp.arange(s_cnt, dtype=xp.int64)

    if _has_v1_buffer(p):
        rows = xp.asarray(p.proton_buffer_rows, dtype=xp.int64)
        lig_idx = rows[:1]
        bind_idx = rows[1:]
        b_cnt = bind_idx.shape[0]
        u_cnt = s_cnt - (1 + b_cnt)
        is_closure = xp.any(species[:, None] == rows[None, :], axis=1)
        unheld_idx = (
            np.flatnonzero(~is_closure).astype(np.int64)
            if xp is np
            else jnp.nonzero(~is_closure, size=u_cnt)[0].astype(jnp.int64)
        )
        member = xp.asarray(p.proton_buffer_member, dtype=bool) & active[None, :]
        buffered = xp.any(member, axis=0)
        n_b_raw = n_arr[bind_idx]
        nonmember_ok = xp.all(
            xp.where(member, True, xp.isfinite(n_b_raw) & (n_b_raw >= 0.0)), axis=0
        )
        n_b_masked = xp.where(member, n_b_raw, 0.0)
        if xp is np:
            n_eff = n_arr.copy()
            n_eff[bind_idx] = n_b_masked
        else:
            n_eff = n_arr.at[bind_idx].set(n_b_masked)
        n_nonmember = species_sum(
            xp.where(member, 0.0, xp.where(xp.isfinite(n_b_raw) & (n_b_raw >= 0.0), n_b_raw, 0.0)),
            xp=xp,
        )
        n_imp_eff = n_imp + n_nonmember
        bp = bvg.BufferedVolumeParams(
            is_general=False,
            lig_idx=lig_idx,
            bind_idx=bind_idx,
            unheld_idx=unheld_idx,
            k_mM=xp.asarray(p.proton_buffer_k_mM, dtype=xp.float64),
            log_beta=xp.zeros((0, 0), dtype=xp.float64),
            counts=xp.zeros((0, 0, 0), dtype=xp.float64),
            present=xp.zeros((0, 0), dtype=bool),
            comp_l=xp.zeros((0, 0), dtype=xp.float64),
            comp_b=xp.zeros((0, 0), dtype=xp.float64),
            margin_vertices=None,
        )
        return bp, n_eff, n_imp_eff, buffered, nonmember_ok

    rows = xp.asarray(p.binding_rows, dtype=xp.int64)
    nl = p.binding_held.shape[0]
    nb = p.binding_member.shape[0]
    lig_idx = rows[:nl]
    bind_idx = rows[nl:]
    u_cnt = s_cnt - (nl + nb)
    is_closure = xp.any(species[:, None] == rows[None, :], axis=1)
    unheld_idx = (
        np.flatnonzero(~is_closure).astype(np.int64)
        if xp is np
        else jnp.nonzero(~is_closure, size=u_cnt)[0].astype(jnp.int64)
    )
    member = xp.asarray(p.binding_member, dtype=bool) & active[None, :]
    held = xp.asarray(p.binding_held, dtype=bool) & active[None, :]
    buffered = xp.any(held, axis=0)
    n_b_raw = n_arr[bind_idx]
    nonmember_ok = xp.all(
        xp.where(member, True, xp.isfinite(n_b_raw) & (n_b_raw >= 0.0)), axis=0
    )
    n_b_masked = xp.where(member, n_b_raw, 0.0)
    if xp is np:
        n_eff = n_arr.copy()
        n_eff[bind_idx] = n_b_masked
        comp_l = np.zeros((nl, nl), dtype=np.float64)
        comp_l[0, :] = 1.0
        comp_b = np.zeros((nl, nb), dtype=np.float64)
        comp_b[0, :] = 1.0
    else:
        n_eff = n_arr.at[bind_idx].set(n_b_masked)
        comp_l = jnp.zeros((nl, nl), dtype=jnp.float64).at[0, :].set(1.0)
        comp_b = jnp.zeros((nl, nb), dtype=jnp.float64).at[0, :].set(1.0)
    n_nonmember = species_sum(
        xp.where(member, 0.0, xp.where(xp.isfinite(n_b_raw) & (n_b_raw >= 0.0), n_b_raw, 0.0)),
        xp=xp,
    )
    n_imp_eff = n_imp + n_nonmember
    bp = bvg.BufferedVolumeParams(
        is_general=True,
        lig_idx=lig_idx,
        bind_idx=bind_idx,
        unheld_idx=unheld_idx,
        k_mM=xp.zeros((0,), dtype=xp.float64),
        log_beta=xp.asarray(p.binding_log_beta, dtype=xp.float64),
        counts=xp.asarray(p.binding_counts, dtype=xp.float64),
        present=xp.asarray(p.binding_present, dtype=bool),
        comp_l=comp_l,
        comp_b=comp_b,
        margin_vertices=xp.asarray(p.binding_margin_vertices, dtype=xp.float64),
    )
    return bp, n_eff, n_imp_eff, buffered, nonmember_ok


def _buffered_osmotic_pressure_Pa(amount_fmol, volume_pL, temperature_K, imperm_fmol, active_mask, p, *, xp):
    """Exact per-node osmotic pressure ``Pi_buf`` (Pa) on buffered nodes and ideal ``Pi`` on
    unbuffered active nodes, returning ``(pi_Pa [M], ok [M])``."""
    active = xp.asarray(active_mask, dtype=bool)
    n_arr = xp.asarray(amount_fmol, dtype=xp.float64)
    n_imp = xp.asarray(imperm_fmol, dtype=xp.float64)
    vol = xp.asarray(volume_pL, dtype=xp.float64)
    bp, n_eff, n_imp_eff, buffered, nonmember_ok = _buffered_setup(
        n_arr, n_imp, active, p, xp=xp
    )
    buf_mask = active & buffered
    unbuf_mask = active & ~buffered
    pi_buf, ok_buf = bvg.buffered_osmotic_pressure_Pa(
        n_eff, vol, temperature_K, bp, n_imp_m=n_imp_eff, active_mask=buf_mask, xp=xp
    )
    ok_buf = ok_buf & xp.where(buf_mask, nonmember_ok, True)
    safe_v = xp.where(unbuf_mask & (vol > 0.0), vol, 1.0)
    n_unbuf = xp.where(unbuf_mask[None, :], n_arr, 0.0)
    imp_unbuf = xp.where(unbuf_mask, n_imp, 0.0)
    pi_unbuf = R * temperature_K * (species_sum(n_unbuf, xp=xp) + imp_unbuf) / safe_v
    unbuf_in_ok = (
        xp.isfinite(vol)
        & (vol > 0.0)
        & xp.all(xp.isfinite(n_unbuf) & (n_unbuf >= 0.0), axis=0)
        & xp.isfinite(imp_unbuf)
        & (imp_unbuf >= 0.0)
        & xp.isfinite(pi_unbuf)
        & (pi_unbuf >= 0.0)
    )
    ok_unbuf = xp.where(unbuf_mask, unbuf_in_ok, True)
    ok = ok_buf & ok_unbuf
    pi = xp.where(buf_mask, pi_buf, xp.where(unbuf_mask, pi_unbuf, 0.0))
    return xp.where(active & ok, pi, 0.0), ok


def _buffered_volume_change_pJ(
    amount_fmol, v0_pL, v1_pL, temperature_K, imperm_fmol, finite_mask, p, *, xp
):
    """Exact per-node volume-gauge free-energy change ``Psi(n; V0 -> V1)`` (pJ) on finite nodes
    (buffered via ``buffered_volume_change_pJ``, unbuffered via ideal ``-RT N_tot log(V1/V0)``),
    returning ``(psi_pJ [M], mag_pJ [M], ok [M])``."""
    finite = xp.asarray(finite_mask, dtype=bool)
    n_arr = xp.asarray(amount_fmol, dtype=xp.float64)
    n_imp = xp.asarray(imperm_fmol, dtype=xp.float64)
    v0 = xp.asarray(v0_pL, dtype=xp.float64)
    v1 = xp.asarray(v1_pL, dtype=xp.float64)
    bp, n_eff, n_imp_eff, buffered, nonmember_ok = _buffered_setup(
        n_arr, n_imp, finite, p, xp=xp
    )
    buf_mask = finite & buffered
    unbuf_mask = finite & ~buffered
    psi_buf, mag_buf, ok_buf = bvg.buffered_volume_change_pJ(
        n_eff, v0, v1, temperature_K, bp, n_imp_m=n_imp_eff, active_mask=buf_mask, xp=xp
    )
    ok_buf = ok_buf & xp.where(buf_mask, nonmember_ok, True)
    vol_ok = xp.isfinite(v0) & (v0 > 0.0) & xp.isfinite(v1) & (v1 > 0.0)
    safe_v0 = xp.where(unbuf_mask & vol_ok, v0, 1.0)
    safe_v1 = xp.where(unbuf_mask & vol_ok, v1, 1.0)
    dv = safe_v1 - safe_v0
    near_one = xp.abs(dv) < 0.5 * safe_v0
    log_sig = xp.where(
        near_one,
        xp.log1p(xp.where(near_one, dv / safe_v0, 0.0)),
        xp.log(safe_v1) - xp.log(safe_v0),
    )
    n_unbuf = xp.where(unbuf_mask[None, :], n_arr, 0.0)
    imp_unbuf = xp.where(unbuf_mask, n_imp, 0.0)
    rt = 1e-3 * R * temperature_K
    psi_unbuf = -rt * (species_sum(n_unbuf, xp=xp) + imp_unbuf) * log_sig
    mag_unbuf = (
        rt * (species_sum(xp.abs(n_unbuf), xp=xp) + xp.abs(imp_unbuf)) * xp.abs(log_sig)
    )
    ok_unbuf = xp.where(
        unbuf_mask,
        vol_ok
        & xp.all(xp.isfinite(n_unbuf) & (n_unbuf >= 0.0), axis=0)
        & xp.isfinite(imp_unbuf)
        & (imp_unbuf >= 0.0)
        & xp.isfinite(psi_unbuf),
        True,
    )
    ok = ok_buf & ok_unbuf
    psi = xp.where(buf_mask, psi_buf, xp.where(unbuf_mask, psi_unbuf, 0.0))
    mag = xp.where(buf_mask, mag_buf, xp.where(unbuf_mask, mag_unbuf, 0.0))
    return psi, mag, ok


def _buffered_edge_exchange(volume_pL, amount_fmol, availability, q, p, *, xp=np):
    """Buffered counterpart of ``water.edge_exchange`` using exact envelope-theorem ``Pi_buf``."""
    volume = xp.where(q.active, volume_pL, 1.0)
    osmotic, ok = _buffered_osmotic_pressure_Pa(
        amount_fmol, volume, q.temperature_K, q.impermeant_amount_fmol, q.active, p, xp=xp
    )
    extension = volume - q.reference_volume_pL
    hydrostatic = xp.where(
        q.active,
        q.bulk_modulus_Pa * extension / q.reference_volume_pL + q.pressure_offset_Pa,
        0.0,
    )
    potential = hydrostatic - osmotic
    drive = potential[q.sender] - potential[q.receiver]
    flow = xp.where(
        q.edge_active, water.hydraulic_flow(q.conductance_pL_per_Pa_s, availability, drive), 0.0
    )
    edges = water.EdgeValues(osmotic, hydrostatic, potential, flow, water.hydraulic_heat(1e-3, flow, drive))
    return edges, ok


def volumes(state, p, *, xp=jnp):
    """Current node volumes (pL), cells then outside slots; baths stay nominal."""
    return xp.concatenate(
        (
            p.volume + state.volume_increment_pL,
            p.extracellular_volume + state.extracellular_volume_increment_pL,
        )
    )


def amounts(state, p, *, xp=jnp):
    return xp.concatenate(physical_amounts(state, p), axis=-1)


def finite_nodes(p, *, xp=jnp):
    """Water nodes whose volume evolves: active cells and active non-bath outside nodes."""
    n = p.active.size
    return p.water_active & ~xp.concatenate((xp.zeros(n, dtype=bool), p.water_bath))


class WaterRates(NamedTuple):
    cell: object  # dV/dt of cells (pL/s)
    outside: object  # dV/dt of finite outside nodes; zero at baths
    flow: object  # Membrane flow, cell to outside positive (pL/s)
    heat: object  # Membrane water dissipation (pJ/s)
    supply: object  # Water baths supply to the system (pL/s)
    work: object  # Bath water work, 1e-3 psi_b supply (pJ/s)
    edges: object  # osmotic_water.EdgeValues


def _water_rates_with_ok(state, availability, p, *, view=None, xp=jnp):
    """(WaterRates, ok_or_None): volume rates at frozen amounts plus buffered equilibrium ok."""
    q = _water_parameters(p, view, xp=xp)
    if _has_buffer(p):
        e, ok_buf = _buffered_edge_exchange(
            volumes(state, p, xp=xp), amounts(state, p, xp=xp), availability, q, p, xp=xp
        )
        ok = xp.all(xp.where(q.active, ok_buf, True))
    else:
        e = water.edge_exchange(
            volumes(state, p, xp=xp), amounts(state, p, xp=xp), availability, q, xp=xp
        )
        ok = None
    flow = e.edge_flow_pL_s
    cell = -scatter(flow, p.volume, (p.membrane_cell,), xp=xp)
    into = scatter(flow, p.extracellular_volume, (p.membrane_outside,), xp=xp)
    supply = xp.where(p.water_bath, -into, 0.0)
    rates = WaterRates(
        cell,
        xp.where(p.water_bath, 0.0, into),
        flow,
        e.edge_dissipation_pJ_s,
        supply,
        1e-3 * p.water_bath_potential_Pa * supply,
        e,
    )
    return rates, ok


def water_rates(state, availability, p, *, view=None, xp=jnp):
    """Volume rates at frozen amounts; a bath's exchange is supply, not volume change."""
    return _water_rates_with_ok(state, availability, p, view=view, xp=xp)[0]


def _water_rate_from_osmotic(osm_slope, availability, q, p, *, xp):
    slope = xp.where(
        finite_nodes(p, xp=xp),
        q.bulk_modulus_Pa / q.reference_volume_pL + osm_slope,
        0.0,
    )
    edge = xp.where(
        q.edge_active,
        q.conductance_pL_per_Pa_s * availability * (slope[q.sender] + slope[q.receiver]),
        0.0,
    )
    nodes = scatter(edge, slope, (q.sender,), xp=xp) + scatter(edge, slope, (q.receiver,), xp=xp)
    return xp.max(nodes, initial=0.0)


def water_rate(state, availability, p, *, view=None, xp=jnp):
    """Gershgorin rate (1/s) of the volume relaxation at the actual state, amounts frozen.

    d(psi)/dV = K / Vref - d(Pi)/dV at finite nodes (a bath's volume is fixed), bounded above by
    K / Vref + Pi_buf / V (exact upper bound since H = diag(x) + sum T_b Cov_b >= diag(x));
    unbuffered worlds evaluate the exact original K / Vref + R T N / V^2 expression.
    """
    q = _water_parameters(p, view, xp=xp)
    volume = xp.where(q.active, volumes(state, p, xp=xp), 1.0)
    if _has_buffer(p):
        pi_buf, ok = _buffered_osmotic_pressure_Pa(
            amounts(state, p, xp=xp),
            volume,
            q.temperature_K,
            q.impermeant_amount_fmol,
            q.active,
            p,
            xp=xp,
        )
        osm_slope = xp.where(ok, pi_buf / volume, xp.inf)
        return _water_rate_from_osmotic(osm_slope, availability, q, p, xp=xp)
    total = species_sum(amounts(state, p, xp=xp), xp=xp) + q.impermeant_amount_fmol
    slope = xp.where(
        finite_nodes(p, xp=xp),
        q.bulk_modulus_Pa / q.reference_volume_pL + R * q.temperature_K * total / volume**2,
        0.0,
    )
    edge = xp.where(
        q.edge_active,
        q.conductance_pL_per_Pa_s * availability * (slope[q.sender] + slope[q.receiver]),
        0.0,
    )
    nodes = scatter(edge, slope, (q.sender,), xp=xp) + scatter(edge, slope, (q.receiver,), xp=xp)
    return xp.max(nodes, initial=0.0)


def water_control_valid(availability, p, *, xp=jnp):
    return (
        xp.all(xp.isfinite(availability))
        & xp.all((availability >= 0) & (availability <= 1))
        & xp.all(xp.where(p.membrane_active, True, availability == 0))
    )


def _water_domain_valid_core(state, p, q, view, *, xp):
    """Domain validity excluding the buffered equilibrium check (shared with buffered water_step)."""
    vols = volumes(state, p, xp=xp)
    amts = amounts(state, p, xp=xp)
    valid = water.domain_valid(vols, amts, q, xp=xp)
    if _has_dynamic_area(p, view):
        area = view.membrane_area
        valid &= xp.all(xp.where(p.membrane_active, xp.isfinite(area) & (area > 0.0), True))
    route = p.membrane_active & (q.conductance_pL_per_Pa_s > 0)
    masks = (
        p.active,
        p.outside_active & ~p.water_bath,
        route,
        route,
        p.water_bath,
        p.water_bath,
    )
    for name, mask in zip(WATER_STATE_AXES, masks, strict=True):
        value = getattr(state, name)
        valid &= xp.all(xp.isfinite(value)) & xp.all(xp.where(mask, True, value == 0))
    return valid, vols, amts


def water_domain_valid(state, p, *, view=None, xp=jnp):
    """Volumes strictly inside their bounds, water fields zero where they have no owner."""
    q = _water_parameters(p, view, xp=xp)
    valid, vols, amts = _water_domain_valid_core(state, p, q, view, xp=xp)
    if _has_buffer(p):
        _, ok_buf = _buffered_osmotic_pressure_Pa(
            amts,
            xp.where(q.active, vols, 1.0),
            q.temperature_K,
            q.impermeant_amount_fmol,
            q.active,
            p,
            xp=xp,
        )
        valid &= xp.all(xp.where(q.active, ok_buf, True))
    return valid


def _advance(state, h, r, p):
    """Water fields + h * rates (amounts untouched); the bath work is booked from supply."""
    supplied = h * r.supply
    return state._replace(
        volume_increment_pL=state.volume_increment_pL + h * r.cell,
        extracellular_volume_increment_pL=state.extracellular_volume_increment_pL + h * r.outside,
        water_transferred_pL=state.water_transferred_pL + h * r.flow,
        water_dissipated_energy_pJ=state.water_dissipated_energy_pJ + h * r.heat,
        bath_water_supplied_pL=state.bath_water_supplied_pL + supplied,
        bath_water_work_pJ=state.bath_water_work_pJ + 1e-3 * p.water_bath_potential_Pa * supplied,
    )


def water_step(state, h, availability, p, *, view=None, xp=jnp):
    """Heun's method for the volumes over h at frozen amounts: (state, valid)."""
    if not _has_buffer(p):
        valid = water_domain_valid(state, p, view=view, xp=xp)
        valid &= (
            2 * h * water_rate(state, availability, p, view=view, xp=xp)
            <= MAX_WATER_RELAXATION_PER_STEP
        )
        start = water_rates(state, availability, p, view=view, xp=xp)
        predicted = _advance(state, h, start, p)
        valid &= water_domain_valid(predicted, p, view=view, xp=xp)
        end = water_rates(predicted, availability, p, view=view, xp=xp)
        mean = WaterRates(*(0.5 * (a + b) for a, b in zip(start[:-1], end[:-1], strict=True)), None)
        new = _advance(state, h, mean, p)
        valid &= water_domain_valid(new, p, view=view, xp=xp)
        return new, valid
    # Buffered path: reuse stage Pi_buf and equilibrium validity across domain/rate/rates (2 solves
    # per Heun half-step instead of 6).
    q = _water_parameters(p, view, xp=xp)
    valid, vols0, _ = _water_domain_valid_core(state, p, q, view, xp=xp)
    start, ok_start = _water_rates_with_ok(state, availability, p, view=view, xp=xp)
    valid &= ok_start
    safe_v0 = xp.where(q.active & (vols0 > 0.0), vols0, 1.0)
    osm_slope = xp.where(ok_start, start.edges.osmotic_pressure_Pa / safe_v0, xp.inf)
    rate = _water_rate_from_osmotic(osm_slope, availability, q, p, xp=xp)
    valid &= 2 * h * rate <= MAX_WATER_RELAXATION_PER_STEP
    predicted = _advance(state, h, start, p)
    pred_ok, _, _ = _water_domain_valid_core(predicted, p, q, view, xp=xp)
    end, ok_end = _water_rates_with_ok(predicted, availability, p, view=view, xp=xp)
    valid &= pred_ok & ok_end
    mean = WaterRates(*(0.5 * (a + b) for a, b in zip(start[:-1], end[:-1], strict=True)), None)
    new = _advance(state, h, mean, p)
    new_ok, _, _ = _water_domain_valid_core(new, p, q, view, xp=xp)
    valid &= new_ok
    return new, valid


def water_energy_rate(w, p, *, xp=jnp):
    """d(F_mix + U)/dt from volume change at frozen amounts, plus heat, minus bath work."""
    rate = xp.concatenate((w.cell, w.outside))
    e = w.edges
    return (
        1e-3
        * entity_sum((e.hydrostatic_pressure_Pa - e.osmotic_pressure_Pa) * rate, axis=None, xp=xp)
        + entity_sum(w.heat, axis=None, xp=xp)
        - entity_sum(w.work, axis=None, xp=xp)
    )


# Row checks. @3's checks are @3's own functions and tuples (surface_pump.checked_rows
# and surface_pump_checks.row_checks with @3's balances, magnitudes, bounds and
# dissipation fields), so whatever @3's checks become applies here unchanged; the
# water ledgers and the water heat are checked after them.
WATER_LEDGERS = ("water_local", "water_outside", "water_total", "bath_water_work")


WATER_DIAGNOSTICS = (
    "cell_water_balance_error_pL",
    "outside_water_balance_error_pL",
    "global_water_balance_error_pL",
    "bath_water_work_error_pJ",
)


WATER_LEDGER_MESSAGE = "Resolved pump water accounting failed: "


def water_ledgers(state, p, *, xp):
    """Volume, water and work ledgers plus the water terms of the energy ledger."""
    q = water_parameters(p)
    dv, dve = state.volume_increment_pL, state.extracellular_volume_increment_pL
    moved, supplied = state.water_transferred_pL, state.bath_water_supplied_pL
    into = scatter(moved, dve, (p.membrane_outside,), xp=xp)
    local = xp.where(p.active, dv + scatter(moved, dv, (p.membrane_cell,), xp=xp), 0.0)
    outside = xp.where(p.outside_active, xp.where(p.water_bath, supplied + into, dve - into), 0.0)
    total = (
        entity_sum(dv, axis=None, xp=xp)
        + entity_sum(dve, axis=None, xp=xp)
        - entity_sum(supplied, axis=None, xp=xp)
    )
    work = state.bath_water_work_pJ - 1e-3 * p.water_bath_potential_Pa * supplied
    # Endpoint free-energy terms. F_mix(N, V) - F_mix(N, V0) = -RT N_tot log(V/V0)
    # at the current amounts (the ionic term already holds F(N, V0) - F(N0, V0)),
    # and the exact quadratic elastic energy U(V) - U(V0).
    finite = finite_nodes(p, xp=xp)
    initial = xp.concatenate((p.volume, p.extracellular_volume))
    delta = xp.concatenate((dv, dve))
    if _has_buffer(p):
        psi_node, _, ok_buf = _buffered_volume_change_pJ(
            amounts(state, p, xp=xp),
            initial,
            initial + delta,
            q.temperature_K,
            q.impermeant_amount_fmol,
            finite,
            p,
            xp=xp,
        )
        dilution = entity_sum(
            xp.where(finite, xp.where(ok_buf, psi_node, xp.nan), 0.0), axis=None, xp=xp
        )
    else:
        total_osmolytes = species_sum(amounts(state, p, xp=xp), xp=xp) + q.impermeant_amount_fmol
        ratio = xp.where(finite, delta / initial, 0.0)
        dilution = (
            -1e-3
            * R
            * q.temperature_K
            * entity_sum(xp.where(finite, total_osmolytes * xp.log1p(ratio), 0.0), axis=None, xp=xp)
        )
    stiffness = xp.where(finite, q.bulk_modulus_Pa / q.reference_volume_pL, 0.0)
    pressure = xp.where(
        finite, stiffness * (initial - q.reference_volume_pL) + q.pressure_offset_Pa, 0.0
    )
    elastic = 1e-3 * entity_sum(pressure * delta + 0.5 * stiffness * delta**2, axis=None, xp=xp)
    energy = (
        dilution
        + elastic
        + entity_sum(state.water_dissipated_energy_pJ, axis=None, xp=xp)
        - entity_sum(state.bath_water_work_pJ, axis=None, xp=xp)
    )
    return energy, dict(
        water_local=local, water_outside=outside, water_total=total, bath_water_work=work
    )


def node_free_energy_pJ(state, p, *, xp=jnp):
    """Water's endpoint free energy per node (pJ), cells then outside slots: its free-energy
    owner declaration (docs/PUMP_COMPOSITE_V2_DESIGN.md §1.1, §2.5).

    Against the declared volume V0 at the current amounts, on finite nodes (0 elsewhere):
    the dilution -RT N_tot log(V/V0) (or exact buffered volume-gauge Psi_cell(n; V0 -> V)
    beside rapid-binding closures), which brings @3's chemical term on V0 to the physical one,
    and the elastic U(V) - U(V0). An operator that changes a node's amounts or volume outside
    water's step books the change of this term (cells.operator.scheduled_cell_replacement@2).
    These are the per-node terms water_ledgers sums into the energy ledger, in the same
    expressions; water_ledgers keeps its own code, so water's programs are unchanged, and
    tests/unit/test_cell_replacement_v2.py holds the two equal to rounding.
    """
    q = water_parameters(p)
    finite = finite_nodes(p, xp=xp)
    initial = xp.concatenate((p.volume, p.extracellular_volume))
    delta = xp.concatenate((state.volume_increment_pL, state.extracellular_volume_increment_pL))
    if _has_buffer(p):
        psi_node, _, ok_buf = _buffered_volume_change_pJ(
            amounts(state, p, xp=xp),
            initial,
            initial + delta,
            q.temperature_K,
            q.impermeant_amount_fmol,
            finite,
            p,
            xp=xp,
        )
        dilution = xp.where(finite, xp.where(ok_buf, psi_node, xp.nan), 0.0)
    else:
        total_osmolytes = species_sum(amounts(state, p, xp=xp), xp=xp) + q.impermeant_amount_fmol
        ratio = xp.where(finite, delta / initial, 0.0)
        rt = 1e-3 * R * q.temperature_K
        dilution = -rt * xp.where(finite, total_osmolytes * xp.log1p(ratio), 0.0)
    stiffness = xp.where(finite, q.bulk_modulus_Pa / q.reference_volume_pL, 0.0)
    pressure = xp.where(
        finite, stiffness * (initial - q.reference_volume_pL) + q.pressure_offset_Pa, 0.0
    )
    return dilution + 1e-3 * (pressure * delta + 0.5 * stiffness * delta**2)


def water_magnitudes(row, p, *, xp=np):
    """Magnitudes rounded into each water ledger, in WATER_LEDGERS order."""
    dv, dve = row.volume_increment_pL, row.extracellular_volume_increment_pL
    moved, supplied = xp.abs(row.water_transferred_pL), xp.abs(row.bath_water_supplied_pL)
    local = xp.abs(dv) + scatter(moved, dv, (p.membrane_cell,), xp=xp)
    outside = xp.abs(dve) + scatter(moved, dve, (p.membrane_outside,), xp=xp) + supplied
    total = (
        entity_sum(xp.abs(dv), axis=None, xp=xp)
        + entity_sum(xp.abs(dve), axis=None, xp=xp)
        + entity_sum(supplied, axis=None, xp=xp)
    )
    work = xp.abs(row.bath_water_work_pJ) + 1e-3 * xp.abs(p.water_bath_potential_Pa) * supplied
    return local, outside, total, work


def water_bounds(magnitudes, steps):
    rounding = first.LEDGER_STEP_ROUNDING * np.finfo(float).eps * steps
    floors = (VOLUME_ATOL_PL, VOLUME_ATOL_PL, VOLUME_ATOL_PL, WORK_ATOL_PJ)
    return tuple(floor + rounding * m for floor, m in zip(floors, magnitudes, strict=True))


WATER_READOUTS = (
    "cell_volume_pL",
    "extracellular_volume_pL",
    "cell_concentration_mM",
    "extracellular_concentration_mM",
    "osmotic_pressure_Pa",
    "hydrostatic_pressure_Pa",
    "water_potential_Pa",
    "water_flow_pL_s",
    "water_dissipation_pJ_s",
    "bath_water_supply_pL_s",
    "water_availability",
    "energy_balance_pJ",
)


def bind(spec, declaration, p):
    """The water state (zero) and layout fields of a definition on @3's layout p.

    cells.model.resolved_pump_water@1's binding: compartments, held baths and membrane routes of
    the declaration, the conductance 1e15 A Lp and each held bath's water potential,
    as edge_exchange computes it at a bath node.
    """
    m, x = spec.model, spec.execution
    n, o, nm = x.capacity, x.extracellular_capacity, x.membrane_capacity
    index = {c.id: i for i, c in enumerate(m.cells)} | {
        c.id: n + i for i, c in enumerate(m.extracellular)
    }
    values = dict(
        temperature_K=np.asarray(p.temperature),
        active=np.r_[p.active, p.outside_active],
        reference_volume_pL=np.ones(n + o),
        minimum_volume_pL=np.full(n + o, 0.5),
        maximum_volume_pL=np.full(n + o, 1.5),
        impermeant_amount_fmol=np.zeros(n + o),
        bulk_modulus_Pa=np.zeros(n + o),
        pressure_offset_Pa=np.zeros(n + o),
        edge_active=np.asarray(p.membrane_active),
        sender=np.asarray(p.membrane_cell),
        receiver=n + np.asarray(p.membrane_outside),
        conductance_pL_per_Pa_s=np.zeros(nm),
    )
    for row in declaration.compartments:
        i = index[row.compartment_id]
        for key in (
            "reference_volume_pL",
            "minimum_volume_pL",
            "maximum_volume_pL",
            "impermeant_amount_fmol",
            "bulk_modulus_Pa",
            "pressure_offset_Pa",
        ):
            values[key][i] = getattr(row, key)
    bath = np.zeros(o, dtype=bool)
    for row in declaration.baths:
        i = index[row.compartment_id]
        nominal = p.extracellular_volume[i - n]
        bath[i - n] = True
        values["reference_volume_pL"][i] = nominal
        values["minimum_volume_pL"][i] = 0.5 * nominal
        values["maximum_volume_pL"][i] = 2.0 * nominal
        values["pressure_offset_Pa"][i] = row.hydrostatic_pressure_Pa
    for i, row in enumerate(declaration.membranes):
        values["conductance_pL_per_Pa_s"][i] = (
            1e15 * m.membranes[i].area_m2 * row.hydraulic_permeability_m_per_Pa_s
        )
    q = water.validate_parameters(water.Parameters(**values))
    # The held bath's water potential, as edge_exchange computes it at a bath node.
    if _has_buffer(p):
        e_init, ok_buf = _buffered_edge_exchange(
            np.r_[p.volume, p.extracellular_volume],
            np.concatenate((p.amount_reference, p.extracellular_amount_reference), axis=-1),
            np.zeros(nm),
            q,
            p,
            xp=np,
        )
        if not bool(np.all(np.where(q.active, ok_buf, True))):
            raise ConfigError(
                "Buffered osmotic water equilibrium failed at the declared initial state"
            )
        held = e_init.water_potential_Pa[n:]
    else:
        held = water.edge_exchange(
            np.r_[p.volume, p.extracellular_volume],
            np.concatenate((p.amount_reference, p.extracellular_amount_reference), axis=-1),
            np.zeros(nm),
            q,
            xp=np,
        ).water_potential_Pa[n:]
    zeros = (np.zeros(n), np.zeros(o), np.zeros(nm), np.zeros(nm), np.zeros(o), np.zeros(o))
    layout = (*q, bath, np.where(bath, held, 0.0))
    return (
        dict(zip(WATER_STATE_AXES, zeros, strict=True)),
        dict(zip(WATER_LAYOUT_FIELDS, layout, strict=True)),
    )


def minimum_volume_spec(spec, declaration):
    """The @3 definition with every compliant node at its declared minimum volume."""
    base = composite_spec.projection(spec)
    rows = {c.compartment_id: c for c in declaration.compartments}
    m = base.model
    cells = tuple(replace(c, volume_pL=rows[c.id].minimum_volume_pL) for c in m.cells)
    outside = tuple(
        c if c.reservoir else replace(c, volume_pL=rows[c.id].minimum_volume_pL)
        for c in m.extracellular
    )
    return replace(base, model=replace(m, cells=cells, extracellular=outside))


# ------------------------------------------------------------------ the operator


class WaterStepChecks:
    """The water bounds of one definition, for every chunk of its clock.

    What they read from the definition (the minimum-volume projection's explicit and
    calcium bounds, each building a layout, and the water relaxation rate at the declared
    state) is evaluated at its first use and kept; a call makes check_steps' refusals in
    check_steps' order.
    """

    def __init__(self, spec, declaration, model):
        self.spec, self.declaration, self.model = spec, declaration, model

    @cached_property
    def low(self):
        return ionic_spec.projection(minimum_volume_spec(self.spec, self.declaration))

    @cached_property
    def explicit_rate(self):
        return first.explicit_rate_bound(self.low)

    @cached_property
    def calcium_rate(self):
        return second.calcium_rate_bound(self.low)

    @cached_property
    def water_rate(self):
        state, p = self.model.initial_values(self.spec)
        return water_rate(state, p.membrane_active.astype(float), p, xp=np)

    def __call__(self, steps):
        step = np.max(steps, initial=0)
        if self.spec.execution.solver != "rk4":
            if step * self.explicit_rate > EXPLICIT_STEP_BOUND:
                raise ConfigError("IMEX step exceeds the explicit-rate bound at minimum volumes")
            if step * self.calcium_rate > EXPLICIT_STEP_BOUND:
                raise ConfigError("IMEX step exceeds the calcium pump bound at minimum volumes")
        rate = self.water_rate
        if not np.isfinite(rate) or step * rate > MAX_WATER_RELAXATION_PER_STEP * (
            1 + 16 * np.finfo(float).eps
        ):
            raise ConfigError("Water relaxation requires a smaller step (dt x rate exceeds 0.05)")


class OsmoticWater(Operator):
    LAW_ID = LAW_ID
    STEP_ID = WATER_STEP_ID
    SPLIT = True
    RK4 = "coupled"
    STATE_AXES = WATER_STATE_AXES
    HEAT_FIELDS = ("water_dissipated_energy_pJ",)
    WORK_FIELDS = ("bath_water_work_pJ",)
    LAYOUT_FIELDS = WATER_LAYOUT_FIELDS
    CONTROL_FIELDS = ("water",)
    EXPERIMENT_KEYS = ("water_controls",)
    VIEW_FIELDS = ("volume", "extracellular_volume")
    # Dynamic patch area read (FR-65/FR-73 Phase A2, lifting R14): when
    # cells.operator.membrane_entity_state@1 provides membrane_area, conductance scales as
    # 1e15 * view.membrane_area * Lp; without an area provider no view is passed (door S C1
    # fallback) and bound conductances run unchanged.
    CONFLICTS_VIEW = ()
    VIEW_READS = ("membrane_area",)
    SCOPED_READS = MappingProxyType({"membrane_area": Read("current", "split")})
    VIEW_FOLLOWS_SPLIT = True
    # A later operator may write the cell volumes (a replacement event's newcomer volume,
    # cells.operator.scheduled_cell_replacement@2); it books removed and supplied volumes in these ledgers.
    # Without such a writer nothing changes (v2 design §1.4).
    ACCEPTS_WRITES = {"volume_increment_pL": ("water_local", "water_total")}
    LEDGERS = WATER_LEDGERS
    LEDGER_DIAGNOSTICS = WATER_DIAGNOSTICS
    LEDGER_MESSAGE = WATER_LEDGER_MESSAGE
    READOUT = "water"
    READOUT_COLUMNS = WATER_READOUTS
    REPLACES = {"energy_balance_pJ_s": "the inner energy-balance rate plus the water terms"}
    FINITE_RATES = True

    # ------------------------------------------------------------ definition

    def parse(self, raw, base, inner_model):
        if "buffered_osmolarity" not in raw:
            return water_spec.parse_water(raw, base)
        flag = raw["buffered_osmolarity"]
        if type(flag) is not bool:
            raise ConfigError("Water buffered_osmolarity must be a boolean")
        stripped = {k: v for k, v in raw.items() if k != "buffered_osmolarity"}
        w = water_spec.parse_water(stripped, base)
        if not flag:
            return w
        return BufferedWater(w.law, w.compartments, w.baths, w.membranes, buffered_osmolarity=True)

    def to_dict(self, declaration, base):
        w = declaration
        if (
            type(w) not in (water_spec.Water, BufferedWater)
            or any(type(p) is not water_spec.WaterCompartment for p in w.compartments)
            or any(type(p) is not water_spec.WaterBath for p in w.baths)
            or any(type(p) is not water_spec.WaterMembrane for p in w.membranes)
        ):
            raise ConfigError("Require explicit immutable water declaration types")
        out = dict(
            law=w.law,
            compartments=[asdict(p) for p in w.compartments],
            baths=[asdict(p) for p in w.baths],
            membranes=[asdict(p) for p in w.membranes],
        )
        if type(w) is BufferedWater and w.buffered_osmolarity:
            out["buffered_osmolarity"] = True
        return out

    def parse_schedule(self, raw, base, declaration):
        ids = [p.id for p in base.model.membranes]
        schedules = first_spec._schedules(
            raw["water_controls"], "membrane", ids, base.experiment.end_time
        )
        return tuple(schedules[i] for i in ids)

    def schedule_to_dict(self, schedule, base, declaration):
        return dict(
            water_controls=[
                dict(membrane_id=p.id, schedule=[asdict(c) for c in g])
                for p, g in zip(base.model.membranes, schedule, strict=True)
            ]
        )

    def schedule_times(self, schedule):
        return tuple(c.time for g in schedule for c in g)

    def value_at(self, schedule, time):
        return tuple(g[bisect_right([p.time for p in g], time) - 1].availability for g in schedule)

    def control_values(self, spec, declaration, schedule, records, indices, times):
        values = np.asarray(records, dtype=np.float64).reshape(len(records), -1)
        padded = np.zeros((len(times), spec.execution.membrane_capacity))
        padded[:, : values.shape[-1]] = values[indices]
        return (padded,)

    def check_steps(self, spec, declaration, schedule, steps, controls, model):
        """The water bounds: @3's explicit bounds at the declared minimum volumes, and
        dt x the water relaxation rate at the declared state with every route open."""
        self.bind_check_steps(spec, declaration, schedule, model)(steps)

    def bind_check_steps(self, spec, declaration, schedule, model):
        return WaterStepChecks(spec, declaration, model)

    def check_definition(self, spec, declaration, schedule, model):
        if not getattr(declaration, "buffered_osmolarity", False):
            return
        from cells.kinds import proton_buffer

        has_buf = any(k == proton_buffer.KIND_ID for k, _ in getattr(spec.model, "kinds", ()))
        if not has_buf:
            return
        if spec.execution.backend != "cpu":
            raise ConfigError(
                f"{self.LAW_ID}: buffered_osmolarity beside {proton_buffer.KIND_ID} requires the "
                f"cpu backend (got {spec.execution.backend!r}; refused fail closed)"
            )
        buffered_baths = set(proton_buffer.held_bath_closure_rows(spec.model))
        if buffered_baths:
            for op, op_decl, _ in composite_spec.entries(spec):
                if op.LAW_ID == "cells.operator.scheduled_bath_composition@1":
                    hit = sorted(set(getattr(op_decl, "baths", ())) & buffered_baths)
                    if hit:
                        raise ConfigError(
                            f"{self.LAW_ID}: buffered_osmolarity binds held bath water potential "
                            "at t=0 and cannot run beside "
                            "cells.operator.scheduled_bath_composition@1 on "
                            f"buffered held bath {hit[0]} (refused fail closed)"
                        )

    def batch_signature(self, declaration):
        w = declaration
        sig = (
            w.law,
            tuple(p.compartment_id for p in w.compartments),
            tuple(p.compartment_id for p in w.baths),
        )
        if getattr(w, "buffered_osmolarity", False):
            return (*sig, ("buffered_osmolarity", True))
        return sig

    def working_size(self, spec):
        x = spec.execution
        return 2 * (x.capacity + 3 * x.extracellular_capacity + 2 * x.membrane_capacity)

    def summary(self, spec, declaration, schedule, history):
        solver = spec.execution.solver
        out = {
            "water_law": declaration.law,
            "water_step": None if solver == "rk4" else self.STEP_ID,
            "water_rk4": "coupled rhs (rk4)",
            "volume_owner_ids": [c.compartment_id for c in declaration.compartments],
            "water_bath_ids": [c.compartment_id for c in declaration.baths],
            "water_routes": "membranes only; no junction or extracellular-face water",
        }
        if getattr(declaration, "buffered_osmolarity", False):
            out["water_buffered_osmolarity"] = True
        return out

    # ------------------------------------------------------------ binding

    def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
        return bind(spec, declaration, inner_layout)

    # ------------------------------------------------------------ step parts

    def view(self, state, p, q, *, xp):
        return dict(
            volume=p.volume + state.volume_increment_pL,
            extracellular_volume=p.extracellular_volume + state.extracellular_volume_increment_pL,
        )

    def half_step(self, state, h, control, p, *, xp, view=None):
        return water_step(state, h, control.water, p, view=view, xp=xp)

    def control_valid(self, control, p, *, xp):
        return water_control_valid(control.water, p, xp=xp)

    def rates(self, state, control, p, view, *, xp):
        w, ok = _water_rates_with_ok(state, control.water, p, view=view, xp=xp)
        rates = dict(
            volume_increment_pL=w.cell,
            extracellular_volume_increment_pL=w.outside,
            water_transferred_pL=w.flow,
            water_dissipated_energy_pJ=w.heat,
            bath_water_supplied_pL=w.supply,
            bath_water_work_pJ=w.work,
        )
        return rates, ok, w

    def rate_checks(self, state, control, p, valid, *, xp):
        valid = valid & water_domain_valid(state, p, xp=xp)
        valid &= water_control_valid(control.water, p, xp=xp)
        return valid

    def energy_rate(self, readout, p, *, xp):
        return water_energy_rate(readout, p, xp=xp)

    def domain_valid(self, state, p, valid, *, xp):
        own = water_domain_valid(state, p, xp=xp)
        return own if valid is None else valid & own

    # ------------------------------------------------------------ ledgers

    def ledger_terms(self, result, row, p, *, xp):
        energy, ledgers = water_ledgers(row, p, xp=xp)
        result["energy"] += energy
        return result, ledgers

    def magnitude_terms(self, magnitudes, row, p, *, xp):
        if not _has_buffer(p):
            return magnitudes
        q = water_parameters(p)
        finite = finite_nodes(p, xp=xp)
        initial = xp.concatenate((p.volume, p.extracellular_volume))
        delta = xp.concatenate((row.volume_increment_pL, row.extracellular_volume_increment_pL))
        _, mag_buf, _ = _buffered_volume_change_pJ(
            amounts(row, p, xp=xp),
            initial,
            initial + delta,
            q.temperature_K,
            q.impermeant_amount_fmol,
            finite,
            p,
            xp=xp,
        )
        energy_mag = entity_sum(xp.where(finite, mag_buf, 0.0), axis=None, xp=xp)
        magnitudes[6] = energy_mag if magnitudes[6] is None else magnitudes[6] + energy_mag
        return magnitudes

    def own_ledgers(self, row, p, *, xp):
        return water_ledgers(row, p, xp=xp)[1]

    def own_magnitudes(self, row, p, *, xp):
        return water_magnitudes(row, p, xp=xp)

    def own_bounds(self, magnitudes, steps):
        return water_bounds(magnitudes, steps)

    # ------------------------------------------------------------ observations

    def observe(self, row, state, control, p, view, model, spec):
        n = p.active.size
        w = water_rates(state, control.water, p, view=view, xp=np)
        volume = volumes(state, p, xp=np)
        ci, co = physical_amounts(state, p)
        columns = {k: getattr(state, k) for k in self.STATE_AXES}
        columns.update(
            cell_volume_pL=volume[:n],
            extracellular_volume_pL=volume[n:],
            cell_concentration_mM=np.where(p.active, ci / volume[:n], 0.0),
            extracellular_concentration_mM=np.where(p.outside_active, co / volume[n:], 0.0),
            osmotic_pressure_Pa=w.edges.osmotic_pressure_Pa,
            hydrostatic_pressure_Pa=w.edges.hydrostatic_pressure_Pa,
            water_potential_Pa=w.edges.water_potential_Pa,
            water_flow_pL_s=w.flow,
            water_dissipation_pJ_s=w.heat,
            bath_water_supply_pL_s=w.supply,
            water_availability=control.water,
            energy_balance_pJ=np.atleast_1d(model.balances(state, p)["energy"]),
            energy_balance_pJ_s=row["energy_balance_pJ_s"] + water_energy_rate(w, p, xp=np),
        )
        return columns
