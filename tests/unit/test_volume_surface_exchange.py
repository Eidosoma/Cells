"""Unit tests for FR-69: cells.operator.volume_surface_exchange@1 and pure-host replay bridge.

D224 cost note: ONE compact Tier-2 suite (~22 s strictly cold on CPU; full end-to-end @3 IMEX
compiled rollouts across all 4 scenarios live in
validation/membrane/fr69_volume_surface_benchmarks.py). Uses XLA-compiled jax.jit(lax.scan) over
vse.apply_half_step and composite ledger checks to cover:
- FR-69 exact 2-patch acceptance (2 um^3 bulk, 12 fmol -> eq bulk 6.0, patches 1.5 & 4.5) and
  1-patch reduction (exact relaxation rate 0.25 /s);
- deterministic FP64 NumPy (xp=np) == XLA-compiled JAX (xp=jnp) parity across half-steps,
  multi-step rollouts, and composite device/host ledgers, plus bitwise write_snapshot/load_snapshot
  checkpoint/restart parity;
- lateral transport alone across unequal-area face-to-rim edge (pulse conservation, exact decay,
  nonnegative dissipation, and exact bitwise zero drift/flux/heat under uniform density);
- coupled unequal bulk volumes (cell + finite outside) + unequal patches + declared moieties +
  near-zero nonnegativity + O(dt^3) temporal step refinement vs independent SciPy expm;
- independent 50-digit Decimal free-energy/dissipation closure (including from n_surf(0) = 0);
- fail-closed refusals (GPU, precision, attached modes, geometry/rate/edge/species/step-bound,
  incompatible partners) and planted-fault checks (material, moiety, energy, domain, non-Delaunay);
- D148 static-absence invariance (zero vse_* fields and identical domain_valid/balances JAXPRs);
- 3-D triangulated cell-mesh bridge (membrane_surface.Topology -> Meyer dual areas & cotangent
  weights vs SciPy expm) and zero-JAX Spatial Replay v2 (@3) export + validation.
"""

from __future__ import annotations

import copy
import dataclasses
import decimal
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.definitions.projective_spec import METHOD_ID as PROJ_ID
from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.errors import NumericalError
from cells.execution.state import Checkpoint
from cells.laws.electrochemistry import R as R_GAS
from cells.models import pump_composite as composite_model
from cells.operators import OPERATORS
from cells.operators import volume_surface_exchange as vse
from cells.records import spatial_replay as replay_rec
from cells.records import spatial_replay_contract as replay_contract
from cells.records import spatial_replay_validate as replay_validate
from cells.records import volume_surface_replay as vse_replay
from cells.records.io import load_snapshot, write_snapshot
from validation.membrane import fr69_volume_surface_benchmarks as bm

jax.config.update("jax_enable_x64", True)

N_STEPS = 20


# ------------------------------------------------------------------ shared minimal shape builders


def _minimal_compiled_def(
    *,
    dt: float = 4.0,
    n_steps: int = N_STEPS,
    observation_times: list[float] | None = None,
    k_on: float = 0.1,
    k_off: float = 0.2,
    d_lat: float = 0.0,
    area_0: float = 1.0,
    area_1: float = 3.0,
    scale_0: float = 1.0,
    scale_1: float = 1.0,
    init_0: float = 0.0,
    init_1: float = 0.0,
    bulk_0: float = 12.0,
    conductance: float = 0.0,
) -> dict:
    """Minimal 1-cell, 1-bath, 1-species, 2-patch, 1-edge shape for ONE cached XLA compile."""
    end_time = round(float(dt) * int(n_steps), 12)
    return bm.build_vse_definition(
        cells=[("cell_0", 2.0)],
        species_defs=[
            dict(
                id="S",
                catalogue=None,
                evidence=None,
                k_on_um_per_s=k_on,
                k_off_per_s=k_off,
                lateral_diffusivity_um2_per_s=d_lat,
                moieties=dict(M=1),
            )
        ],
        bulk_amounts_fmol={"S": {"cell_0": bulk_0}},
        patches=[
            dict(
                id="p0",
                area_um2=area_0,
                bulk_node=dict(kind="cell", id="cell_0"),
                initial_amounts_fmol=dict(S=init_0),
                binding_scale=scale_0,
            ),
            dict(
                id="p1",
                area_um2=area_1,
                bulk_node=dict(kind="cell", id="cell_0"),
                initial_amounts_fmol=dict(S=init_1),
                binding_scale=scale_1,
            ),
        ],
        edges=[dict(id="e01", patch_a="p0", patch_b="p1", conductance=conductance)],
        dt=dt,
        end_time=end_time,
        observation_times=observation_times or [0.0, end_time],
    )


def _coupled_two_bulk_def(*, dt: float = 0.05, end_time: float = 2.0) -> dict:
    """Unequal 2-bulk (cell + outside), 2-species, 3-patch, 2-edge world with shared moiety."""
    return bm.build_vse_definition(
        cells=[("cell_0", 1.5)],
        outside_nodes=[("ecs_0", 4.5)],
        species_defs=[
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
        ],
        bulk_amounts_fmol={
            "A": {"cell_0": 3.0, "ecs_0": 1e-12},
            "B": {"cell_0": 1e-12, "ecs_0": 1e-12},
        },
        patches=[
            dict(
                id="p0",
                area_um2=1.0,
                bulk_node=dict(kind="cell", id="cell_0"),
                initial_amounts_fmol=dict(A=0.0, B=0.0),
                binding_scale=1.0,
            ),
            dict(
                id="p1",
                area_um2=0.75,
                bulk_node=None,
                initial_amounts_fmol=dict(A=1e-12, B=2.0),
                binding_scale=0.0,
            ),
            dict(
                id="p2",
                area_um2=2.5,
                bulk_node=dict(kind="outside", id="ecs_0"),
                initial_amounts_fmol=dict(A=0.0, B=1e-12),
                binding_scale=0.6,
            ),
        ],
        edges=[
            dict(
                id="e01",
                patch_a="p0",
                patch_b="p1",
                shared_edge_length_um=1.2,
                center_distance_um=0.8,
            ),
            dict(
                id="e12",
                patch_a="p1",
                patch_b="p2",
                shared_edge_length_um=0.9,
                center_distance_um=0.6,
            ),
        ],
        dt=dt,
        end_time=end_time,
        observation_times=[0.0, end_time],
    )


def _decimal_free_energy_pJ(
    n_bulk: list[float],
    v_um3: list[float],
    n_surf: list[float],
    areas: list[float],
    *,
    k_on: float,
    k_off: float,
    temperature_K: float = bm.TEMPERATURE_K,
) -> decimal.Decimal:
    """50-digit Decimal free-energy reference for exact discrete 2nd-law verification."""
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        rt = (
            decimal.Decimal("1e-3")
            * decimal.Decimal(str(R_GAS))
            * decimal.Decimal(str(temperature_K))
        )
        mu0_rt = (
            (
                decimal.Decimal("1000")
                * decimal.Decimal(str(k_off))
                / decimal.Decimal(str(k_on))
            ).ln()
            if k_on > 0.0
            else decimal.Decimal("0")
        )
        total = decimal.Decimal("0")
        for n, v in zip(n_bulk, v_um3, strict=True):
            dn = decimal.Decimal(str(n))
            if dn > 0:
                c_mM = dn / (decimal.Decimal(str(v)) / decimal.Decimal("1000"))
                total += rt * dn * (c_mM.ln() - decimal.Decimal("1"))
        for n, a in zip(n_surf, areas, strict=True):
            dn = decimal.Decimal(str(n))
            if dn > 0:
                sigma = dn / decimal.Decimal(str(a))
                total += rt * dn * (sigma.ln() + mu0_rt - decimal.Decimal("1"))
        return total


# ---------------------------------------------------------------- 1. FR-69 exact, parity, restart


def _compiled_vse_scan(n_half_steps: int):
    """XLA-compiled lax.scan stepping vse.apply_half_step on device (reused across calls)."""

    @jax.jit
    def _roll(state, h, layout):
        def body(carry, _):
            cur, prev_ok = carry
            nxt, ok = vse.apply_half_step(cur, h, layout, xp=jnp)
            both = prev_ok & ok
            out = type(cur)(*(jnp.where(both, a, b) for a, b in zip(nxt, cur, strict=True)))
            return (out, both), None

        (final_st, ok_all), _ = jax.lax.scan(
            body, (state, jnp.asarray(True)), None, length=n_half_steps
        )
        return final_st, ok_all

    return _roll


def test_fr69_exact_acceptance_jax_numpy_parity_and_restart(tmp_path):
    op = vse.VolumeSurfaceExchange()
    scan_40 = _compiled_vse_scan(2 * N_STEPS)  # ONE XLA compile for 40 half-steps (20 full steps)

    # (a) FR-69 2-patch exact acceptance via XLA-compiled JAX rollout:
    # 2 um^3 bulk (12 fmol) vs 1 & 3 um^2 patches, k_on = 0.1 um/s, k_off = 0.2 /s ->
    # eq bulk 6.0, patches 1.5 and 4.5. Here L_max = 0.2 /s, dt = 4.0 s -> dt * L_max = 0.8.
    raw_eq = _minimal_compiled_def(dt=4.0, n_steps=N_STEPS, observation_times=[0.0, 4.0, 80.0])
    spec_eq = parse_spec(raw_eq)
    m_eq = composite_model.model_for(spec_eq.model)
    m_eq.check_definition(spec_eq)
    m_eq.bind_step_checks(spec_eq)(np.full(N_STEPS, 4.0, dtype=np.float64))
    st0_eq, lay_eq = m_eq.initial_values(spec_eq)
    st_eq_j, ok_eq = scan_40(
        jax.tree_util.tree_map(jnp.asarray, st0_eq),
        jnp.asarray(2.0, dtype=jnp.float64),
        jax.tree_util.tree_map(jnp.asarray, lay_eq),
    )
    assert bool(ok_eq)
    st_eq = jax.tree_util.tree_map(np.asarray, st_eq_j)
    m_eq.check_values(st_eq, spec_eq, steps=[N_STEPS], layout=lay_eq)
    obs_eq = op.observe(st_eq, st_eq, None, lay_eq, None, m_eq, spec_eq)

    s_row = int(lay_eq.vse_species_rows[0])
    eq_bulk = float(
        spec_eq.model.cells[0].initial_amount_fmol[s_row] + st_eq.amount_increment[s_row, 0]
    )
    eq_p0, eq_p1 = (
        float(obs_eq["vse_surface_amount_fmol"][0, 0]),
        float(obs_eq["vse_surface_amount_fmol"][0, 1]),
    )
    assert math.isclose(eq_bulk, 6.0, abs_tol=1e-12)
    assert math.isclose(eq_p0, 1.5, abs_tol=1e-12)
    assert math.isclose(eq_p1, 4.5, abs_tol=1e-12)
    assert abs((eq_bulk + eq_p0 + eq_p1) - 12.0) < 1e-13
    np.testing.assert_allclose(obs_eq["vse_patch_area_um2"], [1.0, 3.0], atol=0.0)
    np.testing.assert_allclose(obs_eq["vse_patch_bulk_volume_um3"], [2.0, 2.0], atol=1e-14)
    np.testing.assert_allclose(
        obs_eq["vse_surface_density_fmol_per_um2"][0], [1.5, 1.5], atol=1e-12
    )

    # Verify summary() reports physical patch areas, bulk volumes, densities, and dissipated energy.
    hist_eq = type(st_eq)(*(np.stack([a, b], axis=0) for a, b in zip(st0_eq, st_eq, strict=True)))
    decl_eq = next(d for d in spec_eq.model.operators if d.law == vse.LAW_ID)
    summ = op.summary(spec_eq, decl_eq, None, hist_eq)
    p0_summ = summ["volume_surface_patches"]["p0"]
    p1_summ = summ["volume_surface_patches"]["p1"]
    assert math.isclose(p0_summ["final_amounts_fmol"]["S"], 1.5, abs_tol=1e-12)
    assert math.isclose(p1_summ["final_amounts_fmol"]["S"], 4.5, abs_tol=1e-12)
    assert math.isclose(p0_summ["bulk_node"]["volume_um3"], 2.0, abs_tol=1e-14)

    # Independent 50-digit Decimal thermodynamic free-energy closure from n_surf(0) = 0.
    g0 = _decimal_free_energy_pJ([12.0], [2.0], [0.0, 0.0], [1.0, 3.0], k_on=0.1, k_off=0.2)
    gf = _decimal_free_energy_pJ([eq_bulk], [2.0], [eq_p0, eq_p1], [1.0, 3.0], k_on=0.1, k_off=0.2)
    heat_eq = float(st_eq.vse_dissipated_energy_pJ[0])
    assert heat_eq > 20.0
    assert abs(float(gf - g0) + heat_eq) < 1e-11
    assert np.all(np.asarray(obs_eq["vse_binding_dissipation_rate_pJ_per_s"]) >= -1e-15)

    # (b) Mid-transient compiled JAX rollout (reuses EXACT same XLA scan!), full compiled JAX ==
    # pure FP64 NumPy parity (all 40 half-steps + device/host ledgers), AND bitwise disk restart!
    raw_mid = _minimal_compiled_def(
        dt=0.2,
        n_steps=N_STEPS,
        d_lat=0.3,
        conductance=1.5,
        init_0=0.5,
        init_1=0.0,
        bulk_0=11.5,
        observation_times=[0.0, 4.0],
    )
    spec_mid = parse_spec(raw_mid)
    m_mid = composite_model.model_for(spec_mid.model)
    st0_mid, lay_mid = m_mid.initial_values(spec_mid)
    lay_mid_j = jax.tree_util.tree_map(jnp.asarray, lay_mid)
    st_mid_j, ok_mid = scan_40(
        jax.tree_util.tree_map(jnp.asarray, st0_mid),
        jnp.asarray(0.1, dtype=jnp.float64),
        lay_mid_j,
    )
    assert bool(ok_mid)
    st_mid = jax.tree_util.tree_map(np.asarray, st_mid_j)
    m_mid.check_values(st_mid, spec_mid, steps=[N_STEPS], layout=lay_mid)

    # Pure FP64 NumPy (xp=np) half-step integration across all 40 half-steps == compiled JAX!
    st_np = st0_mid
    for _ in range(2 * N_STEPS):
        st_np, ok = vse.apply_half_step(st_np, 0.1, lay_mid, xp=np)
        assert bool(ok)
    for field in (*vse.STATE_AXES, "amount_increment"):
        np.testing.assert_allclose(
            np.asarray(getattr(st_mid, field)),
            np.asarray(getattr(st_np, field)),
            rtol=1e-14,
            atol=1e-15,
        )
    # Compiled XLA device vs host ledger parity on the mid-transient state.
    host_bal = m_mid.balances(st_mid, lay_mid)
    dev_bal = jax.jit(m_mid.device_balances)(st_mid_j, lay_mid_j)
    for k in ("volume_surface_material", "volume_surface_moiety", "energy", "total"):
        # Energy residual cancels ~80 pJ terms (1 ULP = 1.42e-14 pJ under XLA FMA vs NumPy).
        atol = 5e-14 if k == "energy" else 1e-14
        np.testing.assert_allclose(
            np.asarray(dev_bal[k]), np.asarray(host_bal[k]), rtol=1e-13, atol=atol
        )

    # Bitwise checkpoint/restart parity from disk: write_snapshot -> load_snapshot -> resume 40
    # half-steps (reuses exact same compiled scan_40!) == unbroken direct continuation bitwise!
    raw_ext = copy.deepcopy(raw_mid)
    raw_ext["experiment"]["end_time"] = 8.0
    raw_ext["experiment"]["observation_times"] = [0.0, 4.0, 8.0]
    raw_ext["execution"]["max_steps"] = 60
    spec_ext = parse_spec(raw_ext)
    ckpt_mid = Checkpoint(st_mid_j, lay_mid_j, 4.0, N_STEPS, 0)
    write_snapshot(tmp_path / "snap_vse", spec_ext, ckpt_mid)
    snap = load_snapshot(tmp_path / "snap_vse")
    assert snap.spec.to_dict() == spec_ext.to_dict()
    direct_cont, ok_dc = scan_40(st_mid_j, jnp.asarray(0.1, dtype=jnp.float64), lay_mid_j)
    resumed, ok_rs = scan_40(
        jax.tree_util.tree_map(jnp.asarray, snap.checkpoint.state),
        jnp.asarray(0.1, dtype=jnp.float64),
        jax.tree_util.tree_map(jnp.asarray, snap.checkpoint.layout),
    )
    assert bool(ok_dc) and bool(ok_rs)
    for a, b in zip(direct_cont, resumed, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    m_mid.check_values(
        jax.tree_util.tree_map(np.asarray, resumed), spec_ext, steps=[2 * N_STEPS], layout=lay_mid
    )

    # (c) FR-69 1-patch reduction (A_1 = 1 um^2, V = 2 um^3): exact relaxation rate 0.25 /s.
    spec_1p = parse_spec(_minimal_compiled_def(dt=0.1, n_steps=40, scale_1=0.0))
    m_1p = composite_model.model_for(spec_1p.model)
    st_1p, lay_1p = m_1p.initial_values(spec_1p)
    for _ in range(80):  # T = 4.0 s
        st_1p, ok = vse.apply_half_step(st_1p, 0.05, lay_1p, xp=np)
        assert bool(ok)
    m_1p.check_values(st_1p, spec_1p, steps=[40], layout=lay_1p)
    n1_t = float(lay_1p.vse_initial_amount_fmol[0, 0] + st_1p.vse_surface_increment_fmol[0, 0])
    n1_exact = 2.4 * (1.0 - math.exp(-0.25 * 4.0))
    measured_rate = -math.log(1.0 - n1_t / 2.4) / 4.0
    assert abs(measured_rate - 0.25) < 1e-7
    assert abs(n1_t - n1_exact) < 1e-7

    # (d) Lateral transport alone across unequal-area face (4 um^2) -> rim (1 um^2) edge.
    spec_pulse = parse_spec(
        _minimal_compiled_def(
            dt=0.025,
            n_steps=40,
            k_on=0.0,
            k_off=0.0,
            d_lat=0.5,
            area_0=4.0,
            area_1=1.0,
            scale_0=0.0,
            scale_1=0.0,
            init_0=2.0,
            init_1=3.0,
            bulk_0=1.0,
            conductance=2.0,
        )
    )
    m_p = composite_model.model_for(spec_pulse.model)
    st_p, lay_p = m_p.initial_values(spec_pulse)
    for _ in range(80):  # T = 1.0 s
        st_p, ok = vse.apply_half_step(st_p, 0.0125, lay_p, xp=np)
        assert bool(ok)
    m_p.check_values(st_p, spec_pulse, steps=[40], layout=lay_p)
    op = vse.VolumeSurfaceExchange()
    obs_p = op.observe(st_p, st_p, None, lay_p, None, m_p, spec_pulse)
    surf_p = np.asarray(obs_p["vse_surface_amount_fmol"][0], dtype=float)
    lam = 0.5 * 2.0 * (1.0 / 4.0 + 1.0 / 1.0)  # 1.25 /s
    expected = np.array([4.0 - 2.0 * math.exp(-lam * 1.0), 1.0 + 2.0 * math.exp(-lam * 1.0)])
    np.testing.assert_allclose(surf_p, expected, atol=1e-7)
    assert abs(float(np.sum(surf_p)) - 5.0) < 1e-14
    heat_lat = float(st_p.vse_dissipated_energy_pJ[0])
    g0_lat = _decimal_free_energy_pJ([], [], [2.0, 3.0], [4.0, 1.0], k_on=0.0, k_off=0.0)
    gf_lat = _decimal_free_energy_pJ([], [], list(surf_p), [4.0, 1.0], k_on=0.0, k_off=0.0)
    assert heat_lat > 0.0
    assert abs(float(gf_lat - g0_lat) + heat_lat) < 1e-12
    assert np.all(np.asarray(obs_p["vse_lateral_dissipation_rate_pJ_per_s"]) >= 0.0)

    # (e) Uniform density sigma = 1.5 across unequal areas -> exact bitwise zero flux & drift.
    spec_u = parse_spec(
        _minimal_compiled_def(
            dt=0.05,
            n_steps=20,
            k_on=0.0,
            k_off=0.0,
            d_lat=0.5,
            area_0=4.0,
            area_1=1.0,
            scale_0=0.0,
            scale_1=0.0,
            init_0=6.0,
            init_1=1.5,
            bulk_0=1.0,
            conductance=2.0,
        )
    )
    m_u = composite_model.model_for(spec_u.model)
    st_u, lay_u = m_u.initial_values(spec_u)
    for _ in range(40):
        st_u, ok = vse.apply_half_step(st_u, 0.025, lay_u, xp=np)
        assert bool(ok)
    obs_u = op.observe(st_u, st_u, None, lay_u, None, m_u, spec_u)
    sigma_u = np.asarray(obs_u["vse_surface_density_fmol_per_um2"][0])
    assert float(np.max(np.abs(sigma_u - 1.5))) == 0.0
    assert float(np.max(np.abs(np.asarray(obs_u["vse_lateral_flux_fmol_per_s"])))) == 0.0
    assert float(st_u.vse_dissipated_energy_pJ[0]) == 0.0


# ------------------------------------------------------------------ 2. coupled unequal & O(dt^3)


def test_coupled_unequal_bulks_moieties_nonnegativity_and_step_refinement():
    """Unequal cell + outside bulks, unequal patches, shared moiety, O(dt^3) vs SciPy expm."""
    raw = _coupled_two_bulk_def(dt=0.05, end_time=2.0)
    spec = parse_spec(raw)
    model = composite_model.model_for(spec.model)
    st0, layout = model.initial_values(spec)
    op = vse.VolumeSurfaceExchange()

    bulk_vols = np.array([1.5, 4.5])
    patch_areas = np.array([1.0, 0.75, 2.5])
    patch_scales = np.array([1.0, 0.0, 0.6])
    edge_tuples = [(0, 1, 1.5), (1, 2, 1.5)]
    y0_map = {
        "A": np.array([3.0, 1e-12, 0.0, 1e-12, 0.0]),
        "B": np.array([1e-12, 1e-12, 0.0, 2.0, 1e-12]),
    }
    sp_params = [
        ("A", 0.15, 0.25, 0.20),
        ("B", 0.08, 0.12, 0.35),
    ]
    expm_refs = {}
    for sid, kon, koff, dlat in sp_params:
        gen = bm.build_linear_generator(
            bulk_volumes_um3=bulk_vols,
            patch_areas_um2=patch_areas,
            patch_bulk_index=[0, None, 1],
            patch_binding_scale=patch_scales,
            edges=edge_tuples,
            k_on_um_per_s=kon,
            k_off_per_s=koff,
            d_lat_um2_per_s=dlat,
        )
        expm_refs[sid] = bm.solve_reference_expm(gen, y0_map[sid], 2.0)

    o_idx = [c.id for c in spec.model.extracellular].index("ecs_0")
    errs = []
    finest_st = None
    for dt_try in (0.2, 0.1, 0.05):
        n_half = int(round(2.0 / (0.5 * dt_try)))
        st_cur = st0
        for _ in range(n_half):
            st_cur, ok = vse.apply_half_step(st_cur, 0.5 * dt_try, layout, xp=np)
            assert bool(ok)
        if math.isclose(dt_try, 0.05):
            finest_st = st_cur
        err_max = 0.0
        for s_i, (sid, _, _, _) in enumerate(sp_params):
            s_row = int(layout.vse_species_rows[s_i])
            cell_amt = float(
                spec.model.cells[0].initial_amount_fmol[s_row] + st_cur.amount_increment[s_row, 0]
            )
            out_amt = float(
                spec.model.extracellular[o_idx].initial_amount_fmol[s_row]
                + st_cur.extracellular_amount_increment[s_row, o_idx]
            )
            surf_amt = np.asarray(
                layout.vse_initial_amount_fmol[s_i] + st_cur.vse_surface_increment_fmol[s_i]
            )
            y_got = np.array([cell_amt, out_amt, *surf_amt])
            assert float(np.min(y_got[2:])) >= 0.0
            assert float(np.min(y_got[:2])) > 0.0
            assert abs(float(np.sum(y_got)) - float(np.sum(y0_map[sid]))) < 1e-14
            err_max = max(err_max, float(np.max(np.abs(y_got - expm_refs[sid]))))
        errs.append(err_max)

    order1 = math.log(errs[0] / errs[1]) / math.log(2.0)
    order2 = math.log(errs[1] / errs[2]) / math.log(2.0)
    assert order1 > 2.9 and order2 > 2.9 and errs[-1] < 1e-6

    assert finest_st is not None
    model.check_values(finest_st, spec, steps=[40], layout=layout)
    obs = op.observe(finest_st, finest_st, None, layout, None, model, spec)
    expected_moiety = float(np.sum(y0_map["A"]) + 2.0 * np.sum(y0_map["B"]))
    assert abs(float(obs["vse_moiety_total_fmol"][0]) - expected_moiety) < 1e-13
    assert float(np.sum(finest_st.vse_dissipated_energy_pJ)) > 10.0


# ------------------------------------------------------------------ 3. refusals & planted faults


def test_refusals_and_planted_faults():
    """Fail-closed refusals (cited in composition_matrix.py) and planted faults."""
    base = _coupled_two_bulk_def(dt=0.05, end_time=1.0)

    def _expect_refused(mutator, match: str):
        raw = copy.deepcopy(base)
        mutator(raw)
        with pytest.raises(ConfigError, match=match):
            spec = parse_spec(raw)
            model = composite_model.model_for(spec.model)
            model.check_definition(spec)
            model.bind_step_checks(spec)(np.array([spec.execution.dt], dtype=np.float64))

    # Execution & schema-valid attached-mode refusals (must reach vse.refuse_attached).
    law_re = re.escape(vse.LAW_ID)
    _expect_refused(lambda r: r["execution"].update(backend="gpu"), "backend|CPU")
    _expect_refused(lambda r: r["execution"].update(precision="float32"), "precision|float64")
    _expect_refused(
        lambda r: r["execution"].update(
            energy_check={
                "check": "cells.execution.step_doubled_energy@1",
                "integration_error_cap": 1e-2,
            }
        ),
        rf"{law_re}.*energy_check",
    )
    _expect_refused(
        lambda r: r["execution"].update(
            fine_windows={
                "method": "cells.execution.fixed_fine_windows@1",
                "dt": 0.025,
                "windows": [{"start_time": 0.0, "end_time": 0.5}],
            }
        ),
        rf"fine_windows.*{law_re}|{law_re}.*fine_windows",
    )
    _expect_refused(
        lambda r: r["execution"].update(
            projective={
                "method": PROJ_ID,
                "windows": [{"start_time": 0.0, "end_time": 1.0}],
                "burst_steps": 4,
                "slope_steps": 2,
                "jump": {"rule": "fixed", "steps": 2, "min_steps": 1},
                "tolerance": {
                    "rtol": 1e-3,
                    "atol_amount_fmol": 1e-6,
                    "atol_potential_V": 1e-4,
                },
                "safety": {
                    "max_relative_change": 0.1,
                    "max_voltage_step_V": 0.01,
                    "rejection_shrink": 0.5,
                    "cooldown_bursts": 1,
                },
                "row_checks": "host",
            }
        ),
        r"execution\.projective|projective",
    )

    # Species rate / charge / permeability refusals (both one-sided k_on/k_off directions).
    _expect_refused(
        lambda r: r["model"]["operators"][0]["species"][0].update(k_on_um_per_s=-0.1),
        "k_on_um_per_s",
    )
    _expect_refused(
        lambda r: r["model"]["operators"][0]["species"][0].update(k_off_per_s=0.0),
        "detailed-balance",
    )
    _expect_refused(
        lambda r: r["model"]["operators"][0]["species"][0].update(
            k_on_um_per_s=0.0, k_off_per_s=0.2
        ),
        "detailed-balance",
    )
    _expect_refused(
        lambda r: r["model"]["operators"][0]["species"][0].update(
            lateral_diffusivity_um2_per_s=-1.0
        ),
        "lateral_diffusivity_um2_per_s",
    )
    _expect_refused(
        lambda r: r["model"]["operators"][0]["species"][0].update(id="Na"),
        "charged|electrostatics|neutral",
    )
    _expect_refused(
        lambda r: r["model"]["membranes"][0]["permeability_m_per_s"].update(A=1e-9),
        "impermeant|permeability",
    )

    # Patch geometry & bulk-node refusals.
    _expect_refused(
        lambda r: r["model"]["operators"][0]["patches"][0].update(area_um2=0.0),
        "area_um2",
    )
    _expect_refused(
        lambda r: r["model"]["operators"][0]["patches"][0].update(
            bulk_node=dict(kind="outside", id="bath")
        ),
        "reservoir",
    )
    _expect_refused(
        lambda r: r["model"]["operators"][0]["patches"][0].update(
            bulk_node=dict(kind="cell", id="missing_cell")
        ),
        "unknown cell",
    )
    _expect_refused(
        lambda r: r["model"]["operators"][0]["patches"][1].update(binding_scale=1.0),
        "bulk_node=null",
    )
    _expect_refused(
        lambda r: r["model"]["operators"][0]["patches"][0]["initial_amounts_fmol"].update(A=-0.01),
        "initial_amounts_fmol",
    )
    # Misspelled/unknown species key in patch initial_amounts_fmol is refused explicitly.
    _expect_refused(
        lambda r: r["model"]["operators"][0]["patches"][0]["initial_amounts_fmol"].update(a=1.0),
        "unknown=\\['a'\\]",
    )

    # Edge refusals (self-loop, duplicate, negative conductance, invalid geometry).
    _expect_refused(
        lambda r: r["model"]["operators"][0]["edges"][0].update(patch_b="p0"),
        "self-loop",
    )
    _expect_refused(
        lambda r: r["model"]["operators"][0]["edges"].append(
            dict(id="e_dup", patch_a="p1", patch_b="p0", conductance=0.5)
        ),
        "duplicate",
    )
    _expect_refused(
        lambda r: r["model"]["operators"][0]["edges"][0].update(
            shared_edge_length_um=-1.0, center_distance_um=1.0
        ),
        "shared_edge_length_um",
    )
    _expect_refused(
        lambda r: r["model"]["operators"][0]["edges"][0].update(conductance=1.0),
        "not both",
    )

    # Stability step-bound refusal: dt * L_max > 1.0 (here L_max = 1.4 /s -> dt = 1.0 s refused).
    _expect_refused(lambda r: r["execution"].update(dt=1.0), "stability bound|L_max")

    # Incompatible composite partner refusals:
    # (a) CONFLICTS_VIEW partners that mutate bulk volumes or activity masks.
    spec_ok = parse_spec(base)
    # Direct refuse_attached guard for projective/fine_windows/energy_check on SimulationSpec.
    for attr, pat in (
        ("energy_check", rf"{law_re}.*energy_check"),
        ("projective", rf"{law_re}.*projective"),
        ("fine_windows", rf"{law_re}.*fine_windows"),
    ):
        with pytest.raises(ConfigError, match=pat):
            vse.refuse_attached(dataclasses.replace(spec_ok, **{attr: object()}))
    model_ok = composite_model.model_for(spec_ok.model)
    decl_ok = next(d for d in spec_ok.model.operators if d.law == vse.LAW_ID)
    vse_op = vse.VolumeSurfaceExchange()
    for conflict_law in (
        "cells.operator.ideal_osmosis_linear_compliance_water@1",
        "cells.operator.restricted_cleft_lumen@1",
        "cells.operator.cell_growth@1",
        "cells.operator.moving_slot_division@1",
        "cells.operator.scheduled_membrane_insertion@1",
    ):
        errs = composite_model.structure_errors(model_ok.inner, (vse_op, OPERATORS[conflict_law]))
        assert errs, f"expected CONFLICTS_VIEW refusal beside {conflict_law}"

    # (b) Explicit REFUSED_PARTNERS checked in check_definition.
    for partner_law in (
        "cells.operator.liquid_routing@1",
        "cells.operator.scheduled_cell_replacement@1",
        "cells.operator.continuum_field_exchange@1",
        "cells.operator.neutral_arrival_labels@1",
    ):
        class _FakeModel:
            operators = (OPERATORS[partner_law],)

        with pytest.raises(ConfigError, match=partner_law):
            vse.check_definition(spec_ok, decl_ok, None, _FakeModel())

    # Planted-fault checks on a valid post-step state (pure host NumPy, zero compile cost).
    st0, layout = model_ok.initial_values(spec_ok)
    st1, ok1 = vse.apply_half_step(st0, 0.05, layout, xp=np)
    assert bool(ok1)
    model_ok.check_values(st1, spec_ok, steps=[1], layout=layout)

    # Plant 1: corrupted surface increment breaks material, moiety, and total ledgers.
    bad_surf = st1._replace(vse_surface_increment_fmol=st1.vse_surface_increment_fmol + 1e-4)
    with pytest.raises(NumericalError, match="volume_surface|material|total|accounting"):
        model_ok.check_values(bad_surf, spec_ok, steps=[1], layout=layout)

    # Plant 2: corrupted bulk-to-surface transfer:
    # (a) off-species slot corruption is caught by domain/own_valid fail-closed guard;
    bad_b2s_off = st1._replace(
        vse_bulk_to_surface_cell_fmol=st1.vse_bulk_to_surface_cell_fmol + 1e-4
    )
    assert not bool(vse.own_valid(bad_b2s_off, layout, xp=np))
    with pytest.raises(NumericalError, match="Invalid resolved pump inventory"):
        model_ok.check_values(bad_b2s_off, spec_ok, steps=[1], layout=layout)
    # (b) declared-species slot corruption trips local & volume_surface_material ledgers.
    corrupt_b2s = np.array(st1.vse_bulk_to_surface_cell_fmol, copy=True)
    corrupt_b2s[int(layout.vse_species_rows[0]), 0] += 1e-4
    bad_b2s = st1._replace(vse_bulk_to_surface_cell_fmol=corrupt_b2s)
    with pytest.raises(NumericalError, match="local|volume_surface|accounting|balance"):
        model_ok.check_values(bad_b2s, spec_ok, steps=[1], layout=layout)

    # Plant 3: corrupted dissipated heat breaks energy ledger; negative heat fails own_valid.
    bad_heat = st1._replace(vse_dissipated_energy_pJ=st1.vse_dissipated_energy_pJ + 1e-2)
    with pytest.raises(NumericalError, match="energy|Energy|accounting|balance"):
        model_ok.check_values(bad_heat, spec_ok, steps=[1], layout=layout)
    neg_heat = st1._replace(vse_dissipated_energy_pJ=np.array([-1e-4, 0.0]))
    assert not bool(vse.own_valid(neg_heat, layout, xp=np))

    # Plant 4: negative surface amount fails domain_valid / own_valid.
    neg_surf = st1._replace(vse_surface_increment_fmol=st1.vse_surface_increment_fmol - 5.0)
    assert not bool(vse.own_valid(neg_surf, layout, xp=np))

    # Plant 5: non-Delaunay obtuse triangulation (negative cotangent sum) is refused fail-closed.
    obtuse_pos = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.1, 0.0], [0.5, -0.1, 0.0]], dtype=np.float64
    )
    obtuse_faces = np.array([[0, 1, 2], [1, 0, 3]], dtype=np.int64)
    with pytest.raises(ValueError, match="non-Delaunay negative cotangent"):
        vse_replay.triangulated_mesh_patch_graph(obtuse_pos, obtuse_faces, closed=False)

    # Plant 6 (B1): mesh topology validation — duplicate face, flipped adjacent face, non-manifold
    # 3-face edge, open surface passed with closed=True, periodic topology, and inactive vertex ref.
    tri_pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.9, 0.0],
            [0.5, -0.9, 0.0],
            [0.5, 0.0, 0.9],
        ],
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match="duplicate or inconsistently oriented half-edge"):
        vse_replay.triangulated_mesh_patch_graph(
            tri_pos[:3], np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int64), closed=False
        )
    with pytest.raises(ValueError, match="duplicate or inconsistently oriented half-edge"):
        vse_replay.triangulated_mesh_patch_graph(
            tri_pos[:4], np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64), closed=False
        )
    with pytest.raises(ValueError, match="non-manifold edge"):
        vse_replay.triangulated_mesh_patch_graph(
            tri_pos,
            np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int64),
            closed=False,
        )
    with pytest.raises(ValueError, match="boundary edge"):
        vse_replay.triangulated_mesh_patch_graph(
            tri_pos[:4], np.array([[0, 1, 2], [1, 0, 3]], dtype=np.int64), closed=True
        )
    tet_pos = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.9, 0.0], [0.5, 0.3, 0.9]], dtype=np.float64
    )
    tet_faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    tet_topo = bm.closed_mesh_topology(4, tet_faces)
    with pytest.raises(ValueError, match="periodic"):
        vse.mesh_graph_from_membrane_surface(
            tet_pos, tet_topo._replace(periods=np.array([2.0, 2.0]))
        )
    bad_img = np.zeros_like(tet_topo.face_image)
    bad_img[0, 1, 0] = 1.0
    with pytest.raises(ValueError, match="periodic"):
        vse.mesh_graph_from_membrane_surface(tet_pos, tet_topo._replace(face_image=bad_img))
    with pytest.raises(ValueError, match="inactive vertex"):
        vse.mesh_graph_from_membrane_surface(
            tet_pos, tet_topo._replace(vertex_active=np.array([True, True, True, False]))
        )

    # Pinched non-manifold single-vertex refusal across BOTH mesh import paths (closed & open),
    # plus valid open surface with interior + boundary vertices and strict to_operator_blocks keys.
    pinch_pos = np.vstack(
        [
            tet_pos,
            np.array([[-1.0, 0.0, 0.0], [-0.5, -0.9, 0.0], [-0.5, -0.3, -0.9]], dtype=np.float64),
        ]
    )
    pinch_faces = np.vstack(
        [tet_faces, np.array([[0, 4, 5], [0, 5, 6], [4, 6, 5], [0, 6, 4]], dtype=np.int64)]
    )
    for is_closed in (True, False):
        with pytest.raises(ValueError, match="non-manifold pinched vertex"):
            vse_replay.triangulated_mesh_patch_graph(pinch_pos, pinch_faces, closed=is_closed)
    pinch_topo = bm.closed_mesh_topology(pinch_pos.shape[0], pinch_faces)
    with pytest.raises(ValueError, match="non-manifold pinched vertex"):
        vse.mesh_graph_from_membrane_surface(pinch_pos, pinch_topo)
    # Open bowtie (2 boundary fans at vertex 0) and closed tet + open triangle pinch at vertex 0.
    bowtie_pos = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.9, 0.0], [-1.0, 0.0, 0.0], [-0.5, -0.9, 0.0]],
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match="non-manifold pinched vertex"):
        vse_replay.triangulated_mesh_patch_graph(
            bowtie_pos, np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64), closed=False
        )
    mixed_pinch_pos = np.vstack(
        [tet_pos, np.array([[-1.0, 0.0, 0.0], [-0.5, -0.9, 0.0]], dtype=np.float64)]
    )
    with pytest.raises(ValueError, match="non-manifold pinched vertex"):
        vse_replay.triangulated_mesh_patch_graph(
            mixed_pinch_pos,
            np.vstack([tet_faces, np.array([[0, 4, 5]], dtype=np.int64)]),
            closed=False,
        )
    # Valid open wheel (1 interior vertex + 6 boundary vertices) is accepted with closed=False.
    wheel_ang = np.linspace(0.0, 2.0 * np.pi, 7)[:-1]
    wheel_pos = np.vstack(
        [[[0.0, 0.0, 0.0]], np.column_stack([np.cos(wheel_ang), np.sin(wheel_ang), np.zeros(6)])]
    )
    wheel_faces = np.array([[0, 1 + i, 1 + ((i + 1) % 6)] for i in range(6)], dtype=np.int64)
    wheel_graph = vse_replay.triangulated_mesh_patch_graph(wheel_pos, wheel_faces, closed=False)
    assert len(wheel_graph.patch_ids) == 7 and wheel_graph.enclosed_volume_um3 is None

    # Misspelled species key in MeshPatchGraph.to_operator_blocks fails closed (no silent zeroing);
    # deliberately omitted declared species still fill with 0.0.
    tet_graph = vse_replay.triangulated_mesh_patch_graph(tet_pos, tet_faces, closed=True)
    with pytest.raises(ValueError, match="unknown species"):
        tet_graph.to_operator_blocks(species_ids=["S"], initial_amounts_fmol={"s": 1.0})
    patches_omitted, _ = tet_graph.to_operator_blocks(
        species_ids=["A", "B"], initial_amounts_fmol={"A": 1.0}
    )
    assert all(p["initial_amounts_fmol"] == {"A": 1.0, "B": 0.0} for p in patches_omitted)

    # B3: 0-ULP host-vs-device L_max parity on the 1-ULP split-scatter edge reproducer.
    raw_ulp = bm.build_vse_definition(
        cells=[("cell_0", 2.0)],
        species_defs=[
            dict(
                id="S",
                catalogue=None,
                evidence=None,
                k_on_um_per_s=0.0,
                k_off_per_s=0.0,
                lateral_diffusivity_um2_per_s=1.0,
            )
        ],
        bulk_amounts_fmol={"S": {"cell_0": 1.0}},
        patches=[
            dict(id="p0", area_um2=1.0, bulk_node=None, initial_amounts_fmol=dict(S=1.0)),
            dict(id="p1", area_um2=2.0, bulk_node=None, initial_amounts_fmol=dict(S=1.0)),
            dict(id="p2", area_um2=2.0, bulk_node=None, initial_amounts_fmol=dict(S=1.0)),
            dict(id="p3", area_um2=2.0, bulk_node=None, initial_amounts_fmol=dict(S=1.0)),
        ],
        edges=[
            dict(id="e0", patch_a="p0", patch_b="p1", conductance=1.0),
            dict(id="e1", patch_a="p2", patch_b="p0", conductance=1e-16),
            dict(id="e2", patch_a="p3", patch_b="p0", conductance=1e-16),
        ],
        dt=1.0,
        end_time=1.0,
    )
    spec_ulp = parse_spec(raw_ulp)
    m_ulp = composite_model.model_for(spec_ulp.model)
    decl_ulp = next(d for d in spec_ulp.model.operators if d.law == vse.LAW_ID)
    st_ulp, lay_ulp = m_ulp.initial_values(spec_ulp)
    l_host = vse.max_exit_rate_host(spec_ulp, decl_ulp)
    l_np = float(vse._max_exit_rate(np.zeros((0,), dtype=np.float64), lay_ulp, xp=np))
    l_jx = float(
        jax.jit(lambda v, p: vse._max_exit_rate(v, p, xp=jnp))(
            jnp.zeros((0,), dtype=jnp.float64),
            jax.tree_util.tree_map(jnp.asarray, lay_ulp),
        )
    )
    assert l_host == l_np == l_jx and l_host > 1.0
    with pytest.raises(ConfigError, match="stability bound"):
        vse.bind_check_steps(spec_ulp, decl_ulp, None, m_ulp)(np.array([1.0]))
    assert not bool(vse.compute_half_step(st_ulp, 0.5, lay_ulp, xp=np).valid)

    # Nit 2: Mixed-type unknown keys in initial_amounts_fmol raise ConfigError (not TypeError).
    raw_mixed = copy.deepcopy(raw_ulp)
    raw_mixed["model"]["operators"][0]["patches"][0]["initial_amounts_fmol"] = {1: 0.1, "x": 0.2}
    with pytest.raises(ConfigError, match="unknown="):
        parse_spec(raw_mixed)

    # Blocker 2: Static bind_check_steps vs dynamic compute_half_step 0-ULP SSP boundary parity
    # across non-power-of-2 rates (±1 ULP around dt = 1 / L_max) plus subnormal 0.5*dt refusal.
    for v_b, a0_b, a1_b, m0_b, kon_b, koff_b, dlat_b, cond_b in (
        (3.7e-17, 7.3e-19, 5.1e-19, 1.37, 2.9e19, 4.1e17, 6.7e-1, 1.83),
        (5.3e21, 8.9e20, 4.3e20, 2.13, 1.7e-18, 9.1e-21, 3.1e2, 0.77),
    ):
        raw_bp = bm.build_vse_definition(
            cells=[("cell_0", v_b)],
            species_defs=[
                dict(
                    id="S",
                    catalogue=None,
                    evidence=None,
                    k_on_um_per_s=kon_b,
                    k_off_per_s=koff_b,
                    lateral_diffusivity_um2_per_s=dlat_b,
                )
            ],
            bulk_amounts_fmol={"S": {"cell_0": 1.0}},
            patches=[
                dict(
                    id="a",
                    area_um2=a0_b,
                    binding_scale=m0_b,
                    bulk_node=dict(kind="cell", id="cell_0"),
                    initial_amounts_fmol=dict(S=1.0),
                ),
                dict(
                    id="b",
                    area_um2=a1_b,
                    binding_scale=0.0,
                    bulk_node=dict(kind="cell", id="cell_0"),
                    initial_amounts_fmol=dict(S=1.0),
                ),
            ],
            edges=[dict(id="edge", patch_a="a", patch_b="b", conductance=cond_b)],
            dt=1.0,
            end_time=1.0,
        )
        spec_bp = parse_spec(raw_bp)
        m_bp = composite_model.model_for(spec_bp.model)
        decl_bp = next(d for d in spec_bp.model.operators if d.law == vse.LAW_ID)
        st_bp, lay_bp = m_bp.initial_values(spec_bp)
        dt_bp = 1.0 / vse.max_exit_rate_host(spec_bp, decl_bp)
        chk_bp = m_bp.bind_step_checks(spec_bp)
        for dt_probe in (
            math.nextafter(dt_bp, 0.0),
            dt_bp,
            math.nextafter(dt_bp, math.inf),
        ):
            try:
                chk_bp(np.array([dt_probe]))
                static_ok = True
            except ConfigError:
                static_ok = False
            _, dyn_ok = vse.apply_half_step(st_bp, 0.5 * dt_probe, lay_bp, xp=np)
            assert static_ok == bool(dyn_ok)
    with pytest.raises(ConfigError, match="normal range"):
        vse.bind_check_steps(spec_ulp, decl_ulp, None, m_ulp)(np.array([3.0e-308]))

    # N1 + Lean float64 limits: extreme tiny-n / huge-area ratios AND extreme positive gains
    # (dn / n0 > 1.8e308) must stay finite and accurate under jax.debug_infs, and observe()
    # must evaluate extreme dissipation ratios via log-differences while reporting +inf for
    # active routes filling an exactly empty receiver.
    with jax.debug_infs(True), jax.debug_nans(True):
        sfe_jit = jax.jit(
            lambda n0, dn, a, m0, t: vse.surface_free_energy_change_pJ(n0, dn, a, m0, t, xp=jnp)
        )
        # Nit 5: small_rel branch at extreme scale emits zero NumPy RuntimeWarnings.
        with warnings.catch_warnings(record=True) as sfe_warns:
            warnings.simplefilter("always")
            dg_nw, mag_nw = vse.surface_free_energy_change_pJ(
                np.asarray([[1e306]]),
                np.asarray([[1e200]]),
                np.asarray([[1e-300]]),
                np.asarray([[0.0]]),
                310.0,
                xp=np,
            )
            assert len(sfe_warns) == 0 and np.isfinite(float(dg_nw[0, 0]))
            assert np.isfinite(float(mag_nw[0, 0]))
        dg_nw_jx, _ = sfe_jit(
            jnp.asarray(1e306, dtype=jnp.float64),
            jnp.asarray(1e200, dtype=jnp.float64),
            jnp.asarray(1e-300, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(310.0, dtype=jnp.float64),
        )
        assert math.isclose(float(dg_nw_jx), float(dg_nw[0, 0]), rel_tol=1e-14)
        dg_ext, mag_ext = sfe_jit(
            jnp.asarray(1e-305, dtype=jnp.float64),
            jnp.asarray(1e-306, dtype=jnp.float64),
            jnp.asarray(1e20, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(310.0, dtype=jnp.float64),
        )
        assert np.isfinite(float(dg_ext)) and np.isfinite(float(mag_ext))

        # Extreme positive gain (dn / n0 ~ 2e308): NumPy & compiled CPU JAX match G(n1) - G(n0).
        n0_tiny, dn_big, area_one = 6e-308, 12.0, 1.0
        dg_big_np, mag_big_np = vse.surface_free_energy_change_pJ(
            np.asarray(n0_tiny), np.asarray(dn_big), np.asarray(area_one), 0.0, 310.0, xp=np
        )
        dg_big_jx, mag_big_jx = sfe_jit(
            jnp.asarray(n0_tiny, dtype=jnp.float64),
            jnp.asarray(dn_big, dtype=jnp.float64),
            jnp.asarray(area_one, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(310.0, dtype=jnp.float64),
        )
        rt_310 = 1e-3 * vse.R_GAS * 310.0
        n1_big = n0_tiny + dn_big
        dg_big_ref = rt_310 * (
            n1_big * (math.log(n1_big) - 1.0) - n0_tiny * (math.log(n0_tiny) - 1.0)
        )
        assert math.isclose(float(dg_big_np), dg_big_ref, rel_tol=1e-14)
        assert math.isclose(float(dg_big_jx), dg_big_ref, rel_tol=1e-14)
        assert np.isfinite(float(mag_big_np)) and np.isfinite(float(mag_big_jx))

    # Extreme binding and lateral half-steps (dn / n0 > 1.8e308) + instantaneous dissipation power
    # (extreme finite ratio vs exact-zero receiver +inf) across both NumPy and compiled CPU JAX.
    op_lim = vse.VolumeSurfaceExchange()
    step_lim_jit = jax.jit(lambda s, h, p: vse.apply_half_step(s, h, p, xp=jnp))
    for route, lateral_only in (("binding", False), ("lateral", True)):
        rate = 0.0 if lateral_only else 0.5
        for y_val in (6e-308, 0.0):
            start_lim = (1.0, 480.0, 3.0 * y_val) if lateral_only else (960.0, y_val, 1.0)
            raw_lim = bm.build_vse_definition(
                cells=[("cell_0", 2.0)],
                species_defs=[
                    dict(
                        id="S",
                        catalogue=None,
                        evidence=None,
                        k_on_um_per_s=rate,
                        k_off_per_s=rate,
                        lateral_diffusivity_um2_per_s=0.5,
                    )
                ],
                bulk_amounts_fmol={"S": {"cell_0": start_lim[0]}},
                patches=[
                    dict(
                        id="a",
                        area_um2=1.0,
                        binding_scale=1.0,
                        bulk_node=dict(kind="cell", id="cell_0"),
                        initial_amounts_fmol=dict(S=start_lim[1]),
                    ),
                    dict(
                        id="b",
                        area_um2=3.0,
                        binding_scale=0.5,
                        bulk_node=dict(kind="cell", id="cell_0"),
                        initial_amounts_fmol=dict(S=start_lim[2]),
                    ),
                ],
                edges=[dict(id="edge", patch_a="a", patch_b="b", conductance=1.0)],
                dt=1.0,
                end_time=1.0,
            )
            spec_lim = parse_spec(raw_lim)
            m_lim = composite_model.model_for(spec_lim.model)
            st_lim, lay_lim = m_lim.initial_values(spec_lim)
            obs_lim = op_lim.observe(st_lim, st_lim, None, lay_lim, None, m_lim, spec_lim)
            diss_val = float(obs_lim[f"vse_{route}_dissipation_rate_pJ_per_s"][0, 0])
            if y_val > 0.0:
                ref_power = 240.0 * rt_310 * (math.log(480.0) - math.log(y_val))
                assert math.isfinite(diss_val) and math.isclose(diss_val, ref_power, rel_tol=1e-12)
            else:
                assert math.isinf(diss_val) and diss_val > 0.0

            st_np, ok_np = vse.apply_half_step(st_lim, 0.25, lay_lim, xp=np)
            st_jx_raw, ok_jx = step_lim_jit(
                jax.tree_util.tree_map(jnp.asarray, st_lim),
                jnp.asarray(0.25, dtype=jnp.float64),
                jax.tree_util.tree_map(jnp.asarray, lay_lim),
            )
            assert bool(ok_np) and bool(ok_jx)
            h_np = float(st_np.vse_dissipated_energy_pJ[0])
            h_jx = float(np.asarray(st_jx_raw.vse_dissipated_energy_pJ)[0])
            assert math.isfinite(h_np) and h_np > 0.0 and math.isclose(h_np, h_jx, rel_tol=1e-14)
            # Symmetric bulk extreme gain check (reverse binding into tiny bulk 6e-308).
            if not lateral_only and y_val > 0.0:
                raw_rev = copy.deepcopy(raw_lim)
                raw_rev["model"]["cells"][0]["initial_amount_fmol"]["S"] = 6e-308
                raw_rev["model"]["operators"][0]["patches"][0]["initial_amounts_fmol"]["S"] = 480.0
                spec_rev = parse_spec(raw_rev)
                m_rev = composite_model.model_for(spec_rev.model)
                st_rev, lay_rev = m_rev.initial_values(spec_rev)
                st_rnp, ok_rnp = vse.apply_half_step(st_rev, 0.25, lay_rev, xp=np)
                st_rjx, ok_rjx = step_lim_jit(
                    jax.tree_util.tree_map(jnp.asarray, st_rev),
                    jnp.asarray(0.25, dtype=jnp.float64),
                    jax.tree_util.tree_map(jnp.asarray, lay_rev),
                )
                assert bool(ok_rnp) and bool(ok_rjx)
                hr_np = float(st_rnp.vse_dissipated_energy_pJ[0])
                hr_jx = float(np.asarray(st_rjx.vse_dissipated_energy_pJ)[0])
                assert math.isfinite(hr_np) and hr_np > 0.0
                assert math.isclose(hr_np, hr_jx, rel_tol=1e-14)

    # Extreme scale step checks reusing step_lim_jit (0 extra XLA compiles) under debug_infs:
    # (1) Binding c_bulk = n_bulk / V underflow: exact +9.895833333333333e-308 fmol (no reversal).
    # (2) Lateral D_lat * w underflow & overflow + XLA:CPU FTZ 1/1e308: exact transfer (no erasure).
    # (3) Unrepresentable subnormal transfer / subnormal input: fail-closed in both NumPy & JAX.
    with jax.debug_infs(True):
        raw_ca = bm.build_vse_definition(
            cells=[("cell_0", 1e20)],
            species_defs=[
                dict(
                    id="S",
                    catalogue=None,
                    evidence=None,
                    k_on_um_per_s=0.5e20,
                    k_off_per_s=0.5,
                    lateral_diffusivity_um2_per_s=0.0,
                )
            ],
            bulk_amounts_fmol={"S": {"cell_0": 1.0}},
            patches=[
                dict(
                    id="a",
                    area_um2=1.0,
                    binding_scale=1.0,
                    bulk_node=dict(kind="cell", id="cell_0"),
                    initial_amounts_fmol=dict(S=1.5e-306),
                ),
                dict(
                    id="b",
                    area_um2=1.0,
                    binding_scale=0.0,
                    bulk_node=dict(kind="cell", id="cell_0"),
                    initial_amounts_fmol=dict(S=0.0),
                ),
            ],
            edges=[dict(id="edge", patch_a="a", patch_b="b", conductance=0.0)],
            dt=1.0,
            end_time=1.0,
        )
        raw_ca["model"]["cells"][0]["initial_amount_fmol"]["S"] = 2e-306
        spec_ca = parse_spec(raw_ca)
        m_ca = composite_model.model_for(spec_ca.model)
        m_ca.bind_step_checks(spec_ca)(np.array([1.0]))
        st_ca, lay_ca = m_ca.initial_values(spec_ca)
        st_ca_np, ok_ca_np = vse.apply_half_step(st_ca, 0.5, lay_ca, xp=np)
        st_ca_jx, ok_ca_jx = step_lim_jit(
            jax.tree_util.tree_map(jnp.asarray, st_ca),
            jnp.asarray(0.5, dtype=jnp.float64),
            jax.tree_util.tree_map(jnp.asarray, lay_ca),
        )
        ref_ca = (19.0 / 48.0) * 2.5e-307  # +9.895833333333333e-308 fmol
        assert bool(ok_ca_np) and bool(ok_ca_jx)
        assert math.isclose(float(st_ca_np.vse_binding_net_fmol[0, 0]), ref_ca, rel_tol=1e-14)
        assert math.isclose(
            float(np.asarray(st_ca_jx.vse_binding_net_fmol)[0, 0]), ref_ca, rel_tol=1e-14
        )
        m_ca.check_values(st_ca_np, spec_ca, steps=[1], layout=lay_ca)

        for dlat_c, cond_c, a0_c, a1_c, h_c, ref_lat, rtol_lat in (
            (1e-200, 1e-130, 1e-30, 1e100, 0.5e300, 19.0 / 48.0, 1e-14),  # D*w underflow
            (1e200, 1e120, 1e300, 1e308, 0.5e-20, 19.0 / 48.0, 1e-7),  # D*w overflow
            (1e308, 1.0, 1e308, 1e308, 0.5, 1.0 / 3.0, 1e-14),  # XLA FTZ 1/1e308
        ):
            raw_cb = bm.build_vse_definition(
                cells=[("cell_0", 2.0)],
                species_defs=[
                    dict(
                        id="S",
                        catalogue=None,
                        evidence=None,
                        k_on_um_per_s=0.0,
                        k_off_per_s=0.0,
                        lateral_diffusivity_um2_per_s=dlat_c,
                    )
                ],
                bulk_amounts_fmol={"S": {"cell_0": 1.0}},
                patches=[
                    dict(
                        id="a",
                        area_um2=a0_c,
                        binding_scale=0.0,
                        bulk_node=dict(kind="cell", id="cell_0"),
                        initial_amounts_fmol=dict(S=1.0),
                    ),
                    dict(
                        id="b",
                        area_um2=a1_c,
                        binding_scale=0.0,
                        bulk_node=dict(kind="cell", id="cell_0"),
                        initial_amounts_fmol=dict(S=0.0),
                    ),
                ],
                edges=[dict(id="edge", patch_a="a", patch_b="b", conductance=cond_c)],
                dt=2.0 * h_c,
                end_time=2.0 * h_c,
            )
            spec_cb = parse_spec(raw_cb)
            m_cb = composite_model.model_for(spec_cb.model)
            m_cb.bind_step_checks(spec_cb)(np.array([2.0 * h_c]))
            st_cb, lay_cb = m_cb.initial_values(spec_cb)
            st_cb_np, ok_cb_np = vse.apply_half_step(st_cb, h_c, lay_cb, xp=np)
            st_cb_jx, ok_cb_jx = step_lim_jit(
                jax.tree_util.tree_map(jnp.asarray, st_cb),
                jnp.asarray(h_c, dtype=jnp.float64),
                jax.tree_util.tree_map(jnp.asarray, lay_cb),
            )
            assert bool(ok_cb_np) and bool(ok_cb_jx)
            dq_np = float(st_cb_np.vse_lateral_net_fmol[0, 0])
            dq_jx = float(np.asarray(st_cb_jx.vse_lateral_net_fmol)[0, 0])
            assert math.isclose(dq_np, ref_lat, rel_tol=rtol_lat)
            assert math.isclose(dq_jx, dq_np, rel_tol=1e-14)
            m_cb.check_values(st_cb_np, spec_cb, steps=[1], layout=lay_cb)
            if dlat_c == 1e-200:
                obs_cb = op_lim.observe(st_cb, st_cb, None, lay_cb, None, m_cb, spec_cb)
                assert math.isclose(
                    float(obs_cb["vse_lateral_flux_fmol_per_s"][0, 0]), 1e-300, rel_tol=1e-14
                )

        # Unrepresentable subnormal transfer (1e-309 < 2^-1022) & subnormal input fail closed.
        raw_sub = bm.build_vse_definition(
            cells=[("cell_0", 2.0)],
            species_defs=[
                dict(
                    id="S",
                    catalogue=None,
                    evidence=None,
                    k_on_um_per_s=0.0,
                    k_off_per_s=0.0,
                    lateral_diffusivity_um2_per_s=0.02,
                )
            ],
            bulk_amounts_fmol={"S": {"cell_0": 1.0}},
            patches=[
                dict(
                    id="a",
                    area_um2=1.0,
                    binding_scale=0.0,
                    bulk_node=dict(kind="cell", id="cell_0"),
                    initial_amounts_fmol=dict(S=1e-307),
                ),
                dict(
                    id="b",
                    area_um2=1.0,
                    binding_scale=0.0,
                    bulk_node=dict(kind="cell", id="cell_0"),
                    initial_amounts_fmol=dict(S=0.0),
                ),
            ],
            edges=[dict(id="edge", patch_a="a", patch_b="b", conductance=1.0)],
            dt=1.0,
            end_time=1.0,
        )
        spec_sub = parse_spec(raw_sub)
        m_sub = composite_model.model_for(spec_sub.model)
        st_sub, lay_sub = m_sub.initial_values(spec_sub)
        _, ok_sub_np = vse.apply_half_step(st_sub, 0.5, lay_sub, xp=np)
        _, ok_sub_jx = step_lim_jit(
            jax.tree_util.tree_map(jnp.asarray, st_sub),
            jnp.asarray(0.5, dtype=jnp.float64),
            jax.tree_util.tree_map(jnp.asarray, lay_sub),
        )
        assert not bool(ok_sub_np) and not bool(ok_sub_jx)
        lay_sub_in = lay_sub._replace(
            vse_initial_amount_fmol=np.array([[1e-310, 0.0]], dtype=np.float64)
        )
        _, ok_in_np = vse.apply_half_step(st_sub, 0.5, lay_sub_in, xp=np)
        _, ok_in_jx = step_lim_jit(
            jax.tree_util.tree_map(jnp.asarray, st_sub),
            jnp.asarray(0.5, dtype=jnp.float64),
            jax.tree_util.tree_map(jnp.asarray, lay_sub_in),
        )
        assert not bool(ok_in_np) and not bool(ok_in_jx)

        # Blocker 1 (XLA:CPU FTZ): (a) all-normal lateral transfer in [2.225e-308, 1.335e-307)
        # must not be silently erased to 0.0 in compiled CPU JAX; (b) Stage-3 subnormal receiver
        # (s3[1]=1.25e-308) and (c) cancellation FTZ on init+inc and multi-step inc+dn_surf must
        # fail closed identically on NumPy and compiled CPU JAX with zero mass error.
        lay_ftz_ok = lay_sub._replace(
            vse_species_dlat=np.array([1.0], dtype=np.float64),
            vse_patch_area_um2=np.array([1.0, 1.0], dtype=np.float64),
            vse_initial_amount_fmol=np.array([[1.3e-307, 5.0e-308]], dtype=np.float64),
        )
        st_f1_np, ok_f1_np = vse.apply_half_step(st_sub, 0.5, lay_ftz_ok, xp=np)
        st_f1_jx, ok_f1_jx = step_lim_jit(
            jax.tree_util.tree_map(jnp.asarray, st_sub),
            jnp.asarray(0.5, dtype=jnp.float64),
            jax.tree_util.tree_map(jnp.asarray, lay_ftz_ok),
        )
        assert bool(ok_f1_np) and bool(ok_f1_jx)
        assert math.isclose(
            float(st_f1_np.vse_lateral_net_fmol[0, 0]), 8.0e-308 / 3.0, rel_tol=1e-14
        )
        assert math.isclose(
            float(np.asarray(st_f1_jx.vse_lateral_net_fmol)[0, 0]),
            float(st_f1_np.vse_lateral_net_fmol[0, 0]),
            rel_tol=1e-14,
        )
        for st_ftz, lay_ftz, h_ftz in (
            (
                st_sub,
                lay_ftz_ok._replace(
                    vse_patch_area_um2=np.array([1.0, 100.0], dtype=np.float64),
                    vse_initial_amount_fmol=np.array([[1.0e-307, 0.0]], dtype=np.float64),
                ),
                0.5,
            ),
            (
                st_sub._replace(
                    vse_surface_increment_fmol=np.array([[-2.5e-308, 0.0]], dtype=np.float64)
                ),
                lay_ftz_ok._replace(
                    vse_initial_amount_fmol=np.array([[3.0e-308, 0.0]], dtype=np.float64)
                ),
                0.5,
            ),
            (
                st_sub._replace(
                    vse_surface_increment_fmol=np.array([[-4.0e-308, 1.0e-306]], dtype=np.float64)
                ),
                lay_ftz_ok._replace(
                    vse_patch_area_um2=np.array([10.0, 1.0], dtype=np.float64),
                    vse_initial_amount_fmol=np.array([[1.0e-306, 1.0e-306]], dtype=np.float64),
                ),
                0.02,
            ),
        ):
            out_ftz_np, ok_ftz_np = vse.apply_half_step(st_ftz, h_ftz, lay_ftz, xp=np)
            out_ftz_jx, ok_ftz_jx = step_lim_jit(
                jax.tree_util.tree_map(jnp.asarray, st_ftz),
                jnp.asarray(h_ftz, dtype=jnp.float64),
                jax.tree_util.tree_map(jnp.asarray, lay_ftz),
            )
            assert (not bool(ok_ftz_np)) and (not bool(ok_ftz_jx))
            assert np.array_equal(
                out_ftz_np.vse_surface_increment_fmol, st_ftz.vse_surface_increment_fmol
            )
            assert np.array_equal(
                np.asarray(out_ftz_jx.vse_surface_increment_fmol),
                st_ftz.vse_surface_increment_fmol,
            )

    # Audit Blocker 1 + Nits: intermediate c_adj/sigma underflow & overflow must preserve
    # 2nd-law nonnegativity (no sign flip) and match exact rates, and disabled routes with empty
    # receivers must report exact +0.0 (not +inf) with zero RuntimeWarnings.
    for v_um3, kon, koff, n_b, a_um2, n_s, ref_d in (
        (1000.0, 1e6, 1.0, 1e-321, 1.0, 1e-320, 9.9e-319 * rt_310 * math.log(100.0)),
        (1e17, 1e20, 1.0, 6e-308, 1.0, 6e-308, 5.994e-305 * rt_310 * math.log(1e3)),
        (1.0, 1.0, 1e30, 6e-305, 1e20, 6e-308, 6e-278 * rt_310 * math.log(1e7)),
        (1.0, 1.0, 1e-200, 1e200, 1e-100, 1e250, 1e100 * rt_310 * math.log(1e50)),
    ):
        raw_uf = bm.build_vse_definition(
            cells=[("cell_0", v_um3)],
            species_defs=[
                dict(
                    id="S",
                    catalogue=None,
                    evidence=None,
                    k_on_um_per_s=kon,
                    k_off_per_s=koff,
                    lateral_diffusivity_um2_per_s=0.0,
                )
            ],
            bulk_amounts_fmol={"S": {"cell_0": n_b}},
            patches=[
                dict(
                    id="a",
                    area_um2=a_um2,
                    binding_scale=1.0,
                    bulk_node=dict(kind="cell", id="cell_0"),
                    initial_amounts_fmol=dict(S=n_s),
                )
            ],
            edges=[],
            dt=1.0,
            end_time=1.0,
        )
        spec_uf = parse_spec(raw_uf)
        m_uf = composite_model.model_for(spec_uf.model)
        st_uf, lay_uf = m_uf.initial_values(spec_uf)
        obs_uf = op_lim.observe(st_uf, st_uf, None, lay_uf, None, m_uf, spec_uf)
        d_uf = float(obs_uf["vse_binding_dissipation_rate_pJ_per_s"][0, 0])
        assert d_uf > 0.0 and math.isfinite(d_uf) and math.isclose(d_uf, ref_d, rel_tol=1e-2)

    # Disabled routes (m_bind=0, bulk_node=None, kon=koff=0, d_lat=0, conductance=0) on empty
    # receivers report exact +0.0 (never +inf).
    raw_dis = bm.build_vse_definition(
        cells=[("cell_0", 2.0)],
        species_defs=[
            dict(
                id="S",
                catalogue=None,
                evidence=None,
                k_on_um_per_s=0.5,
                k_off_per_s=0.5,
                lateral_diffusivity_um2_per_s=0.0,
            ),
            dict(
                id="T",
                catalogue=None,
                evidence=None,
                k_on_um_per_s=0.0,
                k_off_per_s=0.0,
                lateral_diffusivity_um2_per_s=0.5,
            ),
        ],
        bulk_amounts_fmol={"S": {"cell_0": 10.0}, "T": {"cell_0": 10.0}},
        patches=[
            dict(
                id="a",
                area_um2=1.0,
                binding_scale=0.0,
                bulk_node=dict(kind="cell", id="cell_0"),
                initial_amounts_fmol=dict(S=0.0, T=5.0),
            ),
            dict(
                id="b",
                area_um2=2.0,
                binding_scale=0.0,
                bulk_node=None,
                initial_amounts_fmol=dict(S=5.0, T=0.0),
            ),
        ],
        edges=[dict(id="e0", patch_a="a", patch_b="b", conductance=0.0)],
        dt=1.0,
        end_time=1.0,
    )
    spec_dis = parse_spec(raw_dis)
    m_dis = composite_model.model_for(spec_dis.model)
    st_dis, lay_dis = m_dis.initial_values(spec_dis)
    obs_dis = op_lim.observe(st_dis, st_dis, None, lay_dis, None, m_dis, spec_dis)
    for col in ("vse_binding_dissipation_rate_pJ_per_s", "vse_lateral_dissipation_rate_pJ_per_s"):
        vals = np.asarray(obs_dis[col], dtype=float).ravel()
        assert all(v == 0.0 and math.copysign(1.0, v) > 0.0 for v in vals)


# ------------------------------------------------------------------ 4. D148 static-absence


def test_d148_static_absence_zero_vse_fields_and_pure_inner_jaxpr():
    """When volume_surface_exchange@1 is absent, state/layout/JAXPR carry zero VSE overhead."""
    raw_absent = bm.build_vse_definition(
        cells=[("cell_0", 2.0)],
        species_defs=[
            dict(
                id="S",
                catalogue=None,
                evidence=None,
                k_on_um_per_s=0.1,
                k_off_per_s=0.2,
                lateral_diffusivity_um2_per_s=0.0,
            )
        ],
        bulk_amounts_fmol={"S": {"cell_0": 12.0}},
        patches=[],
        edges=[],
        dt=0.05,
        end_time=0.1,
        include_operator=False,
    )
    spec = parse_spec(raw_absent)
    model = composite_model.model_for(spec.model)
    assert model.operators == ()
    assert not model.stepping

    st0, layout = model.initial_values(spec)
    assert not any(f.startswith("vse_") for f in st0._fields)
    assert not any(f.startswith("vse_") for f in layout._fields)

    # Trace composite vs pure inner domain_valid & balances JAXPRs (identical equations, 0 VSE ops).
    st0_j = jax.tree_util.tree_map(jnp.asarray, st0)
    lay_j = jax.tree_util.tree_map(jnp.asarray, layout)
    active_j = jnp.asarray(True)
    comp_dom = jax.make_jaxpr(lambda s, p, a: model.domain_valid(s, p, a, xp=jnp))(
        st0_j, lay_j, active_j
    )
    inner_dom = jax.make_jaxpr(lambda s, p, a: model.inner.domain_valid(s, p, a, xp=jnp))(
        model.inner.inner_state(st0_j), model.inner.inner_layout(lay_j), active_j
    )
    assert [eqn.primitive.name for eqn in comp_dom.jaxpr.eqns] == [
        eqn.primitive.name for eqn in inner_dom.jaxpr.eqns
    ]
    comp_bal = jax.make_jaxpr(lambda s, p: model.device_balances(s, p))(st0_j, lay_j)
    inner_bal = jax.make_jaxpr(lambda s, p: model.inner.device_balances(s, p))(
        model.inner.inner_state(st0_j), model.inner.inner_layout(lay_j)
    )
    assert [eqn.primitive.name for eqn in comp_bal.jaxpr.eqns] == [
        eqn.primitive.name for eqn in inner_bal.jaxpr.eqns
    ]


# ------------------------------------------------------------------ 5. 3-D mesh & zero-JAX replay


def test_triangulated_3d_mesh_bridge_and_zero_jax_spatial_replay(tmp_path):
    """3-D prolate icosphere Meyer/cotangent transfer vs SciPy expm + zero-JAX @3 replay export."""
    verts, faces = bm.prolate_icosphere(subdivisions=1, radius_xy=1.5, stretch_z=1.35)
    topo = bm.closed_mesh_topology(verts.shape[0], faces)
    graph = vse.mesh_graph_from_membrane_surface(verts, topo)
    assert graph.enclosed_volume_um3 is not None
    assert float(np.max(graph.patch_areas_um2)) > 1.2 * float(np.min(graph.patch_areas_um2))

    # Build operator blocks and step in pure NumPy (zero XLA compilation cost) against SciPy expm.
    kon, koff, dlat = 0.2, 0.25, 0.4
    init_surf = np.where(verts[:, 2] > 0.0, 0.8 * graph.patch_areas_um2, 0.0)
    init_bulk = 5.0
    patches, edges = graph.to_operator_blocks(
        species_ids=["S"],
        bulk_node=dict(kind="cell", id="cell_0"),
        initial_amounts_fmol={"S": init_surf},
    )
    raw_mesh = bm.build_vse_definition(
        cells=[("cell_0", graph.enclosed_volume_um3)],
        species_defs=[
            dict(
                id="S",
                catalogue=None,
                evidence=None,
                k_on_um_per_s=kon,
                k_off_per_s=koff,
                lateral_diffusivity_um2_per_s=dlat,
            )
        ],
        bulk_amounts_fmol={"S": {"cell_0": init_bulk}},
        patches=patches,
        edges=edges,
        dt=0.02,
        end_time=0.2,
    )
    spec = parse_spec(raw_mesh)
    mesh_model = composite_model.model_for(spec.model)
    st, layout = mesh_model.initial_values(spec)
    op = vse.VolumeSurfaceExchange()
    s_row = int(layout.vse_species_rows[0])

    times = [0.0]
    densities = [init_surf / graph.patch_areas_um2]
    amounts = [init_surf.copy()]
    bulk_track = [init_bulk]
    for step_i in range(1, 11):  # 10 full steps of dt = 0.02 s -> T = 0.2 s
        for _ in range(2):
            st, ok = vse.apply_half_step(st, 0.01, layout, xp=np)
            assert bool(ok)
        times.append(round(0.02 * step_i, 12))
        n_s = np.asarray(layout.vse_initial_amount_fmol[0] + st.vse_surface_increment_fmol[0])
        amounts.append(n_s)
        densities.append(n_s / graph.patch_areas_um2)
        bulk_track.append(
            float(spec.model.cells[0].initial_amount_fmol[s_row] + st.amount_increment[s_row, 0])
        )

    # Compare against independent SciPy expm.
    edge_tuples = [
        (
            int(graph.edge_pairs[e, 0]),
            int(graph.edge_pairs[e, 1]),
            float(graph.edge_conductances[e]),
        )
        for e in range(len(graph.edge_ids))
    ]
    gen = bm.build_linear_generator(
        bulk_volumes_um3=np.array([graph.enclosed_volume_um3]),
        patch_areas_um2=graph.patch_areas_um2,
        patch_bulk_index=[0] * len(graph.patch_ids),
        patch_binding_scale=np.ones(len(graph.patch_ids)),
        edges=edge_tuples,
        k_on_um_per_s=kon,
        k_off_per_s=koff,
        d_lat_um2_per_s=dlat,
    )
    y_ref = bm.solve_reference_expm(gen, np.concatenate([[init_bulk], init_surf]), 0.2)
    y_got = np.concatenate([[bulk_track[-1]], amounts[-1]])
    assert float(np.max(np.abs(y_got - y_ref))) < 1e-7
    assert abs(float(np.sum(y_got)) - (init_bulk + float(np.sum(init_surf)))) < 1e-13
    assert float(st.vse_dissipated_energy_pJ[0]) > 0.0
    mesh_model.check_values(st, spec, steps=[10], layout=layout)

    # Uniform-density equilibrium invariance on unequal Meyer dual areas (0.0 flux & drift).
    c0 = 1.25
    sigma0 = (kon / koff) * c0
    patches_eq, edges_eq = graph.to_operator_blocks(
        species_ids=["S"],
        bulk_node=dict(kind="cell", id="cell_0"),
        initial_amounts_fmol={"S": sigma0 * graph.patch_areas_um2},
    )
    spec_meq = parse_spec(
        bm.build_vse_definition(
            cells=[("cell_0", graph.enclosed_volume_um3)],
            species_defs=[
                dict(
                    id="S",
                    catalogue=None,
                    evidence=None,
                    k_on_um_per_s=kon,
                    k_off_per_s=koff,
                    lateral_diffusivity_um2_per_s=dlat,
                )
            ],
            bulk_amounts_fmol={"S": {"cell_0": c0 * graph.enclosed_volume_um3}},
            patches=patches_eq,
            edges=edges_eq,
            dt=0.02,
            end_time=0.1,
        )
    )
    st_eq, lay_eq = composite_model.model_for(spec_meq.model).initial_values(spec_meq)
    for _ in range(10):
        st_eq, ok = vse.apply_half_step(st_eq, 0.01, lay_eq, xp=np)
        assert bool(ok)
    obs_meq = op.observe(st_eq, st_eq, None, lay_eq, None, mesh_model, spec_meq)
    sigma_meq = np.asarray(obs_meq["vse_surface_density_fmol_per_um2"][0])
    assert float(np.max(np.abs(sigma_meq - sigma0))) == 0.0
    assert float(np.max(np.abs(np.asarray(obs_meq["vse_lateral_flux_fmol_per_s"])))) == 0.0

    # Export to Spatial Replay v2 (@3) surface_quantity@1 + categorical tracks + authentic
    # engine provenance & real UTC timestamp, then validate!
    pkg_dir = tmp_path / "fr69_replay_pkg"
    zone_labels = np.broadcast_to(
        np.where(verts[:, 2] > 0.0, 1, 0).astype(np.uint8)[None, :], (len(times), verts.shape[0])
    ).copy()
    regime_labels = np.array([0 if i < 5 else 1 for i in range(len(times))], dtype=np.int32)
    stage_u16 = np.array([1 if i < 5 else 2 for i in range(len(times))], dtype=np.uint16)
    vse_replay.export_volume_surface_replay(
        pkg_dir,
        times=np.asarray(times, dtype=np.float64),
        positions_um=verts,
        faces=faces,
        surface_densities_fmol_per_um2={"S": np.asarray(densities, dtype=np.float64)},
        surface_amounts_fmol={"S": np.asarray(amounts, dtype=np.float64)},
        patch_areas_um2=graph.patch_areas_um2,
        vertex_quantities={
            "hemisphere_zone": {
                "values": zone_labels,
                "meaning": "Discrete membrane hemisphere label per vertex",
                "unit": "1",
                "role": "categorical",
                "categories": {"0": "south", "1": "north"},
                "label": "Hemisphere zone",
            }
        },
        entity_quantities={
            "bulk_amount_S": {
                "values": np.asarray(bulk_track, dtype=np.float64),
                "meaning": "Bulk cell inventory of species S",
                "unit": "fmol",
                "role": "state",
                "label": "Bulk S amount",
            },
            "exchange_regime": {
                "values": regime_labels,
                "meaning": "Discrete exchange regime label",
                "unit": "1",
                "role": "categorical",
                "categories": {0: "early", 1: "late"},
                "label": "Exchange regime",
            },
            "stage_code": {
                "values": stage_u16,
                "meaning": "Integer stage code coerced from uint16 to int32",
                "unit": "1",
                "role": "categorical",
                "categories": {"1": "stage_a", "2": "stage_b"},
                "interpolation": "sample_only",
            },
        },
    )
    assert replay_validate.check(pkg_dir)["problems"] == []
    manifest_text = (pkg_dir / "experiment_package.json").read_text(encoding="utf-8")
    view_text = (pkg_dir / "runs" / "volume-surface-0" / "view.json").read_text(encoding="utf-8")
    ev_doc = json.loads(
        (pkg_dir / "runs" / "volume-surface-0" / "evidence.json").read_text(encoding="utf-8")
    )
    sa_doc = json.loads(
        (pkg_dir / "runs" / "volume-surface-0" / "source_arrays.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(manifest_text)
    view_doc = json.loads(view_text)
    assert manifest["format"] == "cells.experiment_package@3"
    assert {"sheet_geometry@1", "surface_quantity@1", "entity_quantity@1"} <= set(
        manifest["required_capabilities"]
    )
    # Authentic FR-69 provenance: real engine_source() (checkout development notice when not in a
    # frozen snapshot, never fake engine=False / clean=True / "fr69"), real UTC timestamp, and
    # static 2-D surface domain (no duplicate moving mesh track).
    assert manifest["provenance"]["made_by"] == "cells.records.volume_surface_replay"
    assert manifest["provenance"]["model_id"] == vse_replay.MODEL_ID
    assert manifest["provenance"]["operator_id"] == op.LAW_ID
    expected_src = replay_rec.source_statement(replay_rec.engine_source())
    assert manifest["provenance"]["source"] == expected_src
    if expected_src["frozen_snapshot"]:
        assert re.fullmatch(r"[0-9a-f]{40}", expected_src["git_revision"]) is not None
        assert isinstance(expected_src["clean"], bool)
    else:
        assert expected_src == {
            "frozen_snapshot": False,
            "says": replay_rec.NO_SNAPSHOT,
        }
    assert ev_doc["source"] == manifest["provenance"]["source"]
    assert "engine" not in manifest["provenance"]["source"]
    assert re.fullmatch(replay_contract.CREATED_PATTERN, manifest["created_utc"]) is not None
    assert manifest["created_utc"] != "2026-12-18T00:00:00Z"
    # Frozen snapshot source identity round-trip (real git_revision + clean/dirty, no host path).
    snap_root = tmp_path / "fr69-snapshot"
    snap_root.mkdir()
    empty_sha = hashlib.sha256(b"").hexdigest()
    (snap_root / "SNAPSHOT.json").write_text(
        json.dumps(
            {
                "repository": "/srv/private/checkout",
                "git_revision": "4bca23a9f" + "0" * 31,
                "patch_sha256": empty_sha,
                "selected_status_porcelain_v1_z": "",
            }
        ),
        encoding="utf-8",
    )
    pkg_snap = tmp_path / "fr69_replay_snap"
    vse_replay.export_volume_surface_replay(
        pkg_snap,
        times=np.asarray(times[:2], dtype=np.float64),
        positions_um=verts,
        faces=faces,
        surface_densities_fmol_per_um2={"S": np.asarray(densities[:2], dtype=np.float64)},
        source=replay_rec.engine_source(snap_root),
    )
    assert replay_validate.check(pkg_snap)["problems"] == []
    snap_manifest = json.loads((pkg_snap / "experiment_package.json").read_text(encoding="utf-8"))
    assert snap_manifest["provenance"]["source"]["frozen_snapshot"] is True
    assert snap_manifest["provenance"]["source"]["clean"] is True
    assert snap_manifest["provenance"]["source"]["git_revision"] == "4bca23a9f" + "0" * 31
    assert "/srv/" not in (pkg_snap / "experiment_package.json").read_text(encoding="utf-8")

    # Categorical integer dtypes, categories, and discrete interpolation preserved (never float64).
    assert sa_doc["arrays"]["hemisphere_zone-value-s0"]["dtype"] == "uint8"
    assert sa_doc["arrays"]["exchange_regime-value-s0"]["dtype"] == "int32"
    assert sa_doc["arrays"]["stage_code-value-s0"]["dtype"] == "int32"
    tracks_by_id = {tr["track_id"]: tr for tr in view_doc["tracks"]}
    assert tracks_by_id["exchange_regime"]["quantity"]["categories"] == {"0": "early", "1": "late"}
    assert tracks_by_id["exchange_regime"]["segments"][0]["interpolation"]["value"] == "hold"
    assert "max_gap_s" not in tracks_by_id["exchange_regime"]["segments"][0]["interpolation"]
    assert tracks_by_id["stage_code"]["segments"][0]["interpolation"]["value"] == "sample_only"
    assert tracks_by_id["hemisphere_zone"]["quantity"]["categories"] == {
        "0": "south",
        "1": "north",
    }
    # Nit 1: 0-D bool ndarray, object bool array, and bool binding_scale refused in mesh bridge.
    for bad_blk_kw in (
        dict(initial_amounts_fmol={"S": np.array(True)}),
        dict(
            initial_amounts_fmol={
                "S": np.array([True] + [0.0] * (len(graph.patch_ids) - 1), dtype=object)
            }
        ),
        dict(binding_scale=True),
        dict(binding_scale=np.array(True)),
    ):
        with pytest.raises(ValueError, match="not bool"):
            graph.to_operator_blocks(
                species_ids=["S"], bulk_node=dict(kind="cell", id="cell_0"), **bad_blk_kw
            )

    # Invalid categorical specs & non-mapping vertex specs fail closed before writing (Nits 3-4).
    for bad_ent in (
        {
            "bad_float": {
                "values": np.array([0.0, 1.0], dtype=np.float64),
                "meaning": "Float categorical rejected",
                "role": "categorical",
                "categories": {"0": "a", "1": "b"},
            }
        },
        {
            "bad_interp": {
                "values": np.array([0, 1], dtype=np.int32),
                "meaning": "Linear categorical rejected",
                "role": "categorical",
                "categories": {"0": "a", "1": "b"},
                "interpolation": "linear",
            }
        },
        {
            "bad_code": {
                "values": np.array([0, 9], dtype=np.int32),
                "meaning": "Undeclared code rejected",
                "role": "categorical",
                "categories": {"0": "a", "1": "b"},
            }
        },
        {
            "bad_huge_key": {
                "values": np.array([0, 1], dtype=np.int32),
                "meaning": "Huge category key rejected without ValueError",
                "role": "categorical",
                "categories": {"0": "a", "9" * 5001: "huge"},
            }
        },
    ):
        with pytest.raises(replay_rec.RecordingRefused):
            vse_replay.export_volume_surface_replay(
                tmp_path / f"bad_cat_{next(iter(bad_ent))}",
                times=np.asarray(times[:2], dtype=np.float64),
                positions_um=verts,
                faces=faces,
                surface_densities_fmol_per_um2={"S": np.asarray(densities[:2], dtype=np.float64)},
                entity_quantities=bad_ent,
            )
    with pytest.raises(replay_rec.RecordingRefused):
        vse_replay.export_volume_surface_replay(
            tmp_path / "bad_vqty_non_mapping",
            times=np.asarray(times[:2], dtype=np.float64),
            positions_um=verts,
            faces=faces,
            surface_densities_fmol_per_um2={"S": np.asarray(densities[:2], dtype=np.float64)},
            vertex_quantities={"bad_spec": 123},
        )

    approx = view_doc["detail"]["physical_approximation"][0]
    assert approx["id"] == "fr69-volume-surface-exchange-v1"
    assert not any(tr["kind"] == "surface" for tr in view_doc["tracks"])
    for forbidden in ("triangulated_membrane_mechanics", "helfrich-membrane-m1"):
        assert forbidden not in manifest_text
        assert forbidden not in view_text

    # Zero-JAX pure-host isolation verified in a clean subprocess.
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=f"{repo_root / 'src'}:{repo_root}")
    probe = (
        "import sys, numpy as np; "
        "from cells.records import volume_surface_replay as r; "
        "pos = np.array([[0.,0.,0.],[1.,0.,0.],[0.5,0.9,0.],[0.5,0.3,0.9]]); "
        "faces = np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]]); "
        "g = r.triangulated_mesh_patch_graph(pos, faces, closed=True); "
        "assert g.enclosed_volume_um3 > 0 and 'jax' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
