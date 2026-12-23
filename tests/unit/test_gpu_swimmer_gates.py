"""Unit and deterministic GPU verification tests for lifted swimmer gates (Workstream 1).

Passes cleanly on both CPU-only environments (skipping hardware CUDA tests automatically) and
NVIDIA GPU environments (running real L4 GPU parity, energy closure, 0-recompile, end-to-end
LiveMotorSession + continuum_field_exchange@1, and fail-closed deterministic-flag refusal checks).
"""

from __future__ import annotations

import math
from dataclasses import replace
from decimal import Decimal, getcontext
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution import live_session as ls
from cells.execution import row_checks, runner
from cells.execution.devices import cuda_installed
from cells.execution.ledger_pairs import end_pairs
from cells.kinds import passive_routes, proton_buffer, transporter
from cells.laws.cycles import ion_rotary_serial, ion_rotary_step
from cells.laws.electrochemistry import F
from cells.numerics import gpu_eft, surface_imex
from cells.operators import continuum_field_exchange as cfe
from cells.registry import buffered_proton_composition as bpc

jax.config.update("jax_enable_x64", True)
getcontext().prec = 50


def _gpu_available() -> bool:
    if not cuda_installed():
        return False
    try:
        return bool(jax.devices("gpu"))
    except RuntimeError:
        return False


def _make_lookup_for_window(
    n_issues: int, n_shafts: int, upper: float, *, n_tables: int = 2
) -> ls.PiecewiseChebyshevLookup:
    grid = ls.PiecewiseChebyshevLookup.default_16_knot_grid(1.0, 100.0)
    samples = np.empty((n_tables, 16, n_issues, n_shafts), dtype=np.float64)
    for t in range(n_tables):
        for k, g in enumerate(grid):
            # Smooth log-concentration dependence bounded strictly in (0, upper)
            base_logit = -0.8 + 0.45 * math.log(g / 18.5) + 0.15 * t
            for j in range(n_issues):
                for s in range(n_shafts):
                    if s == n_shafts - 1 and t == 1:
                        # Exercise constant-knot `same` fast path on one shaft
                        samples[t, k, j, s] = 0.25 * upper
                    else:
                        logit = base_logit + 0.02 * j - 0.05 * s
                        samples[t, k, j, s] = upper / (1.0 + math.exp(-logit))
    return ls.PiecewiseChebyshevLookup.from_knot_samples(grid, samples, upper)


def _make_batched_inputs(
    cfg: ls.BatchedSwimmerConfig,
    batch_size: int,
    n_issues: int,
    world: ls.WorldFieldParams,
    *,
    grid_fallback_shape: tuple[int, int, int] = (4, 4, 4),
    seed: int = 42,
) -> ls.BatchedSwimmerInputs:
    rng = np.random.default_rng(seed)
    policies = np.array([i % 4 for i in range(batch_size)], dtype=np.int32)
    signs = np.array(
        [1 if i % 3 == 0 else (-1 if i % 3 == 1 else 0) for i in range(batch_size)],
        dtype=np.int32,
    )
    table_ids = np.array([i % 2 for i in range(batch_size)], dtype=np.int32)

    baseline = np.full((batch_size, cfg.n_shafts), 0.85, dtype=np.float64)
    imposed = rng.uniform(0.3, 2.8, size=(batch_size, n_issues, cfg.n_shafts)).astype(np.float64)
    kicks = rng.uniform(0.0, 2.0 * math.pi, size=(batch_size, n_issues)).astype(np.float64)

    # Schedule interior motor marks (not aligned to tick edges!) to exercise exact event-boundary
    # sub-stepping: entry -> reorientation arc -> arc expiration -> return.
    issue_dt = cfg.step_ticks * cfg.h_phys_s
    max_marks = 6
    marks = np.full((batch_size, max_marks, 7), ls._INF_TIME_S, dtype=np.float64)
    mark_counts = np.zeros(batch_size, dtype=np.int32)
    for b in range(batch_size):
        t_enter_1 = 0.27 * issue_dt
        t_enter_2 = 0.53 * issue_dt
        t_ret_1 = 1.19 * issue_dt
        t_ret_2 = 1.61 * issue_dt
        rows = [
            # [time, shaft, token, draw, duration, angle, azimuth]
            [t_enter_1, 0.0, 1.0, 0.01, 0.31 * issue_dt, 1.1, 0.5 + 0.1 * b],
            [t_enter_2, 1.0, 2.0, 0.02, 0.25 * issue_dt, 0.9, 1.2 + 0.1 * b],
            [t_ret_1, 0.0, -1.0, 0.5, 0.2 * issue_dt, 0.8, 2.0],
            [t_ret_2, 1.0, -2.0, 0.5, 0.2 * issue_dt, 0.8, 2.4],
        ]
        for idx_r, row in enumerate(rows):
            marks[b, idx_r] = row
        mark_counts[b] = len(rows)

    grid_c, grid_low, grid_dx, grid_per = world.grid_arrays(fallback_shape_zyx=grid_fallback_shape)
    lookup = _make_lookup_for_window(n_issues, cfg.n_shafts, cfg.hazard_bound, n_tables=2)
    return ls.BatchedSwimmerInputs(
        world_params=world.to_array(),
        grid_conc_uM=grid_c,
        grid_low_m=grid_low,
        grid_spacing_m=grid_dx,
        grid_periodic_xyz=grid_per,
        policies=policies,
        direction_signs=signs,
        table_ids=table_ids,
        baseline_rates=baseline,
        imposed_rates=imposed,
        kicks_rad=kicks,
        marks=marks,
        mark_counts=mark_counts,
        lookup=lookup,
    )


def _minimal_gpu_cfe_rotor_raw(
    *, backend: str = "cpu", solver: str = surface_imex.ARS222_ID
) -> dict:
    """Minimal composite world with uncoupled ion_rotary_step@1 + continuum_field_exchange@1."""
    dx = 1e-6
    v_vox = 1e15 * dx**3
    c_init = 2.0
    c_cell_s = 0.5
    charge_per_fmol = F * 1e-15
    v_cell = 1.0
    cap = 1e-12
    v_m0 = -0.08
    cell_amts = {"Na": 10.0, "K": 140.0, "Cl": 150.0, "S": c_cell_s}
    fixed_c = cap * v_m0 / charge_per_fmol - (cell_amts["Na"] + cell_amts["K"] - cell_amts["Cl"])
    port_amts = {"Na": 145.0 * v_vox, "K": 5.0 * v_vox, "Cl": 150.0 * v_vox, "S": c_init * v_vox}
    bath_v = 1e6
    bath_amts = {
        "Na": 145.0 * bath_v,
        "K": 5.0 * bath_v,
        "Cl": 150.0 * bath_v,
        "S": c_init * bath_v,
    }

    return {
        "schema_version": 1,
        "model": {
            "id": "cells.model.resolved_pump_composite@1",
            "inner_model": "cells.model.resolved_pump_tissue@3",
            "temperature_K": 310.0,
            "standard_concentration_mM": 1000.0,
            "species": [
                {"id": "Na", "valence": 1, "standard_mu_RT": 0.0},
                {"id": "K", "valence": 1, "standard_mu_RT": 0.0},
                {"id": "Cl", "valence": -1, "standard_mu_RT": 0.0},
                {"id": "S", "valence": 0, "standard_mu_RT": 0.0},
            ],
            "cells": [
                {
                    "id": "cell_0",
                    "volume_pL": v_cell,
                    "initial_amount_fmol": cell_amts,
                    "fixed_charge_equivalent_fmol": fixed_c,
                    "initial_charge_C": cap * v_m0,
                }
            ],
            "extracellular": [
                {
                    "id": "bath_0",
                    "volume_pL": bath_v,
                    "initial_amount_fmol": bath_amts,
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                    "reservoir": True,
                    "boundary_potential_V": 0.0,
                },
                {
                    "id": "port_0",
                    "volume_pL": v_vox,
                    "initial_amount_fmol": port_amts,
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                    "reservoir": False,
                    "boundary_potential_V": 0.0,
                },
            ],
            "closure": {
                "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                "gauge_reference": None,
            },
            "membranes": [
                {
                    "id": "mem_bath",
                    "inside": "cell_0",
                    "outside": "bath_0",
                    "area_m2": 1e-10,
                    "capacitance_F": cap,
                    "permeability_m_per_s": {"Na": 0.0, "K": 1e-10, "Cl": 0.0, "S": 0.0},
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                },
                {
                    "id": "mem_port",
                    "inside": "cell_0",
                    "outside": "port_0",
                    "area_m2": 1e-10,
                    "capacitance_F": 1e-12,
                    "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                },
            ],
            "channels": [],
            "junctions": [],
            "faces": [],
            passive_routes.MODEL_KEY: [
                {
                    "id": "s_perm",
                    "patch": "mem_port",
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "S",
                    "permeability_m_per_s": 1e-8,
                }
            ],
            transporter.MODEL_KEY: {
                "populations": [
                    {
                        "id": "m0",
                        "host": "mem_bath",
                        "law": ion_rotary_step.DECLARED_ID,
                        "orientation": {"N": "a"},
                        "capacity_fmol_s": 1e-6,
                        "roles": {"ion": "K"},
                        "parameters": {
                            "steps_per_turn": 10,
                            "load_share": 0.5,
                            "voltage_share": 0.5,
                        },
                        "held_rows": [],
                        "one_way": True,
                    }
                ],
                "rotors": [
                    {
                        "id": "r0",
                        "host": "mem_bath",
                        "count": 5,
                        "drag": {"value": 0.05, "per": "rad_per_s"},
                        "turned_by": "m0",
                        "external_source": "load",
                    }
                ],
            },
            "operators": [
                {
                    "law": cfe.LAW_ID,
                    "grid": {
                        "shape": [6, 4, 2],
                        "low_m": [0.0, 0.0, 0.0],
                        "spacing_m": [dx, dx, dx],
                        "boundaries": {
                            "x_low": {"kind": "periodic"},
                            "x_high": {"kind": "periodic"},
                            "y_low": {"kind": "periodic"},
                            "y_high": {"kind": "periodic"},
                            "z_low": {"kind": "neumann"},
                            "z_high": {"kind": "neumann"},
                        },
                    },
                    "species": [
                        {
                            "id": "S",
                            "diffusivity_m2_per_s": 1e-11,
                            "initial": {"form": "uniform", "concentration_mM": c_init},
                            "catalogue": None,
                            "evidence": None,
                        }
                    ],
                    "ports": [
                        {
                            "id": "p0",
                            "outside_node": "port_0",
                            "footprint": {"law": "trilinear"},
                            "exchange_interval_steps": 2,
                            "initial_position_m": [2.5e-6, 1.5e-6, 0.5e-6],
                        }
                    ],
                }
            ],
        },
        "experiment": {
            "end_time": 0.04,
            "observation_times": [0.0, 0.04],
            "membrane_controls": [
                {"membrane_id": "mem_bath", "schedule": [{"time": 0.0, "availability": 1.0}]},
                {"membrane_id": "mem_port", "schedule": [{"time": 0.0, "availability": 1.0}]},
            ],
            "channel_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "junction_controls": [],
            "transporter_controls": [
                {"transporter_id": "m0", "schedule": [{"time": 0.0, "availability": 1.0}]}
            ],
            transporter.ROTOR_SCHEDULE_KEY: [
                {"rotor_id": "r0", "torque": [{"time": 0.0, "torque_pN_nm": 0.0}]}
            ],
            cfe.TRAJECTORIES_KEY: {
                "p0": [{"time": 0.0, "position_m": [2.5e-6, 1.5e-6, 0.5e-6]}]
            },
        },
        "execution": {
            "backend": backend,
            "solver": solver,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": 0.005,
            "max_steps": 20,
            "capacity": 1,
            "extracellular_capacity": 2,
            "membrane_capacity": 2,
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": True,
            "material_balance_atol_fmol": {"Na": 1e-10, "K": 1e-10, "Cl": 1e-10, "S": 1e-10},
        },
    }


# ------------------------------------------------------------------ 1. gpu_eft tests


def test_gpu_eft_exact_identities_and_adversarial_accumulation():
    """two_sum, two_diff, kahan_add, two_word_add, and compensated_accumulate preserve double-double
    precision under both NumPy and JAX jit+vmap."""
    a_vals = np.array([1.0, 1e8, -3.141592653589793, 1e-12], dtype=np.float64)
    b_vals = np.array([1e-17, 1e-11, 2.718281828459045e-16, -1e-29], dtype=np.float64)

    s_np, e_np = gpu_eft.two_sum(a_vals, b_vals, xp=np)
    sd_np, ed_np = gpu_eft.two_diff(a_vals, b_vals, xp=np)

    s_jax, e_jax = jax.jit(lambda x, y: gpu_eft.two_sum(x, y, xp=jnp))(a_vals, b_vals)
    sd_jax, ed_jax = jax.jit(lambda x, y: gpu_eft.two_diff(x, y, xp=jnp))(a_vals, b_vals)

    np.testing.assert_array_equal(np.asarray(s_jax), s_np)
    np.testing.assert_array_equal(np.asarray(e_jax), e_np)
    np.testing.assert_array_equal(np.asarray(sd_jax), sd_np)
    np.testing.assert_array_equal(np.asarray(ed_jax), ed_np)

    for a, b, s, e, sd, ed in zip(a_vals, b_vals, s_np, e_np, sd_np, ed_np, strict=True):
        assert Decimal.from_float(float(s)) + Decimal.from_float(float(e)) == (
            Decimal.from_float(float(a)) + Decimal.from_float(float(b))
        )
        assert Decimal.from_float(float(sd)) + Decimal.from_float(float(ed)) == (
            Decimal.from_float(float(a)) - Decimal.from_float(float(b))
        )

    # Adversarial tiny-increment accumulation: naive FP64 loses all 10000 * 1e-17 == 1e-13!
    n_steps = 10_000
    inc = np.full((n_steps,), 1e-17, dtype=np.float64)
    naive = 1.0
    for v in inc:
        naive += v
    assert naive == 1.0  # naive drops the entire increment

    k_tot, k_err = jax.jit(
        lambda vals: gpu_eft.compensated_accumulate(
            vals, initial=(jnp.float64(1.0), jnp.float64(0.0)), mode="kahan", xp=jnp
        )
    )(inc)
    k_recovered = Decimal.from_float(float(k_tot)) - Decimal.from_float(float(k_err))
    exact_target = Decimal(1) + Decimal(n_steps) * Decimal.from_float(1e-17)
    assert abs(float(k_recovered - exact_target)) < 1e-29

    # Cancelling large/small sequence: +1e8, 1e-11, -1e8
    cancel_seq = np.array([1e8, 1e-11, -1e8], dtype=np.float64)
    tw_hi, tw_lo = jax.jit(
        lambda vals: gpu_eft.compensated_accumulate(vals, mode="two_word", xp=jnp)
    )(cancel_seq)
    assert abs(float(tw_hi) + float(tw_lo) - 1e-11) < 1e-26

    # LedgerAccumulatorState multi-step update under vmap
    acc0 = gpu_eft.init_ledger_accumulators(np.zeros((4, 3), dtype=np.float64), xp=jnp)
    acc1 = jax.jit(
        lambda a: gpu_eft.accumulate_ledger_step(
            a,
            d_state=jnp.full((4, 3), 1e-16),
            d_exposure=jnp.full((4,), 2.5e-4),
            d_body_heat=jnp.full((4,), 1e-14),
            d_reaction_heat=jnp.full((4,), 2e-14),
            d_bath_work=jnp.full((4,), 3e-14),
            d_shaft_work=jnp.full((4,), 0.0),
            d_viscous_heat=jnp.full((4,), 0.0),
            xp=jnp,
        )
    )(acc0)
    np.testing.assert_allclose(np.asarray(acc1.exposure_hi), 2.5e-4, rtol=0, atol=1e-18)


# ------------------------------------------------------------------ 2. buffered_proton primitives


def test_buffered_proton_capacitor_motor_newton_and_secant_heat():
    """Buffered H+ root, capacitor voltage with signaling valence charge, warm-started Newton
    multi-shaft motor solve (1-2 iters), and secant ChannelHeat closing to < 1e-13 pJ."""
    # 2a. Buffered H+ equilibrium across both den >= 0 and den < 0 regimes
    totals = np.array([0.05, 5.0, 10.0, 20.0, 25.0], dtype=np.float64)
    buf = 20.0
    kd = 1e-4
    h_np = bpc.buffered_free_proton_single(totals, buf, kd, xp=np)
    h_jax = np.asarray(
        jax.jit(lambda x: bpc.buffered_free_proton_single(x, buf, kd, xp=jnp))(totals)
    )
    np.testing.assert_allclose(h_jax, h_np, rtol=1e-15, atol=0.0)
    resid = h_np + buf * h_np / (h_np + kd) - totals
    assert np.max(np.abs(resid) / totals) < 1e-14

    # 2b. Membrane capacitor voltage including signaling valence charge & exact dE/dc
    v_pL = 1e-3
    cap_F = 1e-13
    v0 = -0.12
    dp = np.array([0.002, 0.0, -0.001, 0.001], dtype=np.float64)
    pz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    sc = np.array([3.5, 4.5], dtype=np.float64)
    sref = np.array([4.0, 4.0], dtype=np.float64)
    sz = np.array([0.0, -2.0], dtype=np.float64)

    cap_st = bpc.membrane_capacitor_voltage(
        dp,
        pz,
        v0_V=v0,
        volume_pL=v_pL,
        capacitance_F=cap_F,
        signal_conc=sc,
        signal_ref=sref,
        signal_valence=sz,
        signal_unit_to_mM=1e-3,
        xp=np,
    )
    # Pool charge = +0.002 mM; signal charge = (-2)*(4.5 - 4.0)*1e-3 = -0.001 mM -> net +0.001 mM
    assert abs(float(cap_st.total_charge_mM) - 0.001) < 1e-16
    eps = 1e-4
    cap_p = bpc.membrane_capacitor_voltage(
        dp, pz, v0_V=v0, volume_pL=v_pL, capacitance_F=cap_F,
        signal_conc=sc + np.array([0.0, eps]), signal_ref=sref, signal_valence=sz, xp=np,
    )
    cap_m = bpc.membrane_capacitor_voltage(
        dp, pz, v0_V=v0, volume_pL=v_pL, capacitance_F=cap_F,
        signal_conc=sc - np.array([0.0, eps]), signal_ref=sref, signal_valence=sz, xp=np,
    )
    fd_deriv = (float(cap_p.energy_pJ) - float(cap_m.energy_pJ)) / (2.0 * eps)
    exact_deriv = 1e-3 * (-2.0) * F * v_pL * 1e-3 * float(cap_st.voltage_V)
    assert abs(fd_deriv - exact_deriv) < 1e-11 * abs(exact_deriv)

    # 2c. Warm-started Newton multi-shaft motor-group solve for configurable shaft counts (3 and 5)
    for n_shafts in (3, 5):
        mspec = bpc.MotorGroupSpec.make_symmetric(n_shafts=n_shafts)
        solve_jit = jax.jit(
            lambda cw, drv, h, ws, _ms=mspec: bpc.solve_motor_group_newton(
                _ms, cw, drv, h, warm_start=ws, xp=jnp
            )
        )
        for cw in range(n_shafts + 1):
            cold = solve_jit(
                jnp.int32(cw),
                jnp.float64(5.5),
                jnp.float64(1e-4),
                bpc.MotorGroupWarmStart(jnp.float64(0.0), jnp.float64(0.0), jnp.int32(-1)),
            )
            assert bool(cold.valid)
            scale_c = max(1.0, abs(float(cold.j0)), abs(float(cold.j1)))
            assert float(cold.max_residual) / scale_c < 1e-13
            assert float(cold.motor_heat_pJ_per_s) >= 0.0
            assert abs(float(cold.work_pJ_per_s) - float(cold.viscous_pJ_per_s)) < 1e-14

            # Warm-start at a perturbed drive/proton step: must converge in 1-2 iterations!
            warm = solve_jit(
                jnp.int32(cw),
                jnp.float64(5.5002),
                jnp.float64(1.0001e-4),
                cold.warm_start,
            )
            assert bool(warm.valid)
            scale_w = max(1.0, abs(float(warm.j0)), abs(float(warm.j1)))
            assert float(warm.max_residual) / scale_w < 1e-13
            assert 1 <= int(warm.iterations) <= 2

    # 2d. Multi-step secant ChannelHeat exact world energy closure (< 1e-13 pJ)
    cfg = ls.BatchedSwimmerConfig.default_buffered_swimmer(backend="cpu", n_shafts=5)
    pool_delta = np.zeros(4, dtype=np.float64)
    species = np.array(cfg.species_ref_uM, dtype=np.float64)
    g0 = float(ls._compute_swimmer_gibbs_single(cfg, pool_delta, species, xp=np))

    bh_hi = bh_lo = rh_hi = rh_lo = bw_hi = bw_lo = sw_hi = sw_lo = 0.0
    pd_hi, pd_lo = pool_delta.copy(), np.zeros_like(pool_delta)
    sp_hi, sp_lo = species.copy(), np.zeros_like(species)
    ws = bpc.MotorGroupWarmStart(0.0, 0.0, -1)
    dt = 2.0e-4
    for step_idx in range(200):
        cw = 2 if (50 <= step_idx < 120) else 0
        g_conc = 12.0 + 10.0 * math.sin(0.05 * step_idx)
        pd_cur = pd_hi + pd_lo
        sp_cur = sp_hi + sp_lo
        body_r, port_r, sp_r, bw_r, v_st, _, motor, ok = ls._eval_swimmer_rates_single(
            cfg, pd_cur, sp_cur, g_conc, cw, ws, xp=np
        )
        assert bool(ok)
        ws = motor.warm_start
        hres = bpc.secant_channel_heat_step(
            pool_total_start_mM=np.asarray(cfg.pool_ref_mM) + pd_cur,
            pool_rate_mM_per_s=body_r,
            pool_mu_RT=np.asarray(cfg.pool_mu_RT),
            pool_valence=np.asarray(cfg.pool_valence),
            dt_s=dt,
            h_index=cfg.h_index,
            buffer_index=cfg.buffer_index,
            buffer_total_mM=cfg.buffer_total_mM,
            k_d_mM=cfg.k_d_mM,
            voltage_start_V=v_st,
            volume_pL=cfg.volume_pL,
            capacitance_F=cfg.capacitance_F,
            temperature_K=cfg.temperature_K,
            bath_work_pJ=dt * bw_r,
            shaft_work_pJ=dt * motor.work_pJ_per_s,
            port_pool_shift_mM=dt * port_r,
            species_start=sp_cur,
            species_shift=dt * sp_r,
            species_mu_RT=np.asarray(cfg.species_mu_RT),
            species_valence=np.asarray(cfg.species_valence),
            species_unit_to_mM=1e-3,
            xp=np,
        )
        assert bool(hres.valid)
        pd_hi, pd_lo = gpu_eft.two_word_add(pd_hi, pd_lo, dt * (body_r + port_r), xp=np)
        sp_hi, sp_lo = gpu_eft.two_word_add(sp_hi, sp_lo, dt * sp_r, xp=np)
        bh_hi, bh_lo = gpu_eft.two_word_add(bh_hi, bh_lo, hres.body_heat_pJ, xp=np)
        rh_hi, rh_lo = gpu_eft.two_word_add(rh_hi, rh_lo, hres.reaction_heat_pJ, xp=np)
        bw_hi, bw_lo = gpu_eft.two_word_add(bw_hi, bw_lo, dt * bw_r, xp=np)
        sw_hi, sw_lo = gpu_eft.two_word_add(sw_hi, sw_lo, dt * motor.work_pJ_per_s, xp=np)

    g_end = float(ls._compute_swimmer_gibbs_single(cfg, pd_hi + pd_lo, sp_hi + sp_lo, xp=np))
    closure = (g_end - g0) + (bh_hi + bh_lo) + (rh_hi + rh_lo) - (bw_hi + bw_lo) + (sw_hi + sw_lo)
    assert abs(float(closure)) < 1e-13


# ------------------------------------------------------------------ 3. Chebyshev & kinematics


def test_piecewise_chebyshev_lookup_and_discrete_bundle_kinematics():
    """16-knot piecewise degree-5 barycentric Chebyshev lookup and DiscreteMotorBundleState."""
    upper = 4.0
    n_issues, n_shafts = 4, 5
    lookup = _make_lookup_for_window(n_issues, n_shafts, upper, n_tables=2)
    eval_jit = jax.jit(
        lambda j, c, tid: lookup.evaluate(j, c, table_id=tid, xp=jnp)
    )

    # Exact knot hits (0 error)
    for k_idx in (0, 5, 10, 15):
        got = np.asarray(eval_jit(jnp.int32(2), jnp.float64(lookup.grid[k_idx]), jnp.int32(0)))
        np.testing.assert_allclose(got, lookup.data[0, k_idx, 2], rtol=0.0, atol=1e-15)

    # 3. Smooth interior accuracy (< 1e-10 for exact log-linear log-odds function!)
    for c_test in (2.3, 14.7, 55.2):
        got = np.asarray(eval_jit(jnp.int32(1), jnp.float64(c_test), jnp.int32(0)))
        expected = np.array(
            [
                upper
                / (
                    1.0
                    + math.exp(-(-0.8 + 0.45 * math.log(c_test / 18.5) + 0.02 - 0.05 * s))
                )
                for s in range(n_shafts)
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)

    # Constant-knot fast path (`same == True` on table 1, last shaft)
    got_t1 = np.asarray(eval_jit(jnp.int32(0), jnp.float64(31.4), jnp.int32(1)))
    assert abs(float(got_t1[-1]) - 0.25 * upper) < 1e-15

    # DiscreteMotorBundleState rotational diffusion kick orthonormality + disruption angle gain
    bd = ls.DiscreteMotorBundleState.initialize([1.0, 0.0, 0.0], n_shafts=5)
    bd = bd._replace(
        tangent=ls.perpendicular_unit(bd.heading, 0.7, xp=np),
        free_run_time_s=np.float64(0.05),
    )
    bd_k = ls.apply_rotational_diffusion_kick(bd, 1.3, 0.062, xp=np)
    assert abs(float(np.linalg.norm(bd_k.heading)) - 1.0) < 1e-14
    assert abs(float(np.linalg.norm(bd_k.tangent)) - 1.0) < 1e-14
    assert abs(float(np.dot(bd_k.heading, bd_k.tangent))) < 1e-14
    assert float(bd_k.free_run_time_s) == 0.0


# ------------------------------------------------------------------ 4. Batched window & 0-recompile


def test_batched_swimmer_window_all_policies_and_zero_recompile_cpu():
    """All 4 neutral issue policies, exact event-boundary sub-stepping, conservative continuum grid
    sampling/debit, world energy closure < 1e-13 pJ, and compile_count == 1 across 4 geometries."""
    cfg = ls.BatchedSwimmerConfig.default_buffered_swimmer(
        backend="cpu", n_shafts=5, step_ticks=8, exchange_ticks=4, issue_dt_s=0.0125
    )
    win = ls.BatchedSwimmerWindow(cfg)
    batch_size = 8
    n_issues = 4
    headings = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float64), (batch_size, 1))
    st0 = win.initial_state(headings, initial_conc_uM=18.5)

    # 4 distinct dynamic WorldFieldParams geometries (must compile ONCE!)
    grid_field = np.full((4, 4, 4), 14.0, dtype=np.float64)
    grid_field[:, :, 2:] = 26.0
    geometries = (
        ls.WorldFieldParams.analytical_slope(offset_um=0.0, scale=1.0),
        ls.WorldFieldParams.analytical_slope(offset_um=40.0, scale=2.0),
        ls.WorldFieldParams.analytical_band(
            offset_um=10.0, velocity_um_per_s=20.0, diffusivity_um2_per_s=12.0
        ),
        ls.WorldFieldParams.from_grid(
            grid_field, low_m=(-2e-5, -2e-5, -2e-5), spacing_m=(1e-5, 1e-5, 1e-5)
        ),
    )

    results = []
    for geom in geometries:
        inp = _make_batched_inputs(cfg, batch_size, n_issues, geom, grid_fallback_shape=(4, 4, 4))
        res = ls.LiveMotorSession.advance_batched_gpu(cfg, st0, inp, window=win)
        results.append((res, inp))
        assert win.compile_count == 1
        assert res.compile_count == 1
        assert bool(np.all(np.asarray(res.state.valid)))
        assert float(np.max(np.abs(np.asarray(res.world_energy_closure_pJ)))) < 1e-13
        # Verify exact event-boundary hits (entry, arc end, return, bundle disruption)
        assert bool(np.all(np.asarray(res.state.body.entries) >= 2))
        assert bool(np.all(np.asarray(res.state.body.returns) >= 2))
        assert bool(np.all(np.asarray(res.state.body.turns) >= 1))
        assert bool(np.all(np.asarray(res.state.arc_ends) >= 1))
        assert bool(np.all(np.asarray(res.state.body.disruption)[:, 0] > 0.0))

    # Verify all 4 issue policies produce their exact contract outputs on geometry 0
    res0, inp0 = results[0]
    prop0 = np.asarray(res0.proposed_rates)
    app0 = np.asarray(res0.applied_rates)
    # Policy 0 (linear): applied == proposed
    np.testing.assert_allclose(app0[0], prop0[0], rtol=0, atol=1e-15)
    # Policy 1 (direct): applied == baseline_rates
    base_bcast = np.broadcast_to(inp0.baseline_rates[1], app0[1].shape)
    np.testing.assert_allclose(app0[1], base_bcast, rtol=0, atol=1e-15)
    # Policy 2 (filtered): applied == imposed_rates
    np.testing.assert_allclose(app0[2], inp0.imposed_rates[2], rtol=0, atol=1e-15)
    # Policy 3 (lookup): applied[0] == lookup(0, initial_conc_uM)
    expected_lkp = np.asarray(
        inp0.lookup.evaluate(0, 18.5, table_id=int(inp0.table_ids[3]), xp=np)
    )
    np.testing.assert_allclose(app0[3, 0], expected_lkp, rtol=1e-14, atol=1e-14)

    # Different geometries actually change local exposure for moving swimmers (direction_sign != 0)
    st_s1 = results[0][0].state
    st_s2 = results[1][0].state
    exp_slope1 = np.asarray(st_s1.exposure_hi) + np.asarray(st_s1.exposure_lo)
    exp_slope2 = np.asarray(st_s2.exposure_hi) + np.asarray(st_s2.exposure_lo)
    assert abs(float(exp_slope1[0] - exp_slope2[0])) > 1e-3

    # Conservative batched continuum grid uptake debit helper (overlapping swimmers)
    grid0 = np.full((4, 4, 4), 10.0, dtype=np.float64)
    pos_m = np.array(
        [[1.5e-6, 1.5e-6, 1.5e-6], [1.6e-6, 1.5e-6, 1.5e-6], [2.4e-6, 2.2e-6, 1.8e-6]],
        dtype=np.float64,
    )
    uptake = np.array([0.2, 0.35, 0.15], dtype=np.float64)
    new_grid, sampled, ok = jax.jit(
        lambda g, p, u: cfe.batched_grid_exchange_debit(
            g,
            p,
            u,
            low_m=jnp.zeros(3),
            spacing_m=jnp.full(3, 1e-6),
            periodic_xyz=jnp.array([True, True, False]),
            xp=jnp,
        )
    )(grid0, pos_m, uptake)
    assert bool(ok)
    np.testing.assert_allclose(np.asarray(sampled), 10.0, rtol=1e-14, atol=1e-14)
    grid_sum = float(np.sum(np.asarray(new_grid)))
    mass_err = abs(grid_sum + float(np.sum(uptake)) - float(np.sum(grid0)))
    assert mass_err < 1e-13


# ------------------------------------------------------------------ 5. Fail-closed GPU guards


@pytest.mark.parametrize(
    "bad_xla_flags",
    [
        None,
        "",
        "--xla_gpu_deterministic_ops=false",
        "--xla_gpu_deterministic_ops=true --xla_gpu_deterministic_ops=false",
        "--noxla_gpu_deterministic_ops",
        "--xla_gpu_deterministic_ops=true --xla_gpu_deterministic_ops=0",
    ],
)
def test_all_three_gates_fail_closed_without_deterministic_gpu_flag(monkeypatch, bad_xla_flags):
    """All 3 lifted gates refuse GPU execution whenever --xla_gpu_deterministic_ops=true is missing
    or conflicted, and admit GPU (at the spec/guard layer) once unambiguously enabled."""
    if bad_xla_flags is None:
        monkeypatch.delenv("XLA_FLAGS", raising=False)
    else:
        monkeypatch.setenv("XLA_FLAGS", bad_xla_flags)

    assert not row_checks.has_gpu_deterministic_ops_flag()

    # Gate 1a: BatchedSwimmerWindow refuses unqualified GPU
    cfg_gpu = ls.BatchedSwimmerConfig.default_buffered_swimmer(backend="gpu")
    det_pat = "live_session_cpu_only.*--xla_gpu_deterministic_ops=true"
    with pytest.raises(ConfigError, match=det_pat):
        ls.BatchedSwimmerWindow(cfg_gpu)

    # Gate 1b: LiveMotorSession refuses unqualified GPU (direct preflight check + CFE spec)
    from cells.execution import windows as exec_windows

    raw_cpu = _minimal_gpu_cfe_rotor_raw(backend="cpu")
    spec_cpu = parse_spec(raw_cpu)
    spec_gpu_fake = replace(spec_cpu, execution=replace(spec_cpu.execution, backend="gpu"))
    with pytest.raises(ConfigError, match=cfe.UNSUPPORTED_COMP):
        ls.LiveMotorSession(spec_gpu_fake)
    with monkeypatch.context() as mp:
        mp.setattr(exec_windows, "_validate_simulation_spec", lambda s: s)
        with pytest.raises(ConfigError, match=det_pat):
            ls.LiveMotorSession(spec_gpu_fake)

    # Gate 2: buffered_proton_composition refuses unqualified GPU (keeping "cpu backend only" match)
    fake_rxn = SimpleNamespace(law=bpc.REACTIONS_LAW_ID, templates=(), reactions=(), species=())
    fake_spec = SimpleNamespace(
        execution=SimpleNamespace(backend="gpu", solver="imex_ars222"),
        model=SimpleNamespace(kinds=(), operators=()),
    )
    reason = bpc.passive_reactions_refusal(fake_spec, fake_rxn, require_buffer=False)
    assert reason is not None
    assert "cpu backend only" in reason
    assert "--xla_gpu_deterministic_ops=true" in reason

    # Gate 3: continuum_field_exchange refuses unqualified GPU
    with pytest.raises(ConfigError, match=cfe.UNSUPPORTED_COMP):
        cfe.refuse_attached(spec_gpu_fake)


def test_deterministic_gpu_flag_admits_gates_while_retaining_other_refusals(monkeypatch):
    """Setting XLA_FLAGS=--xla_gpu_deterministic_ops=true admits buffered_proton_composition and
    continuum_field_exchange@1 on backend='gpu' while retaining rk4/projective/X2 refusals."""
    monkeypatch.setenv("XLA_FLAGS", row_checks.GPU_DETERMINISTIC_FLAG)
    assert row_checks.has_gpu_deterministic_ops_flag()

    # Gate 2 admitted on deterministic GPU (still refuses rk4!)
    fake_rxn = SimpleNamespace(law=bpc.REACTIONS_LAW_ID, templates=(), reactions=(), species=())
    gpu_ok_spec = SimpleNamespace(
        execution=SimpleNamespace(backend="gpu", solver="imex_ars222"),
        model=SimpleNamespace(kinds=(), operators=()),
    )
    assert bpc.passive_reactions_refusal(gpu_ok_spec, fake_rxn, require_buffer=False) is None
    gpu_rk4_spec = SimpleNamespace(
        execution=SimpleNamespace(backend="gpu", solver="rk4"),
        model=SimpleNamespace(kinds=(), operators=()),
    )
    assert "refuses rk4" in (bpc.passive_reactions_refusal(gpu_rk4_spec, fake_rxn) or "")

    # Gate 3 admitted on deterministic GPU (retaining rk4, projective, X2, fine_windows refusals)
    spec_gpu = parse_spec(_minimal_gpu_cfe_rotor_raw(backend="gpu"))
    assert spec_gpu.execution.backend == "gpu"
    cfe.refuse_attached(spec_gpu)

    for bad_spec in (
        replace(spec_gpu, execution=replace(spec_gpu.execution, solver="rk4")),
        replace(spec_gpu, energy_check=object()),
        replace(spec_gpu, projective=object()),
        replace(spec_gpu, fine_windows=object()),
    ):
        with pytest.raises(ConfigError, match=cfe.UNSUPPORTED_COMP):
            cfe.refuse_attached(bad_spec)


# ------------------------------------------------------------------ 6. Real NVIDIA L4 GPU tests


@pytest.mark.skipif(not _gpu_available(), reason="CUDA GPU not available in this environment")
def test_real_l4_gpu_batched_swimmer_parity_energy_closure_and_zero_recompile(monkeypatch):
    """Real L4 GPU verification: CPU-vs-L4 parity (pos_err < 1e-12), world energy closure
    < 1e-13 pJ, warm-started Newton <= 2 iters, 0-recompile across 4 geometries, and
    fail-closed refusal when --xla_gpu_deterministic_ops=true is omitted."""
    # First confirm fail-closed refusal on a real GPU host when flag is absent
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    cfg_gpu = ls.BatchedSwimmerConfig.default_buffered_swimmer(
        backend="gpu", n_shafts=5, step_ticks=8, exchange_ticks=4, issue_dt_s=0.0125
    )
    with pytest.raises(ConfigError, match="--xla_gpu_deterministic_ops=true"):
        ls.BatchedSwimmerWindow(cfg_gpu)

    # Enable deterministic GPU ops (already active in XLA runtime when launched with XLA_FLAGS)
    monkeypatch.setenv("XLA_FLAGS", row_checks.GPU_DETERMINISTIC_FLAG)
    cfg_cpu = ls.BatchedSwimmerConfig.default_buffered_swimmer(
        backend="cpu", n_shafts=5, step_ticks=8, exchange_ticks=4, issue_dt_s=0.0125
    )

    win_cpu = ls.BatchedSwimmerWindow(cfg_cpu)
    win_gpu = ls.BatchedSwimmerWindow(cfg_gpu)
    assert win_gpu.device.platform == "gpu"

    batch_size = 16
    n_issues = 4
    rng = np.random.default_rng(123)
    raw_h = rng.normal(size=(batch_size, 3))
    headings = raw_h / np.linalg.norm(raw_h, axis=1, keepdims=True)
    st0_cpu = win_cpu.initial_state(headings, initial_conc_uM=18.5)
    st0_gpu = win_gpu.initial_state(headings, initial_conc_uM=18.5)

    slope_geom = ls.WorldFieldParams.analytical_slope(offset_um=15.0, scale=1.2)
    inp = _make_batched_inputs(
        cfg_gpu, batch_size, n_issues, slope_geom, grid_fallback_shape=(4, 4, 4)
    )

    res_cpu = win_cpu.advance(st0_cpu, inp)
    res_gpu = win_gpu.advance(st0_gpu, inp)

    assert res_gpu.backend == "gpu"
    assert win_gpu.compile_count == 1
    assert bool(np.all(np.asarray(res_cpu.state.valid)))
    assert bool(np.all(np.asarray(res_gpu.state.valid)))

    pos_err = float(
        np.max(
            np.abs(
                np.asarray(res_gpu.state.body.position_um)
                - np.asarray(res_cpu.state.body.position_um)
            )
        )
    )
    exp_cpu = np.asarray(res_cpu.state.exposure_hi) + np.asarray(res_cpu.state.exposure_lo)
    exp_gpu = np.asarray(res_gpu.state.exposure_hi) + np.asarray(res_gpu.state.exposure_lo)
    exp_err = float(np.max(np.abs(exp_gpu - exp_cpu)))
    closure_cpu = float(np.max(np.abs(np.asarray(res_cpu.world_energy_closure_pJ))))
    closure_gpu = float(np.max(np.abs(np.asarray(res_gpu.world_energy_closure_pJ))))

    assert pos_err < 1e-12, f"CPU-vs-GPU pos_err={pos_err:.3e}"
    assert exp_err < 1e-12, f"CPU-vs-GPU exp_err={exp_err:.3e}"
    assert closure_cpu < 1e-13, f"CPU closure={closure_cpu:.3e} pJ"
    assert closure_gpu < 1e-13, f"GPU closure={closure_gpu:.3e} pJ"
    assert int(np.max(np.asarray(res_gpu.max_motor_newton_iters))) <= 2

    # Zero-recompile proof across 3 more dynamic WorldFieldParams geometries on real L4 GPU!
    grid_field = np.full((4, 4, 4), 12.0, dtype=np.float64)
    grid_field[:, :, 2:] = 28.0
    extra_geoms = (
        ls.WorldFieldParams.analytical_slope(offset_um=-30.0, scale=0.8),
        ls.WorldFieldParams.analytical_band(
            offset_um=5.0, velocity_um_per_s=15.0, diffusivity_um2_per_s=8.0
        ),
        ls.WorldFieldParams.from_grid(
            grid_field, low_m=(-2e-5, -2e-5, -2e-5), spacing_m=(1e-5, 1e-5, 1e-5)
        ),
    )
    for geom in extra_geoms:
        inp_g = _make_batched_inputs(
            cfg_gpu, batch_size, n_issues, geom, grid_fallback_shape=(4, 4, 4)
        )
        res_g = ls.LiveMotorSession.advance_batched_gpu(cfg_gpu, st0_gpu, inp_g, window=win_gpu)
        assert win_gpu.compile_count == 1
        assert bool(np.all(np.asarray(res_g.state.valid)))
        assert float(np.max(np.abs(np.asarray(res_g.world_energy_closure_pJ)))) < 1e-13

    # Empty mark array (B, 0, 7) on real L4 GPU
    inp_empty = inp._replace(
        marks=np.zeros((batch_size, 0, 7), dtype=np.float64),
        mark_counts=np.zeros(batch_size, dtype=np.int32),
    )
    res_empty = ls.BatchedSwimmerWindow(cfg_gpu).advance(st0_gpu, inp_empty)
    assert bool(np.all(np.asarray(res_empty.state.valid)))
    assert bool(np.all(np.asarray(res_empty.state.body.entries) == 0))
    assert float(np.max(np.abs(np.asarray(res_empty.world_energy_closure_pJ)))) < 1e-13


def test_audit_regressions_fail_closed_domain_clamping_empty_marks_and_grid_guards():
    """Focused regression checks for audit findings #3, #4, #5, #6, #7, and #8."""
    # #3: mean_log and _relative_ideal_gibbs_rt never mask <= 0 or NaN to finite values
    ml_jit = jax.jit(lambda a, d: bpc.mean_log(a, d, xp=jnp))
    for bad_a, bad_d in ((0.0, 0.5), (-2.0, 0.5), (float("nan"), 0.1), (1.0, -1.0), (1.0, -2.0)):
        assert math.isnan(float(bpc.mean_log(bad_a, bad_d, xp=np)))
        assert math.isnan(float(ml_jit(jnp.float64(bad_a), jnp.float64(bad_d))))

    g_zero = float(bpc._relative_ideal_gibbs_rt(0.0, 2.0, 0.5, xp=np))
    assert math.isfinite(g_zero)
    assert math.isnan(float(bpc._relative_ideal_gibbs_rt(-0.1, 2.0, 0.5, xp=np)))
    assert math.isnan(float(bpc._relative_ideal_gibbs_rt(1.0, 0.0, 0.5, xp=np)))

    # #3: secant_channel_heat_step returns valid=False on negative/depleting pools or species
    bad_heat = bpc.secant_channel_heat_step(
        pool_total_start_mM=np.array([10.0, 20.0, -1.0, 1.0]),
        pool_rate_mM_per_s=np.zeros(4),
        pool_mu_RT=np.zeros(4),
        pool_valence=np.array([1.0, 0.0, 0.0, 0.0]),
        dt_s=1e-3,
        h_index=0,
        buffer_index=1,
        buffer_total_mM=20.0,
        k_d_mM=1e-4,
        voltage_start_V=-0.12,
        volume_pL=1e-3,
        capacitance_F=1e-13,
        temperature_K=310.0,
        bath_work_pJ=0.0,
        species_start=np.array([-1.0, 4.0]),
        species_shift=np.zeros(2),
        species_mu_RT=np.zeros(2),
        species_valence=np.array([0.0, -2.0]),
        xp=np,
    )
    assert not bool(bad_heat.valid)

    bad_end_heat = bpc.secant_channel_heat_step(
        pool_total_start_mM=np.array([10.0, 20.0, 0.5, 1.0]),
        pool_rate_mM_per_s=np.array([0.0, 0.0, -1000.0, 0.0]),
        pool_mu_RT=np.zeros(4),
        pool_valence=np.array([1.0, 0.0, 0.0, 0.0]),
        dt_s=1e-3,
        h_index=0,
        buffer_index=1,
        buffer_total_mM=20.0,
        k_d_mM=1e-4,
        voltage_start_V=-0.12,
        volume_pL=1e-3,
        capacitance_F=1e-13,
        temperature_K=310.0,
        bath_work_pJ=0.0,
        xp=np,
    )
    assert not bool(bad_end_heat.valid)

    # #4: PiecewiseChebyshevLookup clamps finite out-of-range queries & propagates NaN
    lookup = _make_lookup_for_window(2, 5, 4.0, n_tables=1)
    eval_jit = jax.jit(lambda c: lookup.evaluate(jnp.int32(0), c, table_id=jnp.int32(0), xp=jnp))
    for low_c in (-5.0, 0.0, 1e-6, 0.5, float(lookup.grid[0])):
        np.testing.assert_allclose(np.asarray(eval_jit(jnp.float64(low_c))), lookup.data[0, 0, 0])
    for hi_c in (float(lookup.grid[15]), 200.0, 1e4, 1e12):
        np.testing.assert_allclose(np.asarray(eval_jit(jnp.float64(hi_c))), lookup.data[0, 15, 0])
    for nonfin in (float("nan"), float("inf"), float("-inf")):
        assert bool(np.all(np.isnan(np.asarray(eval_jit(jnp.float64(nonfin))))))

    # #5, #6, #8a: empty marks (B, 0, 7), 1-ULP arc_ends alignment, and past marks fail-closed
    cfg = ls.BatchedSwimmerConfig.default_buffered_swimmer(
        backend="cpu", n_shafts=5, step_ticks=4, exchange_ticks=2, issue_dt_s=0.01
    )
    win = ls.BatchedSwimmerWindow(cfg)
    headings = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    st0 = win.initial_state(headings, initial_conc_uM=18.5)
    world = ls.WorldFieldParams.analytical_slope(offset_um=0.0, scale=1.0)
    base_inp = _make_batched_inputs(cfg, 2, 1, world, grid_fallback_shape=(2, 2, 2))

    # #5: empty mark array (2, 0, 7)
    empty_inp = base_inp._replace(
        marks=np.zeros((2, 0, 7), dtype=np.float64),
        mark_counts=np.zeros(2, dtype=np.int32),
    )
    res_empty = win.advance(st0, empty_inp)
    assert bool(np.all(np.asarray(res_empty.state.valid)))
    assert bool(np.all(np.asarray(res_empty.state.body.entries) == 0))

    # #6 & #8a: swimmer 0 exercises 1-ULP arc_end coincidence; swimmer 1 has a past mark (< 0)
    h = cfg.h_phys_s
    marks_edge = np.full((2, 4, 7), ls._INF_TIME_S, dtype=np.float64)
    marks_edge[0, 0] = [0.2 * h, 0.0, 1.0, 0.001, 0.4 * h, 0.8, 0.5]
    marks_edge[0, 1] = [0.5 * h, 0.0, -1.0, 0.5, 0.4 * h, 0.8, 0.5]
    marks_edge[0, 2] = [0.6 * h, 1.0, 2.0, 0.001, 0.4 * h, 0.8, 1.2]
    marks_edge[0, 3] = [1.2 * h, 1.0, -2.0, 0.5, 0.4 * h, 0.8, 1.2]
    marks_edge[1, 0] = [-0.001, 0.0, 1.0, 0.001, 0.4 * h, 0.8, 0.5]
    edge_inp = base_inp._replace(
        marks=marks_edge,
        mark_counts=np.array([4, 1], dtype=np.int32),
    )
    res_edge = win.advance(st0, edge_inp)
    assert bool(np.asarray(res_edge.state.valid)[0])
    assert int(np.asarray(res_edge.state.body.turns)[0]) == 2
    assert int(np.asarray(res_edge.state.arc_ends)[0]) == 2
    assert not bool(np.asarray(res_edge.state.valid)[1])
    assert float(np.asarray(res_edge.state.time_s)[1]) >= 0.0

    # #7 & #8b: NaN positions, negative input grid, and constant-folded nearest face boundary
    grid_pos = np.arange(1, 28, dtype=np.float64).reshape((3, 3, 3))
    nan_pos = np.array([[float("nan"), 1e-6, 1e-6]], dtype=np.float64)
    for fp_kind in ("nearest", "trilinear"):
        s_val = cfe.batched_grid_sample_uM(
            grid_pos, nan_pos, low_m=np.zeros(3), spacing_m=np.full(3, 5e-6),
            footprint_kind=fp_kind, xp=np,
        )
        assert math.isnan(float(s_val[0]))
        _, s_deb, ok_deb = cfe.batched_grid_exchange_debit(
            grid_pos, nan_pos, np.array([0.1]), low_m=np.zeros(3), spacing_m=np.full(3, 5e-6),
            footprint_kind=fp_kind, xp=np,
        )
        assert math.isnan(float(s_deb[0])) and not bool(ok_deb)

    bad_grid = grid_pos.copy()
    bad_grid[0, 0, 0] = -1.0
    _, _, ok_neg = cfe.batched_grid_exchange_debit(
        bad_grid, np.array([[1e-6, 1e-6, 1e-6]]), np.array([-5.0]),
        low_m=np.zeros(3), spacing_m=np.full(3, 5e-6), footprint_kind="nearest", xp=np,
    )
    assert not bool(ok_neg)

    # #8b: constant-folded JIT spacing_m=5e-6 agrees bit-for-bit with NumPy on exact face x=1e-5
    # for both B=1 and B=4 (verifying broadcast barrier on XLA-CPU B > 1 as well as GPU)
    face_pos = np.array(
        [
            [1.0e-5, 2.5e-6, 2.5e-6],
            [5.0e-6, 1.0e-5, 2.5e-6],
            [2.5e-6, 5.0e-6, 1.0e-5],
            [1.0e-5, 1.0e-5, 5.0e-6],
        ],
        dtype=np.float64,
    )
    near_np = cfe.batched_grid_sample_uM(
        grid_pos, face_pos, low_m=np.zeros(3), spacing_m=np.full(3, 5e-6),
        footprint_kind="nearest", xp=np,
    )
    near_jit = jax.jit(
        lambda g, p: cfe.batched_grid_sample_uM(
            g, p, low_m=jnp.zeros(3), spacing_m=jnp.full(3, 5e-6),
            footprint_kind="nearest", xp=jnp,
        )
    )(grid_pos, face_pos)
    np.testing.assert_array_equal(np.asarray(near_jit), near_np)


def _combined_transporter_gpu_raw(
    *,
    backend: str = "cpu",
    buffer_mode: str = "v1",
    include_couplings: bool = True,
    include_scheduled_controls: bool = True,
    kinetics: str = "serial",
    ion: str = "H",
    projective: bool = False,
) -> dict:
    """Minimal resolved_pump_tissue@3 world exercising coupled rotors, scheduled direction/drag/
    coupled-resistance controls, serial_loaded kinetics, and buffered proton rotor rows."""
    ln10 = math.log(10.0)
    c0_mM = 1000.0
    t_K = 310.0
    v_cell, v_bath = 1.0, 1e6
    area, cap = 5e-10, 5e-12
    v_m0 = -0.060
    pk_b = 7.2
    h_cell0 = c0_mM * 10.0 ** (-7.4)
    h_bath0 = c0_mM * 10.0 ** (-6.4)
    b_cell0 = 25.0
    kb = c0_mM * 10.0 ** (-pk_b)
    h_eq0 = h_cell0 + b_cell0 * h_cell0 / (h_cell0 + kb) if buffer_mode != "none" else h_cell0
    b_spec: dict = {"id": "B", "valence": -1, "standard_mu_RT": 0.0}
    if buffer_mode == "v1":
        b_spec["protonated_standard_mu_RT"] = -pk_b * ln10
    elif buffer_mode == "general":
        b_spec["forms"] = [
            {"id": "HB", "counts": {"H": 1}, "standard_mu_RT": -pk_b * ln10, "valence": 0}
        ]
    species = [
        {"id": "Na", "valence": 1, "standard_mu_RT": 0.0},
        {"id": "K", "valence": 1, "standard_mu_RT": 0.0},
        {"id": "Cl", "valence": -1, "standard_mu_RT": 0.0},
        {"id": "H", "valence": 1, "standard_mu_RT": 0.0},
        b_spec,
    ]
    cell_conc = {"Na": 10.0, "K": 140.0, "Cl": 20.0, "H": h_eq0, "B": b_cell0}
    bath_conc = {"Na": 145.0, "K": 5.0, "Cl": 150.0, "H": h_bath0, "B": 1e-9}
    valences = {"Na": 1, "K": 1, "Cl": -1, "H": 1, "B": -1}
    charge_per_fmol = F * 1e-15
    q_cell_fmol = cap * v_m0 / charge_per_fmol
    fixed_cell = q_cell_fmol - sum(valences[s] * cell_conc[s] * v_cell for s in valences)
    fixed_bath = -sum(valences[s] * bath_conc[s] * v_bath for s in valences)
    perm = dict.fromkeys(valences, 0.0)
    perm["K"] = 5e-10

    def _pop(pid: str, capacity: float) -> dict:
        if kinetics == "serial":
            return {
                "id": pid,
                "host": "membrane_0",
                "law": ion_rotary_serial.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": capacity,
                "roles": {"ion": ion},
                "parameters": {
                    "steps_per_turn": 10,
                    "intermediate_energy_kT": 1.5,
                    "inhibition_k_mM": 1e-3 if ion == "H" else 500.0,
                },
                "held_rows": [],
                "one_way": True,
            }
        return {
            "id": pid,
            "host": "membrane_0",
            "law": ion_rotary_step.DECLARED_ID,
            "orientation": {"N": "a"},
            "capacity_fmol_s": capacity,
            "roles": {"ion": ion},
            "parameters": {"steps_per_turn": 10, "load_share": 0.5, "voltage_share": 0.5},
            "held_rows": [],
            "one_way": True,
        }

    cap_pop = 1e-5 if ion == "H" else 1e-9
    r_mat_0 = [[0.08, 0.015], [0.015, 0.08]]
    r_mat_1 = [[0.10, -0.01], [-0.01, 0.10]]
    transporters_block: dict = {
        "populations": [_pop("m0", cap_pop), _pop("m1", cap_pop), _pop("m2", cap_pop)],
        "rotors": [
            {
                "id": "r0",
                "host": "membrane_0",
                "count": 10,
                "drag": {"value": 0.08, "per": "rad_per_s"},
                "turned_by": "m0",
                "external_source": "load",
            },
            {
                "id": "r1",
                "host": "membrane_0",
                "count": 10,
                "drag": {"value": 0.08, "per": "rad_per_s"},
                "turned_by": "m1",
                "external_source": "load",
            },
            {
                "id": "r2",
                "host": "membrane_0",
                "count": 10,
                "drag": {"value": 0.05, "per": "rad_per_s"},
                "turned_by": "m2",
                "external_source": "load",
            },
        ],
    }
    if include_couplings:
        transporters_block[transporter.ROTOR_COUPLINGS_KEY] = [
            {
                "id": "g0",
                "rotors": ["r0", "r1"],
                "resistance": {"per": "rad_per_s", "matrix": r_mat_0},
            }
        ]

    rotor_sched: list[dict] = [
        {"rotor_id": "r0", "torque": [{"time": 0.0, "torque_pN_nm": -0.2}]},
        {"rotor_id": "r1", "torque": [{"time": 0.0, "torque_pN_nm": -0.15}]},
        {"rotor_id": "r2", "torque": [{"time": 0.0, "torque_pN_nm": -0.1}]},
    ]
    if include_scheduled_controls:
        rotor_sched[0]["direction"] = [
            {"time": 0.0, "direction": 1},
            {"time": 0.002, "direction": -1},
        ]
        rotor_sched[1]["direction"] = [{"time": 0.0, "direction": 1}]
        rotor_sched[2]["drag"] = [{"time": 0.0, "drag": 0.05}, {"time": 0.002, "drag": 0.09}]

    dt, end = 1e-3, 0.004
    model_block: dict = {
        "id": "cells.model.resolved_pump_tissue@3",
        "temperature_K": t_K,
        "standard_concentration_mM": c0_mM,
        "species": species,
        "cells": [
            {
                "id": "cell_0",
                "volume_pL": v_cell,
                "initial_amount_fmol": {s: cell_conc[s] * v_cell for s in valences},
                "fixed_charge_equivalent_fmol": fixed_cell,
                "initial_charge_C": cap * v_m0,
            }
        ],
        "extracellular": [
            {
                "id": "bath",
                "volume_pL": v_bath,
                "initial_amount_fmol": {s: bath_conc[s] * v_bath for s in valences},
                "fixed_charge_equivalent_fmol": fixed_bath,
                "initial_charge_C": 0.0,
                "reservoir": True,
                "boundary_potential_V": 0.0,
            }
        ],
        "closure": {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_reference": None,
        },
        "membranes": [
            {
                "id": "membrane_0",
                "inside": "cell_0",
                "outside": "bath",
                "area_m2": area,
                "capacitance_F": cap,
                "permeability_m_per_s": perm,
                "law": "cells.route.constant_field@1",
                "pump": None,
                "calcium_pump": None,
            }
        ],
        "channels": [],
        "junctions": [],
        "faces": [],
        "heat_bookings": {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
        transporter.MODEL_KEY: transporters_block,
    }
    if buffer_mode == "v1":
        model_block[proton_buffer.MODEL_KEY] = [
            {
                "read_id": "cells.kind.rapid_proton_buffer@1",
                "proton_row": "H",
                "buffers": {"cell_0": ["B"]},
                "k_on_per_mM_s": {"B": 1e7},
            }
        ]
    elif buffer_mode == "general":
        model_block[proton_buffer.MODEL_KEY] = [
            {
                "read_id": "cells.binding.rapid_binding@1",
                "ligand_rows": ["H"],
                "proton_row": "H",
                "binders": {"cell_0": ["B"]},
                "k_on_per_mM_s": {"B": {"H": 1e7}},
            }
        ]

    exp_block: dict = {
        "end_time": end,
        "observation_times": [0.0, 0.002, end],
        "membrane_controls": [
            {"membrane_id": "membrane_0", "schedule": [{"time": 0.0, "availability": 1.0}]}
        ],
        "channel_controls": [],
        "pump_controls": [],
        "calcium_pump_controls": [],
        "junction_controls": [],
        "transporter_controls": [
            {"transporter_id": pid, "schedule": [{"time": 0.0, "availability": 1.0}]}
            for pid in ("m0", "m1", "m2")
        ],
        transporter.ROTOR_SCHEDULE_KEY: rotor_sched,
    }
    if include_couplings and include_scheduled_controls:
        exp_block[transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
            {
                "coupling_id": "g0",
                "per": "rad_per_s",
                "resistance": [
                    {"time": 0.0, "matrix": r_mat_0},
                    {"time": 0.002, "matrix": r_mat_1},
                ],
            }
        ]

    exec_block: dict = {
        "backend": backend,
        "solver": surface_imex.ARS222_ID,
        "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
        "precision": "float64",
        "dt": dt,
        "max_steps": 16,
        "capacity": 1,
        "extracellular_capacity": 1,
        "membrane_capacity": 1,
        "edge_capacity": 0,
        "face_capacity": 0,
        "channel_capacity": 0,
        "max_trace_bytes": 1 << 28,
        "jit": True,
        "material_balance_atol_fmol": dict.fromkeys(valences, 1e-10),
    }
    if projective:
        exec_block["projective"] = {
            "method": "cells.execution.projective_forward_euler@1",
            "burst_steps": 2,
            "jump": {"rule": "fixed", "steps": 2, "min_steps": 1},
        }
    return {
        "schema_version": 1,
        "model": model_block,
        "experiment": exp_block,
        "execution": exec_block,
    }


@pytest.mark.parametrize(
    "bad_xla_flags",
    [
        None,
        "--xla_gpu_deterministic_ops=true --xla_gpu_deterministic_ops=false",
    ],
)
def test_transporter_four_gpu_gates_fail_closed_and_admit_deterministic(monkeypatch, bad_xla_flags):
    """All 4 transporter.py rotor gates fail closed on missing or conflicting GPU flags."""
    for bad_env in (
        "",
        "--xla_gpu_deterministic_ops=false",
        "--xla_gpu_deterministic_ops=true --xla_gpu_deterministic_ops=false",
        "--noxla_gpu_deterministic_ops",
        "--xla_gpu_deterministic_ops=true --xla_gpu_deterministic_ops=0",
        "'unterminated",
    ):
        assert not transporter._has_gpu_deterministic_ops_flag({"XLA_FLAGS": bad_env})
    assert not transporter._has_gpu_deterministic_ops_flag({})
    assert transporter._has_gpu_deterministic_ops_flag(
        {"XLA_FLAGS": row_checks.GPU_DETERMINISTIC_FLAG}
    )

    if bad_xla_flags is None:
        monkeypatch.delenv("XLA_FLAGS", raising=False)
    else:
        monkeypatch.setenv("XLA_FLAGS", bad_xla_flags)

    # Gate 4a: coupled rotors (rotor_couplings)
    raw_coupled = _combined_transporter_gpu_raw(
        backend="gpu", buffer_mode="none", include_couplings=True,
        include_scheduled_controls=False, kinetics="monomial", ion="K",
    )
    with pytest.raises(ConfigError, match="coupled rotors.*cpu backend only"):
        parse_spec(raw_coupled)

    # Gate 4b: scheduled rotor direction, drag, and coupled resistance controls
    raw_sched = _combined_transporter_gpu_raw(
        backend="gpu", buffer_mode="none", include_couplings=False,
        include_scheduled_controls=True, kinetics="monomial", ion="K",
    )
    with pytest.raises(ConfigError, match="scheduled rotor direction.*cpu backend only"):
        parse_spec(raw_sched)

    # Gate 4c: serial_loaded kinetics (FR-78)
    raw_serial = _combined_transporter_gpu_raw(
        backend="gpu", buffer_mode="none", include_couplings=False,
        include_scheduled_controls=False, kinetics="serial", ion="K",
    )
    with pytest.raises(ConfigError, match="serial_loaded kinetics.*cpu backend only"):
        parse_spec(raw_serial)

    # Gate 4d: rotor_proton moving buffered proton rows (v1 buffered & general held_protons)
    raw_buf_v1 = _combined_transporter_gpu_raw(
        backend="gpu", buffer_mode="v1", include_couplings=False,
        include_scheduled_controls=False, kinetics="monomial", ion="H",
    )
    with pytest.raises(ConfigError, match="has no derivative"):
        parse_spec(raw_buf_v1)

    raw_buf_gen = _combined_transporter_gpu_raw(
        backend="gpu", buffer_mode="general", include_couplings=False,
        include_scheduled_controls=False, kinetics="monomial", ion="H",
    )
    with pytest.raises(ConfigError, match="moving buffered proton row.*cpu backend only"):
        parse_spec(raw_buf_gen)


def test_transporter_four_gpu_gates_admit_deterministic_and_keep_projective_refusals(monkeypatch):
    """Unambiguous --xla_gpu_deterministic_ops=true admits all 4 transporter.py rotor-extension
    gates individually and combined while keeping execution.projective refused."""
    monkeypatch.setenv("XLA_FLAGS", row_checks.GPU_DETERMINISTIC_FLAG)
    for raw_ok in (
        _combined_transporter_gpu_raw(
            backend="gpu", buffer_mode="none", include_couplings=True,
            include_scheduled_controls=False, kinetics="monomial", ion="K",
        ),
        _combined_transporter_gpu_raw(
            backend="gpu", buffer_mode="none", include_couplings=False,
            include_scheduled_controls=True, kinetics="monomial", ion="K",
        ),
        _combined_transporter_gpu_raw(
            backend="gpu", buffer_mode="none", include_couplings=False,
            include_scheduled_controls=False, kinetics="serial", ion="K",
        ),
        _combined_transporter_gpu_raw(
            backend="gpu", buffer_mode="v1", include_couplings=False,
            include_scheduled_controls=False, kinetics="monomial", ion="H",
        ),
        _combined_transporter_gpu_raw(
            backend="gpu", buffer_mode="general", include_couplings=False,
            include_scheduled_controls=False, kinetics="monomial", ion="H",
        ),
        _combined_transporter_gpu_raw(backend="gpu", buffer_mode="v1"),
        _combined_transporter_gpu_raw(backend="gpu", buffer_mode="general"),
    ):
        parsed = parse_spec(raw_ok)
        assert parsed.execution.backend == "gpu"

    for proj_kwargs in (
        dict(buffer_mode="none", include_couplings=True, include_scheduled_controls=False,
             kinetics="monomial", ion="K"),
        dict(buffer_mode="none", include_couplings=False, include_scheduled_controls=True,
             kinetics="monomial", ion="K"),
        dict(buffer_mode="none", include_couplings=False, include_scheduled_controls=False,
             kinetics="serial", ion="K"),
    ):
        with pytest.raises(ConfigError, match="execution.projective"):
            parse_spec(_combined_transporter_gpu_raw(backend="gpu", projective=True, **proj_kwargs))


@pytest.mark.skipif(not _gpu_available(), reason="CUDA GPU not available in this environment")
def test_real_l4_gpu_live_motor_session_with_continuum_field_exchange(monkeypatch):
    """End-to-end LiveMotorSession + continuum_field_exchange@1 + rotor on real NVIDIA L4 GPU
    matching CPU FP64 with auto live_direction/live_drag capabilities and compile_count == 1."""
    monkeypatch.setenv("XLA_FLAGS", row_checks.GPU_DETERMINISTIC_FLAG)

    spec_cpu = parse_spec(_minimal_gpu_cfe_rotor_raw(backend="cpu"))
    spec_gpu = parse_spec(_minimal_gpu_cfe_rotor_raw(backend="gpu"))

    with ls.LiveMotorSession(spec_cpu) as s_cpu, ls.LiveMotorSession(spec_gpu) as s_gpu:
        assert s_gpu._device.platform == "gpu"
        assert s_gpu._live_direction is True
        assert s_gpu._live_drag is True
        s_cpu.advance_to(0.01)
        s_gpu.advance_to(0.01)

        s_cpu.set_port_positions({"p0": (3.0e-6, 1.8e-6, 0.5e-6)})
        s_gpu.set_port_positions({"p0": (3.0e-6, 1.8e-6, 0.5e-6)})
        s_cpu.set_rotor_controls(torque={"r0": 0.05}, directions={"r0": -1}, drag={"r0": 0.12})
        s_gpu.set_rotor_controls(torque={"r0": 0.05}, directions={"r0": -1}, drag={"r0": 0.12})

        s_cpu.advance_to(0.03)
        s_gpu.advance_to(0.03)

        assert s_gpu.compile_count == 1
        f_cpu = s_cpu.field_readout()
        f_gpu = s_gpu.field_readout()
        np.testing.assert_allclose(
            f_gpu.sampled_concentration_mM, f_cpu.sampled_concentration_mM, rtol=1e-12, atol=1e-12
        )
        e_cpu = s_cpu.extents_readout()
        e_gpu = s_gpu.extents_readout()
        np.testing.assert_allclose(
            e_gpu.rotor_angle_rad, e_cpu.rotor_angle_rad, rtol=1e-12, atol=1e-12
        )


@pytest.mark.skipif(not _gpu_available(), reason="CUDA GPU not available in this environment")
@pytest.mark.parametrize("buffer_mode", ["v1", "general"])
def test_real_l4_gpu_combined_coupled_serial_scheduled_buffered_rotor_parity(
    monkeypatch, buffer_mode
):
    """Combined world with coupled rotors + scheduled direction/drag/coupled resistance +
    serial_loaded kinetics + buffered proton rows runs natively on real L4 GPU, passes all
    conservation/energy/rotor ledgers, and matches CPU FP64 within < 1e-12."""
    monkeypatch.setenv("XLA_FLAGS", row_checks.GPU_DETERMINISTIC_FLAG)

    spec_cpu = parse_spec(_combined_transporter_gpu_raw(backend="cpu", buffer_mode=buffer_mode))
    spec_gpu = parse_spec(_combined_transporter_gpu_raw(backend="gpu", buffer_mode=buffer_mode))
    assert spec_gpu.execution.backend == "gpu"

    res_cpu = runner.run(spec_cpu)
    res_gpu = runner.run(spec_gpu)

    # All conservation, energy, and rotor ledgers close on real L4 GPU
    assert res_gpu.diagnostics["max_rotor_energy_error_pJ"] <= 1e-16
    assert res_gpu.diagnostics["max_rotor_turns_error_rad"] <= 1e-10
    assert all(abs(r) <= tol for r, tol in end_pairs(res_gpu).values())

    # Exact CPU-vs-L4 GPU parity (< 1e-12) across EVERY final state field
    st_cpu = res_cpu.final.state
    st_gpu = res_gpu.final.state
    assert st_gpu._fields == st_cpu._fields
    for field_name in st_cpu._fields:
        arr_cpu = np.asarray(getattr(st_cpu, field_name))
        arr_gpu = np.asarray(getattr(st_gpu, field_name))
        np.testing.assert_allclose(
            arr_gpu,
            arr_cpu,
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"CPU vs L4 GPU mismatch on {field_name} ({buffer_mode})",
        )

    # Confirm direction reversal on r0 actually took effect at t=0.002 on GPU
    mid_idx = int(np.argmin(np.abs(np.asarray(res_gpu.times) - 0.002)))
    ang_mid = float(np.asarray(res_gpu.history.rotor_angle_rad)[mid_idx, 0])
    ang_end = float(np.asarray(st_gpu.rotor_angle_rad)[0])
    assert ang_mid > 0.0 and ang_end < ang_mid
