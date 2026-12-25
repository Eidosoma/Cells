"""Tests for Workstream 4: 4-tier zero-overhead GPU recording, hero replay, and @3 bridge.

Covers:
1. Unified 4-tier RecordingPolicy validation & fail-closed refusals.
2. Legacy D148 0-diff jaxpr invariance and static device gating of off/endpoint/viz/forensic.
3. 4-tier physics & RNG invariance (bitwise-identical endpoints across endpoint, study, viz,
   forensic, and legacy on both vectorized and scalar windowed paths, plus real unpatched
   surface_pump ARS222 verification).
4. Direct device-side simulated unwrapped rotor phase & body counter-roll quadrature + discrete
   switch event capture (zero cost when gated off).
5. Failure-instant RefusalSnapshot capture across all tiers (batch and world refusal modes).
6. Two-pass deterministic hero replay (BatchSpec + generic callable runner) and fail-closed
   EndpointParityError on planted nondeterminism.
7. Strictly pure-host zero-JAX import guard for cells.records.gpu_spatial_replay.
8. End-to-end @3 export (populations@1 including 10,000-body scale, body_model@1 rod_bacterium
   with simulated flagellar tracks, events@1, field_rule@1, field_grid@1, field_exchange@1,
   comparisons) -> spatial_replay_validate -> visualizer/tools/pack_replay.py ->
   visualizer/tools/check_replay_package.py.
9. Live GPU L4 verification (when GPU backend and --xla_gpu_deterministic_ops=true are active).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.batch import BatchSpec, WorldSpec
from cells.execution.errors import NumericalError
from cells.execution.hero_replay import (
    DEFAULT_SWEEP_POLICY,
    BodyModelBinding,
    DiscreteSwitchEvent,
    EndpointParityError,
    ModelVizSchema,
    PopulationSchema,
    RecordingConfig,
    RecordingPolicy,
    RotorMountSpec,
    VizChannelSpec,
    initial_rotor_phase_state,
    make_rotor_omega_fn,
    replay_hero,
    replay_selected_worlds,
    resolve_recording_policy,
    stokes_counter_roll_omega,
    verify_endpoint_parity,
)
from cells.execution.row_checks import has_gpu_deterministic_ops_flag
from cells.execution.state import Checkpoint, initialise
from cells.execution.vector_windows import (
    WorldCheckError,
    _compiled_vector_window,
    _compiled_vector_window_recorded,
    _vector_window,
    _vector_window_recorded,
    plan_vector_windows,
    run_vector_sweep,
    run_vector_windowed,
    window_arguments,
    window_key,
)
from cells.execution.windows import WindowedResult, WindowPolicy, run_windowed
from cells.models import surface_pump
from cells.numerics import surface_imex as imex
from cells.records import gpu_spatial_replay as gsr
from cells.records import spatial_replay as sr_mod
from cells.records import spatial_replay_contract as C
from cells.records import spatial_replay_validate as V
from tests.batch_fixtures import short_spec
from validation.tissue import surface_pump_fixtures

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"


@pytest.fixture(scope="module", autouse=True)
def _enable_x64():
    jax.config.update("jax_enable_x64", True)


def _pump_spec(
    *,
    arm: str = "clamped",
    scale: float = 1.0,
    end_time: float = 0.002,
    dt: float = 0.0001,
    backend: str = "cpu",
    jit: bool = True,
):
    raw = surface_pump_fixtures.definition(arm, solver=imex.ARS222_ID)
    raw["execution"]["dt"] = dt
    raw["execution"]["backend"] = backend
    raw["execution"]["jit"] = jit
    raw["experiment"]["end_time"] = end_time
    n_steps = round(end_time / dt)
    obs_stride = max(1, n_steps // 4)
    obs_steps = sorted({0, *range(0, n_steps + 1, obs_stride), n_steps})
    raw["experiment"]["observation_times"] = [round(i * dt, 12) for i in obs_steps]
    for membrane in raw["model"]["membranes"]:
        membrane["pump"]["capacity_fmol_per_s"] *= scale
    return parse_spec(raw)


def _pump_cohort(scales, **kwargs) -> BatchSpec:
    worlds = tuple(WorldSpec(i + 1, _pump_spec(scale=s, **kwargs)) for i, s in enumerate(scales))
    return BatchSpec(worlds, len(worlds), 10**6, 2**31)


def _fast_surface_pump_step(state, dt, control, p, active):
    rate = p.pump_capacity * control.pump * 1e-3
    d_diss = jnp.abs(rate) * dt
    d_amt = jnp.zeros_like(state.amount_increment)
    d_amt = d_amt.at[0, 0].set(jnp.sum(rate) * dt)
    nxt = state._replace(
        amount_increment=state.amount_increment + d_amt,
        pump_dissipated_energy_pJ=state.pump_dissipated_energy_pJ + d_diss,
        pump_cycles=state.pump_cycles + rate * dt,
    )
    ok = jnp.all(jnp.isfinite(nxt.pump_dissipated_energy_pJ))
    return nxt, ok


def _fast_surface_pump_checks(prev, row, p, c, step_idx):
    bad = jnp.any(~jnp.isfinite(row.pump_dissipated_energy_pJ))
    failed = jnp.zeros((len(surface_pump.DEVICE_CHECKS),), dtype=jnp.bool_).at[0].set(bad)
    diags = jnp.zeros((len(surface_pump.DEVICE_DIAGNOSTICS),), dtype=jnp.float64)
    return failed, diags


def _fast_surface_pump_host_checks(history, spec, **kwargs):
    return {k: 0.0 for k in surface_pump.DEVICE_DIAGNOSTICS}


_CLAMPED_REFUSAL_THRESHOLD = (
    max(
        m["pump"]["capacity_fmol_per_s"]
        for m in surface_pump_fixtures.definition("clamped", solver=imex.ARS222_ID)["model"][
            "membranes"
        ]
    )
    * 1.5
)


def _fast_surface_pump_step_refuse_high_cap(state, dt, control, p, active):
    """Deterministic refusal hook: any world with scale > 1.5 refuses step 1."""
    nxt, ok = _fast_surface_pump_step(state, dt, control, p, active)
    is_high = jnp.max(p.pump_capacity) > _CLAMPED_REFUSAL_THRESHOLD
    bad = is_high & jnp.any(nxt.pump_dissipated_energy_pJ > 0.0)
    return jax.tree.map(lambda a, b: jnp.where(bad, a, b), state, nxt), ok & ~bad


def _patch_fast_surface_pump_step(monkeypatch):
    """Lightweight conserved SurfaceKineticState step & checks for fast (< 1 s) CPU tests."""
    monkeypatch.setattr(surface_pump, "checked_step", _fast_surface_pump_step)
    monkeypatch.setattr(surface_pump, "device_checks", _fast_surface_pump_checks)
    monkeypatch.setattr(surface_pump, "check_values", _fast_surface_pump_host_checks)
    return _fast_surface_pump_step


def _gpu_ready() -> bool:
    if not has_gpu_deterministic_ops_flag():
        return False
    try:
        return bool(jax.devices("gpu"))
    except RuntimeError:
        return False


# ------------------------------------------------------------------ 1. RecordingPolicy validation


def test_recording_policy_validation_and_refusals():
    assert RecordingConfig is RecordingPolicy
    assert DEFAULT_SWEEP_POLICY == RecordingPolicy(tier="study")
    assert DEFAULT_SWEEP_POLICY.recording == "off"
    assert DEFAULT_SWEEP_POLICY.checks_enabled is True
    assert DEFAULT_SWEEP_POLICY.is_zero_frame is True

    # Aliases & 4 tiers
    assert RecordingPolicy(recording="off").tier == "study"
    assert RecordingPolicy(recording="viz").tier == "viz"
    assert RecordingPolicy(recording="full").tier == "forensic"
    assert RecordingPolicy(tier="endpoint").recording == "off"
    assert RecordingPolicy(tier="endpoint").checks_enabled is False
    assert RecordingPolicy(tier="viz", base_tier="endpoint").checks_enabled is False
    assert RecordingPolicy(tier="viz", base_tier="study").checks_enabled is True

    # Consistent stride + hz passes; conflicting fails closed
    p_viz = RecordingPolicy(
        recording="viz",
        viz_stride=10,
        viz_hz=20.0,
        viz_channels=("voltage", "amount"),
        accumulate_rotor_phases=True,
    )
    assert p_viz.resolve_stride(0.005) == 10
    with pytest.raises(ConfigError, match="Conflicting viz_stride"):
        p_viz.resolve_stride(0.001)
    assert RecordingPolicy(recording="viz", viz_hz=25.0).resolve_stride(0.001) == 40
    with pytest.raises(ConfigError, match="exceeds simulation step frequency"):
        RecordingPolicy(recording="viz", viz_hz=2000.0).resolve_stride(0.001)

    # Channel resolution & bitmask / mapping checks
    avail = ("amount", "voltage", "dissipation")
    assert p_viz.resolve_channels(avail) == ("voltage", "amount")
    mask_pol = RecordingPolicy(recording="viz", channel_mask={"voltage": True, "amount": False})
    assert mask_pol.resolve_channels(avail) == ("voltage",)
    bit_pol = RecordingPolicy(recording="viz", channel_mask=0b101)
    assert bit_pol.resolve_channels(avail) == ("amount", "dissipation")

    # Round-trip serialization & hashability
    rebuilt = RecordingPolicy.from_dict(p_viz.to_dict())
    assert rebuilt == p_viz
    assert hash(rebuilt) == hash(p_viz)

    # WindowPolicy D148 dataclass-field invariance & recording_policy equality/hash separation
    wp_legacy = WindowPolicy(1, "full")
    assert [f.name for f in dataclasses.fields(WindowPolicy)] == [
        "window_steps",
        "recording",
        "row_checks",
    ]
    assert dataclasses.asdict(wp_legacy) == {
        "window_steps": 1,
        "recording": "full",
        "row_checks": "host",
    }
    wp_study = WindowPolicy(10, "checkpoints", recording_policy=RecordingPolicy(tier="study"))
    wp_ep = WindowPolicy(10, "checkpoints", recording_policy=RecordingPolicy(tier="endpoint"))
    wp_none = WindowPolicy(10, "checkpoints")
    assert wp_study != wp_ep and wp_study != wp_none and wp_ep != wp_none
    assert len({hash(wp_study), hash(wp_ep), hash(wp_none)}) == 3
    assert WindowPolicy(**wp_study.to_dict()) == wp_study
    wp_replaced = copy.replace(wp_study, window_steps=20)
    assert wp_replaced.recording_policy == wp_study.recording_policy

    # Provenance explicitly flags omitted ledger checks on endpoint tier
    checks = ("domain", "charge", "dissipation")
    ep_prov = RecordingPolicy(tier="endpoint").provenance_summary(checks)
    assert ep_prov["ledgers_measured"] is False
    assert ep_prov["unmeasured_checks"] == ["domain", "charge", "dissipation"]
    assert "omitted" in ep_prov["provenance_notice"]
    st_prov = RecordingPolicy(tier="study").provenance_summary(checks)
    assert st_prov["ledgers_measured"] is True
    assert st_prov["unmeasured_checks"] == []

    # Fail-closed refusals
    for bad in ("none", "Full", "", 123, True):
        with pytest.raises(ConfigError):
            RecordingPolicy(recording=bad)  # type: ignore[arg-type]
        with pytest.raises(ConfigError):
            RecordingPolicy(tier=bad)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="Conflicting tier"):
        RecordingPolicy(tier="study", recording="full")
    with pytest.raises(ConfigError, match="viz_stride"):
        RecordingPolicy(recording="viz", viz_stride=0)
    with pytest.raises(ConfigError, match="viz_stride"):
        RecordingPolicy(recording="viz", viz_stride=True)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="viz_hz"):
        RecordingPolicy(recording="viz", viz_hz=-10.0)
    with pytest.raises(ConfigError, match="viz_hz"):
        RecordingPolicy(recording="viz", viz_hz=float("nan"))
    with pytest.raises(ConfigError, match="only valid with recording='viz'"):
        RecordingPolicy(recording="off", viz_stride=5)
    with pytest.raises(ConfigError, match="only valid with recording='viz'"):
        RecordingPolicy(recording="off", viz_channels=("voltage",))
    with pytest.raises(ConfigError, match="only valid with recording='viz'"):
        RecordingPolicy(tier="endpoint", channel_mask={"voltage": True})
    with pytest.raises(ConfigError, match="accumulate_rotor_phases"):
        RecordingPolicy(recording="off", accumulate_rotor_phases=True)
    with pytest.raises(ConfigError, match="incompatible with tier"):
        RecordingPolicy(tier="study", base_tier="endpoint")
    with pytest.raises(ConfigError, match="Unknown viz_channels"):
        RecordingPolicy(recording="viz", viz_channels=("nonexistent",)).resolve_channels(avail)
    with pytest.raises(ConfigError, match="Unknown channel_mask"):
        RecordingPolicy(recording="viz", channel_mask={"ghost": True}).resolve_channels(avail)
    with pytest.raises(ConfigError, match="bitmask"):
        RecordingPolicy(recording="viz", channel_mask=1 << 5).resolve_channels(avail)
    with pytest.raises(ConfigError, match="Conflicting viz_channels"):
        RecordingPolicy(
            recording="viz",
            viz_channels=("voltage",),
            channel_mask={"voltage": False, "amount": True},
        )
    # M1 regression guards: string viz_channels, unknown from_dict keys, tiny viz_hz overflow
    with pytest.raises(ConfigError, match="viz_channels"):
        RecordingPolicy.from_dict({"tier": "viz", "viz_channels": "xyz"})
    with pytest.raises(ConfigError, match="viz_channels"):
        resolve_recording_policy(tier="viz", viz_channels="xyz")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="Unknown RecordingPolicy"):
        RecordingPolicy.from_dict({"tier": "study", "bogus_key": 1})
    with pytest.raises(ConfigError, match="underflows|overflows"):
        RecordingPolicy(tier="viz", viz_hz=1e-320).resolve_stride(0.001)
    with pytest.raises(ConfigError, match="Pass either pass2_policy"):
        replay_selected_worlds(
            {1: np.array([1.0])},
            selected_worlds=[1],
            pass2_policy=RecordingPolicy(tier="viz", viz_stride=2),
            viz_stride=99,
            runner=lambda s, p, checkpoints=None: s,
        )
    with pytest.raises(ConfigError, match="viz_channels"):
        replay_selected_worlds(
            {1: np.array([1.0])},
            selected_worlds=[1],
            viz_channels="xyz",  # type: ignore[arg-type]
            runner=lambda s, p, checkpoints=None: s,
        )


# ------------------------------------------------------------------ 2. Legacy 0-diff jaxpr & gating


class _ToyState(NamedTuple):
    x: object
    v: object


def _toy_step(state, dt, control, params, active):
    nxt_v = state.v + dt * (params["accel"] + control)
    nxt_x = state.x + dt * 0.5 * (state.v + nxt_v)
    return _ToyState(nxt_x, nxt_v), jnp.all(jnp.isfinite(nxt_x)) & jnp.all(jnp.abs(nxt_x) < 1e3)


def _toy_checks(prev, row, params, constants, step_idx):
    bad = jnp.any(jnp.abs(row.x) > constants["limit"])
    return jnp.array([bad]), jnp.array([jnp.max(jnp.abs(row.x))])


def test_legacy_jaxpr_zero_diff_and_static_device_gating():
    B, W = 2, 3
    state0 = _ToyState(jnp.zeros((B, 2)), jnp.ones((B, 2)) * 0.5)
    steps = jnp.full((B, W), 0.1)
    counts = jnp.full((B,), W, dtype=jnp.int32)
    table = jnp.zeros((B, 2, 2))
    index = jnp.zeros((B, W), dtype=jnp.int32)
    slots = jnp.broadcast_to(jnp.arange(W, dtype=jnp.int32)[None, :], (B, W))
    origin = jnp.zeros((B,), dtype=jnp.int64)
    params = {"accel": jnp.full((B, 2), 0.25)}
    active = jnp.ones((B, 2), dtype=jnp.bool_)
    constants = {"limit": jnp.full((B,), 100.0)}
    base = (state0, steps, counts, table, index, slots, origin, params, active, constants)

    # Legacy _vector_window jaxpr is deterministic and exact 0-diff
    legacy_fn = lambda *a: _vector_window(*a, step=_toy_step, checks=_toy_checks, rows=W)  # noqa: E731
    assert str(jax.make_jaxpr(legacy_fn)(*base)) == str(jax.make_jaxpr(legacy_fn)(*base))

    def _rec_call(tier, run_checks, viz_stride=0, viz_rows=0, viz_ext=None):
        fn = lambda *a: _vector_window_recorded(  # noqa: E731
            *a,
            step=_toy_step,
            checks=_toy_checks,
            rows=W if tier == "forensic" else 0,
            record_tier=tier,
            run_checks=run_checks,
            viz_stride=viz_stride,
            viz_rows=viz_rows,
            viz_uniform=True,
            viz_extractor=viz_ext,
            accumulate_rotor_phases=False,
            rotor_omega_fn=None,
            discrete_extractor=None,
            max_discrete_events=0,
        )
        return fn, (*base, jnp.int32(0), (), ())

    fn_study, args_study = _rec_call("study", True)
    fn_ep, args_ep = _rec_call("endpoint", False)
    fn_viz, args_viz = _rec_call(
        "viz", True, viz_stride=4, viz_rows=2, viz_ext=lambda s, c, p, a: {"x": s.x}
    )
    fn_for, args_for = _rec_call("forensic", True)

    jaxpr_study = jax.make_jaxpr(fn_study)(*args_study)
    jaxpr_ep = jax.make_jaxpr(fn_ep)(*args_ep)
    jaxpr_viz = jax.make_jaxpr(fn_viz)(*args_viz)
    jaxpr_for = jax.make_jaxpr(fn_for)(*args_for)

    common_kw = dict(
        step=_toy_step,
        checks=_toy_checks,
        rows=0,
        viz_stride=0,
        viz_rows=0,
        viz_uniform=True,
        viz_extractor=None,
        accumulate_rotor_phases=False,
        rotor_omega_fn=None,
        discrete_extractor=None,
        max_discrete_events=0,
    )
    out_study = _compiled_vector_window_recorded(
        *args_study, record_tier="study", run_checks=True, **common_kw
    )
    out_ep = _compiled_vector_window_recorded(
        *args_ep, record_tier="endpoint", run_checks=False, **common_kw
    )
    out_legacy = _compiled_vector_window(*base, step=_toy_step, checks=_toy_checks, rows=W)

    assert out_study[4] == () and out_study[5] == () and out_study[6] == ()
    assert out_ep[4] == () and out_ep[5] == () and out_ep[6] == ()
    assert len(jaxpr_ep.out_avals) < len(jaxpr_for.out_avals)
    assert len(jaxpr_study.out_avals) < len(jaxpr_for.out_avals)
    assert "scatter" not in str(jaxpr_study)
    assert "scatter" not in str(jaxpr_ep)
    assert "cond[" in str(jaxpr_viz)
    np.testing.assert_array_equal(np.asarray(out_study[0].x), np.asarray(out_legacy[0].x))
    np.testing.assert_array_equal(np.asarray(out_ep[0].x), np.asarray(out_legacy[0].x))
    np.testing.assert_array_equal(np.asarray(out_study[3]), np.asarray(out_legacy[3]))


# ------------------------------------------------------------------ 3. 4-tier physics invariance


def test_four_tier_physics_and_rng_invariance(monkeypatch):
    """All 4 tiers (endpoint, study, viz, forensic) + legacy yield bitwise-identical endpoints."""
    _patch_fast_surface_pump_step(monkeypatch)
    spec = _pump_cohort([1.0, 1.15], arm="clamped", end_time=0.002, dt=0.0001)
    wpol = WindowPolicy(10, "checkpoints")

    plan_legacy = plan_vector_windows(spec, wpol)
    abs_args = window_arguments(plan_legacy, abstract=True)
    real_args = window_arguments(plan_legacy)
    assert window_key(abs_args.model, abs_args.args, abs_args.rows) == window_key(
        real_args.model, real_args.args, real_args.rows
    )

    res_legacy = run_vector_windowed(spec, wpol)
    res_endpoint = run_vector_windowed(spec, wpol, tier="endpoint")
    res_study = run_vector_sweep(spec, wpol)  # defaults to tier="study" / recording="off"
    res_viz = run_vector_windowed(
        spec,
        wpol,
        recording="viz",
        viz_stride=5,
        viz_channels=("pump_dissipated_energy_pJ",),
    )
    res_forensic = run_vector_windowed(spec, wpol, recording="full")

    for label, res in (
        ("endpoint", res_endpoint),
        ("study", res_study),
        ("viz", res_viz),
        ("forensic", res_forensic),
    ):
        report = verify_endpoint_parity(res_legacy, res, rtol=0.0, atol=0.0)
        assert report.bitwise_equal, f"{label} drifted from legacy"
        assert report.max_abs_diff == 0.0

    # Provenance & zero-overhead invariants
    assert res_endpoint.resources["recording"]["ledgers_measured"] is False
    assert len(res_endpoint.resources["recording"]["unmeasured_checks"]) >= 3
    assert res_endpoint.worlds[1].summary()["ledgers_measured"] is False
    assert res_endpoint.resources["peak_observation_transfer_bytes"] == 0
    assert res_endpoint.resources["total_viz_transfer_bytes"] == 0

    assert res_study.resources["recording"]["tier"] == "study"
    assert res_study.resources["recording"]["ledgers_measured"] is True
    assert res_study.resources["peak_observation_transfer_bytes"] == 0
    assert res_study.resources["total_viz_transfer_bytes"] == 0
    assert res_study.worlds[1].diagnostics == res_legacy.worlds[1].diagnostics

    # Viz decimation & memory savings vs forensic
    viz_traj = res_viz.resources["viz_telemetry"]
    assert viz_traj is not None
    assert viz_traj.step_indices.tolist() == [0, 5, 10, 15, 20]
    assert set(viz_traj.channels.keys()) == {"pump_dissipated_energy_pJ"}
    assert (
        res_viz.resources["total_viz_transfer_bytes"]
        < res_forensic.resources["peak_observation_transfer_bytes"]
    )
    np.testing.assert_array_equal(
        viz_traj.channels["pump_dissipated_energy_pJ"][-1, 0],
        np.asarray(res_legacy.worlds[1].final.state.pump_dissipated_energy_pJ),
    )
    np.testing.assert_array_equal(
        viz_traj.channels["pump_dissipated_energy_pJ"][-1, 1],
        np.asarray(res_legacy.worlds[2].final.state.pump_dissipated_energy_pJ),
    )

    # Scalar windows.run_windowed 4-tier parity (eager mode)
    # plus M3 verification: custom viz_extractor receives real (state, ctrl, params, active)
    # and tier="endpoint" skips host model.check_values across windows.
    s_spec = _pump_spec(arm="clamped", end_time=0.0002, dt=0.0001, jit=False)
    s_wpol = WindowPolicy(1, "checkpoints")
    s_leg = run_windowed(s_spec, s_wpol)

    check_calls = {"n": 0}
    orig_check = surface_pump.check_values

    def counting_check(*args, **kwargs):
        check_calls["n"] += 1
        return orig_check(*args, **kwargs)

    monkeypatch.setattr(surface_pump, "check_values", counting_check)
    s_ep = run_windowed(s_spec, s_wpol, tier="endpoint")
    assert check_calls["n"] == 0, f"tier='endpoint' called host check_values {check_calls['n']}x"
    monkeypatch.setattr(surface_pump, "check_values", orig_check)

    s_st = run_windowed(s_spec, s_wpol, recording="off")
    seen_args = []

    def custom_scalar_extractor(state, control, params, active):
        assert control is not None and params is not None and active is not None
        seen_args.append((float(np.sum(params.pump_capacity)), float(np.sum(control.pump))))
        return {"scaled_diss": np.asarray(state.pump_dissipated_energy_pJ)}

    s_vz = run_windowed(
        s_spec,
        s_wpol,
        recording="viz",
        viz_stride=2,
        viz_channels=("scaled_diss",),
        viz_extractor=custom_scalar_extractor,
    )
    assert len(seen_args) == 2  # steps 0, 2
    s_fr = run_windowed(s_spec, s_wpol, recording="full")
    for other in (s_ep, s_st, s_vz, s_fr):
        for a, b in zip(s_leg.final.state, other.final.state, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert s_ep.resources["recording"]["ledgers_measured"] is False
    assert s_ep.summary()["ledgers_measured"] is False
    assert s_vz.resources["viz_telemetry"].step_indices.tolist() == [0, 2]


def test_real_unpatched_model_and_recorded_cache_reuse(monkeypatch):
    """Unpatched scalar model parity + _RECORDED_EXECUTABLES cache reuse (0.0 s repeat compile)."""
    # Unpatched real engine model (reaction_transport_single, eager, < 0.2 s on single CPU)
    rt_spec = short_spec("reaction_transport_single", end=0.04, jit=False)
    rt_leg = run_windowed(rt_spec, WindowPolicy(2, "checkpoints"))
    rt_off = run_windowed(rt_spec, WindowPolicy(2, "checkpoints"), recording="off")
    rt_ep = run_windowed(rt_spec, WindowPolicy(2, "checkpoints"), tier="endpoint")
    rt_viz = run_windowed(rt_spec, WindowPolicy(2, "checkpoints"), recording="viz", viz_stride=2)
    for other in (rt_off, rt_ep, rt_viz):
        for a, b in zip(rt_leg.final.state, other.final.state, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert rt_viz.resources["viz_telemetry"].step_indices.tolist() == [0, 2]

    # Compiled vector_windows cache hit (compile_seconds == 0.0) across study & viz
    _patch_fast_surface_pump_step(monkeypatch)
    spec_vec = _pump_cohort([1.0, 1.1], arm="clamped", end_time=0.002, dt=0.0001, jit=True)
    wpol = WindowPolicy(10, "checkpoints")
    res_study = run_vector_sweep(spec_vec, wpol)
    res_repeat = run_vector_sweep(spec_vec, wpol)
    assert res_repeat.timings["compile_seconds"] == 0.0
    parity = verify_endpoint_parity(res_study, res_repeat, rtol=0.0, atol=0.0)
    assert parity.bitwise_equal is True and parity.max_abs_diff == 0.0

    res_viz1 = run_vector_windowed(
        spec_vec, wpol, recording="viz", viz_stride=5, viz_channels=("pump_dissipated_energy_pJ",)
    )
    res_viz2 = run_vector_windowed(
        spec_vec, wpol, recording="viz", viz_stride=5, viz_channels=("pump_dissipated_energy_pJ",)
    )
    assert res_viz2.timings["compile_seconds"] == 0.0
    assert verify_endpoint_parity(res_viz1, res_viz2, rtol=0.0, atol=0.0).bitwise_equal is True
    assert res_viz2.timings["execute_seconds"] > 0.0


def test_viz_refusals_world_and_heterogeneous_clocks(monkeypatch):
    """B1 regressions: refusals='world' failure, heterogeneous horizons, and heterogeneous dt."""
    fast_step = _patch_fast_surface_pump_step(monkeypatch)

    # (a) refusals="world" with world 1 (scale=2.0) failing in window 0, world 2 surviving 20 steps
    spec_ref = _pump_cohort([2.0, 1.0], arm="clamped", end_time=0.002, dt=0.0001)
    monkeypatch.setattr(surface_pump, "checked_step", _fast_surface_pump_step_refuse_high_cap)
    res_ref = run_vector_windowed(
        spec_ref,
        WindowPolicy(10, "checkpoints"),
        refusals="world",
        recording="viz",
        viz_stride=5,
        viz_channels=("pump_dissipated_energy_pJ",),
    )
    assert 1 in res_ref.refusals and 2 in res_ref.worlds
    vt_ref = res_ref.resources["viz_telemetry"]
    assert vt_ref.step_indices.tolist() == [0, 5, 10, 15, 20]
    np.testing.assert_allclose(vt_ref.times, [0.0, 0.0005, 0.001, 0.0015, 0.002], atol=1e-15)
    assert vt_ref.valid[:, 1].tolist() == [1, 1, 1, 1, 1]
    assert vt_ref.valid[1:, 0].tolist() == [0, 0, 0, 0]
    np.testing.assert_array_equal(
        vt_ref.channels["pump_dissipated_energy_pJ"][-1, 1],
        np.asarray(res_ref.worlds[2].final.state.pump_dissipated_energy_pJ),
    )

    # Restore clean fast_step for heterogeneous horizon & dt tests
    monkeypatch.setattr(surface_pump, "checked_step", fast_step)

    # (b) Heterogeneous horizons: world 1 = 7 steps, world 2 = 20 steps, window_steps=10, stride=5
    spec_het_h = BatchSpec(
        (
            WorldSpec(1, _pump_spec(scale=1.0, end_time=0.0007, dt=0.0001)),
            WorldSpec(2, _pump_spec(scale=1.2, end_time=0.0020, dt=0.0001)),
        ),
        2,
        10**6,
        2**31,
    )
    plan_het_h = plan_vector_windows(
        spec_het_h,
        WindowPolicy(10, "checkpoints"),
        recording="viz",
        viz_stride=5,
        viz_channels=("pump_dissipated_energy_pJ",),
    )
    assert plan_het_h.viz_uniform is False
    res_het_h = run_vector_windowed(
        spec_het_h,
        WindowPolicy(10, "checkpoints"),
        recording="viz",
        viz_stride=5,
        viz_channels=("pump_dissipated_energy_pJ",),
    )
    vt_h = res_het_h.resources["viz_telemetry"]
    assert vt_h.times.ndim == 2 and vt_h.times.shape == (5, 2)
    w1_mask = vt_h.valid[:, 0].astype(bool)
    w2_mask = vt_h.valid[:, 1].astype(bool)
    assert vt_h.step_indices[w1_mask, 0].tolist() == [0, 5, 7]
    np.testing.assert_allclose(vt_h.times[w1_mask, 0], [0.0, 0.0005, 0.0007], atol=1e-15)
    np.testing.assert_array_equal(
        vt_h.channels["pump_dissipated_energy_pJ"][w1_mask, 0][-1],
        np.asarray(res_het_h.worlds[1].final.state.pump_dissipated_energy_pJ),
    )
    assert vt_h.step_indices[w2_mask, 1].tolist() == [0, 5, 10, 15, 20]
    np.testing.assert_allclose(
        vt_h.times[w2_mask, 1], [0.0, 0.0005, 0.001, 0.0015, 0.002], atol=1e-15
    )
    np.testing.assert_array_equal(
        vt_h.channels["pump_dissipated_energy_pJ"][w2_mask, 1][-1],
        np.asarray(res_het_h.worlds[2].final.state.pump_dissipated_energy_pJ),
    )

    # (c) Heterogeneous dt with explicit viz_stride=5: world 1 dt=1e-4, world 2 dt=2e-4 (10 steps)
    spec_het_dt = BatchSpec(
        (
            WorldSpec(1, _pump_spec(scale=1.0, end_time=0.0010, dt=0.0001)),
            WorldSpec(2, _pump_spec(scale=1.2, end_time=0.0020, dt=0.0002)),
        ),
        2,
        10**6,
        2**31,
    )
    res_het_dt = run_vector_windowed(
        spec_het_dt,
        WindowPolicy(10, "checkpoints"),
        recording="viz",
        viz_stride=5,
        viz_channels=("pump_dissipated_energy_pJ",),
    )
    vt_dt = res_het_dt.resources["viz_telemetry"]
    assert vt_dt.times.ndim == 2 and vt_dt.times.shape == (3, 2)
    np.testing.assert_allclose(vt_dt.times[:, 0], [0.0, 0.0005, 0.0010], atol=1e-15)
    np.testing.assert_allclose(vt_dt.times[:, 1], [0.0, 0.0010, 0.0020], atol=1e-15)
    assert vt_dt.step_indices[:, 0].tolist() == [0, 5, 10]
    assert vt_dt.step_indices[:, 1].tolist() == [0, 5, 10]


def _toggle_every_step(state, control, params, active):
    per_step = jnp.sum(jnp.abs(params.pump_capacity * control.pump * 1e-3)) * 0.0001
    step_num = jnp.round(jnp.sum(state.pump_dissipated_energy_pJ) / per_step).astype(jnp.int32)
    return jnp.array([step_num & 1], dtype=jnp.int32)


def test_forensic_discrete_events_preserved_and_viz_overflow_exposed(monkeypatch):
    """M2 regressions: forensic preserves discrete_events & VizTrajectory exposes overflow."""
    _patch_fast_surface_pump_step(monkeypatch)
    spec = _pump_cohort([1.0, 1.1], arm="clamped", end_time=0.001, dt=0.0001)
    wpol = WindowPolicy(10, "checkpoints")

    res_forensic = run_vector_windowed(
        spec,
        wpol,
        recording_policy=RecordingPolicy(tier="forensic", max_discrete_events_per_window=3),
        discrete_extractor=_toggle_every_step,
    )
    assert "discrete_events" in res_forensic.resources
    assert len(res_forensic.resources["discrete_events"]) == 6  # 3 cap x 2 worlds
    assert res_forensic.resources["discrete_event_overflow"] > 0

    res_viz = run_vector_windowed(
        spec,
        wpol,
        recording_policy=RecordingPolicy(
            tier="viz",
            viz_stride=5,
            viz_channels=("pump_dissipated_energy_pJ",),
            max_discrete_events_per_window=3,
        ),
        discrete_extractor=_toggle_every_step,
    )
    vt = res_viz.resources["viz_telemetry"]
    assert len(vt.discrete_events) == 6
    assert vt.discrete_event_overflow == res_forensic.resources["discrete_event_overflow"]
    assert vt.has_discrete_event_overflow is True


# ------------------------------------------------------------------ 4. Rotor phases & events


def test_simulated_rotor_phases_counter_roll_and_discrete_events():
    """Exact multi-window trapezoidal rotor phase, Stokes counter-roll, and switch events."""
    B, W, N_ROT = 2, 10, 2
    dt = 0.05
    a0 = jnp.array([[10.0, -4.0], [6.0, 8.0]])
    slope = jnp.array([[2.0, 1.0], [-1.5, 0.5]])
    coupling = jnp.array([0.12, 0.08])

    class _SwimmerState(NamedTuple):
        t: object
        omega: object
        motor_dir: object

    def swim_step(state, step_dt, control, params, active):
        nxt_t = state.t + step_dt
        nxt_om = params["a0"] + params["slope"] * nxt_t
        sw = (nxt_t >= params["switch_t"]).astype(jnp.int32)
        nxt_dir = jnp.where(
            sw, jnp.array([1, 0], dtype=jnp.int32), jnp.array([0, 0], dtype=jnp.int32)
        )
        return _SwimmerState(nxt_t, nxt_om, nxt_dir), jnp.bool_(True)

    def swim_checks(prev, row, params, constants, step_idx):
        return jnp.array([jnp.bool_(False)]), jnp.array([jnp.float64(0.0)])

    rotor_fn = make_rotor_omega_fn(lambda s, c, p, a: s.omega, counter_roll_coupling=coupling)
    disc_fn = lambda s, c, p, a: s.motor_dir  # noqa: E731
    viz_fn = lambda s, c, p, a: {"t": s.t, "omega": s.omega}  # noqa: E731

    state = _SwimmerState(jnp.zeros((B,)), a0, jnp.zeros((B, N_ROT), dtype=jnp.int32))
    params = {"a0": a0, "slope": slope, "switch_t": jnp.array([0.35, 0.75])}
    active = jnp.ones((B, N_ROT), dtype=jnp.bool_)
    constants = jnp.zeros((B,))
    table = jnp.zeros((B, 2))
    index = jnp.zeros((B, W), dtype=jnp.int32)
    slots = jnp.zeros((B, W), dtype=jnp.int32)
    steps = jnp.full((B, W), dt)
    counts = jnp.full((B,), W, dtype=jnp.int32)

    om0, rom0 = jax.vmap(rotor_fn, in_axes=(0, 0, 0, 0))(state, table[:, 0], params, active)
    rstate = initial_rotor_phase_state(om0, rom0)
    prev_disc = state.motor_dir

    # Run 2 consecutive 10-step windows (T = 1.0 s, viz_stride = 5 -> 0.25, 0.50, 0.75, 1.00 s)
    viz_phases = []
    viz_rolls = []
    captured_steps = {0: [], 1: []}
    for w_idx in range(2):
        origin = jnp.full((B,), w_idx * W, dtype=jnp.int64)
        final, _, _, _, _, viz_out, rstate, ev_out = _compiled_vector_window_recorded(
            state,
            steps,
            counts,
            table,
            index,
            slots,
            origin,
            params,
            active,
            constants,
            jnp.int32(0),
            rstate,
            prev_disc,
            step=swim_step,
            checks=swim_checks,
            rows=0,
            record_tier="viz",
            run_checks=True,
            viz_stride=5,
            viz_rows=2,
            viz_uniform=True,
            viz_extractor=viz_fn,
            accumulate_rotor_phases=True,
            rotor_omega_fn=rotor_fn,
            discrete_extractor=disc_fn,
            max_discrete_events=8,
        )
        state = final
        prev_disc = ev_out[5]
        viz_phases.append(np.asarray(viz_out[2]))
        viz_rolls.append(np.asarray(viz_out[3]))
        es, ec, ep, en, cnt = [np.asarray(x) for x in ev_out[:5]]
        for b in range(B):
            for k in range(int(cnt[b])):
                captured_steps[b].append(
                    (int(es[b, k]), int(ec[b, k]), int(ep[b, k]), int(en[b, k]))
                )

    all_phases = np.concatenate(viz_phases, axis=0)
    all_rolls = np.concatenate(viz_rolls, axis=0)
    t_eval = np.array([0.25, 0.50, 0.75, 1.00])[:, None, None]
    expected_phases = np.asarray(a0)[None] * t_eval + 0.5 * np.asarray(slope)[None] * (t_eval**2)
    expected_rolls = stokes_counter_roll_omega(expected_phases, np.asarray(coupling))

    np.testing.assert_allclose(all_phases, expected_phases, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(all_rolls, expected_rolls, rtol=1e-12, atol=1e-12)
    assert float(all_phases[-1, 0, 0]) > 2.0 * np.pi
    assert captured_steps[0] == [(7, 0, 0, 1)]
    assert captured_steps[1] == [(15, 0, 0, 1)]


# ------------------------------------------------------------------ 5. Failure-instant snapshots


def test_failure_instant_refusal_snapshots_across_tiers(monkeypatch):
    _patch_fast_surface_pump_step(monkeypatch)
    spec = _pump_cohort([1.0, 2.0], arm="clamped", end_time=0.002, dt=0.0001)
    wpol = WindowPolicy(10, "checkpoints")
    monkeypatch.setattr(surface_pump, "checked_step", _fast_surface_pump_step_refuse_high_cap)

    for tier_kw in (
        {"tier": "endpoint"},
        {"tier": "study"},
        {"recording": "viz", "viz_stride": 5, "viz_channels": ("pump_dissipated_energy_pJ",)},
    ):
        with pytest.raises(WorldCheckError) as caught:
            run_vector_windowed(spec, wpol, **tier_kw)
        snap = caught.value.refusal_snapshot
        assert snap.world_id == 2
        assert snap.last_accepted_step_index == caught.value.step_index - 1
        assert snap.last_accepted_state is not None
        assert snap.ledgers_measured == (tier_kw.get("tier") != "endpoint")

    res_world = run_vector_windowed(spec, wpol, refusals="world", tier="study")
    assert 1 in res_world.worlds and 2 in res_world.refusals
    snaps = res_world.resources["refusal_snapshots"]
    assert 2 in snaps and snaps[2].world_id == 2 and snaps[2].tier == "study"


# ------------------------------------------------------------------ 6. Two-pass hero replay


def test_two_pass_hero_replay_and_planted_nondeterminism_refusal(monkeypatch):
    _patch_fast_surface_pump_step(monkeypatch)
    spec = _pump_cohort([1.0, 1.05, 1.10, 1.15], arm="clamped", end_time=0.002, dt=0.0001)
    wpol = WindowPolicy(10, "checkpoints")

    hero_res = replay_selected_worlds(
        spec,
        select_heroes=lambda p1: [2, 4],
        window_policy=wpol,
        recording="viz",
        viz_stride=5,
        viz_channels=("pump_dissipated_energy_pJ",),
    )
    assert hero_res.selected_worlds == (2, 4)
    assert hero_res.pass1_policy.tier == "study"
    assert hero_res.pass2_policy.tier == "viz"
    assert hero_res.parity.bitwise_equal is True
    assert hero_res.parity.max_abs_diff == 0.0
    assert hero_res.parity.pass1_world_count == 4
    assert hero_res.parity.pass2_world_count == 2
    assert hero_res.viz_telemetry is not None
    assert hero_res.viz_telemetry.world_ids == (2, 4)
    assert hero_res.viz_telemetry.step_indices.tolist() == [0, 5, 10, 15, 20]

    # Generic callable runner + planted nondeterminism fail-closed refusal
    ensemble = {w: np.array([float(w), float(w) * 2.0]) for w in range(8)}

    def deterministic_runner(sub, policy, checkpoints=None):
        return {w: vals * 1.5 + 0.25 for w, vals in sub.items()}

    res_gen = replay_hero(
        ensemble,
        selected_worlds=[1, 5],
        pass1_policy=RecordingPolicy(tier="endpoint"),
        pass2_policy=RecordingPolicy(recording="viz", viz_stride=4),
        runner=deterministic_runner,
    )
    assert res_gen.parity.bitwise_equal is True
    assert res_gen.parity.checked_worlds == (1, 5)

    call_count = {"n": 0}

    def nondeterministic_runner(sub, policy, checkpoints=None):
        call_count["n"] += 1
        drift = 1e-12 if call_count["n"] == 2 else 0.0
        return {w: vals * 1.5 + 0.25 + drift for w, vals in sub.items()}

    with pytest.raises(EndpointParityError, match="drifted between Pass 1 and Pass 2") as caught:
        replay_selected_worlds(
            ensemble,
            selected_worlds=[1, 5],
            runner=nondeterministic_runner,
            recording="viz",
            viz_stride=4,
        )
    assert isinstance(caught.value, NumericalError)
    assert isinstance(caught.value, RuntimeError)
    assert caught.value.report is not None
    assert caught.value.report.bitwise_equal is False
    assert caught.value.report.max_abs_diff == pytest.approx(1e-12, rel=1e-6)

    # B2 regression: Pass 2 dropping a selected hero OR returning an unexpected world fails closed
    p2_drop_calls = {"n": 0}

    def drop_hero_runner(sub, policy, checkpoints=None):
        p2_drop_calls["n"] += 1
        out = {w: vals * 1.5 + 0.25 for w, vals in sub.items()}
        if p2_drop_calls["n"] == 2:
            out.pop(5)
        return out

    with pytest.raises(EndpointParityError, match="missing expected hero world"):
        replay_selected_worlds(
            ensemble,
            selected_worlds=[1, 5],
            runner=drop_hero_runner,
            recording="viz",
            viz_stride=4,
        )

    p2_extra_calls = {"n": 0}

    def extra_hero_runner(sub, policy, checkpoints=None):
        p2_extra_calls["n"] += 1
        out = {w: vals * 1.5 + 0.25 for w, vals in sub.items()}
        if p2_extra_calls["n"] == 2:
            out[2] = ensemble[2] * 1.5 + 0.25
        return out

    with pytest.raises(EndpointParityError, match="unexpected extra world"):
        replay_selected_worlds(
            ensemble,
            selected_worlds=[1, 5],
            runner=extra_hero_runner,
            recording="viz",
            viz_stride=4,
        )

    # Finding 5c Repro 1: aliased mutable buffer mutated 1 -> 2 in Pass 2 MUST fail closed
    shared_buf = np.array([0.0], dtype=np.float64)
    alias_calls = {"n": 0}

    def aliasing_runner(sub, policy, checkpoints=None):
        alias_calls["n"] += 1
        shared_buf[:] = float(alias_calls["n"])
        return {k: shared_buf for k in sub}

    with pytest.raises(EndpointParityError, match="drifted between Pass 1 and Pass 2") as caught_a:
        replay_hero(
            {0: np.array([0.0])},
            selected_worlds=[0],
            runner=aliasing_runner,
            recording="viz",
            viz_stride=1,
        )
    assert caught_a.value.report is not None
    assert caught_a.value.report.bitwise_equal is False
    assert caught_a.value.report.max_abs_diff == pytest.approx(1.0)

    # Also fail closed if Pass 2 mutates the Pass 1 returned mapping in-place
    shared_map: dict[int, np.ndarray] = {}
    map_calls = {"n": 0}

    def mutating_map_runner(sub, policy, checkpoints=None):
        map_calls["n"] += 1
        for k in sub:
            shared_map[k] = np.array([float(map_calls["n"])], dtype=np.float64)
        return shared_map

    with pytest.raises(EndpointParityError, match="drifted between Pass 1 and Pass 2"):
        replay_hero(
            {0: np.array([0.0])},
            selected_worlds=[0],
            runner=mutating_map_runner,
            recording="viz",
            viz_stride=1,
        )

    # Finding 5c Repro 2: Checkpoint vs raw state (and container/type swaps) MUST fail closed
    raw_arr = np.array([1.0, 2.0], dtype=np.float64)
    raw_dict = {"x": raw_arr}
    raw_nt = _ToyState(x=raw_arr, v=np.array([3.0], dtype=np.float64))
    ckpt_dict = Checkpoint(state=raw_dict, layout=None, time=0.5, step_index=5, event_index=0)
    ckpt_arr = Checkpoint(state=raw_arr, layout=None, time=0.5, step_index=5, event_index=0)
    ckpt_nt = Checkpoint(state=raw_nt, layout=None, time=0.5, step_index=5, event_index=0)

    with pytest.raises(EndpointParityError, match="structure/type mismatch"):
        verify_endpoint_parity({1: ckpt_dict}, {1: raw_dict})
    with pytest.raises(EndpointParityError, match="structure/type mismatch"):
        verify_endpoint_parity({1: ckpt_arr}, {1: raw_arr})
    with pytest.raises(EndpointParityError, match="structure/type mismatch"):
        verify_endpoint_parity({1: ckpt_nt}, {1: raw_nt})
    with pytest.raises(EndpointParityError, match="structure/type mismatch"):
        verify_endpoint_parity({1: raw_dict}, {1: ckpt_dict})
    with pytest.raises(EndpointParityError, match="field structure changed"):
        verify_endpoint_parity({1: raw_nt}, {1: {"x": raw_arr, "v": np.array([3.0])}})
    with pytest.raises(EndpointParityError, match="field structure changed"):
        verify_endpoint_parity({1: {"value": raw_arr}}, {1: raw_arr})
    with pytest.raises(EndpointParityError, match="field structure changed"):
        verify_endpoint_parity({1: {"a.b": raw_arr}}, {1: {"a": {"b": raw_arr}}})
    with pytest.raises(EndpointParityError, match="field structure changed"):
        verify_endpoint_parity({1: [raw_arr]}, {1: (raw_arr,)})

    swap_calls = {"n": 0}

    def ckpt_swap_runner(sub, policy, checkpoints=None):
        swap_calls["n"] += 1
        if swap_calls["n"] == 1:
            return {
                k: Checkpoint(
                    state={"x": v.copy()}, layout=None, time=0.5, step_index=5, event_index=0
                )
                for k, v in sub.items()
            }
        return {k: {"x": v.copy()} for k, v in sub.items()}

    with pytest.raises(EndpointParityError, match="structure/type mismatch"):
        replay_hero(
            {1: raw_arr},
            selected_worlds=[1],
            runner=ckpt_swap_runner,
            recording="viz",
            viz_stride=1,
        )

    # Finding 5c Repro 3: positional hero_indices on ordered mapping {7: ..., 0: ...}
    ordered_ens = {7: np.array([70.0]), 0: np.array([10.0])}
    seen_p2_keys: list[list[int]] = []

    def tracking_runner(sub, policy, checkpoints=None):
        if policy.tier == "viz":
            seen_p2_keys.append(list(sub.keys()))
        return {k: v * 2.0 for k, v in sub.items()}

    res_pos0 = replay_hero(
        ordered_ens,
        hero_indices=[0],
        runner=tracking_runner,
        recording="viz",
        viz_stride=1,
    )
    assert res_pos0.selected_worlds == (7,)
    assert res_pos0.parity.checked_worlds == (7,)
    assert res_pos0.parity.bitwise_equal is True
    assert seen_p2_keys[-1] == [7]

    res_pos1 = replay_hero(
        ordered_ens,
        hero_indices=[1],
        runner=tracking_runner,
        recording="viz",
        viz_stride=1,
    )
    assert res_pos1.selected_worlds == (0,)
    assert seen_p2_keys[-1] == [0]

    res_by_id0 = replay_hero(
        ordered_ens,
        selected_worlds=[0],
        runner=tracking_runner,
        recording="viz",
        viz_stride=1,
    )
    assert res_by_id0.selected_worlds == (0,)
    assert seen_p2_keys[-1] == [0]

    for bad_idx in ([-1], [2], [0, 0]):
        with pytest.raises(ConfigError):
            replay_hero(
                ordered_ens,
                hero_indices=bad_idx,
                runner=tracking_runner,
                recording="viz",
                viz_stride=1,
            )
    with pytest.raises(ConfigError, match="hero_indices positional selection requires"):
        replay_hero(
            object(),
            hero_indices=[0],
            runner=lambda s, p, checkpoints=None: {0: np.array([1.0])},
            subset_fn=lambda s, c: s,
            recording="viz",
            viz_stride=1,
        )

    # 5c-NB1/NB2/NB3: event_index=None, complex leaf parity without ComplexWarning, empty expected
    ckpt_no_ev1 = SimpleNamespace(state={"x": raw_arr}, time=0.5, step_index=5, event_index=None)
    ckpt_no_ev2 = SimpleNamespace(
        state={"x": raw_arr.copy()}, time=0.5, step_index=5, event_index=None
    )
    assert verify_endpoint_parity({1: ckpt_no_ev1}, {1: ckpt_no_ev2}).bitwise_equal is True

    z1 = np.array([1.0 + 2.0j, -3.0 + 0.5j], dtype=np.complex128)
    z2 = np.array([1.0 + 3.0j, -3.0 + 0.5j], dtype=np.complex128)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert verify_endpoint_parity({1: z1}, {1: z1.copy()}).bitwise_equal is True
        with pytest.raises(EndpointParityError, match="drifted") as caught_z:
            verify_endpoint_parity({1: z1}, {1: z2})
        assert caught_z.value.report is not None
        assert caught_z.value.report.max_abs_diff == pytest.approx(1.0)
        with pytest.raises(EndpointParityError, match="non-finite"):
            verify_endpoint_parity(
                {1: np.array([1.0 + np.nan * 1j])}, {1: np.array([1.0 + np.nan * 1j])}
            )
    with pytest.raises(ConfigError, match="expected_worlds cannot be empty"):
        verify_endpoint_parity({1: raw_arr}, {}, expected_worlds=[])

    # Replay Finding 3: checkpoints/results from differing models or layouts MUST fail closed
    # even when their numeric state arrays are bitwise identical.
    spec_1x = _pump_spec(scale=1.0, end_time=0.001, dt=0.0001)
    spec_2x = _pump_spec(scale=2.0, end_time=0.001, dt=0.0001)
    ckpt_1x = initialise(spec_1x)
    ckpt_2x = initialise(spec_2x)
    # Numeric initial states are bitwise equal, while layout.pump_capacity is doubled
    for a, b in zip(ckpt_1x.state, ckpt_2x.state, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    with pytest.raises(
        EndpointParityError, match="model/layout identity mismatch.*layout_fingerprint"
    ):
        verify_endpoint_parity({1: ckpt_1x}, {1: ckpt_2x})
    with pytest.raises(EndpointParityError, match="model/layout identity mismatch"):
        verify_endpoint_parity({1: ckpt_1x}, {1: ckpt_2x}, rtol=1.0, atol=1.0)
    # Identical checkpoint (including JAX device vs host NumPy layout copy) passes cleanly
    host_layout_1x = type(ckpt_1x.layout)(*(np.asarray(v) for v in ckpt_1x.layout))
    ckpt_1x_host = dataclasses.replace(ckpt_1x, layout=host_layout_1x)
    assert verify_endpoint_parity({1: ckpt_1x}, {1: ckpt_1x_host}).bitwise_equal is True

    # Two-pass replay_hero MUST reject model substitution between Pass 1 and Pass 2
    model_sub_calls = {"n": 0}

    def model_sub_runner(sub, policy, checkpoints=None):
        model_sub_calls["n"] += 1
        chosen_ckpt = ckpt_1x if model_sub_calls["n"] == 1 else ckpt_2x
        return {wid: chosen_ckpt for wid in sub}

    with pytest.raises(EndpointParityError, match="model/layout identity mismatch"):
        replay_hero(
            {1: np.array([0.0])},
            selected_worlds=[1],
            runner=model_sub_runner,
            recording="viz",
            viz_stride=1,
        )

    # In-place layout mutation during Pass 2 MUST fail closed against the Pass 1 snapshot
    mut_layout_arr = np.array([1.0, 2.0], dtype=np.float64)
    mut_layout_calls = {"n": 0}

    def mutating_layout_runner(sub, policy, checkpoints=None):
        mut_layout_calls["n"] += 1
        if mut_layout_calls["n"] == 2:
            mut_layout_arr[0] = 2.0
        return {
            wid: Checkpoint(
                state={"x": raw_arr.copy()},
                layout={"pump_capacity": mut_layout_arr},
                time=0.5,
                step_index=5,
                event_index=0,
            )
            for wid in sub
        }

    with pytest.raises(EndpointParityError, match="model/layout identity mismatch"):
        replay_hero(
            {1: raw_arr},
            selected_worlds=[1],
            runner=mutating_layout_runner,
            recording="viz",
            viz_stride=1,
        )

    # WindowedResult with differing specs (even if final Checkpoint has layout=None) fails closed
    wr_1x = WindowedResult(spec_1x, wpol, ckpt_dict, 0, 0.0, {}, {}, {})
    wr_2x = WindowedResult(spec_2x, wpol, ckpt_dict, 0, 0.0, {}, {}, {})
    with pytest.raises(
        EndpointParityError, match="model/layout identity mismatch.*spec_fingerprint"
    ):
        verify_endpoint_parity({1: wr_1x}, {1: wr_2x})

    # Explicit model_fingerprint / layout_fingerprint / model_id / state_layout mismatches fail
    for field_name, v1, v2 in (
        ("model_fingerprint", "fp-a", "fp-b"),
        ("layout_fingerprint", "lf-a", "lf-b"),
        ("spec_fingerprint", "sf-a", "sf-b"),
        ("model_id", "cells.model.a@1", "cells.model.b@1"),
        ("state_layout", {"k": np.array([1.0])}, {"k": np.array([2.0])}),
    ):
        ns1 = SimpleNamespace(
            state={"x": raw_arr}, time=0.5, step_index=5, event_index=0, **{field_name: v1}
        )
        ns2 = SimpleNamespace(
            state={"x": raw_arr.copy()}, time=0.5, step_index=5, event_index=0, **{field_name: v2}
        )
        with pytest.raises(EndpointParityError, match="model/layout identity mismatch"):
            verify_endpoint_parity({1: ns1}, {1: ns2})

    # Audit regressions 3a/3b/3c:
    # (3a) Bare np.ndarray vs jnp.ndarray and dict vs MappingProxyType layouts match cleanly
    ckpt_arr_np = Checkpoint(
        state={"x": raw_arr}, layout=np.array([1.0, 2.0]), time=0.5, step_index=5, event_index=0
    )
    ckpt_arr_jnp = Checkpoint(
        state={"x": raw_arr.copy()},
        layout=jnp.array([1.0, 2.0]),
        time=0.5,
        step_index=5,
        event_index=0,
    )
    assert verify_endpoint_parity({1: ckpt_arr_np}, {1: ckpt_arr_jnp}).bitwise_equal is True
    ckpt_map_d = Checkpoint(
        state={"x": raw_arr},
        layout={"a": np.array([1.0])},
        time=0.5,
        step_index=5,
        event_index=0,
    )
    ckpt_map_p = Checkpoint(
        state={"x": raw_arr.copy()},
        layout=MappingProxyType({"a": jnp.array([1.0])}),
        time=0.5,
        step_index=5,
        event_index=0,
    )
    assert verify_endpoint_parity({1: ckpt_map_d}, {1: ckpt_map_p}).bitwise_equal is True

    # (3b) Plain string spec.model differs even if spec.fingerprint matches
    sp_a = SimpleNamespace(
        state={"x": raw_arr},
        time=0.0,
        step_index=0,
        event_index=0,
        spec=SimpleNamespace(model="model_a", fingerprint="same-fp"),
    )
    sp_b = SimpleNamespace(
        state={"x": raw_arr.copy()},
        time=0.0,
        step_index=0,
        event_index=0,
        spec=SimpleNamespace(model="model_b", fingerprint="same-fp"),
    )
    with pytest.raises(EndpointParityError, match="model/layout identity mismatch.*model_id"):
        verify_endpoint_parity({1: sp_a}, {1: sp_b})

    # (3c) Raw non-Checkpoint endpoint carrying .layout fails closed on mismatch
    class _LayoutDict(dict):
        def __init__(self, data, layout):
            super().__init__(data)
            self.layout = layout

    ld1 = _LayoutDict({"x": raw_arr}, {"cap": np.array([1.0])})
    ld2 = _LayoutDict({"x": raw_arr.copy()}, {"cap": np.array([2.0])})
    with pytest.raises(EndpointParityError, match="model/layout identity mismatch"):
        verify_endpoint_parity({1: ld1}, {1: ld2})


# ------------------------------------------------------------------ 7. Pure-host zero-JAX guard


def test_gpu_spatial_replay_is_pure_host_with_zero_jax_imports():
    script = (
        "import json, sys\n"
        "import cells.records.gpu_spatial_replay as gsr\n"
        "allowed_exec = {'cells.execution', 'cells.execution.blas_threads'}\n"
        "bad = [m for m in sys.modules if m not in allowed_exec and ("
        "m == 'jax' or m.startswith(('jax.', 'jaxlib', 'cells.execution.', "
        "'cells.models', 'cells.operators', 'cells.laws', 'cells.definitions')))]\n"
        "print(json.dumps(sorted(bad)))\n"
    )
    env = dict(os.environ, PYTHONPATH=str(SRC), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=60
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == []


# ------------------------------------------------------------------ 8. End-to-end @3 package + pack


def test_gpu_spatial_replay_end_to_end_at3_validate_pack_and_check(tmp_path):
    """End-to-end @3 export (populations@1, body_model@1 simulated rotors, events@1,
    field_rule@1, field_grid@1, field_exchange@1, comparisons) -> pack -> check."""
    times = np.linspace(0.0, 0.2, 6, dtype=np.float64)
    n_pop = 512
    rng = np.random.default_rng(7)
    base_pos = rng.uniform(1.0, 9.0, size=(n_pop, 3))
    vel = rng.normal(0.0, 1.0, size=(n_pop, 3))
    pop_pos = base_pos[None, :, :] + times[:, None, None] * vel[None, :, :]
    phase_arg = times[:, None] * 10.0 + np.arange(n_pop)[None, :]
    pop_activity = np.clip(0.5 + 0.1 * np.sin(phase_arg), 0.0, 1.0)

    hero_pos = np.stack(
        [2.0 + 10.0 * times, np.full_like(times, 5.0), np.full_like(times, 5.0)], axis=-1
    )
    hero_headings = np.tile(np.array([1.0, 0.0, 0.0]), (times.size, 1))
    rotor_omega = np.stack(
        [np.full_like(times, 120.0), np.where(times < 0.1, 110.0, -90.0)], axis=-1
    )
    rotor_phases = gsr.reconstruct_rotor_phases_trapezoidal(times, rotor_omega)
    body_roll = -0.15 * (rotor_phases[:, 0] + rotor_phases[:, 1])
    motor_sw_times = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    motor_sw_states = np.array([[0, 0], [0, 1], [0, 1]], dtype=np.uint8)
    hero_bath = 10.0 + 0.5 * hero_pos[:, 0]
    hero_atp = np.linspace(4.0, 3.8, times.size)

    axis_0 = (-0.7, 0.714142842854285, 0.0)
    axis_1 = (-0.7, -0.714142842854285, 0.0)
    bm = BodyModelBinding(
        kind="rod_bacterium",
        taxon=83333,
        capsule_length=2.0,
        capsule_radius=0.5,
        capsule_axis=(1.0, 0.0, 0.0),
        stands_for="cell_membrane",
        rotors=(
            RotorMountSpec("motor-0", "Flagellar motor 0", (-0.8, 0.35, 0.0), axis_0),
            RotorMountSpec("motor-1", "Flagellar motor 1", (-0.8, -0.35, 0.0), axis_1),
        ),
        envelope_track="bath_level",
        cytoplasm_track="atp_adp",
        filament_track="motor_state",
        motor_rate_track="motor_omega",
    )

    def _make_run(run_id: str, case_id: str, gain: float) -> gsr.GpuReplayRunInput:
        grid_vals = np.full((times.size, 2, 3, 4), 10.0 * gain, dtype=np.float32)
        grid_vals += (times[:, None, None, None] * 0.5).astype(np.float32)
        ex_cell = np.zeros((times.size, 1, 2), dtype=np.uint32)
        ex_cell[:, 0, 1] = 1
        ex_amt = np.zeros((times.size, 1, 2), dtype=np.float64)
        ex_amt[1:, 0, 0] = 0.02 * gain
        ex_val = np.ones((times.size, 1), dtype=np.uint8)
        ex_val[0, :] = 0

        return gsr.GpuReplayRunInput(
            run_id=run_id,
            case_id=case_id,
            label=f"Swimmer ensemble (gain={gain:g})",
            length_unit="um",
            population=gsr.PopulationPayload(
                schema=PopulationSchema(
                    domain_id="swarm",
                    context_entity_id="swarm-all",
                    context_label="Simulated cell population",
                    member_type="gpu_replay.bacterium",
                    member_label="Bacterium",
                    shape_kind="capsule",
                    shape_dimensions={"axis": [1.0, 0.0, 0.0], "length": 2.0, "radius": 0.5},
                ),
                times=times,
                positions=pop_pos,
                directions=np.broadcast_to(np.array([1.0, 0.0, 0.0]), pop_pos.shape),
                quantities={
                    "activity": {
                        "values": pop_activity * gain,
                        "meaning": "Instantaneous receptor activity",
                        "unit": "1",
                        "role": "state",
                    }
                },
            ),
            heroes=(
                gsr.HeroBodyPayload(
                    entity_id="hero-0",
                    label="Hero bacterium 0",
                    times=times,
                    positions=hero_pos,
                    headings=hero_headings,
                    body_roll_rad=body_roll,
                    body_model=bm,
                    rotor_phases_rad=rotor_phases,
                    rotor_phase_origin="simulated",
                    rotor_omega_rad_s=rotor_omega,
                    motor_states=motor_sw_states,
                    motor_state_times=motor_sw_times,
                    quantities={
                        "bath_level": {
                            "values": hero_bath,
                            "meaning": "Local nutrient level at hero body",
                            "unit": "uM",
                            "role": "state",
                            "sampled_from": "nutrient-rule",
                        },
                        "atp_adp": {
                            "values": hero_atp,
                            "meaning": "Intracellular ATP to ADP ratio",
                            "unit": "1",
                            "role": "state",
                        },
                    },
                    discrete_events=(
                        DiscreteSwitchEvent(
                            time_s=0.1,
                            channel="motor_state",
                            prev_code=0,
                            next_code=1,
                            entity_id="hero-0-motor-1",
                            label="Motor 1 reversal",
                        ),
                    ),
                ),
            ),
            field_rules=(
                gsr.FieldRuleSpec(
                    field_id="nutrient-rule",
                    label="Analytical nutrient gradient",
                    meaning="Prescribed linear nutrient gradient",
                    unit="uM",
                    rule={
                        "form": "gradient",
                        "value": 10.0,
                        "at": [0.0, 0.0, 0.0],
                        "gradient": [0.5, 0.0, 0.0],
                        "region": {"kind": "everywhere"},
                        "origin": {"kind": "prescribed", "says": "Linear gradient along +x."},
                    },
                ),
            ),
            field_grids=(
                gsr.FieldGridSpec(
                    field_id="oxygen-grid",
                    label="3-D dissolved solute grid",
                    meaning="Cell-averaged dissolved solute concentration",
                    unit="uM",
                    grid={
                        "shape": [4, 3, 2],
                        "low": [0.0, 0.0, 0.0],
                        "spacing": [2.5, 3.0, 5.0],
                        "values_at": "cell",
                    },
                    times=times,
                    values=grid_vals,
                    exchange=gsr.FieldExchangeSpec(
                        track_id="hero-uptake",
                        label="Hero solute uptake",
                        times=times,
                        cell=ex_cell,
                        amount=ex_amt,
                        validity=ex_val,
                        amount_meaning="Solute taken from grid cell since prior sample",
                        amount_unit="amol",
                        positive="from_field",
                        entity_ids=("hero-0",),
                    ),
                ),
            ),
            parameters={"gain": gain},
            recording_metadata={
                "tier": "viz",
                "viz_stride": 40,
                "viz_hz": 25.0,
                "viz_channels": ["position", "rotor_phases_rad"],
            },
        )

    src_pkg = tmp_path / "source-pkg"
    report = gsr.export_gpu_spatial_replay(
        src_pkg,
        runs=[_make_run("arm-ctrl", "control", 1.0), _make_run("arm-high", "high-gain", 2.0)],
        metadata=gsr.GpuReplayPackageMetadata(
            experiment={
                "id": "gpu-ws4-replay-check",
                "title": "Zero-overhead GPU ensemble and hero spatial replay",
                "description": (
                    "Two-arm GPU ensemble with 512-body population, simulated rod_bacterium "
                    "hero, analytical rule field, and 3-D continuum grid with exchange."
                ),
                "question": "Does two-pass hero replay validate cleanly through @3?",
                "summary": "Two-arm GPU ensemble validation package.",
                "status": "Development test package.",
                "judgement": {"judged": False},
            },
            subjects=[{"id": "sub-rod-bacterium", "label": "Rod bacterium", "taxon": 83333}],
            visibility="private",
            licence="MIT",
        ),
        parameters=[{"parameter_id": "gain", "label": "Response gain", "unit": "1"}],
        comparisons=[
            {
                "comparison_id": "gain-ctrl",
                "kind": "control",
                "label": "High gain vs control",
                "says": "Compares doubled response gain against baseline control.",
                "cases": ["control", "high-gain"],
                "control": "control",
                "changes": [
                    {
                        "case_id": "high-gain",
                        "parameter_id": "gain",
                        "says": "Doubled response gain from 1.0 to 2.0.",
                    }
                ],
            }
        ],
    )
    assert [report["readable"], report["problems"], report["notes"]] == [True, [], []]

    manifest = json.loads((src_pkg / C.MANIFEST_FILE).read_bytes())
    assert manifest["format"] == C.PACKAGE_FORMAT
    assert manifest["provenance"]["source"].get("engine") is not False
    assert manifest["comparisons"][0]["comparison_id"] == "gain-ctrl"
    view = json.loads((src_pkg / "runs" / "arm-ctrl" / "view.json").read_bytes())
    caps = set(view["required_capabilities"])
    assert {
        "populations@1",
        "body_model@1",
        "phase_attachment@1",
        "events@1",
        "field_rule@1",
        "field_grid@1",
        "field_exchange@1",
        "raw_binary@1",
    } <= caps
    phase_tracks = [t for t in view["tracks"] if t["kind"] == "phase"]
    assert len(phase_tracks) == 2
    assert all(t["origin"]["kind"] == "simulated" for t in phase_tracks)
    assert view["body_models"][0]["kind"] == "rod_bacterium"
    assert view["body_models"][0]["taxon"] == 83333

    # Pack with visualizer/tools/pack_replay.py & verify with check_replay_package.py
    play_pkg = tmp_path / "play-pkg"
    pack_tool = str(ROOT / "visualizer/tools/pack_replay.py")
    check_tool = str(ROOT / "visualizer/tools/check_replay_package.py")
    pack_proc = subprocess.run(
        [sys.executable, "-I", pack_tool, str(src_pkg), str(play_pkg), "--json"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert pack_proc.returncode == 0, pack_proc.stderr + pack_proc.stdout
    chk_proc = subprocess.run(
        [sys.executable, "-I", check_tool, str(play_pkg), "--json"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert chk_proc.returncode == 0, chk_proc.stderr + chk_proc.stdout
    chk_report = json.loads(chk_proc.stdout)
    assert [chk_report["readable"], chk_report["problems"], chk_report["notes"]] == [True, [], []]
    assert chk_report["level"] == "play"

    # 10,000-body populations@1 scale check
    big_t = np.array([0.0, 0.04, 0.08], dtype=np.float64)
    big_pos = np.zeros((3, 10_000, 3), dtype=np.float64)
    big_pos[:, :, 0] = np.arange(10_000, dtype=np.float64)[None, :] * 0.1
    big_pkg = tmp_path / "pop-10k"
    big_schema = PopulationSchema(
        domain_id="crowd", context_entity_id="crowd-all", shape_kind="marker", shape_dimensions={}
    )
    big_rep = gsr.export_gpu_spatial_replay(
        big_pkg,
        runs=[
            gsr.GpuReplayRunInput(
                run_id="pop-10k",
                case_id="pop-10k",
                label="10,000-body population scale check",
                population=gsr.PopulationPayload(schema=big_schema, times=big_t, positions=big_pos),
            )
        ],
        metadata=gsr.GpuReplayPackageMetadata(
            experiment={
                "id": "pop-10k-check",
                "title": "10,000-body population check",
                "description": "Checks 10,000-body populations@1 source export and validation.",
                "question": "Does populations@1 handle 10,000 bodies?",
                "summary": "10,000-body population package check.",
                "status": "Development test package.",
                "judgement": {"judged": False},
            },
            subjects=[{"id": "sub-0", "label": "Generic cell"}],
        ),
    )
    assert [big_rep["readable"], big_rep["problems"]] == [True, []]


def test_viz_telemetry_bridge_from_vector_windows(monkeypatch, tmp_path):
    """Pipeline: vector_windows (recording='viz') -> gpu_run_input_from_viz_telemetry -> @3."""
    _patch_fast_surface_pump_step(monkeypatch)
    spec = _pump_cohort([1.0, 1.1], arm="clamped", end_time=0.002, dt=0.0001)
    wpol = WindowPolicy(10, "checkpoints")
    base_pop = PopulationSchema(
        domain_id="worlds",
        context_entity_id="worlds-all",
        shape_kind="sphere",
        shape_dimensions={"radius": 0.5},
    )
    unreduced_schema = ModelVizSchema(
        model_id="cells.model.resolved_pump_tissue@1",
        entity_type="gpu_replay.tissue",
        length_unit="um",
        viz_channels=(
            VizChannelSpec(
                name="pump_dissipated_energy_pJ",
                meaning="Cumulative pump dissipated energy",
                unit="pJ",
                role="cumulative",
                state_field="pump_dissipated_energy_pJ",
            ),
        ),
        population=base_pop,
        piece_id="cells.model.resolved_pump_tissue@1",
    )
    res = run_vector_windowed(
        spec,
        wpol,
        recording="viz",
        viz_stride=5,
        viz_channels=("pump_dissipated_energy_pJ",),
        schema=unreduced_schema,
    )
    # B4 regression: non-scalar [T, B, 5] channel MUST fail closed without explicit reduction
    with pytest.raises(sr_mod.RecordingRefused, match="non-scalar shape"):
        gsr.gpu_run_input_from_viz_telemetry(
            res.resources["viz_telemetry"],
            run_id="vec-viz-fail",
            case_id="vec-viz",
            label="Unreduced channel refusal",
            schema=unreduced_schema,
        )

    schema = ModelVizSchema(
        model_id="cells.model.resolved_pump_tissue@1",
        entity_type="gpu_replay.tissue",
        length_unit="um",
        viz_channels=(
            VizChannelSpec(
                name="pump_dissipated_energy_pJ",
                meaning="Total cumulative pump dissipated energy across membranes",
                unit="pJ",
                role="cumulative",
                state_field="pump_dissipated_energy_pJ",
                reduction="sum",
            ),
        ),
        population=base_pop,
        piece_id="cells.model.resolved_pump_tissue@1",
    )
    run_in = gsr.gpu_run_input_from_viz_telemetry(
        res.resources["viz_telemetry"],
        run_id="vec-viz-0",
        case_id="vec-viz",
        label="Vector windows viz run",
        schema=schema,
        recording_metadata=res.resources["recording"],
    )
    assert "pump_dissipated_energy_pJ" in run_in.population.quantities
    expected_sum = np.sum(res.resources["viz_telemetry"].channels["pump_dissipated_energy_pJ"], -1)
    np.testing.assert_allclose(
        run_in.population.quantities["pump_dissipated_energy_pJ"]["values"],
        expected_sum,
        rtol=0.0,
        atol=0.0,
    )
    out = tmp_path / "vec-viz-pkg"
    rep = gsr.export_gpu_spatial_replay(
        out,
        runs=[run_in],
        metadata=gsr.GpuReplayPackageMetadata(
            experiment={
                "id": "vec-viz-check",
                "title": "Vector windows viz export",
                "description": "Direct bridge from vector_windows viz output to @3 package.",
                "question": "Does vector_windows viz output bridge cleanly to @3?",
                "summary": "Direct bridge check.",
                "status": "Development test package.",
                "judgement": {"judged": False},
            },
            subjects=[{"id": "sub-tissue", "label": "Tissue world"}],
        ),
    )
    assert [rep["readable"], rep["problems"], rep["notes"]] == [True, [], []]
    assert V.check(out)["readable"] is True
    view = json.loads((out / "runs" / "vec-viz-0" / "view.json").read_bytes())
    q_tracks = [t for t in view["tracks"] if t["kind"] == "quantity"]
    assert any(t["track_id"].endswith("pump_dissipated_energy_pJ") for t in q_tracks)

    # Low observation regression: undeclared DiscreteSwitchEvent.entity_id fails closed
    bad_ev = DiscreteSwitchEvent(
        time_s=0.0, channel="motor", prev_code=0, next_code=1, entity_id="ghost-entity"
    )
    bad_run = gsr.GpuReplayRunInput(
        run_id="bad-ev",
        case_id="bad-ev",
        label="Bad event entity",
        population=run_in.population,
        events=(bad_ev,),
    )
    with pytest.raises(sr_mod.RecordingRefused, match="undeclared entity_id"):
        gsr.export_gpu_spatial_replay(
            tmp_path / "bad-ev-pkg",
            runs=[bad_run],
            metadata=gsr.GpuReplayPackageMetadata(
                experiment={
                    "id": "bad-ev-check",
                    "title": "Bad event check",
                    "description": "Checks undeclared event entity refusal.",
                    "question": "Are unknown event entity IDs refused?",
                    "summary": "Refusal check.",
                    "status": "Development test package.",
                    "judgement": {"judged": False},
                },
                subjects=[{"id": "sub-tissue", "label": "Tissue world"}],
            ),
        )


def test_population_export_masks_refused_worlds_and_preserves_events_and_overflow(
    monkeypatch, tmp_path
):
    """Findings 5a & 5b regressions: refused-world validity masks on ALL population tracks
    (position + quantity) and full population event preservation + overflow diagnostics."""
    fast_step = _patch_fast_surface_pump_step(monkeypatch)
    wpol = WindowPolicy(10, "checkpoints")
    pop_schema = PopulationSchema(
        domain_id="worlds",
        context_entity_id="worlds-all",
        shape_kind="sphere",
        shape_dimensions={"radius": 0.5},
    )
    schema = ModelVizSchema(
        model_id="cells.model.resolved_pump_tissue@1",
        entity_type="gpu_replay.tissue",
        length_unit="um",
        viz_channels=(
            VizChannelSpec(
                name="pump_dissipated_energy_pJ",
                meaning="Total cumulative pump dissipated energy across membranes",
                unit="pJ",
                role="cumulative",
                state_field="pump_dissipated_energy_pJ",
                reduction="sum",
            ),
        ),
        population=pop_schema,
        piece_id="cells.model.resolved_pump_tissue@1",
    )
    meta = gsr.GpuReplayPackageMetadata(
        experiment={
            "id": "refusal-events-regression",
            "title": "Population refusal masking and event preservation check",
            "description": "Verifies @3 validity masks on refused worlds and population events.",
            "question": "Are refused samples masked and recorded events preserved in @3?",
            "summary": "Regression test for Findings 5a and 5b.",
            "status": "Development test package.",
            "judgement": {"judged": False},
        },
        subjects=[{"id": "sub-tissue", "label": "Tissue world"}],
    )
    pack_tool = str(ROOT / "visualizer/tools/pack_replay.py")
    check_tool = str(ROOT / "visualizer/tools/check_replay_package.py")

    def _read_mask_array(pkg_dir: Path, run_id: str, array_id: str) -> np.ndarray:
        idx_doc = json.loads((pkg_dir / "runs" / run_id / "source_arrays.json").read_bytes())
        desc = idx_doc["arrays"][array_id]
        chunk = desc["chunks"][0]
        raw_bin = (pkg_dir / "runs" / run_id / chunk["source"]["resource"]).read_bytes()
        off = chunk["source"]["byte_offset"]
        length = chunk["source"]["byte_length"]
        return np.frombuffer(raw_bin[off : off + length], dtype=np.uint8).reshape(desc["shape"])

    # --- Finding 5a: world 0 (world_id=1) refuses on step 1 -> [1, 0, 0, 0, 0] vs [1, 1, 1, 1, 1]
    monkeypatch.setattr(surface_pump, "checked_step", _fast_surface_pump_step_refuse_high_cap)
    spec_ref = _pump_cohort([2.0, 1.0], arm="clamped", end_time=0.002, dt=0.0001)
    res_ref = run_vector_windowed(
        spec_ref,
        wpol,
        refusals="world",
        recording="viz",
        viz_stride=5,
        viz_channels=("pump_dissipated_energy_pJ",),
        schema=schema,
    )
    vt_ref = res_ref.resources["viz_telemetry"]
    assert vt_ref.valid[:, 0].tolist() == [1, 0, 0, 0, 0]
    assert vt_ref.valid[:, 1].tolist() == [1, 1, 1, 1, 1]

    run_5a = gsr.gpu_run_input_from_viz_telemetry(
        vt_ref,
        run_id="refused-pop",
        case_id="refused-pop",
        label="Refused world population masking check",
        schema=schema,
        recording_metadata=res_ref.resources["recording"],
    )
    pkg_5a = tmp_path / "pkg-5a"
    rep_5a = gsr.export_gpu_spatial_replay(pkg_5a, runs=[run_5a], metadata=meta)
    assert [rep_5a["readable"], rep_5a["problems"], rep_5a["notes"]] == [True, [], []]

    view_5a = json.loads((pkg_5a / "runs/refused-pop/view.json").read_bytes())
    evid_5a = json.loads((pkg_5a / "runs/refused-pop/evidence.json").read_bytes())
    tracks_5a = {t["track_id"]: t for t in view_5a["tracks"]}
    for tid in ("worlds-position", "worlds-pump_dissipated_energy_pJ"):
        arrays_map = tracks_5a[tid]["segments"][0]["arrays"]
        assert "validity" in arrays_map, f"Missing validity mask on {tid}"
        mask = _read_mask_array(pkg_5a, "refused-pop", arrays_map["validity"])
        assert mask.shape == (5, 2)
        assert mask[:, 0].tolist() == [1, 0, 0, 0, 0]
        assert mask[:, 1].tolist() == [1, 1, 1, 1, 1]
    assert view_5a["completion"]["status"] == "partial"
    assert "masked" in view_5a["completion"]["reason"]
    assert any(
        r["id"] == "masked-invalid-samples"
        for r in view_5a["detail"]["recording_reduction"]
    )
    assert evid_5a["validity_summary"]["population"]["masked_sample_count"] == 4
    assert evid_5a["validity_summary"]["population"]["invalid_member_ids"] == ["worlds:1"]

    play_5a = tmp_path / "play-5a"
    p5a = subprocess.run(
        [sys.executable, "-I", pack_tool, str(pkg_5a), str(play_5a), "--json"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p5a.returncode == 0, p5a.stderr + p5a.stdout
    c5a = subprocess.run(
        [sys.executable, "-I", check_tool, str(play_5a), "--json"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert c5a.returncode == 0, c5a.stderr + c5a.stdout
    assert [json.loads(c5a.stdout)[k] for k in ("readable", "problems", "notes")] == [True, [], []]

    # --- Finding 5b: 12 kept / 28 overflow events in population-only export
    monkeypatch.setattr(surface_pump, "checked_step", fast_step)
    spec_ev = _pump_cohort([1.0, 1.1], arm="clamped", end_time=0.002, dt=0.0001)

    res_ev = run_vector_windowed(
        spec_ev,
        wpol,
        recording_policy=RecordingPolicy(
            tier="viz",
            viz_stride=5,
            viz_channels=("pump_dissipated_energy_pJ",),
            max_discrete_events_per_window=3,
        ),
        discrete_extractor=_toggle_every_step,
        schema=schema,
    )
    vt_ev = res_ev.resources["viz_telemetry"]
    assert len(vt_ev.discrete_events) == 12
    assert vt_ev.discrete_event_overflow == 28

    run_5b = gsr.gpu_run_input_from_viz_telemetry(
        vt_ev,
        run_id="pop-events",
        case_id="pop-events",
        label="Population events and overflow export",
        schema=schema,
        recording_metadata=res_ev.resources["recording"],
    )
    pkg_5b = tmp_path / "pkg-5b"
    rep_5b = gsr.export_gpu_spatial_replay(pkg_5b, runs=[run_5b], metadata=meta)
    assert [rep_5b["readable"], rep_5b["problems"], rep_5b["notes"]] == [True, [], []]

    view_5b = json.loads((pkg_5b / "runs/pop-events/view.json").read_bytes())
    evid_5b = json.loads((pkg_5b / "runs/pop-events/evidence.json").read_bytes())
    events_5b = json.loads((pkg_5b / "runs/pop-events/events.json").read_bytes())
    assert view_5b["events"] == "events.json"
    assert "events@1" in view_5b["required_capabilities"]
    assert len(events_5b["events"]) == 12
    assert {e["entity_ids"][0] for e in events_5b["events"]} == {"worlds:1", "worlds:2"}
    assert any(
        r["id"] == "discrete-event-overflow" and "overflow=28" in r.get("selection", "")
        for r in view_5b["detail"]["recording_reduction"]
    )
    assert evid_5b["discrete_events"] == {
        "recorded_count": 12,
        "exported_count": 12,
        "discarded_count": 0,
        "overflow_count": 28,
        "truncated": True,
    }
    assert evid_5b["recording"]["discrete_event_overflow"] == 28

    play_5b = tmp_path / "play-5b"
    p5b = subprocess.run(
        [sys.executable, "-I", pack_tool, str(pkg_5b), str(play_5b), "--json"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p5b.returncode == 0, p5b.stderr + p5b.stdout
    c5b = subprocess.run(
        [sys.executable, "-I", check_tool, str(play_5b), "--json"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert c5b.returncode == 0, c5b.stderr + c5b.stdout
    assert [json.loads(c5b.stdout)[k] for k in ("readable", "problems", "notes")] == [True, [], []]

    # Also check HeroBodyPayload validity masking propagates to pose & quantity tracks
    hero_only_schema = ModelVizSchema(
        model_id="cells.model.resolved_pump_tissue@1",
        entity_type="gpu_replay.tissue",
        length_unit="um",
        viz_channels=schema.viz_channels,
        population=None,
    )
    run_5a_hero = gsr.gpu_run_input_from_viz_telemetry(
        vt_ref,
        run_id="refused-hero",
        case_id="refused-hero",
        label="Refused world hero masking check",
        schema=hero_only_schema,
        hero_world_ids=[1],
    )
    pkg_5a_hero = tmp_path / "pkg-5a-hero"
    rep_5a_h = gsr.export_gpu_spatial_replay(pkg_5a_hero, runs=[run_5a_hero], metadata=meta)
    assert [rep_5a_h["readable"], rep_5a_h["problems"], rep_5a_h["notes"]] == [True, [], []]
    view_5a_h = json.loads((pkg_5a_hero / "runs/refused-hero/view.json").read_bytes())
    tracks_5a_h = {t["track_id"]: t for t in view_5a_h["tracks"]}
    for tid in ("world-1-pose", "world-1-pump_dissipated_energy_pJ"):
        arr_map = tracks_5a_h[tid]["segments"][0]["arrays"]
        assert "validity" in arr_map
        hmask = _read_mask_array(pkg_5a_hero, "refused-hero", arr_map["validity"])
        assert hmask[:, 0].tolist() == [1, 0, 0, 0, 0]

    # Fail closed if recorded events would be silently dropped (hero subset without population)
    with pytest.raises(sr_mod.RecordingRefused, match="Refusing to silently discard 6"):
        gsr.gpu_run_input_from_viz_telemetry(
            vt_ev,
            run_id="drop-refuse",
            case_id="drop-refuse",
            label="Unselected world event discard refusal",
            schema=hero_only_schema,
            hero_world_ids=[1],
        )
    # Explicit opt-in allow_discard_events=True succeeds and records discarded_count explicitly
    run_5b_opt = gsr.gpu_run_input_from_viz_telemetry(
        vt_ev,
        run_id="drop-optin",
        case_id="drop-optin",
        label="Explicit event discard opt-in",
        schema=hero_only_schema,
        hero_world_ids=[1],
        allow_discard_events=True,
    )
    pkg_5b_opt = tmp_path / "pkg-5b-opt"
    rep_5b_opt = gsr.export_gpu_spatial_replay(pkg_5b_opt, runs=[run_5b_opt], metadata=meta)
    assert [rep_5b_opt["readable"], rep_5b_opt["problems"], rep_5b_opt["notes"]] == [True, [], []]
    evid_opt = json.loads((pkg_5b_opt / "runs/drop-optin/evidence.json").read_bytes())
    assert evid_opt["discrete_events"]["exported_count"] == 6
    assert evid_opt["discrete_events"]["discarded_count"] == 6
    assert evid_opt["discrete_events"]["discarded_explicitly"] is True

    # Direct GpuReplayRunInput claiming recorded events while supplying 0 or partial fails closed
    for partial_evs in ((), run_5b.events[:1]):
        with pytest.raises(sr_mod.RecordingRefused, match="reports 12 discrete event"):
            gsr.export_gpu_spatial_replay(
                tmp_path / f"pkg-5b-inc-{len(partial_evs)}",
                runs=[
                    gsr.GpuReplayRunInput(
                        run_id="inconsistent-ev",
                        case_id="inconsistent-ev",
                        label="Metadata claims events with partial/zero exported",
                        population=run_5b.population,
                        events=partial_evs,
                        recording_metadata={
                            "discrete_event_count": 12,
                            "discrete_event_overflow": 28,
                        },
                    )
                ],
                metadata=meta,
            )

    # 5b-B1: gpu_run_input_from_viz_telemetry MUST NOT clobber claimed count before checking
    for raw_subset, rec_meta_in in (
        ((), {"discrete_event_count": 12, "discrete_event_overflow": 28}),
        ((), {"discrete_event_count": 12, "discrete_event_overflow": 0}),
        (vt_ev.discrete_events[:2], {"discrete_event_count": 12}),
    ):
        vt_trunc = dataclasses.replace(vt_ev, discrete_events=raw_subset)
        with pytest.raises(sr_mod.RecordingRefused, match="reports 12 discrete event"):
            gsr.gpu_run_input_from_viz_telemetry(
                vt_trunc,
                run_id="trunc-refuse",
                case_id="trunc-refuse",
                label="Truncated viz telemetry events refusal",
                schema=schema,
                recording_metadata=rec_meta_in,
            )
    vt_trunc2 = dataclasses.replace(vt_ev, discrete_events=vt_ev.discrete_events[:2])
    run_trunc_ok = gsr.gpu_run_input_from_viz_telemetry(
        vt_trunc2,
        run_id="trunc-optin",
        case_id="trunc-optin",
        label="Explicit partial event discard opt-in",
        schema=schema,
        recording_metadata={"discrete_event_count": 12, "discrete_event_overflow": 28},
        allow_discard_events=True,
    )
    pkg_trunc_ok = tmp_path / "pkg-5b-trunc-opt"
    rep_tok = gsr.export_gpu_spatial_replay(pkg_trunc_ok, runs=[run_trunc_ok], metadata=meta)
    assert [rep_tok["readable"], rep_tok["problems"], rep_tok["notes"]] == [True, [], []]
    evid_tok = json.loads((pkg_trunc_ok / "runs/trunc-optin/evidence.json").read_bytes())
    assert evid_tok["discrete_events"] == {
        "recorded_count": 12,
        "exported_count": 2,
        "discarded_count": 10,
        "overflow_count": 28,
        "truncated": True,
        "discarded_explicitly": True,
    }
    assert evid_tok["recording"]["discrete_event_count"] == 12

    # 5a-B1 & 5a-NB1/2/3: masked (validity == 0) NaNs/sentinels sanitize cleanly; unmasked fail
    nan_t = np.linspace(0.0, 0.4, 5, dtype=np.float64)
    nan_valid = np.array([[1, 1], [0, 1], [0, 1], [0, 1], [0, 1]], dtype=np.uint8)
    nan_pos = np.ones((5, 2, 3), dtype=np.float64)
    nan_pos[1:, 0, :] = np.nan
    nan_ori = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0]), (5, 2, 4)).copy()
    nan_ori[1:, 0, :] = np.nan
    nan_dir = np.broadcast_to(np.array([1.0, 0.0, 0.0]), (5, 2, 3)).copy()
    nan_dir[1:, 0, :] = np.nan
    nan_qty3 = np.ones((5, 2, 3), dtype=np.float64)
    nan_qty3[1:, 0, :] = np.inf
    nan_cat = np.array([[0, 1], [-1, 1], [-1, 0], [-1, 1], [-1, 0]], dtype=np.int32)
    nan_roll = np.zeros((5, 2), dtype=np.float64)
    nan_roll[1:, 0] = np.nan
    nan_rphase = np.zeros((5, 2, 2), dtype=np.float64)
    nan_rphase[1:, 0, :] = np.nan
    nan_romega = np.ones((5, 2, 2), dtype=np.float64) * 5.0
    nan_romega[1:, 0, :] = np.nan
    nan_mstate = np.zeros((5, 2, 2), dtype=np.int32)
    nan_mstate[1:, 0, :] = -1

    nan_bm = BodyModelBinding(
        rotors=(
            RotorMountSpec("m0", "Motor 0", (-0.8, 0.3, 0.0), (0.0, 1.0, 0.0)),
            RotorMountSpec("m1", "Motor 1", (-0.8, -0.3, 0.0), (0.0, -1.0, 0.0)),
        )
    )
    nan_schema = ModelVizSchema(
        model_id="cells.model.resolved_pump_tissue@1",
        entity_type="gpu_replay.tissue",
        length_unit="um",
        viz_channels=(
            VizChannelSpec(
                name="energy", meaning="Energy", unit="pJ", role="cumulative", reduction="sum"
            ),
            VizChannelSpec(
                name="mode",
                meaning="Discrete mode",
                unit="1",
                role="categorical",
                categories={"0": "off", "1": "on"},
            ),
        ),
        population=pop_schema,
        body_model=nan_bm,
    )
    vt_nan_pose = SimpleNamespace(
        world_ids=(1, 2),
        times=nan_t,
        valid=nan_valid,
        channels={
            "position": nan_pos,
            "orientation": nan_ori,
            "energy": nan_qty3,
            "mode": nan_cat,
            "rotor_omega_rad_s": nan_romega,
            "motor_state": nan_mstate,
        },
        rotor_phases_rad=nan_rphase,
        body_roll_rad=nan_roll,
        rotor_phase_origin="simulated",
        discrete_events=(),
        discrete_event_overflow=0,
    )
    run_nan_pose = gsr.gpu_run_input_from_viz_telemetry(
        vt_nan_pose,
        run_id="nan-pose",
        case_id="nan-pose",
        label="Masked NaN pose + hero + categorical sentinel",
        schema=nan_schema,
        hero_world_ids=[1],
    )
    pkg_nan_pose = tmp_path / "pkg-5a-nan-pose"
    rep_np = gsr.export_gpu_spatial_replay(pkg_nan_pose, runs=[run_nan_pose], metadata=meta)
    assert [rep_np["readable"], rep_np["problems"], rep_np["notes"]] == [True, [], []]
    play_np = tmp_path / "play-5a-nan-pose"
    p_np = subprocess.run(
        [sys.executable, "-I", pack_tool, str(pkg_nan_pose), str(play_np), "--json"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_np.returncode == 0, p_np.stderr + p_np.stdout
    c_np = subprocess.run(
        [sys.executable, "-I", check_tool, str(play_np), "--json"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert c_np.returncode == 0, c_np.stderr + c_np.stdout
    assert [json.loads(c_np.stdout)[k] for k in ("readable", "problems", "notes")] == [True, [], []]

    # Masked NaN heading/direction + reconstructed rotor phases (from masked-NaN omega)
    dir_pop_schema = PopulationSchema(
        domain_id="worlds",
        context_entity_id="worlds-all",
        shape_kind="capsule",
        shape_dimensions={"axis": [1.0, 0.0, 0.0], "length": 2.0, "radius": 0.5},
    )
    nan_dir_schema = dataclasses.replace(nan_schema, population=dir_pop_schema)
    vt_nan_dir = SimpleNamespace(
        world_ids=(1, 2),
        times=nan_t,
        valid=nan_valid,
        channels={
            "position": nan_pos,
            "heading": nan_dir,
            "energy": nan_qty3,
            "rotor_omega_rad_s": nan_romega,
        },
        rotor_phases_rad=None,
        body_roll_rad=nan_roll,
        discrete_events=(),
        discrete_event_overflow=0,
    )
    run_nan_dir = gsr.gpu_run_input_from_viz_telemetry(
        vt_nan_dir,
        run_id="nan-dir",
        case_id="nan-dir",
        label="Masked NaN heading + reconstructed rotors",
        schema=nan_dir_schema,
        hero_world_ids=[1],
    )
    rep_nd = gsr.export_gpu_spatial_replay(
        tmp_path / "pkg-5a-nan-dir", runs=[run_nan_dir], metadata=meta
    )
    assert [rep_nd["readable"], rep_nd["problems"], rep_nd["notes"]] == [True, [], []]

    # Unmasked NaN (validity == 1) and unmasked negative categorical code MUST still fail closed
    bad_pos = nan_pos.copy()
    bad_pos[0, 0, 0] = np.nan
    with pytest.raises(sr_mod.RecordingRefused, match="non-finite"):
        gsr.export_gpu_spatial_replay(
            tmp_path / "pkg-unmasked-pos",
            runs=[
                gsr.GpuReplayRunInput(
                    run_id="bad-pos",
                    case_id="bad-pos",
                    label="Unmasked NaN position",
                    population=gsr.PopulationPayload(
                        schema=pop_schema, times=nan_t, positions=bad_pos, validity=nan_valid
                    ),
                )
            ],
            metadata=meta,
        )
    bad_ori = nan_ori.copy()
    bad_ori[0, 1, 0] = np.nan
    with pytest.raises(sr_mod.RecordingRefused, match="non-finite"):
        gsr.build_body_pose_quaternions_with_counter_roll(orientations=bad_ori, validity=nan_valid)
    bad_cat = nan_cat.copy()
    bad_cat[0, 0] = -1
    with pytest.raises(sr_mod.RecordingRefused, match="negative code"):
        gsr.export_gpu_spatial_replay(
            tmp_path / "pkg-unmasked-cat",
            runs=[
                gsr.GpuReplayRunInput(
                    run_id="bad-cat",
                    case_id="bad-cat",
                    label="Unmasked negative categorical",
                    population=gsr.PopulationPayload(
                        schema=pop_schema,
                        times=nan_t,
                        positions=np.ones((5, 2, 3)),
                        validity=nan_valid,
                        quantities={
                            "mode": {
                                "values": bad_cat,
                                "meaning": "Mode",
                                "role": "categorical",
                                "categories": {"0": "off", "1": "on"},
                            }
                        },
                    ),
                )
            ],
            metadata=meta,
        )

    # 5a-NB1: wrong hero.motor_states shape with hero.validity raises RecordingRefused
    with pytest.raises(sr_mod.RecordingRefused, match="motor_states must have shape"):
        gsr.export_gpu_spatial_replay(
            tmp_path / "pkg-nb1",
            runs=[
                gsr.GpuReplayRunInput(
                    run_id="bad-mshape",
                    case_id="bad-mshape",
                    label="Wrong motor_states shape",
                    heroes=(
                        gsr.HeroBodyPayload(
                            entity_id="h0",
                            label="Hero 0",
                            times=nan_t,
                            positions=np.ones((5, 3)),
                            body_model=nan_bm,
                            rotor_phases_rad=np.zeros((5, 2)),
                            motor_states=np.zeros((3, 1), dtype=np.uint8),
                            validity=nan_valid[:, 0],
                        ),
                    ),
                )
            ],
            metadata=meta,
        )

    # 5a-NB2: track-only validity (pop.validity=None) still emits masked-invalid-samples reduction
    pkg_nb2 = tmp_path / "pkg-nb2"
    rep_nb2 = gsr.export_gpu_spatial_replay(
        pkg_nb2,
        runs=[
            gsr.GpuReplayRunInput(
                run_id="track-only-mask",
                case_id="track-only-mask",
                label="Track-only validity mask",
                population=gsr.PopulationPayload(
                    schema=pop_schema,
                    times=nan_t,
                    positions=np.ones((5, 2, 3)),
                    quantities={
                        "q": {
                            "values": np.ones((5, 2)),
                            "meaning": "Track-masked scalar",
                            "validity": nan_valid,
                        }
                    },
                ),
            )
        ],
        metadata=meta,
    )
    assert [rep_nb2["readable"], rep_nb2["problems"], rep_nb2["notes"]] == [True, [], []]
    view_nb2 = json.loads((pkg_nb2 / "runs/track-only-mask/view.json").read_bytes())
    evid_nb2 = json.loads((pkg_nb2 / "runs/track-only-mask/evidence.json").read_bytes())
    assert any(
        r["id"] == "masked-invalid-samples" for r in view_nb2["detail"]["recording_reduction"]
    )
    assert evid_nb2["validity_summary"]["tracks"]["worlds-q"]["masked_sample_count"] == 4


def _switch_at_step_21(state, control, params, active):
    per_step = jnp.sum(jnp.abs(params.pump_capacity * control.pump * 1e-3)) * 0.0001
    step_num = jnp.round(jnp.sum(state.pump_dissipated_energy_pJ) / per_step).astype(jnp.int32)
    return jnp.array([(step_num >= 21).astype(jnp.int32)], dtype=jnp.int32)


def test_unsorted_population_world_ids_and_nonaligned_horizon_tail(monkeypatch, tmp_path):
    """Replay Findings 1 & 2 regressions:
    1. Unsorted population world IDs ([84127, 32029] vs [94127, 22029]) preserve exact world IDs,
       align tracks/validity/events with their true IDs, and never produce byte-identical outputs.
    2. Non-stride-aligned horizons (23 steps, dt=0.1 ms, viz_stride=5) capture exact terminal frame
       t=2.3 ms (with or without switches at 2.1 ms), and externally truncated telemetry stopping
       before declared horizon is marked 'partial' (never 'complete') and refuses past-end events.
    """
    _patch_fast_surface_pump_step(monkeypatch)
    pack_tool = str(ROOT / "visualizer/tools/pack_replay.py")
    check_tool = str(ROOT / "visualizer/tools/check_replay_package.py")

    def _dir_digests(root: Path) -> dict[str, str]:
        return {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    def _read_array(pkg_dir: Path, run_id: str, array_id: str) -> np.ndarray:
        idx_doc = json.loads((pkg_dir / "runs" / run_id / "source_arrays.json").read_bytes())
        desc = idx_doc["arrays"][array_id]
        chunk = desc["chunks"][0]
        raw_bin = (pkg_dir / "runs" / run_id / chunk["source"]["resource"]).read_bytes()
        off = chunk["source"]["byte_offset"]
        length = chunk["source"]["byte_length"]
        return np.frombuffer(raw_bin[off : off + length], dtype=np.dtype(desc["dtype"])).reshape(
            desc["shape"]
        )

    def _pack_and_check(src_dir: Path, play_dir: Path) -> None:
        assert [V.check(src_dir)[k] for k in ("readable", "problems", "notes")] == [True, [], []]
        pp = subprocess.run(
            [sys.executable, "-I", pack_tool, str(src_dir), str(play_dir), "--json"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert pp.returncode == 0, pp.stderr + pp.stdout
        cp = subprocess.run(
            [sys.executable, "-I", check_tool, str(play_dir), "--json"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert cp.returncode == 0, cp.stderr + cp.stdout
        assert [json.loads(cp.stdout)[k] for k in ("readable", "problems", "notes")] == [
            True,
            [],
            [],
        ]

    pop_schema = PopulationSchema(
        domain_id="worlds",
        context_entity_id="worlds-all",
        shape_kind="sphere",
        shape_dimensions={"radius": 0.5},
    )
    schema_f1 = ModelVizSchema(
        model_id="cells.model.resolved_pump_tissue@1",
        entity_type="gpu_replay.tissue",
        length_unit="um",
        viz_channels=(
            VizChannelSpec(name="energy", meaning="Energy", unit="pJ", role="cumulative"),
        ),
        population=pop_schema,
        piece_id="cells.model.resolved_pump_tissue@1",
    )
    fixed_meta = gsr.GpuReplayPackageMetadata(
        experiment={
            "id": "replay-integrity-f1-f2",
            "title": "Replay world ID and horizon integrity check",
            "description": "Verifies unsorted population world IDs and 23-step terminal capture.",
            "question": "Are unsorted world IDs and unaligned terminal frames preserved in @3?",
            "summary": "Regression checks for Replay Findings 1 and 2.",
            "status": "Development test package.",
            "judgement": {"judged": False},
        },
        subjects=[{"id": "sub-tissue", "label": "Tissue world"}],
        created_utc="2026-12-24T00:00:00Z",
    )

    # --- Finding 1(a): [84127, 32029] vs [94127, 22029] WITHOUT switches
    t1 = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    pos1 = np.array(
        [
            [[1.0, 0.0, 0.0], [9.0, 0.0, 0.0]],
            [[2.0, 0.0, 0.0], [8.0, 0.0, 0.0]],
            [[3.0, 0.0, 0.0], [7.0, 0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    en1 = np.array([[10.0, 20.0], [11.0, 21.0], [12.0, 22.0]], dtype=np.float64)
    vt_a = SimpleNamespace(
        world_ids=(84127, 32029), times=t1, channels={"position": pos1, "energy": en1}
    )
    vt_b = SimpleNamespace(
        world_ids=(94127, 22029), times=t1, channels={"position": pos1, "energy": en1}
    )

    run_a = gsr.gpu_run_input_from_viz_telemetry(
        vt_a, run_id="pop-run", case_id="pop-case", label="Unsorted pop A", schema=schema_f1
    )
    run_b = gsr.gpu_run_input_from_viz_telemetry(
        vt_b, run_id="pop-run", case_id="pop-case", label="Unsorted pop A", schema=schema_f1
    )
    pkg_a, pkg_b = tmp_path / "f1-a", tmp_path / "f1-b"
    gsr.export_gpu_spatial_replay(pkg_a, runs=[run_a], metadata=fixed_meta)
    gsr.export_gpu_spatial_replay(pkg_b, runs=[run_b], metadata=fixed_meta)
    _pack_and_check(pkg_a, tmp_path / "f1-a-play")
    _pack_and_check(pkg_b, tmp_path / "f1-b-play")

    # Exported run directories MUST NOT be byte-identical (neither arrays nor evidence)
    dig_a = _dir_digests(pkg_a / "runs" / "pop-run")
    dig_b = _dir_digests(pkg_b / "runs" / "pop-run")
    assert dig_a != dig_b
    assert dig_a["evidence.json"] != dig_b["evidence.json"]

    view_a = json.loads((pkg_a / "runs/pop-run/view.json").read_bytes())
    evid_a = json.loads((pkg_a / "runs/pop-run/evidence.json").read_bytes())
    evid_b = json.loads((pkg_b / "runs/pop-run/evidence.json").read_bytes())
    num_aid_a = view_a["domains"][0]["epochs"][0]["arrays"]["numbers"]
    numbers_a = _read_array(pkg_a, "pop-run", num_aid_a)
    assert numbers_a.tolist() == [32029, 84127]
    view_b = json.loads((pkg_b / "runs/pop-run/view.json").read_bytes())
    num_aid_b = view_b["domains"][0]["epochs"][0]["arrays"]["numbers"]
    numbers_b = _read_array(pkg_b, "pop-run", num_aid_b)
    assert numbers_b.tolist() == [22029, 94127]

    # Tracks stay aligned with their true original world IDs after canonical ascending reorder
    tracks_a = {t["track_id"]: t for t in view_a["tracks"]}
    pos_aid_a = tracks_a["worlds-position"]["segments"][0]["arrays"]["value"]
    en_aid_a = tracks_a["worlds-energy"]["segments"][0]["arrays"]["value"]
    pos_a = _read_array(pkg_a, "pop-run", pos_aid_a)
    en_a = _read_array(pkg_a, "pop-run", en_aid_a)
    np.testing.assert_array_equal(pos_a[:, 0, :], pos1[:, 1, :])  # worlds:32029 <- source slot 1
    np.testing.assert_array_equal(pos_a[:, 1, :], pos1[:, 0, :])  # worlds:84127 <- source slot 0
    np.testing.assert_array_equal(en_a[:, 0], en1[:, 1])
    np.testing.assert_array_equal(en_a[:, 1], en1[:, 0])
    assert evid_a["population_world_mapping"] == {
        "domain_id": "worlds",
        "encoding": "direct_uint32",
        "reordered": True,
        "member_count": 2,
        "member_world_ids": [32029, 84127],
        "source_world_order": [84127, 32029],
        "member_to_world_id": {"worlds:32029": 32029, "worlds:84127": 84127},
    }
    assert evid_b["population_world_mapping"]["member_world_ids"] == [22029, 94127]
    assert evid_b["population_world_mapping"]["source_world_order"] == [94127, 22029]

    # --- Finding 1(b): Unsorted [84127, 32029] WITH discrete events AND masked validity
    valid_a = np.array([[1, 1], [0, 1], [0, 1]], dtype=np.uint8)  # world 84127 masked after t=0
    evs_a = (
        DiscreteSwitchEvent(time_s=0.1, channel="mode", prev_code=0, next_code=1, world_id=32029),
        DiscreteSwitchEvent(time_s=0.0, channel="mode", prev_code=0, next_code=1, world_id=84127),
    )
    vt_a_ev = SimpleNamespace(
        world_ids=(84127, 32029),
        times=t1,
        valid=valid_a,
        channels={"position": pos1, "energy": en1},
        discrete_events=evs_a,
        discrete_event_overflow=0,
    )
    run_a_ev = gsr.gpu_run_input_from_viz_telemetry(
        vt_a_ev,
        run_id="pop-ev",
        case_id="pop-ev",
        label="Unsorted pop with events",
        schema=schema_f1,
    )
    pkg_a_ev = tmp_path / "f1-a-ev"
    gsr.export_gpu_spatial_replay(pkg_a_ev, runs=[run_a_ev], metadata=fixed_meta)
    _pack_and_check(pkg_a_ev, tmp_path / "f1-a-ev-play")
    events_doc = json.loads((pkg_a_ev / "runs/pop-ev/events.json").read_bytes())["events"]
    by_wid = {e["state_change"]["world_id"]: e["entity_ids"] for e in events_doc}
    assert by_wid == {32029: ["worlds:32029"], 84127: ["worlds:84127"]}
    evid_a_ev = json.loads((pkg_a_ev / "runs/pop-ev/evidence.json").read_bytes())
    assert evid_a_ev["validity_summary"]["population"]["invalid_member_ids"] == ["worlds:84127"]

    # --- Finding 1(c): Non-integer string world IDs preserve lossless lookup & stay distinct
    vt_str1 = SimpleNamespace(
        world_ids=("arm-alpha", "arm-beta"),
        times=t1,
        channels={"position": pos1, "energy": en1},
        discrete_events=(
            DiscreteSwitchEvent(
                time_s=0.1, channel="mode", prev_code=0, next_code=1, world_id="arm-alpha"
            ),
        ),
    )
    vt_str2 = SimpleNamespace(
        world_ids=("arm-gamma", "arm-delta"),
        times=t1,
        channels={"position": pos1, "energy": en1},
        discrete_events=(
            DiscreteSwitchEvent(
                time_s=0.1, channel="mode", prev_code=0, next_code=1, world_id="arm-gamma"
            ),
        ),
    )
    pkg_s1, pkg_s2 = tmp_path / "f1-str1", tmp_path / "f1-str2"
    gsr.export_gpu_spatial_replay(
        pkg_s1,
        runs=[
            gsr.gpu_run_input_from_viz_telemetry(
                vt_str1, run_id="s-run", case_id="s-case", label="Str IDs", schema=schema_f1
            )
        ],
        metadata=fixed_meta,
    )
    gsr.export_gpu_spatial_replay(
        pkg_s2,
        runs=[
            gsr.gpu_run_input_from_viz_telemetry(
                vt_str2, run_id="s-run", case_id="s-case", label="Str IDs", schema=schema_f1
            )
        ],
        metadata=fixed_meta,
    )
    assert V.check(pkg_s1)["readable"] is True and V.check(pkg_s2)["readable"] is True
    assert _dir_digests(pkg_s1 / "runs/s-run") != _dir_digests(pkg_s2 / "runs/s-run")
    evid_s1 = json.loads((pkg_s1 / "runs/s-run/evidence.json").read_bytes())
    assert evid_s1["population_world_mapping"]["encoding"] == "indexed_fallback"
    assert evid_s1["population_world_mapping"]["member_to_world_id"] == {
        "worlds:0": "arm-alpha",
        "worlds:1": "arm-beta",
    }
    # Duplicate or bool world IDs fail closed
    with pytest.raises(sr_mod.RecordingRefused, match="Duplicate world_id"):
        gsr.gpu_run_input_from_viz_telemetry(
            SimpleNamespace(world_ids=(5, 5), times=t1, channels={"energy": en1}),
            run_id="dup",
            case_id="dup",
            label="Dup",
            schema=schema_f1,
        )
    with pytest.raises(sr_mod.RecordingRefused, match="cannot be a bool"):
        gsr.gpu_run_input_from_viz_telemetry(
            SimpleNamespace(world_ids=(True, 2), times=t1, channels={"energy": en1}),
            run_id="bool-wid",
            case_id="bool-wid",
            label="Bool",
            schema=schema_f1,
        )

    # Audit regressions 1a/1b/1c/1d:
    # (1a) bool in hero_world_ids or DiscreteSwitchEvent.world_id MUST fail closed (True != 1)
    vt_12 = SimpleNamespace(world_ids=(1, 2), times=t1, channels={"position": pos1, "energy": en1})
    with pytest.raises(sr_mod.RecordingRefused, match="hero_world_id cannot be a bool"):
        gsr.gpu_run_input_from_viz_telemetry(
            vt_12,
            run_id="bool-hero",
            case_id="bool-hero",
            label="Bool hero",
            schema=schema_f1,
            hero_world_ids=(True,),
        )
    vt_bool_ev = SimpleNamespace(
        world_ids=(1, 2),
        times=t1,
        channels={"position": pos1, "energy": en1},
        discrete_events=(
            DiscreteSwitchEvent(time_s=0.1, channel="m", prev_code=0, next_code=1, world_id=True),
        ),
    )
    with pytest.raises(sr_mod.RecordingRefused, match="world_id cannot be a bool"):
        gsr.gpu_run_input_from_viz_telemetry(
            vt_bool_ev, run_id="bool-ev", case_id="bool-ev", label="Bool ev", schema=schema_f1
        )

    # (1b) Oversized int (10**20) vs identical decimal string MUST NOT collide
    vt_big = SimpleNamespace(
        world_ids=(10**20, "100000000000000000000"),
        times=t1,
        channels={"position": pos1, "energy": en1},
    )
    run_big = gsr.gpu_run_input_from_viz_telemetry(
        vt_big, run_id="big-run", case_id="big-case", label="Bigint vs str", schema=schema_f1
    )
    pkg_big = tmp_path / "f1-big"
    gsr.export_gpu_spatial_replay(pkg_big, runs=[run_big], metadata=fixed_meta)
    assert V.check(pkg_big)["readable"] is True
    evid_big = json.loads((pkg_big / "runs/big-run/evidence.json").read_bytes())
    mw_big = evid_big["population_world_mapping"]["member_world_ids"]
    assert mw_big == [{"int": "100000000000000000000"}, "100000000000000000000"]
    assert mw_big[0] != mw_big[1]

    # (1c) Malformed 2D FieldExchangeSpec.cell on unsorted uint32 pop raises RecordingRefused
    bad_fg = gsr.FieldGridSpec(
        field_id="solute",
        label="Solute",
        meaning="Solute",
        unit="uM",
        grid={
            "shape": [2, 2, 2],
            "low": [0.0, 0.0, 0.0],
            "spacing": [1.0, 1.0, 1.0],
            "values_at": "cell",
        },
        times=t1,
        values=np.ones((3, 2, 2, 2), dtype=np.float64),
        exchange=gsr.FieldExchangeSpec(
            track_id="bad-ex",
            label="Bad exchange",
            times=t1,
            cell=np.zeros((3, 2), dtype=np.uint32),
            amount=np.zeros((3, 2, 1), dtype=np.float64),
            validity=np.ones((3, 2), dtype=np.uint8),
            amount_meaning="Exchange",
            amount_unit="fmol",
            population_id="worlds",
        ),
    )
    with pytest.raises(sr_mod.RecordingRefused, match="FieldExchangeSpec 'bad-ex'"):
        gsr.gpu_run_input_from_viz_telemetry(
            vt_a,
            run_id="bad-ex",
            case_id="bad-ex",
            label="Bad exchange",
            schema=schema_f1,
            field_grids=(bad_fg,),
        )

    # (1d) Float world_ids fail closed in hero-only mode (schema.population is None) too
    hero_only_f1 = dataclasses.replace(schema_f1, population=None)
    with pytest.raises(sr_mod.RecordingRefused, match="must be an integer, string, or tuple"):
        gsr.gpu_run_input_from_viz_telemetry(
            SimpleNamespace(
                world_ids=(1.5, 2.5), times=t1, channels={"position": pos1, "energy": en1}
            ),
            run_id="float-hero",
            case_id="float-hero",
            label="Float hero",
            schema=hero_only_f1,
        )

    # --- Finding 2: 23-step simulation (t = 0 .. 2.3 ms, dt = 0.1 ms) with viz_stride = 5
    spec_23 = BatchSpec(
        (
            WorldSpec(1, _pump_spec(scale=1.0, end_time=0.0023, dt=0.0001)),
            WorldSpec(2, _pump_spec(scale=1.1, end_time=0.0023, dt=0.0001)),
        ),
        2,
        10**6,
        2**31,
    )
    wpol = WindowPolicy(10, "checkpoints")
    schema_f2 = ModelVizSchema(
        model_id="cells.model.resolved_pump_tissue@1",
        entity_type="gpu_replay.tissue",
        length_unit="um",
        viz_channels=(
            VizChannelSpec(
                name="pump_dissipated_energy_pJ",
                meaning="Total cumulative pump dissipated energy across membranes",
                unit="pJ",
                role="cumulative",
                state_field="pump_dissipated_energy_pJ",
                reduction="sum",
            ),
        ),
        population=pop_schema,
        piece_id="cells.model.resolved_pump_tissue@1",
    )

    # 2(a): WITH discrete switch at 2.1 ms (step 21)
    res_23_sw = run_vector_windowed(
        spec_23,
        wpol,
        recording="viz",
        viz_stride=5,
        viz_channels=("pump_dissipated_energy_pJ",),
        discrete_extractor=_switch_at_step_21,
        schema=schema_f2,
    )
    vt_23_sw = res_23_sw.resources["viz_telemetry"]
    assert vt_23_sw.step_indices.tolist() == [0, 5, 10, 15, 20, 23]
    np.testing.assert_allclose(
        vt_23_sw.times, [0.0, 0.0005, 0.001, 0.0015, 0.002, 0.0023], atol=1e-15
    )
    assert vt_23_sw.times[-1] == 0.0023
    assert vt_23_sw.simulation_end_time_s == 0.0023
    assert vt_23_sw.horizon_steps == 23
    assert res_23_sw.resources["recording"]["simulation_end_time_s"] == 0.0023
    assert res_23_sw.resources["recording"]["horizon_steps"] == 23
    for wi, wid in enumerate((1, 2)):
        np.testing.assert_array_equal(
            vt_23_sw.channels["pump_dissipated_energy_pJ"][-1, wi],
            np.asarray(res_23_sw.worlds[wid].final.state.pump_dissipated_energy_pJ),
        )
    assert len(vt_23_sw.discrete_events) == 2
    assert all(ev.step_index == 21 for ev in vt_23_sw.discrete_events)

    run_23_sw = gsr.gpu_run_input_from_viz_telemetry(
        vt_23_sw,
        run_id="h23-sw",
        case_id="h23-sw",
        label="23-step run with switch at 2.1 ms",
        schema=schema_f2,
        recording_metadata=res_23_sw.resources["recording"],
    )
    pkg_23_sw = tmp_path / "f2-23-sw"
    gsr.export_gpu_spatial_replay(pkg_23_sw, runs=[run_23_sw], metadata=fixed_meta)
    _pack_and_check(pkg_23_sw, tmp_path / "f2-23-sw-play")
    view_23_sw = json.loads((pkg_23_sw / "runs/h23-sw/view.json").read_bytes())
    ev_23_sw = json.loads((pkg_23_sw / "runs/h23-sw/events.json").read_bytes())["events"]
    evid_23_sw = json.loads((pkg_23_sw / "runs/h23-sw/evidence.json").read_bytes())
    assert view_23_sw["time"]["end_s"] == 0.0023
    assert view_23_sw["completion"] == {
        "status": "complete",
        "valid_intervals": [{"start_s": 0.0, "end_s": 0.0023}],
    }
    assert len(ev_23_sw) == 2
    assert all(e["timing"]["time_s"] == pytest.approx(0.0021, abs=1e-15) for e in ev_23_sw)
    assert evid_23_sw["horizon_coverage"]["covers_horizon"] is True

    # 2(b): WITHOUT switches -> exact terminal frame 2.3 ms and strict 0-ULP parity with legacy
    res_23_leg = run_vector_windowed(spec_23, wpol)
    res_23_no = run_vector_windowed(
        spec_23,
        wpol,
        recording="viz",
        viz_stride=5,
        viz_channels=("pump_dissipated_energy_pJ",),
        schema=schema_f2,
    )
    assert verify_endpoint_parity(res_23_leg, res_23_no).bitwise_equal is True
    vt_23_no = res_23_no.resources["viz_telemetry"]
    assert vt_23_no.step_indices.tolist() == [0, 5, 10, 15, 20, 23]
    assert vt_23_no.times[-1] == 0.0023
    run_23_no = gsr.gpu_run_input_from_viz_telemetry(
        vt_23_no,
        run_id="h23-no",
        case_id="h23-no",
        label="23-step run without switches",
        schema=schema_f2,
        recording_metadata=res_23_no.resources["recording"],
    )
    pkg_23_no = tmp_path / "f2-23-no"
    gsr.export_gpu_spatial_replay(pkg_23_no, runs=[run_23_no], metadata=fixed_meta)
    assert [V.check(pkg_23_no)[k] for k in ("readable", "problems", "notes")] == [True, [], []]
    view_23_no = json.loads((pkg_23_no / "runs/h23-no/view.json").read_bytes())
    assert view_23_no["time"]["end_s"] == 0.0023
    assert view_23_no["completion"] == {
        "status": "complete",
        "valid_intervals": [{"start_s": 0.0, "end_s": 0.0023}],
    }

    # 2(c): Externally truncated telemetry (times[-1]=2.0 ms < horizon=2.3 ms) MUST NOT be complete
    vt_trunc = SimpleNamespace(
        world_ids=(1, 2),
        times=vt_23_no.times[:-1],
        channels={"pump_dissipated_energy_pJ": vt_23_no.channels["pump_dissipated_energy_pJ"][:-1]},
        discrete_events=(),
        discrete_event_overflow=0,
    )
    run_trunc = gsr.gpu_run_input_from_viz_telemetry(
        vt_trunc,
        run_id="h23-trunc",
        case_id="h23-trunc",
        label="Truncated telemetry before horizon",
        schema=schema_f2,
        recording_metadata={"horizon_time_s": 0.0023},
        completion_status="complete",
    )
    pkg_trunc = tmp_path / "f2-23-trunc"
    gsr.export_gpu_spatial_replay(pkg_trunc, runs=[run_trunc], metadata=fixed_meta)
    _pack_and_check(pkg_trunc, tmp_path / "f2-23-trunc-play")
    view_tr = json.loads((pkg_trunc / "runs/h23-trunc/view.json").read_bytes())
    evid_tr = json.loads((pkg_trunc / "runs/h23-trunc/evidence.json").read_bytes())
    assert view_tr["time"]["end_s"] == 0.0023
    assert view_tr["completion"]["status"] == "partial"
    assert view_tr["completion"]["valid_intervals"] == [{"start_s": 0.0, "end_s": 0.002}]
    assert "uncovered tail" in view_tr["completion"]["reason"]
    assert any(
        r["id"] == "uncovered-horizon-tail" for r in view_tr["detail"]["recording_reduction"]
    )
    assert evid_tr["horizon_coverage"]["covers_horizon"] is False
    assert evid_tr["horizon_coverage"]["recorded_end_s"] == 0.002
    assert evid_tr["horizon_coverage"]["declared_horizon_s"] == 0.0023

    # Events lying past truncated times[-1]=2.0 ms MUST fail closed
    vt_trunc_ev = SimpleNamespace(
        world_ids=(1, 2),
        times=vt_23_no.times[:-1],
        channels={"pump_dissipated_energy_pJ": vt_23_no.channels["pump_dissipated_energy_pJ"][:-1]},
        discrete_events=vt_23_sw.discrete_events,
        discrete_event_overflow=0,
        simulation_end_time_s=0.0023,
    )
    run_trunc_ev = gsr.gpu_run_input_from_viz_telemetry(
        vt_trunc_ev,
        run_id="h23-trunc-ev",
        case_id="h23-trunc-ev",
        label="Truncated telemetry with past-end event",
        schema=schema_f2,
    )
    with pytest.raises(sr_mod.RecordingRefused, match="lies outside run range"):
        gsr.export_gpu_spatial_replay(
            tmp_path / "f2-23-trunc-ev", runs=[run_trunc_ev], metadata=fixed_meta
        )


# ------------------------------------------------------------------ 9. Real L4 GPU integration test


@pytest.mark.skipif(
    not _gpu_ready(),
    reason="Requires local GPU backend with XLA_FLAGS=--xla_gpu_deterministic_ops=true",
)
def test_gpu_l4_four_tier_hero_replay_and_at3_export(tmp_path):
    """Live NVIDIA L4 GPU test: all 4 tiers, bitwise two-pass hero replay, and @3 packing."""
    scales = [1.0 + 0.01 * i for i in range(16)]
    spec = _pump_cohort(scales, arm="clamped", end_time=0.002, dt=0.0001, backend="gpu")
    wpol = WindowPolicy(10, "checkpoints")

    res_ep = run_vector_windowed(spec, wpol, tier="endpoint")
    res_st = run_vector_sweep(spec, wpol)
    res_st_repeat = run_vector_sweep(spec, wpol)
    assert res_st_repeat.timings["compile_seconds"] == 0.0
    assert res_st_repeat.timings["execute_seconds"] > 0.0
    res_vz = run_vector_windowed(
        spec, wpol, recording="viz", viz_stride=5, viz_channels=("pump_dissipated_energy_pJ",)
    )
    res_fr = run_vector_windowed(spec, wpol, recording="full")

    for res in (res_ep, res_st, res_vz):
        rep = verify_endpoint_parity(res_fr, res, rtol=0.0, atol=0.0)
        assert rep.bitwise_equal is True
        assert rep.max_abs_diff == 0.0

    hero = replay_selected_worlds(
        spec,
        select_heroes=lambda p1: [1, 16],
        window_policy=wpol,
        recording="viz",
        viz_stride=5,
        viz_channels=("pump_dissipated_energy_pJ",),
    )
    assert hero.parity.bitwise_equal is True
    assert hero.parity.max_abs_diff == 0.0
    assert hero.viz_telemetry is not None
    assert hero.viz_telemetry.world_ids == (1, 16)

    schema = ModelVizSchema(
        model_id="cells.model.resolved_pump_tissue@1",
        entity_type="gpu_replay.tissue",
        length_unit="um",
        viz_channels=(
            VizChannelSpec(
                name="pump_dissipated_energy_pJ",
                meaning="Total cumulative pump dissipated energy across membranes",
                unit="pJ",
                role="cumulative",
                state_field="pump_dissipated_energy_pJ",
                reduction="sum",
            ),
        ),
        population=PopulationSchema(
            domain_id="heroes",
            context_entity_id="heroes-all",
            shape_kind="sphere",
            shape_dimensions={"radius": 0.5},
        ),
        piece_id="cells.model.resolved_pump_tissue@1",
    )
    run_in = gsr.gpu_run_input_from_viz_telemetry(
        hero.viz_telemetry,
        run_id="gpu-hero",
        case_id="gpu-hero",
        label="L4 GPU hero replay",
        schema=schema,
        recording_metadata=hero.pass2.resources["recording"],
    )
    src_dir = tmp_path / "gpu-src"
    play_dir = tmp_path / "gpu-play"
    rep = gsr.export_gpu_spatial_replay(
        src_dir,
        runs=[run_in],
        metadata=gsr.GpuReplayPackageMetadata(
            experiment={
                "id": "gpu-l4-hero-test",
                "title": "L4 GPU hero replay @3 check",
                "description": "End-to-end L4 GPU two-pass hero replay exported and packed to @3.",
                "question": "Does GPU hero replay pack cleanly?",
                "summary": "GPU hero replay test.",
                "status": "Development test package.",
                "judgement": {"judged": False},
            },
            subjects=[{"id": "sub-gpu", "label": "GPU tissue world"}],
        ),
    )
    assert [rep["readable"], rep["problems"]] == [True, []]
    pack_tool = str(ROOT / "visualizer/tools/pack_replay.py")
    check_tool = str(ROOT / "visualizer/tools/check_replay_package.py")
    pack_proc = subprocess.run(
        [sys.executable, "-I", pack_tool, str(src_dir), str(play_dir)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert pack_proc.returncode == 0, pack_proc.stderr + pack_proc.stdout
    chk_proc = subprocess.run(
        [sys.executable, "-I", check_tool, str(play_dir), "--json"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert chk_proc.returncode == 0, chk_proc.stderr + chk_proc.stdout
    assert json.loads(chk_proc.stdout)["readable"] is True
    gpu_view = json.loads((src_dir / "runs" / "gpu-hero" / "view.json").read_bytes())
    assert any(
        t["kind"] == "quantity" and t["track_id"].endswith("pump_dissipated_energy_pJ")
        for t in gpu_view["tracks"]
    )
