"""Bounded single-world execution using the ordinary checked numerical path."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import partial
from time import perf_counter

import jax
import numpy as np

from cells.definitions.specs import (
    ConfigError,
    SimulationSpec,
    _integer,
    _number,
    is_parsed_spec,
    parse_spec,
)
from cells.execution import blas_threads, row_checks
from cells.execution import energy_check as energy
from cells.execution.devices import execution_device
from cells.execution.errors import NumericalError
from cells.execution.grid import EventGrid, applied_definition, checked_grid, require_scalar_path
from cells.execution.hero_replay import (
    RecordingConfig as RecordingConfig,
)
from cells.execution.hero_replay import (
    RecordingPolicy,
    VizWindowChunk,
    build_state_viz_extractor,
    concat_viz_chunks,
    initial_rotor_phase_state,
    resolve_recording_policy,
)
from cells.execution.resources import fixed_bytes, row_bytes
from cells.execution.runner import (
    CheckedRunResult,
    RunResult,
    _accept_segment,
    _checked_eager_rollout,
    _compiled_checked_rollout,
    _compiled_discrete_rollout,
    _compiled_rollout,
    _discrete_rollout,
    _eager_rollout,
    _run_segment,
    _WindowExecution,
    integration_steps,
    takes_layout,
    takes_steps,
    validate_checkpoint,
    with_energy_record,
)
from cells.execution.schedule import control_values
from cells.execution.state import Checkpoint, initialise
from cells.registry.models import get_model

_ROW_CHECK_MODES = row_checks.MODES


@dataclass(frozen=True, eq=False, repr=False, init=False)
class WindowPolicy:
    """How a windowed run is cut, recorded and checked.

    row_checks is the scalar windowed path's choice of where every accepted row is checked:
    "host" (the default: the model's check_values) or "device" (execution/row_checks.py: the
    model's compiled device checks, with windows near a bound decided by the host). It is an
    execution choice, so a restart may change it. Only "device" is written by to_dict(), so
    every earlier policy record keeps its bytes. The batch and vector paths refuse "device".

    recording_policy is accepted by ``__init__`` and exposed via the read-only
    ``recording_policy`` property (kept outside ``dataclasses.fields`` / ``dataclasses.asdict``
    so legacy three-field dataclass inspection remains byte-for-byte identical) and included in
    ``__eq__``, ``__hash__``, ``__repr__``, ``__replace__``, and ``to_dict()``.
    """

    window_steps: int = 256
    recording: str = "observations"
    row_checks: str = "host"

    def __init__(
        self,
        window_steps: int = 256,
        recording: str = "observations",
        row_checks: str = "host",
        recording_policy: RecordingPolicy | None = None,
    ):
        object.__setattr__(self, "window_steps", window_steps)
        object.__setattr__(self, "recording", recording)
        object.__setattr__(self, "row_checks", row_checks)
        _integer(self.window_steps, "window_steps")
        if type(self.recording) is not str or self.recording not in (
            "full",
            "observations",
            "checkpoints",
            "off",
            "viz",
        ):
            raise ConfigError("recording must be full, observations, checkpoints, off or viz")
        if type(self.row_checks) is not str or self.row_checks not in _ROW_CHECK_MODES:
            raise ConfigError("row_checks must be host or device")
        parsed = None if recording_policy is None else RecordingPolicy.from_dict(recording_policy)
        object.__setattr__(self, "_recording_policy", parsed)

    @property
    def recording_policy(self) -> RecordingPolicy | None:
        return self._recording_policy

    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        return (
            self.window_steps == other.window_steps
            and self.recording == other.recording
            and self.row_checks == other.row_checks
            and self._recording_policy == other._recording_policy
        )

    def __hash__(self):
        return hash(
            (self.window_steps, self.recording, self.row_checks, self._recording_policy)
        )

    def __repr__(self):
        base = (
            f"WindowPolicy(window_steps={self.window_steps!r}, "
            f"recording={self.recording!r}, row_checks={self.row_checks!r}"
        )
        if self._recording_policy is None:
            return f"{base})"
        return f"{base}, recording_policy={self._recording_policy!r})"

    def __replace__(self, /, **changes):
        fields_kw = {
            "window_steps": self.window_steps,
            "recording": self.recording,
            "row_checks": self.row_checks,
            "recording_policy": self._recording_policy,
        }
        unknown = set(changes) - fields_kw.keys()
        if unknown:
            raise TypeError(
                f"WindowPolicy.__replace__() got unexpected keyword arguments {sorted(unknown)!r}"
            )
        fields_kw.update(changes)
        return type(self)(**fields_kw)

    def to_dict(self):
        out = {"window_steps": self.window_steps, "recording": self.recording}
        if self.row_checks != "host":
            out["row_checks"] = self.row_checks
        if self._recording_policy is not None:
            out["recording_policy"] = self._recording_policy.to_dict()
        return out


DEFAULT_POLICY = WindowPolicy()


@dataclass(frozen=True)
class WindowPlan:
    spec: SimulationSpec
    policy: WindowPolicy
    grid: EventGrid
    start_step: int
    window_count: int
    max_observations: int
    estimated_working_bytes: int
    # D283: the declared definition where the clock snaps an event (spec is then its applied copy,
    # applied_definition), and the snaps; None and () otherwise.
    declared: SimulationSpec | None = None
    snapped: tuple = ()
    recording_policy: RecordingPolicy | None = None
    viz_stride: int = 0
    viz_channels: tuple = ()


def _validate_simulation_spec(spec):
    """Return an already-parsed SimulationSpec in O(1) without a to_dict() -> parse_spec()
    round-trip; fall back fail-closed to parse_spec() for raw dicts and any Python-constructed
    or dataclasses.replace-mutated SimulationSpec."""
    if isinstance(spec, dict):
        return parse_spec(spec)
    if is_parsed_spec(spec):
        return spec
    if type(spec) is not SimulationSpec:
        raise ConfigError("Expected a SimulationSpec")
    return parse_spec(spec.to_dict())


def _plan_windows_metadata(spec, policy=DEFAULT_POLICY, checkpoint=None, *, energy_check=False):
    """energy_check: the caller is the scalar window path, which runs the step-doubled energy
    check; a definition selecting it is refused on every other path (the batch and vector
    windows share this planner), fail-closed."""
    spec = _validate_simulation_spec(spec)
    declared, (spec, snapped) = spec, applied_definition(spec)  # D283: () without a snap.
    if energy.selected(spec) and not energy_check:
        raise ConfigError(
            "execution.energy_check runs only through cells.execution.runner.run and the "
            "scalar windows (refused on this path)"
        )
    require_scalar_path(spec, energy_check)  # Declared fine windows take the same rule.
    if type(policy) is not WindowPolicy:
        raise ConfigError("Expected a WindowPolicy")
    policy = WindowPolicy(**policy.to_dict())
    if policy.row_checks == "device":
        row_checks.admit(spec)
    grid = EventGrid(spec)
    if checkpoint is not None and type(checkpoint) is not Checkpoint:
        raise ConfigError("Expected a complete Checkpoint")
    start_time = 0.0 if checkpoint is None else _number(checkpoint.time, "checkpoint time")
    start = grid.exact_index(start_time)
    remaining = len(grid) - 1 - start
    width = min(policy.window_steps, remaining)
    # Count only the largest resident observation group, without keeping one
    # counter per window. Boundary samples belong to the preceding window.
    peak, count, previous = 0, 0, None
    requested = spec.experiment.observation_times
    for i in range(bisect_left(requested, start_time), len(requested)):
        bucket = max(0, (bisect_left(grid, requested[i]) - start - 1) // policy.window_steps)
        count = count + 1 if bucket == previous else 1
        peak, previous = max(peak, count), bucket
    # Two adjacent results may overlap in a consuming for-loop. Reserve an
    # additional observation row for continuity and complete restart storage.
    # The world's layout once (fixed_bytes, FR-43), its two results' and two restarts' rows each.
    estimate = fixed_bytes(spec) + 2 * row_bytes(spec, width, peak + 1) + 2 * row_bytes(spec, 0, 0)
    estimate += 2 * energy.trace_bytes(spec, width)  # The energy check's own values (0 without it).
    if estimate > spec.execution.max_trace_bytes:
        raise ConfigError("Estimated window working storage exceeds max_trace_bytes")
    return WindowPlan(
        spec,
        policy,
        grid,
        start,
        max(1, (remaining + policy.window_steps - 1) // policy.window_steps),
        peak,
        estimate,
        declared if snapped else None,
        snapped,
    )


def _validate_window_plan(plan, checkpoint, *, energy_check=False):
    # Validate the complete declared clock, including before a restart. A short
    # or completed suffix must not turn that full-history check into one call
    # per historical step. checked_grid still caps its chunks to the storage
    # budget; this width changes neither the clock nor the execution window.
    checked_grid(plan.spec, grid=plan.grid)
    if checkpoint is not None:
        validate_checkpoint(plan.spec, checkpoint, plan.grid, energy_check=energy_check)


def _effective_window_recording_policy(
    policy,
    *,
    recording_policy=None,
    recording=None,
    tier=None,
    base_tier=None,
    viz_stride=None,
    viz_hz=None,
    viz_channels=None,
    channel_mask=None,
    accumulate_rotor_phases=False,
):
    """Resolve optional 4-tier RecordingPolicy; returns None for legacy callers (0-diff)."""
    explicit = resolve_recording_policy(
        recording_policy=recording_policy,
        recording=recording,
        tier=tier,
        base_tier=base_tier,
        viz_stride=viz_stride,
        viz_hz=viz_hz,
        viz_channels=viz_channels,
        channel_mask=channel_mask,
        accumulate_rotor_phases=accumulate_rotor_phases,
    )
    if explicit is not None:
        if getattr(policy, "recording_policy", None) is not None:
            raise ConfigError(
                "Pass recording_policy either on WindowPolicy or as keyword arguments, not both"
            )
        return explicit
    if getattr(policy, "recording_policy", None) is not None:
        return policy.recording_policy
    if getattr(policy, "recording", None) in ("off", "viz"):
        return RecordingPolicy(recording=policy.recording)
    return None


def _resolve_scalar_viz_plan(spec, rec_policy, *, schema=None, viz_extractor=None):
    if rec_policy is None:
        return 0, ()
    stride = rec_policy.resolve_stride(spec.execution.dt)
    if rec_policy.tier != "viz":
        return 0, ()
    model = get_model(spec.model)
    if schema is not None and schema.channel_names:
        available = schema.channel_names
    elif viz_extractor is not None and rec_policy.viz_channels is not None:
        available = rec_policy.viz_channels
    else:
        available = tuple(getattr(getattr(model, "STATE_TYPE", None), "_fields", ()))
    selected = rec_policy.resolve_channels(available)
    return stride, selected


def plan_windows(
    spec,
    policy=DEFAULT_POLICY,
    checkpoint=None,
    *,
    recording_policy=None,
    recording=None,
    tier=None,
    base_tier=None,
    viz_stride=None,
    viz_hz=None,
    viz_channels=None,
    channel_mask=None,
    accumulate_rotor_phases=False,
    viz_extractor=None,
    schema=None,
):
    rec_policy = _effective_window_recording_policy(
        policy,
        recording_policy=recording_policy,
        recording=recording,
        tier=tier,
        base_tier=base_tier,
        viz_stride=viz_stride,
        viz_hz=viz_hz,
        viz_channels=viz_channels,
        channel_mask=channel_mask,
        accumulate_rotor_phases=accumulate_rotor_phases,
    )
    plan = _plan_windows_metadata(spec, policy, checkpoint, energy_check=True)
    if checkpoint is not None:  # A step-doubled run's first row takes its energy record here.
        checkpoint = with_energy_record(plan.spec, checkpoint)
    _validate_window_plan(plan, checkpoint, energy_check=True)
    if rec_policy is not None:
        stride, selected = _resolve_scalar_viz_plan(
            plan.spec, rec_policy, schema=schema, viz_extractor=viz_extractor
        )
        plan = WindowPlan(
            plan.spec,
            plan.policy,
            plan.grid,
            plan.start_step,
            plan.window_count,
            plan.max_observations,
            plan.estimated_working_bytes,
            plan.declared,
            plan.snapped,
            rec_policy,
            stride,
            selected,
        )
    return plan


def _can_defer_host_history(spec, model):
    """Whether clean device-decided windows in run_windowed (no sink, recording != 'full') may
    skip full host history concatenation because the model's unpatched observe_history inspects
    only requested accepted timestamps (exact 0-ULP parity). Uses exact import-time function
    identity checks so @functools.wraps monkeypatches also fail closed."""
    if energy.selected(spec):
        return False
    obs_fn = getattr(model, "observe_history", None)
    if obs_fn is None:
        return False
    from cells.models import pump_composite, surface_pump, surface_pump_v2, surface_pump_v3

    if isinstance(model, pump_composite.Composition):
        return (
            "observe_history" not in model.__dict__
            and type(model).observe_history is pump_composite._DEFAULT_OBSERVE_HISTORY
        )
    if isinstance(model, pump_composite.FamilyModel):
        return (
            "observe_history" not in model.__dict__
            and type(model).observe_history is pump_composite._DEFAULT_FAMILY_OBSERVE_HISTORY
            and "observe_history" not in model.composition.__dict__
            and type(model.composition).observe_history is pump_composite._DEFAULT_OBSERVE_HISTORY
        )
    if isinstance(model, surface_pump_v3.InnerImplementation):
        return (
            isinstance(obs_fn, partial)
            and obs_fn.func is surface_pump_v3._DEFAULT_OBSERVE_HISTORY
            and obs_fn.args == ()
            and obs_fn.keywords == {"structure": model.structure}
            and surface_pump_v3.observe_history is surface_pump_v3._DEFAULT_OBSERVE_HISTORY
        )
    if model is surface_pump_v3:
        return obs_fn is surface_pump_v3._DEFAULT_OBSERVE_HISTORY
    if model is surface_pump:
        return obs_fn is surface_pump._DEFAULT_OBSERVE_HISTORY
    if model is surface_pump_v2:
        return (
            obs_fn is surface_pump_v2.observe_history
            and not hasattr(obs_fn, "__wrapped__")
            and getattr(obs_fn, "__module__", None) == "cells.models.surface_pump_v2"
            and getattr(obs_fn, "__qualname__", None) == "observe_history"
        )
    return False


def _observation_tail(
    model, spec, observations, previous, grid, *, counting=None, host_layout=None, pass_layout=False
):
    """Read-only sampled-state continuity shared by scalar and cohort windows.

    previous is the last sampled row of the earlier windows and, for models whose
    checks take step counts, its accepted-step index on grid (those models observe
    accepted integration boundaries only).
    """
    if len(observations.times):
        sampled = model.STATE_TYPE(*(getattr(observations, k) for k in model.STATE_TYPE._fields))
        counting = takes_steps(model) if counting is None else counting
        steps = [grid.exact_index(float(t)) for t in observations.times] if counting else None
        if previous is not None:
            row, step = previous
            joined = model.STATE_TYPE(
                *(np.concatenate((a, b)) for a, b in zip(row, sampled, strict=True))
            )
            check_kw = {"steps": [step, *steps]} if counting else {}
            if pass_layout and host_layout is not None:
                check_kw["layout"] = host_layout
            model.check_values(joined, spec, **check_kw)
        previous = model.STATE_TYPE(*(v[-1:].copy() for v in sampled)), steps and steps[-1]
    for value in vars(observations).values():
        value.setflags(write=False)
    return previous


def _run_unchecked_segment(spec, checkpoint, times, requested, *, model, host_layout=None):
    """Execute one scalar window omitting host ``check_values`` ledger checks (``tier='endpoint'``).

    Step-level numerical/domain validity still fails closed with ``NumericalError``.
    """
    started = perf_counter()
    device = execution_device(spec.execution.backend)
    state = jax.device_put(checkpoint.state, device)
    layout = jax.device_put(checkpoint.layout, device)
    parameters = jax.device_put(model.parameters(spec, layout), device)
    controls = jax.device_put(control_values(spec, times[:-1]), device)
    steps = jax.device_put(integration_steps(spec, times), device)
    jax.block_until_ready((state, steps, controls, parameters))
    prepared = perf_counter()
    compile_seconds = 0.0
    if len(times) > 1:
        args = (state, steps, controls, parameters, layout.active)
        if hasattr(model, "checked_step"):
            if spec.execution.jit:
                compiled = _compiled_discrete_rollout.lower(*args, model.checked_step).compile()
                compile_seconds = perf_counter() - prepared
                exec_start = perf_counter()
                final_state, history, valid = compiled(*args)
            else:
                exec_start = perf_counter()
                with jax.disable_jit():
                    final_state, history, valid = _discrete_rollout(*args, model.checked_step)
            failed = np.flatnonzero(~np.asarray(valid))
            if len(failed):
                idx = int(failed[0])
                raise NumericalError(
                    f"{spec.execution.solver} domain failure on "
                    f"[{times[idx]}, {times[idx + 1]}]; no invalid step accepted"
                )
        elif hasattr(model, "domain_valid"):
            if spec.execution.jit:
                compiled = _compiled_checked_rollout.lower(
                    *args, model.rhs, model.domain_valid
                ).compile()
                compile_seconds = perf_counter() - prepared
                exec_start = perf_counter()
                final_state, history, valid = compiled(*args)
            else:
                exec_start = perf_counter()
                final_state, history, valid = _checked_eager_rollout(
                    *args, model.rhs, model.domain_valid
                )
            failed = np.flatnonzero(~np.asarray(valid))
            if len(failed):
                idx = int(failed[0])
                raise NumericalError(
                    f"RK4 trial/endpoint domain failure on [{times[idx]}, {times[idx + 1]}]; "
                    "no invalid state accepted or repaired"
                )
        elif spec.execution.jit:
            compiled = _compiled_rollout.lower(*args, model.rhs).compile()
            compile_seconds = perf_counter() - prepared
            exec_start = perf_counter()
            final_state, history = compiled(*args)
        else:
            exec_start = perf_counter()
            final_state, history = _eager_rollout(*args, model.rhs)
        jax.block_until_ready((final_state, history))
        execute_seconds = perf_counter() - exec_start
        transfer_started = perf_counter()
        arrays = tuple(
            np.concatenate((np.asarray(s)[None, :], np.asarray(h)), axis=0)
            for s, h in zip(state, history, strict=True)
        )
    else:
        execute_seconds = 0.0
        transfer_started = perf_counter()
        final_state = state
        arrays = tuple(np.array(v, copy=True)[None, :] for v in state)
    analysis_started = perf_counter()
    accepted_history = model.STATE_TYPE(*arrays)
    accepted_history, observations, final = _accept_segment(
        model,
        spec,
        checkpoint,
        times,
        arrays,
        accepted_history,
        final_state,
        layout,
        requested,
        host_layout=host_layout,
    )
    timings = {
        "preparation_seconds": prepared - started,
        "compile_or_cache_seconds": compile_seconds,
        "execute_seconds": execute_seconds,
        "host_transfer_and_assembly_seconds": analysis_started - transfer_started,
        "analysis_seconds": perf_counter() - analysis_started,
        "total_run_seconds": perf_counter() - started,
    }
    return RunResult(
        spec, final, checkpoint.step_index, times, accepted_history, observations, timings, {}
    )


def _iter_windows(plan, checkpoint, *, defer_host_history=False):
    spec = plan.spec
    checks_enabled = plan.recording_policy is None or plan.recording_policy.checks_enabled
    created = initialise(spec) if checkpoint is None else None
    checkpoint = created if checkpoint is None else checkpoint
    checkpoint = with_energy_record(spec, checkpoint, initial=created)  # Unchanged without X2.
    if checks_enabled or created is None or energy.selected(spec):
        validate_checkpoint(spec, checkpoint, plan.grid, initial=created, energy_check=True)
    requested = spec.experiment.observation_times
    observation_index = bisect_left(requested, checkpoint.time)
    previous_observed = None
    model = get_model(spec.model)
    counting = takes_steps(model)
    pass_layout = takes_layout(model)
    host_layout = (
        type(checkpoint.layout)(*(np.asarray(v) for v in checkpoint.layout))
        if pass_layout
        else None
    )
    remaining = len(plan.grid) - 1 - plan.start_step
    execution = (
        _WindowExecution(
            spec,
            min(plan.policy.window_steps, remaining),
            defer_host_history=(
                defer_host_history
                and plan.policy.row_checks == "device"
                and plan.policy.recording != "full"
                and _can_defer_host_history(spec, model)
            ),
            control_table_budget=max(
                0, spec.execution.max_trace_bytes - plan.estimated_working_bytes
            ),
        )
        if spec.execution.jit and remaining and checks_enabled
        else None
    )
    if execution is not None and plan.policy.row_checks == "device":
        execution.row_checks = row_checks.DeviceRowChecks.build(
            spec, checkpoint, execution_device(spec.execution.backend)
        )
    for times in plan.grid.windows(plan.start_step, plan.policy.window_steps):
        stop = bisect_right(requested, float(times[-1]))
        if checks_enabled:
            result = _run_segment(
                spec,
                checkpoint,
                times,
                requested[observation_index:stop],
                window_execution=execution,
            )
            previous_observed = _observation_tail(
                model,
                spec,
                result.observations,
                previous_observed,
                plan.grid,
                counting=counting,
                host_layout=host_layout,
                pass_layout=pass_layout,
            )
        else:
            result = _run_unchecked_segment(
                spec,
                checkpoint,
                times,
                requested[observation_index:stop],
                model=model,
                host_layout=host_layout,
            )
        observation_index = stop
        checkpoint = result.final
        yield result
        del result


def iter_windows(
    spec,
    policy=DEFAULT_POLICY,
    checkpoint=None,
    *,
    recording_policy=None,
    recording=None,
    tier=None,
    base_tier=None,
    viz_stride=None,
    viz_hz=None,
    viz_channels=None,
    channel_mask=None,
    accumulate_rotor_phases=False,
    viz_extractor=None,
    schema=None,
):
    """Yield fully checked windows; retaining them is the caller's memory choice.

    Preflight runs before returning the iterator. Recording affects the disk
    writer only; an iterator/sink always sees every checked state and observation.
    """
    blas_threads.require_pinned("iter_windows")  # D190.
    plan = plan_windows(
        spec,
        policy,
        checkpoint,
        recording_policy=recording_policy,
        recording=recording,
        tier=tier,
        base_tier=base_tier,
        viz_stride=viz_stride,
        viz_hz=viz_hz,
        viz_channels=viz_channels,
        channel_mask=channel_mask,
        accumulate_rotor_phases=accumulate_rotor_phases,
        viz_extractor=viz_extractor,
        schema=schema,
    )
    return _iter_windows(plan, checkpoint)


def merge_diagnostics(total, current):
    """The seven current models declare maximum-error diagnostics, not averages."""
    if total and total.keys() != current.keys():
        raise ConfigError("Window diagnostic fields changed during execution")
    for name, value in current.items():
        if not name.startswith("max_") or not np.isfinite(value) or value < 0:
            raise ConfigError("Window diagnostics require explicit nonnegative maximum reducers")
        total[name] = max(total.get(name, 0.0), float(value))


@dataclass(frozen=True)
class WindowedResult:
    spec: SimulationSpec
    policy: WindowPolicy
    final: Checkpoint
    start_step: int
    start_time: float
    diagnostics: dict
    timings: dict
    resources: dict

    def summary(self):
        model = get_model(self.spec.model)
        endpoint = model.STATE_TYPE(*(np.asarray(v)[None] for v in self.final.state))
        out = {
            "status": "complete",
            "start_time": self.start_time,
            "end_time": self.final.time,
            "executed_steps": self.final.step_index - self.start_step,
            "global_step_index": self.final.step_index,
            "active_cells": int(np.count_nonzero(self.final.layout.active)),
            "capacity": self.spec.execution.capacity,
            **model.summarize(endpoint, self.diagnostics, self.spec),
        }
        rec_meta = self.resources.get("recording")
        if isinstance(rec_meta, dict) and rec_meta.get("ledgers_measured") is False:
            out["ledgers_measured"] = False
            out["unmeasured_checks"] = list(rec_meta.get("unmeasured_checks", ()))
        return out


def _consume_windows(
    plan,
    checkpoint,
    sink,
    *,
    started,
    preparation_seconds,
    viz_extractor=None,
    rotor_omega_fn=None,
    schema=None,
):
    diagnostics, timings = {}, {}
    peak_history = peak_observations = observation_count = window_count = 0
    sink_seconds = 0.0
    device = plan.policy.row_checks == "device"
    report = row_checks.new_report() if device else None
    rec_policy = plan.recording_policy
    viz_chunks = []
    rotor_state = None
    model = get_model(plan.spec.model)
    active_extractor = None
    if rec_policy is not None and rec_policy.tier == "viz":
        active_extractor = (
            viz_extractor
            if viz_extractor is not None
            else build_state_viz_extractor(model, plan.viz_channels, schema=schema)
        )
        if rec_policy.accumulate_rotor_phases and rotor_omega_fn is None:
            rotor_omega_fn = getattr(model, "rotor_angular_velocities", None)
            if rotor_omega_fn is None:
                raise ConfigError(
                    "accumulate_rotor_phases=True requires rotor_omega_fn or a model "
                    "implementing rotor_angular_velocities"
                )
    defer_allowed = (
        sink is None
        and device
        and plan.policy.recording != "full"
        and (rec_policy is None or rec_policy.tier != "viz")
    )
    for window in _iter_windows(
        plan,
        checkpoint,
        defer_host_history=defer_allowed,
    ):
        merge_diagnostics(diagnostics, window.diagnostics)
        if device and isinstance(window, CheckedRunResult):
            row_checks.merge_outcomes(report, window.row_checks)
        for name, value in window.timings.items():
            timings[name] = timings.get(name, 0.0) + value
        peak_history = max(
            peak_history, sum(v.nbytes for v in window.history) + window.times.nbytes
        )
        peak_observations = max(
            peak_observations, sum(v.nbytes for v in vars(window.observations).values())
        )
        observation_count += len(window.observations.times)
        if rec_policy is not None and rec_policy.tier == "viz":
            stride = plan.viz_stride
            w_times = np.asarray(window.times, dtype=np.float64)
            n_rows = len(w_times)
            start_idx = window.start_step
            row_indices = [
                r
                for r in range(0 if window_count == 0 else 1, n_rows)
                if (start_idx + r) % stride == 0
            ]
            layout_host = type(window.final.layout)(
                *(np.asarray(v) for v in window.final.layout)
            )
            params_host = model.parameters(plan.spec, layout_host)
            ctrls = control_values(plan.spec, w_times[:-1]) if n_rows > 1 else None
            if ctrls is not None:
                ctrl0 = jax.tree.map(lambda v: np.asarray(v[0]), ctrls)
            else:
                raw_ctrl0 = control_values(plan.spec, w_times[:1])
                ctrl0 = jax.tree.map(lambda v: np.asarray(v[0]), raw_ctrl0)
            # Optional trapezoidal rotor phase accumulation across every step of the window
            step_phases = None
            step_roll = None
            if rec_policy.accumulate_rotor_phases and rotor_omega_fn is not None:
                if rotor_state is None:
                    s0 = model.STATE_TYPE(*(np.asarray(v[0]) for v in window.history))
                    om0, rom0 = rotor_omega_fn(s0, ctrl0, params_host, layout_host.active)
                    rotor_state = initial_rotor_phase_state(
                        np.asarray(om0, dtype=np.float64), np.asarray(rom0, dtype=np.float64)
                    )
                p_list = [rotor_state.rotor_phases_rad.copy()]
                r_list = [float(rotor_state.body_roll_rad)]
                for r in range(1, n_rows):
                    sr = model.STATE_TYPE(*(np.asarray(v[r]) for v in window.history))
                    cr = jax.tree.map(lambda v, idx=r - 1: np.asarray(v[idx]), ctrls)
                    om_r, rom_r = rotor_omega_fn(sr, cr, params_host, layout_host.active)
                    om_r = np.asarray(om_r, dtype=np.float64)
                    rom_r = float(np.asarray(rom_r, dtype=np.float64))
                    dt_r = float(w_times[r] - w_times[r - 1])
                    nxt_p = rotor_state.rotor_phases_rad + 0.5 * (
                        rotor_state.prev_rotor_omega + om_r
                    ) * dt_r
                    nxt_r = float(rotor_state.body_roll_rad) + 0.5 * (
                        float(rotor_state.prev_roll_omega) + rom_r
                    ) * dt_r
                    rotor_state = type(rotor_state)(
                        nxt_p, np.float64(nxt_r), om_r, np.float64(rom_r)
                    )
                    p_list.append(nxt_p.copy())
                    r_list.append(nxt_r)
                if row_indices:
                    step_phases = np.stack([p_list[r] for r in row_indices], axis=0)[:, None, :]
                    step_roll = np.asarray(
                        [r_list[r] for r in row_indices], dtype=np.float64
                    )[:, None]
            if row_indices:
                extracted = []
                for r in row_indices:
                    sr = model.STATE_TYPE(*(np.asarray(v[r]) for v in window.history))
                    cr = (
                        ctrl0
                        if r == 0
                        else jax.tree.map(lambda v, idx=r - 1: np.asarray(v[idx]), ctrls)
                    )
                    extracted.append(active_extractor(sr, cr, params_host, layout_host.active))
                chan_arrays = {
                    k: np.stack([np.asarray(row[k]) for row in extracted], axis=0)[:, None]
                    for k in extracted[0]
                }
                t_sel = w_times[row_indices]
                s_sel = np.asarray([start_idx + r for r in row_indices], dtype=np.int64)
                v_sel = np.ones((len(row_indices), 1), dtype=np.uint8)
                nbytes = sum(a.nbytes for a in chan_arrays.values()) + t_sel.nbytes
                if step_phases is not None:
                    nbytes += step_phases.nbytes + step_roll.nbytes
                viz_chunks.append(
                    VizWindowChunk(
                        window_index=window_count,
                        world_ids=(0,),
                        times=t_sel,
                        step_indices=s_sel,
                        valid=v_sel,
                        channels=chan_arrays,
                        rotor_phases_rad=step_phases,
                        body_roll_rad=step_roll,
                        rotor_phase_origin="simulated",
                        transfer_bytes=int(nbytes),
                    )
                )
        window_count += 1
        if sink is not None:
            before = perf_counter()
            sink(window)
            sink_seconds += perf_counter() - before
        final = window.final
    timings = {f"window_{k}": v for k, v in timings.items()} | {
        "preflight_seconds": preparation_seconds,
        "sink_seconds": sink_seconds,
        "total_run_seconds": perf_counter() - started,
    }
    checked = {} if report is None else {"row_checks": report}
    if final.energy_check is not None:  # The step-doubled energy check's run-level summary.
        checked = checked | {"energy_check": energy.summary(final.energy_check)}
    if plan.grid.spans:  # Declared fine windows, as the clock runs them (provenance).
        checked = checked | {"fine_windows": plan.grid.fine_window_record()}
    if plan.snapped:  # D283: each snapped event, declared and applied.
        checked = checked | {"snapped_events": [list(pair) for pair in plan.snapped]}
    if rec_policy is not None:
        rec_meta = rec_policy.provenance_summary(
            getattr(model, "DEVICE_CHECKS", ()),
            dt=plan.spec.execution.dt,
            selected_channels=plan.viz_channels if rec_policy.tier == "viz" else None,
        )
        viz_traj = concat_viz_chunks(viz_chunks) if rec_policy.tier == "viz" else None
        rec_meta["viz_frames"] = 0 if viz_traj is None else viz_traj.frame_count
        checked = checked | {"recording": rec_meta}
        if viz_traj is not None:
            checked = checked | {"viz_telemetry": viz_traj}
        if not rec_policy.checks_enabled:
            diagnostics = {}
    return WindowedResult(
        plan.declared or plan.spec,  # The record keeps the declared definition (D283).
        plan.policy,
        final,
        plan.start_step,
        plan.grid[plan.start_step],
        diagnostics,
        timings,
        {
            "estimated_working_bytes": plan.estimated_working_bytes,
            "peak_host_history_bytes": peak_history,
            "peak_host_observation_bytes": peak_observations,
            "max_observations_per_window": plan.max_observations,
            "windows": window_count,
            "validated_observations": observation_count,
            "executed_steps": final.step_index - plan.start_step,
            "resident_off_nominal_events": len(plan.grid.extras),
        }
        | checked,
    )


def run_windowed(
    spec,
    policy=DEFAULT_POLICY,
    checkpoint=None,
    *,
    sink=None,
    recording_policy=None,
    recording=None,
    tier=None,
    base_tier=None,
    viz_stride=None,
    viz_hz=None,
    viz_channels=None,
    channel_mask=None,
    accumulate_rotor_phases=False,
    viz_extractor=None,
    rotor_omega_fn=None,
    schema=None,
):
    """Execute without retaining a whole trace. A sink runs only after window checks."""
    if sink is not None and not callable(sink):
        raise ConfigError("Window sink must be callable")
    blas_threads.require_pinned("run_windowed")  # D190.
    started = perf_counter()
    plan = plan_windows(
        spec,
        policy,
        checkpoint,
        recording_policy=recording_policy,
        recording=recording,
        tier=tier,
        base_tier=base_tier,
        viz_stride=viz_stride,
        viz_hz=viz_hz,
        viz_channels=viz_channels,
        channel_mask=channel_mask,
        accumulate_rotor_phases=accumulate_rotor_phases,
        viz_extractor=viz_extractor,
        schema=schema,
    )
    return _consume_windows(
        plan,
        checkpoint,
        sink,
        started=started,
        preparation_seconds=perf_counter() - started,
        viz_extractor=viz_extractor,
        rotor_omega_fn=rotor_omega_fn,
        schema=schema,
    )
