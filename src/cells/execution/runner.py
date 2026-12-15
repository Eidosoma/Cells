"""Host schedule + pure JAX rollout, with observations outside the dynamics."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.specs import ConfigError, SimulationSpec, parse_spec
from cells.execution import blas_threads, phases
from cells.execution import energy_check as energy
from cells.execution.devices import execution_device
from cells.execution.errors import NumericalError as NumericalError
from cells.execution.grid import (
    EventGrid,
    applied_definition,
    checked_grid,
    require_scalar_path,
)
from cells.execution.resources import trace_bytes
from cells.execution.schedule import (
    _DEFAULT_CONTROL_VALUES,
    control_values,
    prepare_control_table,
)
from cells.execution.schedule import event_index as event_index
from cells.execution.state import Checkpoint, initialise
from cells.numerics.fixed_step import rk4_checked_step, rk4_step
from cells.registry.models import get_model


def _trace_budget(spec: SimulationSpec, steps: int) -> None:
    # Conservative allowance for device/host traces, temporaries, and observations; the
    # step-doubled energy check's own per-step values are a term beside them (0 without it).
    estimate = trace_bytes(spec, steps) + energy.trace_bytes(spec, steps)
    if estimate > spec.execution.max_trace_bytes:
        raise ConfigError("Estimated trace working storage exceeds max_trace_bytes")


def _refuse_projective(spec: SimulationSpec) -> None:
    # Fine-only execution paths must not silently ignore a projective block.
    if getattr(spec, "projective", None) is not None:
        raise ConfigError("execution.projective runs only through cells.execution.runner.run")


def timeline(spec: SimulationSpec, *, energy_check=False) -> np.ndarray:
    """The shared exact grid, with storage admission before allocating a trace. energy_check: the
    caller runs the step-doubled energy check (run); a definition selecting it is refused on
    every other path (the batch paths among them), fail-closed. Declared fine windows
    (execution.fine_windows) take the same rule."""
    _refuse_projective(spec)
    if energy.selected(spec) and not energy_check:
        raise ConfigError(
            "execution.energy_check runs only through cells.execution.runner.run and the "
            "scalar windows (refused on this path)"
        )
    require_scalar_path(spec, energy_check)
    grid = EventGrid(spec)
    _trace_budget(spec, len(grid) - 1)
    times = grid.slice_array(0, len(grid) - 1)
    applied = applied_definition(spec)[0]  # D283: the controls at the instants the clock steps at.
    get_model(spec.model).check_steps(spec, np.diff(times), control_values(applied, times[:-1]))
    return times


def validate_checkpoint(
    spec: SimulationSpec, checkpoint: Checkpoint, times=None, *, initial=None, energy_check=False
) -> None:
    """Refuse a checkpoint that is not an accepted, valid state of this definition.

    ``initial`` may pass initialise(spec) when several checkpoints of one
    definition are validated, so the initial state is built once. ``energy_check``: the caller
    runs the step-doubled energy check (execution/energy_check.py; the scalar runner, its windows
    and the snapshot IO). A definition that selects it is refused on any other path, and its
    checkpoint must carry the run-level record, whose residual is the checkpoint state's; a
    definition without it takes a checkpoint without a record.
    """
    _validate_energy_record(spec, checkpoint, energy_check)
    model = get_model(spec.model)
    if times is None:
        times = checked_grid(spec)
    if (
        isinstance(checkpoint.time, bool)
        or not isinstance(checkpoint.time, (int, float))
        or not math.isfinite(checkpoint.time)
    ):
        raise ConfigError("Checkpoint time must be a finite number")
    if type(checkpoint.step_index) is not int or not 0 <= checkpoint.step_index < len(times):
        raise ConfigError("Checkpoint step index is outside the declared integration grid")
    if checkpoint.time != times[checkpoint.step_index]:
        raise ConfigError(
            "Checkpoint time does not match its accepted integration boundary (a checkpoint "
            "written before D283, on a clock that split a one-ulp step at an event the clock now "
            "snaps, is refused here)"
        )
    if type(checkpoint.event_index) is not int or checkpoint.event_index != event_index(
        spec, checkpoint.time
    ):
        raise ConfigError("Checkpoint event position is inconsistent with its schedule")
    initial = initialise(spec) if initial is None else initial
    # The layout type the definition binds (a declared field solver can select
    # its own, e.g. surface_field.FLOOR_SOLVER_ID), or the model's.
    if (
        type(checkpoint.state) is not model.STATE_TYPE
        or type(checkpoint.layout) not in (model.LAYOUT_TYPE, type(initial.layout))
        or len(checkpoint.layout) != len(initial.layout)
    ):
        raise ConfigError("Checkpoint state/layout types do not match the declared model")
    for name, values, target in zip(
        model.STATE_TYPE._fields, checkpoint.state, initial.state, strict=True
    ):
        array = np.asarray(values)
        if array.shape != target.shape or array.dtype != target.dtype:
            raise ConfigError(f"Checkpoint {name} has incompatible shape or precision")
    expected = initial.layout
    host_expected = []
    for name, values, target in zip(expected._fields, checkpoint.layout, expected, strict=True):
        array = np.asarray(values)
        target_arr = np.asarray(target)
        if array.dtype != target_arr.dtype or not np.array_equal(array, target_arr):
            raise ConfigError(f"Checkpoint layout {name} does not match the model definition")
        host_expected.append(target_arr)
    check_kw = check_steps(model, checkpoint.step_index, 1)
    if takes_layout(model):
        check_kw["layout"] = type(expected)(*host_expected)
    model.check_values(
        model.STATE_TYPE(*(np.asarray(v) for v in checkpoint.state)),
        spec,
        **check_kw,
    )
    if checkpoint.step_index == initial.step_index and any(
        not np.array_equal(a, b) for a, b in zip(checkpoint.state, initial.state, strict=True)
    ):
        raise ConfigError("Initial checkpoint does not match the declared initial state")
    if checkpoint.energy_check is not None:  # The record binds its state, within the floor.
        energy.check_binding(model, spec, checkpoint)


def _validate_energy_record(spec, checkpoint, admitted):
    """validate_checkpoint's part for the step-doubled energy check (its docstring)."""
    record = getattr(checkpoint, "energy_check", None)
    if not energy.selected(spec):
        if record is not None:
            raise ConfigError("A step-doubled energy record needs a definition that selects it")
        return
    if not admitted:
        raise ConfigError(
            "execution.energy_check runs only through cells.execution.runner.run and the "
            "scalar windows (refused on this path)"
        )
    if not isinstance(record, energy.EnergyCheckRecord):
        raise ConfigError("A checkpoint of a step-doubled run carries its energy record")


def with_energy_record(spec, checkpoint, *, initial=None):
    """The checkpoint with the step-doubled check's first record, at the run's initial row: its
    state's residual and empty sums. Unchanged without the check, or with a record."""
    if not energy.selected(spec) or checkpoint.energy_check is not None:
        return checkpoint
    model = get_model(spec.model)
    energy.require_support(model)
    initial_step = initialise(spec).step_index if initial is None else initial.step_index
    if checkpoint.step_index != initial_step:
        raise ConfigError("A step-doubled run resumed after its first row needs its energy record")
    record = energy.initial_record(energy.residual_at(model, spec, checkpoint))
    return replace(checkpoint, energy_check=record)


def branch_checkpoint(
    original: SimulationSpec, checkpoint: Checkpoint, changed: SimulationSpec
) -> Checkpoint:
    """Only supported future inputs, the horizon, and observations may change."""
    validate_checkpoint(original, checkpoint, energy_check=True)
    changed = parse_spec(changed.to_dict())
    if (
        original.model != changed.model
        or original.execution != changed.execution
        or getattr(original, "projective", None) != getattr(changed, "projective", None)
        or getattr(original, "energy_check", None) != getattr(changed, "energy_check", None)
        or getattr(original, "fine_windows", None) != getattr(changed, "fine_windows", None)
    ):
        raise ConfigError("A branch may not change model or execution settings")
    past_original = tuple(p for p in original.experiment.changes if p.time < checkpoint.time)
    past_changed = tuple(p for p in changed.experiment.changes if p.time < checkpoint.time)
    if past_original != past_changed:
        raise ConfigError("A branch cannot rewrite the input schedule before its checkpoint")
    result = replace(checkpoint, event_index=event_index(changed, checkpoint.time))
    try:
        validate_checkpoint(changed, result, energy_check=True)
    except ConfigError as exc:
        raise ConfigError(
            "Branch must retain the checkpoint as an integration boundary and a valid horizon; "
            "retain/add a supported control entry at that exact time if necessary"
        ) from exc
    return result


def _rollout(state, steps, controls, parameters, active, rhs):
    def advance(current, inputs):
        dt, control = inputs
        updated = rk4_step(rhs, current, dt, control, parameters, active)
        return updated, updated

    return jax.lax.scan(advance, state, (steps, controls))


_compiled_rollout = jax.jit(_rollout, static_argnums=(5,))


def _eager_rollout(state, steps, controls, parameters, active, rhs):
    records = []
    for index, dt in enumerate(steps):
        control = jax.tree.map(lambda v, i=index: v[i], controls)
        state = rk4_step(rhs, state, dt, control, parameters, active)
        records.append(state)
    history = jax.tree.map(lambda *values: jnp.stack(values), *records)
    return state, history


def _checked_rollout(state, steps, controls, parameters, active, rhs, domain):
    def advance(carry, inputs):
        current, previous_ok = carry
        dt, control = inputs
        updated, ok = jax.lax.cond(
            previous_ok,
            lambda y: rk4_checked_step(rhs, domain, y, dt, control, parameters, active),
            lambda y: (y, jnp.array(False)),
            current,
        )
        return (updated, ok), (updated, ok)

    (final, _), (history, valid) = jax.lax.scan(
        advance, (state, jnp.array(True)), (steps, controls)
    )
    return final, history, valid


_compiled_checked_rollout = jax.jit(_checked_rollout, static_argnums=(5, 6))


def integration_steps(spec, times):
    """A discrete model may preserve its declared step instead of subtracting labels."""
    method = getattr(get_model(spec.model), "integration_steps", None)
    return np.diff(times) if method is None else method(spec, times)


def _discrete_rollout(state, steps, controls, parameters, active, checked_step):
    def advance(carry, inputs):
        current, previous_ok = carry
        dt, control = inputs
        updated, ok = jax.lax.cond(
            previous_ok,
            lambda y: checked_step(y, dt, control, parameters, active),
            lambda y: (y, jnp.array(False)),
            current,
        )
        return (updated, ok), (updated, ok)

    (final, _), (history, valid) = jax.lax.scan(
        advance, (state, jnp.array(True)), (steps, controls)
    )
    return final, history, valid


_compiled_discrete_rollout = jax.jit(_discrete_rollout, static_argnums=(5,))


def _window_rollout(state, steps, controls, parameters, active, enabled, rhs, domain, checked_step):
    """Fixed execution shape; disabled slots never call a model or advance state."""

    def advance(carry, inputs):
        current, previous_ok = carry
        dt, control, real_step = inputs

        def evaluate(value):
            if checked_step is not None:
                return checked_step(value, dt, control, parameters, active)
            if domain is not None:
                return rk4_checked_step(rhs, domain, value, dt, control, parameters, active)
            return rk4_step(rhs, value, dt, control, parameters, active), jnp.array(True)

        updated, ok = jax.lax.cond(
            real_step & previous_ok,
            evaluate,
            lambda value: (value, previous_ok),
            current,
        )
        return (updated, ok), (updated, ok)

    (final, _), (history, valid) = jax.lax.scan(
        advance, (state, jnp.array(True)), (steps, controls, enabled)
    )
    return final, history, valid


_compiled_window_rollout = jax.jit(_window_rollout, static_argnums=(6, 7, 8))


_UNSET = object()


@dataclass
class _WindowExecution:
    """One iterator owns one compiled shape and its complete fixed definition.

    row_checks: the run's compiled device row checks (core.row_checks.DeviceRowChecks) under
    WindowPolicy row_checks="device", else None (every row checked by check_values).
    Static per-run host/device objects (model, device, resident layout/parameters, piecewise
    control table, and bounded enabled/constant-control caches) are hoisted here so later
    windows skip redundant host reconstruction and device_put traffic with exact 0-ULP parity.
    """

    spec: SimulationSpec
    width: int
    compiled: Any = None
    row_checks: Any = None
    defer_host_history: bool = False
    control_table_budget: int | None = None
    max_const_dev_controls: int = 8
    model: Any = None
    device: Any = None
    step_fn: Any = _UNSET
    takes_steps: bool | None = None
    takes_layout: bool | None = None
    doubled: bool | None = None
    control_table: Any = _UNSET
    change_times: tuple[float, ...] | None = None
    layout_source: Any = None
    device_layout: Any = None
    host_layout: Any = None
    device_parameters: Any = None
    last_device_state: Any = None
    enabled_by_steps: dict[int, Any] = field(default_factory=dict)
    const_dev_controls: dict[tuple[int, int], Any] = field(default_factory=dict)


def _pad_host_array(value, width: int):
    arr = np.asarray(value)
    if arr.shape[0] == width:
        return arr
    out = np.zeros((width, *arr.shape[1:]), dtype=arr.dtype)
    out[: arr.shape[0]] = arr
    return out


def _bind_window_execution(window_execution, spec, checkpoint):
    """Lazily populate static run objects and resident layout/parameters on _WindowExecution."""
    if window_execution.model is None:
        model = get_model(spec.model)
        window_execution.model = model
        window_execution.device = execution_device(spec.execution.backend)
        window_execution.step_fn = getattr(model, "integration_steps", None)
        window_execution.takes_steps = takes_steps(model)
        window_execution.takes_layout = takes_layout(model)
        window_execution.doubled = energy.selected(spec)
        changes = getattr(spec.experiment, "changes", None)
        window_execution.change_times = (
            tuple(float(c.time) for c in changes) if changes is not None else None
        )
        budget = (
            spec.execution.max_trace_bytes
            if window_execution.control_table_budget is None
            else max(0, window_execution.control_table_budget)
        )
        table = (
            prepare_control_table(spec, max_bytes=budget)
            if control_values is _DEFAULT_CONTROL_VALUES
            else None
        )
        window_execution.control_table = table
        if table is not None:
            rem = max(0, budget - table.nbytes)
            entry_bytes = window_execution.width * table.row_nbytes
            window_execution.max_const_dev_controls = (
                8 if entry_bytes == 0 else min(8, rem // entry_bytes)
            )
        else:
            window_execution.max_const_dev_controls = 0
    model = window_execution.model
    device = window_execution.device
    if (
        checkpoint.layout is not window_execution.device_layout
        and checkpoint.layout is not window_execution.layout_source
    ):
        dev_layout = jax.device_put(checkpoint.layout, device)
        host_layout = type(dev_layout)(*(np.asarray(v) for v in dev_layout))
        dev_params = jax.device_put(model.parameters(spec, dev_layout), device)
        jax.block_until_ready((dev_layout, dev_params))
        window_execution.layout_source = checkpoint.layout
        window_execution.device_layout = dev_layout
        window_execution.host_layout = host_layout
        window_execution.device_parameters = dev_params
    return (
        model,
        device,
        window_execution.device_layout,
        window_execution.host_layout,
        window_execution.device_parameters,
    )


def _checked_eager_rollout(state, steps, controls, parameters, active, rhs, domain):
    records = []
    # disable_jit avoids compiling a fresh lax.cond closure for each eager stage.
    with jax.disable_jit():
        for index, dt in enumerate(steps):
            control = jax.tree.map(lambda v, i=index: v[i], controls)
            state, valid = rk4_checked_step(rhs, domain, state, dt, control, parameters, active)
            if not bool(valid):
                raise NumericalError(
                    f"RK4 trial/endpoint domain failure at local step {index + 1}; no step accepted"
                )
            records.append(state)
    history = jax.tree.map(lambda *values: jnp.stack(values), *records)
    return state, history, np.ones(len(steps), dtype=bool)


@dataclass(frozen=True)
class RunResult:
    spec: SimulationSpec
    final: Checkpoint
    start_step: int
    times: np.ndarray
    history: Any  # [accepted_time, ...model-declared field axes], not fixed to one cell axis.
    observations: Any
    timings: dict[str, float]
    diagnostics: dict[str, float]
    # D283: each snapped event (declared, applied); () without one. Keyword-only, so the results
    # that extend this one keep their positional fields.
    snapped_events: tuple = field(default=(), kw_only=True)

    # Compatibility accessors for the original synthetic fixture. EMT uses
    # explicitly named regulatory coordinates through result.history instead.
    @property
    def amount(self):
        return self.history.amount

    @property
    def supplied(self):
        return self.history.supplied

    @property
    def degraded(self):
        return self.history.degraded

    @property
    def max_balance_error(self):
        return self.diagnostics["max_balance_error_fmol"]

    def checkpoint_at(self, time: float) -> Checkpoint:
        matches = np.flatnonzero(self.times == time)
        if not len(matches):
            raise ConfigError("Checkpoints require an exact accepted time; see accepted_times")
        index = int(matches[0])
        state = type(self.history)(*(np.array(values[index], copy=True) for values in self.history))
        record = self.final.energy_check  # The step-doubled check's record at that row, if any.
        if record is not None and record.rows is not None:
            record = record.rows.record_at(index)
        return Checkpoint(
            jax.device_put(state, execution_device(self.spec.execution.backend)),
            self.final.layout,
            float(time),
            self.start_step + index,
            event_index(self.spec, time),
            record,
        )


@dataclass(frozen=True)
class CheckedRunResult(RunResult):
    """A window whose rows the device checked (WindowPolicy row_checks="device").

    row_checks is the window's core.row_checks.Outcome: whether the device or the host's
    check_values decided it, why it was handed back, and the device's ratios to the bounds.
    Its diagnostics are the device's maxima when the device decided (reported, not judged).
    """

    row_checks: Any


def run(spec: SimulationSpec, checkpoint: Checkpoint | None = None) -> RunResult:
    blas_threads.require_pinned("run")  # D190: refused unless every BLAS is at 1 thread.
    started = perf_counter()
    spec = parse_spec(spec.to_dict())  # Also validates specs constructed through the Python API.
    # D283: the run steps on the applied copy (each snapped event at its point); the result keeps
    # the declared definition, with the snaps. Without a snap, spec is unchanged.
    declared, (spec, snapped) = spec, applied_definition(spec)
    if spec.projective is not None:  # Opt-in coarse mode; absent, nothing below changes.
        from cells.execution.projective import run_projective

        result = run_projective(spec, checkpoint, started=started)
    else:
        grid = timeline(spec, energy_check=True)
        created = initialise(spec) if checkpoint is None else None
        checkpoint = created if checkpoint is None else checkpoint
        checkpoint = with_energy_record(spec, checkpoint, initial=created)  # Unchanged without X2.
        validate_checkpoint(spec, checkpoint, grid, initial=created, energy_check=True)
        times = grid[checkpoint.step_index :]
        requested = [t for t in spec.experiment.observation_times if t >= checkpoint.time]
        result = _run_segment(spec, checkpoint, times, requested, started=started)
    if snapped and isinstance(result, RunResult):
        result = replace(result, spec=declared, snapped_events=snapped)
    return result


def _compiled(record, seconds):
    record.end("compile", seconds=seconds)
    return seconds


def _run_segment(spec, checkpoint, times, requested, *, started=None, window_execution=None):
    """Shared numerical/observer path; callers validate the grid and checkpoint.

    A segment only partitions accepted storage. It must never insert solver steps. Its
    phases write start, completion and failure records (core.phases.Recorder).
    """
    with phases.Recorder() as record:
        return _segment(
            spec,
            checkpoint,
            times,
            requested,
            record,
            started=started,
            window_execution=window_execution,
        )


def _segment(spec, checkpoint, times, requested, record, *, started=None, window_execution=None):
    # A windowed run's later windows (its executable already compiled) report at DEBUG.
    later = window_execution is not None and window_execution.compiled is not None
    record.start("preparation", debug=later, steps=len(times) - 1)
    _refuse_projective(spec)
    started = perf_counter() if started is None else started
    enabled = None
    host_layout = None
    takes_steps_flag = None
    takes_layout_flag = None
    change_times = None
    if window_execution is not None:
        if window_execution.spec is not spec or (
            len(times) > 1
            and (not spec.execution.jit or type(window_execution.width) is not int)
        ):
            raise ConfigError("Prepared window execution differs from its definition or width")
        model, device, layout, host_layout, parameters = _bind_window_execution(
            window_execution, spec, checkpoint
        )
        takes_steps_flag = window_execution.takes_steps
        takes_layout_flag = window_execution.takes_layout
        change_times = window_execution.change_times
        doubled = window_execution.doubled
        step_fn = window_execution.step_fn
        step_values = np.diff(times) if step_fn is None else step_fn(spec, times)
        if len(times) > 1 and window_execution.width < len(step_values):
            raise ConfigError("Prepared window execution differs from its definition or width")
        state_resident = checkpoint.state is window_execution.last_device_state
        state = checkpoint.state if state_resident else jax.device_put(checkpoint.state, device)
        if len(times) > 1:
            real_steps = len(step_values)
            width = window_execution.width
            padding = width - real_steps
            enabled = window_execution.enabled_by_steps.get(real_steps)
            if enabled is None:
                enabled = jax.device_put(np.arange(width) < real_steps, device)
                jax.block_until_ready(enabled)
                if len(window_execution.enabled_by_steps) >= 16:
                    del window_execution.enabled_by_steps[
                        next(iter(window_execution.enabled_by_steps))
                    ]
                window_execution.enabled_by_steps[real_steps] = enabled
            if padding:
                padded_steps = np.zeros(width, dtype=step_values.dtype)
                padded_steps[:real_steps] = step_values
            else:
                padded_steps = step_values
            table = (
                window_execution.control_table
                if control_values is _DEFAULT_CONTROL_VALUES
                else None
            )
            step_times = times[:-1]
            controls = None
            controls_resident = False
            if table is not None:
                regime = table.single_regime_index(step_times)
                if regime is not None:
                    cache_key = (regime, real_steps)
                    cached_ctrl = window_execution.const_dev_controls.get(cache_key)
                    if cached_ctrl is not None:
                        controls = cached_ctrl
                        controls_resident = True
                    else:
                        host_ctrl = table.constant_padded(regime, real_steps, width)
                        steps, controls = jax.device_put((padded_steps, host_ctrl), device)
                        if window_execution.max_const_dev_controls > 0:
                            if (
                                len(window_execution.const_dev_controls)
                                >= window_execution.max_const_dev_controls
                            ):
                                del window_execution.const_dev_controls[
                                    next(iter(window_execution.const_dev_controls))
                                ]
                            window_execution.const_dev_controls[cache_key] = controls
                else:
                    host_ctrl = table.slice_padded(step_times, width)
                    if host_ctrl is not None:
                        steps, controls = jax.device_put((padded_steps, host_ctrl), device)
            if controls is None:
                host_ctrl = control_values(spec, step_times)
                if padding:
                    host_ctrl = jax.tree.map(lambda v: _pad_host_array(v, width), host_ctrl)
                steps, controls = jax.device_put((padded_steps, host_ctrl), device)
            elif controls_resident:
                steps = jax.device_put(padded_steps, device)
            if controls_resident:
                jax.block_until_ready(steps if state_resident else (state, steps))
            else:
                jax.block_until_ready(
                    (steps, controls) if state_resident else (state, steps, controls)
                )
        else:
            if not state_resident:
                jax.block_until_ready(state)
            steps = None
            controls = None
    else:
        model = get_model(spec.model)
        controls = control_values(spec, times[:-1])
        device = execution_device(spec.execution.backend)
        state = jax.device_put(checkpoint.state, device)
        layout = jax.device_put(checkpoint.layout, device)
        step_values = integration_steps(spec, times)
        steps, controls, parameters = jax.device_put(
            (step_values, controls, model.parameters(spec, layout)), device
        )
        jax.block_until_ready((state, steps, controls, parameters))
        doubled = energy.selected(spec)
    prepared = perf_counter()
    record.end("preparation", debug=later, steps=len(times) - 1, seconds=prepared - started)
    compile_seconds = 0.0
    window_history = None  # The window rollout's full-width device history (row checks).
    history_steps = None  # Slice length on host view when a padded window has real_steps < width.
    # The step-doubled energy check (execution/energy_check.py): the model's checked step taken
    # whole and as two half steps, its per-step values beside the history. Without it every
    # rollout below is today's.
    energy_values = None
    if len(times) > 1:
        if window_execution is not None:
            args = (state, steps, controls, parameters, layout.active, enabled)
            if window_execution.compiled is None:
                record.start("compile")
                if doubled:
                    window_execution.compiled = energy.compiled_window_rollout.lower(
                        *args, energy.doubled_step(model, spec, layout)
                    ).compile()
                else:
                    window_execution.compiled = _compiled_window_rollout.lower(
                        *args,
                        getattr(model, "rhs", None),
                        getattr(model, "domain_valid", None),
                        getattr(model, "checked_step", None),
                    ).compile()
                compile_seconds = _compiled(record, perf_counter() - prepared)
            record.start("execute", debug=later, steps=len(times) - 1)
            execute_started = perf_counter()
            outputs = window_execution.compiled(*args)
            final_state, history, valid = outputs[:3]
            window_history = history
            real_steps = len(times) - 1
            if real_steps < window_execution.width:
                history_steps = real_steps
            if doubled:
                energy_values = tuple(
                    np.asarray(v)
                    if real_steps == window_execution.width
                    else np.asarray(v)[:real_steps]
                    for v in outputs[3]
                )
            valid_host = np.asarray(valid)
            failed = np.flatnonzero(
                ~(valid_host if real_steps == window_execution.width else valid_host[:real_steps])
            )
            if len(failed):
                index = int(failed[0])
                label = spec.execution.solver if hasattr(model, "checked_step") else "RK4"
                raise NumericalError(
                    f"{label} trial/endpoint domain failure on "
                    f"[{times[index]}, {times[index + 1]}]; no invalid step accepted or repaired"
                )
        elif hasattr(model, "checked_step"):
            args = (state, steps, controls, parameters, layout.active)
            step = energy.doubled_step(model, spec, layout) if doubled else None
            if spec.execution.jit:
                record.start("compile")
                if doubled:
                    compiled = energy.compiled_discrete_rollout.lower(*args, step).compile()
                else:
                    compiled = _compiled_discrete_rollout.lower(*args, model.checked_step).compile()
                compile_seconds = _compiled(record, perf_counter() - prepared)
                record.start("execute", debug=later, steps=len(times) - 1)
                execute_started = perf_counter()
                outputs = compiled(*args)
            else:
                record.start("execute", debug=later, steps=len(times) - 1)
                execute_started = perf_counter()
                with jax.disable_jit():
                    if doubled:
                        outputs = energy.eager_discrete_rollout(*args, step)
                    else:
                        outputs = _discrete_rollout(*args, model.checked_step)
            final_state, history, valid = outputs[:3]
            if doubled:
                energy_values = tuple(np.asarray(v) for v in outputs[3])
            failed = np.flatnonzero(~np.asarray(valid))
            if len(failed):
                index = int(failed[0])
                raise NumericalError(
                    f"{spec.execution.solver} domain failure on "
                    f"[{times[index]}, {times[index + 1]}]; no invalid step accepted"
                )
        elif hasattr(model, "domain_valid"):
            args = (state, steps, controls, parameters, layout.active)
            if spec.execution.jit:
                record.start("compile")
                compiled = _compiled_checked_rollout.lower(
                    *args, model.rhs, model.domain_valid
                ).compile()
                compile_seconds = _compiled(record, perf_counter() - prepared)
                record.start("execute", debug=later, steps=len(times) - 1)
                execute_started = perf_counter()
                final_state, history, valid = compiled(*args)
            else:
                record.start("execute", debug=later, steps=len(times) - 1)
                execute_started = perf_counter()
                final_state, history, valid = _checked_eager_rollout(
                    *args, model.rhs, model.domain_valid
                )
            failed = np.flatnonzero(~np.asarray(valid))
            if len(failed):
                index = int(failed[0])
                raise NumericalError(
                    f"RK4 trial/endpoint domain failure on [{times[index]}, {times[index + 1]}]; "
                    "no invalid state accepted or repaired"
                )
        elif spec.execution.jit:
            record.start("compile")
            compiled = _compiled_rollout.lower(
                state, steps, controls, parameters, layout.active, model.rhs
            ).compile()
            compile_seconds = _compiled(record, perf_counter() - prepared)
            record.start("execute", debug=later, steps=len(times) - 1)
            execute_started = perf_counter()
            final_state, history = compiled(state, steps, controls, parameters, layout.active)
        else:
            record.start("execute", debug=later, steps=len(times) - 1)
            execute_started = perf_counter()
            final_state, history = _eager_rollout(
                state, steps, controls, parameters, layout.active, model.rhs
            )
        jax.block_until_ready((final_state, history))
        if window_execution is not None:
            window_execution.last_device_state = final_state
        execute_seconds = perf_counter() - execute_started
        record.end("execute", debug=later, steps=len(times) - 1, seconds=execute_seconds)
        launched = None
        if window_history is not None and window_execution.row_checks is not None:
            checks = window_execution.row_checks
            if checks.executable is None:
                record.start("compile", program="row_checks")
                seconds = checks.compile(state, window_history, parameters)
                record.end("compile", seconds=seconds, program="row_checks")
                compile_seconds += seconds
            launch_started = perf_counter()
            pending = checks.launch(
                state, window_history, len(times) - 1, checkpoint.step_index, parameters
            )
            launched = (checks, pending, launch_started)
        defer_history = (
            launched is not None
            and not doubled
            and window_execution is not None
            and window_execution.defer_host_history
        )
        transfer_started = perf_counter()
        if defer_history:
            arrays = None
            raw_history = (state, history, history_steps)
        elif history_steps is not None:
            arrays = tuple(
                np.concatenate(
                    (np.asarray(start)[None, :], np.asarray(values)[:history_steps]), axis=0
                )
                for start, values in zip(state, history, strict=True)
            )
            raw_history = None
        else:
            arrays = tuple(
                np.concatenate((np.asarray(start)[None, :], np.asarray(values)), axis=0)
                for start, values in zip(state, history, strict=True)
            )
            raw_history = None
    else:
        launched = None
        raw_history = None
        transfer_started = perf_counter()
        final_state = state
        arrays = tuple(np.array(v, copy=True)[None, :] for v in state)
        execute_seconds = 0.0
    analysis_started = perf_counter()
    if launched is None:
        accepted_history, observations, final, diagnostics = _analyse_segment(
            spec,
            checkpoint,
            times,
            arrays,
            final_state,
            layout,
            requested,
            model=model,
            host_layout=host_layout,
            takes_steps_flag=takes_steps_flag,
            takes_layout_flag=takes_layout_flag,
            change_times=change_times,
        )
    else:
        (accepted_history, observations, final, diagnostics), checked = _analyse_checked_segment(
            spec,
            checkpoint,
            times,
            arrays,
            final_state,
            layout,
            requested,
            launched,
            model=model,
            host_layout=host_layout,
            takes_steps_flag=takes_steps_flag,
            takes_layout_flag=takes_layout_flag,
            change_times=change_times,
            raw_history=raw_history,
        )
    if energy.selected(spec):  # After the model's checks; the analysis calls stay today's.
        final, diagnostics = _energy_segment(
            spec, model, checkpoint, times, energy_values, final, diagnostics, accepted_history
        )
    timings = {
        "preparation_seconds": prepared - started,
        "compile_or_cache_seconds": compile_seconds,
        "execute_seconds": execute_seconds,
        "host_transfer_and_assembly_seconds": analysis_started - transfer_started,
        "analysis_seconds": perf_counter() - analysis_started,
        "total_run_seconds": perf_counter() - started,
    }
    values = (
        spec,
        final,
        checkpoint.step_index,
        times,
        accepted_history,
        observations,
        timings,
        diagnostics,
    )
    if launched is None:
        return RunResult(*values)
    outcome, device_seconds, host_seconds = checked
    # From launch to the summary (overlapping the transfer), and a handed-back window's host
    # check (within analysis); phase_totals lists both under "other", counted once.
    timings["device_row_check_seconds"] = device_seconds
    timings["host_row_check_seconds"] = host_seconds
    return CheckedRunResult(*values, outcome)


def takes_steps(model):
    """Whether check_values takes each row's accepted-step index (steps=...).

    Such checks scale their rounding allowances with the steps accepted so far.
    """
    try:
        return "steps" in inspect.signature(model.check_values).parameters
    except (TypeError, ValueError):
        return False


def takes_layout(model):
    """Whether check_values accepts an already-bound host layout (layout=...)."""
    try:
        return "layout" in inspect.signature(model.check_values).parameters
    except (TypeError, ValueError):
        return False


def check_steps(model, first, rows):
    """check_values keywords for rows at consecutive global step indices from first."""
    return {"steps": first + np.arange(rows)} if takes_steps(model) else {}


def _energy_segment(spec, model, checkpoint, times, energy_values, final, diagnostics, history):
    """The step-doubled energy check of a segment's accepted steps, after the model's checks:
    (the final checkpoint with its record after them, the diagnostics with the check's), and at
    the run's end its whole-run conditions. A segment without steps carries its record over.
    history: the segment's accepted states, whose recorded excess (FR-59) X2 holds where it grows
    (energy_check.excess_mask; None for every world without one)."""
    record, extra = checkpoint.energy_check, {}
    if record.rows is not None:  # Its rows are the previous segment's.
        record = replace(record, rows=None)
    if energy_values is not None:
        rtol = energy._ledger_model(model).ENERGY_RTOL[spec.execution.solver]
        record, extra = energy.check_segment(
            spec,
            record,
            checkpoint.step_index,
            energy_values,
            energy.event_mask(spec, times, model),
            rtol=rtol,
            excess=energy.excess_mask(history),
            extra_floor=energy.rotor_solve_floor(history, checkpoint.layout),
        )
    final = replace(final, energy_check=record)
    if float(times[-1]) >= float(spec.experiment.end_time):
        # The whole-run conditions, at the run's end; a stop's clause at the last row (M1's form).
        energy.decide(
            record, pair=lambda: energy.end_pair(model, spec, final), step=final.step_index
        )
    return final, {**diagnostics, **extra}


def _materialize_host_arrays(raw_history):
    state, history, history_steps = raw_history
    if history_steps is not None:
        return tuple(
            np.concatenate((np.asarray(start)[None, :], np.asarray(values)[:history_steps]), axis=0)
            for start, values in zip(state, history, strict=True)
        )
    return tuple(
        np.concatenate((np.asarray(start)[None, :], np.asarray(values)), axis=0)
        for start, values in zip(state, history, strict=True)
    )


def _check_keywords(model, first, rows, host_layout, takes_steps_flag, takes_layout_flag):
    use_steps = takes_steps(model) if takes_steps_flag is None else takes_steps_flag
    use_layout = takes_layout(model) if takes_layout_flag is None else takes_layout_flag
    kw = {"steps": first + np.arange(rows)} if use_steps else {}
    if use_layout and host_layout is not None:
        kw["layout"] = host_layout
    return kw


def _analyse_segment(
    spec,
    checkpoint,
    times,
    arrays,
    final_state,
    layout,
    requested,
    *,
    model=None,
    host_layout=None,
    takes_steps_flag=None,
    takes_layout_flag=None,
    change_times=None,
):
    """Shared ordinary model checks/observers on already computed accepted states."""
    model = get_model(spec.model) if model is None else model
    accepted_history = model.STATE_TYPE(*arrays)
    if host_layout is None and (
        takes_layout(model) if takes_layout_flag is None else takes_layout_flag
    ):
        host_layout = type(layout)(*(np.asarray(v) for v in layout))
    diagnostics = model.check_values(
        accepted_history,
        spec,
        **_check_keywords(
            model,
            checkpoint.step_index,
            len(times),
            host_layout,
            takes_steps_flag,
            takes_layout_flag,
        ),
    )
    return _accept_segment(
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
        change_times=change_times,
    ) + (diagnostics,)


def _analyse_checked_segment(
    spec,
    checkpoint,
    times,
    arrays,
    final_state,
    layout,
    requested,
    launched,
    *,
    model=None,
    host_layout=None,
    takes_steps_flag=None,
    takes_layout_flag=None,
    change_times=None,
    raw_history=None,
):
    """_analyse_segment for a window whose rows the device checked (execution/row_checks.py).

    launched: (DeviceRowChecks, the launched summary, its launch time). A window the device
    hands back is decided by today's check_values, which raises today's exception class and
    message; a clean one takes the device's maxima as its diagnostics. Returns
    _analyse_segment's values and (outcome, device seconds from launch, host check seconds).
    """
    checks, pending, launched_at = launched
    summary, outcome = checks.outcome(pending)
    device_seconds = perf_counter() - launched_at
    model = get_model(spec.model) if model is None else model
    host_seconds = 0.0
    if outcome.decided_by == "host":
        if arrays is None:
            arrays = _materialize_host_arrays(raw_history)
        accepted_history = model.STATE_TYPE(*arrays)
        if host_layout is None and (
            takes_layout(model) if takes_layout_flag is None else takes_layout_flag
        ):
            host_layout = type(layout)(*(np.asarray(v) for v in layout))
        began = perf_counter()
        diagnostics = model.check_values(
            accepted_history,
            spec,
            **_check_keywords(
                model,
                checkpoint.step_index,
                len(times),
                host_layout,
                takes_steps_flag,
                takes_layout_flag,
            ),
        )
        host_seconds = perf_counter() - began
        accepted = _accept_segment(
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
            change_times=change_times,
        )
        return accepted + (diagnostics,), (outcome, device_seconds, host_seconds)

    diagnostics = checks.diagnostics(summary)
    if arrays is None:
        # Profile #9: clean device-decided run_windowed (no sink, recording != "full", exact-grid
        # unpatched observer) materializes only the requested observation rows (or 1-row template).
        state, history, _ = raw_history
        obs_layout = layout if host_layout is None else host_layout
        if len(requested) == 0:
            obs_times = times[:1]
            obs_arrays = tuple(np.asarray(start)[None, :] for start in state)
            obs_history = model.STATE_TYPE(*obs_arrays)
            observations = model.observe_history(
                obs_times, obs_history, obs_layout, requested, spec
            )
            for values in (times, *obs_arrays):
                values.setflags(write=False)
            final = Checkpoint(
                final_state,
                layout,
                float(times[-1]),
                checkpoint.step_index + len(times) - 1,
                event_index(spec, float(times[-1]), change_times=change_times),
            )
            return (obs_history, observations, final, diagnostics), (
                outcome,
                device_seconds,
                host_seconds,
            )
        matched = []
        all_found = True
        for t in requested:
            pos = int(np.searchsorted(times, t))
            if pos < len(times) and times[pos] == t:
                matched.append(pos)
            else:
                all_found = False
                break
        if all_found:
            uniq_idx = sorted(set(matched))
            obs_times = times[uniq_idx]
            if spec.execution.backend == "cpu":
                host_hist = tuple(np.asarray(h) for h in history)
                obs_arrays = tuple(
                    np.stack(
                        [np.asarray(s) if i == 0 else hh[i - 1] for i in uniq_idx], axis=0
                    )
                    for s, hh in zip(state, host_hist, strict=True)
                )
            else:
                obs_arrays = tuple(
                    np.stack(
                        [np.asarray(s) if i == 0 else np.asarray(h[i - 1]) for i in uniq_idx],
                        axis=0,
                    )
                    for s, h in zip(state, history, strict=True)
                )
            obs_history = model.STATE_TYPE(*obs_arrays)
            observations = model.observe_history(
                obs_times, obs_history, obs_layout, requested, spec
            )
            for values in (times, *obs_arrays):
                values.setflags(write=False)
            final = Checkpoint(
                final_state,
                layout,
                float(times[-1]),
                checkpoint.step_index + len(times) - 1,
                event_index(spec, float(times[-1]), change_times=change_times),
            )
            return (obs_history, observations, final, diagnostics), (
                outcome,
                device_seconds,
                host_seconds,
            )
        arrays = _materialize_host_arrays(raw_history)
    accepted_history = model.STATE_TYPE(*arrays)
    accepted = _accept_segment(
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
        change_times=change_times,
    )
    return accepted + (diagnostics,), (outcome, device_seconds, host_seconds)


def _accept_segment(
    model,
    spec,
    checkpoint,
    times,
    arrays,
    accepted_history,
    final_state,
    layout,
    requested,
    *,
    host_layout=None,
    change_times=None,
):
    """(history, observations, final checkpoint) of a segment whose rows passed their checks."""
    observations = model.observe_history(
        times, accepted_history, layout if host_layout is None else host_layout, requested, spec
    )
    for values in (times, *arrays):
        values.setflags(write=False)
    final = Checkpoint(
        final_state,
        layout,
        float(times[-1]),
        checkpoint.step_index + len(times) - 1,
        event_index(spec, float(times[-1]), change_times=change_times),
    )
    return accepted_history, observations, final
