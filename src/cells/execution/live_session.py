"""Live / event-time public motor control and stateful segment continuation (FR-87).

See docs/LIVE_MOTOR_CONTROL_DESIGN.md. Provides `LiveMotorSession`, `LiveRotorControlSnapshot`,
and `LiveSegmentResult` for online, closed-loop, or event-driven control of `cells.kind.transporter@1`
rotors on `cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1` (CPU FP64):

- Compiles the fixed-width masked rollout (`runner._compiled_window_rollout`) and optional
  `row_checks.DeviceRowChecks` executable **once** (`compile_count == 1`), executing arbitrary
  sequences of on-grid and off-grid live switches with zero JAX re-tracing or XLA recompilation.
- Uses the exact zero-anchored event-split lattice matching `cells.execution.grid.EventGrid` and
  D283 same-instant / near-miss rules so online trajectories agree bit-for-bit with offline FR-85
  replay (`export_replay_spec()`).
- Validates every live control update atomically (strong exception guarantee) through the single
  source of truth in `cells.kinds.transporter` (`validate_live_spd_matrix`,
  `assemble_coupled_resistance_step`, and `control_domain`).
- Persists and restores complete checkpoints through untouched `cells.records.io.write_snapshot`
  and `load_snapshot` (`cells_complete_numerical_checkpoint`, schema v1).
"""

from __future__ import annotations

import copy
import math
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Any, Literal

import jax
import numpy as np

from cells.definitions import pump_composite_spec as composite_spec
from cells.definitions import surface_pump_v3_spec as pump_v3_spec
from cells.definitions.specs import ConfigError, SimulationSpec, parse_spec
from cells.execution import blas_threads, row_checks, runner, schedule, windows
from cells.execution import energy_check as energy
from cells.execution import grid as event_grid
from cells.execution.devices import execution_device
from cells.execution.errors import NumericalError
from cells.execution.resources import fixed_bytes, row_bytes
from cells.execution.state import Checkpoint, initialise
from cells.execution.windows import DEFAULT_POLICY, WindowPolicy
from cells.kinds import transporter
from cells.laws.mechanics import overdamped_rotor as rotor_law
from cells.numerics import clock_instants, surface_imex
from cells.records import io as records_io
from cells.registry.models import get_model

SUPPORTED_MODELS = frozenset((pump_v3_spec.MODEL_ID, composite_spec.MODEL_ID))
_FIXED_DT_ALWAYS = frozenset(("cells.operator.continuum_field_exchange@1",))
_LIQUID_ROUTING_ID = "cells.operator.liquid_routing@1"


@dataclass(frozen=True)
class LiveRotorControlSnapshot:
    """Immutable record of staged physical rotor controls effective from `time` onward."""

    time: float
    directions: Mapping[str, int]
    coupling_resistance: Mapping[str, tuple[tuple[float, ...], ...]]
    coupling_per: Mapping[str, str]
    drag: Mapping[str, float]
    drag_per: Mapping[str, str]
    torque: Mapping[str, float]
    locked: Mapping[str, int]
    is_control_change: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": float(self.time),
            "directions": {k: int(v) for k, v in self.directions.items()},
            "coupling_resistance": {
                k: [list(row) for row in mat] for k, mat in self.coupling_resistance.items()
            },
            "coupling_per": dict(self.coupling_per),
            "drag": {k: float(v) for k, v in self.drag.items()},
            "drag_per": dict(self.drag_per),
            "torque": {k: float(v) for k, v in self.torque.items()},
            "locked": {k: int(v) for k, v in self.locked.items()},
            "is_control_change": bool(self.is_control_change),
        }


@dataclass(frozen=True)
class LiveSegmentResult:
    """Checked result of one `LiveMotorSession.advance_to` / `advance_by` call."""

    start_time: float
    end_time: float
    start_step: int
    end_step: int
    executed_steps: int
    times: np.ndarray
    checkpoint: Checkpoint
    controls: LiveRotorControlSnapshot
    observations: Any
    diagnostics: dict[str, float]
    timings: dict[str, float]
    snapped_events: tuple[tuple[float, float], ...] = ()
    row_checks: dict[str, Any] | None = None


def _strict_int(value: Any, where: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ConfigError(f"live_session_invalid_control: {where} must be a strict integer")
    if type(value) is int:
        return value
    if isinstance(value, np.integer):
        return int(value)
    raise ConfigError(f"live_session_invalid_control: {where} must be a strict integer, got {value!r}")


def _finite_real(value: Any, where: str, prefix: str = "live_session_invalid_control") -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ConfigError(f"{prefix}: {where} must be a finite real number")
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            out = float(value)
        except OverflowError as exc:
            raise ConfigError(f"{prefix}: {where} exceeds float64 range") from exc
        if math.isfinite(out):
            return out
    raise ConfigError(f"{prefix}: {where} must be a finite real number, got {value!r}")


def _positive_real(value: Any, where: str, prefix: str = "live_session_invalid_control") -> float:
    out = _finite_real(value, where, prefix=prefix)
    if out <= 0.0:
        raise ConfigError(f"{prefix}: {where} must be strictly positive, got {value!r}")
    return out


def _capability_flag(value: Any, name: str) -> bool | Literal["auto"]:
    if value == "auto" or type(value) is bool:
        return value
    raise ConfigError(
        f"live_session_invalid_control: {name} must be 'auto', True, or False (got {value!r})"
    )


def _extract_rotor_declaration(spec: SimulationSpec) -> transporter.RotorDeclaration:
    model_id = getattr(spec.model, "id", None)
    if isinstance(spec.model, composite_spec.CompositeModel):
        model_id = composite_spec.MODEL_ID
    elif isinstance(spec.model, pump_v3_spec.SurfacePumpChannelModel):
        model_id = pump_v3_spec.MODEL_ID
    if model_id not in SUPPORTED_MODELS:
        raise ConfigError(
            "live_session_unsupported_model: LiveMotorSession supports only "
            f"{pump_v3_spec.MODEL_ID} and {composite_spec.MODEL_ID} (got {model_id!r})"
        )
    kinds = dict(getattr(spec.model, "kinds", ()))
    declaration = kinds.get(transporter.KIND_ID)
    if not isinstance(declaration, transporter.RotorDeclaration) or not declaration.rotors:
        raise ConfigError(
            "live_session_no_rotors: LiveMotorSession requires a declared "
            f"{transporter.KIND_ID} RotorDeclaration with at least one rotor"
        )
    return declaration


def _rotor_schedule_series_names(declaration: transporter.RotorDeclaration) -> set[str]:
    names: set[str] = set()
    for r in declaration.rotors:
        names.add(transporter.torque_series(r.id))
        names.add(transporter.lock_series(r.id))
        names.add(transporter.direction_series(r.id))
        names.add(transporter.drag_series(r.id))
    for c in declaration.couplings:
        g = len(c.rotors)
        for i in range(g):
            for j in range(i, g):
                names.add(transporter.resistance_series(c.id, i, j))
    return names


def _check_no_future_rotor_schedules(
    spec: SimulationSpec, declaration: transporter.RotorDeclaration, start_time: float
) -> None:
    kind_sched = dict(getattr(spec.experiment, "kinds", ())).get(transporter.KIND_ID)
    if kind_sched is None:
        return
    rotor_names = _rotor_schedule_series_names(declaration)
    for series_id, points in kind_sched.series:
        if series_id not in rotor_names:
            continue
        for t, _ in points:
            if t > start_time and not clock_instants.same_instant(t, start_time):
                raise ConfigError(
                    f"live_session_future_rotor_schedule: input spec declares offline rotor "
                    f"schedule {series_id!r} at t={t!r} s > start_time={start_time!r} s; omit "
                    "future offline rotor schedules when driving a LiveMotorSession"
                )


def _fixed_dt_operators(spec: SimulationSpec) -> tuple[str, ...]:
    if not isinstance(spec.model, composite_spec.CompositeModel):
        return ()
    found: list[str] = []
    for op, _, sched_data in composite_spec.entries(spec):
        if op.LAW_ID in _FIXED_DT_ALWAYS:
            found.append(op.LAW_ID)
        elif op.LAW_ID == _LIQUID_ROUTING_ID:
            if bool(getattr(sched_data, "events", ())) or bool(getattr(sched_data, "flows", ())):
                found.append(op.LAW_ID)
    return tuple(found)


def _normalize_spec_capabilities(
    spec: SimulationSpec,
    declaration: transporter.RotorDeclaration,
    *,
    enable_direction: bool,
    enable_resistance: bool,
    enable_drag: bool,
    live_drag_ids: frozenset[str],
) -> SimulationSpec:
    """Seed trivial t=0.0 FR-85 entries on a copy of `spec` so `ScheduledRotorEntry` exposes the
    enabled dynamic control leaves with zero changes to offline models or traced kernels."""
    need_dir = enable_direction and not declaration.scheduled_direction
    need_res = enable_resistance and not declaration.scheduled_resistance
    need_drag = enable_drag and not declaration.scheduled_drag
    if not (need_dir or need_res or need_drag):
        return spec

    raw = copy.deepcopy(spec.to_dict())
    exp = raw["experiment"]

    if need_dir or need_drag:
        existing_rc = exp.get(transporter.ROTOR_SCHEDULE_KEY, [])
        by_rotor = {entry["rotor_id"]: copy.deepcopy(entry) for entry in existing_rc}
        if need_dir:
            for r in declaration.rotors:
                if not r.turned:
                    continue
                entry = by_rotor.setdefault(r.id, {"rotor_id": r.id})
                if "direction" not in entry:
                    entry["direction"] = [{"time": 0.0, transporter.DIRECTION_VALUE: 1}]
        if need_drag:
            for r in declaration.rotors:
                if r.id not in live_drag_ids:
                    continue
                entry = by_rotor.setdefault(r.id, {"rotor_id": r.id})
                if "drag" not in entry:
                    entry["drag"] = [{"time": 0.0, transporter.DRAG_VALUE: float(r.drag_value)}]
        exp[transporter.ROTOR_SCHEDULE_KEY] = [
            by_rotor[r.id] for r in declaration.rotors if r.id in by_rotor
        ]

    if need_res:
        existing_rcc = exp.get(transporter.ROTOR_COUPLING_SCHEDULE_KEY, [])
        by_coupling = {entry["coupling_id"]: copy.deepcopy(entry) for entry in existing_rcc}
        for c in declaration.couplings:
            if c.id not in by_coupling:
                by_coupling[c.id] = {
                    "coupling_id": c.id,
                    "per": c.resistance_per,
                    "resistance": [
                        {
                            "time": 0.0,
                            "matrix": [list(row) for row in c.resistance_value],
                        }
                    ],
                }
        exp[transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
            by_coupling[c.id] for c in declaration.couplings if c.id in by_coupling
        ]

    return parse_spec(raw)


def _snapshot_values_equal(a: LiveRotorControlSnapshot, b: LiveRotorControlSnapshot) -> bool:
    return (
        dict(a.directions) == dict(b.directions)
        and dict(a.coupling_resistance) == dict(b.coupling_resistance)
        and dict(a.drag) == dict(b.drag)
        and dict(a.torque) == dict(b.torque)
        and dict(a.locked) == dict(b.locked)
    )


def _reconstruct_history_from_spec(
    spec: SimulationSpec,
    declaration: transporter.RotorDeclaration,
    coupled_ids: frozenset[str],
    up_to_time: float,
) -> list[LiveRotorControlSnapshot]:
    """Reconstruct canonical `LiveRotorControlSnapshot` history up to `up_to_time` from `spec`."""
    kind_sched = dict(getattr(spec.experiment, "kinds", ())).get(transporter.KIND_ID)
    sched_names = set() if kind_sched is None else set(kind_sched.names)
    rotor_names = _rotor_schedule_series_names(declaration)

    times_set = {0.0}
    if kind_sched is not None:
        for sid, pts in kind_sched.series:
            if sid not in rotor_names:
                continue
            for t, _ in pts:
                if t <= up_to_time or clock_instants.same_instant(t, up_to_time):
                    times_set.add(float(t))
    times_sorted = sorted(times_set)

    coupling_per = MappingProxyType({c.id: c.resistance_per for c in declaration.couplings})
    uncoupled = tuple(r for r in declaration.rotors if r.id not in coupled_ids)
    drag_per = MappingProxyType({r.id: r.drag_per for r in uncoupled})

    def eval_series(name: str, t_val: float, default: float) -> float:
        if name in sched_names:
            return float(kind_sched.values(name, [t_val])[0])
        return float(default)

    history: list[LiveRotorControlSnapshot] = []
    for idx_t, t_val in enumerate(times_sorted):
        dirs = MappingProxyType(
            {
                r.id: int(round(eval_series(transporter.direction_series(r.id), t_val, 1.0)))
                for r in declaration.rotors
            }
        )
        drags = MappingProxyType(
            {
                r.id: float(eval_series(transporter.drag_series(r.id), t_val, r.drag_value))
                for r in uncoupled
            }
        )
        torques = MappingProxyType(
            {
                r.id: float(eval_series(transporter.torque_series(r.id), t_val, 0.0))
                for r in declaration.rotors
            }
        )
        locks = MappingProxyType(
            {
                r.id: int(round(eval_series(transporter.lock_series(r.id), t_val, 0.0)))
                for r in declaration.rotors
            }
        )
        res_dict: dict[str, tuple[tuple[float, ...], ...]] = {}
        for c in declaration.couplings:
            g = len(c.rotors)
            if transporter.resistance_series(c.id, 0, 0) in sched_names:
                mat = [[0.0] * g for _ in range(g)]
                for i in range(g):
                    for j in range(i, g):
                        v = eval_series(transporter.resistance_series(c.id, i, j), t_val, 0.0)
                        mat[i][j] = v
                        mat[j][i] = v
                res_dict[c.id] = tuple(tuple(row) for row in mat)
            else:
                # Use symmetrized declared resistance value for consistency.
                _, sym_decl, _ = transporter.validate_live_spd_matrix(
                    [list(row) for row in c.resistance_value],
                    g,
                    c.resistance_per,
                    f"coupling {c.id!r}",
                )
                res_dict[c.id] = sym_decl
        res = MappingProxyType(res_dict)

        snap = LiveRotorControlSnapshot(
            time=float(t_val),
            directions=dirs,
            coupling_resistance=res,
            coupling_per=coupling_per,
            drag=drags,
            drag_per=drag_per,
            torque=torques,
            locked=locks,
            is_control_change=True,
        )
        if idx_t > 0 and _snapshot_values_equal(history[-1], snap):
            snap = replace(snap, is_control_change=False)
        history.append(snap)
    return history


class LiveMotorSession:
    """Compile-once stateful session for online / event-driven rotor control (FR-87)."""

    def __init__(
        self,
        spec: SimulationSpec | dict[str, Any],
        *,
        policy: WindowPolicy = DEFAULT_POLICY,
        live_direction: bool | Literal["auto"] = "auto",
        live_resistance: bool | Literal["auto"] = "auto",
        live_drag: bool | Literal["auto"] = "auto",
        checkpoint: Checkpoint | None = None,
    ) -> None:
        if type(policy) is not WindowPolicy:
            raise ConfigError("Expected a WindowPolicy")
        policy = WindowPolicy(**policy.to_dict())

        req_dir = _capability_flag(live_direction, "live_direction")
        req_res = _capability_flag(live_resistance, "live_resistance")
        req_drag = _capability_flag(live_drag, "live_drag")

        validated = windows._validate_simulation_spec(spec)
        declaration = _extract_rotor_declaration(validated)

        # Execution preflight checks (fail-closed, §5.2) before touching EventGrid.
        if validated.execution.backend != "cpu":
            raise ConfigError(
                "live_session_cpu_only: LiveMotorSession supports CPU FP64 execution only in v1 "
                f"(got backend={validated.execution.backend!r})"
            )
        if getattr(validated, "projective", None) is not None:
            raise ConfigError(
                "live_session_projective_refused: LiveMotorSession does not run execution.projective"
            )
        if validated.execution.solver == "rk4":
            raise ConfigError(
                "live_session_rk4_refused: LiveMotorSession requires an IMEX solver (rk4 refused)"
            )
        if (
            energy.selected(validated)
            or validated.execution.solver in surface_imex.IMPLICIT_CONDUCTANCE_IDS
        ):
            raise ConfigError(
                "live_session_energy_check_refused: LiveMotorSession does not run "
                "execution.energy_check or N2 implicit conductances in v1; replay "
                "export_replay_spec() on runner.run or windows.run_windowed when X2 is required"
            )
        if getattr(validated, "fine_windows", None) is not None:
            raise ConfigError(
                "live_session_fine_windows_refused: LiveMotorSession does not run "
                "execution.fine_windows"
            )

        _, (validated, init_snapped) = validated, event_grid.applied_definition(validated)
        declaration = _extract_rotor_declaration(validated)

        if checkpoint is not None and type(checkpoint) is not Checkpoint:
            raise ConfigError("Expected a complete Checkpoint")
        start_time = (
            0.0
            if checkpoint is None
            else _finite_real(checkpoint.time, "checkpoint time", prefix="live_session_invalid_time")
        )
        _check_no_future_rotor_schedules(validated, declaration, start_time)

        # Resolve capability flags against the declaration.
        has_turned = any(r.turned for r in declaration.rotors)
        has_couplings = bool(declaration.couplings)
        coupled_ids = frozenset(rid for c in declaration.couplings for rid in c.rotors)
        live_drag_ids = frozenset(
            r.id for r in declaration.rotors if r.id not in coupled_ids and r.drag_value > 0.0
        )
        has_live_drag = bool(live_drag_ids)

        if req_dir == "auto":
            enable_dir = has_turned
        elif req_dir:
            if not has_turned:
                raise ConfigError(
                    "live_session_capability_unavailable: live_direction=True requires at least "
                    "one turned rotor"
                )
            enable_dir = True
        else:
            enable_dir = False

        if req_res == "auto":
            enable_res = has_couplings
        elif req_res:
            if not has_couplings:
                raise ConfigError(
                    "live_session_capability_unavailable: live_resistance=True requires at least "
                    "one declared rotor_coupling"
                )
            enable_res = True
        else:
            enable_res = False

        if req_drag == "auto":
            enable_drag = has_live_drag
        elif req_drag:
            if not has_live_drag:
                raise ConfigError(
                    "live_session_capability_unavailable: live_drag=True requires at least one "
                    "uncoupled rotor with positive initial drag"
                )
            enable_drag = True
        else:
            enable_drag = False

        base_spec = _normalize_spec_capabilities(
            validated,
            declaration,
            enable_direction=enable_dir,
            enable_resistance=enable_res,
            enable_drag=enable_drag,
            live_drag_ids=live_drag_ids,
        )
        base_declaration = _extract_rotor_declaration(base_spec)

        if policy.row_checks == "device":
            row_checks.admit(base_spec)

        base_grid = event_grid.EventGrid(base_spec)
        window_width = min(policy.window_steps, max(1, int(base_spec.execution.max_steps)))
        estimate = (
            fixed_bytes(base_spec)
            + 2 * row_bytes(base_spec, window_width, 1)
            + 2 * row_bytes(base_spec, 0, 0)
        )
        if estimate > base_spec.execution.max_trace_bytes:
            raise ConfigError("Estimated window working storage exceeds max_trace_bytes")

        # Validate complete base clock & bind step checks once.
        event_grid.checked_grid(base_spec)
        model = get_model(base_spec.model)
        step_checks = model.bind_step_checks(base_spec)

        device = execution_device(base_spec.execution.backend)
        if checkpoint is None:
            ckpt = initialise(base_spec)
        else:
            runner.validate_checkpoint(base_spec, checkpoint, base_grid)
            ckpt = Checkpoint(
                jax.device_put(checkpoint.state, device),
                jax.device_put(checkpoint.layout, device),
                float(checkpoint.time),
                int(checkpoint.step_index),
                int(checkpoint.event_index),
                checkpoint.energy_check,
            )

        host_layout = type(ckpt.layout)(*(np.asarray(v) for v in ckpt.layout))
        base_clock = np.asarray([c.time for c in base_spec.experiment.changes], dtype=np.float64)
        base_change_controls = schedule.control_values(base_spec, base_clock)
        control_type = type(base_change_controls)
        control_fields = control_type._fields

        self._base_spec: SimulationSpec = base_spec
        self._policy: WindowPolicy = policy
        self._model: Any = model
        self._is_composite: bool = isinstance(base_spec.model, composite_spec.CompositeModel)
        self._declaration: transporter.RotorDeclaration = base_declaration
        self._rotors_by_id = {r.id: r for r in base_declaration.rotors}
        self._couplings_by_id = {c.id: c for c in base_declaration.couplings}
        self._coupled_ids: frozenset[str] = coupled_ids
        self._live_drag_ids: frozenset[str] = live_drag_ids
        self._live_direction: bool = enable_dir
        self._live_resistance: bool = enable_res
        self._live_drag: bool = enable_drag
        self._fixed_dt_operators: tuple[str, ...] = _fixed_dt_operators(base_spec)

        self._device: Any = device
        self._window_width: int = window_width
        self._base_grid: event_grid.EventGrid = base_grid
        self._base_clock: np.ndarray = base_clock
        self._base_change_controls: Any = base_change_controls
        self._control_type: type = control_type
        self._control_fields: tuple[str, ...] = control_fields
        self._step_checks: Any = step_checks

        self._checkpoint: Checkpoint = ckpt
        self._host_layout: Any = host_layout
        self._parameters: Any = jax.device_put(model.parameters(base_spec, ckpt.layout), device)
        self._active: Any = ckpt.layout.active

        self._compiled_rollout: Any = None
        self._compile_count: int = 0
        self._row_checks: row_checks.DeviceRowChecks | None = (
            row_checks.DeviceRowChecks.build(base_spec, ckpt, device)
            if policy.row_checks == "device"
            else None
        )
        self._row_checks_compile_count: int = 0
        self._row_checks_report: dict[str, Any] | None = (
            row_checks.new_report() if policy.row_checks == "device" else None
        )
        self._diagnostics: dict[str, float] = {}
        self._snapped_events: list[tuple[float, float]] = list(init_snapped)
        self._closed: bool = False

        # Reconstruct live control history & stage active overlay at start_time.
        history = _reconstruct_history_from_spec(
            base_spec, base_declaration, coupled_ids, ckpt.time
        )
        self._control_history: list[LiveRotorControlSnapshot] = history
        active_snap = history[-1]
        self._current_directions: dict[str, int] = dict(active_snap.directions)
        self._current_resistance: dict[str, tuple[tuple[float, ...], ...]] = dict(
            active_snap.coupling_resistance
        )
        self._current_drag: dict[str, float] = dict(active_snap.drag)
        self._current_torque: dict[str, float] = dict(active_snap.torque)
        self._current_locked: dict[str, int] = dict(active_snap.locked)
        self._rotor_overlay: dict[str, np.ndarray] = self._assemble_rotor_overlay(
            directions=self._current_directions,
            resistance=self._current_resistance,
            drag=self._current_drag,
            torque=self._current_torque,
            locked=self._current_locked,
        )
        self._verify_control_domain(self._rotor_overlay, ckpt.time)

    # ------------------------------------------------------------------ lifecycle & properties

    def close(self) -> None:
        """Release compiled executables and mark the session closed."""
        self._compiled_rollout = None
        self._row_checks = None
        self._closed = True

    def __enter__(self) -> LiveMotorSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._closed:
            raise ConfigError("live_session_closed: LiveMotorSession has been closed")

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def spec(self) -> SimulationSpec:
        return self._base_spec

    @property
    def policy(self) -> WindowPolicy:
        return self._policy

    @property
    def checkpoint(self) -> Checkpoint:
        return self._checkpoint

    @property
    def final(self) -> Checkpoint:
        """Alias of `checkpoint` enabling `cells.execution.ledger_pairs.end_pairs(session)`."""
        return self._checkpoint

    @property
    def time(self) -> float:
        return float(self._checkpoint.time)

    @property
    def step_index(self) -> int:
        return int(self._checkpoint.step_index)

    @property
    def dt(self) -> float:
        return float(self._base_spec.execution.dt)

    @property
    def end_time(self) -> float:
        return float(self._base_spec.experiment.end_time)

    @property
    def window_width(self) -> int:
        return self._window_width

    @property
    def compile_count(self) -> int:
        return self._compile_count

    @property
    def row_checks_compile_count(self) -> int:
        return self._row_checks_compile_count

    @property
    def current_controls(self) -> LiveRotorControlSnapshot:
        return self._control_history[-1]

    @property
    def control_history(self) -> tuple[LiveRotorControlSnapshot, ...]:
        return tuple(self._control_history)

    @property
    def diagnostics(self) -> dict[str, float]:
        return dict(self._diagnostics)

    @property
    def row_checks_report(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._row_checks_report) if self._row_checks_report is not None else None

    @property
    def snapped_events(self) -> tuple[tuple[float, float], ...]:
        return tuple(self._snapped_events)

    @property
    def fixed_dt_operators(self) -> tuple[str, ...]:
        return self._fixed_dt_operators

    @property
    def rotor_ids(self) -> tuple[str, ...]:
        return tuple(r.id for r in self._declaration.rotors)

    @property
    def coupling_ids(self) -> tuple[str, ...]:
        return tuple(c.id for c in self._declaration.couplings)

    @property
    def capabilities(self) -> Mapping[str, bool]:
        return MappingProxyType(
            {
                "direction": self._live_direction,
                "resistance": self._live_resistance,
                "drag": self._live_drag,
                "torque": any(r.external_source is not None for r in self._declaration.rotors),
                "locked": True,
            }
        )

    # ------------------------------------------------------------------ control assembly helpers

    def _assemble_rotor_overlay(
        self,
        *,
        directions: Mapping[str, int],
        resistance: Mapping[str, tuple[tuple[float, ...], ...]],
        drag: Mapping[str, float],
        torque: Mapping[str, float],
        locked: Mapping[str, int],
    ) -> dict[str, np.ndarray]:
        rotors = self._declaration.rotors
        overlay: dict[str, np.ndarray] = {
            "rotor_torque_pN_nm": np.asarray([float(torque[r.id]) for r in rotors], dtype=np.float64),
            "rotor_lock": np.asarray([float(locked[r.id]) for r in rotors], dtype=np.float64),
        }
        if "rotor_direction" in self._control_fields:
            overlay["rotor_direction"] = np.asarray(
                [float(directions[r.id]) for r in rotors], dtype=np.float64
            )
        if "rotor_resistance_matrix_ctrl" in self._control_fields:
            drag_override = (
                {rid: drag[rid] for rid in self._live_drag_ids if rid in drag}
                if self._declaration.scheduled_drag
                else None
            )
            res_override = (
                {c.id: resistance[c.id] for c in self._declaration.couplings}
                if self._declaration.scheduled_resistance
                else None
            )
            r_mat, chol_t = transporter.assemble_coupled_resistance_step(
                self._declaration,
                drag_by_id=drag_override or None,
                resistance_by_id=res_override,
            )
            overlay["rotor_resistance_matrix_ctrl"] = r_mat
            overlay["rotor_resistance_chol_ctrl"] = chol_t
        elif "rotor_drag_gamma" in self._control_fields:
            gamma_vals = []
            for r in rotors:
                if r.id in drag and r.id in self._live_drag_ids:
                    v = float(drag[r.id])
                    gamma_vals.append(v / (2.0 * math.pi) if r.drag_per == "Hz" else v)
                else:
                    gamma_vals.append(float(r.gamma))
            overlay["rotor_drag_gamma"] = np.asarray(gamma_vals, dtype=np.float64)
        for arr in overlay.values():
            arr.setflags(write=False)
        return overlay

    def _build_control_row(
        self, at_time: float, *, overlay: Mapping[str, np.ndarray] | None = None
    ) -> Any:
        ov = self._rotor_overlay if overlay is None else overlay
        idx = int(np.searchsorted(self._base_clock, at_time, side="right") - 1)
        idx = max(0, min(idx, len(self._base_clock) - 1))
        fields = [
            ov[name] if name in ov else self._base_change_controls[k][idx]
            for k, name in enumerate(self._control_fields)
        ]
        return self._control_type(*fields)

    def _build_controls_batch(
        self, times: np.ndarray, *, overlay: Mapping[str, np.ndarray] | None = None
    ) -> Any:
        ov = self._rotor_overlay if overlay is None else overlay
        t_arr = np.asarray(times, dtype=np.float64)
        n = len(t_arr)
        idx = np.searchsorted(self._base_clock, t_arr, side="right") - 1
        idx = np.clip(idx, 0, len(self._base_clock) - 1)
        fields = []
        for k, name in enumerate(self._control_fields):
            if name in ov:
                arr = ov[name]
                fields.append(np.broadcast_to(arr, (n, *arr.shape)).copy())
            else:
                fields.append(np.asarray(self._base_change_controls[k])[idx])
        return self._control_type(*fields)

    def _verify_control_domain(self, overlay: Mapping[str, np.ndarray], at_time: float) -> None:
        ctrl_row = self._build_control_row(at_time, overlay=overlay)
        if self._is_composite:
            inner_ctrl = self._model.inner.inner_control(ctrl_row)
            inner_layout = self._model.inner.inner_layout(self._host_layout)
        else:
            inner_ctrl = ctrl_row
            inner_layout = self._host_layout
        with np.errstate(all="ignore"):
            ok = bool(transporter.control_domain(inner_ctrl, inner_layout, xp=np))
        if not ok:
            raise ConfigError(
                "live_session_control_domain_invalid: staged live rotor control row failed "
                "transporter.control_domain validation"
            )

    def _make_control_snapshot(
        self, at_time: float, *, is_control_change: bool
    ) -> LiveRotorControlSnapshot:
        uncoupled = tuple(r for r in self._declaration.rotors if r.id not in self._coupled_ids)
        return LiveRotorControlSnapshot(
            time=float(at_time),
            directions=MappingProxyType(
                {r.id: int(self._current_directions[r.id]) for r in self._declaration.rotors}
            ),
            coupling_resistance=MappingProxyType(
                {c.id: self._current_resistance[c.id] for c in self._declaration.couplings}
            ),
            coupling_per=MappingProxyType(
                {c.id: c.resistance_per for c in self._declaration.couplings}
            ),
            drag=MappingProxyType({r.id: float(self._current_drag[r.id]) for r in uncoupled}),
            drag_per=MappingProxyType({r.id: r.drag_per for r in uncoupled}),
            torque=MappingProxyType(
                {r.id: float(self._current_torque[r.id]) for r in self._declaration.rotors}
            ),
            locked=MappingProxyType(
                {r.id: int(self._current_locked[r.id]) for r in self._declaration.rotors}
            ),
            is_control_change=is_control_change,
        )

    # ------------------------------------------------------------------ atomic live control update

    def set_rotor_controls(
        self,
        *,
        directions: Mapping[str, int] | Sequence[int] | np.ndarray | None = None,
        coupling_resistance: Mapping[str, Any] | np.ndarray | Sequence[Sequence[float]] | None = None,
        drag: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        torque: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        locked: Mapping[str, int] | Sequence[int] | np.ndarray | None = None,
        coupling_per: Mapping[str, str] | str | None = None,
    ) -> LiveRotorControlSnapshot:
        """Atomically validate and stage updated physical rotor controls from `self.time` onward.

        Strong exception guarantee: any validation failure raises `ConfigError` without mutating
        staged controls or control history.
        """
        self._require_open()
        if (
            directions is None
            and coupling_resistance is None
            and drag is None
            and torque is None
            and locked is None
        ):
            raise ConfigError(
                "live_session_empty_control_update: supply at least one of directions, "
                "coupling_resistance, drag, torque, or locked"
            )
        if coupling_per is not None and coupling_resistance is None:
            raise ConfigError(
                "live_session_invalid_control: coupling_per may only be supplied alongside "
                "coupling_resistance"
            )

        rotors = self._declaration.rotors
        n_rotors = len(rotors)

        new_dirs = dict(self._current_directions)
        new_res = dict(self._current_resistance)
        new_drag = dict(self._current_drag)
        new_torque = dict(self._current_torque)
        new_locked = dict(self._current_locked)

        # 1. directions
        if directions is not None:
            if not self._live_direction:
                raise ConfigError(
                    "live_session_capability_not_enabled: live_direction is disabled on this session"
                )
            if isinstance(directions, Mapping):
                for rid, val in directions.items():
                    if rid not in self._rotors_by_id:
                        raise ConfigError(f"live_session_invalid_control: unknown rotor {rid!r}")
                    if not self._rotors_by_id[rid].turned:
                        raise ConfigError(
                            f"live_session_invalid_control: rotor {rid!r} is a free rotor "
                            "(no turned_by); direction applies only to turned rotors"
                        )
                    d = _strict_int(val, f"directions[{rid!r}]")
                    if d not in (-1, 1):
                        raise ConfigError(
                            f"live_session_invalid_control: directions[{rid!r}] must be strict "
                            f"integer -1 or +1, got {val!r}"
                        )
                    new_dirs[rid] = d
            elif isinstance(directions, np.ndarray):
                if directions.ndim != 1 or directions.shape != (n_rotors,):
                    raise ConfigError(
                        f"live_session_invalid_control: directions array must have shape "
                        f"({n_rotors},), got {directions.shape}"
                    )
                if directions.dtype.kind not in ("i", "u"):
                    raise ConfigError(
                        "live_session_invalid_control: directions array requires integer dtype, "
                        f"got {directions.dtype}"
                    )
                for r, val in zip(rotors, directions.tolist(), strict=True):
                    d = _strict_int(val, f"directions[{r.id!r}]")
                    if d not in (-1, 1):
                        raise ConfigError(
                            f"live_session_invalid_control: directions[{r.id!r}] must be -1 or +1, "
                            f"got {val!r}"
                        )
                    if not r.turned and d != 1:
                        raise ConfigError(
                            f"live_session_invalid_control: free rotor {r.id!r} direction must be +1"
                        )
                    new_dirs[r.id] = d
            elif isinstance(directions, Sequence) and not isinstance(
                directions, (str, bytes, bytearray)
            ):
                if len(directions) != n_rotors:
                    raise ConfigError(
                        f"live_session_invalid_control: directions sequence length {len(directions)} "
                        f"does not match rotor count {n_rotors}"
                    )
                for r, val in zip(rotors, directions, strict=True):
                    d = _strict_int(val, f"directions[{r.id!r}]")
                    if d not in (-1, 1):
                        raise ConfigError(
                            f"live_session_invalid_control: directions[{r.id!r}] must be -1 or +1, "
                            f"got {val!r}"
                        )
                    if not r.turned and d != 1:
                        raise ConfigError(
                            f"live_session_invalid_control: free rotor {r.id!r} direction must be +1"
                        )
                    new_dirs[r.id] = d
            else:
                raise ConfigError(
                    "live_session_invalid_control: directions must be a mapping or length-W "
                    "sequence of strict integers in {-1, +1}"
                )

        # 2. coupling_resistance (+ optional coupling_per)
        if coupling_resistance is not None:
            if not self._live_resistance or not self._declaration.couplings:
                raise ConfigError(
                    "live_session_capability_not_enabled: live_resistance is disabled or the world "
                    "declares no rotor_couplings"
                )
            per_map: dict[str, str] = {}
            if coupling_per is not None:
                if isinstance(coupling_per, str):
                    if len(self._declaration.couplings) != 1:
                        raise ConfigError(
                            "live_session_invalid_control: scalar string coupling_per requires "
                            f"exactly 1 coupling group (got {len(self._declaration.couplings)})"
                        )
                    per_map[self._declaration.couplings[0].id] = coupling_per
                elif isinstance(coupling_per, Mapping):
                    for cid, pv in coupling_per.items():
                        if cid not in self._couplings_by_id:
                            raise ConfigError(
                                f"live_session_invalid_control: unknown coupling {cid!r} in coupling_per"
                            )
                        if type(pv) is not str:
                            raise ConfigError(
                                f"live_session_invalid_control: coupling_per[{cid!r}] must be a string"
                            )
                        per_map[cid] = pv
                else:
                    raise ConfigError(
                        "live_session_invalid_control: coupling_per must be a string or mapping"
                    )

            if isinstance(coupling_resistance, Mapping):
                if not coupling_resistance:
                    raise ConfigError(
                        "live_session_invalid_control: coupling_resistance mapping cannot be empty"
                    )
                for cid in coupling_resistance:
                    if cid not in self._couplings_by_id:
                        raise ConfigError(
                            f"live_session_invalid_control: unknown rotor coupling {cid!r}"
                        )
                res_map = dict(coupling_resistance)
            else:
                if len(self._declaration.couplings) != 1:
                    raise ConfigError(
                        "live_session_invalid_control: bare coupling_resistance matrix is allowed "
                        f"only when exactly 1 coupling group is declared (got "
                        f"{len(self._declaration.couplings)}); pass a mapping {{coupling_id: matrix}}"
                    )
                res_map = {self._declaration.couplings[0].id: coupling_resistance}

            for cid, pv in per_map.items():
                decl_per = self._couplings_by_id[cid].resistance_per
                if pv not in rotor_law.DRAG_CONVENTIONS or pv != decl_per:
                    raise ConfigError(
                        f"live_session_invalid_control: coupling {cid!r} per={pv!r} does not match "
                        f"declared resistance.per={decl_per!r}"
                    )

            for cid, mat in res_map.items():
                c = self._couplings_by_id[cid]
                per = per_map.get(cid, c.resistance_per)
                _, sym_decl, _ = transporter.validate_live_spd_matrix(
                    mat,
                    len(c.rotors),
                    per,
                    f"live_session_invalid_control: coupling {cid!r}",
                )
                new_res[cid] = sym_decl

        # 3. drag
        if drag is not None:
            if not self._live_drag:
                raise ConfigError(
                    "live_session_capability_not_enabled: live_drag is disabled on this session"
                )
            if isinstance(drag, Mapping):
                for rid, val in drag.items():
                    if rid not in self._rotors_by_id:
                        raise ConfigError(f"live_session_invalid_control: unknown rotor {rid!r}")
                    if rid in self._coupled_ids:
                        raise ConfigError(
                            f"live_session_invalid_control: rotor {rid!r} belongs to a coupled "
                            "group; update its resistance via coupling_resistance instead of drag"
                        )
                    if rid not in self._live_drag_ids:
                        raise ConfigError(
                            f"live_session_invalid_control: rotor {rid!r} has zero initial drag and "
                            "cannot take a live scalar drag schedule"
                        )
                    new_drag[rid] = _positive_real(val, f"drag[{rid!r}]")
            elif isinstance(drag, np.ndarray):
                if self._coupled_ids:
                    raise ConfigError(
                        "live_session_invalid_control: positional drag array is refused when any "
                        "rotor is coupled; pass a mapping {rotor_id: drag} for uncoupled rotors"
                    )
                if drag.ndim != 1 or drag.shape != (n_rotors,):
                    raise ConfigError(
                        f"live_session_invalid_control: drag array must have shape ({n_rotors},), "
                        f"got {drag.shape}"
                    )
                if drag.dtype.kind not in ("f", "i", "u"):
                    raise ConfigError(
                        f"live_session_invalid_control: drag array requires real numeric dtype, "
                        f"got {drag.dtype}"
                    )
                for r, val in zip(rotors, drag.tolist(), strict=True):
                    if r.id not in self._live_drag_ids:
                        raise ConfigError(
                            f"live_session_invalid_control: rotor {r.id!r} has zero initial drag"
                        )
                    new_drag[r.id] = _positive_real(val, f"drag[{r.id!r}]")
            elif isinstance(drag, Sequence) and not isinstance(drag, (str, bytes, bytearray)):
                if self._coupled_ids:
                    raise ConfigError(
                        "live_session_invalid_control: positional drag sequence is refused when any "
                        "rotor is coupled; pass a mapping {rotor_id: drag} for uncoupled rotors"
                    )
                if len(drag) != n_rotors:
                    raise ConfigError(
                        f"live_session_invalid_control: drag sequence length {len(drag)} does not "
                        f"match rotor count {n_rotors}"
                    )
                for r, val in zip(rotors, drag, strict=True):
                    if r.id not in self._live_drag_ids:
                        raise ConfigError(
                            f"live_session_invalid_control: rotor {r.id!r} has zero initial drag"
                        )
                    new_drag[r.id] = _positive_real(val, f"drag[{r.id!r}]")
            else:
                raise ConfigError(
                    "live_session_invalid_control: drag must be a mapping or length-W sequence of "
                    "positive finite numbers"
                )

        # 4. torque
        if torque is not None:
            if isinstance(torque, Mapping):
                for rid, val in torque.items():
                    if rid not in self._rotors_by_id:
                        raise ConfigError(f"live_session_invalid_control: unknown rotor {rid!r}")
                    if self._rotors_by_id[rid].external_source is None:
                        raise ConfigError(
                            f"live_session_invalid_control: rotor {rid!r} declares no "
                            "external_source and cannot accept applied external torque"
                        )
                    new_torque[rid] = _finite_real(val, f"torque[{rid!r}]")
            elif isinstance(torque, np.ndarray):
                if any(r.external_source is None for r in rotors):
                    raise ConfigError(
                        "live_session_invalid_control: positional torque array requires every rotor "
                        "to declare external_source; pass a mapping {rotor_id: torque}"
                    )
                if torque.ndim != 1 or torque.shape != (n_rotors,):
                    raise ConfigError(
                        f"live_session_invalid_control: torque array must have shape ({n_rotors},), "
                        f"got {torque.shape}"
                    )
                if torque.dtype.kind not in ("f", "i", "u"):
                    raise ConfigError(
                        f"live_session_invalid_control: torque array requires real numeric dtype, "
                        f"got {torque.dtype}"
                    )
                for r, val in zip(rotors, torque.tolist(), strict=True):
                    new_torque[r.id] = _finite_real(val, f"torque[{r.id!r}]")
            elif isinstance(torque, Sequence) and not isinstance(torque, (str, bytes, bytearray)):
                if any(r.external_source is None for r in rotors):
                    raise ConfigError(
                        "live_session_invalid_control: positional torque sequence requires every "
                        "rotor to declare external_source; pass a mapping {rotor_id: torque}"
                    )
                if len(torque) != n_rotors:
                    raise ConfigError(
                        f"live_session_invalid_control: torque sequence length {len(torque)} does "
                        f"not match rotor count {n_rotors}"
                    )
                for r, val in zip(rotors, torque, strict=True):
                    new_torque[r.id] = _finite_real(val, f"torque[{r.id!r}]")
            else:
                raise ConfigError(
                    "live_session_invalid_control: torque must be a mapping or length-W sequence "
                    "of finite numbers"
                )

        # 5. locked
        if locked is not None:
            if isinstance(locked, Mapping):
                for rid, val in locked.items():
                    if rid not in self._rotors_by_id:
                        raise ConfigError(f"live_session_invalid_control: unknown rotor {rid!r}")
                    lk = _strict_int(val, f"locked[{rid!r}]")
                    if lk not in (0, 1):
                        raise ConfigError(
                            f"live_session_invalid_control: locked[{rid!r}] must be strict integer "
                            f"0 or 1, got {val!r}"
                        )
                    new_locked[rid] = lk
            elif isinstance(locked, np.ndarray):
                if locked.ndim != 1 or locked.shape != (n_rotors,):
                    raise ConfigError(
                        f"live_session_invalid_control: locked array must have shape ({n_rotors},), "
                        f"got {locked.shape}"
                    )
                if locked.dtype.kind not in ("i", "u"):
                    raise ConfigError(
                        "live_session_invalid_control: locked array requires integer dtype, "
                        f"got {locked.dtype}"
                    )
                for r, val in zip(rotors, locked.tolist(), strict=True):
                    lk = _strict_int(val, f"locked[{r.id!r}]")
                    if lk not in (0, 1):
                        raise ConfigError(
                            f"live_session_invalid_control: locked[{r.id!r}] must be 0 or 1, "
                            f"got {val!r}"
                        )
                    new_locked[r.id] = lk
            elif isinstance(locked, Sequence) and not isinstance(locked, (str, bytes, bytearray)):
                if len(locked) != n_rotors:
                    raise ConfigError(
                        f"live_session_invalid_control: locked sequence length {len(locked)} does "
                        f"not match rotor count {n_rotors}"
                    )
                for r, val in zip(rotors, locked, strict=True):
                    lk = _strict_int(val, f"locked[{r.id!r}]")
                    if lk not in (0, 1):
                        raise ConfigError(
                            f"live_session_invalid_control: locked[{r.id!r}] must be 0 or 1, "
                            f"got {val!r}"
                        )
                    new_locked[r.id] = lk
            else:
                raise ConfigError(
                    "live_session_invalid_control: locked must be a mapping or length-W sequence "
                    "of strict integers in {0, 1}"
                )

        # Assemble candidate overlay & verify defense-in-depth control_domain BEFORE mutating self.
        new_overlay = self._assemble_rotor_overlay(
            directions=new_dirs,
            resistance=new_res,
            drag=new_drag,
            torque=new_torque,
            locked=new_locked,
        )
        self._verify_control_domain(new_overlay, self.time)

        # Atomic commit.
        self._current_directions = new_dirs
        self._current_resistance = new_res
        self._current_drag = new_drag
        self._current_torque = new_torque
        self._current_locked = new_locked
        self._rotor_overlay = new_overlay

        snap = self._make_control_snapshot(self.time, is_control_change=True)
        if self._control_history and self._control_history[-1].time == self.time:
            self._control_history[-1] = snap
        else:
            self._control_history.append(snap)
        return snap

    # ------------------------------------------------------------------ zero-anchored time grid

    def _segment_times(
        self, t_mark: float
    ) -> tuple[float, np.ndarray, np.ndarray, tuple[tuple[float, float], ...]]:
        """Resolve `t_mark` on the zero-anchored event-split lattice (exact `EventGrid` + D283
        parity). Pure and side-effect-free."""
        t_req = _finite_real(t_mark, "t_mark", prefix="live_session_invalid_time")
        t_cur = self.time
        dt = self.dt
        end = self.end_time
        nominal = self._base_grid.last_nominal + 1  # Indices 0..last_nominal are k*dt; nominal is end.

        if t_req <= t_cur or clock_instants.same_instant(t_req, t_cur):
            raise ConfigError(
                f"live_session_invalid_time: t_mark={t_req!r} s must be strictly greater than "
                f"current session time {t_cur!r} s"
            )
        if t_req > end and not clock_instants.same_instant(t_req, end):
            raise ConfigError(
                f"live_session_invalid_time: t_mark={t_req!r} s exceeds declared horizon "
                f"end_time={end!r} s"
            )

        snaps: list[tuple[float, float]] = []

        def lattice_point(n: int) -> tuple[float, str]:
            if n == nominal:
                return end, "end"
            return n * dt, "coarse"

        if t_req == end or clock_instants.same_instant(t_req, end):
            t_applied = end
            if t_req != end:
                snaps.append((t_req, end))
        else:
            # Exact binary search over integer multiples k * dt matching EventGrid.__init__.
            lo, hi = 0, nominal
            while lo < hi:
                mid = (lo + hi) // 2
                if mid * dt < t_req:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < nominal and lo * dt == t_req:
                t_applied = t_req
            else:
                near = [lattice_point(n) for n in (lo - 1, lo) if 0 <= n <= nominal]
                snapped_point = None
                for point, _ in near:
                    if clock_instants.same_instant(point, t_req):
                        snapped_point = point
                        break
                if snapped_point is not None:
                    t_applied = snapped_point
                    if t_req != snapped_point:
                        snaps.append((t_req, snapped_point))
                else:
                    if len(near) == 2:
                        step_span = near[1][0] - near[0][0]
                        for point, kind in near:
                            if event_grid.near_miss(t_req, point, step_span):
                                raise ConfigError(
                                    f"live_session_near_miss_time: mark {t_req!r} s misses the "
                                    f"{kind} lattice point {point!r} s by {abs(t_req - point)!r} s "
                                    f"(<= {event_grid.NEAR_MISS} of step {step_span!r} s; D283)"
                                )
                    t_applied = t_req

        # Check adjacent non-rotor base breakpoints in self._base_clock.
        base_pos = bisect_left(self._base_clock, t_applied)
        for cand_idx in (base_pos - 1, base_pos):
            if 0 <= cand_idx < len(self._base_clock):
                b = float(self._base_clock[cand_idx])
                if b <= t_cur or b >= end:
                    continue
                if b == t_applied:
                    continue
                if clock_instants.same_instant(b, t_applied):
                    t_applied = b
                    snaps.append((t_req, b))
                    break
                if abs(t_applied - b) <= event_grid.NEAR_MISS * dt:
                    raise ConfigError(
                        f"live_session_near_miss_time: mark {t_req!r} s misses scheduled "
                        f"breakpoint {b!r} s by {abs(t_applied - b)!r} s "
                        f"(<= {event_grid.NEAR_MISS} * dt)"
                    )

        if t_applied <= t_cur or clock_instants.same_instant(t_applied, t_cur):
            raise ConfigError(
                f"live_session_invalid_time: snapped mark {t_applied!r} s is not strictly after "
                f"current time {t_cur!r} s"
            )

        # Guard vanishing sub-step from t_cur (unless [t_cur, end] is the declared tail step).
        is_declared_tail = t_applied == end and t_cur == self._base_grid.last_nominal * dt
        if not is_declared_tail and (t_applied - t_cur) <= event_grid.NEAR_MISS * dt:
            raise ConfigError(
                f"live_session_near_miss_time: mark {t_applied!r} s is only "
                f"{t_applied - t_cur!r} s past current time {t_cur!r} s "
                f"(<= {event_grid.NEAR_MISS} * dt)"
            )

        # Fixed-dt operator guard (before stepping).
        if self._fixed_dt_operators and clock_instants.on_grid(t_applied, dt) is None:
            raise ConfigError(
                f"live_session_off_grid_fixed_dt_operator: off-grid mark {t_applied!r} s is "
                f"refused beside fixed-dt operator(s) {', '.join(self._fixed_dt_operators)} "
                f"(dt={dt!r} s)"
            )

        # Collect nominal points k * dt strictly inside (t_cur, t_applied).
        lo_start, hi_start = 0, nominal
        while lo_start < hi_start:
            mid = (lo_start + hi_start) // 2
            if mid * dt <= t_cur:
                lo_start = mid + 1
            else:
                hi_start = mid

        lo_stop, hi_stop = 0, nominal
        while lo_stop < hi_stop:
            mid = (lo_stop + hi_stop) // 2
            if mid * dt < t_applied:
                lo_stop = mid + 1
            else:
                hi_stop = mid

        nominal_pts = [k * dt for k in range(lo_start, lo_stop)]

        # Collect base breakpoints strictly inside (t_cur, t_applied).
        b_lo = bisect_right(self._base_clock, t_cur)
        b_hi = bisect_left(self._base_clock, t_applied)
        base_pts = [float(self._base_clock[i]) for i in range(b_lo, b_hi)]

        pts = sorted({float(t_cur), *nominal_pts, *base_pts, float(t_applied)})
        seg_times = np.asarray(pts, dtype=np.float64)
        seg_steps = np.diff(seg_times)

        if self.step_index + len(seg_steps) > int(self._base_spec.execution.max_steps):
            raise ConfigError(
                f"live_session_max_steps_exceeded: advancing to {t_applied!r} s requires "
                f"{self.step_index + len(seg_steps)} total steps, exceeding "
                f"execution.max_steps={self._base_spec.execution.max_steps}"
            )

        self._step_checks(seg_steps)
        return float(t_applied), seg_times, seg_steps, tuple(snaps)

    # ------------------------------------------------------------------ advancement

    def _resolve_requested_observations(
        self, observe: Any, seg_times: np.ndarray, t_cur: float, t_applied: float
    ) -> np.ndarray | None:
        if observe is None:
            return None
        if isinstance(observe, str):
            if observe == "end":
                return np.asarray([t_applied], dtype=np.float64)
            if observe == "all":
                return seg_times.copy()
            if observe == "scheduled":
                obs_all = self._base_spec.experiment.observation_times
                return np.asarray(
                    [float(t) for t in obs_all if t_cur < t <= t_applied], dtype=np.float64
                )
            raise ConfigError(
                f"live_session_invalid_control: observe must be None, 'end', 'scheduled', 'all', "
                f"or a sequence of accepted segment times (got {observe!r})"
            )
        if isinstance(observe, (Sequence, np.ndarray)) and not isinstance(
            observe, (bytes, bytearray)
        ):
            raw_list = observe.tolist() if isinstance(observe, np.ndarray) else list(observe)
            vals = [
                _finite_real(t, "observe time", prefix="live_session_invalid_time") for t in raw_list
            ]
            req = np.asarray(vals, dtype=np.float64)
            if any(not np.any(seg_times == t) for t in req):
                raise ConfigError(
                    "live_session_invalid_time: requested observe times must be exact accepted "
                    "boundaries of the current segment"
                )
            return req
        raise ConfigError(
            f"live_session_invalid_control: observe must be None, 'end', 'scheduled', 'all', "
            f"or a sequence of accepted segment times (got {observe!r})"
        )

    def advance_by(
        self,
        duration: float,
        *,
        observe: Literal["end", "scheduled", "all"] | Sequence[float] | None = "end",
    ) -> LiveSegmentResult:
        """Advance the session forward by `duration > 0` seconds under the staged live controls."""
        self._require_open()
        dur = _positive_real(duration, "duration", prefix="live_session_invalid_time")
        return self.advance_to(self.time + dur, observe=observe)

    def advance_to(
        self,
        t_mark: float,
        *,
        observe: Literal["end", "scheduled", "all"] | Sequence[float] | None = "end",
    ) -> LiveSegmentResult:
        """Advance the session from `self.time` to `t_mark` under the currently staged controls.

        Segment-atomic: if any chunk fails domain or ledger checks, raises `NumericalError`
        without mutating `self.checkpoint`, `self.diagnostics`, or `self.control_history`.
        """
        self._require_open()
        blas_threads.require_pinned("LiveMotorSession.advance_to")
        started = perf_counter()

        start_time = self.time
        start_step = self.step_index
        t_applied, seg_times, seg_steps, mark_snaps = self._segment_times(t_mark)
        requested_obs = self._resolve_requested_observations(observe, seg_times, start_time, t_applied)
        requested_set = (
            set(map(float, requested_obs)) if requested_obs is not None and len(requested_obs) else set()
        )
        need_non_end_states = any(t != t_applied for t in requested_set)

        n_steps = len(seg_steps)
        width = self._window_width
        use_jit = bool(self._base_spec.execution.jit)
        use_device_checks = self._policy.row_checks == "device"
        seg_controls_snapshot = self.current_controls

        chunk_state = self._checkpoint.state
        chunk_step = start_step
        seg_diagnostics: dict[str, float] = {}
        seg_row_checks = row_checks.new_report() if use_device_checks else None
        chunk_outcomes: list[Any] = []
        captured_states: dict[float, Any] = {}
        if start_time in requested_set:
            captured_states[start_time] = self._model.STATE_TYPE(
                *(np.asarray(v).copy() for v in chunk_state)
            )

        prep_seconds = perf_counter() - started
        compile_seconds = 0.0
        execute_seconds = 0.0
        transfer_seconds = 0.0
        device_check_seconds = 0.0
        host_check_seconds = 0.0

        for c_start in range(0, n_steps, width):
            t_p0 = perf_counter()
            c_stop = min(c_start + width, n_steps)
            real_steps = c_stop - c_start
            chunk_times = seg_times[c_start : c_stop + 1]
            chunk_steps = seg_steps[c_start:c_stop]
            chunk_controls = self._build_controls_batch(chunk_times[:-1])

            if use_jit:
                padding = width - real_steps
                enabled = jax.device_put(np.arange(width) < real_steps, self._device)
                padded_steps = np.pad(chunk_steps, (0, padding))
                padded_controls = jax.tree.map(
                    lambda v, pad=padding: np.pad(v, ((0, pad), *((0, 0) for _ in v.shape[1:]))),
                    chunk_controls,
                )
                dev_steps, dev_controls = jax.device_put((padded_steps, padded_controls), self._device)
                jax.block_until_ready((chunk_state, dev_steps, dev_controls))
                prep_seconds += perf_counter() - t_p0

                args = (chunk_state, dev_steps, dev_controls, self._parameters, self._active, enabled)
                if self._compiled_rollout is None:
                    t_c0 = perf_counter()
                    self._compiled_rollout = runner._compiled_window_rollout.lower(
                        *args,
                        getattr(self._model, "rhs", None),
                        getattr(self._model, "domain_valid", None),
                        getattr(self._model, "checked_step", None),
                    ).compile()
                    self._compile_count += 1
                    compile_seconds += perf_counter() - t_c0

                t_e0 = perf_counter()
                final_state, window_history, valid = self._compiled_rollout(*args)
                jax.block_until_ready((final_state, window_history, valid))
                execute_seconds += perf_counter() - t_e0

                failed = np.flatnonzero(~np.asarray(valid[:real_steps]))
                if len(failed):
                    idx_f = int(failed[0])
                    raise NumericalError(
                        f"{self._base_spec.execution.solver} trial/endpoint domain failure on "
                        f"[{chunk_times[idx_f]}, {chunk_times[idx_f + 1]}]; "
                        "no invalid step accepted or repaired"
                    )

                chunk_accepted = None
                if use_device_checks:
                    assert self._row_checks is not None
                    if self._row_checks.executable is None:
                        t_rc = self._row_checks.compile(chunk_state, window_history, self._parameters)
                        self._row_checks_compile_count += 1
                        compile_seconds += t_rc
                    t_dc0 = perf_counter()
                    pending = self._row_checks.launch(
                        chunk_state, window_history, real_steps, chunk_step, self._parameters
                    )
                    summary, outcome = self._row_checks.outcome(pending)
                    device_check_seconds += perf_counter() - t_dc0
                    chunk_outcomes.append(outcome)
                    assert seg_row_checks is not None
                    row_checks.merge_outcomes(seg_row_checks, outcome)
                    if outcome.decided_by == "host":
                        t_tr0 = perf_counter()
                        arrays = tuple(
                            np.concatenate(
                                (np.asarray(s)[None, :], np.asarray(h[:real_steps])), axis=0
                            )
                            for s, h in zip(chunk_state, window_history, strict=True)
                        )
                        chunk_accepted = self._model.STATE_TYPE(*arrays)
                        transfer_seconds += perf_counter() - t_tr0
                        t_hc0 = perf_counter()
                        chunk_diag = self._model.check_values(
                            chunk_accepted,
                            self._base_spec,
                            **runner.check_steps(self._model, chunk_step, real_steps + 1),
                        )
                        host_check_seconds += perf_counter() - t_hc0
                    else:
                        chunk_diag = self._row_checks.diagnostics(summary)
                else:
                    t_tr0 = perf_counter()
                    arrays = tuple(
                        np.concatenate(
                            (np.asarray(s)[None, :], np.asarray(h[:real_steps])), axis=0
                        )
                        for s, h in zip(chunk_state, window_history, strict=True)
                    )
                    chunk_accepted = self._model.STATE_TYPE(*arrays)
                    transfer_seconds += perf_counter() - t_tr0
                    t_hc0 = perf_counter()
                    chunk_diag = self._model.check_values(
                        chunk_accepted,
                        self._base_spec,
                        **runner.check_steps(self._model, chunk_step, real_steps + 1),
                    )
                    host_check_seconds += perf_counter() - t_hc0

                if need_non_end_states:
                    wanted_in_chunk = [
                        (j, float(chunk_times[j]))
                        for j in range(1, real_steps + 1)
                        if float(chunk_times[j]) in requested_set
                    ]
                    if wanted_in_chunk:
                        t_tr0 = perf_counter()
                        if chunk_accepted is not None:
                            for j, t_val in wanted_in_chunk:
                                captured_states[t_val] = self._model.STATE_TYPE(
                                    *(v[j].copy() for v in chunk_accepted)
                                )
                        else:
                            host_hist = tuple(np.asarray(h[:real_steps]) for h in window_history)
                            for j, t_val in wanted_in_chunk:
                                captured_states[t_val] = self._model.STATE_TYPE(
                                    *(v[j - 1].copy() for v in host_hist)
                                )
                        transfer_seconds += perf_counter() - t_tr0
            else:
                # Eager CPU mode (jit=False, host row checks).
                dev_steps, dev_controls = jax.device_put((chunk_steps, chunk_controls), self._device)
                prep_seconds += perf_counter() - t_p0
                t_e0 = perf_counter()
                with jax.disable_jit():
                    final_state, history_real, valid = runner._discrete_rollout(
                        chunk_state,
                        dev_steps,
                        dev_controls,
                        self._parameters,
                        self._active,
                        self._model.checked_step,
                    )
                execute_seconds += perf_counter() - t_e0
                failed = np.flatnonzero(~np.asarray(valid))
                if len(failed):
                    idx_f = int(failed[0])
                    raise NumericalError(
                        f"{self._base_spec.execution.solver} domain failure on "
                        f"[{chunk_times[idx_f]}, {chunk_times[idx_f + 1]}]; "
                        "no invalid step accepted"
                    )
                t_tr0 = perf_counter()
                arrays = tuple(
                    np.concatenate((np.asarray(s)[None, :], np.asarray(h)), axis=0)
                    for s, h in zip(chunk_state, history_real, strict=True)
                )
                chunk_accepted = self._model.STATE_TYPE(*arrays)
                transfer_seconds += perf_counter() - t_tr0
                t_hc0 = perf_counter()
                chunk_diag = self._model.check_values(
                    chunk_accepted,
                    self._base_spec,
                    **runner.check_steps(self._model, chunk_step, real_steps + 1),
                )
                host_check_seconds += perf_counter() - t_hc0
                if need_non_end_states:
                    for j in range(1, real_steps + 1):
                        t_val = float(chunk_times[j])
                        if t_val in requested_set:
                            captured_states[t_val] = self._model.STATE_TYPE(
                                *(v[j].copy() for v in chunk_accepted)
                            )

            windows.merge_diagnostics(seg_diagnostics, chunk_diag)
            chunk_state = final_state
            chunk_step += real_steps

        # Capture end state if requested for observations.
        analysis_started = perf_counter()
        if requested_obs is not None:
            if len(requested_obs) > 0:
                if t_applied in requested_set and t_applied not in captured_states:
                    captured_states[t_applied] = self._model.STATE_TYPE(
                        *(np.asarray(v).copy() for v in chunk_state)
                    )
                rows_ordered = [captured_states[float(t)] for t in requested_obs]
                obs_history = self._model.STATE_TYPE(
                    *(np.stack(vals, axis=0) for vals in zip(*rows_ordered, strict=True))
                )
                obs_controls = self._build_controls_batch(requested_obs)
                observations = self._model.observe_history(
                    requested_obs,
                    obs_history,
                    self._host_layout,
                    requested_obs,
                    self._base_spec,
                    controls=obs_controls,
                )
            else:
                end_state_1 = self._model.STATE_TYPE(
                    *(np.asarray(v)[None] for v in chunk_state)
                )
                observations = self._model.observe_history(
                    np.asarray([t_applied], dtype=np.float64),
                    end_state_1,
                    self._host_layout,
                    np.asarray([], dtype=np.float64),
                    self._base_spec,
                )
            for val in vars(observations).values():
                val.setflags(write=False)
        else:
            observations = None
        analysis_seconds = perf_counter() - analysis_started

        # Segment-atomic commit.
        new_checkpoint = Checkpoint(
            chunk_state,
            self._checkpoint.layout,
            float(t_applied),
            chunk_step,
            schedule.event_index(self._base_spec, float(t_applied)),
        )
        self._checkpoint = new_checkpoint
        windows.merge_diagnostics(self._diagnostics, seg_diagnostics)
        if use_device_checks:
            assert self._row_checks_report is not None
            for outc in chunk_outcomes:
                row_checks.merge_outcomes(self._row_checks_report, outc)
        if mark_snaps:
            self._snapped_events.extend(mark_snaps)

        # Record off-grid inspection mark so exact_grid=True replay / save_snapshot preserves it.
        if (
            t_applied < self.end_time
            and clock_instants.on_grid(t_applied, self.dt) is None
            and (not self._control_history or self._control_history[-1].time != t_applied)
        ):
            self._control_history.append(
                self._make_control_snapshot(t_applied, is_control_change=False)
            )

        seg_times.setflags(write=False)
        timings: dict[str, float] = {
            "preparation_seconds": prep_seconds,
            "compile_or_cache_seconds": compile_seconds,
            "execute_seconds": execute_seconds,
            "host_transfer_and_assembly_seconds": transfer_seconds,
            "analysis_seconds": analysis_seconds,
            "total_run_seconds": perf_counter() - started,
        }
        if use_device_checks:
            timings["device_row_check_seconds"] = device_check_seconds
            timings["host_row_check_seconds"] = host_check_seconds

        return LiveSegmentResult(
            start_time=start_time,
            end_time=float(t_applied),
            start_step=start_step,
            end_step=chunk_step,
            executed_steps=n_steps,
            times=seg_times,
            checkpoint=new_checkpoint,
            controls=seg_controls_snapshot,
            observations=observations,
            diagnostics=seg_diagnostics,
            timings=timings,
            snapped_events=mark_snaps,
            row_checks=seg_row_checks,
        )

    # ------------------------------------------------------------------ live observation & readouts

    def observe(self) -> Any:
        """Return 1-row `model.Observations` at `(self.time, self.checkpoint.state)` evaluated
        under the currently staged live controls (right-continuous convention)."""
        self._require_open()
        t_arr = np.asarray([self.time], dtype=np.float64)
        one = self._model.STATE_TYPE(*(np.asarray(v)[None] for v in self._checkpoint.state))
        ctrl_1 = self._build_controls_batch(t_arr)
        obs = self._model.observe_history(
            t_arr, one, self._host_layout, t_arr, self._base_spec, controls=ctrl_1
        )
        for val in vars(obs).values():
            val.setflags(write=False)
        return obs

    def readouts(self) -> Any:
        """Evaluate `model.readouts(state, current_control, layout, xp=np)` directly on host."""
        self._require_open()
        host_state = self._model.STATE_TYPE(*(np.asarray(v) for v in self._checkpoint.state))
        ctrl_row = self._build_control_row(self.time)
        return self._model.readouts(host_state, ctrl_row, self._host_layout, xp=np)

    # ------------------------------------------------------------------ FR-85 export & snapshots

    def export_fr85_controls(self, *, include_inspection_marks: bool = False) -> dict[str, Any]:
        """Export the realized live control history in standard FR-85 JSON-serializable schema."""
        history = self._control_history
        rotors = self._declaration.rotors
        couplings = self._declaration.couplings

        emit_dir_flag = self._declaration.scheduled_direction
        emit_drag_flag = self._declaration.scheduled_drag
        emit_res_flag = self._declaration.scheduled_resistance

        rc_entries: list[dict[str, Any]] = []
        rc_by_id: dict[str, dict[str, Any]] = {}

        for r in rotors:
            entry: dict[str, Any] = {}
            if r.external_source is not None and any(s.torque[r.id] != 0.0 for s in history):
                pts_t: list[tuple[float, float]] = [(history[0].time, history[0].torque[r.id])]
                for s in history[1:]:
                    val = s.torque[r.id]
                    if val != pts_t[-1][1]:
                        pts_t.append((s.time, val))
                entry["torque"] = [
                    {"time": float(t), transporter.TORQUE_VALUE: float(v)} for t, v in pts_t
                ]
            if any(s.locked[r.id] != 0 for s in history):
                pts_l: list[tuple[float, int]] = [(history[0].time, history[0].locked[r.id])]
                for s in history[1:]:
                    val = s.locked[r.id]
                    if val != pts_l[-1][1]:
                        pts_l.append((s.time, val))
                entry["lock"] = [
                    {"time": float(t), transporter.LOCK_VALUE: int(v)} for t, v in pts_l
                ]
            if emit_dir_flag and r.turned:
                pts_d: list[tuple[float, int]] = [(history[0].time, history[0].directions[r.id])]
                for s in history[1:]:
                    val = s.directions[r.id]
                    if val != pts_d[-1][1]:
                        pts_d.append((s.time, val))
                entry["direction"] = [
                    {"time": float(t), transporter.DIRECTION_VALUE: int(v)} for t, v in pts_d
                ]
            if emit_drag_flag and r.id in self._live_drag_ids:
                pts_g: list[tuple[float, float]] = [(history[0].time, history[0].drag[r.id])]
                for s in history[1:]:
                    val = s.drag[r.id]
                    if val != pts_g[-1][1]:
                        pts_g.append((s.time, val))
                entry["drag"] = [
                    {"time": float(t), transporter.DRAG_VALUE: float(v)} for t, v in pts_g
                ]
            if entry:
                full = {"rotor_id": r.id, **entry}
                rc_entries.append(full)
                rc_by_id[r.id] = full

        rcc_entries: list[dict[str, Any]] = []
        if emit_res_flag and couplings:
            for c in couplings:
                pts_r: list[tuple[float, tuple[tuple[float, ...], ...]]] = [
                    (history[0].time, history[0].coupling_resistance[c.id])
                ]
                for s in history[1:]:
                    mat = s.coupling_resistance[c.id]
                    if mat != pts_r[-1][1]:
                        pts_r.append((s.time, mat))
                rcc_entries.append(
                    {
                        "coupling_id": c.id,
                        "per": c.resistance_per,
                        "resistance": [
                            {"time": float(t), "matrix": [list(row) for row in mat]}
                            for t, mat in pts_r
                        ],
                    }
                )

        if include_inspection_marks and len(history) > 1:
            emitted_times: set[float] = {0.0}
            for entry in rc_entries:
                for key in ("torque", "lock", "direction", "drag"):
                    for pt in entry.get(key, ()):
                        emitted_times.add(float(pt["time"]))
            for entry in rcc_entries:
                for pt in entry.get("resistance", ()):
                    emitted_times.add(float(pt["time"]))

            missing_snaps = [s for s in history[1:] if float(s.time) not in emitted_times]
            if missing_snaps:
                # Inject hold points on one already-emitted channel (falling back to lock on
                # rotors[0], which never changes ScheduledRotorEntry flags).
                injected = False
                for entry in rc_entries:
                    rid = entry["rotor_id"]
                    if "direction" in entry:
                        pts = {float(p["time"]): p[transporter.DIRECTION_VALUE] for p in entry["direction"]}
                        for s in missing_snaps:
                            pts[float(s.time)] = int(s.directions[rid])
                        entry["direction"] = [
                            {"time": t, transporter.DIRECTION_VALUE: int(pts[t])}
                            for t in sorted(pts)
                        ]
                        injected = True
                        break
                    if "drag" in entry:
                        pts_f = {float(p["time"]): p[transporter.DRAG_VALUE] for p in entry["drag"]}
                        for s in missing_snaps:
                            pts_f[float(s.time)] = float(s.drag[rid])
                        entry["drag"] = [
                            {"time": t, transporter.DRAG_VALUE: float(pts_f[t])}
                            for t in sorted(pts_f)
                        ]
                        injected = True
                        break
                if not injected and rcc_entries:
                    entry = rcc_entries[0]
                    cid = entry["coupling_id"]
                    pts_m = {float(p["time"]): p["matrix"] for p in entry["resistance"]}
                    for s in missing_snaps:
                        pts_m[float(s.time)] = [list(row) for row in s.coupling_resistance[cid]]
                    entry["resistance"] = [
                        {"time": t, "matrix": pts_m[t]} for t in sorted(pts_m)
                    ]
                    injected = True
                if not injected:
                    r0 = rotors[0]
                    entry = rc_by_id.get(r0.id)
                    if entry is None:
                        entry = {"rotor_id": r0.id}
                        rc_entries.insert(0, entry)
                    pts_l_map = {
                        float(p["time"]): int(p[transporter.LOCK_VALUE])
                        for p in entry.get("lock", ({"time": 0.0, transporter.LOCK_VALUE: int(history[0].locked[r0.id])},))
                    }
                    for s in missing_snaps:
                        pts_l_map[float(s.time)] = int(s.locked[r0.id])
                    entry["lock"] = [
                        {"time": t, transporter.LOCK_VALUE: int(pts_l_map[t])}
                        for t in sorted(pts_l_map)
                    ]

        out: dict[str, Any] = {}
        if rc_entries:
            out[transporter.ROTOR_SCHEDULE_KEY] = rc_entries
        if rcc_entries:
            out[transporter.ROTOR_COUPLING_SCHEDULE_KEY] = rcc_entries
        return out

    def export_replay_spec(
        self,
        *,
        end_time: float | None = None,
        exact_grid: bool = True,
        observation_times: Sequence[float] | None = None,
    ) -> SimulationSpec:
        """Return a validated offline FR-85 `SimulationSpec` reproducing this session."""
        if end_time is None:
            target_end = self.time if self.time > 0.0 else self.end_time
        else:
            target_end = _positive_real(end_time, "end_time", prefix="live_session_invalid_time")
            if target_end < self.time and not clock_instants.same_instant(target_end, self.time):
                raise ConfigError(
                    f"live_session_invalid_time: replay end_time={target_end!r} s cannot be "
                    f"earlier than current session time {self.time!r} s"
                )
            if target_end > self.end_time and not clock_instants.same_instant(
                target_end, self.end_time
            ):
                raise ConfigError(
                    f"live_session_invalid_time: replay end_time={target_end!r} s exceeds "
                    f"declared horizon {self.end_time!r} s"
                )
            if clock_instants.same_instant(target_end, self.time):
                target_end = self.time
            elif clock_instants.same_instant(target_end, self.end_time):
                target_end = self.end_time

        raw = copy.deepcopy(self._base_spec.to_dict())
        exp = raw["experiment"]
        exp["end_time"] = float(target_end)

        exported = self.export_fr85_controls(include_inspection_marks=exact_grid)
        if transporter.ROTOR_SCHEDULE_KEY in exported:
            exp[transporter.ROTOR_SCHEDULE_KEY] = exported[transporter.ROTOR_SCHEDULE_KEY]
        else:
            exp.pop(transporter.ROTOR_SCHEDULE_KEY, None)
        if transporter.ROTOR_COUPLING_SCHEDULE_KEY in exported:
            exp[transporter.ROTOR_COUPLING_SCHEDULE_KEY] = exported[
                transporter.ROTOR_COUPLING_SCHEDULE_KEY
            ]
        else:
            exp.pop(transporter.ROTOR_COUPLING_SCHEDULE_KEY, None)

        if observation_times is None:
            filtered = [float(t) for t in exp.get("observation_times", ()) if float(t) <= target_end]
            exp["observation_times"] = filtered if filtered else [0.0]
        else:
            exp["observation_times"] = [
                _finite_real(t, "observation_time", prefix="live_session_invalid_time")
                for t in observation_times
            ]

        try:
            return parse_spec(raw)
        except ConfigError as exc:
            if target_end < self.end_time:
                raise ConfigError(
                    f"{exc} (hint: pass end_time=session.end_time when non-rotor operators "
                    "declare events after the current session time)"
                ) from exc
            raise

    def save_snapshot(self, directory: str | Path) -> Path:
        """Write a standard `cells_complete_numerical_checkpoint` (schema v1) preserving full
        horizon, realized off-grid boundaries, and active right-continuous live controls."""
        self._require_open()
        snap_spec = self.export_replay_spec(end_time=self.end_time, exact_grid=True)
        ckpt = replace(
            self._checkpoint,
            event_index=schedule.event_index(snap_spec, self._checkpoint.time),
        )
        return records_io.write_snapshot(directory, snap_spec, ckpt)

    @classmethod
    def load_snapshot(
        cls,
        directory: str | Path,
        *,
        policy: WindowPolicy = DEFAULT_POLICY,
        continuity: Any = None,
    ) -> LiveMotorSession:
        """Restore a `LiveMotorSession` from a standard snapshot directory for bitwise-identical
        continuation."""
        saved = records_io.load_snapshot(directory, continuity=continuity)
        declaration = _extract_rotor_declaration(saved.spec)
        return cls(
            saved.spec,
            policy=policy,
            live_direction=bool(declaration.scheduled_direction),
            live_resistance=bool(declaration.scheduled_resistance),
            live_drag=bool(declaration.scheduled_drag),
            checkpoint=saved.checkpoint,
        )


__all__ = [
    "LiveMotorSession",
    "LiveRotorControlSnapshot",
    "LiveSegmentResult",
]
