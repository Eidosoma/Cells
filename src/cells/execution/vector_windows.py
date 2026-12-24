"""Independent worlds advanced as one vectorized batch, with checks on the device.

The guarded batch kernel (execution/batch.py) maps worlds one after another with
lax.map and checks every accepted row on the host. Here one compiled window
advances every world together: the model's checked step is vmapped over a
world axis inside lax.scan, and the model's device checks (for example
surface_pump.device_checks) test each accepted row of each world in the same
window: the domain, every ledger against its bound, and nonnegative,
nondecreasing dissipation. Only per-window summaries leave the device: each
world's maxima of the check diagnostics and its first failing row with the
checks that failed there, plus the window endpoint (the complete restart
checkpoint) and, for windows that contain observation times, the rows at those
times. The host runs the model's ordinary observers and observation-continuity
checks (windows._observation_tail) on those rows only, while the device runs
the next window.

Worlds share array shapes and capacitor topology (the BatchSpec signature);
parameters, controls and clocks may differ per world, and each world keeps its
own clock, as in execution/batch_windows.py: slots beyond a world's window, or after
its first failure, are masked. Under vmap a world evaluates every slot (a
batched lax.cond selects rather than branches), so a masked or refused step is
computed and discarded, never accepted. A failing world refuses the batch
(refusals="batch", the default). With refusals="world" a failing world is
refused alone and rides on as a finished world (no steps, nothing stored),
while every other world continues on the same executable at the same world
count; its last accepted state is at window granularity, its checkpoint at the
start of the refusing window (docs/WINDOW_DEVICE_CHECKS_DESIGN.md §5.5).

Every refusal of one world carries its WorldRefusal record as exc.refusal (the
exception's class and message are unchanged); a cohort above max_working_bytes
raises MemoryRefusal. window_arguments gives a cohort's first window as the
program receives it, from the path's own constructors (abstract=True places
nothing on the device), for planners that key and size batches.

The BatchSpec is the cohort identity shared with execution/batch_windows.py and its
snapshots; its mapping field names the guarded scalar mapping that format
requires. This runner is the separate, explicit vectorized execution of it.
"""

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from time import perf_counter
from types import MappingProxyType
from typing import Mapping

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.specs import ConfigError, _integer
from cells.execution import blas_threads, phases
from cells.execution.batch import (
    BatchSpec,
    MemoryRefusal,
    WorldRefusal,
    WorldSpec,
    _array_bytes,
    _checkpoint_map,
    _refusing,
    _stack,
    _world_error,
    checkpoint_batch_limits,
)
from cells.execution.batch_windows import WindowedBatchResult
from cells.execution.devices import execution_device
from cells.execution.errors import NumericalError
from cells.execution.hero_replay import (
    DEFAULT_SWEEP_POLICY,
    DiscreteSwitchEvent,
    RecordingPolicy,
    RefusalSnapshot,
    VizWindowChunk,
    build_state_viz_extractor,
    concat_viz_chunks,
    initial_rotor_phase_state,
    resolve_recording_policy,
    trapezoidal_rotor_step,
)
from cells.execution.hero_replay import (
    RecordingConfig as RecordingConfig,
)
from cells.execution.resources import fixed_bytes, row_bytes
from cells.execution.runner import integration_steps, validate_checkpoint
from cells.execution.schedule import control_values, event_index
from cells.execution.state import Checkpoint, initialise
from cells.execution.windows import (
    DEFAULT_POLICY,
    WindowedResult,
    WindowPolicy,
    _effective_window_recording_policy,
    _observation_tail,
    _plan_windows_metadata,
    _validate_window_plan,
    merge_diagnostics,
)
from cells.registry.models import get_model

MAPPING_ID = "cells.execution.vmap_device_checks@1"
DEVICE_HOOKS = (
    "checked_step",
    "device_checks",
    "device_check_constants",
    "device_failure_message",
    "DEVICE_CHECKS",
    "DEVICE_DIAGNOSTICS",
)
STEP_REFUSED = "step"  # Failure bit 0: the model's checked step refused the step.
# The failure mask: one int32 per world. Bit 0 is STEP_REFUSED, and the model's device checks
# follow from bit FAILURE_SHIFT, in DEVICE_CHECKS order (_pack; _unpack reads it back). Every
# _pack call takes FAILURE_SHIFT, so the capacity is the dtype's bits less the shift; the last
# check takes bit 31, int32's sign bit. A model with more checks is refused at admission
# (require_device_checks): a bit at or past the dtype's width would drop the check's failure.
FAILURE_MASK_DTYPE = jnp.int32
FAILURE_SHIFT = 1
MAX_DEVICE_CHECKS = jnp.iinfo(FAILURE_MASK_DTYPE).bits - FAILURE_SHIFT  # 31.
MIN_CONTROL_ROWS = 2  # One held control change per window keeps one executable.
REFUSALS = ("batch", "world")  # A failing world refuses the batch, or is refused alone.
# Cohort-identical resident leaves at or above this byte size (e.g. dense/sparse field matrices)
# are passed once without a world axis (SharedLeaf, vmap in_axes=None) when worlds > 1, avoiding
# W-fold replication while keeping small per-world leaves batched for SIMD and value-twin reuse.
SHARED_LEAF_MIN_BYTES = 256 * 1024


@jax.tree_util.register_pytree_node_class
class SharedLeaf:
    """One array leaf identical across every world in a cohort, carried without a world axis.

    Registered as a one-child JAX pytree node so jax.tree.leaves() yields the underlying array
    (or ShapeDtypeStruct), jax.tree.structure() distinguishes shared from batched leaves in
    jit/window_key, and _vector_window maps it with in_axes=None instead of replicating it.
    """

    __slots__ = ("value",)

    def __init__(self, value):
        if isinstance(value, SharedLeaf):
            raise TypeError("SharedLeaf cannot wrap another SharedLeaf")
        self.value = value

    def tree_flatten(self):
        return (self.value,), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(children[0])

    def __repr__(self):
        return f"SharedLeaf({self.value!r})"


def _is_shared(value):
    return isinstance(value, SharedLeaf)


def _vmap_axes(tree):
    """Per-leaf vmap in_axes for a resident tree: None for SharedLeaf, 0 for batched leaves."""
    return jax.tree.map(
        lambda v: None if isinstance(v, SharedLeaf) else 0, tree, is_leaf=_is_shared
    )


def _unwrap_shared(tree):
    """Replace every SharedLeaf(v) in tree with its underlying array v."""
    return jax.tree.map(
        lambda v: v.value if isinstance(v, SharedLeaf) else v, tree, is_leaf=_is_shared
    )


def _bytes_equal(a, b):
    """Exact bit-for-bit equality of two array-like leaves (distinguishes -0.0 and NaN bits)."""
    if a is b:
        return True
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    va = np.ascontiguousarray(a).ravel().view(np.uint8)
    vb = np.ascontiguousarray(b).ravel().view(np.uint8)
    return memoryview(va) == memoryview(vb)


def _shared_leaf_info(trees, *, total_worlds, share_min_bytes):
    """Validate tree homogeneity and decide which leaves share one unbatched copy.

    Returns (treedef, per_tree_leaves, shared_flags). Raises ConfigError on shape or tree
    mismatch, matching core.batch._stack.
    """
    flattened = [jax.tree.flatten(value) for value in trees]
    first_leaves, treedef = flattened[0]
    if any(
        tree != treedef
        or any(np.shape(a) != np.shape(b) for a, b in zip(first_leaves, row, strict=True))
        for row, tree in flattened[1:]
    ):
        raise ConfigError("World parameter/state layouts are not homogeneous")
    rows = [row for row, _ in flattened]
    allow_share = share_min_bytes is not None and total_worlds > 1
    shared = []
    for idx in range(len(first_leaves)):
        if not allow_share:
            shared.append(False)
            continue
        first = np.asarray(rows[0][idx])
        shared.append(
            first.nbytes >= share_min_bytes and all(_bytes_equal(first, r[idx]) for r in rows[1:])
        )
    return treedef, rows, shared


class WorldCheckError(NumericalError):
    """A world failed in a vectorized window; nothing from that window is accepted.

    step_index is the global index of the first rejected row: the end of a
    refused step, or an accepted row that failed a check. checks names the
    failures there, in host order. Its WorldRefusal is exc.refusal.
    """

    def __init__(self, message, *, world_id, step_index, time_interval, checks):
        super().__init__(message)
        self.world_id = world_id
        self.step_index = step_index
        self.time_interval = time_interval
        self.checks = checks


def require_device_checks(model):
    """Admission: the model's device hooks, and a check count the failure mask can hold."""
    missing = [name for name in DEVICE_HOOKS if not hasattr(model, name)]
    if missing:
        raise ConfigError(
            "Vectorized worlds require the model's device checks; missing " + ", ".join(missing)
        )
    if len(model.DEVICE_CHECKS) > MAX_DEVICE_CHECKS:
        raise ConfigError(
            f"Vectorized worlds hold at most {MAX_DEVICE_CHECKS} device checks: the failure mask "
            f"is one int32 per world, bit 0 the step refusal and bits {FAILURE_SHIFT}-"
            f"{FAILURE_SHIFT + MAX_DEVICE_CHECKS - 1} the checks. This model declares "
            f"{len(model.DEVICE_CHECKS)}"
        )


@dataclass(frozen=True)
class VectorWindowPlan:
    spec: BatchSpec
    policy: WindowPolicy
    worlds: tuple  # One core.windows.WindowPlan per world.
    width: int  # Fixed slots per compiled window; shorter windows are masked.
    control_rows: int  # Held control rows per world and window.
    observation_rows: int  # Device rows stored per world and window.
    groups: tuple  # Worlds with identical definitions and starts share a clock.
    estimated_working_bytes: int
    padded_step_bound: int
    recording_policy: RecordingPolicy | None = None
    viz_stride: int = 0
    viz_rows: int = 0
    viz_channels: tuple = ()
    viz_uniform: bool = True


def _control_rows(local, width):
    """Most held-control segments in any of the world's windows."""
    grid, start = local.grid, local.start_step
    inside = {
        grid.exact_index(c.time)
        for c in local.spec.experiment.changes
        if grid[start] < c.time < grid[len(grid) - 1]
    }
    counts = {}
    for offset in (index - start for index in inside):
        if offset % width:  # A change at a window start governs its first slot.
            counts[offset // width] = counts.get(offset // width, 0) + 1
    return 1 + max(counts.values(), default=0)


def cohort_limits(spec):
    """checkpoint_batch_limits, admitting each distinct world definition once.

    Already-parsed SimulationSpec objects are validated directly without
    to_dict() -> parse_spec() round-trips. Replicas (worlds holding one
    definition object, as ensemble tasks build them) are admitted once; the
    cohort-wide identity, padded-work and storage bounds of
    checkpoint_batch_limits are then checked with every world counted. Returns
    the validated cohort (replicas share one definition) and its padded-step
    bound.
    """
    if type(spec) is not BatchSpec:
        raise ConfigError("Expected a BatchSpec")
    if not isinstance(spec.worlds, (tuple, list)):
        return checkpoint_batch_limits(spec)
    position, distinct = {}, []
    for world in spec.worlds:
        if type(world) is not WorldSpec:
            raise ConfigError("world must be a WorldSpec")
        if id(world.simulation) not in position:
            position[id(world.simulation)] = len(distinct)
            distinct.append(world)
    reduced, bound = checkpoint_batch_limits(replace(spec, worlds=tuple(distinct)))
    if len(distinct) == len(spec.worlds):
        return reduced, bound
    parsed = [w.simulation for w in reduced.worlds]
    worlds = tuple(WorldSpec(w.world_id, parsed[position[id(w.simulation)]]) for w in spec.worlds)
    ids = [_integer(w.world_id, "world ID") for w in worlds]
    if len(set(ids)) != len(ids):
        raise ConfigError("World IDs must be distinct")
    if not 1 <= len(worlds) <= reduced.max_worlds:
        raise ConfigError("World list must be nonempty and fit max_worlds")
    upper, storage = {}, {}
    for s in parsed:
        nominal = s.experiment.end_time / s.execution.dt
        upper[id(s)] = max(1, math.ceil(nominal)) + len(s.experiment.changes)
        storage[id(s)] = (fixed_bytes(s), row_bytes(s, 0, 0))
    bound = len(worlds) * max(upper.values())
    if bound > reduced.max_padded_steps:
        raise ConfigError("Conservative padded work exceeds batch max_padded_steps")
    # Each world's layout once (FR-43), its two checkpoint copies' rows.
    required = sum(storage[id(w.simulation)][0] + 2 * storage[id(w.simulation)][1] for w in worlds)
    if required > reduced.max_working_bytes:
        raise MemoryRefusal(
            "Checkpoint aggregate arrays exceed batch max_working_bytes",
            required_bytes=required,
            limit_bytes=reduced.max_working_bytes,
            stage="checkpoints",
        )
    return replace(reduced, worlds=worlds), bound


def refuse_unqualified_gpu(simulation):
    """Refuse a GPU backend for vector windows outside qualified deterministic settings.

    Vector windows decide on the device's word alone. Under compensated global material summation
    and XLA's deterministic ops (--xla_gpu_deterministic_ops=true, D335), the qualified pump and
    composite models under dense @2 and FR-17 sparse @1 field solvers (with no live retiring
    operator) are admitted on GPU (docs/GPU_DEVICE_CHECKS_QUALIFICATION.md); missing or conflicting
    flags, unqualified models, unqualified field solvers, and live retiring operators all fail
    closed before any device is touched."""
    from cells.execution.row_checks import (  # noqa: PLC0415
        GPU_DETERMINISTIC_FLAG,
        GPU_QUALIFIED_FIELD_SOLVERS,
        GPU_QUALIFIED_MODELS,
        _live_retiring,
        has_gpu_deterministic_ops_flag,
    )

    if simulation.execution.backend == "cpu":
        return
    model = get_model(simulation.model)
    model_id = getattr(model, "MODEL_ID", None)
    if model_id not in GPU_QUALIFIED_MODELS:
        raise ConfigError(
            f"vector windows' device checks are not qualified on a GPU for {model_id!r}; "
            "a GPU backend is refused"
        )
    if not has_gpu_deterministic_ops_flag():
        raise ConfigError(
            "vector windows on a GPU require XLA_FLAGS to include "
            f"{GPU_DETERMINISTIC_FLAG} for {model_id} (D335, D336)"
        )
    solver = getattr(simulation.execution, "field_solver", None)
    if solver not in GPU_QUALIFIED_FIELD_SOLVERS:
        raise ConfigError(
            f"vector windows on a GPU are not qualified for {model_id} with field_solver "
            f"{solver!r}; a GPU backend is refused"
        )
    if _live_retiring(model, simulation):
        raise ConfigError(
            "vector windows on a GPU are not qualified for a composition with a live retiring "
            "operator; a GPU backend is refused"
        )


def plan_vector_windows(
    spec,
    policy=DEFAULT_POLICY,
    checkpoints=None,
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
    """Admission before any device allocation; one executable shape per run.

    Window plans and grid validation run once per distinct definition and start
    time; every supplied checkpoint is validated against its own definition. Its
    phases write start, completion and failure records (core.phases.Recorder).
    """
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
    with phases.Recorder() as record:
        return _plan_vector_windows(
            spec,
            policy,
            checkpoints,
            record,
            rec_policy=rec_policy,
            viz_extractor=viz_extractor,
            schema=schema,
        )


def _plan_vector_windows(
    spec,
    policy,
    checkpoints,
    record,
    *,
    rec_policy=None,
    viz_extractor=None,
    schema=None,
):
    if getattr(policy, "row_checks", "host") != "host":
        raise ConfigError(
            "row_checks device runs on the scalar windowed path only; vector windows always "
            "check rows on the device"
        )
    spec, bound = cohort_limits(spec)
    if checkpoints is not None:
        _checkpoint_map(spec, checkpoints)
    model = get_model(spec.worlds[0].simulation.model)
    require_device_checks(model)
    refuse_unqualified_gpu(spec.worlds[0].simulation)
    if not spec.worlds[0].simulation.execution.jit:
        raise ConfigError("Vectorized worlds require JIT execution")
    plans, shared, initial = [], {}, {}
    planning = perf_counter()
    record.start("plan", worlds=len(spec.worlds))
    for world in spec.worlds:
        checkpoint = None if checkpoints is None else checkpoints[world.world_id]
        key = (id(world.simulation), None if checkpoint is None else checkpoint.time)
        record.start("plan.world", world=world.world_id)
        world_started, planned = perf_counter(), key not in shared
        try:
            if key not in shared:
                local = _plan_windows_metadata(world.simulation, policy, checkpoint)
                _validate_window_plan(local, None)
                shared[key] = local
            local = shared[key]
            if checkpoint is not None:
                if id(world.simulation) not in initial:
                    initial[id(world.simulation)] = initialise(local.spec)
                validate_checkpoint(
                    local.spec, checkpoint, local.grid, initial=initial[id(world.simulation)]
                )
        except (ConfigError, NumericalError) as exc:
            message = f"World {world.world_id}: {exc}"
            raise _world_error(type(exc), world.world_id, "admission", message) from exc
        plans.append(local)
        record.end(
            "plan.world",
            world=world.world_id,
            seconds=perf_counter() - world_started,
            shared_plan=not planned,
        )
    record.end("plan", worlds=len(plans), seconds=perf_counter() - planning)
    remaining = max(len(p.grid) - 1 - p.start_step for p in plans)
    width = max(1, min(plans[0].policy.window_steps, remaining))
    padded = len(plans) * width * max(1, -(-remaining // width))
    if padded > spec.max_padded_steps:
        raise ConfigError("Vectorized padded work exceeds batch max_padded_steps")
    distinct = {id(p): p for p in plans}.values()
    control_rows = max(MIN_CONTROL_ROWS, *(_control_rows(p, width) for p in distinct))
    observation_rows = max(1, *(p.max_observations for p in distinct))
    groups, position = [], {}
    for i, local in enumerate(plans):  # Shared plans are shared definitions and starts.
        if id(local) not in position:
            position[id(local)] = len(groups)
            groups.append([])
        groups[position[id(local)]].append(i)

    viz_stride_resolved = 0
    viz_rows_resolved = 0
    viz_channels_resolved = ()
    viz_uniform = True
    if rec_policy is not None:
        if rec_policy.tier == "viz":
            strides = {rec_policy.resolve_stride(p.spec.execution.dt) for p in distinct}
            if len(strides) != 1:
                raise ConfigError(
                    "Heterogeneous world step sizes produce differing viz_stride values "
                    f"{sorted(strides)}; pass an explicit integer viz_stride for mixed-dt cohorts"
                )
            viz_stride_resolved = strides.pop()
            viz_rows_resolved = (width + viz_stride_resolved - 1) // viz_stride_resolved
            clock_sigs = {
                (
                    p.start_step,
                    p.window_count,
                    p.grid.dt,
                    p.grid.end,
                    p.grid.last_nominal,
                    p.grid.extras,
                    p.grid.extra_indices,
                    p.grid.spans,
                )
                for p in distinct
            }
            viz_uniform = len(clock_sigs) == 1
            if not viz_uniform and viz_stride_resolved > 1:
                viz_rows_resolved += 1
            if schema is not None and schema.channel_names:
                available = schema.channel_names
            elif viz_extractor is not None and rec_policy.viz_channels is not None:
                available = rec_policy.viz_channels
            else:
                available = tuple(getattr(getattr(model, "STATE_TYPE", None), "_fields", ()))
            viz_channels_resolved = rec_policy.resolve_channels(available)
        elif rec_policy.is_zero_frame:
            observation_rows = 0

    # Resident rows per world: start, carry, candidate and endpoint states, the
    # stored observation/viz rows and held controls (row_bytes rows include the
    # model's margin), and the world's one parameter copy (fixed_bytes: its bound
    # layout, counted once, FR-43). Model temporaries such as dense field matrices
    # are measured from the compiled executable and admitted before it runs.
    stored_rows_for_estimate = (
        0
        if (rec_policy is not None and rec_policy.is_zero_frame)
        else (
            viz_rows_resolved
            if (rec_policy is not None and rec_policy.tier == "viz")
            else observation_rows
        )
    )
    rows = 4 + stored_rows_for_estimate + control_rows
    estimate = sum(
        (rows * row_bytes(p.spec, 0, 0) + fixed_bytes(p.spec)) * len(g)
        for p, g in zip((plans[g[0]] for g in groups), groups, strict=True)
    )
    if estimate > spec.max_working_bytes:
        raise MemoryRefusal(
            "Estimated vectorized rows exceed batch max_working_bytes",
            required_bytes=estimate,
            limit_bytes=spec.max_working_bytes,
            stage="estimate",
        )
    return VectorWindowPlan(
        spec,
        plans[0].policy,
        tuple(plans),
        width,
        control_rows,
        observation_rows,
        tuple(tuple(g) for g in groups),
        estimate,
        max(bound, padded),
        rec_policy,
        viz_stride_resolved,
        viz_rows_resolved,
        viz_channels_resolved,
        viz_uniform,
    )


def _pack(failed, shift):
    """Boolean [..., checks] flags as an int32 bit mask starting at bit ``shift``."""
    bits = jnp.left_shift(jnp.int32(1), jnp.arange(failed.shape[-1], dtype=jnp.int32) + shift)
    return jnp.sum(jnp.where(failed, bits, 0), axis=-1, dtype=jnp.int32)


def _unpack(mask, checks):
    """The host's reading of one world's failure mask: the names whose bits are set, in host
    order (STEP_REFUSED at bit 0, then the checks from FAILURE_SHIFT). Python's ints read the sign
    bit, bit 31, as any other."""
    names = (STEP_REFUSED, *((None,) * (FAILURE_SHIFT - 1)), *checks)
    return tuple(name for bit, name in enumerate(names) if name and int(mask) & (1 << bit))


def _expand(mask, value):
    return mask.reshape(mask.shape + (1,) * (value.ndim - 1))


def _vector_window(
    state,
    steps,
    counts,
    table,
    index,
    slots,
    first_step,
    params,
    active,
    constants,
    *,
    step,
    checks,
    rows,
):
    """One window of every world: masked vmapped steps with per-row device checks.

    Local row 0 is the window start, re-checked as each host window checks its
    start row; row j is the state after slot j. ``rows`` is the number of stored
    observation rows per world. Returns the endpoint, the first failing row per
    world (-1 if none) and its failure bits, the diagnostic maxima over the
    accepted rows (row 0 included) and the stored rows. first_step is each world's
    global accepted-step index at row 0; the checks see first_step + row, the
    host check's count for that row.
    """
    p_axes, a_axes, c_axes = _vmap_axes(params), _vmap_axes(active), _vmap_axes(constants)
    params, active, constants = (
        _unwrap_shared(params),
        _unwrap_shared(active),
        _unwrap_shared(constants),
    )
    stepped = jax.vmap(step, in_axes=(0, 0, 0, p_axes, a_axes))
    checked = jax.vmap(checks, in_axes=(0, 0, p_axes, c_axes, 0))
    worlds = counts.shape[0]
    failed, values = checked(state, state, params, constants, first_step)
    bits = _pack(failed, FAILURE_SHIFT)
    ok = bits == 0
    first = jnp.where(ok, -1, 0).astype(jnp.int32)
    maxima = jnp.where(ok[:, None], values, 0.0)
    stored = jax.tree.map(lambda v: jnp.zeros((worlds, rows, *v.shape[1:]), v.dtype), state)

    def store(buffer, slot, value):
        return buffer.at[slot].set(value, mode="drop")

    def advance(carry, inputs):
        current, ok, first, bits, maxima, stored = carry
        row, dt, held, slot = inputs
        control = jax.tree.map(lambda t: jax.vmap(lambda u, i: u[i])(t, held), table)
        updated, accepted = stepped(current, dt, control, params, active)
        failed, values = checked(current, updated, params, constants, first_step + row)
        flags = jnp.where(accepted, _pack(failed, FAILURE_SHIFT), 1)
        live = (row <= counts) & ok
        failing = live & (flags != 0)
        accept = live & (flags == 0)
        first = jnp.where(failing, row, first)
        bits = jnp.where(failing, flags, bits)
        current = jax.tree.map(
            lambda new, old: jnp.where(_expand(accept, new), new, old), updated, current
        )
        maxima = jnp.where(accept[:, None], jnp.maximum(maxima, values), maxima)
        target = jnp.where(accept, slot, rows)
        stored = jax.tree.map(lambda b, v: jax.vmap(store)(b, target, v), stored, current)
        return (current, ok & ~failing, first, bits, maxima, stored), None

    width = steps.shape[1]
    carry = (state, ok, first, bits, maxima, stored)
    inputs = (jnp.arange(1, width + 1, dtype=jnp.int32), steps.T, index.T, slots.T)
    (final, _, first, bits, maxima, stored), _ = jax.lax.scan(advance, carry, inputs)
    return final, first, bits, maxima, stored


_compiled_vector_window = jax.jit(_vector_window, static_argnames=("step", "checks", "rows"))


def _vector_window_recorded(
    state,
    steps,
    counts,
    table,
    index,
    slots,
    first_step,
    params,
    active,
    constants,
    viz_offset,
    rotor_state,
    prev_discrete,
    *,
    step,
    checks,
    rows,
    record_tier,
    run_checks,
    viz_stride,
    viz_rows,
    viz_uniform,
    viz_extractor,
    accumulate_rotor_phases,
    rotor_omega_fn,
    discrete_extractor,
    max_discrete_events,
):
    """Static-branched 4-tier vectorized window kernel (endpoint / study / viz / forensic).

    Static Python branching guarantees:
    - ``record_tier in ("endpoint", "study")`` (``recording="off"``): zero trajectory buffer
      allocation and zero store/scatter instructions inside ``lax.scan``.
    - ``run_checks=False`` (``tier="endpoint"`` or ``viz`` with ``base_tier="endpoint"``):
      omits per-step ledger checks while executing the exact same ``checked_step`` physics.
    - ``record_tier == "viz"``: extracts ONLY compact ``viz_channels`` on ``1/viz_stride`` steps
      via scalar ``lax.cond`` + contiguous slice updates (when ``viz_uniform=True``).
    - ``accumulate_rotor_phases=False``: statically omits rotor phase state and quadrature FLOPs.
    """
    p_axes, a_axes, c_axes = _vmap_axes(params), _vmap_axes(active), _vmap_axes(constants)
    params, active, constants = (
        _unwrap_shared(params),
        _unwrap_shared(active),
        _unwrap_shared(constants),
    )
    stepped = jax.vmap(step, in_axes=(0, 0, 0, p_axes, a_axes))
    checked = jax.vmap(checks, in_axes=(0, 0, p_axes, c_axes, 0)) if run_checks else None
    vmapped_viz = (
        jax.vmap(viz_extractor, in_axes=(0, 0, p_axes, a_axes))
        if (record_tier == "viz" and viz_extractor is not None)
        else None
    )
    vmapped_rotor = (
        jax.vmap(rotor_omega_fn, in_axes=(0, 0, p_axes, a_axes))
        if (accumulate_rotor_phases and rotor_omega_fn is not None)
        else None
    )
    vmapped_disc = (
        jax.vmap(discrete_extractor, in_axes=(0, 0, p_axes, a_axes))
        if discrete_extractor is not None
        else None
    )

    worlds = counts.shape[0]
    if run_checks:
        failed, values = checked(state, state, params, constants, first_step)
        bits = _pack(failed, FAILURE_SHIFT)
        ok = bits == 0
        first = jnp.where(ok, -1, 0).astype(jnp.int32)
        maxima = jnp.where(ok[:, None], values, 0.0)
    else:
        ok = jnp.ones((worlds,), dtype=jnp.bool_)
        first = jnp.full((worlds,), -1, dtype=jnp.int32)
        bits = jnp.zeros((worlds,), dtype=FAILURE_MASK_DTYPE)
        maxima = jnp.zeros((worlds, 0), dtype=jnp.float64)

    def store(buffer, slot, value):
        return buffer.at[slot].set(value, mode="drop")

    if record_tier == "forensic":
        stored = jax.tree.map(lambda v: jnp.zeros((worlds, rows, *v.shape[1:]), v.dtype), state)
    else:
        stored = ()

    if record_tier == "viz":
        ctrl0 = jax.tree.map(lambda t: t[:, 0], table)
        sample_shapes = jax.eval_shape(vmapped_viz, state, ctrl0, params, active)
        if viz_uniform:
            viz_bufs = jax.tree.map(
                lambda s: jnp.zeros((viz_rows, worlds, *s.shape[1:]), s.dtype), sample_shapes
            )
            viz_valid = jnp.zeros((viz_rows, worlds), dtype=jnp.uint8)
            if accumulate_rotor_phases:
                phase_buf = jnp.zeros(
                    (viz_rows, worlds, *rotor_state.rotor_phases_rad.shape[1:]),
                    rotor_state.rotor_phases_rad.dtype,
                )
                roll_buf = jnp.zeros((viz_rows, worlds), rotor_state.body_roll_rad.dtype)
            else:
                phase_buf, roll_buf = (), ()
        else:
            viz_bufs = jax.tree.map(
                lambda s: jnp.zeros((worlds, viz_rows, *s.shape[1:]), s.dtype), sample_shapes
            )
            viz_valid = jnp.zeros((worlds, viz_rows), dtype=jnp.uint8)
            if accumulate_rotor_phases:
                phase_buf = jnp.zeros(
                    (worlds, viz_rows, *rotor_state.rotor_phases_rad.shape[1:]),
                    rotor_state.rotor_phases_rad.dtype,
                )
                roll_buf = jnp.zeros((worlds, viz_rows), rotor_state.body_roll_rad.dtype)
            else:
                phase_buf, roll_buf = (), ()
        viz_state = (viz_bufs, viz_valid, phase_buf, roll_buf)
    else:
        viz_state = ()

    if discrete_extractor is not None:
        ev_state = (
            jnp.zeros((worlds, max_discrete_events), dtype=jnp.int64),
            jnp.zeros((worlds, max_discrete_events), dtype=jnp.int32),
            jnp.zeros((worlds, max_discrete_events), dtype=jnp.int32),
            jnp.zeros((worlds, max_discrete_events), dtype=jnp.int32),
            jnp.zeros((worlds,), dtype=jnp.int32),
            prev_discrete,
        )
    else:
        ev_state = ()

    def advance(carry, inputs):
        current, ok_c, first_c, bits_c, maxima_c, stored_c, viz_c, rotor_c, ev_c = carry
        row, dt, held, slot, viz_slot_in = inputs
        control = jax.tree.map(lambda t: jax.vmap(lambda u, i: u[i])(t, held), table)
        updated, accepted = stepped(current, dt, control, params, active)
        if run_checks:
            failed_r, values_r = checked(current, updated, params, constants, first_step + row)
            flags = jnp.where(accepted, _pack(failed_r, FAILURE_SHIFT), 1)
        else:
            flags = jnp.where(accepted, jnp.int32(0), jnp.int32(1))
        live = (row <= counts) & ok_c
        failing = live & (flags != 0)
        accept = live & (flags == 0)
        first_c = jnp.where(failing, row, first_c)
        bits_c = jnp.where(failing, flags, bits_c)
        current = jax.tree.map(
            lambda new, old: jnp.where(_expand(accept, new), new, old), updated, current
        )
        if run_checks:
            maxima_c = jnp.where(accept[:, None], jnp.maximum(maxima_c, values_r), maxima_c)

        if accumulate_rotor_phases:
            omega_new, roll_omega_new = vmapped_rotor(current, control, params, active)
            rotor_c = trapezoidal_rotor_step(rotor_c, omega_new, roll_omega_new, dt, accept)

        if discrete_extractor is not None:
            ev_step, ev_chan, ev_prev, ev_next, ev_count, prev_d = ev_c
            cur_d = jnp.asarray(vmapped_disc(current, control, params, active), dtype=jnp.int32)
            if cur_d.ndim == 1:
                cur_d = cur_d[:, None]
            changed = (cur_d != prev_d) & accept[:, None]
            any_changed = jnp.any(changed)
            n_disc = cur_d.shape[1]

            def _record_disc(bufs):
                es, ec, ep, en, cnt = bufs
                gstep = first_step + row
                for c_idx in range(n_disc):
                    chg = changed[:, c_idx]
                    pos = jnp.where(chg, cnt, max_discrete_events)
                    es = jax.vmap(store)(es, pos, gstep)
                    ec = jax.vmap(store)(ec, pos, jnp.full((worlds,), c_idx, dtype=jnp.int32))
                    ep = jax.vmap(store)(ep, pos, prev_d[:, c_idx])
                    en = jax.vmap(store)(en, pos, cur_d[:, c_idx])
                    cnt = cnt + chg.astype(jnp.int32)
                return (es, ec, ep, en, cnt)

            ev_step, ev_chan, ev_prev, ev_next, ev_count = jax.lax.cond(
                any_changed,
                _record_disc,
                lambda b: b,
                (ev_step, ev_chan, ev_prev, ev_next, ev_count),
            )
            prev_d = jnp.where(accept[:, None], cur_d, prev_d)
            ev_c = (ev_step, ev_chan, ev_prev, ev_next, ev_count, prev_d)

        if record_tier == "forensic":
            target = jnp.where(accept, slot, rows)
            stored_c = jax.tree.map(lambda b, v: jax.vmap(store)(b, target, v), stored_c, current)
        elif record_tier == "viz":
            v_bufs, v_valid, p_buf, r_buf = viz_c
            if viz_uniform:
                g_off = viz_offset + row
                take_viz = (g_off % viz_stride) == 0
                v_slot = (g_off // viz_stride) - 1

                def _write_viz(payload):
                    vb, vv, pb, rb = payload
                    vals = vmapped_viz(current, control, params, active)
                    vb = jax.tree.map(lambda b, v: b.at[v_slot].set(v), vb, vals)
                    vv = vv.at[v_slot].set(accept.astype(jnp.uint8))
                    if accumulate_rotor_phases:
                        pb = pb.at[v_slot].set(rotor_c.rotor_phases_rad)
                        rb = rb.at[v_slot].set(rotor_c.body_roll_rad)
                    return (vb, vv, pb, rb)

                viz_c = jax.lax.cond(
                    take_viz, _write_viz, lambda p: p, (v_bufs, v_valid, p_buf, r_buf)
                )
            else:
                v_target = jnp.where(accept, viz_slot_in, viz_rows)
                vals = vmapped_viz(current, control, params, active)
                v_bufs = jax.tree.map(lambda b, v: jax.vmap(store)(b, v_target, v), v_bufs, vals)
                v_valid = jax.vmap(store)(v_valid, v_target, accept.astype(jnp.uint8))
                if accumulate_rotor_phases:
                    p_buf = jax.vmap(store)(p_buf, v_target, rotor_c.rotor_phases_rad)
                    r_buf = jax.vmap(store)(r_buf, v_target, rotor_c.body_roll_rad)
                viz_c = (v_bufs, v_valid, p_buf, r_buf)

        return (
            current,
            ok_c & ~failing,
            first_c,
            bits_c,
            maxima_c,
            stored_c,
            viz_c,
            rotor_c,
            ev_c,
        ), None

    width = steps.shape[1]
    if record_tier == "viz" and not viz_uniform:
        viz_slot_seq = viz_offset.T
    else:
        viz_slot_seq = jnp.zeros((width,), dtype=jnp.int32)
    carry = (state, ok, first, bits, maxima, stored, viz_state, rotor_state, ev_state)
    inputs = (jnp.arange(1, width + 1, dtype=jnp.int32), steps.T, index.T, slots.T, viz_slot_seq)
    (final, _, first, bits, maxima, stored, viz_state, rotor_state, ev_state), _ = jax.lax.scan(
        advance, carry, inputs
    )
    return final, first, bits, maxima, stored, viz_state, rotor_state, ev_state


_compiled_vector_window_recorded = jax.jit(
    _vector_window_recorded,
    static_argnames=(
        "step",
        "checks",
        "rows",
        "record_tier",
        "run_checks",
        "viz_stride",
        "viz_rows",
        "viz_uniform",
        "viz_extractor",
        "accumulate_rotor_phases",
        "rotor_omega_fn",
        "discrete_extractor",
        "max_discrete_events",
    ),
)
# In-process executables by model functions, window shape and placement: the
# tasks of one arm share shapes, so a worker compiles each shape once.
_EXECUTABLES = {}
_RECORDED_EXECUTABLES = {}
_EXECUTABLE_LIMIT = 4
_RECORDED_EXECUTABLE_LIMIT = 16


def _shape_dtype(value):
    """(shape, dtype) of a host or device array, or of a jax.ShapeDtypeStruct."""
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return tuple(value.shape), np.dtype(value.dtype)
    value = np.asarray(value)
    return value.shape, value.dtype


def world_key(model, state, params, active, constants):
    """The part of compile_window's key that one world fixes (the packed planner's grouping key).

    It is the model's declared structure (`structure_key`: the inner model's, with the
    composite's operators where it has one; None for models without one), its checked step and
    device-check functions, and the tree, shapes and dtypes of the world's own state, parameters,
    activity mask and device-check constants, without the world axis. Values and placement are
    not in it, so worlds that differ only in parameter values (value twins) share it. Takes one
    world's trees: host arrays (core.state.initialise, model.parameters,
    model.device_check_constants) or, as compile_window passes them, one world's slice of the
    stacked arguments as jax.ShapeDtypeStruct leaves. The window's own part (observation rows,
    window width, held control rows, world count, placement) is compile_window's.
    """
    trees = (state, params, active, constants)
    leaves, tree = jax.tree.flatten(trees)
    return (
        getattr(model, "structure_key", None),
        model.checked_step,
        model.device_checks,
        tree,
        tuple(_shape_dtype(v) for v in leaves),
    )


def spec_world_key(model, spec, start):
    """world_key of one world from its definition and start checkpoint, on the host: its trees
    built as resident_inputs builds them (the layout's arrays as NumPy, the model's parameters,
    the activity mask and the device-check constants), so a planner's grouping key and
    compile_window's agree."""
    layout = type(start.layout)(*(np.asarray(v) for v in start.layout))
    return world_key(
        model,
        start.state,
        model.parameters(spec, layout),
        layout.active,
        model.device_check_constants(spec),
    )


def _one_world(tree):
    """A stacked [world, ...] tree's per-world shapes and dtypes (jax.ShapeDtypeStruct leaves).

    SharedLeaf leaves carry no leading world axis and keep their full per-world shape.
    """
    return jax.tree.map(
        lambda v: (
            jax.ShapeDtypeStruct(tuple(v.value.shape), v.value.dtype)
            if isinstance(v, SharedLeaf)
            else jax.ShapeDtypeStruct(tuple(v.shape[1:]), v.dtype)
        ),
        tree,
        is_leaf=_is_shared,
    )


def window_key(model, args, rows):
    """compile_window's key: (world_key of one world's slice, the window's own part).

    The window's part is the stored observation rows, the per-world shapes and dtypes of the
    round arrays (step sizes, counts, held control table, control index, observation slots, first
    step: the window width and held control rows), the world count, the shared-leaf tree layout
    of (params, active, constants), and every leaf's placement. Together with world_key this is
    the arguments' whole tree, shapes, dtypes and placement.
    """
    state, steps, counts, table, index, slots, first_step, params, active, constants = args
    rounds = (steps, counts, table, index, slots, first_step)
    if any(isinstance(v, SharedLeaf) for v in jax.tree.leaves((state, rounds), is_leaf=_is_shared)):
        raise ValueError("State and round arguments cannot use SharedLeaf")
    batched = [
        v for v in jax.tree.leaves(args, is_leaf=_is_shared) if not isinstance(v, SharedLeaf)
    ]
    if not batched or any(len(v.shape) == 0 for v in batched):
        raise ValueError("Vector-window arguments must share one leading world axis")
    worlds = {v.shape[0] for v in batched}
    if len(worlds) != 1:
        raise ValueError("Vector-window arguments must share one leading world axis")
    leaves = jax.tree.leaves(args)
    round_leaves, round_tree = jax.tree.flatten(_one_world(rounds))
    shared_tree = jax.tree.structure((params, active, constants))
    return (
        world_key(model, *map(_one_world, (state, params, active, constants))),
        rows,
        round_tree,
        tuple(_shape_dtype(v) for v in round_leaves),
        worlds.pop(),
        shared_tree,
        tuple(v.sharding for v in leaves),
    )


def compile_window(model, args, rows):
    """(executable, compile seconds or 0.0 if reused, XLA memory analysis).

    The key (window_key) is world_key, the part one world fixes: the model's declared structure,
    its step and check functions, and the tree, shapes and dtypes of a world's state, parameters,
    activity and check constants; then the window's rows and round arrays, the world count and
    the placement. Values are arguments, so worlds that differ only in parameter values reuse one
    executable (docs/INNER_MODEL_V4_DESIGN.md §2.2, §7.4 (e) 4).
    """
    key = window_key(model, args, rows)
    if key in _EXECUTABLES:
        compiled, memory = _EXECUTABLES[key]
        return compiled, 0.0, memory
    started = perf_counter()
    compiled = _compiled_vector_window.lower(
        *args, step=model.checked_step, checks=model.device_checks, rows=rows
    ).compile()
    seconds = perf_counter() - started
    stats = compiled.memory_analysis()
    memory = None
    if stats is not None:
        memory = {
            name: int(getattr(stats, name))
            for name in (
                "argument_size_in_bytes",
                "output_size_in_bytes",
                "temp_size_in_bytes",
                "alias_size_in_bytes",
                "generated_code_size_in_bytes",
            )
        }
    while len(_EXECUTABLES) >= _EXECUTABLE_LIMIT:
        del _EXECUTABLES[next(iter(_EXECUTABLES))]
    _EXECUTABLES[key] = compiled, memory
    return compiled, seconds, memory


def _compile_recorded_window(model, args, static_kw):
    """Compile and cache a 4-tier recorded vector window executable."""
    base_args = args[:10]
    extra_args = args[10:]
    extra_leaves, extra_tree = jax.tree.flatten(extra_args)
    extra_sig = (
        extra_tree,
        tuple(_shape_dtype(v) for v in extra_leaves),
        tuple(getattr(v, "sharding", None) for v in extra_leaves),
    )
    static_sig = (
        static_kw["record_tier"],
        static_kw["run_checks"],
        static_kw["viz_stride"],
        static_kw["viz_rows"],
        static_kw["viz_uniform"],
        static_kw["viz_extractor"],
        static_kw["accumulate_rotor_phases"],
        static_kw["rotor_omega_fn"],
        static_kw["discrete_extractor"],
        static_kw["max_discrete_events"],
    )
    key = (window_key(model, base_args, static_kw["rows"]), extra_sig, static_sig)
    if key in _RECORDED_EXECUTABLES:
        compiled, memory = _RECORDED_EXECUTABLES[key]
        return compiled, 0.0, memory
    started = perf_counter()
    compiled = _compiled_vector_window_recorded.lower(
        *args, step=model.checked_step, checks=model.device_checks, **static_kw
    ).compile()
    seconds = perf_counter() - started
    stats = compiled.memory_analysis()
    memory = None
    if stats is not None:
        memory = {
            name: int(getattr(stats, name))
            for name in (
                "argument_size_in_bytes",
                "output_size_in_bytes",
                "temp_size_in_bytes",
                "alias_size_in_bytes",
                "generated_code_size_in_bytes",
            )
        }
    while len(_RECORDED_EXECUTABLES) >= _RECORDED_EXECUTABLE_LIMIT:
        del _RECORDED_EXECUTABLES[next(iter(_RECORDED_EXECUTABLES))]
    _RECORDED_EXECUTABLES[key] = compiled, memory
    return compiled, seconds, memory


_gather_tree = jax.jit(lambda tree, index: jax.tree.map(lambda v: v[index], tree))


def device_stack(trees, groups, device, *, share_min_bytes=None):
    """[world, ...] device arrays from one host tree per group of identical worlds.

    Each group's tree is transferred once and gathered per world on the device,
    so replicas never stack host copies; every world still owns its arrays. When
    ``groups`` is already the identity order (every world unique), the stacked
    device arrays are returned directly without a duplicate gather copy. When
    ``share_min_bytes`` is set and there are multiple worlds, leaves at or above
    that byte size that are bit-for-bit identical across all worlds are placed
    once as SharedLeaf without a world axis.
    """
    total = sum(len(g) for g in groups)
    identity = len(trees) == total and all(
        len(group) == 1 and group[0] == k for k, group in enumerate(groups)
    )
    treedef, rows, shared = _shared_leaf_info(
        trees, total_worlds=total, share_min_bytes=share_min_bytes
    )
    out = [None] * len(shared)
    batched_indices, batched_host = [], []
    for idx, is_shared in enumerate(shared):
        if is_shared:
            out[idx] = SharedLeaf(jax.device_put(np.asarray(rows[0][idx]), device))
        else:
            batched_indices.append(idx)
            batched_host.append(np.stack([row[idx] for row in rows]))
    if batched_host:
        batched = jax.device_put(batched_host, device)
        if not identity:
            owner = np.empty(total, dtype=np.int32)
            for k, group in enumerate(groups):
                owner[list(group)] = k
            batched = _gather_tree(batched, jax.device_put(owner, device))
        for idx, value in zip(batched_indices, batched, strict=True):
            out[idx] = value
    return jax.tree.unflatten(treedef, out)


@dataclass(frozen=True)
class VectorWindow:
    index: int  # Zero-based execution round, NOT a biological time.
    spec: BatchSpec
    observations: Mapping[int, object]  # Worlds with observation times in this round.
    diagnostics: Mapping[int, dict]  # Device-check maxima of participating worlds.
    checkpoints: Mapping[int, Checkpoint]  # Complete cohort, including finished worlds.
    timings: dict
    resources: dict
    # refusals="world": every world refused so far (world ID -> WorldRefusal). A refused
    # world's checkpoint stays its last accepted one, at the start of its refusing window.
    refusals: Mapping[int, WorldRefusal] = MappingProxyType({})


def _initial_checkpoints(plan, checkpoints):
    """Starts: the planned (already validated) checkpoints, or one validated fresh
    start per group of identical worlds, shared by its members."""
    if checkpoints is not None:
        return {w.world_id: checkpoints[w.world_id] for w in plan.spec.worlds}
    result = {}
    for group in plan.groups:
        world, local = plan.spec.worlds[group[0]], plan.worlds[group[0]]
        try:
            shared = initialise(local.spec)
            validate_checkpoint(local.spec, shared, local.grid)
        except (ConfigError, NumericalError) as exc:
            message = f"World {world.world_id}: {exc}"
            raise _world_error(type(exc), world.world_id, "start", message) from exc
        for i in group:
            result[plan.spec.worlds[i].world_id] = shared
    return result


def held_controls(spec, times, rows):
    """A window's distinct held control rows (padded to ``rows``) and each slot's row.

    Controls are held between schedule changes (event_index), so evaluating a
    segment once equals evaluating each of its steps. The segment's last step is
    evaluated too and must agree, refusing a schedule that varies within one.
    Each slot's segment is event_index's own expression on the change times,
    which are read once per call: some identities rebuild experiment.changes
    from every schedule on each access, which per slot dominated the host time
    of windows of heterogeneous tissue worlds.
    """
    starts = times[:-1]
    changes = [change.time for change in spec.experiment.changes]
    segment = np.fromiter((bisect_right(changes, t) - 1 for t in starts), np.int64, len(starts))
    edges = np.flatnonzero(np.r_[True, segment[1:] != segment[:-1]])
    if len(edges) > rows:
        raise ConfigError("Window holds more control segments than planned")
    lengths = np.diff(np.r_[edges, len(starts)])
    first = control_values(spec, starts[edges])
    last = control_values(spec, starts[edges + lengths - 1])
    for a, b in zip(first, last, strict=True):
        if not np.array_equal(a, b):
            raise ConfigError("Controls vary within a held schedule segment")
    table = type(first)(
        *(np.concatenate((v, np.repeat(v[-1:], rows - len(v), axis=0))) for v in first)
    )
    return table, np.repeat(np.arange(len(edges), dtype=np.int32), lengths)


def _observation_rows(local, times, index, first_round):
    """Requested times in a window, their local rows (0 = start) and the next index."""
    requested = local.spec.experiment.observation_times
    stop = bisect_right(requested, float(times[-1]))
    chosen = tuple(requested[index:stop])
    rows = []
    for time in chosen:
        matches = np.flatnonzero(times == time)
        if not len(matches) or (matches[0] == 0 and not first_round):
            raise ConfigError("Observation time is not an accepted boundary of its window")
        rows.append(int(matches[0]))
    return chosen, rows, stop


def _check_refusal(plan, model, ids, times, first, bits, i, start):
    """World i's WorldRefusal for its first rejected row of this window, first[i] (a refused
    step, stage "step", or a failed device check, stage "check"); start is its checkpoint at the
    window's start, its last accepted state at window granularity."""
    row, mask = int(first[i]), int(bits[i])
    names = _unpack(mask, model.DEVICE_CHECKS)
    interval = (float(times[i][max(row - 1, 0)]), float(times[i][row]))
    if names[0] == STEP_REFUSED:
        reason = f"numerical failure on [{interval[0]}, {interval[1]}]"
    else:
        messages = "; ".join(model.device_failure_message(n) for n in names)
        reason = f"{messages} at accepted time {interval[1]}"
    return WorldRefusal(
        ids[i],
        "step" if names[0] == STEP_REFUSED else "check",
        WorldCheckError.__name__,
        f"World {ids[i]}: {reason}",
        plan.worlds[i].grid.exact_index(interval[1]),
        interval,
        names,
        start,
    )


def _failure(plan, model, ids, times, first, bits, starts=None):
    """Refuse the batch for its first failing world (refusals="batch")."""
    failing = np.flatnonzero(first >= 0)
    i = int(failing[0])
    start = None if starts is None else starts[ids[i]]
    refusal = _check_refusal(plan, model, ids, times, first, bits, i, start)
    others = f" ({len(failing) - 1} more failing worlds)" if len(failing) > 1 else ""
    error = WorldCheckError(
        f"{refusal.message}; vectorized batch refused{others}",
        world_id=refusal.world_id,
        step_index=refusal.step_index,
        time_interval=refusal.time_interval,
        checks=refusal.checks,
    )
    raise _refusing(error, refusal)


class _Round:
    """Host inputs of one round, built for each group of identical worlds once."""

    def __init__(self, plan, grids, starts, ids, observation_index, first_round):
        tick = perf_counter()
        worlds, width = len(plan.worlds), plan.width
        self.times, self.chosen, self.rows = [None] * worlds, [()] * worlds, [[]] * worlds
        self.stops, self.live = list(observation_index), [False] * worlds
        steps = np.zeros((worlds, width))
        counts = np.zeros(worlds, dtype=np.int32)
        index = np.zeros((worlds, width), dtype=np.int32)
        slots = np.full((worlds, width), plan.observation_rows, dtype=np.int32)
        origin = np.zeros(worlds, dtype=np.int64)
        tables = [None] * worlds
        for group, grid in zip(plan.groups, grids, strict=True):
            lead, local = group[0], plan.worlds[group[0]]
            times = next(grid, None)
            live = times is not None
            if not live:
                times = np.array([starts[ids[lead]].time])
            count = len(times) - 1
            if count:
                table, held = held_controls(local.spec, times, plan.control_rows)
                step = integration_steps(local.spec, times)
            else:
                table, _ = held_controls(local.spec, np.r_[times, times], plan.control_rows)
                held, step = np.zeros(0, dtype=np.int32), np.zeros(0)
            chosen, rows, stop = ((), [], observation_index[lead])
            collect_obs = plan.recording_policy is None or plan.recording_policy.tier == "forensic"
            if live and collect_obs:
                chosen, rows, stop = _observation_rows(
                    local, times, observation_index[lead], first_round
                )
            stored = [r for r in rows if r > 0]
            if collect_obs and len(stored) > plan.observation_rows:
                raise ConfigError("Window stores more observation rows than planned")
            for i in group:
                self.times[i], self.chosen[i], self.rows[i] = times, chosen, rows
                self.stops[i], self.live[i] = stop, live
                counts[i], steps[i, :count], index[i, :count] = count, step, held
                # The world's accepted steps at row 0: its window start, or its
                # final step once its clock is done (starts lag a round here).
                grid_i = plan.worlds[i].grid
                origin[i] = grid_i.exact_index(float(times[0])) if live else len(grid_i) - 1
                tables[i] = table
                for slot, row in enumerate(stored):
                    slots[i, row - 1] = slot
        self.arrays = (steps, counts, _stack(tables), index, slots, origin)
        self.observing = any(r > 0 for rows in self.rows for r in rows)
        self.seconds = perf_counter() - tick

    def mask(self, plan, positions, starts, ids):
        """The worlds at positions ride this round as finished worlds: no steps, nothing
        stored, not live (refused worlds, refusals="world"). Their group's clock is unchanged,
        so replicas of a refused world go on; the program, its shapes and the world count are
        those of the unmasked round."""
        steps, counts, _, index, slots, origin = self.arrays
        for i in positions:
            counts[i], steps[i], index[i], slots[i] = 0, 0.0, 0, plan.observation_rows
            origin[i] = len(plan.worlds[i].grid) - 1
            self.live[i], self.chosen[i], self.rows[i] = False, (), []
            self.times[i] = np.array([starts[ids[i]].time])
        self.observing = any(r > 0 for rows in self.rows for r in rows)


def _resident_host_trees(plan, starts, model):
    """Host (states, params, actives, constants, host_layouts) aligned with plan.spec.worlds.

    Deduplicates layout conversion, model.parameters and device_check_constants by object
    identity so replica cohorts build each host tree once while differing checkpoints stay
    distinct.
    """
    ids = [w.world_id for w in plan.spec.worlds]
    host_layouts = {}
    for identity in ids:
        layout = starts[identity].layout
        if id(layout) not in host_layouts:
            host_layouts[id(layout)] = type(layout)(*(np.asarray(v) for v in layout))
    layouts = [host_layouts[id(starts[i].layout)] for i in ids]
    params_cache = {}
    params = []
    for local, layout in zip(plan.worlds, layouts, strict=True):
        key = (id(local.spec), id(layout))
        if key not in params_cache:
            params_cache[key] = model.parameters(local.spec, layout)
        params.append(params_cache[key])
    constants_cache = {}
    constants = []
    for local in plan.worlds:
        key = id(local.spec)
        if key not in constants_cache:
            constants_cache[key] = model.device_check_constants(local.spec)
        constants.append(constants_cache[key])
    states = [starts[i].state for i in ids]
    actives = [layout.active for layout in layouts]
    return states, params, actives, constants, host_layouts


def _unique_groups(trees):
    """(unique trees, member index lists) grouped by object identity."""
    position, unique, members = {}, [], []
    for i, tree in enumerate(trees):
        if id(tree) not in position:
            position[id(tree)] = len(unique)
            unique.append(tree)
            members.append([])
        members[position[id(tree)]].append(i)
    return unique, members


def resident_inputs(plan, starts, model, device):
    """(state, params, active, constants, host layouts by id) for a cohort's starts.

    State leaves are always [world, ...]; cohort-identical resident leaves in (params, active,
    constants) at or above SHARED_LEAF_MIN_BYTES (for cohorts with > 1 world) are placed once
    as SharedLeaf without a world axis. Identical host objects are transferred once. Observers
    read the host layouts.
    """
    states, params, actives, constants, host_layouts = _resident_host_trees(plan, starts, model)

    def resident(trees, *, share_min_bytes):
        unique, members = _unique_groups(trees)
        return device_stack(unique, members, device, share_min_bytes=share_min_bytes)

    values = (
        resident(states, share_min_bytes=None),
        resident(params, share_min_bytes=SHARED_LEAF_MIN_BYTES),
        resident(actives, share_min_bytes=SHARED_LEAF_MIN_BYTES),
        resident(constants, share_min_bytes=SHARED_LEAF_MIN_BYTES),
    )
    jax.block_until_ready(values)
    return (*values, host_layouts)


def _grids(plan):
    """Each group's window clock (core.grid.EventGrid.windows), as the driving loop reads it."""
    return [
        plan.worlds[g[0]].grid.windows(plan.worlds[g[0]].start_step, plan.policy.window_steps)
        for g in plan.groups
    ]


def _observation_index(plan, starts, ids):
    """Each world's first requested observation at or after its start."""
    return [
        bisect_left(p.spec.experiment.observation_times, starts[i].time)
        for i, p in zip(ids, plan.worlds, strict=True)
    ]


def _first_round(plan, grids, starts, ids, observation_index):
    """The cohort's first round (its clocks advance one window)."""
    return _Round(plan, grids, starts, ids, observation_index, True)


@dataclass(frozen=True)
class WindowArguments:
    """A cohort's first window as the window program receives it (window_arguments)."""

    model: object
    # compile_window's arguments, each leaf [world, ...]: state, steps, counts, held control
    # table, control index, observation slots, first step, parameters, active mask, constants.
    args: tuple
    rows: int  # Stored observation rows per world (compile_window's rows).
    starts: Mapping[int, Checkpoint]  # Each world's start checkpoint.


def _abstract_resident(plan, starts, model, sharding):
    """resident_inputs' (state, params, active, constants) as jax.ShapeDtypeStruct leaves,
    placing nothing on the device and matching resident_inputs' SharedLeaf layout exactly."""
    states, params, actives, constants, _ = _resident_host_trees(plan, starts, model)
    count = len(plan.spec.worlds)

    def abstract_tree(trees, *, share_min_bytes):
        unique, _ = _unique_groups(trees)
        treedef, rows, shared = _shared_leaf_info(
            unique, total_worlds=count, share_min_bytes=share_min_bytes
        )
        leaves = []
        for idx, is_shared in enumerate(shared):
            first = np.asarray(rows[0][idx])
            if is_shared:
                dtype = jax.dtypes.canonicalize_dtype(first.dtype)
                leaves.append(
                    SharedLeaf(jax.ShapeDtypeStruct(first.shape, dtype, sharding=sharding))
                )
            else:
                dtype = jax.dtypes.canonicalize_dtype(
                    np.result_type(*(np.asarray(row[idx]).dtype for row in rows))
                )
                leaves.append(jax.ShapeDtypeStruct((count, *first.shape), dtype, sharding=sharding))
        return jax.tree.unflatten(treedef, leaves)

    return (
        abstract_tree(states, share_min_bytes=None),
        abstract_tree(params, share_min_bytes=SHARED_LEAF_MIN_BYTES),
        abstract_tree(actives, share_min_bytes=SHARED_LEAF_MIN_BYTES),
        abstract_tree(constants, share_min_bytes=SHARED_LEAF_MIN_BYTES),
    )


def window_arguments(plan, checkpoints=None, *, abstract=False):
    """A planned cohort's (plan_vector_windows) first window as the program receives it.

    It is built by the path's own constructors: the starts (_initial_checkpoints, which
    validates fresh starts), the first round (the driving loop's round builder) and the
    resident inputs (resident_inputs). With abstract=True every leaf is a jax.ShapeDtypeStruct
    with the device's sharding and nothing is placed on the device: the arguments for keying
    (window_key) and for compiling a probe executable (compile_window), whose key a real run's
    first launch then shares. Otherwise the leaves are device arrays, as the run's own launch
    passes them.
    """
    starts = _initial_checkpoints(plan, checkpoints)
    model = get_model(plan.spec.worlds[0].simulation.model)
    ids = [w.world_id for w in plan.spec.worlds]
    device = execution_device(plan.spec.worlds[0].simulation.execution.backend)
    first = _first_round(plan, _grids(plan), starts, ids, _observation_index(plan, starts, ids))
    if abstract:
        sharding = jax.sharding.SingleDeviceSharding(device)
        state, params, active, constants = _abstract_resident(plan, starts, model, sharding)
        rounds = jax.tree.map(
            lambda v: jax.ShapeDtypeStruct(
                np.shape(v), jax.dtypes.canonicalize_dtype(np.asarray(v).dtype), sharding=sharding
            ),
            first.arrays,
        )
    else:
        state, params, active, constants, _ = resident_inputs(plan, starts, model, device)
        rounds = jax.device_put(first.arrays, device)
    return WindowArguments(
        model,
        (state, *rounds, params, active, constants),
        plan.observation_rows,
        MappingProxyType(dict(starts)),
    )


def _iter_vector_windows(
    plan,
    checkpoints,
    refusals="batch",
    refused=None,
    *,
    viz_extractor=None,
    rotor_omega_fn=None,
    discrete_extractor=None,
    schema=None,
    defer_intermediate_endpoints=False,
):
    """The rounds of a planned vectorized run; their phases write start, completion and
    failure records (core.phases.Recorder)."""
    if plan.recording_policy is None:
        with phases.Recorder() as record:
            yield from _vector_window_rounds(plan, checkpoints, record, refusals, refused)
    else:
        with phases.Recorder() as record:
            yield from _recorded_vector_window_rounds(
                plan,
                checkpoints,
                record,
                refusals,
                refused,
                viz_extractor=viz_extractor,
                rotor_omega_fn=rotor_omega_fn,
                discrete_extractor=discrete_extractor,
                schema=schema,
                defer_intermediate_endpoints=defer_intermediate_endpoints,
            )


def _unpack_discrete_events(ev_host, ids, plan, channel_names, *, dropped=()):
    """Unpack compact device-captured discrete switch arrays into DiscreteSwitchEvent tuples."""
    ev_step, ev_chan, ev_prev, ev_next, ev_count = ev_host
    cap = ev_step.shape[1]
    events = []
    overflow = 0
    for i, wid in enumerate(ids):
        if i in dropped:
            continue
        cnt = int(ev_count[i])
        if cnt == 0:
            continue
        if cnt > cap:
            overflow += cnt - cap
        grid = plan.worlds[i].grid
        for k in range(min(cnt, cap)):
            sidx = int(ev_step[i, k])
            cidx = int(ev_chan[i, k])
            cname = channel_names[cidx] if cidx < len(channel_names) else f"channel_{cidx}"
            t_val = float(grid[sidx]) if 0 <= sidx < len(grid) else float(grid[-1])
            events.append(
                DiscreteSwitchEvent(
                    time_s=t_val,
                    channel=cname,
                    prev_code=int(ev_prev[i, k]),
                    next_code=int(ev_next[i, k]),
                    world_id=wid,
                    step_index=sidx,
                )
            )
    return tuple(events), overflow


def _hetero_world_viz_rows(origin_step, count, horizon_step, stride):
    """Local 1-based step offsets captured for one world in a heterogeneous viz window,
    always including the terminal horizon step when it does not land on a stride boundary."""
    if count <= 0:
        return []
    off = origin_step % stride
    rows = [r for r in range(1, count + 1) if (off + r) % stride == 0]
    if origin_step + count == horizon_step and (not rows or rows[-1] != count):
        rows.append(count)
    return rows


def _make_refusal_snapshot(refusal, endpoint_state, diagnostics, *, tier, ledgers_measured):
    return RefusalSnapshot(
        world_id=refusal.world_id,
        tier=tier,
        refusal=refusal,
        last_accepted_step_index=max(0, int(refusal.step_index) - 1),
        last_accepted_time_s=float(refusal.time_interval[0]),
        last_accepted_state=endpoint_state,
        diagnostics=MappingProxyType(dict(diagnostics)),
        ledgers_measured=ledgers_measured,
    )


def _recorded_vector_window_rounds(
    plan,
    checkpoints,
    record,
    refusals="batch",
    refused=None,
    *,
    viz_extractor=None,
    rotor_omega_fn=None,
    discrete_extractor=None,
    schema=None,
    defer_intermediate_endpoints=False,
):
    """4-tier recorded vectorized window loop with static device gating and async D2H overlap."""
    rec_policy = plan.recording_policy
    assert rec_policy is not None
    alone = refusals == "world"
    refused = dict(refused or {})
    started = perf_counter()
    record.start("binding", worlds=len(plan.spec.worlds))
    spec = plan.spec
    starts = _initial_checkpoints(plan, checkpoints)
    model = get_model(spec.worlds[0].simulation.model)
    ids = [w.world_id for w in spec.worlds]
    device = execution_device(spec.worlds[0].simulation.execution.backend)
    state, params, active, constants, host_layouts = resident_inputs(plan, starts, model, device)
    static_seconds = perf_counter() - started
    record.end("binding", worlds=len(ids), seconds=static_seconds)

    tier = rec_policy.tier
    run_checks = rec_policy.checks_enabled
    stride = plan.viz_stride
    viz_rows = plan.viz_rows
    viz_uniform = plan.viz_uniform
    acc_rotors = rec_policy.accumulate_rotor_phases
    cohort_horizon_steps = max(len(p.grid) - 1 for p in plan.worlds)
    cohort_end_time_s = max(float(p.grid[-1]) for p in plan.worlds)

    active_viz_extractor = None
    if tier == "viz":
        active_viz_extractor = (
            viz_extractor
            if viz_extractor is not None
            else build_state_viz_extractor(model, plan.viz_channels, schema=schema)
        )

    active_rotor_fn = None
    if acc_rotors:
        active_rotor_fn = (
            rotor_omega_fn
            if rotor_omega_fn is not None
            else getattr(model, "rotor_angular_velocities", None)
        )
        if active_rotor_fn is None:
            raise ConfigError(
                "accumulate_rotor_phases=True requires rotor_omega_fn or a model "
                "implementing rotor_angular_velocities"
            )

    active_disc_fn = (
        discrete_extractor
        if (rec_policy.capture_discrete_events and not rec_policy.is_zero_frame)
        else None
    )
    disc_names = schema.discrete_channel_names if schema is not None else ()
    max_disc_events = rec_policy.max_discrete_events_per_window if active_disc_fn is not None else 0

    grids = _grids(plan)
    observation_index = _observation_index(plan, starts, ids)
    tails = [None] * len(ids)
    executable = None

    current = _first_round(plan, grids, starts, ids, observation_index)
    if refused:
        current.mask(plan, [i for i, wid in enumerate(ids) if wid in refused], starts, ids)
    if not any(current.live):
        return

    # Initialise optional device rotor accumulator & discrete channel baseline on device
    p_axes, a_axes = _vmap_axes(params), _vmap_axes(active)
    params_u, active_u = _unwrap_shared(params), _unwrap_shared(active)
    if acc_rotors:
        ctrl0_dev = jax.device_put(jax.tree.map(lambda t: t[:, 0], current.arrays[2]), device)
        om0, rom0 = jax.vmap(active_rotor_fn, in_axes=(0, 0, p_axes, a_axes))(
            state, ctrl0_dev, params_u, active_u
        )
        rotor_state = initial_rotor_phase_state(om0, rom0)
    else:
        rotor_state = ()

    if active_disc_fn is not None:
        ctrl0_dev = jax.device_put(jax.tree.map(lambda t: t[:, 0], current.arrays[2]), device)
        d0 = jnp.asarray(
            jax.vmap(active_disc_fn, in_axes=(0, 0, p_axes, a_axes))(
                state, ctrl0_dev, params_u, active_u
            ),
            dtype=jnp.int32,
        )
        prev_discrete = d0[:, None] if d0.ndim == 1 else d0
    else:
        prev_discrete = ()

    # Optional initial t=0 viz sample (for both uniform and heterogeneous clocks, zero scan cost)
    initial_viz_frame = None
    if tier == "viz":
        init_mask = np.asarray(
            [
                1 if (wid not in refused and plan.worlds[wi].start_step % stride == 0) else 0
                for wi, wid in enumerate(ids)
            ],
            dtype=np.uint8,
        )
        if np.any(init_mask):
            if hasattr(active_viz_extractor, "extract_host_batch"):
                v0_host = active_viz_extractor.extract_host_batch(
                    [starts[wid].state for wid in ids]
                )
            else:
                ctrl0_dev = jax.device_put(
                    jax.tree.map(lambda t: t[:, 0], current.arrays[2]), device
                )
                v0_dev = jax.vmap(active_viz_extractor, in_axes=(0, 0, p_axes, a_axes))(
                    state, ctrl0_dev, params_u, active_u
                )
                v0_host = jax.device_get(v0_dev)
            p0_host = jax.device_get(rotor_state.rotor_phases_rad) if acc_rotors else None
            r0_host = jax.device_get(rotor_state.body_roll_rad) if acc_rotors else None
            initial_viz_frame = (v0_host, p0_host, r0_host, init_mask[None, :])

    static_kw = {
        "rows": plan.observation_rows if tier == "forensic" else 0,
        "record_tier": tier,
        "run_checks": run_checks,
        "viz_stride": stride,
        "viz_rows": viz_rows,
        "viz_uniform": viz_uniform,
        "viz_extractor": active_viz_extractor,
        "accumulate_rotor_phases": acc_rotors,
        "rotor_omega_fn": active_rotor_fn,
        "discrete_extractor": active_disc_fn,
        "max_discrete_events": max_disc_events,
    }

    def _first_live_index(rnd) -> int:
        for i, is_live in enumerate(rnd.live):
            if is_live:
                return i
        return 0

    def _viz_arg_for_round(rnd):
        if tier != "viz":
            return jnp.int32(0)
        origin = rnd.arrays[5]
        if viz_uniform:
            ref_i = _first_live_index(rnd)
            return np.int32(int(origin[ref_i]) % stride)
        worlds_n = len(ids)
        vslots = np.full((worlds_n, plan.width), viz_rows, dtype=np.int32)
        for wi in range(worlds_n):
            if not rnd.live[wi]:
                continue
            horizon_wi = len(plan.worlds[wi].grid) - 1
            rows_w = _hetero_world_viz_rows(
                int(origin[wi]), int(rnd.arrays[1][wi]), horizon_wi, stride
            )
            for slot_k, r in enumerate(rows_w):
                vslots[wi, r - 1] = slot_k
        return vslots

    def launch(rnd, cur_state, cur_rotor, cur_disc):
        nonlocal executable
        viz_arg = jax.device_put(_viz_arg_for_round(rnd), device)
        args = (
            cur_state,
            *jax.device_put(rnd.arrays, device),
            params,
            active,
            constants,
            viz_arg,
            cur_rotor,
            cur_disc,
        )
        compile_seconds, memory = 0.0, None
        if executable is None:
            record.start("compile")
            executable, compile_seconds, memory = _compile_recorded_window(model, args, static_kw)
            record.end("compile", seconds=compile_seconds)
            needed = memory and sum(
                memory[k]
                for k in ("argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes")
            )
            if needed and needed > spec.max_working_bytes:
                raise MemoryRefusal(
                    f"Compiled vectorized window needs {needed} bytes, above batch "
                    f"max_working_bytes ({spec.max_working_bytes})",
                    required_bytes=needed,
                    limit_bytes=spec.max_working_bytes,
                    stage="compiled",
                )
        launched_at = perf_counter()
        return executable(*args), launched_at, compile_seconds, memory

    def masked():
        return [i for i, identity in enumerate(ids) if identity in refused]

    outputs, launched, compile_seconds, memory = launch(current, state, rotor_state, prev_discrete)
    round_index, dropped = 0, set()
    refusal_snapshots = {}
    while current is not None:
        name = "first_window" if round_index == 0 else "window"
        record.start(name, debug=round_index > 0, index=round_index)
        final, first, bits, maxima, stored, viz_out, next_rotor, next_ev = outputs
        waiting = perf_counter()
        if run_checks:
            first_h, bits_h, maxima_h = jax.device_get((first, bits, maxima))
        else:
            first_h, bits_h = jax.device_get((first, bits))
            maxima_h = np.zeros((len(ids), 0), dtype=np.float64)
        execute_seconds = perf_counter() - launched
        device_wait_seconds = perf_counter() - waiting
        record.end(
            name,
            debug=round_index > 0,
            index=round_index,
            execute_seconds=execute_seconds,
            steps=int(current.arrays[1].sum()),
        )

        # Handle refusals & capture failure-instant snapshots regardless of tier
        failed_indices = list(map(int, np.flatnonzero(first_h >= 0)))
        if failed_indices and not alone:
            fail_endpoint = jax.device_get(final) if rec_policy.capture_refusal_snapshot else None
            i0 = failed_indices[0]
            refusal = _check_refusal(
                plan, model, ids, current.times, first_h, bits_h, i0, starts[ids[i0]]
            )
            others = (
                f" ({len(failed_indices) - 1} more failing worlds)"
                if len(failed_indices) > 1
                else ""
            )
            error = WorldCheckError(
                f"{refusal.message}; vectorized batch refused{others}",
                world_id=refusal.world_id,
                step_index=refusal.step_index,
                time_interval=refusal.time_interval,
                checks=refusal.checks,
            )
            if fail_endpoint is not None:
                diag_i0 = (
                    dict(zip(model.DEVICE_DIAGNOSTICS, map(float, maxima_h[i0]), strict=True))
                    if run_checks
                    else {}
                )
                error.refusal_snapshot = _make_refusal_snapshot(
                    refusal,
                    model.STATE_TYPE(*(v[i0] for v in fail_endpoint)),
                    diag_i0,
                    tier=tier,
                    ledgers_measured=run_checks,
                )
            raise _refusing(error, refusal)

        new_world_refusals = []
        if alone and failed_indices:
            for i in failed_indices:
                if current.live[i] and i not in dropped and ids[i] not in refused:
                    ref_rec = _check_refusal(
                        plan, model, ids, current.times, first_h, bits_h, i, starts[ids[i]]
                    )
                    refused[ids[i]] = ref_rec
                    dropped.add(i)
                    new_world_refusals.append((i, ref_rec))

        state = final
        rotor_state = next_rotor
        prev_discrete = next_ev[5] if active_disc_fn is not None else ()

        following = _Round(plan, grids, starts, ids, current.stops, False)
        if refused:
            following.mask(plan, masked(), starts, ids)
        if not any(following.live):
            following = None
        elif rec_policy.async_d2h:
            # Overlap next window GPU compute with host extraction of compact viz/endpoint rows
            next_outputs, next_launched, _, _ = launch(
                following, state, rotor_state, prev_discrete
            )

        transfer_started = perf_counter()
        skip_endpoint_transfer = (
            defer_intermediate_endpoints
            and following is not None
            and rec_policy.tier != "forensic"
            and not alone
        )
        endpoint = None if skip_endpoint_transfer else jax.device_get(final)
        observed = (
            jax.device_get(stored)
            if (tier == "forensic" and current.observing)
            else None
        )

        # Compact decimated viz transfer (ONLY populated rows!)
        viz_chunk = None
        viz_transfer_bytes = 0
        disc_events = ()
        disc_overflow = 0
        if active_disc_fn is not None:
            ev_host = jax.device_get(next_ev[:5])
            viz_transfer_bytes += sum(int(np.asarray(a).nbytes) for a in ev_host)
            disc_events, disc_overflow = _unpack_discrete_events(
                ev_host, ids, plan, disc_names, dropped=dropped
            )

        if tier == "viz":
            v_bufs, v_valid, p_buf, r_buf = viz_out
            origin = current.arrays[5]
            if viz_uniform:
                ref_i = _first_live_index(current)
                ref_origin = int(origin[ref_i])
                off0 = ref_origin % stride
                max_cnt = int(current.arrays[1][ref_i])
                n_pop = (off0 + max_cnt) // stride
                if n_pop > 0:
                    v_slice = (
                        v_bufs
                        if n_pop == viz_rows
                        else jax.tree.map(lambda b, n=n_pop: b[:n], v_bufs)
                    )
                    vv_slice = v_valid if n_pop == viz_rows else v_valid[:n_pop]
                    if acc_rotors:
                        p_slice = p_buf if n_pop == viz_rows else p_buf[:n_pop]
                        r_slice = r_buf if n_pop == viz_rows else r_buf[:n_pop]
                        vb_h, vv_h, pb_h, rb_h = jax.device_get(
                            (v_slice, vv_slice, p_slice, r_slice)
                        )
                    else:
                        vb_h, vv_h = jax.device_get((v_slice, vv_slice))
                        pb_h, rb_h = None, None
                    vv_h = np.asarray(vv_h, dtype=np.uint8).copy()
                    for wi in dropped:
                        vv_h[:, wi] = 0
                else:
                    vb_h = None
                    vv_h = np.zeros((0, len(ids)), dtype=np.uint8)
                    pb_h = None
                    rb_h = None
                local_rows = [k * stride - off0 for k in range(1, n_pop + 1)]
                ref_times = current.times[ref_i]
                t_list = [float(ref_times[min(r, len(ref_times) - 1)]) for r in local_rows]
                s_list = [ref_origin + r for r in local_rows]
                if round_index == 0 and initial_viz_frame is not None:
                    v0_h, p0_h, r0_h, v0_valid = initial_viz_frame
                    v0_valid = np.asarray(v0_valid, dtype=np.uint8).copy()
                    for wi in dropped:
                        if int(first_h[wi]) == 0:
                            v0_valid[:, wi] = 0
                    t_arr = np.asarray([float(ref_times[0]), *t_list], dtype=np.float64)
                    s_arr = np.asarray([ref_origin, *s_list], dtype=np.int64)
                    vv_arr = np.concatenate([v0_valid, vv_h], axis=0)
                    if vb_h is None:
                        ch_h = {k: np.asarray(v0_h[k])[None] for k in v0_h}
                    else:
                        ch_h = {
                            k: np.concatenate(
                                [np.asarray(v0_h[k])[None], np.asarray(vb_h[k])], axis=0
                            )
                            for k in v0_h
                        }
                    if acc_rotors:
                        p_arr = (
                            np.asarray(p0_h)[None]
                            if pb_h is None
                            else np.concatenate([np.asarray(p0_h)[None], np.asarray(pb_h)], axis=0)
                        )
                        r_arr = (
                            np.asarray(r0_h)[None]
                            if rb_h is None
                            else np.concatenate([np.asarray(r0_h)[None], np.asarray(rb_h)], axis=0)
                        )
                    else:
                        p_arr, r_arr = None, None
                else:
                    t_arr = np.asarray(t_list, dtype=np.float64)
                    s_arr = np.asarray(s_list, dtype=np.int64)
                    vv_arr = np.asarray(vv_h, dtype=np.uint8)
                    ch_h = {} if vb_h is None else {k: np.asarray(v) for k, v in vb_h.items()}
                    p_arr = None if pb_h is None else np.asarray(pb_h)
                    r_arr = None if rb_h is None else np.asarray(rb_h)
                ref_end_step = ref_origin + max_cnt
                ref_horizon_step = len(plan.worlds[ref_i].grid) - 1
                need_terminal = ref_end_step == ref_horizon_step and (
                    s_arr.size == 0 or int(s_arr[-1]) != ref_end_step
                )
                if need_terminal:
                    term_valid = np.asarray(
                        [
                            1 if (current.live[wi] and wi not in dropped) else 0
                            for wi in range(len(ids))
                        ],
                        dtype=np.uint8,
                    )[None, :]
                    if hasattr(active_viz_extractor, "extract_host_batch"):
                        term_ep = endpoint if endpoint is not None else jax.device_get(final)
                        vt_h = active_viz_extractor.extract_host_batch(
                            [model.STATE_TYPE(*(v[wi] for v in term_ep)) for wi in range(len(ids))]
                        )
                    else:
                        last_ctrl_idx = [
                            int(current.arrays[3][wi, int(current.arrays[1][wi]) - 1])
                            if int(current.arrays[1][wi]) > 0
                            else 0
                            for wi in range(len(ids))
                        ]
                        last_ctrl_host = jax.tree.map(
                            lambda t, ctrl_idx=last_ctrl_idx: np.stack(
                                [t[wi, ctrl_idx[wi]] for wi in range(len(ids))], axis=0
                            ),
                            current.arrays[2],
                        )
                        last_ctrl_dev = jax.device_put(last_ctrl_host, device)
                        vt_dev = jax.vmap(active_viz_extractor, in_axes=(0, 0, p_axes, a_axes))(
                            final, last_ctrl_dev, params_u, active_u
                        )
                        vt_h = jax.device_get(vt_dev)
                        viz_transfer_bytes += sum(
                            int(np.asarray(v).nbytes) for v in vt_h.values()
                        )
                    if acc_rotors:
                        pt_h, rt_h = jax.device_get(
                            (next_rotor.rotor_phases_rad, next_rotor.body_roll_rad)
                        )
                        viz_transfer_bytes += int(np.asarray(pt_h).nbytes) + int(
                            np.asarray(rt_h).nbytes
                        )
                    else:
                        pt_h, rt_h = None, None
                    t_arr = np.concatenate(
                        [t_arr, np.asarray([float(ref_times[-1])], dtype=np.float64)], axis=0
                    )
                    s_arr = np.concatenate(
                        [s_arr, np.asarray([ref_end_step], dtype=np.int64)], axis=0
                    )
                    vv_arr = np.concatenate([vv_arr, term_valid], axis=0)
                    if not ch_h:
                        ch_h = {k: np.asarray(vt_h[k])[None] for k in vt_h}
                    else:
                        ch_h = {
                            k: np.concatenate([ch_h[k], np.asarray(vt_h[k])[None]], axis=0)
                            for k in ch_h
                        }
                    if acc_rotors:
                        p_arr = (
                            np.asarray(pt_h)[None]
                            if p_arr is None
                            else np.concatenate([p_arr, np.asarray(pt_h)[None]], axis=0)
                        )
                        r_arr = (
                            np.asarray(rt_h)[None]
                            if r_arr is None
                            else np.concatenate([r_arr, np.asarray(rt_h)[None]], axis=0)
                        )
            else:
                # Heterogeneous layout [worlds, viz_rows, ...] -> [viz_rows, worlds, ...]
                if acc_rotors:
                    vb_h, vv_h, pb_h, rb_h = jax.device_get((v_bufs, v_valid, p_buf, r_buf))
                else:
                    vb_h, vv_h = jax.device_get((v_bufs, v_valid))
                    pb_h, rb_h = None, None
                vv_full = np.swapaxes(np.asarray(vv_h, dtype=np.uint8), 0, 1).copy()
                for wi in dropped:
                    vv_full[:, wi] = 0
                rows_by_world = []
                n_used = 0
                for wi in range(len(ids)):
                    if not current.live[wi] or wi in dropped:
                        rows_by_world.append([])
                        continue
                    horizon_wi = len(plan.worlds[wi].grid) - 1
                    rows_w = _hetero_world_viz_rows(
                        int(origin[wi]), int(current.arrays[1][wi]), horizon_wi, stride
                    )
                    rows_by_world.append(rows_w)
                    n_used = max(n_used, len(rows_w))
                vv_arr = vv_full[:n_used]
                ch_h = {
                    k: np.swapaxes(np.asarray(v), 0, 1)[:n_used] for k, v in vb_h.items()
                }
                p_arr = None if pb_h is None else np.swapaxes(np.asarray(pb_h), 0, 1)[:n_used]
                r_arr = None if rb_h is None else np.swapaxes(np.asarray(rb_h), 0, 1)[:n_used]
                t_mat = np.zeros((n_used, len(ids)), dtype=np.float64)
                s_mat = np.zeros((n_used, len(ids)), dtype=np.int64)
                for wi, rows_w in enumerate(rows_by_world):
                    for k_idx, r in enumerate(rows_w[:n_used]):
                        t_mat[k_idx, wi] = float(current.times[wi][r])
                        s_mat[k_idx, wi] = int(origin[wi]) + r
                if round_index == 0 and initial_viz_frame is not None:
                    v0_h, p0_h, r0_h, v0_valid = initial_viz_frame
                    v0_valid = np.asarray(v0_valid, dtype=np.uint8).copy()
                    for wi in dropped:
                        if int(first_h[wi]) == 0:
                            v0_valid[:, wi] = 0
                    t0_row = np.asarray(
                        [float(current.times[wi][0]) for wi in range(len(ids))], dtype=np.float64
                    )[None, :]
                    s0_row = np.asarray(
                        [int(origin[wi]) for wi in range(len(ids))], dtype=np.int64
                    )[None, :]
                    t_arr = np.concatenate([t0_row, t_mat], axis=0)
                    s_arr = np.concatenate([s0_row, s_mat], axis=0)
                    vv_arr = np.concatenate([v0_valid, vv_arr], axis=0)
                    ch_h = {
                        k: np.concatenate([np.asarray(v0_h[k])[None], ch_h[k]], axis=0)
                        for k in v0_h
                    }
                    if acc_rotors:
                        p_arr = np.concatenate([np.asarray(p0_h)[None], p_arr], axis=0)
                        r_arr = np.concatenate([np.asarray(r0_h)[None], r_arr], axis=0)
                else:
                    t_arr, s_arr = t_mat, s_mat

            if vb_h is not None:
                viz_transfer_bytes += sum(int(np.asarray(v).nbytes) for v in vb_h.values())
            viz_transfer_bytes += int(vv_h.nbytes)
            if acc_rotors and pb_h is not None:
                viz_transfer_bytes += int(np.asarray(pb_h).nbytes) + int(np.asarray(rb_h).nbytes)

            for arr in (t_arr, s_arr, vv_arr, *ch_h.values()):
                arr.setflags(write=False)
            if p_arr is not None:
                p_arr.setflags(write=False)
            if r_arr is not None:
                r_arr.setflags(write=False)
            viz_chunk = VizWindowChunk(
                window_index=round_index,
                world_ids=tuple(ids),
                times=t_arr,
                step_indices=s_arr,
                valid=vv_arr,
                channels=MappingProxyType(ch_h),
                rotor_phases_rad=p_arr,
                body_roll_rad=r_arr,
                rotor_phase_origin="simulated",
                discrete_events=disc_events,
                discrete_event_overflow=disc_overflow,
                transfer_bytes=viz_transfer_bytes,
                simulation_end_time_s=cohort_end_time_s,
                horizon_steps=cohort_horizon_steps,
            )

        if following is not None and not rec_policy.async_d2h:
            next_outputs, next_launched, _, _ = launch(
                following, state, rotor_state, prev_discrete
            )

        transfer_seconds = perf_counter() - transfer_started
        analysis_started = perf_counter()

        if new_world_refusals and rec_policy.capture_refusal_snapshot and endpoint is not None:
            for i, ref_rec in new_world_refusals:
                diag_i = (
                    dict(zip(model.DEVICE_DIAGNOSTICS, map(float, maxima_h[i]), strict=True))
                    if run_checks
                    else {}
                )
                refusal_snapshots[ids[i]] = _make_refusal_snapshot(
                    ref_rec,
                    model.STATE_TYPE(*(v[i] for v in endpoint)),
                    diag_i,
                    tier=tier,
                    ledgers_measured=run_checks,
                )

        endings, observations, diagnostics = dict(starts), {}, {}
        lagged = set()
        for i, identity in enumerate(ids):
            if not current.live[i] or i in dropped:
                continue
            local, times, start = plan.worlds[i], current.times[i], starts[identity]
            if endpoint is not None:
                end_time = float(times[-1])
                endings[identity] = Checkpoint(
                    model.STATE_TYPE(*(v[i] for v in endpoint)),
                    start.layout,
                    end_time,
                    local.grid.exact_index(end_time),
                    event_index(local.spec, end_time),
                )
            else:
                endings[identity] = start
            diagnostics[identity] = (
                dict(zip(model.DEVICE_DIAGNOSTICS, map(float, maxima_h[i]), strict=True))
                if run_checks
                else {}
            )
            if tier == "forensic" and current.chosen[i]:
                slot_map = {row: k for k, row in enumerate(r for r in current.rows[i] if r > 0)}
                samples = [
                    [np.asarray(v) for v in start.state]
                    if row == 0
                    else [v[i, slot_map[row]] for v in observed]
                    for row in current.rows[i]
                ]
                history = model.STATE_TYPE(*(np.stack(v) for v in zip(*samples, strict=True)))
                try:
                    found = model.observe_history(
                        np.asarray(current.chosen[i], dtype=np.float64),
                        history,
                        host_layouts[id(start.layout)],
                        list(current.chosen[i]),
                        local.spec,
                    )
                    tails[i] = _observation_tail(model, local.spec, found, tails[i], local.grid)
                except (ConfigError, NumericalError) as exc:
                    message = f"World {identity}: {exc}"
                    refusal = WorldRefusal(
                        identity, "observation", type(exc).__name__, message, checkpoint=start
                    )
                    if not alone:
                        error = type(exc)(f"{message}; vectorized batch refused")
                        raise _refusing(error, refusal) from exc
                    refused[identity] = refusal
                    endings[identity] = start
                    del diagnostics[identity]
                    lagged.add(i)
                    continue
                observations[identity] = found

        if endpoint is not None:
            for value in endpoint:
                value.setflags(write=False)

        rec_res = rec_policy.provenance_summary(
            model.DEVICE_CHECKS,
            dt=plan.worlds[0].spec.execution.dt,
            selected_channels=plan.viz_channels if tier == "viz" else None,
        )
        rec_res["viz_frames"] = 0 if viz_chunk is None else int(viz_chunk.times.shape[0])
        rec_res["viz_transfer_bytes"] = viz_transfer_bytes
        rec_res["discrete_event_count"] = len(disc_events)
        rec_res["discrete_event_overflow"] = disc_overflow
        rec_res["simulation_end_time_s"] = cohort_end_time_s
        rec_res["horizon_steps"] = cohort_horizon_steps

        timings = {
            "static_preparation_seconds": static_seconds if round_index == 0 else 0.0,
            "window_preparation_seconds": current.seconds,
            "compile_seconds": compile_seconds,
            "execute_seconds": execute_seconds,
            "device_wait_seconds": device_wait_seconds,
            "host_transfer_seconds": transfer_seconds,
            "analysis_seconds": perf_counter() - analysis_started,
        }
        resources = {
            "padded_step_slots": len(ids) * plan.width,
            "executed_world_steps": int(current.arrays[1].sum()),
            "summary_transfer_bytes": int(
                first_h.nbytes + bits_h.nbytes + (maxima_h.nbytes if run_checks else 0)
            ),
            "endpoint_transfer_bytes": 0 if endpoint is None else _array_bytes(endpoint),
            "observation_transfer_bytes": 0 if observed is None else _array_bytes(observed),
            "viz_transfer_bytes": viz_transfer_bytes,
            "compiled_memory_analysis": memory,
            "recording": rec_res,
        }
        if viz_chunk is not None:
            resources["viz_telemetry"] = viz_chunk
        if active_disc_fn is not None:
            resources["discrete_events"] = disc_events
            resources["discrete_event_overflow"] = disc_overflow
        if refusal_snapshots:
            resources["refusal_snapshots"] = MappingProxyType(dict(refusal_snapshots))

        starts = endings
        yield VectorWindow(
            round_index,
            spec,
            MappingProxyType(observations),
            MappingProxyType(diagnostics),
            MappingProxyType(endings),
            timings,
            resources,
            MappingProxyType(dict(refused)),
        )
        round_index += 1
        current, compile_seconds, memory = following, 0.0, None
        dropped = lagged
        if following is not None:
            outputs, launched = next_outputs, next_launched


def _vector_window_rounds(plan, checkpoints, record, refusals="batch", refused=None):
    alone = refusals == "world"
    refused = dict(refused or {})  # World ID -> WorldRefusal (refusals="world").
    started = perf_counter()
    record.start("binding", worlds=len(plan.spec.worlds))
    spec = plan.spec
    starts = _initial_checkpoints(plan, checkpoints)
    model = get_model(spec.worlds[0].simulation.model)
    ids = [w.world_id for w in spec.worlds]
    device = execution_device(spec.worlds[0].simulation.execution.backend)
    state, params, active, constants, host_layouts = resident_inputs(plan, starts, model, device)
    static_seconds = perf_counter() - started
    record.end("binding", worlds=len(ids), seconds=static_seconds)
    grids = _grids(plan)
    observation_index = _observation_index(plan, starts, ids)
    tails = [None] * len(ids)
    executable = None

    def launch(current):
        nonlocal executable
        args = (state, *jax.device_put(current.arrays, device), params, active, constants)
        compile_seconds, memory = 0.0, None
        if executable is None:
            record.start("compile")
            executable, compile_seconds, memory = compile_window(model, args, plan.observation_rows)
            record.end("compile", seconds=compile_seconds)
            needed = memory and sum(
                memory[k]
                for k in ("argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes")
            )
            if needed and needed > spec.max_working_bytes:
                raise MemoryRefusal(
                    f"Compiled vectorized window needs {needed} bytes, above batch "
                    f"max_working_bytes ({spec.max_working_bytes})",
                    required_bytes=needed,
                    limit_bytes=spec.max_working_bytes,
                    stage="compiled",
                )
        return executable(*args), perf_counter(), compile_seconds, memory

    def masked():
        return [i for i, identity in enumerate(ids) if identity in refused]

    current = _first_round(plan, grids, starts, ids, observation_index)
    if refused:
        current.mask(plan, masked(), starts, ids)
    if not any(current.live):
        return
    outputs, launched, compile_seconds, memory = launch(current)
    # dropped: worlds whose outputs of the current window are discarded, being refused in it or,
    # by their observations, in the window before (the device already ran this one for them).
    round_index, dropped = 0, set()
    while current is not None:
        name = "first_window" if round_index == 0 else "window"
        record.start(name, debug=round_index > 0, index=round_index)
        final, first, bits, maxima, stored = outputs
        waiting = perf_counter()
        first, bits, maxima = jax.device_get((first, bits, maxima))
        execute_seconds = perf_counter() - launched
        # The host's wait alone: window k + 1 runs while the host finishes window k, so
        # execute_seconds (launch to summary) also covers that host work.
        device_wait_seconds = perf_counter() - waiting
        record.end(
            name,
            debug=round_index > 0,
            index=round_index,
            execute_seconds=execute_seconds,
            steps=int(current.arrays[1].sum()),
        )
        if alone:  # Each failing world alone, at window granularity; the others go on.
            for i in map(int, np.flatnonzero(first >= 0)):
                if current.live[i] and i not in dropped and ids[i] not in refused:
                    refused[ids[i]] = _check_refusal(
                        plan, model, ids, current.times, first, bits, i, starts[ids[i]]
                    )
                    dropped.add(i)
        elif np.any(first >= 0):
            _failure(plan, model, ids, current.times, first, bits, starts)
        state = final
        following = _Round(plan, grids, starts, ids, current.stops, False)
        if refused:
            following.mask(plan, masked(), starts, ids)
        if not any(following.live):
            following = None
        else:  # The device runs the next window while the host finishes this one.
            next_outputs, next_launched, _, _ = launch(following)
        transfer_started = perf_counter()
        endpoint = jax.device_get(final)
        observed = jax.device_get(stored) if current.observing else None
        transfer_seconds = perf_counter() - transfer_started
        analysis_started = perf_counter()
        endings, observations, diagnostics = dict(starts), {}, {}
        lagged = set()
        for i, identity in enumerate(ids):
            if not current.live[i] or i in dropped:
                continue
            local, times, start = plan.worlds[i], current.times[i], starts[identity]
            endings[identity] = Checkpoint(
                model.STATE_TYPE(*(v[i] for v in endpoint)),
                start.layout,
                float(times[-1]),
                start.step_index + len(times) - 1,
                event_index(local.spec, float(times[-1])),
            )
            diagnostics[identity] = dict(
                zip(model.DEVICE_DIAGNOSTICS, map(float, maxima[i]), strict=True)
            )
            if current.chosen[i]:
                slot = {row: k for k, row in enumerate(r for r in current.rows[i] if r > 0)}
                samples = [
                    [np.asarray(v) for v in start.state]
                    if row == 0
                    else [v[i, slot[row]] for v in observed]
                    for row in current.rows[i]
                ]
                history = model.STATE_TYPE(*(np.stack(v) for v in zip(*samples, strict=True)))
                try:
                    found = model.observe_history(
                        np.asarray(current.chosen[i], dtype=np.float64),
                        history,
                        host_layouts[id(start.layout)],
                        list(current.chosen[i]),
                        local.spec,
                    )
                    tails[i] = _observation_tail(model, local.spec, found, tails[i], local.grid)
                except (ConfigError, NumericalError) as exc:
                    message = f"World {identity}: {exc}"
                    refusal = WorldRefusal(
                        identity, "observation", type(exc).__name__, message, checkpoint=start
                    )
                    if not alone:
                        error = type(exc)(f"{message}; vectorized batch refused")
                        raise _refusing(error, refusal) from exc
                    # Refused alone: nothing of this window is accepted for it, and its next
                    # window (already running) is discarded.
                    refused[identity] = refusal
                    endings[identity] = start
                    del diagnostics[identity]
                    lagged.add(i)
                    continue
                observations[identity] = found
        for value in endpoint:
            value.setflags(write=False)
        timings = {
            "static_preparation_seconds": static_seconds if round_index == 0 else 0.0,
            "window_preparation_seconds": current.seconds,
            "compile_seconds": compile_seconds,
            "execute_seconds": execute_seconds,
            "device_wait_seconds": device_wait_seconds,
            "host_transfer_seconds": transfer_seconds,
            "analysis_seconds": perf_counter() - analysis_started,
        }
        resources = {
            "padded_step_slots": len(ids) * plan.width,
            "executed_world_steps": int(current.arrays[1].sum()),
            "summary_transfer_bytes": int(first.nbytes + bits.nbytes + maxima.nbytes),
            "endpoint_transfer_bytes": _array_bytes(endpoint),
            "observation_transfer_bytes": 0 if observed is None else _array_bytes(observed),
            "compiled_memory_analysis": memory,
        }
        starts = endings
        yield VectorWindow(
            round_index,
            spec,
            MappingProxyType(observations),
            MappingProxyType(diagnostics),
            MappingProxyType(endings),
            timings,
            resources,
            MappingProxyType(dict(refused)),
        )
        round_index += 1
        current, compile_seconds, memory = following, 0.0, None
        dropped = lagged
        if following is not None:
            outputs, launched = next_outputs, next_launched


def _refusal_mode(spec, refusals, refused):
    if refusals not in REFUSALS:
        raise ConfigError("refusals must be batch or world")
    if refused is None or (isinstance(refused, Mapping) and not refused):
        return
    if refusals != "world":
        raise ConfigError('Carried refusals require refusals="world"')
    ids = {w.world_id for w in spec.worlds}
    if not isinstance(refused, Mapping) or any(
        identity not in ids or type(value) is not WorldRefusal or value.world_id != identity
        for identity, value in refused.items()
    ):
        raise ConfigError("Carried refusals must map the cohort's world IDs to their WorldRefusal")


def iter_vector_windows(
    spec,
    policy=DEFAULT_POLICY,
    checkpoints=None,
    *,
    refusals="batch",
    refused=None,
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
    discrete_extractor=None,
    schema=None,
):
    """Yield only wholly checked rounds; preflight runs before the iterator returns.

    refusals="batch" (default): the first failing world refuses the batch, raising its
    WorldCheckError (a refused step or device check) or its observer's error; nothing of that
    window is accepted for any world. refusals="world": every failing world is refused alone and
    the others go on; each VectorWindow's refusals hold the refusals so far. A refused world's
    last accepted state is at window granularity: its checkpoint at the start of the refusing
    window, which its record carries and its entry in checkpoints keeps. A world refused by its
    host observations in window k has already run window k + 1, whose outputs for it are
    discarded. refused: refusals carried across a resume (refusals="world"); those worlds ride
    masked from the first round, so the world count and the executable stay those of the run.
    The round builder's own refusals mid-run (held-control segments and observation rows that a
    later window cannot hold, for a definition the plan admitted) are cohort-level: they carry
    no record and end the run in either mode.
    """
    _refusal_mode(spec, refusals, refused)
    blas_threads.require_pinned("iter_vector_windows")  # D190.
    plan = plan_vector_windows(
        spec,
        policy,
        checkpoints,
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
    return _iter_vector_windows(
        plan,
        checkpoints,
        refusals,
        refused,
        viz_extractor=viz_extractor,
        rotor_omega_fn=rotor_omega_fn,
        discrete_extractor=discrete_extractor,
        schema=schema,
    )


def run_vector_windowed(
    spec,
    policy=DEFAULT_POLICY,
    checkpoints=None,
    *,
    sink=None,
    refusals="batch",
    refused=None,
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
    discrete_extractor=None,
    schema=None,
    collect_viz=True,
):
    """Vectorized counterpart of batch_windows.run_batch_windowed (same result type).

    refusals and refused as for iter_vector_windows. With refusals="world" the result's worlds
    hold the completed worlds and its refusals every refused world (WorldRefusal, with its last
    accepted checkpoint at the start of its refusing window).

    Legacy callers omitting recording/tier/recording_policy execute the exact 0-diff legacy path.
    Explicit recording="off"|"viz"|"full" or tier="endpoint"|"study"|"viz"|"forensic" activates
    the statically-gated 4-tier GPU recording engine.
    """
    if sink is not None and not callable(sink):
        raise ConfigError("Vector window sink must be callable")
    _refusal_mode(spec, refusals, refused)
    blas_threads.require_pinned("run_vector_windowed")  # D190.
    started = perf_counter()
    plan = plan_vector_windows(
        spec,
        policy,
        checkpoints,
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
    preflight = perf_counter() - started
    diagnostics = {w.world_id: {} for w in plan.spec.worlds}
    observations = {i: 0 for i in diagnostics}
    windows = {i: 0 for i in diagnostics}
    timings, peaks = {}, {}
    executed = padded = rounds = 0
    sink_seconds, memory, endings = 0.0, None, None
    gone = MappingProxyType(dict(refused or {}))
    viz_chunks = []
    all_disc_events = []
    saw_disc_stream = False
    total_viz_bytes = 0
    total_disc_events = 0
    total_disc_overflow = 0
    last_recording_meta = None
    refusal_snapshots = {}
    defer_ep = (
        sink is None
        and plan.recording_policy is not None
        and plan.recording_policy.tier != "forensic"
        and refusals == "batch"
        and len({p.window_count for p in plan.worlds}) == 1
    )
    for window in _iter_vector_windows(
        plan,
        checkpoints,
        refusals,
        refused,
        viz_extractor=viz_extractor,
        rotor_omega_fn=rotor_omega_fn,
        discrete_extractor=discrete_extractor,
        schema=schema,
        defer_intermediate_endpoints=defer_ep,
    ):
        for identity, values in window.diagnostics.items():
            if values:
                merge_diagnostics(diagnostics[identity], values)
            windows[identity] += 1
        for identity, found in window.observations.items():
            observations[identity] += len(found.times)
        for name, value in window.timings.items():
            timings[name] = timings.get(name, 0.0) + value
        executed += window.resources["executed_world_steps"]
        padded += window.resources["padded_step_slots"]
        memory = window.resources["compiled_memory_analysis"] or memory
        for name in ("summary_transfer_bytes", "endpoint_transfer_bytes"):
            peaks[name] = max(peaks.get(name, 0), window.resources[name])
        peaks["observation_transfer_bytes"] = max(
            peaks.get("observation_transfer_bytes", 0),
            window.resources["observation_transfer_bytes"],
        )
        if "viz_transfer_bytes" in window.resources:
            vbytes = window.resources["viz_transfer_bytes"]
            total_viz_bytes += vbytes
            peaks["viz_transfer_bytes"] = max(peaks.get("viz_transfer_bytes", 0), vbytes)
        if "recording" in window.resources:
            last_recording_meta = dict(window.resources["recording"])
            total_disc_events += int(last_recording_meta.get("discrete_event_count", 0))
            total_disc_overflow += int(last_recording_meta.get("discrete_event_overflow", 0))
        if collect_viz and "viz_telemetry" in window.resources:
            viz_chunks.append(window.resources["viz_telemetry"])
        if "discrete_events" in window.resources:
            saw_disc_stream = True
            all_disc_events.extend(window.resources["discrete_events"])
        if "refusal_snapshots" in window.resources:
            refusal_snapshots.update(window.resources["refusal_snapshots"])
        if sink is not None:
            before = perf_counter()
            sink(window)
            sink_seconds += perf_counter() - before
        endings, gone = window.checkpoints, window.refusals
        rounds += 1
    worlds = {}
    rec_world_meta = (
        {"recording": last_recording_meta}
        if last_recording_meta is not None
        else {}
    )
    for world, local in zip(plan.spec.worlds, plan.worlds, strict=True):
        identity = world.world_id
        if identity in gone:
            continue
        worlds[identity] = WindowedResult(
            local.spec,
            plan.policy,
            endings[identity],
            local.start_step,
            local.grid[local.start_step],
            diagnostics[identity],
            {},
            {
                "windows": windows[identity],
                "validated_observations": observations[identity],
                "executed_steps": endings[identity].step_index - local.start_step,
            }
            | rec_world_meta,
        )
    device = execution_device(plan.spec.worlds[0].simulation.execution.backend)
    stats = device.memory_stats() if device.platform == "gpu" else None
    extra_resources = {}
    if plan.recording_policy is not None:
        viz_traj = concat_viz_chunks(viz_chunks) if (collect_viz and viz_chunks) else None
        if last_recording_meta is not None:
            last_recording_meta["viz_frames"] = 0 if viz_traj is None else viz_traj.frame_count
            last_recording_meta["total_viz_transfer_bytes"] = total_viz_bytes
            last_recording_meta["discrete_event_count"] = total_disc_events
            last_recording_meta["discrete_event_overflow"] = total_disc_overflow
            if gone:
                last_recording_meta["refused_world_ids"] = [
                    w.world_id for w in plan.spec.worlds if w.world_id in gone
                ]
                last_recording_meta["refused_world_count"] = len(gone)
            extra_resources["recording"] = last_recording_meta
        extra_resources["total_viz_transfer_bytes"] = total_viz_bytes
        if viz_traj is not None:
            extra_resources["viz_telemetry"] = viz_traj
        if saw_disc_stream:
            extra_resources["discrete_events"] = tuple(all_disc_events)
            extra_resources["discrete_event_overflow"] = total_disc_overflow
        if refusal_snapshots:
            extra_resources["refusal_snapshots"] = MappingProxyType(refusal_snapshots)
    return WindowedBatchResult(
        plan.spec,
        plan.policy,
        MappingProxyType(worlds),
        timings
        | {
            "preflight_seconds": preflight,
            "sink_seconds": sink_seconds,
            "total_run_seconds": perf_counter() - started,
        },
        {f"peak_{k}": v for k, v in peaks.items()}
        | {
            "mapping": MAPPING_ID,
            "estimated_working_bytes": plan.estimated_working_bytes,
            "conservative_padded_step_bound": plan.padded_step_bound,
            "window_width": plan.width,
            "control_rows": plan.control_rows,
            "observation_rows": plan.observation_rows,
            "padded_step_slots": padded,
            "executed_world_steps": executed,
            "rounds": rounds,
            "compiled_memory_analysis": memory,
            "device_peak_bytes_in_use": None if stats is None else stats.get("peak_bytes_in_use"),
        }
        | extra_resources,
        gone,
    )


def run_vector_sweep(
    spec,
    policy=DEFAULT_POLICY,
    checkpoints=None,
    *,
    sink=None,
    refusals="batch",
    refused=None,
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
    discrete_extractor=None,
    schema=None,
    collect_viz=True,
):
    """Production GPU sweep entry point defaulting to ``tier='study'`` (``recording='off'``)."""
    effective = resolve_recording_policy(
        recording_policy=recording_policy,
        recording=recording,
        tier=tier,
        base_tier=base_tier,
        viz_stride=viz_stride,
        viz_hz=viz_hz,
        viz_channels=viz_channels,
        channel_mask=channel_mask,
        accumulate_rotor_phases=accumulate_rotor_phases,
        default_if_none=DEFAULT_SWEEP_POLICY,
    )
    return run_vector_windowed(
        spec,
        policy,
        checkpoints=checkpoints,
        sink=sink,
        refusals=refusals,
        refused=refused,
        recording_policy=effective,
        viz_extractor=viz_extractor,
        rotor_omega_fn=rotor_omega_fn,
        discrete_extractor=discrete_extractor,
        schema=schema,
        collect_viz=collect_viz,
    )
