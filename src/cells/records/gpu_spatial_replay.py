"""Pure-host Spatial Replay v2 (``cells.experiment_package@3``) bridge for GPU batch/hero runs.

Converts host-resident NumPy telemetry produced by ``recording="viz"`` or two-pass deterministic
hero replay into validated ``cells.experiment_package@3`` (``schema_version = "3.0.0"``,
``level = "source"``) packages compatible with ``cells.records.spatial_replay_validate``,
``visualizer/tools/pack_replay.py``, and ``visualizer/tools/check_replay_package.py``.

Hard isolation invariants (D148 zero-diff):
- Pure host: imports ONLY the Python standard library, ``numpy``, and
  ``cells.records.spatial_replay{,_contract,_validate}``. Zero direct or transitive JAX imports,
  and zero imports from ``cells.execution``, ``cells.models``, ``cells.operators``,
  ``cells.laws``, or ``cells.definitions``.
- Passive: consumes finished host NumPy arrays only; never feeds data back into a simulation,
  draws no random numbers, and never alters a numerical step.
- Authentic provenance & units: uses ``spatial_replay.engine_source()`` by default (real frozen
  snapshot identity or authentic checkout development notice), stamps real UTC timestamps, and
  enforces explicit physical length units and finite arrays fail-closed.

Supported ``@3`` capabilities (worked out automatically by ``spatial_replay.write``):
- ``populations@1`` (+ optional ``lifetimes@1``) for large ensembles (hundreds to 10,000+ bodies),
- ``body_model@1`` (``rod_bacterium``, e.g. taxon ``83333``) with ``phase_attachment@1`` tracks
  upgraded to ``origin.kind = "simulated"`` when unwrapped shaft phases come from the device
  trapezoidal accumulator (and honestly tagged ``"reconstructed"`` if integrated post-hoc on host),
- ``events@1`` for compact discrete switch/transition timestamps without dense high-rate dumps,
- ``field_rule@1`` (analytical spatial fields) and ``field_grid@1`` / ``field_exchange@1``
  (3-D continuum grids and body-field exchange),
- Multi-run ``parameters`` and ``comparisons`` (``control`` / ``sweep`` / ``models``).
"""

from __future__ import annotations

import math
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cells.records import spatial_replay as rec
from cells.records import spatial_replay_contract as C
from cells.records.spatial_replay import PackageInvalid, RecordingRefused

__all__ = [
    "RECORDER",
    "BodyModelBinding",
    "DiscreteSwitchEvent",
    "FieldExchangeSpec",
    "FieldGridSpec",
    "FieldRuleSpec",
    "GpuReplayPackageMetadata",
    "GpuReplayRunInput",
    "HeroBodyPayload",
    "ModelVizSchema",
    "PackageInvalid",
    "PopulationPayload",
    "PopulationSchema",
    "RecordingRefused",
    "RotorMountSpec",
    "VizChannelSpec",
    "build_body_pose_quaternions_with_counter_roll",
    "export_gpu_spatial_replay",
    "gpu_run_input_from_viz_telemetry",
    "reconstruct_rotor_phases_trapezoidal",
]

RECORDER = {"module": "cells.records.gpu_spatial_replay", "version": "0.1.0"}

_DEFAULT_MOTOR_CATEGORIES = {
    "0": "counter-clockwise",
    "1": "clockwise",
    "2": "stopped",
}
_CATEGORY_KEY_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_CATEGORICAL_DTYPES = ("uint8", "int32", "uint32")
_IDENTITY_QUAT = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


# ------------------------------------------------------------------ thin declarative model schema


@dataclass(frozen=True)
class VizChannelSpec:
    """Declarative specification of one compact telemetry channel in a ``ModelVizSchema``.

    Models declare only their channels and physical meanings; the Cells recording engine handles
    device gating, decimation, discrete switch capture, and ``@3`` replay packaging uniformly.
    """

    name: str
    kind: Literal["position", "rigid_pose", "direction", "phase", "quantity"] = "quantity"
    meaning: str = ""
    unit: str = "1"
    role: Literal["state", "rate", "cumulative", "categorical", "diagnostic"] = "state"
    categories: Mapping[str, str] | None = None
    interpolation: str | None = None
    sampled_from_field: str | None = None
    sign: str | None = None
    state_field: str | None = None
    discrete_events: bool = False
    label: str | None = None
    reduction: Literal["none", "sum", "mean", "max", "min", "norm"] | int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise RecordingRefused(f"VizChannelSpec.name must be a non-empty string: {self.name!r}")
        if self.kind not in ("position", "rigid_pose", "direction", "phase", "quantity"):
            raise RecordingRefused(f"Unsupported VizChannelSpec.kind: {self.kind!r}")
        if self.role not in C.QUANTITY_ROLES:
            raise RecordingRefused(f"Unsupported VizChannelSpec.role: {self.role!r}")
        if self.role == "categorical" and not self.categories:
            raise RecordingRefused(
                f"Categorical VizChannelSpec {self.name!r} requires a non-empty categories mapping"
            )
        if self.reduction is not None:
            if isinstance(self.reduction, bool):
                raise RecordingRefused(
                    f"VizChannelSpec.reduction cannot be bool: {self.reduction!r}"
                )
            if isinstance(self.reduction, int):
                if self.reduction < 0:
                    raise RecordingRefused(
                        "Integer VizChannelSpec.reduction index must be >= 0, "
                        f"got {self.reduction!r}"
                    )
            elif self.reduction not in ("none", "sum", "mean", "max", "min", "norm"):
                raise RecordingRefused(f"Unsupported VizChannelSpec.reduction: {self.reduction!r}")


@dataclass(frozen=True)
class RotorMountSpec:
    """Mount geometry of one turning flagellum/shaft on a body frame."""

    rotor_id: str
    label: str
    mount_position: tuple[float, float, float]
    axis: tuple[float, float, float]
    role: str = "flagellum"
    leaves: Literal["+axis", "-axis"] = "+axis"
    foot: Literal["mount", "placed"] = "mount"


@dataclass(frozen=True)
class BodyModelBinding:
    """Declarative ``body_model@1`` binding for an individual hero (e.g. ``rod_bacterium``)."""

    kind: Literal["rod_bacterium"] = "rod_bacterium"
    taxon: int = 83333
    capsule_length: float = 2.0
    capsule_radius: float = 0.5
    capsule_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    stands_for: Literal["cell_membrane", "outer_surface"] = "cell_membrane"
    rotors: tuple[RotorMountSpec, ...] = ()
    envelope_track: str | None = None
    cytoplasm_track: str | None = None
    filament_track: str | None = None
    motor_rate_track: str | None = None
    motor_state_track: str | None = None
    origin_says: str = (
        "Illustrative rod-shaped bacterium body model bound to simulated pose and rotor tracks."
    )

    def __post_init__(self) -> None:
        if self.kind not in C.BODY_KINDS:
            raise RecordingRefused(
                f"BodyModelBinding.kind {self.kind!r} not in {sorted(C.BODY_KINDS)}"
            )
        rec.check_taxon(self.taxon, "BodyModelBinding.taxon")
        if self.stands_for not in C.BODY_KINDS[self.kind]["surfaces"]:
            raise RecordingRefused(
                f"BodyModelBinding.stands_for {self.stands_for!r} not allowed for {self.kind!r}"
            )
        _positive_finite(self.capsule_length, "BodyModelBinding.capsule_length")
        _positive_finite(self.capsule_radius, "BodyModelBinding.capsule_radius")
        _check_unit_vec3(self.capsule_axis, "BodyModelBinding.capsule_axis")


@dataclass(frozen=True)
class PopulationSchema:
    """Declarative ``populations@1`` metadata for a large ensemble of like bodies."""

    domain_id: str = "ensemble"
    context_entity_id: str = "ensemble-all"
    context_label: str = "Simulated ensemble"
    member_type: str = "gpu_replay.cell"
    member_label: str = "Cell"
    shape_kind: str = "capsule"
    shape_dimensions: Mapping[str, Any] = field(
        default_factory=lambda: {"axis": [1.0, 0.0, 0.0], "length": 2.0, "radius": 0.5}
    )

    def __post_init__(self) -> None:
        _checked_id(self.domain_id, "PopulationSchema.domain_id")
        _checked_id(self.context_entity_id, "PopulationSchema.context_entity_id")
        if self.shape_kind not in C.POPULATION_SHAPES:
            raise RecordingRefused(
                f"PopulationSchema.shape_kind {self.shape_kind!r} must be one of "
                f"{C.POPULATION_SHAPES}"
            )


@dataclass(frozen=True)
class ModelVizSchema:
    """Project-agnostic thin model plug-in schema for 4-tier GPU recording and ``@3`` export."""

    model_id: str
    entity_type: str = "gpu_replay.body"
    length_unit: Literal["m", "mm", "um", "nm"] = "um"
    viz_channels: tuple[VizChannelSpec, ...] = ()
    population: PopulationSchema | None = None
    body_model: BodyModelBinding | None = None
    default_viz_hz: float | None = 25.0
    physical_approximation: Mapping[str, Any] | None = None
    piece_id: str | None = None
    piece_role: Literal["model", "kind", "law", "operator"] = "model"

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise RecordingRefused("ModelVizSchema.model_id must be a non-empty string")
        if self.length_unit not in C.LENGTH_UNITS:
            raise RecordingRefused(
                f"ModelVizSchema.length_unit {self.length_unit!r} must be one of {C.LENGTH_UNITS}"
            )
        if not re.fullmatch(C.NAMESPACED_PATTERN, self.entity_type):
            raise RecordingRefused(
                f"ModelVizSchema.entity_type {self.entity_type!r} must match <namespace>.<word>"
            )
        if (
            self.entity_type.startswith(f"{C.ENGINE_NAMESPACE}.")
            and self.entity_type not in C.CELLS_ENTITY_TYPES
        ):
            raise RecordingRefused(
                f"ModelVizSchema.entity_type {self.entity_type!r} uses reserved 'cells' namespace "
                f"outside registered {C.CELLS_ENTITY_TYPES}"
            )
        names = [ch.name for ch in self.viz_channels]
        if len(set(names)) != len(names):
            raise RecordingRefused(f"Duplicate channel names in ModelVizSchema: {names!r}")
        if self.default_viz_hz is not None:
            _positive_finite(self.default_viz_hz, "ModelVizSchema.default_viz_hz")

    @property
    def channel_names(self) -> tuple[str, ...]:
        return tuple(ch.name for ch in self.viz_channels)

    @property
    def discrete_channel_names(self) -> tuple[str, ...]:
        return tuple(ch.name for ch in self.viz_channels if ch.discrete_events)

    def channel_map(self) -> dict[str, VizChannelSpec]:
        return {ch.name: ch for ch in self.viz_channels}


# ------------------------------------------------------------------ host telemetry payload types


@dataclass(frozen=True)
class DiscreteSwitchEvent:
    """One exact discrete state/control transition captured without dense frame dumps."""

    time_s: float
    channel: str
    prev_code: int
    next_code: int
    entity_id: str | None = None
    world_id: int | None = None
    step_index: int | None = None
    event_kind: str = "gpu_replay.state_switch"
    label: str | None = None
    origin_kind: Literal["simulated", "prescribed", "reconstructed"] = "simulated"
    origin_says: str = "Exact discrete switch step captured inside the simulation loop."


@dataclass(frozen=True)
class FieldRuleSpec:
    """Analytical spatial field epoch (``field_rule@1``)."""

    field_id: str
    label: str
    meaning: str
    unit: str
    rule: Mapping[str, Any]
    entity_id: str = "medium"
    frame_id: str = "world"
    role: Literal["state", "rate", "cumulative", "diagnostic"] = "state"
    epochs: tuple[tuple[str, float, float | None], ...] | None = None
    epoch_rules: Mapping[str, Mapping[str, Any]] | None = None


@dataclass(frozen=True)
class FieldExchangeSpec:
    """Body-field exchange track (``field_exchange@1``) attached to a ``FieldGridSpec``."""

    track_id: str
    label: str
    times: np.ndarray
    cell: np.ndarray  # uint32 [T, bodies, slots]
    amount: np.ndarray  # float64/float32 [T, bodies, slots]
    validity: np.ndarray  # uint8 [T, bodies], row 0 masked (0)
    amount_meaning: str
    amount_unit: str
    positive: Literal["from_field", "to_field"] = "from_field"
    entity_ids: tuple[str, ...] | None = None
    population_id: str | None = None
    origin: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class FieldGridSpec:
    """3-D continuum grid field (``field_grid@1``) with optional ``field_exchange@1``."""

    field_id: str
    label: str
    meaning: str
    unit: str
    grid: Mapping[str, Any]  # {shape: [nx, ny, nz], low: [...], spacing: [...], values_at: ...}
    times: np.ndarray  # float64 [T_field]
    values: np.ndarray  # float64 or float32 [T_field, nz, ny, nx]
    entity_id: str = "medium"
    frame_id: str = "world"
    role: Literal["state", "rate", "cumulative", "diagnostic"] = "state"
    validity: np.ndarray | None = None  # uint8 [T_field, nz, ny, nx]
    present: np.ndarray | None = None  # uint8 [nz, ny, nx]
    policy: Mapping[str, Any] | None = None
    origin: Mapping[str, Any] | None = None
    exchange: FieldExchangeSpec | None = None


@dataclass(frozen=True)
class PopulationPayload:
    """Host arrays for a ``populations@1`` ensemble (hundreds to 10,000+ bodies)."""

    schema: PopulationSchema
    times: np.ndarray  # float64 [T]
    positions: np.ndarray  # float64/float32 [T, N, 3]
    orientations: np.ndarray | None = None  # float64/float32 [T, N, 4] xyzw
    directions: np.ndarray | None = None  # float64/float32 [T, N, 3] unit vectors
    numbers: np.ndarray | None = None  # uint32 [N], strictly increasing
    birth_s: np.ndarray | None = None
    born: np.ndarray | None = None
    death_s: np.ndarray | None = None
    retired: np.ndarray | None = None
    parent: np.ndarray | None = None
    has_parent: np.ndarray | None = None
    quantities: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    validity: np.ndarray | None = None  # uint8 [T, N]
    origin: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class HeroBodyPayload:
    """Host arrays for one individual hero body (supports ``body_model@1`` ``rod_bacterium``)."""

    entity_id: str
    label: str
    times: np.ndarray  # float64 [T]
    positions: np.ndarray  # float64 [T, 3]
    orientations: np.ndarray | None = None  # float64 [T, 4] xyzw
    headings: np.ndarray | None = None  # float64 [T, 3] unit vectors
    body_roll_rad: np.ndarray | None = None  # float64 [T] unwrapped counter-roll
    body_model: BodyModelBinding | None = None
    entity_type: str = "gpu_replay.body"
    rotor_phases_rad: np.ndarray | None = None  # float64 [T, n_rotors] unwrapped rad
    rotor_phase_origin: Literal["simulated", "reconstructed"] = "simulated"
    rotor_omega_rad_s: np.ndarray | None = None  # float64 [T, n_rotors] rad/s
    motor_states: np.ndarray | None = None  # int/uint8 [T or T_sw, n_rotors]
    motor_state_times: np.ndarray | None = None  # float64 [T_sw] optional compact switch stream
    motor_state_categories: Mapping[str, str] | None = None
    quantities: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    discrete_events: tuple[DiscreteSwitchEvent, ...] = ()
    origin: Mapping[str, Any] | None = None
    validity: np.ndarray | None = None  # uint8 [T]


@dataclass(frozen=True)
class GpuReplayRunInput:
    """Complete host-side inputs for one run in a ``cells.experiment_package@3`` bundle."""

    run_id: str
    case_id: str
    label: str
    schema: ModelVizSchema | None = None
    length_unit: Literal["m", "mm", "um", "nm"] = "um"
    length_scale: float = 1.0
    population: PopulationPayload | None = None
    heroes: tuple[HeroBodyPayload, ...] = ()
    field_rules: tuple[FieldRuleSpec, ...] = ()
    field_grids: tuple[FieldGridSpec, ...] = ()
    events: tuple[DiscreteSwitchEvent, ...] = ()
    parameters: Mapping[str, Any] = field(default_factory=dict)
    replicate: int | None = None
    evidence: Mapping[str, Any] = field(default_factory=dict)
    recording_metadata: Mapping[str, Any] = field(default_factory=dict)
    physical_approximations: tuple[Mapping[str, Any], ...] = ()
    recording_reductions: tuple[Mapping[str, Any], ...] = ()
    time_origin: str = "Simulation start"
    completion_status: Literal["complete", "partial", "failed"] = "complete"
    completion_reason: str | None = None


@dataclass(frozen=True)
class GpuReplayPackageMetadata:
    """Top-level ``cells.experiment_package@3`` manifest metadata (authentic provenance)."""

    experiment: Mapping[str, Any]
    subjects: Sequence[Mapping[str, Any]]
    provenance: Mapping[str, Any] = field(default_factory=dict)
    visibility: Literal["public", "private"] = "private"
    licence: str = "MIT"
    created_utc: str | None = None
    source: Mapping[str, Any] | None = None
    example: Mapping[str, Any] | None = None


# ------------------------------------------------------------------ pure-NumPy geometry & checks


def _checked_id(candidate: str, where: str) -> str:
    if not isinstance(candidate, str) or len(candidate) > C.ID_LIMIT or not C.is_id(candidate):
        raise RecordingRefused(
            f"{where}: {candidate!r} is not a valid @3 contract identifier"
        )
    return candidate


def _positive_finite(value: Any, where: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise RecordingRefused(f"{where} must be a finite positive number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise RecordingRefused(f"{where} must be a finite positive number, got {value!r}")
    return out


def _norm_zero(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind == "f":
        return np.where(arr == 0.0, 0.0, arr)
    return arr


def _check_unit_vec3(vec: Sequence[float], where: str) -> list[float]:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (3,) or not bool(np.all(np.isfinite(arr))):
        raise RecordingRefused(f"{where}: expected 3 finite numbers, got {vec!r}")
    nrm = C.unit_norm(arr.tolist())
    if abs(nrm - 1.0) > C.UNIT_NORM_BOUND["json"]:
        raise RecordingRefused(f"{where}: expected unit 3-vector, got norm={nrm:.12g}")
    return [float(arr[0]), float(arr[1]), float(arr[2])]


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of xyzw quaternions, broadcasting leading axes."""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    )


def _from_to_quaternion(src: Sequence[float], dst: Sequence[float]) -> np.ndarray:
    """Unit xyzw quaternion rotating unit 3-vector ``src`` onto unit 3-vector ``dst``."""
    u = np.asarray(src, dtype=np.float64)
    v = np.asarray(dst, dtype=np.float64)
    u = u / math.sqrt(float(np.dot(u, u)))
    v = v / math.sqrt(float(np.dot(v, v)))
    dot = float(np.dot(u, v))
    if dot >= 1.0 - 1e-12:
        return _IDENTITY_QUAT.copy()
    if dot <= -1.0 + 1e-12:
        # Pick any orthogonal axis deterministically
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(u, ref))) > 0.9:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        orth = np.cross(u, ref)
        orth = orth / math.sqrt(float(np.dot(orth, orth)))
        return _norm_zero(np.array([orth[0], orth[1], orth[2], 0.0], dtype=np.float64))
    cross = np.cross(u, v)
    q = np.array([cross[0], cross[1], cross[2], 1.0 + dot], dtype=np.float64)
    q = q / math.sqrt(float(np.dot(q, q)))
    return _norm_zero(q)


def _check_nonneg_int(value: Any, where: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise RecordingRefused(f"{where} must be a non-negative integer, got {value!r}")
    out = int(value)
    if out < 0:
        raise RecordingRefused(f"{where} must be a non-negative integer, got {value!r}")
    return out


_SAFE_JSON_INT_MAX = (1 << 53) - 1


def _serialize_world_id(value: Any, where: str = "world_id") -> Any:
    """Losslessly serialize a world ID to a JSON-safe value (never collapses distinct IDs)."""
    if isinstance(value, (bool, np.bool_)):
        raise RecordingRefused(f"{where} cannot be a bool: {value!r}")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        return iv if abs(iv) <= _SAFE_JSON_INT_MAX else {"int": str(iv)}
    if isinstance(value, str):
        return value
    if isinstance(value, tuple):
        return [_serialize_world_id(item, where) for item in value]
    raise RecordingRefused(
        f"{where} must be an integer, string, or tuple thereof, got {value!r}"
    )


def _check_finite_time(value: Any, where: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise RecordingRefused(f"{where} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise RecordingRefused(f"{where} must be a finite number, got {value!r}")
    return out


def _resolve_declared_horizon(
    rmeta: Mapping[str, Any], viz_telemetry: Any = None
) -> float | None:
    """Extract and cross-check declared simulation horizon time (seconds) if provided."""
    found: list[tuple[str, float]] = []
    for key in ("simulation_end_time_s", "horizon_time_s"):
        raw = rmeta.get(key)
        if raw is not None:
            found.append((f"recording_metadata[{key!r}]", _check_finite_time(raw, key)))
    if viz_telemetry is not None:
        for attr in ("simulation_end_time_s", "horizon_time_s"):
            raw = getattr(viz_telemetry, attr, None)
            if raw is not None:
                found.append((f"viz_telemetry.{attr}", _check_finite_time(raw, attr)))
    if not found:
        return None
    ref_val = found[0][1]
    for src_name, val in found[1:]:
        if val != ref_val:
            raise RecordingRefused(
                f"Conflicting declared horizon times: {found[0][0]}={ref_val!r} vs "
                f"{src_name}={val!r}"
            )
    return ref_val


def _sanitize_finite_with_validity(
    arr: np.ndarray,
    validity: np.ndarray | None,
    *,
    where: str,
    fill: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Enforce strict finiteness on all unmasked entries; sanitize masked (validity == 0) entries.

    When ``validity is None``, every entry must be finite (fails closed with ``RecordingRefused``).
    When ``validity`` (0/1 mask over leading axes matching ``arr.shape[:validity.ndim]``) is given,
    every entry where ``validity == 1`` must be finite, and any non-finite entry where
    ``validity == 0`` is replaced with ``fill``.
    """
    if validity is None:
        if not bool(np.all(np.isfinite(arr))):
            raise RecordingRefused(f"{where} contains non-finite values")
        return arr
    v_bool = np.asarray(validity, dtype=bool)
    v_exp = v_bool.reshape(v_bool.shape + (1,) * (arr.ndim - v_bool.ndim))
    finite = np.isfinite(arr)
    if bool(np.any(~finite & v_exp)):
        raise RecordingRefused(f"{where} contains non-finite values at valid (unmasked) sample(s)")
    if bool(np.all(finite)):
        return arr
    fill_arr = np.asarray(fill, dtype=arr.dtype)
    return np.where(v_exp, arr, fill_arr)


def build_body_pose_quaternions_with_counter_roll(
    *,
    orientations: np.ndarray | None = None,
    headings: np.ndarray | None = None,
    body_roll_rad: np.ndarray | None = None,
    capsule_axis: Sequence[float] = (1.0, 0.0, 0.0),
    validity: np.ndarray | None = None,
) -> np.ndarray:
    """Compose unit xyzw body pose quaternions from base orientations or headings + counter-roll.

    Guarantees unit norm within ``1e-12`` and continuous hemisphere sign
    (``dot(q_t, q_{t-1}) >= 0``) along axis 0 so SLERP never takes the long arc.
    When ``validity`` (0/1 mask over leading axes) is supplied, masked rows (including zero-norm
    or non-finite masked entries) are stored as the identity quaternion ``[0, 0, 0, 1]`` while
    unmasked rows still fail closed.
    """
    axis = np.asarray(_check_unit_vec3(capsule_axis, "capsule_axis"), dtype=np.float64)
    if (orientations is None) == (headings is None):
        raise RecordingRefused("Provide exactly one of orientations or headings")
    if orientations is not None:
        q = np.asarray(orientations, dtype=np.float64).copy()
        if q.ndim < 2 or q.shape[-1] != 4:
            raise RecordingRefused(f"orientations must be finite [..., 4] xyzw, got {q.shape}")
        valid_mask = (
            _normalize_validity(validity, q.shape[:-1], "orientations validity").astype(bool)
            if validity is not None
            else None
        )
        q = _sanitize_finite_with_validity(
            q, valid_mask, where="orientations", fill=_IDENTITY_QUAT
        )
        norms = np.linalg.norm(q, axis=-1, keepdims=True)
        zero_norm = norms[..., 0] <= 0.0
        if valid_mask is not None:
            if np.any(zero_norm & valid_mask):
                raise RecordingRefused("orientations contains a zero-norm quaternion")
            q = np.where((~valid_mask)[..., None], _IDENTITY_QUAT, q)
            norms = np.linalg.norm(q, axis=-1, keepdims=True)
        elif np.any(zero_norm):
            raise RecordingRefused("orientations contains a zero-norm quaternion")
        q = q / norms
    else:
        h = np.asarray(headings, dtype=np.float64)
        if h.ndim < 2 or h.shape[-1] != 3:
            raise RecordingRefused(f"headings must be finite [..., 3], got {h.shape}")
        valid_mask = (
            _normalize_validity(validity, h.shape[:-1], "headings validity").astype(bool)
            if validity is not None
            else None
        )
        h = _sanitize_finite_with_validity(h, valid_mask, where="headings", fill=0.0)
        flat_h = h.reshape(-1, 3)
        flat_v = valid_mask.reshape(-1) if valid_mask is not None else None
        flat_q = np.empty((flat_h.shape[0], 4), dtype=np.float64)
        for idx in range(flat_h.shape[0]):
            if flat_v is not None and not bool(flat_v[idx]):
                flat_q[idx] = _IDENTITY_QUAT
                continue
            vec = flat_h[idx]
            nrm = math.sqrt(float(np.dot(vec, vec)))
            if nrm <= 0.0:
                raise RecordingRefused("headings contains a zero-norm vector")
            flat_q[idx] = _from_to_quaternion(axis, vec / nrm)
        q = flat_q.reshape((*h.shape[:-1], 4))

    if body_roll_rad is not None:
        phi = np.asarray(body_roll_rad, dtype=np.float64)
        if phi.shape != q.shape[:-1]:
            raise RecordingRefused(
                f"body_roll_rad must be finite with shape {q.shape[:-1]}, got {phi.shape}"
            )
        phi = _sanitize_finite_with_validity(phi, valid_mask, where="body_roll_rad", fill=0.0)
        half = 0.5 * phi
        s = np.sin(half)[..., None] * axis
        c = np.cos(half)[..., None]
        q_roll = np.concatenate([s, c], axis=-1)
        q = _quat_mul(q, q_roll)
        q = q / np.linalg.norm(q, axis=-1, keepdims=True)
        if valid_mask is not None:
            q = np.where((~valid_mask)[..., None], _IDENTITY_QUAT, q)

    # Enforce hemisphere continuity along time axis 0
    for t_idx in range(1, q.shape[0]):
        dots = np.sum(q[t_idx] * q[t_idx - 1], axis=-1, keepdims=True)
        q[t_idx] = np.where(dots < 0.0, -q[t_idx], q[t_idx])
    return _norm_zero(np.ascontiguousarray(q, dtype=np.float64))


def reconstruct_rotor_phases_trapezoidal(
    times: np.ndarray,
    rotor_omega_rad_s: np.ndarray,
    initial_phases_rad: np.ndarray | None = None,
    *,
    validity: np.ndarray | None = None,
) -> np.ndarray:
    """Pure-NumPy host trapezoidal quadrature for unwrapped rotor phases (``reconstructed``)."""
    t = rec.stream_times(times, "rotor phase reconstruction")
    omega = np.asarray(rotor_omega_rad_s, dtype=np.float64)
    if omega.ndim != 2 or omega.shape[0] != t.size:
        raise RecordingRefused(
            f"rotor_omega_rad_s must be finite [T, n_rotors], got {omega.shape}"
        )
    v_norm: np.ndarray | None = None
    if validity is not None:
        raw_v = np.asarray(validity)
        exp_shape = (t.size,) if raw_v.ndim == 1 else omega.shape
        v_norm = _normalize_validity(raw_v, exp_shape, "rotor phase reconstruction validity")
    omega = _sanitize_finite_with_validity(omega, v_norm, where="rotor_omega_rad_s", fill=0.0)
    out = np.zeros_like(omega, dtype=np.float64)
    if initial_phases_rad is not None:
        init = np.asarray(initial_phases_rad, dtype=np.float64)
        if init.shape != (omega.shape[1],) or not np.all(np.isfinite(init)):
            raise RecordingRefused(
                f"initial_phases_rad must be finite [{omega.shape[1]}], got {init.shape}"
            )
        out[0] = init
    if t.size > 1:
        dt = np.diff(t)[:, None]
        increments = 0.5 * (omega[:-1] + omega[1:]) * dt
        out[1:] = out[0:1] + np.cumsum(increments, axis=0)
    if v_norm is not None:
        v_bool = v_norm.astype(bool)
        v_exp = v_bool.reshape(v_bool.shape + (1,) * (out.ndim - v_bool.ndim))
        out = np.where(v_exp, out, 0.0)
    return _norm_zero(np.ascontiguousarray(out, dtype=np.float64))


def _checkout_git_identity() -> tuple[str | None, bool | None]:
    """Read checkout Git commit SHA and clean/dirty status without emitting any host path."""
    repo_root = Path(__file__).resolve().parents[3]
    try:
        rev = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if rev.returncode != 0:
            return None, None
        sha = rev.stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            return None, None
        status = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if status.returncode != 0:
            return sha, None
        return sha, status.stdout.strip() == ""
    except (OSError, subprocess.SubprocessError):
        return None, None


def _normalize_categories(raw: Any, track_id: str) -> dict[str, str]:
    if raw is None:
        raise RecordingRefused(f"categorical track {track_id!r} requires categories")
    out: dict[str, str] = {}
    if isinstance(raw, Mapping):
        if not raw:
            raise RecordingRefused(f"categorical track {track_id!r} categories cannot be empty")
        for key, label in raw.items():
            if isinstance(key, (bool, np.bool_)):
                raise RecordingRefused(f"categorical track {track_id!r}: bool key {key!r}")
            kstr = str(int(key)) if isinstance(key, (int, np.integer)) else str(key)
            if not _CATEGORY_KEY_RE.fullmatch(kstr):
                raise RecordingRefused(f"categorical track {track_id!r}: invalid key {key!r}")
            if not isinstance(label, str) or not label.strip():
                raise RecordingRefused(f"categorical track {track_id!r}: empty label for {kstr!r}")
            out[kstr] = label
        return out
    raise RecordingRefused(f"categorical track {track_id!r} categories must be a mapping")


def _normalize_validity(raw: Any, expected_shape: tuple[int, ...], where: str) -> np.ndarray:
    """Validate and normalize a 0/1 validity mask to contiguous uint8 of ``expected_shape``."""
    arr = np.asarray(raw)
    if arr.shape != expected_shape:
        raise RecordingRefused(
            f"{where}: validity mask must have shape {expected_shape}, got {arr.shape}"
        )
    if arr.dtype == np.bool_:
        return np.ascontiguousarray(arr, dtype=np.uint8)
    if not np.issubdtype(arr.dtype, np.integer):
        raise RecordingRefused(
            f"{where}: validity mask must be an integer or bool 0/1 array, got {arr.dtype}"
        )
    if arr.size > 0 and not bool(np.isin(arr, (0, 1)).all()):
        raise RecordingRefused(f"{where}: validity mask values must be strictly 0 or 1")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _combine_validity(a: np.ndarray | None, b: np.ndarray | None) -> np.ndarray | None:
    if a is None:
        return b
    if b is None:
        return a
    return np.ascontiguousarray(a & b, dtype=np.uint8)


def _prepare_categorical(
    values: Any,
    track_id: str,
    categories: Mapping[str, str],
    *,
    validity: np.ndarray | None = None,
) -> np.ndarray:
    arr = np.asarray(values)
    if not np.issubdtype(arr.dtype, np.integer):
        raise RecordingRefused(
            f"categorical track {track_id!r} requires integer array, got {arr.dtype}"
        )
    if arr.size == 0:
        raise RecordingRefused(f"categorical track {track_id!r} values cannot be empty")
    if validity is not None:
        v_bool = np.asarray(validity, dtype=bool)
        if v_bool.shape != arr.shape:
            raise RecordingRefused(
                f"categorical track {track_id!r} validity shape {v_bool.shape} != "
                f"values shape {arr.shape}"
            )
        checked = arr[v_bool]
    else:
        v_bool = None
        checked = arr
    if checked.size > 0:
        min_v = int(np.min(checked))
        if min_v < 0:
            raise RecordingRefused(f"categorical track {track_id!r} has negative code {min_v}")
        known = {int(k) for k in categories}
        stray = sorted({int(v) for v in np.unique(checked)} - known)
        if stray:
            raise RecordingRefused(f"categorical track {track_id!r} has unknown code(s) {stray}")
    if v_bool is not None and not bool(np.all(v_bool)):
        arr = np.where(v_bool, arr, 0)
    max_v = int(np.max(arr))
    if arr.dtype.name in _CATEGORICAL_DTYPES:
        return np.ascontiguousarray(arr)
    if max_v <= 255:
        return np.ascontiguousarray(arr.astype(np.uint8))
    return np.ascontiguousarray(arr.astype(np.uint32))


def _resolve_entity_type(raw_type: str, is_engine: bool, is_example: bool) -> str:
    if not re.fullmatch(C.NAMESPACED_PATTERN, raw_type):
        raise RecordingRefused(f"entity type {raw_type!r} must match <namespace>.<word>")
    if raw_type.startswith(f"{C.ENGINE_NAMESPACE}."):
        if is_example or not is_engine or raw_type not in C.CELLS_ENTITY_TYPES:
            word = raw_type.split(".", 1)[1]
            return f"gpu_replay.{word}"
    return raw_type


def _resolve_event_kind(raw_kind: str, is_engine: bool, is_example: bool) -> str:
    if not re.fullmatch(C.NAMESPACED_PATTERN, raw_kind):
        raise RecordingRefused(f"event kind {raw_kind!r} must match <namespace>.<word>")
    if raw_kind.startswith(f"{C.ENGINE_NAMESPACE}."):
        if is_example or not is_engine or raw_kind not in C.CELLS_EVENT_KINDS:
            word = raw_kind.split(".", 1)[1]
            return f"gpu_replay.{word}"
    return raw_kind


def _make_quantity_track(
    track_id: str,
    spec: Mapping[str, Any],
    *,
    stream_id: str,
    n_times: int,
    max_gap: float,
    entity_ids: list[str] | None = None,
    population_id: str | None = None,
    population_epoch: str = "p0",
    default_origin: Mapping[str, Any],
    at_boundary: str = "same",
    inherited_validity: np.ndarray | None = None,
) -> rec.Track:
    if not isinstance(spec, Mapping) or "values" not in spec or "meaning" not in spec:
        raise RecordingRefused(
            f"quantity track {track_id!r} must declare 'values' and 'meaning'"
        )
    role = str(spec.get("role", "state"))
    if role not in C.QUANTITY_ROLES:
        raise RecordingRefused(f"quantity track {track_id!r}: invalid role {role!r}")
    is_cat = role == "categorical"
    n_ents = None if population_id is not None else len(entity_ids or ())

    raw_vals = np.asarray(spec["values"])
    if raw_vals.ndim == 1 and population_id is None and n_ents == 1:
        raw_vals = raw_vals[:, None]
    if raw_vals.ndim != 2 or raw_vals.shape[0] != n_times:
        raise RecordingRefused(
            f"quantity track {track_id!r} must have shape [{n_times}, entities], "
            f"got {raw_vals.shape}"
        )
    expected_mask_shape = (n_times, int(raw_vals.shape[1]))
    own_valid: np.ndarray | None = None
    if spec.get("validity") is not None:
        raw_own = np.asarray(spec["validity"])
        if raw_own.ndim == 1 and population_id is None and n_ents == 1:
            raw_own = raw_own[:, None]
        own_valid = _normalize_validity(raw_own, expected_mask_shape, f"track {track_id!r}")
    inh_valid = (
        _normalize_validity(
            inherited_validity, expected_mask_shape, f"track {track_id!r} inherited"
        )
        if inherited_validity is not None
        else None
    )
    eff_valid = _combine_validity(inh_valid, own_valid)

    if is_cat:
        categories = _normalize_categories(spec.get("categories"), track_id)
        vals = _prepare_categorical(raw_vals, track_id, categories, validity=eff_valid)
        policy = str(spec.get("interpolation", "hold"))
        if policy not in ("hold", "sample_only"):
            raise RecordingRefused(
                f"categorical track {track_id!r}: interpolation {policy!r} not in hold/sample_only"
            )
        interp: dict[str, Any] = {
            "value": policy,
            "basis": str(spec.get("basis", "Discrete categorical state at recorded rows.")),
        }
        qdoc: dict[str, Any] = {
            "meaning": str(spec["meaning"]),
            "unit": str(spec.get("unit", "1")),
            "role": "categorical",
            "categories": categories,
        }
    else:
        if raw_vals.dtype == np.bool_ or not (
            np.issubdtype(raw_vals.dtype, np.floating) or np.issubdtype(raw_vals.dtype, np.integer)
        ):
            raise RecordingRefused(
                f"quantity track {track_id!r} requires numeric array, got {raw_vals.dtype}"
            )
        target_dt = np.float32 if raw_vals.dtype == np.float32 else np.float64
        vals = np.ascontiguousarray(raw_vals, dtype=target_dt)
        vals = _norm_zero(
            _sanitize_finite_with_validity(
                vals, eff_valid, where=f"quantity track {track_id!r}", fill=0.0
            )
        )
        policy = str(spec.get("interpolation", "linear" if n_times > 1 else "hold"))
        interp = {
            "value": policy,
            "basis": str(
                spec.get(
                    "basis",
                    "Piecewise linear between recorded decimated telemetry samples."
                    if policy == "linear"
                    else "Held at recorded telemetry samples.",
                )
            ),
        }
        if policy == "linear":
            interp["max_gap_s"] = max_gap
        qdoc = {
            "meaning": str(spec["meaning"]),
            "unit": str(spec.get("unit", "1")),
            "role": role,
        }
        if spec.get("sampled_from"):
            sf = spec["sampled_from"]
            qdoc["sampled_from"] = (
                {"field_id": str(sf)} if isinstance(sf, str) else dict(sf)
            )
        if spec.get("sign"):
            qdoc["sign"] = str(spec["sign"])

    fields: dict[str, Any] = {
        "track_id": _checked_id(track_id, "track_id"),
        "kind": "quantity",
        "stream_id": stream_id,
        "quantity": qdoc,
        "origin": dict(spec.get("origin") or default_origin),
    }
    if "label" in spec:
        fields["label"] = str(spec["label"])
    if population_id is not None:
        fields["population_id"] = population_id
        track_values: dict[str, Any] = {"value": {population_epoch: vals}}
        if eff_valid is not None:
            track_values["validity"] = {population_epoch: eff_valid}
    else:
        assert entity_ids is not None
        fields["entity_ids"] = list(entity_ids)
        track_values = {"value": vals}
        if eff_valid is not None:
            track_values["validity"] = eff_valid
    return rec.Track(fields, track_values, interp, at_boundary)


def _build_run(
    run_in: GpuReplayRunInput,
    *,
    is_engine: bool,
    is_example: bool,
    git_revision: str | None,
    git_clean: bool | None,
) -> rec.Run:
    _checked_id(run_in.run_id, "run_id")
    _checked_id(run_in.case_id, "case_id")
    length_unit = run_in.schema.length_unit if run_in.schema is not None else run_in.length_unit
    if length_unit not in C.LENGTH_UNITS:
        raise RecordingRefused(f"length_unit {length_unit!r} must be one of {C.LENGTH_UNITS}")
    l_scale = _positive_finite(run_in.length_scale, "length_scale")

    if run_in.population is None and not run_in.heroes:
        raise RecordingRefused(
            f"Run {run_in.run_id!r} must provide a PopulationPayload, at least one "
            "HeroBodyPayload, or both"
        )

    # Collect global time range across all streams
    all_t_starts: list[float] = []
    all_t_ends: list[float] = []
    if run_in.population is not None:
        pt = rec.stream_times(run_in.population.times, f"{run_in.run_id}.population")
        all_t_starts.append(float(pt[0]))
        all_t_ends.append(float(pt[-1]))
    for hero in run_in.heroes:
        ht = rec.stream_times(hero.times, f"{run_in.run_id}.hero.{hero.entity_id}")
        all_t_starts.append(float(ht[0]))
        all_t_ends.append(float(ht[-1]))
        if hero.motor_state_times is not None:
            mt = rec.stream_times(
                hero.motor_state_times, f"{run_in.run_id}.hero.{hero.entity_id}.sw"
            )
            all_t_starts.append(float(mt[0]))
            all_t_ends.append(float(mt[-1]))
    for fg in run_in.field_grids:
        ft = rec.stream_times(fg.times, f"{run_in.run_id}.field.{fg.field_id}")
        all_t_starts.append(float(ft[0]))
        all_t_ends.append(float(ft[-1]))
        if fg.exchange is not None:
            et = rec.stream_times(
                fg.exchange.times, f"{run_in.run_id}.exchange.{fg.exchange.track_id}"
            )
            all_t_starts.append(float(et[0]))
            all_t_ends.append(float(et[-1]))

    start_s = min(all_t_starts)
    end_s = max(all_t_ends)
    always = {"birth_s": None, "death_s": None}

    entities: list[dict[str, Any]] = []
    declared_entity_ids: set[str] = set()
    population_member_numbers: dict[str, set[int]] = {}
    frames: list[dict[str, Any]] = []
    relationships: list[dict[str, Any]] = []
    representations: list[dict[str, Any]] = []
    body_models: list[dict[str, Any]] = []
    domains: list[rec.Domain] = []
    streams: list[rec.Stream] = []
    tracks: list[rec.Track | rec.Exchange] = []
    fields_out: list[rec.Field] = []
    events_out: list[dict[str, Any]] = []
    used_event_ids: set[str] = set()
    masked_samples_total = 0
    checked_samples_total = 0
    validity_summary: dict[str, Any] = {}

    def is_known_entity_id(candidate: str) -> bool:
        if candidate in declared_entity_ids:
            return True
        parts = C.member_parts(candidate)
        if parts is None:
            return False
        dom_id, rest = parts
        if dom_id not in population_member_numbers:
            return False
        num = C.member_number(rest)
        return num is not None and num in population_member_numbers[dom_id]

    def alloc_event_id(base: str) -> str:
        eid_ev = _checked_id(base, "event_id")
        if eid_ev not in used_event_ids:
            used_event_ids.add(eid_ev)
            return eid_ev
        suffix = 1
        while f"{eid_ev}-{suffix}" in used_event_ids:
            suffix += 1
        final_id = _checked_id(f"{eid_ev}-{suffix}", "event_id")
        used_event_ids.add(final_id)
        return final_id

    def ensure_context_entity(eid: str, label: str, etype: str) -> None:
        if eid in declared_entity_ids:
            return
        declared_entity_ids.add(eid)
        entities.append(
            {
                "id": _checked_id(eid, "entity_id"),
                "label": label,
                "type": _resolve_entity_type(etype, is_engine, is_example),
                "instance_kind": "context",
                "lifetime": always,
            }
        )

    sim_origin_default = {
        "kind": "simulated",
        "says": "Recorded directly from the GPU/vectorized Cells simulation state.",
    }

    # 1. Population ensemble (populations@1)
    if run_in.population is not None:
        pop = run_in.population
        ps = pop.schema
        pt = rec.stream_times(pop.times, f"{run_in.run_id}.population")
        pos_raw = np.asarray(pop.positions)
        if pos_raw.ndim != 3 or pos_raw.shape[0] != pt.size or pos_raw.shape[2] != 3:
            raise RecordingRefused(
                f"population.positions must have shape [{pt.size}, N, 3], got {pos_raw.shape}"
            )
        n_members = int(pos_raw.shape[1])
        if n_members < 1 or n_members > C.POPULATION_LIMIT:
            raise RecordingRefused(
                f"population member_count {n_members} must be in [1, {C.POPULATION_LIMIT}]"
            )
        pop_valid = (
            _normalize_validity(
                pop.validity, (int(pt.size), n_members), f"{run_in.run_id}.population.validity"
            )
            if pop.validity is not None
            else None
        )
        pos_scaled = pos_raw.astype(np.float64) * l_scale
        pos_arr = _norm_zero(
            np.ascontiguousarray(
                _sanitize_finite_with_validity(
                    pos_scaled, pop_valid, where="population.positions", fill=0.0
                ),
                dtype=np.float64,
            )
        )

        ensure_context_entity(ps.context_entity_id, ps.context_label, "gpu_replay.population")
        numbers = (
            np.arange(n_members, dtype=np.uint32)
            if pop.numbers is None
            else np.ascontiguousarray(pop.numbers, dtype=np.uint32)
        )
        population_member_numbers[ps.domain_id] = {int(n) for n in numbers.tolist()}
        if pop_valid is not None:
            pop_masked = int(np.count_nonzero(pop_valid == 0))
            masked_samples_total += pop_masked
            checked_samples_total += int(pop_valid.size)
            if pop_masked > 0:
                invalid_idx = [
                    i for i in range(n_members) if not bool(np.all(pop_valid[:, i] == 1))
                ]
                pop_vsummary: dict[str, Any] = {
                    "domain_id": ps.domain_id,
                    "frame_count": int(pt.size),
                    "member_count": n_members,
                    "invalid_member_count": len(invalid_idx),
                    "valid_member_count": n_members - len(invalid_idx),
                    "masked_sample_count": pop_masked,
                    "total_sample_count": int(pop_valid.size),
                }
                if len(invalid_idx) <= 64:
                    pop_vsummary["invalid_member_ids"] = [
                        C.member_id(ps.domain_id, int(numbers[i])) for i in invalid_idx
                    ]
                    pop_vsummary["invalid_member_valid_frames"] = {
                        C.member_id(ps.domain_id, int(numbers[i])): int(
                            np.count_nonzero(pop_valid[:, i] == 1)
                        )
                        for i in invalid_idx
                    }
                validity_summary["population"] = pop_vsummary
        table: dict[str, np.ndarray] = {"numbers": numbers}
        for col_name, col_val, col_dtype in (
            ("birth_s", pop.birth_s, np.float64),
            ("born", pop.born, np.uint8),
            ("death_s", pop.death_s, np.float64),
            ("retired", pop.retired, np.uint8),
            ("parent", pop.parent, np.uint32),
            ("has_parent", pop.has_parent, np.uint8),
        ):
            if col_val is not None:
                table[col_name] = np.ascontiguousarray(col_val, dtype=col_dtype)

        pop_domain_fields = {
            "domain_id": ps.domain_id,
            "kind": "population",
            "entity_id": ps.context_entity_id,
            "of": {
                "type": _resolve_entity_type(ps.member_type, is_engine, is_example),
                "label": ps.member_label,
            },
            "epochs": [
                {
                    "epoch_id": "p0",
                    "start_s": start_s,
                    "end_s": None,
                    "member_count": n_members,
                }
            ],
        }
        domains.append(rec.Domain(pop_domain_fields, {"p0": table}))

        pop_stream_id = f"{ps.domain_id}-stream"
        streams.append(rec.Stream(pop_stream_id, f"{ps.context_label} telemetry samples", pt))
        pop_gap = float(np.max(np.diff(pt))) if pt.size > 1 else 1.0
        pop_origin = dict(pop.origin or sim_origin_default)

        if pop.orientations is not None:
            ori_raw = np.asarray(pop.orientations, dtype=np.float64)
            ori_arr = build_body_pose_quaternions_with_counter_roll(
                orientations=ori_raw, validity=pop_valid
            )
            pose_tid = f"{ps.domain_id}-pose"
            pose_vals: dict[str, Any] = {
                "position": {"p0": pos_arr},
                "orientation": {"p0": np.ascontiguousarray(ori_arr, dtype=np.float64)},
            }
            if pop_valid is not None:
                pose_vals["validity"] = {"p0": pop_valid}
            pose_interp = (
                {
                    "position": "linear",
                    "orientation": "slerp",
                    "max_gap_s": pop_gap,
                    "basis": "Decimated population rigid-pose telemetry samples.",
                }
                if pt.size > 1
                else {"position": "hold", "orientation": "hold"}
            )
            tracks.append(
                rec.Track(
                    {
                        "track_id": pose_tid,
                        "kind": "rigid_pose",
                        "label": f"{ps.context_label} rigid poses",
                        "population_id": ps.domain_id,
                        "parent_frame_id": "world",
                        "stream_id": pop_stream_id,
                        "origin": pop_origin,
                    },
                    pose_vals,
                    pose_interp,
                    "same",
                )
            )
            shape_placement: dict[str, Any] = {"pose_track_id": pose_tid}
        else:
            pos_tid = f"{ps.domain_id}-position"
            pos_vals: dict[str, Any] = {"value": {"p0": pos_arr}}
            if pop_valid is not None:
                pos_vals["validity"] = {"p0": pop_valid}
            pos_interp = (
                {
                    "value": "linear",
                    "max_gap_s": pop_gap,
                    "basis": "Decimated population position telemetry samples.",
                }
                if pt.size > 1
                else {"value": "hold"}
            )
            tracks.append(
                rec.Track(
                    {
                        "track_id": pos_tid,
                        "kind": "position",
                        "label": f"{ps.context_label} positions",
                        "population_id": ps.domain_id,
                        "frame_id": "world",
                        "stream_id": pop_stream_id,
                        "origin": pop_origin,
                    },
                    pos_vals,
                    pos_interp,
                    "same",
                )
            )
            shape_placement = {"position_track_id": pos_tid}
            if pop.directions is not None:
                dir_raw = np.asarray(pop.directions, dtype=np.float64)
                if dir_raw.shape != pos_arr.shape:
                    raise RecordingRefused(
                        f"population.directions must be finite with shape {pos_arr.shape}"
                    )
                dir_raw = _sanitize_finite_with_validity(
                    dir_raw, pop_valid, where="population.directions", fill=0.0
                )
                dn = np.linalg.norm(dir_raw, axis=-1, keepdims=True)
                if pop_valid is not None:
                    unmasked_zero = (dn[..., 0] <= 0.0) & (pop_valid == 1)
                    if np.any(unmasked_zero):
                        raise RecordingRefused("population.directions contains zero vector")
                    safe_dn = np.where(dn > 0.0, dn, 1.0)
                    dir_normed = np.where(pop_valid[..., None] == 1, dir_raw / safe_dn, 0.0)
                else:
                    if np.any(dn <= 0.0):
                        raise RecordingRefused("population.directions contains zero vector")
                    dir_normed = dir_raw / dn
                dir_arr = _norm_zero(np.ascontiguousarray(dir_normed, dtype=np.float64))
                dir_tid = f"{ps.domain_id}-direction"
                dir_vals: dict[str, Any] = {"value": {"p0": dir_arr}}
                if pop_valid is not None:
                    dir_vals["validity"] = {"p0": pop_valid}
                tracks.append(
                    rec.Track(
                        {
                            "track_id": dir_tid,
                            "kind": "direction",
                            "label": f"{ps.context_label} headings",
                            "population_id": ps.domain_id,
                            "frame_id": "world",
                            "stream_id": pop_stream_id,
                            "origin": pop_origin,
                        },
                        dir_vals,
                        (
                            {
                                "value": "slerp",
                                "max_gap_s": pop_gap,
                                "basis": "Decimated unit heading telemetry samples.",
                            }
                            if pt.size > 1
                            else {"value": "hold"}
                        ),
                        "same",
                    )
                )
                shape_placement["direction_track_id"] = dir_tid

        representations.append(
            {
                "representation_id": f"{ps.domain_id}-shape",
                "population_id": ps.domain_id,
                "frame_id": "world",
                "kind": ps.shape_kind,
                **dict(ps.shape_dimensions),
                **shape_placement,
                "origin": {
                    "kind": "prescribed",
                    "says": "Declared member geometry for population rendering.",
                },
            }
        )

        for q_name, q_spec in pop.quantities.items():
            q_tid = f"{ps.domain_id}-{q_name}"
            q_track = _make_quantity_track(
                q_tid,
                q_spec,
                stream_id=pop_stream_id,
                n_times=int(pt.size),
                max_gap=pop_gap,
                population_id=ps.domain_id,
                population_epoch="p0",
                default_origin=pop_origin,
                inherited_validity=pop_valid,
            )
            tracks.append(q_track)
            q_val_mask = q_track.values.get("validity", {}).get("p0")
            if q_val_mask is not None:
                if pop_valid is None:
                    t_masked = int(np.count_nonzero(q_val_mask == 0))
                    if t_masked > 0:
                        masked_samples_total += t_masked
                        checked_samples_total += int(q_val_mask.size)
                        validity_summary.setdefault("tracks", {})[q_tid] = {
                            "masked_sample_count": t_masked,
                            "total_sample_count": int(q_val_mask.size),
                        }
                elif q_spec.get("validity") is not None:
                    extra = int(np.count_nonzero((pop_valid == 1) & (q_val_mask == 0)))
                    if extra > 0:
                        masked_samples_total += extra
                        validity_summary.setdefault("tracks", {})[q_tid] = {
                            "masked_sample_count": int(np.count_nonzero(q_val_mask == 0)),
                            "total_sample_count": int(q_val_mask.size),
                        }

    # 2. Individual hero bodies (with optional body_model@1 rod_bacterium + simulated rotor phases)
    event_seq_by_time: dict[float, int] = {}

    def next_seq(t_val: float) -> int:
        seq = event_seq_by_time.get(t_val, 0)
        event_seq_by_time[t_val] = seq + 1
        return seq

    for hero in run_in.heroes:
        eid = _checked_id(hero.entity_id, "hero.entity_id")
        if eid in declared_entity_ids:
            raise RecordingRefused(f"Duplicate entity_id {eid!r} in run {run_in.run_id!r}")
        declared_entity_ids.add(eid)

        ht = rec.stream_times(hero.times, f"{run_in.run_id}.hero.{eid}")
        hero_valid = (
            _normalize_validity(
                hero.validity, (int(ht.size),), f"{run_in.run_id}.hero.{eid}.validity"
            )
            if hero.validity is not None
            else None
        )
        hero_valid_col = None if hero_valid is None else hero_valid[:, None]
        if hero_valid is not None:
            h_masked = int(np.count_nonzero(hero_valid == 0))
            masked_samples_total += h_masked
            checked_samples_total += int(hero_valid.size)
            if h_masked > 0:
                validity_summary.setdefault("heroes", {})[eid] = {
                    "valid_frames": int(np.count_nonzero(hero_valid == 1)),
                    "frame_count": int(ht.size),
                    "masked_sample_count": h_masked,
                }
        pos_raw = np.asarray(hero.positions, dtype=np.float64)
        if pos_raw.shape != (ht.size, 3):
            raise RecordingRefused(
                f"hero {eid!r} positions must be finite [{ht.size}, 3], got {pos_raw.shape}"
            )
        pos_arr = _norm_zero(
            np.ascontiguousarray(
                _sanitize_finite_with_validity(
                    pos_raw * l_scale, hero_valid, where=f"hero {eid!r} positions", fill=0.0
                ),
                dtype=np.float64,
            )
        )

        bm = hero.body_model
        capsule_axis = bm.capsule_axis if bm is not None else (1.0, 0.0, 0.0)
        if hero.orientations is not None:
            ori_arr = build_body_pose_quaternions_with_counter_roll(
                orientations=hero.orientations,
                body_roll_rad=hero.body_roll_rad,
                capsule_axis=capsule_axis,
                validity=hero_valid,
            )
        elif hero.headings is not None:
            ori_arr = build_body_pose_quaternions_with_counter_roll(
                headings=hero.headings,
                body_roll_rad=hero.body_roll_rad,
                capsule_axis=capsule_axis,
                validity=hero_valid,
            )
        else:
            base_q = np.broadcast_to(_IDENTITY_QUAT, (ht.size, 4)).copy()
            ori_arr = build_body_pose_quaternions_with_counter_roll(
                orientations=base_q,
                body_roll_rad=hero.body_roll_rad,
                capsule_axis=capsule_axis,
                validity=hero_valid,
            )

        hero_stream_id = f"{eid}-stream"
        hero_gap = float(np.max(np.diff(ht))) if ht.size > 1 else 1.0
        hero_origin = dict(hero.origin or sim_origin_default)

        # Determine if any discrete event falls strictly inside hero.times (exact segment cuts)
        hero_stream_cuts: list[float] = []
        ht_set = {float(x) for x in ht}
        for ev in hero.discrete_events:
            tv = float(ev.time_s)
            if tv in ht_set and float(ht[0]) < tv < float(ht[-1]) and tv not in hero_stream_cuts:
                hero_stream_cuts.append(tv)
        hero_stream_cuts.sort()
        streams.append(
            rec.Stream(hero_stream_id, f"{hero.label} viz telemetry", ht, tuple(hero_stream_cuts))
        )

        body_frame_id = f"{eid}-frame"
        pose_tid = f"{eid}-pose"
        frames.append(
            {
                "frame_id": body_frame_id,
                "parent_frame_id": "world",
                "pose_track_id": pose_tid,
                "origin": hero_origin,
            }
        )
        entities.append(
            {
                "id": eid,
                "label": hero.label,
                "type": _resolve_entity_type(hero.entity_type, is_engine, is_example),
                "instance_kind": "individual",
                "lifetime": always,
                "frame_id": body_frame_id,
            }
        )
        hero_pose_vals: dict[str, Any] = {
            "position": pos_arr[:, None, :],
            "orientation": ori_arr[:, None, :],
        }
        if hero_valid_col is not None:
            hero_pose_vals["validity"] = hero_valid_col
        tracks.append(
            rec.Track(
                {
                    "track_id": pose_tid,
                    "kind": "rigid_pose",
                    "label": f"{hero.label} rigid pose",
                    "entity_ids": [eid],
                    "frame_ids": [body_frame_id],
                    "parent_frame_id": "world",
                    "stream_id": hero_stream_id,
                    "origin": hero_origin,
                },
                hero_pose_vals,
                (
                    {
                        "position": "linear",
                        "orientation": "slerp",
                        "max_gap_s": hero_gap,
                        "basis": "Decimated rigid pose with exact counter-roll orientation.",
                    }
                    if ht.size > 1
                    else {"position": "hold", "orientation": "hold"}
                ),
                "same",
            )
        )

        # Body shape
        shape_id = f"{eid}-shape"
        if bm is not None:
            representations.append(
                {
                    "representation_id": shape_id,
                    "entity_id": eid,
                    "frame_id": body_frame_id,
                    "kind": "capsule",
                    "axis": _check_unit_vec3(bm.capsule_axis, f"{eid}.capsule_axis"),
                    "length": float(bm.capsule_length),
                    "radius": float(bm.capsule_radius),
                    "origin": {
                        "kind": "prescribed",
                        "says": "Declared capsule body geometry in body frame.",
                    },
                }
            )
        else:
            representations.append(
                {
                    "representation_id": shape_id,
                    "entity_id": eid,
                    "frame_id": body_frame_id,
                    "kind": "sphere",
                    "radius": 0.5,
                    "origin": {
                        "kind": "illustrative",
                        "says": "Default sphere marker for hero body entity.",
                    },
                }
            )

        # Optional explicit body counter-roll scalar track
        if hero.body_roll_rad is not None:
            roll_arr = np.asarray(hero.body_roll_rad, dtype=np.float64)
            if roll_arr.shape != (ht.size,):
                raise RecordingRefused(
                    f"hero {eid!r} body_roll_rad must be finite [{ht.size}], got {roll_arr.shape}"
                )
            roll_arr = _norm_zero(
                _sanitize_finite_with_validity(
                    roll_arr, hero_valid, where=f"hero {eid!r} body_roll_rad", fill=0.0
                )
            )
            roll_vals: dict[str, Any] = {"value": roll_arr[:, None]}
            if hero_valid_col is not None:
                roll_vals["validity"] = hero_valid_col
            tracks.append(
                rec.Track(
                    {
                        "track_id": f"{eid}-body-roll",
                        "kind": "quantity",
                        "label": f"{hero.label} counter-roll angle",
                        "entity_ids": [eid],
                        "stream_id": hero_stream_id,
                        "quantity": {
                            "meaning": "Unwrapped body counter-roll angle about its long axis",
                            "unit": "rad",
                            "role": "state",
                        },
                        "origin": {
                            "kind": hero.rotor_phase_origin,
                            "says": (
                                "Unwrapped body counter-roll integrated directly inside the "
                                "device step loop."
                                if hero.rotor_phase_origin == "simulated"
                                else "Body counter-roll reconstructed on host from angular rates."
                            ),
                        },
                    },
                    roll_vals,
                    (
                        {
                            "value": "linear",
                            "max_gap_s": hero_gap,
                            "basis": "Unwrapped body counter-roll trajectory.",
                        }
                        if ht.size > 1
                        else {"value": "hold"}
                    ),
                    "same",
                )
            )

        # Hero body scalar/categorical quantities
        hero_quantity_track_ids: dict[str, str] = {}
        for q_name, q_spec in hero.quantities.items():
            tid = f"{eid}-{q_name}"
            hero_quantity_track_ids[q_name] = tid
            hq_track = _make_quantity_track(
                tid,
                q_spec,
                stream_id=hero_stream_id,
                n_times=int(ht.size),
                max_gap=hero_gap,
                entity_ids=[eid],
                default_origin=hero_origin,
                inherited_validity=hero_valid_col,
            )
            tracks.append(hq_track)
            hq_mask = hq_track.values.get("validity")
            if hq_mask is not None:
                if hero_valid_col is None:
                    t_masked = int(np.count_nonzero(hq_mask == 0))
                    if t_masked > 0:
                        masked_samples_total += t_masked
                        checked_samples_total += int(hq_mask.size)
                        validity_summary.setdefault("tracks", {})[tid] = {
                            "masked_sample_count": t_masked,
                            "total_sample_count": int(hq_mask.size),
                        }
                elif q_spec.get("validity") is not None:
                    extra = int(np.count_nonzero((hero_valid_col == 1) & (hq_mask == 0)))
                    if extra > 0:
                        masked_samples_total += extra
                        validity_summary.setdefault("tracks", {})[tid] = {
                            "masked_sample_count": int(np.count_nonzero(hq_mask == 0)),
                            "total_sample_count": int(hq_mask.size),
                        }

        # Rotors, phase_attachment@1, motor states, and body_model@1
        rotor_entity_ids: list[str] = []
        turning_ports: list[dict[str, Any]] = []
        motor_state_tid: str | None = None
        motor_rate_tid: str | None = None

        if bm is not None and bm.rotors:
            n_rotors = len(bm.rotors)
            if hero.rotor_phases_rad is not None:
                phases_arr = np.asarray(hero.rotor_phases_rad, dtype=np.float64)
                if phases_arr.shape != (ht.size, n_rotors):
                    raise RecordingRefused(
                        f"hero {eid!r} rotor_phases_rad must be finite [{ht.size}, {n_rotors}], "
                        f"got {phases_arr.shape}"
                    )
                phases_arr = _norm_zero(
                    _sanitize_finite_with_validity(
                        phases_arr, hero_valid, where=f"hero {eid!r} rotor_phases_rad", fill=0.0
                    )
                )
                phase_origin_kind = hero.rotor_phase_origin
            elif hero.rotor_omega_rad_s is not None:
                phases_arr = reconstruct_rotor_phases_trapezoidal(
                    ht, hero.rotor_omega_rad_s, validity=hero_valid
                )
                if phases_arr.shape != (ht.size, n_rotors):
                    raise RecordingRefused(
                        f"hero {eid!r} rotor_omega_rad_s width {phases_arr.shape[1]} != "
                        f"len(body_model.rotors)={n_rotors}"
                    )
                phase_origin_kind = "reconstructed"
            else:
                raise RecordingRefused(
                    f"hero {eid!r} declares {n_rotors} rotors on body_model but supplies neither "
                    "rotor_phases_rad nor rotor_omega_rad_s"
                )

            phase_origin = {
                "kind": phase_origin_kind,
                "says": (
                    "Unwrapped shaft phase accumulated directly inside the device step loop "
                    "via trapezoidal integration of instantaneous shaft angular velocities."
                    if phase_origin_kind == "simulated"
                    else "Unwrapped shaft phase reconstructed on the host via trapezoidal "
                    "quadrature of decimated shaft angular velocities."
                ),
            }
            dir_words = {
                "positive": "counter-clockwise",
                "negative": "clockwise",
                "seen_from": "the distal tip of the filament looking toward the cell body",
            }

            for r_idx, rm in enumerate(bm.rotors):
                r_eid = _checked_id(f"{eid}-{rm.rotor_id}", "rotor entity_id")
                if r_eid in declared_entity_ids:
                    raise RecordingRefused(f"Duplicate rotor entity_id {r_eid!r}")
                declared_entity_ids.add(r_eid)
                rotor_entity_ids.append(r_eid)

                r_frame_id = f"{r_eid}-frame"
                r_phase_tid = f"{r_eid}-phase"
                mount_axis = _check_unit_vec3(rm.axis, f"{r_eid}.axis")
                mount_q = _from_to_quaternion((0.0, 0.0, 1.0), mount_axis)

                frames.append(
                    {
                        "frame_id": r_frame_id,
                        "parent_frame_id": body_frame_id,
                        "phase_attachment": {
                            "track_id": r_phase_tid,
                            "axis_in_mount": [0.0, 0.0, 1.0],
                            "mount": {
                                "position": [float(c) for c in rm.mount_position],
                                "orientation": [float(c) for c in mount_q],
                            },
                            "rest": {
                                "position": [0.0, 0.0, 0.0],
                                "orientation": [0.0, 0.0, 0.0, 1.0],
                            },
                        },
                        "origin": {
                            "kind": "prescribed",
                            "says": "Declared motor mount position and rotation axis on body.",
                        },
                    }
                )
                entities.append(
                    {
                        "id": r_eid,
                        "label": rm.label,
                        "type": _resolve_entity_type("cells.rotor", is_engine, is_example),
                        "instance_kind": "individual",
                        "lifetime": always,
                        "frame_id": r_frame_id,
                    }
                )
                relationships.append(
                    {
                        "kind": "part_of",
                        "from": r_eid,
                        "to": eid,
                        "intervals": [{"start_s": start_s, "end_s": None}],
                    }
                )
                phase_vals: dict[str, Any] = {
                    "value": np.ascontiguousarray(phases_arr[:, r_idx : r_idx + 1])
                }
                if hero_valid_col is not None:
                    phase_vals["validity"] = hero_valid_col
                tracks.append(
                    rec.Track(
                        {
                            "track_id": r_phase_tid,
                            "kind": "phase",
                            "label": f"Unwrapped phase of {rm.label}",
                            "entity_ids": [r_eid],
                            "unit": "rad",
                            "unwrapped": True,
                            "stream_id": hero_stream_id,
                            "direction_words": dir_words,
                            "zero_definition": "Shaft phase at simulation start",
                            "origin": phase_origin,
                        },
                        phase_vals,
                        (
                            {
                                "value": "phase_linear",
                                "max_gap_s": hero_gap,
                                "basis": "Continuous unwrapped rotor shaft phase.",
                            }
                            if ht.size > 1
                            else {"value": "hold"}
                        ),
                        "same",
                    )
                )
                turning_ports.append(
                    {
                        "entity_id": r_eid,
                        "frame_id": r_frame_id,
                        "role": rm.role,
                        "leaves": rm.leaves,
                        "foot": rm.foot,
                    }
                )

            # Optional motor CW/CCW categorical state track (can live on compact switch stream!)
            if hero.motor_states is not None:
                m_cats = _normalize_categories(
                    hero.motor_state_categories or _DEFAULT_MOTOR_CATEGORIES,
                    f"{eid}-motor-state",
                )
                m_raw = np.asarray(hero.motor_states)
                if m_raw.ndim != 2 or m_raw.shape[1] != n_rotors:
                    raise RecordingRefused(
                        f"hero {eid!r} motor_states must have shape [T, {n_rotors}], "
                        f"got {m_raw.shape}"
                    )
                if hero.motor_state_times is not None:
                    sw_t = rec.stream_times(hero.motor_state_times, f"{eid}.motor_state_times")
                    if m_raw.shape[0] != sw_t.size:
                        raise RecordingRefused(
                            f"hero {eid!r} motor_states rows {m_raw.shape[0]} != "
                            f"len(motor_state_times) {sw_t.size}"
                        )
                    sw_stream_id = f"{eid}-switches"
                    streams.append(
                        rec.Stream(sw_stream_id, f"{hero.label} discrete motor switches", sw_t)
                    )
                    m_stream_id = sw_stream_id
                    rotor_valid_mat = None
                else:
                    if m_raw.shape[0] != ht.size:
                        raise RecordingRefused(
                            f"hero {eid!r} motor_states rows {m_raw.shape[0]} != len(times) "
                            f"{ht.size}"
                        )
                    m_stream_id = hero_stream_id
                    rotor_valid_mat = (
                        np.ascontiguousarray(
                            np.broadcast_to(hero_valid_col, (int(ht.size), n_rotors)),
                            dtype=np.uint8,
                        )
                        if hero_valid_col is not None
                        else None
                    )
                m_vals = _prepare_categorical(
                    m_raw, f"{eid}-motor-state", m_cats, validity=rotor_valid_mat
                )
                motor_state_tid = f"{eid}-motor-state"
                m_track_vals: dict[str, Any] = {"value": m_vals}
                if rotor_valid_mat is not None:
                    m_track_vals["validity"] = rotor_valid_mat
                tracks.append(
                    rec.Track(
                        {
                            "track_id": motor_state_tid,
                            "kind": "quantity",
                            "label": f"{hero.label} motor rotation state",
                            "entity_ids": rotor_entity_ids,
                            "stream_id": m_stream_id,
                            "quantity": {
                                "meaning": "Discrete rotation direction state of each motor",
                                "unit": "1",
                                "role": "categorical",
                                "categories": m_cats,
                            },
                            "origin": hero_origin,
                        },
                        m_track_vals,
                        {"value": "hold", "basis": "Piecewise constant between discrete switches."},
                        "after" if m_stream_id == hero_stream_id and hero_stream_cuts else "same",
                    )
                )
                for tp in turning_ports:
                    tp["state_track_id"] = motor_state_tid

            # Optional signed shaft angular velocity rate track (for motor beads display)
            if hero.rotor_omega_rad_s is not None:
                om_arr = np.asarray(hero.rotor_omega_rad_s, dtype=np.float64)
                if om_arr.shape != (ht.size, n_rotors):
                    raise RecordingRefused(
                        f"hero {eid!r} rotor_omega_rad_s must be finite [{ht.size}, {n_rotors}]"
                    )
                om_arr = _norm_zero(
                    _sanitize_finite_with_validity(
                        om_arr, hero_valid, where=f"hero {eid!r} rotor_omega_rad_s", fill=0.0
                    )
                )
                motor_rate_tid = f"{eid}-motor-omega"
                om_vals: dict[str, Any] = {"value": om_arr}
                if hero_valid_col is not None:
                    om_vals["validity"] = np.ascontiguousarray(
                        np.broadcast_to(hero_valid_col, (int(ht.size), n_rotors)), dtype=np.uint8
                    )
                tracks.append(
                    rec.Track(
                        {
                            "track_id": motor_rate_tid,
                            "kind": "quantity",
                            "label": f"{hero.label} shaft angular velocity",
                            "entity_ids": rotor_entity_ids,
                            "stream_id": hero_stream_id,
                            "quantity": {
                                "meaning": "Instantaneous motor shaft angular velocity",
                                "unit": "rad/s",
                                "role": "rate",
                                "sign": "positive counter-clockwise, negative clockwise",
                            },
                            "origin": hero_origin,
                        },
                        om_vals,
                        (
                            {
                                "value": "linear",
                                "max_gap_s": hero_gap,
                                "basis": "Simulated shaft angular velocity at recorded samples.",
                            }
                            if ht.size > 1
                            else {"value": "hold"}
                        ),
                        "same",
                    )
                )

        # Build body_model@1 entry
        if bm is not None:
            ports: dict[str, Any] = {
                "pose": {"frame_id": body_frame_id},
                "shape": {"representation_id": shape_id, "stands_for": bm.stands_for},
            }
            if turning_ports:
                ports["turning"] = turning_ports
            places: list[dict[str, Any]] = []
            if bm.envelope_track and bm.envelope_track in hero_quantity_track_ids:
                places.append(
                    {
                        "track_id": hero_quantity_track_ids[bm.envelope_track],
                        "place": "envelope",
                        "display": "tint",
                    }
                )
            if bm.cytoplasm_track and bm.cytoplasm_track in hero_quantity_track_ids:
                places.append(
                    {
                        "track_id": hero_quantity_track_ids[bm.cytoplasm_track],
                        "place": "cytoplasm",
                        "display": "level",
                    }
                )
            if bm.filament_track and motor_state_tid is not None:
                places.append(
                    {"track_id": motor_state_tid, "place": "filament", "display": "tint"}
                )
            elif motor_state_tid is not None and turning_ports:
                places.append(
                    {"track_id": motor_state_tid, "place": "filament", "display": "tint"}
                )
            if bm.motor_rate_track and motor_rate_tid is not None:
                places.append({"track_id": motor_rate_tid, "place": "motor", "display": "beads"})
            if places:
                ports["places"] = places
            body_models.append(
                {
                    "body_model_id": f"{eid}-model",
                    "entity_id": eid,
                    "kind": bm.kind,
                    "taxon": rec.check_taxon(bm.taxon, f"{eid}.body_model.taxon"),
                    "origin": {"kind": "illustrative", "says": bm.origin_says},
                    "ports": ports,
                }
            )

        # Hero discrete switch events
        sw_time_set = (
            {float(x) for x in hero.motor_state_times}
            if hero.motor_state_times is not None
            else ht_set
        )
        for ev_idx, ev in enumerate(hero.discrete_events):
            tv = float(ev.time_s)
            if not math.isfinite(tv) or not (start_s <= tv <= end_s):
                raise RecordingRefused(
                    f"DiscreteSwitchEvent time {tv!r} lies outside run range [{start_s}, {end_s}]"
                )
            if ev.entity_id is not None and not is_known_entity_id(ev.entity_id):
                raise RecordingRefused(
                    f"DiscreteSwitchEvent references undeclared entity_id {ev.entity_id!r}"
                )
            ev_entity = ev.entity_id if ev.entity_id is not None else eid
            ev_doc: dict[str, Any] = {
                "event_id": alloc_event_id(f"{eid}-ev-{ev_idx}"),
                "kind": _resolve_event_kind(ev.event_kind, is_engine, is_example),
                "timing": {"kind": "exact", "time_s": tv, "sequence": next_seq(tv)},
                "entity_ids": [ev_entity],
                "origin": {"kind": ev.origin_kind, "says": ev.origin_says},
                "state_change": {
                    "channel": ev.channel,
                    "from": int(ev.prev_code),
                    "to": int(ev.next_code),
                },
            }
            if ev.step_index is not None:
                ev_doc["state_change"]["step_index"] = int(ev.step_index)
            if ev.world_id is not None:
                ev_doc["state_change"]["world_id"] = _serialize_world_id(
                    ev.world_id, "event.world_id"
                )
            if ev.label:
                ev_doc["label"] = ev.label
            if motor_state_tid is not None and tv in sw_time_set:
                ev_doc["continuity"] = [{"track_id": motor_state_tid, "continuous": False}]
            events_out.append(ev_doc)

    # 3. Analytical spatial fields (field_rule@1)
    for fr in run_in.field_rules:
        fid = _checked_id(fr.field_id, "field_id")
        ensure_context_entity(fr.entity_id, "Medium", "gpu_replay.medium")
        if fr.epochs is not None and fr.epoch_rules is not None:
            ep_list = fr.epochs
            rules_map = {k: dict(v) for k, v in fr.epoch_rules.items()}
        else:
            ep_list = (("e0", start_s, None),)
            rules_map = {"e0": dict(fr.rule)}
        fields_out.append(
            rec.Field(
                fields={
                    "field_id": fid,
                    "label": fr.label,
                    "entity_id": fr.entity_id,
                    "frame_id": fr.frame_id,
                    "quantity": {"meaning": fr.meaning, "unit": fr.unit, "role": fr.role},
                },
                rule=rules_map,
                epochs=ep_list,
            )
        )

    # 4. Continuum grid fields (field_grid@1) and optional body-field exchange (field_exchange@1)
    for fg in run_in.field_grids:
        fid = _checked_id(fg.field_id, "field_id")
        ensure_context_entity(fg.entity_id, "Medium", "gpu_replay.medium")
        ft = rec.stream_times(fg.times, f"{run_in.run_id}.field.{fid}")
        f_stream_id = f"{fid}-stream"
        streams.append(rec.Stream(f_stream_id, f"{fg.label} grid samples", ft))
        f_gap = float(np.max(np.diff(ft))) if ft.size > 1 else 1.0

        f_vals_raw = np.asarray(fg.values)
        f_dtype = np.float32 if f_vals_raw.dtype == np.float32 else np.float64
        f_vals = _norm_zero(np.ascontiguousarray(f_vals_raw, dtype=f_dtype))
        f_policy = dict(
            fg.policy
            or (
                {
                    "value": "linear",
                    "max_gap_s": f_gap,
                    "basis": "Piecewise linear interpolation between continuum grid samples.",
                }
                if ft.size > 1
                else {"value": "hold", "basis": "Single grid snapshot."}
            )
        )
        f_origin = dict(fg.origin or sim_origin_default)
        validity_map = (
            {"g0": np.ascontiguousarray(fg.validity, dtype=np.uint8)}
            if fg.validity is not None
            else {}
        )
        present_map = (
            {"g0": np.ascontiguousarray(fg.present, dtype=np.uint8)}
            if fg.present is not None
            else {}
        )
        fields_out.append(
            rec.Field(
                fields={
                    "field_id": fid,
                    "label": fg.label,
                    "entity_id": fg.entity_id,
                    "frame_id": fg.frame_id,
                    "quantity": {"meaning": fg.meaning, "unit": fg.unit, "role": fg.role},
                },
                epochs=(("g0", start_s, None),),
                grid={"g0": dict(fg.grid)},
                stream_id=f_stream_id,
                values={"g0": f_vals},
                validity=validity_map,
                present=present_map,
                policy=f_policy,
                origin=f_origin,
            )
        )

        if fg.exchange is not None:
            ex = fg.exchange
            ex_t = rec.stream_times(ex.times, f"{run_in.run_id}.exchange.{ex.track_id}")
            if np.array_equal(ex_t, ft):
                ex_stream_id = f_stream_id
            else:
                ex_stream_id = f"{ex.track_id}-stream"
                streams.append(rec.Stream(ex_stream_id, f"{ex.label} exchange samples", ex_t))
            ex_fields: dict[str, Any] = {
                "track_id": _checked_id(ex.track_id, "exchange.track_id"),
                "kind": "exchange",
                "label": ex.label,
                "field_id": fid,
                "stream_id": ex_stream_id,
                "amount": {
                    "meaning": ex.amount_meaning,
                    "unit": ex.amount_unit,
                    "positive": ex.positive,
                },
                "origin": dict(ex.origin or sim_origin_default),
            }
            ex_cell = np.ascontiguousarray(ex.cell, dtype=np.uint32)
            ex_amt_raw = np.asarray(ex.amount)
            ex_amt_dt = np.float32 if ex_amt_raw.dtype == np.float32 else np.float64
            ex_amt = _norm_zero(np.ascontiguousarray(ex_amt_raw, dtype=ex_amt_dt))
            ex_val = np.ascontiguousarray(ex.validity, dtype=np.uint8)
            if ex.population_id is not None:
                ex_fields["population_id"] = ex.population_id
                ex_key: Any = ("g0", "p0")
            elif ex.entity_ids is not None:
                ex_fields["entity_ids"] = list(ex.entity_ids)
                ex_key = "g0"
            else:
                raise RecordingRefused(
                    f"FieldExchangeSpec {ex.track_id!r} requires entity_ids or population_id"
                )
            tracks.append(
                rec.Exchange(
                    ex_fields,
                    cell={ex_key: ex_cell},
                    amount={ex_key: ex_amt},
                    validity={ex_key: ex_val},
                )
            )

    # 5. Run-level discrete events (including population-member <domain>:<number> events)
    for ev_idx, ev in enumerate(run_in.events):
        tv = float(ev.time_s)
        if not math.isfinite(tv) or not (start_s <= tv <= end_s):
            raise RecordingRefused(
                f"Run event time {tv!r} lies outside run range [{start_s}, {end_s}]"
            )
        if ev.entity_id is not None and not is_known_entity_id(ev.entity_id):
            raise RecordingRefused(
                f"Run DiscreteSwitchEvent references undeclared entity_id {ev.entity_id!r}"
            )
        ev_entities = [ev.entity_id] if ev.entity_id is not None else []
        ev_doc = {
            "event_id": alloc_event_id(f"run-ev-{ev_idx}"),
            "kind": _resolve_event_kind(ev.event_kind, is_engine, is_example),
            "timing": {"kind": "exact", "time_s": tv, "sequence": next_seq(tv)},
            "entity_ids": ev_entities,
            "origin": {"kind": ev.origin_kind, "says": ev.origin_says},
            "state_change": {
                "channel": ev.channel,
                "from": int(ev.prev_code),
                "to": int(ev.next_code),
            },
        }
        if ev.step_index is not None:
            ev_doc["state_change"]["step_index"] = int(ev.step_index)
        if ev.world_id is not None:
            ev_doc["state_change"]["world_id"] = _serialize_world_id(
                ev.world_id, "event.world_id"
            )
        if ev.label:
            ev_doc["label"] = ev.label
        events_out.append(ev_doc)

    # Guard against silent event drop when recording_metadata claims recorded events
    rmeta = dict(run_in.recording_metadata)
    declared_horizon_s = _resolve_declared_horizon(rmeta)
    if declared_horizon_s is not None and declared_horizon_s < start_s:
        raise RecordingRefused(
            f"Run {run_in.run_id!r} declared horizon {declared_horizon_s!r} s precedes "
            f"start_s {start_s!r} s"
        )
    uncovered_tail = declared_horizon_s is not None and end_s < declared_horizon_s
    view_end_s = declared_horizon_s if uncovered_tail else end_s
    ev_meta_in = run_in.evidence.get("discrete_events")
    ev_meta_dict = dict(ev_meta_in) if isinstance(ev_meta_in, Mapping) else {}
    raw_claimed_events = rmeta.get("discrete_event_count")
    claimed_events = (
        _check_nonneg_int(
            raw_claimed_events, f"Run {run_in.run_id!r} recording_metadata['discrete_event_count']"
        )
        if raw_claimed_events is not None
        else None
    )
    if (
        claimed_events is not None
        and len(events_out) < claimed_events
        and not bool(ev_meta_dict.get("discarded_explicitly"))
    ):
        raise RecordingRefused(
            f"Run {run_in.run_id!r} recording_metadata reports {claimed_events} discrete event(s) "
            f"but only {len(events_out)} event(s) were supplied to the package; attach all "
            "recorded events to population or hero streams or explicitly opt in to discarding them"
        )

    # 6. Detail declarations (physical_approximation + recording_reduction)
    phys_list: list[dict[str, Any]] = [dict(p) for p in run_in.physical_approximations]
    if not phys_list:
        if run_in.schema is not None and run_in.schema.physical_approximation is not None:
            phys_list.append(dict(run_in.schema.physical_approximation))
        else:
            model_name = run_in.schema.model_id if run_in.schema is not None else "cells-gpu-run"
            default_phys: dict[str, Any] = {
                "id": "gpu-window-model",
                "applies_to": "run",
                "says": (
                    f"Vectorized Cells simulation ({model_name}) exported passively from "
                    "host-resident telemetry arrays."
                ),
            }
            if (
                is_engine
                and not is_example
                and run_in.schema is not None
                and run_in.schema.piece_id
            ):
                default_phys["pieces"] = [
                    {"id": run_in.schema.piece_id, "role": run_in.schema.piece_role}
                ]
            phys_list.append(default_phys)

    red_list: list[dict[str, Any]] = [dict(r) for r in run_in.recording_reductions]
    if rmeta.get("tier") == "viz" and not any(r.get("id") == "viz-decimation" for r in red_list):
        stride = rmeta.get("viz_stride")
        hz = rmeta.get("viz_hz")
        chans = rmeta.get("viz_channels")
        red_list.append(
            {
                "id": "viz-decimation",
                "applies_to": "run",
                "stage": "source",
                "says": (
                    f"Decimated telemetry recorded on device at tier='viz' "
                    f"(viz_stride={stride}, viz_hz={hz}, channels={chans})."
                ),
                "sampling": f"stride={stride}" if stride is not None else "decimated",
            }
        )
    if masked_samples_total > 0 and not any(
        r.get("id") == "masked-invalid-samples" for r in red_list
    ):
        red_list.append(
            {
                "id": "masked-invalid-samples",
                "applies_to": "run",
                "stage": "source",
                "says": (
                    f"Masked {masked_samples_total} invalid or post-refusal sample(s) out of "
                    f"{checked_samples_total} across exported tracks via validity=0 masks."
                ),
                "filtering": f"masked={masked_samples_total}/{checked_samples_total}",
            }
        )
    raw_ov_meta = rmeta.get("discrete_event_overflow", 0)
    raw_ov_ev = ev_meta_dict.get("overflow_count", 0)
    if (
        isinstance(raw_ov_meta, bool)
        or not isinstance(raw_ov_meta, int)
        or raw_ov_meta < 0
        or isinstance(raw_ov_ev, bool)
        or not isinstance(raw_ov_ev, int)
        or raw_ov_ev < 0
    ):
        raise RecordingRefused(
            f"Run {run_in.run_id!r} discrete_event_overflow must be a non-negative integer"
        )
    eff_overflow = max(raw_ov_meta, raw_ov_ev)
    if eff_overflow > 0 and not any(r.get("id") == "discrete-event-overflow" for r in red_list):
        red_list.append(
            {
                "id": "discrete-event-overflow",
                "applies_to": "run",
                "stage": "source",
                "says": (
                    f"Discrete event buffer overflowed: exported {len(events_out)} event(s) "
                    f"and lost {eff_overflow} additional event(s) past the per-window cap."
                ),
                "selection": f"kept={len(events_out)}, overflow={eff_overflow}",
            }
        )
    discarded_count = int(ev_meta_dict.get("discarded_count", 0) or 0)
    if discarded_count > 0 and not any(
        r.get("id") == "discrete-event-discarded" for r in red_list
    ):
        red_list.append(
            {
                "id": "discrete-event-discarded",
                "applies_to": "run",
                "stage": "source",
                "says": (
                    f"Caller explicitly allowed discarding {discarded_count} recorded discrete "
                    "event(s) outside exported hero/population targets."
                ),
                "selection": f"exported={len(events_out)}, discarded={discarded_count}",
            }
        )
    if uncovered_tail and not any(r.get("id") == "uncovered-horizon-tail" for r in red_list):
        assert declared_horizon_s is not None
        red_list.append(
            {
                "id": "uncovered-horizon-tail",
                "applies_to": "run",
                "stage": "source",
                "says": (
                    f"Recorded telemetry stops at {end_s:g} s before declared simulation horizon "
                    f"{declared_horizon_s:g} s; tail ({end_s:g}, {declared_horizon_s:g}] s is "
                    "unrecorded."
                ),
                "sampling": f"recorded_end_s={end_s:g}, horizon_s={declared_horizon_s:g}",
            }
        )

    eff_status: Literal["complete", "partial", "failed"] = (
        "partial"
        if (uncovered_tail and run_in.completion_status == "complete")
        else run_in.completion_status
    )
    completion: dict[str, Any] = {
        "status": eff_status,
        "valid_intervals": [{"start_s": start_s, "end_s": end_s}],
    }
    if eff_status != "complete":
        if uncovered_tail:
            assert declared_horizon_s is not None
            tail_note = (
                f"Recorded telemetry ends at {end_s:g} s before declared simulation horizon "
                f"{declared_horizon_s:g} s (uncovered tail ({end_s:g}, {declared_horizon_s:g}] s)."
            )
            if run_in.completion_reason:
                if "uncovered tail" in run_in.completion_reason:
                    completion["reason"] = run_in.completion_reason
                else:
                    completion["reason"] = f"{run_in.completion_reason} {tail_note}"
            else:
                completion["reason"] = tail_note
        else:
            completion["reason"] = run_in.completion_reason or "Run ended before declared horizon."

    view: dict[str, Any] = {
        "time": {"origin": run_in.time_origin, "start_s": start_s, "end_s": view_end_s},
        "completion": completion,
        "coordinates": {
            "handedness": "right",
            "length_unit": length_unit,
            "quaternion_order": "xyzw",
        },
        "frames": frames,
        "entities": entities,
        "relationships": relationships,
        "representations": representations,
        "unavailable": [],
        "detail": {
            "physical_approximation": phys_list,
            "recording_reduction": red_list,
            "rendering_representation": [],
        },
    }
    if body_models:
        view["body_models"] = body_models

    evidence: dict[str, Any] = {
        "adapter": RECORDER,
        "length_unit": length_unit,
        "length_scale": l_scale,
    }
    if git_revision is not None:
        evidence["git_revision"] = git_revision
    if git_clean is not None:
        evidence["git_clean"] = git_clean
    if rmeta:
        evidence["recording"] = rmeta
    if declared_horizon_s is not None:
        evidence["horizon_coverage"] = {
            "recorded_end_s": end_s,
            "declared_horizon_s": declared_horizon_s,
            "uncovered_tail_s": max(0.0, declared_horizon_s - end_s),
            "covers_horizon": not uncovered_tail,
        }
    if validity_summary:
        evidence["validity_summary"] = validity_summary
    if events_out or eff_overflow > 0 or ev_meta_dict:
        ev_summary = {
            "recorded_count": int(
                ev_meta_dict.get("recorded_count", max(len(events_out), claimed_events or 0))
            ),
            "exported_count": len(events_out),
            "discarded_count": discarded_count,
            "overflow_count": eff_overflow,
            "truncated": eff_overflow > 0,
        }
        if ev_meta_dict.get("discarded_explicitly"):
            ev_summary["discarded_explicitly"] = True
        evidence["discrete_events"] = ev_summary
    for k, v in run_in.evidence.items():
        if k not in (
            "run_id",
            "recorder",
            "source",
            "discrete_events",
            "validity_summary",
            "horizon_coverage",
        ):
            evidence[k] = v

    return rec.Run(
        run_id=run_in.run_id,
        case_id=run_in.case_id,
        label=run_in.label,
        view=view,
        streams=tuple(streams),
        tracks=tuple(tracks),
        events=tuple(events_out),
        evidence=evidence,
        parameters=dict(run_in.parameters),
        domains=tuple(domains),
        replicate=run_in.replicate,
        fields=tuple(fields_out),
    )


def export_gpu_spatial_replay(
    directory: str | Path,
    *,
    runs: Sequence[GpuReplayRunInput],
    metadata: GpuReplayPackageMetadata,
    parameters: Sequence[Mapping[str, Any]] = (),
    comparisons: Sequence[Mapping[str, Any]] = (),
    presentation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write and validate a ``cells.experiment_package@3`` bundle from host GPU telemetry.

    Supports single-run packages and multi-run ``comparisons`` (``control``, ``sweep``, ``models``),
    ``populations@1``, ``body_model@1`` (``rod_bacterium`` with ``"simulated"`` rotor phase tracks),
    ``events@1``, ``field_rule@1``, and ``field_grid@1`` / ``field_exchange@1``.
    """
    if not runs:
        raise RecordingRefused("export_gpu_spatial_replay requires at least one GpuReplayRunInput")

    if metadata.created_utc is None:
        created_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        if not isinstance(metadata.created_utc, str) or not re.fullmatch(
            C.CREATED_PATTERN, metadata.created_utc
        ):
            raise RecordingRefused(
                f"created_utc must match YYYY-MM-DDTHH:MM:SSZ, got {metadata.created_utc!r}"
            )
        created_str = metadata.created_utc

    src = rec.engine_source() if metadata.source is None else metadata.source
    statement = rec.source_statement(src)
    is_engine = statement.get("engine") is not False
    is_example = metadata.example is not None
    git_revision: str | None = None
    git_clean: bool | None = None
    if statement.get("frozen_snapshot") is True:
        git_revision = str(statement["git_revision"])
        git_clean = bool(statement["clean"])
    elif is_engine:
        git_revision, git_clean = _checkout_git_identity()

    built_runs = [
        _build_run(
            run_in,
            is_engine=is_engine,
            is_example=is_example,
            git_revision=git_revision,
            git_clean=git_clean,
        )
        for run_in in runs
    ]

    prov = dict(metadata.provenance)
    prov.setdefault("bridge", RECORDER)
    if git_revision is not None:
        prov.setdefault("git_revision", git_revision)
    if git_clean is not None:
        prov.setdefault("git_clean", git_clean)

    return rec.write(
        directory,
        experiment=dict(metadata.experiment),
        subjects=[dict(s) for s in metadata.subjects],
        runs=built_runs,
        provenance=prov,
        created_utc=created_str,
        licence=metadata.licence,
        visibility=metadata.visibility,
        source=src,
        example=None if metadata.example is None else dict(metadata.example),
        parameters=[dict(p) for p in parameters],
        comparisons=[dict(c) for c in comparisons],
        presentation=None if presentation is None else dict(presentation),
    )


def _reduce_telemetry_channel(
    cname: str,
    arr: np.ndarray,
    n_times: int,
    n_worlds: int,
    cs: VizChannelSpec | None,
    channel_reducers: Mapping[str, Any] | None,
    *,
    validity: np.ndarray | None = None,
) -> np.ndarray:
    """Validate shape and reduce a ``[T, B, ...]`` telemetry channel to scalar ``[T, B]``.

    Fails closed with ``RecordingRefused`` when a higher-rank channel lacks an explicit reduction
    in ``channel_reducers`` or ``VizChannelSpec.reduction`` (never silently drops telemetry).
    When ``validity`` is provided on a floating channel, unmasked non-finite entries fail closed
    while masked (``validity == 0``) entries are sanitized to ``0.0`` before reduction.
    """
    if arr.ndim < 2 or arr.shape[:2] != (n_times, n_worlds):
        raise RecordingRefused(
            f"Telemetry channel {cname!r} has shape {arr.shape}, expected leading "
            f"({n_times}, {n_worlds}, ...)"
        )
    if validity is not None and np.issubdtype(arr.dtype, np.floating):
        arr = _sanitize_finite_with_validity(
            arr, validity, where=f"Telemetry channel {cname!r}", fill=0.0
        )
    if arr.ndim == 2:
        return arr

    reducer = None
    if channel_reducers is not None and cname in channel_reducers:
        reducer = channel_reducers[cname]
    elif cs is not None and cs.reduction not in (None, "none"):
        reducer = cs.reduction

    if reducer is None or reducer == "none":
        raise RecordingRefused(
            f"Telemetry channel {cname!r} has non-scalar shape {arr.shape}; declare "
            f"VizChannelSpec(reduction='sum'|'mean'|'max'|'min'|'norm'|<index>) or pass "
            f"channel_reducers={{ {cname!r}: ... }} so higher-rank channels are never dropped"
        )
    if callable(reducer):
        out = np.asarray(reducer(arr))
        if out.shape != (n_times, n_worlds):
            raise RecordingRefused(
                f"Custom channel reducer for {cname!r} returned shape {out.shape}, "
                f"expected ({n_times}, {n_worlds})"
            )
        return out
    if isinstance(reducer, bool):
        raise RecordingRefused(f"Channel reducer for {cname!r} cannot be bool: {reducer!r}")
    if isinstance(reducer, int):
        if arr.ndim != 3 or reducer < 0 or reducer >= arr.shape[2]:
            raise RecordingRefused(
                f"Integer reducer index {reducer!r} out of bounds for channel {cname!r} "
                f"of shape {arr.shape}"
            )
        return arr[:, :, reducer]
    tail_axes = tuple(range(2, arr.ndim))
    if reducer == "sum":
        return np.sum(arr, axis=tail_axes)
    if reducer == "mean":
        return np.mean(arr, axis=tail_axes)
    if reducer == "max":
        return np.max(arr, axis=tail_axes)
    if reducer == "min":
        return np.min(arr, axis=tail_axes)
    if reducer == "norm":
        return np.linalg.norm(arr.reshape(n_times, n_worlds, -1), axis=-1)
    raise RecordingRefused(f"Unsupported channel reducer {reducer!r} for {cname!r}")


def gpu_run_input_from_viz_telemetry(
    viz_telemetry: Any,
    *,
    run_id: str,
    case_id: str,
    label: str,
    schema: ModelVizSchema,
    world_ids: Sequence[int] | None = None,
    hero_world_ids: Sequence[int] = (),
    default_positions: np.ndarray | None = None,
    field_rules: Sequence[FieldRuleSpec] = (),
    field_grids: Sequence[FieldGridSpec] = (),
    parameters: Mapping[str, Any] = (),
    replicate: int | None = None,
    recording_metadata: Mapping[str, Any] = (),
    length_scale: float = 1.0,
    channel_reducers: Mapping[str, Any] | None = None,
    allow_discard_events: bool = False,
    completion_status: Literal["complete", "partial", "failed"] | None = None,
    completion_reason: str | None = None,
) -> GpuReplayRunInput:
    """Pure-host builder from duck-typed ``VizTrajectory`` host arrays to ``GpuReplayRunInput``.

    Reads ``times`` (``[T]``), ``valid`` (optional ``[T, B]`` 0/1 mask propagated to every
    position/pose/direction and quantity track), ``channels`` (mapping of ``name -> [T, B, ...]``),
    optional ``rotor_phases_rad`` (``[T, B, n_rotors]``), optional ``body_roll_rad`` (``[T, B]``),
    optional ``discrete_events`` and ``discrete_event_overflow``, and ``rotor_phase_origin``
    without importing ``cells.execution``.

    - Population exports preserve all per-world discrete events as ``@3`` ``events@1`` entries
      attached to their exact population member IDs (``<domain_id>:<number>``).
    - Events that cannot be routed to any exported hero or population member fail closed with
      ``RecordingRefused`` unless ``allow_discard_events=True``.
    - Higher-rank channels ``[T, B, M, ...]`` require an explicit ``VizChannelSpec.reduction`` or
      ``channel_reducers[name]`` and otherwise fail closed with ``RecordingRefused``.
    """
    if type(allow_discard_events) is not bool:
        raise RecordingRefused("allow_discard_events must be a bool")
    times = rec.stream_times(viz_telemetry.times, "viz_telemetry.times")
    channels = getattr(viz_telemetry, "channels", {})
    raw_all_wids = tuple(
        world_ids if world_ids is not None else getattr(viz_telemetry, "world_ids", ())
    )
    if not raw_all_wids:
        raise RecordingRefused("viz_telemetry must declare non-empty world_ids")
    norm_wids: list[Any] = []
    seen_wids: set[Any] = set()
    serialized_wids: list[Any] = []
    for raw_w in raw_all_wids:
        if isinstance(raw_w, (bool, np.bool_)):
            raise RecordingRefused(f"viz_telemetry world_id cannot be a bool: {raw_w!r}")
        w = int(raw_w) if isinstance(raw_w, (int, np.integer)) else raw_w
        ser_w = _serialize_world_id(w, "viz_telemetry.world_ids")
        if w in seen_wids:
            raise RecordingRefused(f"Duplicate world_id {w!r} in viz_telemetry.world_ids")
        seen_wids.add(w)
        norm_wids.append(w)
        serialized_wids.append(ser_w)
    all_wids = tuple(norm_wids)
    n_worlds = len(all_wids)
    wid_to_idx = {wid: i for i, wid in enumerate(all_wids)}
    ch_specs = schema.channel_map()

    raw_valid = getattr(viz_telemetry, "valid", None)
    valid_arr = (
        _normalize_validity(raw_valid, (int(times.size), n_worlds), "viz_telemetry.valid")
        if raw_valid is not None
        else None
    )

    if "position" in channels:
        positions = np.asarray(channels["position"], dtype=np.float64)
    elif default_positions is not None:
        positions = np.asarray(default_positions, dtype=np.float64)
    else:
        # Deterministic spatial layout along x-axis when a non-spatial ODE model is exported
        grid_x = np.arange(n_worlds, dtype=np.float64) * 5.0
        positions = np.zeros((times.size, n_worlds, 3), dtype=np.float64)
        positions[:, :, 0] = grid_x[None, :]

    orientations = (
        np.asarray(channels["orientation"], dtype=np.float64)
        if "orientation" in channels
        else None
    )
    headings = (
        np.asarray(channels["heading"], dtype=np.float64) if "heading" in channels else None
    )
    rotor_phases = getattr(viz_telemetry, "rotor_phases_rad", None)
    body_roll = getattr(viz_telemetry, "body_roll_rad", None)
    rotor_omega = channels.get("rotor_omega_rad_s")
    motor_states = channels.get("motor_state")
    phase_origin = getattr(viz_telemetry, "rotor_phase_origin", "simulated")
    raw_events = tuple(getattr(viz_telemetry, "discrete_events", ()))

    raw_vt_ov = getattr(viz_telemetry, "discrete_event_overflow", 0)
    vt_overflow = 0 if raw_vt_ov is None else raw_vt_ov
    if isinstance(vt_overflow, bool) or not isinstance(vt_overflow, (int, np.integer)) or int(
        vt_overflow
    ) < 0:
        raise RecordingRefused(
            f"viz_telemetry.discrete_event_overflow must be a non-negative integer, "
            f"got {vt_overflow!r}"
        )
    vt_overflow_int = int(vt_overflow)

    rmeta = dict(recording_metadata)
    declared_horizon_s = _resolve_declared_horizon(rmeta, viz_telemetry)
    if declared_horizon_s is not None:
        if declared_horizon_s < float(times[0]):
            raise RecordingRefused(
                f"Declared horizon {declared_horizon_s!r} s precedes first frame time "
                f"{float(times[0])!r} s"
            )
        rmeta["simulation_end_time_s"] = declared_horizon_s
    raw_hsteps = getattr(viz_telemetry, "horizon_steps", None)
    if raw_hsteps is not None and "horizon_steps" not in rmeta:
        rmeta["horizon_steps"] = _check_nonneg_int(raw_hsteps, "viz_telemetry.horizon_steps")
    raw_meta_ov = rmeta.get("discrete_event_overflow", 0)
    eff_overflow = max(
        vt_overflow_int,
        _check_nonneg_int(raw_meta_ov, "recording_metadata['discrete_event_overflow']"),
    )
    raw_claimed = rmeta.get("discrete_event_count")
    claimed_events = (
        _check_nonneg_int(raw_claimed, "recording_metadata['discrete_event_count']")
        if raw_claimed is not None
        else None
    )
    missing_from_telemetry = (
        max(0, claimed_events - len(raw_events)) if claimed_events is not None else 0
    )
    if missing_from_telemetry > 0 and not allow_discard_events:
        raise RecordingRefused(
            f"recording_metadata reports {claimed_events} discrete event(s) but viz_telemetry "
            f"supplied only {len(raw_events)}; pass complete viz_telemetry.discrete_events or "
            "pass allow_discard_events=True to drop missing events explicitly"
        )

    reserved = {"position", "orientation", "heading", "rotor_omega_rad_s", "motor_state"}
    scalar_channels: dict[str, tuple[np.ndarray, VizChannelSpec | None]] = {}
    for cname, cvals in channels.items():
        if cname in reserved:
            continue
        cs = ch_specs.get(cname)
        reduced = _reduce_telemetry_channel(
            cname,
            np.asarray(cvals),
            times.size,
            n_worlds,
            cs,
            channel_reducers,
            validity=valid_arr,
        )
        scalar_channels[cname] = (reduced, cs)

    pop_payload: PopulationPayload | None = None
    wid_to_member_id: dict[Any, str] = {}
    pop_world_mapping: dict[str, Any] | None = None
    eff_field_grids = list(field_grids)
    if schema.population is not None:
        all_uint32 = all(
            not isinstance(w, (bool, np.bool_))
            and isinstance(w, (int, np.integer))
            and 0 <= int(w) <= C.MEMBER_NUMBER_LIMIT
            for w in all_wids
        )
        if all_uint32:
            pop_order = sorted(range(n_worlds), key=lambda i: int(all_wids[i]))
            reordered = pop_order != list(range(n_worlds))
            perm = np.asarray(pop_order, dtype=np.intp)
            pop_numbers = np.asarray([int(all_wids[i]) for i in pop_order], dtype=np.uint32)
            pop_positions = (
                np.ascontiguousarray(positions[:, perm, :]) if reordered else positions
            )
            pop_orientations = (
                None
                if orientations is None
                else (np.ascontiguousarray(orientations[:, perm, :]) if reordered else orientations)
            )
            pop_directions = (
                None
                if (headings is None or orientations is not None)
                else (np.ascontiguousarray(headings[:, perm, :]) if reordered else headings)
            )
            pop_valid = (
                None
                if valid_arr is None
                else (np.ascontiguousarray(valid_arr[:, perm]) if reordered else valid_arr)
            )
            wid_to_member_id = {
                all_wids[src_idx]: C.member_id(
                    schema.population.domain_id, int(pop_numbers[col])
                )
                for col, src_idx in enumerate(pop_order)
            }
            pop_world_mapping = {
                "domain_id": schema.population.domain_id,
                "encoding": "direct_uint32",
                "reordered": reordered,
                "member_count": n_worlds,
            }
            if n_worlds <= 65536:
                pop_world_mapping["member_world_ids"] = [int(all_wids[i]) for i in pop_order]
                pop_world_mapping["source_world_order"] = [int(w) for w in all_wids]
            if n_worlds <= 16384:
                pop_world_mapping["member_to_world_id"] = {
                    C.member_id(schema.population.domain_id, int(pop_numbers[col])): int(
                        all_wids[src_idx]
                    )
                    for col, src_idx in enumerate(pop_order)
                }
            if reordered and eff_field_grids:
                for fg_idx, fg in enumerate(eff_field_grids):
                    ex = fg.exchange
                    if ex is not None and ex.population_id == schema.population.domain_id:
                        ex_cell = np.asarray(ex.cell)
                        ex_amount = np.asarray(ex.amount)
                        ex_validity = np.asarray(ex.validity)
                        if (
                            ex_cell.ndim != 3
                            or ex_amount.ndim not in (3, 4)
                            or ex_validity.ndim != 2
                            or ex_cell.shape[1] != n_worlds
                            or ex_amount.shape[1] != n_worlds
                            or ex_validity.shape[1] != n_worlds
                        ):
                            raise RecordingRefused(
                                f"FieldExchangeSpec {ex.track_id!r} for population "
                                f"{ex.population_id!r} requires cell [T, {n_worlds}, slots], "
                                f"amount [T, {n_worlds}, slots(, members)], and validity "
                                f"[T, {n_worlds}], got cell={ex_cell.shape}, "
                                f"amount={ex_amount.shape}, validity={ex_validity.shape}"
                            )
                        eff_field_grids[fg_idx] = FieldGridSpec(
                            field_id=fg.field_id,
                            label=fg.label,
                            meaning=fg.meaning,
                            unit=fg.unit,
                            grid=fg.grid,
                            times=fg.times,
                            values=fg.values,
                            entity_id=fg.entity_id,
                            frame_id=fg.frame_id,
                            role=fg.role,
                            validity=fg.validity,
                            present=fg.present,
                            policy=fg.policy,
                            origin=fg.origin,
                            exchange=FieldExchangeSpec(
                                track_id=ex.track_id,
                                label=ex.label,
                                times=ex.times,
                                cell=np.ascontiguousarray(ex_cell[:, perm, :]),
                                amount=np.ascontiguousarray(ex_amount[:, perm, ...]),
                                validity=np.ascontiguousarray(ex_validity[:, perm]),
                                amount_meaning=ex.amount_meaning,
                                amount_unit=ex.amount_unit,
                                positive=ex.positive,
                                entity_ids=ex.entity_ids,
                                population_id=ex.population_id,
                                origin=ex.origin,
                            ),
                        )
        else:
            pop_order = list(range(n_worlds))
            reordered = False
            perm = None
            pop_numbers = np.arange(n_worlds, dtype=np.uint32)
            pop_positions = positions
            pop_orientations = orientations
            pop_directions = headings if orientations is None else None
            pop_valid = valid_arr
            wid_to_member_id = {
                all_wids[i]: C.member_id(schema.population.domain_id, i) for i in range(n_worlds)
            }
            ser_wids = serialized_wids
            if len({C.json_bytes(s) for s in ser_wids}) != n_worlds:
                raise RecordingRefused(
                    "Serialized population world IDs collide; supply distinct canonical world_ids"
                )
            pop_world_mapping = {
                "domain_id": schema.population.domain_id,
                "encoding": "indexed_fallback",
                "reordered": False,
                "member_count": n_worlds,
                "member_world_ids": ser_wids,
                "source_world_order": ser_wids,
                "member_to_world_id": {
                    C.member_id(schema.population.domain_id, i): ser_wids[i]
                    for i in range(n_worlds)
                },
            }
            if len(C.json_bytes(pop_world_mapping)) > C.JSON_LIMIT // 2:
                raise RecordingRefused(
                    "Non-uint32 population world ID lookup table exceeds JSON size budget"
                )
        pop_quants: dict[str, dict[str, Any]] = {}
        for cname, (arr, cs) in scalar_channels.items():
            q_vals = np.ascontiguousarray(arr[:, perm]) if (reordered and perm is not None) else arr
            q_entry: dict[str, Any] = {
                "values": q_vals,
                "meaning": (cs.meaning if cs and cs.meaning else f"Simulated {cname}"),
                "unit": cs.unit if cs else "1",
                "role": cs.role if cs else "state",
            }
            if pop_valid is not None:
                q_entry["validity"] = pop_valid
            if cs is not None:
                if cs.label:
                    q_entry["label"] = cs.label
                if cs.categories:
                    q_entry["categories"] = dict(cs.categories)
                if cs.sampled_from_field:
                    q_entry["sampled_from"] = cs.sampled_from_field
                if cs.sign:
                    q_entry["sign"] = cs.sign
            pop_quants[cname] = q_entry
        pop_payload = PopulationPayload(
            schema=schema.population,
            times=times,
            positions=pop_positions,
            orientations=pop_orientations,
            directions=pop_directions,
            numbers=pop_numbers,
            quantities=pop_quants,
            validity=pop_valid,
        )

    if hero_world_ids:
        norm_heroes: list[Any] = []
        seen_heroes: set[Any] = set()
        for raw_hw in hero_world_ids:
            if isinstance(raw_hw, (bool, np.bool_)):
                raise RecordingRefused(f"hero_world_id cannot be a bool: {raw_hw!r}")
            hw = int(raw_hw) if isinstance(raw_hw, (int, np.integer)) else raw_hw
            _serialize_world_id(hw, "hero_world_ids")
            if hw not in wid_to_idx:
                raise RecordingRefused(
                    f"hero_world_id {raw_hw!r} not in viz_telemetry.world_ids"
                )
            if hw in seen_heroes:
                raise RecordingRefused(f"Duplicate hero_world_id {hw!r}")
            seen_heroes.add(hw)
            norm_heroes.append(hw)
        chosen_heroes = tuple(norm_heroes)
    else:
        chosen_heroes = all_wids if pop_payload is None else ()
    chosen_heroes_set = set(chosen_heroes)

    # Route every recorded discrete event without silent loss
    hero_events_by_wid: dict[Any, list[DiscreteSwitchEvent]] = {wid: [] for wid in chosen_heroes}
    run_level_events: list[DiscreteSwitchEvent] = []
    discarded_events: list[DiscreteSwitchEvent] = []
    for ev in raw_events:
        if ev.world_id is not None:
            if isinstance(ev.world_id, (bool, np.bool_)):
                raise RecordingRefused(
                    f"DiscreteSwitchEvent.world_id cannot be a bool: {ev.world_id!r}"
                )
            ev_wid = (
                int(ev.world_id) if isinstance(ev.world_id, (int, np.integer)) else ev.world_id
            )
            _serialize_world_id(ev_wid, "DiscreteSwitchEvent.world_id")
            if ev_wid in chosen_heroes_set:
                hero_events_by_wid[ev_wid].append(ev)
            elif pop_payload is not None and ev_wid in wid_to_member_id:
                target_eid = (
                    ev.entity_id if ev.entity_id is not None else wid_to_member_id[ev_wid]
                )
                run_level_events.append(
                    DiscreteSwitchEvent(
                        time_s=ev.time_s,
                        channel=ev.channel,
                        prev_code=ev.prev_code,
                        next_code=ev.next_code,
                        entity_id=target_eid,
                        world_id=ev_wid,
                        step_index=ev.step_index,
                        event_kind=ev.event_kind,
                        label=ev.label,
                        origin_kind=ev.origin_kind,
                        origin_says=ev.origin_says,
                    )
                )
            else:
                discarded_events.append(ev)
        else:
            if ev.entity_id is not None:
                run_level_events.append(ev)
            elif len(chosen_heroes) == 1:
                hero_events_by_wid[chosen_heroes[0]].append(ev)
            elif pop_payload is not None:
                run_level_events.append(
                    DiscreteSwitchEvent(
                        time_s=ev.time_s,
                        channel=ev.channel,
                        prev_code=ev.prev_code,
                        next_code=ev.next_code,
                        entity_id=schema.population.context_entity_id,
                        world_id=None,
                        step_index=ev.step_index,
                        event_kind=ev.event_kind,
                        label=ev.label,
                        origin_kind=ev.origin_kind,
                        origin_says=ev.origin_says,
                    )
                )
            else:
                run_level_events.append(ev)

    if discarded_events and not allow_discard_events:
        dropped_wids = sorted(
            {ev.world_id for ev in discarded_events if ev.world_id is not None}, key=repr
        )
        raise RecordingRefused(
            f"Refusing to silently discard {len(discarded_events)} recorded discrete event(s) "
            f"(world_ids={dropped_wids!r}) that do not match any exported hero or population "
            "member; include a population schema, export those hero_world_ids, or pass "
            "allow_discard_events=True to drop them explicitly"
        )

    heroes_list: list[HeroBodyPayload] = []
    for wid in chosen_heroes:
        idx = wid_to_idx[wid]
        hero_valid_1d = None if valid_arr is None else valid_arr[:, idx]
        h_quants: dict[str, dict[str, Any]] = {}
        for cname, (arr, cs) in scalar_channels.items():
            q_entry = {
                "values": arr[:, idx],
                "meaning": (cs.meaning if cs and cs.meaning else f"Simulated {cname}"),
                "unit": cs.unit if cs else "1",
                "role": cs.role if cs else "state",
            }
            if hero_valid_1d is not None:
                q_entry["validity"] = hero_valid_1d
            if cs is not None:
                if cs.label:
                    q_entry["label"] = cs.label
                if cs.categories:
                    q_entry["categories"] = dict(cs.categories)
                if cs.sampled_from_field:
                    q_entry["sampled_from"] = cs.sampled_from_field
                if cs.sign:
                    q_entry["sign"] = cs.sign
            h_quants[cname] = q_entry
        heroes_list.append(
            HeroBodyPayload(
                entity_id=f"world-{wid}",
                label=f"World {wid}",
                times=times,
                positions=positions[:, idx, :],
                orientations=None if orientations is None else orientations[:, idx, :],
                headings=None if headings is None else headings[:, idx, :],
                body_roll_rad=None if body_roll is None else np.asarray(body_roll)[:, idx],
                body_model=schema.body_model,
                entity_type=schema.entity_type,
                rotor_phases_rad=(
                    None if rotor_phases is None else np.asarray(rotor_phases)[:, idx, :]
                ),
                rotor_phase_origin=phase_origin,
                rotor_omega_rad_s=(
                    None if rotor_omega is None else np.asarray(rotor_omega)[:, idx, :]
                ),
                motor_states=(
                    None if motor_states is None else np.asarray(motor_states)[:, idx, :]
                ),
                quantities=h_quants,
                discrete_events=tuple(hero_events_by_wid[wid]),
                validity=hero_valid_1d,
            )
        )

    evidence_extra: dict[str, Any] = {}
    if pop_world_mapping is not None:
        evidence_extra["population_world_mapping"] = pop_world_mapping
    exported_event_count = sum(len(v) for v in hero_events_by_wid.values()) + len(run_level_events)
    total_recorded_events = max(len(raw_events), claimed_events or 0)
    total_discarded_events = len(discarded_events) + missing_from_telemetry
    if (
        raw_events
        or total_recorded_events > 0
        or eff_overflow > 0
        or "discrete_event_overflow" in rmeta
        or "discrete_event_count" in rmeta
    ):
        rmeta["discrete_event_count"] = total_recorded_events
        rmeta["discrete_event_overflow"] = eff_overflow
        rmeta["has_discrete_event_overflow"] = eff_overflow > 0
        evidence_extra["discrete_events"] = {
            "recorded_count": total_recorded_events,
            "exported_count": exported_event_count,
            "discarded_count": total_discarded_events,
            "overflow_count": eff_overflow,
            "truncated": eff_overflow > 0,
            "discarded_explicitly": bool(total_discarded_events > 0 and allow_discard_events),
        }

    eff_completion_status: Literal["complete", "partial", "failed"] = (
        completion_status if completion_status is not None else "complete"
    )
    eff_completion_reason = completion_reason
    if valid_arr is not None and not bool(np.all(valid_arr == 1)):
        invalid_wids = [
            _serialize_world_id(all_wids[i], "viz_telemetry.world_ids")
            for i in range(n_worlds)
            if not bool(np.all(valid_arr[:, i] == 1))
        ]
        masked_samples = int(np.count_nonzero(valid_arr == 0))
        total_samples = int(valid_arr.size)
        rmeta["masked_sample_count"] = masked_samples
        rmeta["masked_world_count"] = len(invalid_wids)
        if len(invalid_wids) <= 64:
            rmeta["masked_world_ids"] = invalid_wids
        if completion_status is None:
            if not bool(np.any(valid_arr == 1)):
                eff_completion_status = "failed"
                eff_completion_reason = eff_completion_reason or (
                    f"All {n_worlds} world(s) had invalid/refused samples across all "
                    f"{times.size} recorded frame(s) ({masked_samples}/{total_samples} masked)."
                )
            else:
                eff_completion_status = "partial"
                shown = invalid_wids[:16]
                ellipsis = "..." if len(invalid_wids) > 16 else ""
                eff_completion_reason = eff_completion_reason or (
                    f"{len(invalid_wids)} of {n_worlds} world(s) had invalid/refused samples "
                    f"(world_ids={shown}{ellipsis}); {masked_samples}/{total_samples} samples "
                    "are masked with validity=0."
                )

    if declared_horizon_s is not None and float(times[-1]) < declared_horizon_s:
        if eff_completion_status == "complete":
            eff_completion_status = "partial"
        tail_note = (
            f"Recorded telemetry ends at {float(times[-1]):g} s before declared simulation "
            f"horizon {declared_horizon_s:g} s (uncovered tail "
            f"({float(times[-1]):g}, {declared_horizon_s:g}] s)."
        )
        eff_completion_reason = (
            f"{eff_completion_reason} {tail_note}" if eff_completion_reason else tail_note
        )

    return GpuReplayRunInput(
        run_id=run_id,
        case_id=case_id,
        label=label,
        schema=schema,
        length_unit=schema.length_unit,
        length_scale=length_scale,
        population=pop_payload,
        heroes=tuple(heroes_list),
        field_rules=tuple(field_rules),
        field_grids=tuple(eff_field_grids),
        events=tuple(run_level_events),
        parameters=dict(parameters),
        replicate=replicate,
        evidence=evidence_extra,
        recording_metadata=rmeta,
        completion_status=eff_completion_status,
        completion_reason=eff_completion_reason,
    )
