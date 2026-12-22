"""Opt-in, pure-host Spatial Replay v2 (@3 / 0.4.0) exporter for 3D continuum field exchange.

Exports ``cells.operator.continuum_field_exchange@1`` (FR-84 Phases 1, 2a, 2b, 2c, and 2d
increment storage) trajectories—both offline (``runner.run``, ``windows.iter_windows``) and online
(``LiveMotorSession``)—into checked ``cells.experiment_package@3`` (``schema_version = "3.0.0"``,
``level = "source"``) packages with ``field_grid@1``, ``field_exchange@1``, ``sampled_from``,
optional child rotors (``cells.rotor``), ``body_model@1``, ``detail.physical_approximation``,
and ``presentation@3`` opening hints.

**Hard isolation invariants (D148 zero-diff):**
- Pure host: imports ONLY the Python standard library, ``numpy``, and
  ``cells.records.spatial_replay{,_contract,_validate}``. Zero direct or transitive JAX imports,
  and zero imports from ``cells.operators``, ``cells.laws``, ``cells.models``, ``cells.execution``,
  or ``cells.definitions``.
- Passive: reads finished host states/snapshots only; never feeds data back into a run, draws no
  random numbers, alters no solver step, and never narrows float64 data unless the caller
  explicitly requests ``field_dtype="float32"`` (recorded as a ``source`` recording reduction).
- Incremental O(chunk)-RAM streaming: 3D grid frames stream directly to disk-backed aligned raw
  binary chunks under ``.<name>.recording/runs/<run_id>/data/arrays[-NNNN].bin`` with running
  SHA-256 digests, automatic ``1 GiB`` (``RESOURCE_LIMIT``) rollover, and proactive projected
  play-level ``4 GiB`` (``FIELDS_LIMIT``) enforcement.
"""

from __future__ import annotations

import hashlib
import math
import re
import shutil
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cells.records import spatial_replay as rec
from cells.records import spatial_replay_contract as C
from cells.records import spatial_replay_validate as V
from cells.records.spatial_replay import PackageInvalid, RecordingRefused

__all__ = [
    "RECORDER",
    "BodyGeometrySpec",
    "ContinuumPackageMetadata",
    "ContinuumReplayOptions",
    "ContinuumReplayRecorder",
    "LiveStepContext",
    "PackageInvalid",
    "RecordingRefused",
    "export_continuum_comparison",
    "export_continuum_replay",
]

RECORDER = {"module": "cells.records.continuum_replay", "version": "0.4.0"}
LEVEL = "source"

_CFE_LAW_ID = "cells.operator.continuum_field_exchange@1"
_DIVISION_LAW_ID = "cells.operator.moving_slot_division@1"
_RXN_LAW_ID = "cells.operator.local_species_reactions@1"
_PROTON_BUFFER_V1_ID = "cells.kind.rapid_proton_buffer@1"
_RAPID_BINDING_ID = "cells.binding.rapid_binding@1"
_TRANSPORTER_KIND_ID = "cells.kind.transporter@1"
_PASSIVE_ROUTES_KIND_ID = "cells.kind.passive_routes@1"

_LENGTH_SCALE = {"m": 1.0, "mm": 1e3, "um": 1e6, "nm": 1e9}
_PL_PER_M3 = 1e15
_PH_REFERENCE_MM = 1000.0
_PACK_BRICK_EDGE = 64
_FACE_KEYS = ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high")
_FACE_SLUGS = {
    "x_low": "x-low",
    "x_high": "x-high",
    "y_low": "y-low",
    "y_high": "y-high",
    "z_low": "z-low",
    "z_high": "z-high",
}
_FACE_AXIS = {
    "x_low": ("x", 0, "+x"),
    "x_high": ("x", -1, "+x"),
    "y_low": ("y", 0, "+y"),
    "y_high": ("y", -1, "+y"),
    "z_low": ("z", 0, "+z"),
    "z_high": ("z", -1, "+z"),
}
_IDENTITY_RIGID = {"position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}
_IDENTITY_QUAT = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
_PIECE_RE = re.compile(C.PIECE_PATTERN)

# Pure-NumPy buffered equilibrium constants (matching rapid_proton_buffer / rapid_binding)
_PB_BISECTION_STEPS = 80
_RB_NEWTON_STEPS = 48
_RB_LINE_STEPS = 10
_RB_STEP_CAP = 4.0
_RB_FULL_STEP = 0.25
_RB_ARMIJO = 1e-4
_RB_TINY_MM = 1e-300
_EQ_RESIDUAL_RTOL = 1e-13


# ------------------------------------------------------------------ public dataclasses


@dataclass(frozen=True)
class BodyGeometrySpec:
    """Optional illustrative or physical shape & body_model@1 binding for one cell entity."""

    cell_id: str
    shape_kind: Literal["sphere", "capsule"] = "capsule"
    radius_m: float = 0.5e-6
    length_m: float = 1.5e-6
    axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    origin_kind: Literal["simulated", "reconstructed", "prescribed", "illustrative"] = (
        "illustrative"
    )
    origin_says: str = "Cell shape geometry declared for spatial replay visualization."
    body_model_kind: Literal["rod_bacterium"] | None = None
    taxon: int | None = None
    stands_for: Literal["cell_membrane", "outer_surface"] = "cell_membrane"
    rotor_mounts: Mapping[
        str, tuple[tuple[float, float, float], tuple[float, float, float, float]]
    ] = field(default_factory=dict)
    envelope_track_species: str | None = None
    cytoplasm_track_species: str | None = None


@dataclass(frozen=True)
class ContinuumReplayOptions:
    """Declarative export options (validated up front; fail-closed on invalid combinations)."""

    run_id: str = "run-0"
    case_id: str | None = None
    run_label: str = "Continuum field exchange run"
    length_unit: Literal["m", "mm", "um", "nm"] = "um"
    field_dtype: Literal["float64", "float32"] = "float64"
    field_layout: Literal["per_species", "multi_member"] = "per_species"
    species: tuple[str, ...] | None = None
    include_derived_free_species: bool = True
    include_derived_pH: bool = True
    include_exchange: bool = True
    include_intracellular_species: tuple[str, ...] = ()
    include_membrane_voltage: bool = True
    include_rotors: bool = True
    include_propulsion: bool = True
    include_reservoirs_and_fluxes: bool = True
    field_stride_intervals: int = 1
    exchange_stride_intervals: int = 1
    field_chunk_bytes: int = 16 << 20
    fields_byte_budget: int = C.FIELDS_LIMIT
    emit_presentation: bool = True
    primary_field_species: str | None = None
    focal_cell_id: str | None = None
    body_geometry: Mapping[str, BodyGeometrySpec] = field(default_factory=dict)
    run_parameters: Mapping[str, Any] = field(default_factory=dict)
    replicate: int | None = None
    namespace_mode: Literal["auto", "cells", "continuum"] = "auto"


DEFAULT_OPTIONS = ContinuumReplayOptions()


@dataclass(frozen=True)
class ContinuumPackageMetadata:
    """Top-level manifest metadata (no silent defaults for visibility/licence/created_utc)."""

    experiment: Mapping[str, Any]
    subjects: Sequence[Mapping[str, Any]]
    provenance: Mapping[str, Any]
    visibility: Literal["public", "private"]
    licence: str
    created_utc: str
    source: Mapping[str, Any] | None = None
    parameters: Sequence[Mapping[str, Any]] = ()
    comparisons: Sequence[Mapping[str, Any]] = ()
    presentation_override: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class LiveStepContext:
    """Optional host-owned kinematic/control context supplied alongside a LiveMotorSession step."""

    port_positions_m: Mapping[str, Sequence[float]] | None = None
    cell_orientations_so3: Mapping[str, np.ndarray] | None = None
    cell_quaternions_xyzw: Mapping[str, Sequence[float]] | None = None
    boundary_event: Any = None
    control_event: Any = None
    propulsion: Mapping[str, Any] | None = None
    rotor_speeds_rad_s: Mapping[str, float] | None = None
    division_events: Sequence[Any] | None = None


# ------------------------------------------------------------------ ID & contract helpers


def _replay_id(raw: str) -> str:
    """Deterministic injective sanitizer mapping Cells names (e.g. ``H+``, ``Ca2+``, ``Cl-``)
    into valid ``@3`` contract identifiers obeying ``C.ID_PATTERN`` and ``C.ID_LIMIT`` (256)."""
    if not isinstance(raw, str) or not raw:
        raise RecordingRefused(f"identifier must be a non-empty string, got {raw!r}")
    if len(raw) > C.ID_LIMIT:
        raise RecordingRefused(
            f"identifier {raw[:64]!r}... has length {len(raw)}, over ID_LIMIT ({C.ID_LIMIT})"
        )
    parts: list[str] = []
    for idx, ch in enumerate(raw):
        if ch == "+":
            parts.append("_plus")
        elif ch == "-" and (idx == len(raw) - 1 or not raw[idx + 1].isalnum()):
            parts.append("_minus")
        elif ch.isascii() and (ch.isalnum() or ch in "._-"):
            parts.append(ch)
        else:
            parts.append("_")
    cand = re.sub(r"[._-]{2,}", "_", "".join(parts)).strip("._-")
    if not cand or len(cand) > C.ID_LIMIT or not C.is_id(cand):
        raise RecordingRefused(
            f"identifier {raw!r} cannot be sanitized into a valid contract ID (got {cand!r})"
        )
    return cand


def _checked_id(candidate: str, where: str) -> str:
    if not isinstance(candidate, str) or len(candidate) > C.ID_LIMIT or not C.is_id(candidate):
        raise RecordingRefused(
            f"{where}: {candidate!r} is not a valid @3 contract ID (pattern/length <= {C.ID_LIMIT})"
        )
    return candidate


class _IdScope:
    """Tracks raw -> sanitized IDs in one namespace and refuses collisions fail-closed."""

    def __init__(self, scope: str):
        self._scope = scope
        self._raw_to_san: dict[str, str] = {}
        self._san_to_raw: dict[str, str] = {}

    def register(self, raw: str, *, prefix: str = "") -> str:
        if raw in self._raw_to_san:
            return self._raw_to_san[raw]
        token = _replay_id(raw)
        full = f"{prefix}{token}" if prefix else token
        _checked_id(full, f"{self._scope}({raw!r})")
        existing = self._san_to_raw.get(full)
        if existing is not None and existing != raw:
            raise RecordingRefused(
                f"{self._scope} identifier collision: {raw!r} and {existing!r} both map to {full!r}"
            )
        self._raw_to_san[raw] = full
        self._san_to_raw[full] = raw
        return full

    def reserve(self, literal_id: str) -> str:
        _checked_id(literal_id, self._scope)
        existing = self._san_to_raw.get(literal_id)
        if existing is not None:
            raise RecordingRefused(
                f"{self._scope} identifier collision: reserved {literal_id!r} collides with "
                f"{existing!r}"
            )
        self._san_to_raw[literal_id] = literal_id
        return literal_id

    def get(self, raw: str) -> str:
        return self._raw_to_san[raw]


def _resolve_entity_type(word: str, mode: Literal["auto", "cells", "continuum"]) -> str:
    """Resolve an entity type respecting C.CELLS_ENTITY_TYPES registration."""
    if mode not in ("auto", "cells", "continuum"):
        raise RecordingRefused(f"namespace_mode must be 'auto', 'cells', or 'continuum': {mode!r}")
    candidate = f"{C.ENGINE_NAMESPACE}.{word}"
    if mode == "continuum":
        return f"continuum.{word}"
    if mode == "cells":
        if candidate not in C.CELLS_ENTITY_TYPES:
            raise RecordingRefused(
                f"entity type {candidate!r} is not registered in "
                f"spatial_replay_contract.CELLS_ENTITY_TYPES ({C.CELLS_ENTITY_TYPES})"
            )
        return candidate
    return candidate if candidate in C.CELLS_ENTITY_TYPES else f"continuum.{word}"


def _resolve_event_kind(word: str, mode: Literal["auto", "cells", "continuum"]) -> str:
    """Resolve an event kind respecting C.CELLS_EVENT_KINDS registration."""
    if mode not in ("auto", "cells", "continuum"):
        raise RecordingRefused(f"namespace_mode must be 'auto', 'cells', or 'continuum': {mode!r}")
    candidate = f"{C.ENGINE_NAMESPACE}.{word}"
    if mode == "continuum":
        return f"continuum.{word}"
    if mode == "cells":
        if candidate not in C.CELLS_EVENT_KINDS:
            raise RecordingRefused(
                f"event kind {candidate!r} is not registered in "
                f"spatial_replay_contract.CELLS_EVENT_KINDS ({C.CELLS_EVENT_KINDS})"
            )
        return candidate
    return candidate if candidate in C.CELLS_EVENT_KINDS else f"continuum.{word}"


def _check_no_machine_paths(data: Any, where: str) -> None:
    places = [V.written(at) for at in V.machine_paths(data)]
    if places:
        shown = ", ".join(places[:5])
        more = f" (+{len(places) - 5} more)" if len(places) > 5 else ""
        raise RecordingRefused(
            f"{where} contains a machine path at {shown}{more}: no machine path is permitted"
        )


def _norm_zero_scalar(val: float) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise RecordingRefused(f"non-finite scalar value {val!r}")
    return 0.0 if f == 0.0 else f


def _norm_zero_array(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind == "f":
        return np.where(arr == 0.0, 0.0, arr)
    return arr


def _check_finite_real(val: Any, where: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise RecordingRefused(f"{where}: expected finite real number, got bool {val!r}")
    if isinstance(val, (int, float, np.integer, np.floating)):
        f = float(val)
        if math.isfinite(f):
            return 0.0 if f == 0.0 else f
    raise RecordingRefused(f"{where}: expected finite real number, got {val!r}")


def _check_vec3(vec: Sequence[float], where: str) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (3,) or not bool(np.all(np.isfinite(arr))):
        raise RecordingRefused(f"{where}: expected 3 finite numbers, got {vec!r}")
    return _norm_zero_array(arr)


def _check_unit_vec3(vec: Sequence[float], where: str) -> list[float]:
    arr = _check_vec3(vec, where)
    nrm = C.unit_norm(arr.tolist())
    if abs(nrm - 1.0) > C.UNIT_NORM_BOUND["json"]:
        raise RecordingRefused(
            f"{where}: expected unit 3-vector (|norm - 1| <= {C.UNIT_NORM_BOUND['json']}), "
            f"got norm={nrm:.12g}"
        )
    return [float(arr[0]), float(arr[1]), float(arr[2])]


def _check_quaternion_xyzw(q: Sequence[float], where: str) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    if arr.shape != (4,) or not bool(np.all(np.isfinite(arr))):
        raise RecordingRefused(f"{where}: expected 4 finite numbers (xyzw), got {q!r}")
    nrm = C.unit_norm(arr.tolist())
    if abs(nrm - 1.0) > C.UNIT_NORM_BOUND["float64"]:
        raise RecordingRefused(
            f"{where}: quaternion xyzw is not unit (norm={nrm:.12g}, "
            f"bound={C.UNIT_NORM_BOUND['float64']})"
        )
    return _norm_zero_array(arr)


def _so3_to_quat_xyzw(
    mat: Any, where: str, *, prev_q: np.ndarray | None = None
) -> np.ndarray:
    """Convert a 3x3 SO(3) rotation matrix to a unit quaternion [x, y, z, w] via Shepperd's
    branch-free algorithm, enforcing orthogonality and det == +1 fail-closed."""
    r = np.asarray(mat, dtype=np.float64)
    if r.shape != (3, 3) or not bool(np.all(np.isfinite(r))):
        raise RecordingRefused(f"{where}: expected finite (3, 3) SO(3) matrix, got shape {r.shape}")
    orth_err = float(np.max(np.abs(r.T @ r - np.eye(3, dtype=np.float64))))
    det_val = float(np.linalg.det(r))
    if not (math.isfinite(orth_err) and math.isfinite(det_val)):
        raise RecordingRefused(f"{where}: non-finite SO(3) invariants")
    if orth_err > 1e-6 or abs(det_val - 1.0) > 1e-6:
        raise RecordingRefused(
            f"{where}: matrix is not in SO(3) (||R^T R - I||_inf={orth_err:.3e}, det={det_val:.6f})"
        )
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = float(r[2, 1] - r[1, 2]) / s
        y = float(r[0, 2] - r[2, 0]) / s
        z = float(r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + float(r[0, 0] - r[1, 1] - r[2, 2])) * 2.0
        w = float(r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = float(r[0, 1] + r[1, 0]) / s
        z = float(r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + float(r[1, 1] - r[0, 0] - r[2, 2])) * 2.0
        w = float(r[0, 2] - r[2, 0]) / s
        x = float(r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = float(r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + float(r[2, 2] - r[0, 0] - r[1, 1])) * 2.0
        w = float(r[1, 0] - r[0, 1]) / s
        x = float(r[0, 2] + r[2, 0]) / s
        y = float(r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    nrm = C.unit_norm(q.tolist())
    if nrm == 0.0 or not math.isfinite(nrm):
        raise RecordingRefused(f"{where}: degenerate quaternion norm")
    q = q / nrm
    if prev_q is not None and float(np.dot(q, prev_q)) < 0.0:
        q = -q
    if abs(C.unit_norm(q.tolist()) - 1.0) > 1e-12:
        raise RecordingRefused(f"{where}: quaternion renormalization failed precision bound")
    return _norm_zero_array(q)


def _brick_sides(
    cells_zyx: tuple[int, int, int], cell_bytes: int, edge: int = _PACK_BRICK_EDGE
) -> list[int]:
    """Exact match to ``visualizer/tools/pack_fields.py:brick_sides``."""
    sides = [min(edge, int(n)) for n in cells_zyx]
    while math.prod(sides) * cell_bytes > C.BRICK_LIMIT and max(sides) > 1:
        longest = sides.index(max(sides))
        sides[longest] = -(-sides[longest] // 2)
    return sides


def _projected_field_bytes_per_row(
    cells_zyx: tuple[int, int, int],
    dtype_name: str,
    per: int = 1,
    has_validity: bool = False,
    edge: int = _PACK_BRICK_EDGE,
) -> int:
    """Exact projected play-level bytes per saved row across level 0 + all packager mip levels
    (matches ``visualizer/tools/pack_fields.py`` lines 202-215)."""
    cell_bytes = C.DTYPES[dtype_name][1] * per
    sides = _brick_sides(cells_zyx, cell_bytes, edge)
    factors: list[int] = []
    shape = list(cells_zyx)
    while any(n > s for n, s in zip(shape, sides, strict=True)):
        factor = C.LEVEL_FACTOR ** (len(factors) + 1)
        factors.append(factor)
        shape = [-(-n // factor) for n in cells_zyx]
    total = math.prod(cells_zyx) * (cell_bytes + (1 if has_validity else 0))
    for f in factors:
        total += math.prod(-(-n // f) for n in cells_zyx) * (cell_bytes + 1)
    return total


# ------------------------------------------------------------------ pure-NumPy physics helpers


def _reconstruct_phase1_slot_debit(
    grid_prev: np.ndarray,
    idx: np.ndarray,
    weights: np.ndarray,
    stage_in: np.ndarray,
    last_uptake: np.ndarray,
    *,
    volume_ratios: np.ndarray | None = None,
) -> np.ndarray:
    """Exact pure-NumPy Theorem 3 per-slot debit reconstruction for FR-84 Phase 1.

    Matches ``cells.numerics.continuum_grid.unstage_ports`` to 0 ULP:
    positive values represent solute debited from the voxel toward the cell (``from_field``),
    and ``sum_k slot_debit[s, p, k] == last_uptake[s, p]`` exactly.
    """
    ds = np.asarray(last_uptake, dtype=np.float64)
    idx_i = np.asarray(idx, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    n_in = np.asarray(stage_in, dtype=np.float64)
    g_prev = np.asarray(grid_prev, dtype=np.float64)
    s_g, p_cnt = ds.shape
    k_st = idx_i.shape[1]
    if k_st == 1:
        out = ds[:, :, None].copy()
        return _norm_zero_array(out)

    flat = g_prev.reshape((s_g, -1))
    n0 = flat[:, idx_i]  # [S_g, P, K]
    active_w = w[None, :, :] > 0.0
    safe_n0 = np.where(active_w & np.isfinite(n0) & (n0 > 0.0), n0, 1.0)
    safe_in = np.where(np.isfinite(n_in) & (n_in > 0.0), n_in, 1.0)
    is_up = ds > 0.0
    is_sec = ds < 0.0

    # Uptake branch (dS > 0): concentration-weighted pivot-remainder debit
    ds_up = np.where(is_up & np.isfinite(ds), ds, 0.0)
    if volume_ratios is None:
        w_n0 = np.where(active_w, w[None, :, :] * safe_n0, 0.0)
        denom = np.sum(w_n0, axis=2, keepdims=True)
        safe_denom = np.where(np.isfinite(denom) & (denom > 0.0), denom, 1.0)
        alpha = np.where(active_w, w_n0 / safe_denom, 0.0)
    else:
        rho = np.asarray(volume_ratios, dtype=np.float64)
        f_occ = rho[None, :, None] * w[None, :, :]
        alpha = np.where(active_w, f_occ * safe_n0 / safe_in[:, :, None], 0.0)
    piv_up = np.argmax(alpha, axis=2)
    is_piv_up = np.arange(k_st)[None, None, :] == piv_up[:, :, None]
    debit_raw = alpha * ds_up[:, :, None]
    other_debit = np.sum(np.where(is_piv_up, 0.0, debit_raw), axis=2, keepdims=True)
    debit = np.where(is_piv_up, ds_up[:, :, None] - other_debit, debit_raw)
    debit = np.where(active_w, debit, 0.0)

    # Secretion branch (dS < 0, M = -dS > 0): volume-weighted pivot-remainder credit
    m_sec = np.where(is_sec & np.isfinite(ds), -ds, 0.0)
    piv_sec = np.argmax(np.broadcast_to(w, (s_g, p_cnt, k_st)), axis=2)
    is_piv_sec = np.arange(k_st)[None, None, :] == piv_sec[:, :, None]
    credit_raw = w[None, :, :] * m_sec[:, :, None]
    other_credit = np.sum(np.where(is_piv_sec, 0.0, credit_raw), axis=2, keepdims=True)
    credit = np.where(is_piv_sec, m_sec[:, :, None] - other_credit, credit_raw)
    credit = np.where(active_w, credit, 0.0)

    slot_debit = np.where(is_up[:, :, None], debit, np.where(is_sec[:, :, None], -credit, 0.0))
    return _norm_zero_array(slot_debit)


def _pb_one_buffer(total: np.ndarray, buf: np.ndarray, k_mM: np.ndarray) -> np.ndarray:
    b1 = k_mM + buf - total
    disc = np.sqrt(b1 * b1 + 4.0 * k_mM * total)
    safe = np.where(b1 >= 0.0, b1 + disc, 1.0)
    return np.where(b1 >= 0.0, 2.0 * k_mM * total / safe, (disc - b1) / 2.0)


def _pb_bisect(total: np.ndarray, buf: np.ndarray, k_mM: np.ndarray) -> np.ndarray:
    lo = np.log(total / (1.0 + np.sum(buf / k_mM, axis=0)))
    hi = np.log(total)
    for _ in range(_PB_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        h_mid = np.exp(mid)
        g = h_mid + np.sum(buf * h_mid / (h_mid + k_mM), axis=0) - total
        pos = g > 0.0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    return np.exp(0.5 * (lo + hi))


def _pb_free_proton(
    total_mM: np.ndarray, buffer_mM: np.ndarray, k_mM: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy match to ``cells.laws.reactions.rapid_proton_buffer.free_proton``."""
    total = np.asarray(total_mM, dtype=np.float64)
    buf = np.asarray(buffer_mM, dtype=np.float64)
    k = np.broadcast_to(np.asarray(k_mM, dtype=np.float64), buf.shape)
    ok_in = (
        np.isfinite(total)
        & (total > 0.0)
        & np.all(np.isfinite(buf) & (buf >= 0.0), axis=0)
        & np.all(np.isfinite(k) & (k > 0.0), axis=0)
    )
    safe_tot = np.where(ok_in, total, 1.0)
    safe_buf = np.where(ok_in, buf, 0.0)
    safe_k = np.where(ok_in, k, 1.0)
    if buf.shape[0] == 1:
        h = _pb_one_buffer(safe_tot, safe_buf[0], safe_k[0])
    else:
        h = _pb_bisect(safe_tot, safe_buf, safe_k)
    g = h + np.sum(safe_buf * h / (h + safe_k), axis=0) - safe_tot
    valid = ok_in & np.isfinite(h) & (h > 0.0) & (np.abs(g) <= _EQ_RESIDUAL_RTOL * safe_tot)
    return h, valid


def _rb_forms(
    u: np.ndarray, log_beta: np.ndarray, counts: np.ndarray, present: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shape = (1,) * (u.ndim - 1)
    a = log_beta.reshape(log_beta.shape + shape) + np.einsum("bfl,l...->bf...", counts, u)
    mask = present.reshape(present.shape + shape)
    a = np.where(mask, a, -np.inf)
    top = np.max(a, axis=1)
    log_p = top + np.log(np.sum(np.exp(a - top[:, None]), axis=1))
    p = np.where(mask, np.exp(a - log_p[:, None]), 0.0)
    return a, log_p, p


def _rb_moments(p: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.einsum("bf...,bfl->bl...", p, counts)
    absolute = np.einsum("bf...,bfl->bl...", p, np.abs(counts))
    second = np.einsum("bf...,bfl,bfm->blm...", p, counts, counts)
    cov = second - mean[:, :, None] * mean[:, None, :]
    return mean, absolute, cov


def _rb_spd_solve(hess: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    n = rhs.shape[0]
    low: list[list[Any]] = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = hess[i, j]
            for k in range(j):
                s = s - low[i][k] * low[j][k]
            low[i][j] = np.sqrt(s) if i == j else s / low[j][j]
    y: list[np.ndarray] = []
    for i in range(n):
        s = rhs[i]
        for k in range(i):
            s = s - low[i][k] * y[k]
        y.append(s / low[i][i])
    out: list[Any] = [None] * n
    for i in reversed(range(n)):
        s = y[i]
        for k in range(i + 1, n):
            s = s - low[k][i] * out[k]
        out[i] = s / low[i][i]
    return np.stack(out)


def _rb_newton_solve(
    total_ligand: np.ndarray,
    total_binder: np.ndarray,
    log_beta: np.ndarray,
    counts: np.ndarray,
    present: np.ndarray,
    comp_l: np.ndarray,
    comp_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy match to ``cells.laws.reactions.rapid_binding.free_ligands`` + ``speciation``."""
    l_cnt, m_cnt = total_ligand.shape
    held = np.ones((l_cnt, m_cnt), dtype=bool)
    comp_l_m = np.broadcast_to(comp_l[:, :, None], (comp_l.shape[0], l_cnt, m_cnt))
    comp_b_m = np.broadcast_to(comp_b[:, :, None], (comp_b.shape[0], total_binder.shape[0], m_cnt))
    finite = (
        np.all(np.isfinite(total_ligand) & (total_ligand > 0.0), axis=0)
        & np.all(np.isfinite(total_binder) & (total_binder >= 0.0), axis=0)
    )
    safe_l = np.where(np.isfinite(total_ligand), total_ligand, 1.0)
    safe_b = np.where(np.isfinite(total_binder) & (total_binder >= 0.0), total_binder, 0.0)

    lowest = np.min(np.where(present[:, :, None], counts, 0.0), axis=1)
    floor = np.einsum("b...,bl->l...", safe_b, lowest)
    u = np.log(np.maximum(safe_l - floor, _RB_TINY_MM))
    ladder = [0.5**k for k in range(_RB_LINE_STEPS)]
    eye = np.eye(l_cnt, dtype=np.float64).reshape((l_cnt, l_cnt, 1))

    def _res(u_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_cur = np.exp(u_cur)
        _, _, p_cur = _rb_forms(u_cur, log_beta, counts, present)
        mean, absolute, cov = _rb_moments(p_cur, counts)
        bound = np.einsum("b...,bl...->l...", safe_b, mean)
        scale = x_cur + np.einsum("b...,bl...->l...", safe_b, absolute)
        hess = np.einsum("b...,blm...->lm...", safe_b, cov) + eye * x_cur[:, None, :]
        return x_cur + bound - safe_l, scale, hess

    def _phi(u_cur: np.ndarray) -> np.ndarray:
        _, log_p, _ = _rb_forms(u_cur, log_beta, counts, present)
        lig = np.exp(u_cur) - safe_l * u_cur
        bnd = safe_b * log_p
        return np.einsum("clm,lm->cm", comp_l_m, lig) + np.einsum("cbm,bm->cm", comp_b_m, bnd)

    for _ in range(_RB_NEWTON_STEPS):
        g, _, hess = _res(u)
        d = -_rb_spd_solve(hess, g)
        size = np.einsum("clm,lm->clm", comp_l_m, np.abs(d)).max(axis=1)
        cap = np.minimum(1.0, _RB_STEP_CAP / np.maximum(size, _RB_TINY_MM))
        phi0 = _phi(u)
        slope = np.einsum("clm,lm->cm", comp_l_m, g * d)
        chosen = np.zeros_like(cap)
        found = np.zeros(cap.shape, dtype=bool)
        for t in ladder:
            trial = cap * t
            u_t = u + np.einsum("clm,cm->lm", comp_l_m, trial) * d
            phi = _phi(u_t)
            ok = (phi <= phi0 + _RB_ARMIJO * trial * slope) & ~found
            chosen = np.where(ok, trial, chosen)
            found = found | ok
        chosen = np.where(size <= _RB_FULL_STEP, 1.0, chosen)
        u = u + np.einsum("clm,cm->lm", comp_l_m, chosen) * d

    g, scale, _ = _res(u)
    good = np.isfinite(u) & (np.abs(g) <= _EQ_RESIDUAL_RTOL * scale)
    ok_all = finite & np.all(np.where(held, good, True), axis=0)
    safe_u = np.where(ok_all[None, :] & np.isfinite(u), u, 0.0)
    x = np.exp(safe_u)
    _, _, p = _rb_forms(safe_u, log_beta, counts, present)
    forms = safe_b[:, None, :] * p
    ok_all = (
        ok_all
        & np.all(np.isfinite(x) & (x > 0.0), axis=0)
        & np.all(np.isfinite(forms) & (forms >= 0.0), axis=(0, 1))
    )
    return safe_u, x, forms, ok_all


@dataclass(frozen=True)
class _BufferedHostClosure:
    """Self-contained pure-NumPy host equilibrium solver for Phase 2b exterior voxels & cells."""

    read_id: str
    is_b4: bool
    lig_names: tuple[str, ...]
    bind_names: tuple[str, ...]
    lig_indices: tuple[int, ...]
    bind_indices: tuple[int, ...]
    proton_name: str | None
    proton_lig_pos: int | None
    k_mM: np.ndarray | None
    log_beta_prime: np.ndarray | None
    counts: np.ndarray | None
    present: np.ndarray | None
    comp_l: np.ndarray | None
    comp_b: np.ndarray | None

    @property
    def buffered_names(self) -> frozenset[str]:
        return frozenset(self.lig_names) | frozenset(self.bind_names)

    def solve_free(
        self, c_tot_by_species: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
        """Compute exact free concentrations (mM) for all buffered ligands and base binders,
        plus optional pH array (``-log10(free_H / 1000)``), for array ``[S, ...]``."""
        tail = c_tot_by_species.shape[1:]
        tot_l = np.asarray(c_tot_by_species[list(self.lig_indices)], dtype=np.float64)
        tot_b = np.asarray(c_tot_by_species[list(self.bind_indices)], dtype=np.float64)
        if self.is_b4:
            assert self.k_mM is not None
            k = self.k_mM.reshape((len(self.bind_indices),) + (1,) * len(tail))
            h, ok = _pb_free_proton(tot_l[0], tot_b, k)
            if not bool(np.all(ok)):
                raise RecordingRefused(
                    "buffered host equilibrium solve failed to converge on exported concentration"
                )
            base = tot_b * k / (h[None, ...] + k)
            free_map: dict[str, np.ndarray] = {self.lig_names[0]: _norm_zero_array(h)}
            for bi, bname in enumerate(self.bind_names):
                free_map[bname] = _norm_zero_array(base[bi])
            ph = (
                -np.log10(h / _PH_REFERENCE_MM)
                if self.proton_name is not None and self.proton_lig_pos == 0
                else None
            )
            return free_map, (None if ph is None else _norm_zero_array(ph))

        assert (
            self.log_beta_prime is not None
            and self.counts is not None
            and self.present is not None
            and self.comp_l is not None
            and self.comp_b is not None
        )
        m_cnt = int(math.prod(tail)) if tail else 1
        tl_flat = tot_l.reshape((len(self.lig_indices), m_cnt))
        tb_flat = tot_b.reshape((len(self.bind_indices), m_cnt))
        _, x_flat, forms_flat, ok_flat = _rb_newton_solve(
            tl_flat,
            tb_flat,
            self.log_beta_prime,
            self.counts,
            self.present,
            self.comp_l,
            self.comp_b,
        )
        if not bool(np.all(ok_flat)):
            raise RecordingRefused(
                "general rapid_binding host equilibrium solve failed to converge on exported data"
            )
        x = x_flat.reshape((len(self.lig_indices),) + tail)
        base_forms = forms_flat[:, 0, :].reshape((len(self.bind_indices),) + tail)
        free_map = {}
        for li, lname in enumerate(self.lig_names):
            free_map[lname] = _norm_zero_array(x[li])
        for bi, bname in enumerate(self.bind_names):
            free_map[bname] = _norm_zero_array(base_forms[bi])
        ph = None
        if self.proton_name is not None and self.proton_lig_pos is not None:
            ph = _norm_zero_array(-np.log10(x[self.proton_lig_pos] / _PH_REFERENCE_MM))
        return free_map, ph


def _build_host_closure(
    model_dict: Mapping[str, Any],
    node_ids: set[str],
    species_order: Sequence[str],
) -> _BufferedHostClosure | None:
    """Build a pure-NumPy host equilibrium closure for ``node_ids`` over ``species_order``."""
    stage_reads = model_dict.get("stage_reads")
    if not isinstance(stage_reads, list) or not stage_reads:
        return None
    sp_by_id = {sp["id"]: sp for sp in model_dict.get("species", []) if isinstance(sp, dict)}
    sp_index = {sid: idx for idx, sid in enumerate(species_order)}
    c0_mM = float(model_dict.get("standard_concentration_mM", 1000.0))

    for entry in stage_reads:
        if not isinstance(entry, dict):
            continue
        read_id = entry.get("read_id")
        if read_id == _PROTON_BUFFER_V1_ID:
            proton = entry.get("proton_row")
            buffers_map = entry.get("buffers", {})
            binders: list[str] = []
            for nid in node_ids:
                for b in buffers_map.get(nid, ()):
                    if b in sp_index and b not in binders:
                        binders.append(b)
            if not binders or proton not in sp_index:
                continue
            mu_h = float(sp_by_id[proton].get("standard_mu_RT", 0.0))
            k_list = []
            for b in binders:
                mu_b = float(sp_by_id[b].get("standard_mu_RT", 0.0))
                mu_hb = float(sp_by_id[b]["protonated_standard_mu_RT"])
                k_list.append(c0_mM * math.exp(-(mu_h + mu_b - mu_hb)))
            return _BufferedHostClosure(
                read_id=read_id,
                is_b4=True,
                lig_names=(proton,),
                bind_names=tuple(binders),
                lig_indices=(sp_index[proton],),
                bind_indices=tuple(sp_index[b] for b in binders),
                proton_name=proton,
                proton_lig_pos=0,
                k_mM=np.asarray(k_list, dtype=np.float64),
                log_beta_prime=None,
                counts=None,
                present=None,
                comp_l=None,
                comp_b=None,
            )
        if read_id == _RAPID_BINDING_ID:
            binders_map = entry.get("binders", {})
            binders = []
            for nid in node_ids:
                for b in binders_map.get(nid, ()):
                    if b in sp_index and b not in binders:
                        binders.append(b)
            ligands = [l_id for l_id in entry.get("ligand_rows", ()) if l_id in sp_index]
            if not binders or not ligands:
                continue
            proton = entry.get("proton_row")
            proton_pos = ligands.index(proton) if proton in ligands else None

            # Check if every binder is a single 1-step form on the single ligand (exact B4 path)
            is_monoprotic = len(ligands) == 1
            if is_monoprotic:
                lig0 = ligands[0]
                for b in binders:
                    forms = sp_by_id[b].get("forms", [])
                    if (
                        len(forms) != 1
                        or len(forms[0].get("counts", {})) != 1
                        or forms[0]["counts"].get(lig0) != 1
                    ):
                        is_monoprotic = False
                        break
            if is_monoprotic:
                lig0 = ligands[0]
                mu_l = float(sp_by_id[lig0].get("standard_mu_RT", 0.0))
                k_list = []
                for b in binders:
                    mu_b = float(sp_by_id[b].get("standard_mu_RT", 0.0))
                    mu_f = float(sp_by_id[b]["forms"][0]["standard_mu_RT"])
                    k_list.append(c0_mM * math.exp(mu_f - mu_b - mu_l))
                return _BufferedHostClosure(
                    read_id=read_id,
                    is_b4=True,
                    lig_names=(lig0,),
                    bind_names=tuple(binders),
                    lig_indices=(sp_index[lig0],),
                    bind_indices=tuple(sp_index[b] for b in binders),
                    proton_name=proton if proton_pos is not None else None,
                    proton_lig_pos=proton_pos,
                    k_mM=np.asarray(k_list, dtype=np.float64),
                    log_beta_prime=None,
                    counts=None,
                    present=None,
                    comp_l=None,
                    comp_b=None,
                )

            # General multi-ligand / multi-form closure
            b_cnt, l_cnt = len(binders), len(ligands)
            max_forms = max(1 + len(sp_by_id[b].get("forms", [])) for b in binders)
            counts = np.zeros((b_cnt, max_forms, l_cnt), dtype=np.float64)
            present = np.zeros((b_cnt, max_forms), dtype=bool)
            log_beta_p = np.zeros((b_cnt, max_forms), dtype=np.float64)
            ln_c0 = math.log(c0_mM)
            for bi, b in enumerate(binders):
                mu_b = float(sp_by_id[b].get("standard_mu_RT", 0.0))
                present[bi, 0] = True
                for fi, form in enumerate(sp_by_id[b].get("forms", []), start=1):
                    present[bi, fi] = True
                    n_sum = 0.0
                    mu_sum = mu_b
                    for l_name, n_val in form.get("counts", {}).items():
                        if l_name in ligands:
                            li = ligands.index(l_name)
                            counts[bi, fi, li] = float(n_val)
                            mu_sum += float(n_val) * float(
                                sp_by_id[l_name].get("standard_mu_RT", 0.0)
                            )
                            n_sum += float(n_val)
                    ln_beta = mu_sum - float(form["standard_mu_RT"])
                    log_beta_p[bi, fi] = ln_beta - n_sum * ln_c0
            # Connected components on bipartite graph (ligands <-> binders)
            adj = np.any(counts != 0.0, axis=1)  # [B, L]
            visited_l = [False] * l_cnt
            comp_l_rows: list[np.ndarray] = []
            comp_b_rows: list[np.ndarray] = []
            for start_l in range(l_cnt):
                if visited_l[start_l]:
                    continue
                queue = [start_l]
                visited_l[start_l] = True
                cl = np.zeros(l_cnt, dtype=np.float64)
                cb = np.zeros(b_cnt, dtype=np.float64)
                while queue:
                    cur = queue.pop()
                    cl[cur] = 1.0
                    for bi in range(b_cnt):
                        if adj[bi, cur] and cb[bi] == 0.0:
                            cb[bi] = 1.0
                            for nxt_l in range(l_cnt):
                                if adj[bi, nxt_l] and not visited_l[nxt_l]:
                                    visited_l[nxt_l] = True
                                    queue.append(nxt_l)
                comp_l_rows.append(cl)
                comp_b_rows.append(cb)
            return _BufferedHostClosure(
                read_id=read_id,
                is_b4=False,
                lig_names=tuple(ligands),
                bind_names=tuple(binders),
                lig_indices=tuple(sp_index[l_id] for l_id in ligands),
                bind_indices=tuple(sp_index[b] for b in binders),
                proton_name=proton if proton_pos is not None else None,
                proton_lig_pos=proton_pos,
                k_mM=None,
                log_beta_prime=log_beta_p,
                counts=counts,
                present=present,
                comp_l=np.stack(comp_l_rows, axis=0),
                comp_b=np.stack(comp_b_rows, axis=0),
            )
    return None


def _is_entity_alive(
    life: tuple[float | None, float | None], time_s: float, *, before: bool
) -> bool:
    """Exact Spatial Replay v2 lifetime predicate over ``[birth_s, death_s)`` (rule 5).

    On a segment's terminal ``left_limit`` sample (``before=True``, the state just before
    ``time_s``), an entity is alive iff ``birth_s < time_s <= death_s``; otherwise
    ``birth_s <= time_s < death_s``. Matches ``spatial_replay_validate.check_lives`` and
    ``visualizer/src/spatial/package.js::RunView.lives``.
    """
    birth, death = life
    if before:
        return (birth is None or birth < time_s) and (death is None or time_s <= death)
    return (birth is None or birth <= time_s) and (death is None or time_s < death)


def _derive_lifetime(
    active_series: np.ndarray, times: np.ndarray, *, dt_hint: float
) -> tuple[float | None, float | None]:
    """Derive canonical Spatial Replay v2 ``(birth_s, death_s)`` from a per-sample active mask.

    - Always active -> ``(None, None)`` (unrestricted; no ``lifetimes@1`` needed).
    - Never active during ``[start_s, end_s]`` (unawakened dormant slot) -> ``(birth_s > end_s,
      None)`` so ``alive(id, t)`` is strictly ``False`` for every ``t in [start_s, end_s]`` on
      both ``"at"`` and ``"before"`` sides.
    - Single contiguous active interval ``[first, last]`` -> ``birth_s = None`` if ``first == 0``
      else ``times[first]``, and ``death_s = None`` if ``last == len(times) - 1`` else
      ``times[last + 1]``.
    - Non-contiguous active mask (re-birth of the same entity ID) -> refused fail-closed.
    """
    active = np.asarray(active_series, dtype=bool)
    if bool(np.all(active)):
        return None, None
    on_idx = np.flatnonzero(active)
    if on_idx.size == 0:
        end_s = float(times[-1])
        cand = end_s + float(dt_hint) if dt_hint > 0.0 else end_s + 1.0
        never_born = (
            float(cand)
            if (math.isfinite(cand) and cand > end_s)
            else float(math.nextafter(end_s, math.inf))
        )
        return never_born, None
    first = int(on_idx[0])
    last = int(on_idx[-1])
    if int(on_idx.size) != last - first + 1:
        raise RecordingRefused(
            "non-contiguous entity active mask: an entity ID cannot be born twice under "
            "Spatial Replay v2"
        )
    birth_s = None if first == 0 else float(times[first])
    death_s = None if last == len(times) - 1 else float(times[last + 1])
    return birth_s, death_s


def _extract_division_event_record(raw: Any) -> dict[str, Any] | None:
    """Normalize a spec dict, ``LiveDivisionResult``, or ``LiveDivisionEvent`` into a plain
    ``{mother, daughter, time}`` lineage record without importing engine modules."""
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        mother = raw.get("mother") or raw.get("mother_cell_id")
        daughter = raw.get("daughter") or raw.get("daughter_cell_id")
        t_val = raw.get("time")
        if mother is None or daughter is None:
            return None
        out: dict[str, Any] = {"mother": str(mother), "daughter": str(daughter)}
        if t_val is not None:
            out["time"] = float(t_val)
        for key in ("volume_fraction", "area_fraction", "rotor_fraction"):
            if raw.get(key) is not None:
                out[key] = float(raw[key])
        return out
    if getattr(raw, "executed", True) is False:
        return None
    ev = getattr(raw, "event", raw)
    if ev is None:
        return None
    mother = getattr(ev, "mother_cell_id", None) or getattr(ev, "mother", None)
    daughter = getattr(ev, "daughter_cell_id", None) or getattr(ev, "daughter", None)
    if mother is None or daughter is None:
        return None
    out = {"mother": str(mother), "daughter": str(daughter)}
    t_val = getattr(ev, "time", None)
    if t_val is not None:
        out["time"] = float(t_val)
    for key in ("volume_fraction", "area_fraction", "rotor_fraction"):
        val = getattr(ev, key, None)
        if val is not None:
            out[key] = float(val)
    return out


def _eval_prescribed_positions(
    trajectories: Mapping[str, Sequence[Mapping[str, Any]]],
    port_ids: Sequence[str],
    initial_positions: Mapping[str, tuple[float, float, float]],
    time_s: float,
) -> np.ndarray:
    """Evaluate exact piecewise-linear prescribed port positions [P, 3] (metres) at ``time_s``."""
    out = np.zeros((len(port_ids), 3), dtype=np.float64)
    for pi, pid in enumerate(port_ids):
        wps = trajectories.get(pid)
        if not wps:
            out[pi] = initial_positions[pid]
            continue
        times = [float(wp["time"]) for wp in wps]
        k = bisect_right(times, float(time_s)) - 1
        if k < 0:
            k = 0
        wp0 = wps[k]
        p0 = np.asarray(wp0["position_m"], dtype=np.float64)
        if k + 1 < len(wps):
            wp1 = wps[k + 1]
            dt_seg = float(wp1["time"]) - float(wp0["time"])
            p1 = np.asarray(wp1["position_m"], dtype=np.float64)
            alpha = (float(time_s) - float(wp0["time"])) / dt_seg if dt_seg > 0.0 else 0.0
            out[pi] = p0 + alpha * (p1 - p0)
        else:
            out[pi] = p0
    return out


# ------------------------------------------------------------------ streaming binary sink


class _StreamedArrayBuffer:
    """In-flight buffer for one incrementally streamed 3D field array."""

    def __init__(
        self,
        array_id: str,
        dtype: str,
        tail_shape: tuple[int, ...],
        axes: list[str],
        index_maps: dict[str, Any],
        chunk_bytes: int,
        track_range: bool,
    ):
        self.array_id = array_id
        self.dtype = dtype
        self.np_dtype = rec.NUMPY_DTYPES[dtype]
        self.tail_shape = tail_shape
        self.axes = list(axes)
        self.index_maps = dict(index_maps)
        self.chunk_bytes = chunk_bytes
        self.track_range = track_range
        self.row_nbytes = int(math.prod(tail_shape)) * C.DTYPES[dtype][1]
        self.rows: list[np.ndarray] = []
        self.times: list[float] = []
        self.buf_bytes = 0
        self.total_rows = 0
        self.chunks: list[dict[str, Any]] = []


class _StreamingArrays:
    """Disk-backed, O(chunk)-RAM, 8-byte-aligned multi-chunk raw array writer.

    Writes directly to ``<run_folder>/data/arrays[-NNNN].bin`` with running SHA-256 digests and
    automatic ``resource_limit`` (default ``C.RESOURCE_LIMIT = 1 GiB``) file rollover.
    """

    def __init__(self, run_folder: Path, *, resource_limit: int = C.RESOURCE_LIMIT):
        if resource_limit < C.RESOURCE_ALIGN or resource_limit > C.RESOURCE_LIMIT:
            raise RecordingRefused(
                f"resource_limit {resource_limit} must lie in "
                f"[{C.RESOURCE_ALIGN}, {C.RESOURCE_LIMIT}]"
            )
        self._run_folder = Path(run_folder)
        self._resource_limit = int(resource_limit)
        self._file_number = 0
        self._offset = 0
        self._stream: Any = None
        self._hasher: Any = None
        self._resources: dict[str, dict[str, Any]] = {}
        self._descriptors: dict[str, dict[str, Any]] = {}
        self._streamed: dict[str, _StreamedArrayBuffer] = {}
        self._taken_ids: set[str] = set()
        self._closed = False

    def _open_next_file(self) -> None:
        if self._stream is not None:
            self._close_active_file()
            self._file_number += 1
        name = rec.data_file(self._file_number)
        path = self._run_folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open("xb")
        self._hasher = hashlib.sha256()
        self._offset = 0

    def _close_active_file(self) -> None:
        if self._stream is not None:
            name = rec.data_file(self._file_number)
            self._stream.close()
            self._stream = None
            self._resources[name] = {
                "byte_length": self._offset,
                "sha256": self._hasher.hexdigest(),
            }
            self._hasher = None

    def _write_raw(self, raw_bytes: memoryview | bytes) -> tuple[str, int, int]:
        nbytes = len(raw_bytes)
        if nbytes > self._resource_limit:
            raise RecordingRefused(
                f"chunk of {nbytes:,} bytes exceeds resource limit of {self._resource_limit:,}"
            )
        if self._stream is None:
            self._open_next_file()
        pad_len = (-self._offset) % C.RESOURCE_ALIGN
        if self._offset > 0 and self._offset + pad_len + nbytes > self._resource_limit:
            self._open_next_file()
            pad_len = 0
        if pad_len:
            pad = bytes(pad_len)
            self._stream.write(pad)
            self._hasher.update(pad)
            self._offset += pad_len
        byte_offset = self._offset
        self._stream.write(raw_bytes)
        self._hasher.update(raw_bytes)
        self._offset += nbytes
        return rec.data_file(self._file_number), byte_offset, nbytes

    def _require_open(self) -> None:
        if self._closed:
            raise RecordingRefused("streaming array sink is already closed")

    def open_streamed(
        self,
        array_id: str,
        dtype: str,
        tail_shape: tuple[int, ...],
        axes: Sequence[str],
        index_maps: Mapping[str, Any] | None = None,
        *,
        chunk_bytes: int,
        track_range: bool = True,
    ) -> str:
        self._require_open()
        _checked_id(array_id, "streamed array_id")
        if array_id in self._taken_ids:
            raise RecordingRefused(f"array id {array_id!r} used twice")
        if dtype not in rec.NUMPY_DTYPES:
            raise RecordingRefused(f"unsupported dtype {dtype!r} for {array_id!r}")
        if len(axes) != 1 + len(tail_shape) or len(axes) > C.AXES_LIMIT:
            raise RecordingRefused(f"invalid axes {list(axes)!r} for {array_id!r}")
        buf = _StreamedArrayBuffer(
            array_id=array_id,
            dtype=dtype,
            tail_shape=tuple(int(n) for n in tail_shape),
            axes=list(axes),
            index_maps=dict(index_maps or {}),
            chunk_bytes=max(1, int(chunk_bytes)),
            track_range=track_range,
        )
        if buf.row_nbytes > self._resource_limit:
            raise RecordingRefused(
                f"single row of {array_id!r} is {buf.row_nbytes:,} bytes, over resource limit "
                f"{self._resource_limit:,}"
            )
        self._taken_ids.add(array_id)
        self._streamed[array_id] = buf
        return array_id

    def append_row(self, array_id: str, values: np.ndarray, time_s: float) -> None:
        self._require_open()
        buf = self._streamed[array_id]
        arr = np.asarray(values)
        if arr.shape != buf.tail_shape:
            raise RecordingRefused(
                f"streamed array {array_id!r}: row shape {arr.shape} != expected {buf.tail_shape}"
            )
        if arr.dtype.kind == "f" and not bool(np.all(np.isfinite(arr))):
            raise RecordingRefused(f"streamed array {array_id!r} holds a non-finite value")
        casted = np.ascontiguousarray(arr, dtype=buf.np_dtype)
        if casted.dtype.kind == "f" and not bool(np.all(np.isfinite(casted))):
            raise RecordingRefused(
                f"streamed array {array_id!r} overflowed to non-finite upon casting to {buf.dtype}"
            )
        casted = _norm_zero_array(casted)
        # Flush before appending if adding this row would overflow a single resource file
        if buf.rows and buf.buf_bytes + casted.nbytes > self._resource_limit:
            self._flush_streamed(buf)
        buf.rows.append(casted)
        buf.times.append(float(time_s))
        buf.buf_bytes += casted.nbytes
        if buf.buf_bytes >= buf.chunk_bytes:
            self._flush_streamed(buf)

    def _flush_streamed(self, buf: _StreamedArrayBuffer) -> None:
        if not buf.rows:
            return
        batch = np.ascontiguousarray(np.stack(buf.rows, axis=0), dtype=buf.np_dtype)
        times = list(buf.times)
        buf.rows.clear()
        buf.times.clear()
        buf.buf_bytes = 0

        max_rows_per_chunk = max(1, self._resource_limit // max(1, buf.row_nbytes))
        n_batch = int(batch.shape[0])
        pos = 0
        while pos < n_batch:
            end = min(n_batch, pos + max_rows_per_chunk)
            sub = np.ascontiguousarray(batch[pos:end], dtype=buf.np_dtype)
            raw = memoryview(sub.reshape(-1)).cast("B")
            res_name, byte_offset, byte_length = self._write_raw(raw)
            chunk: dict[str, Any] = {
                "source": {
                    "kind": "raw",
                    "resource": res_name,
                    "byte_offset": byte_offset,
                    "byte_length": byte_length,
                },
                "row_start": buf.total_rows,
                "row_count": end - pos,
                "time_min_s": float(times[pos]),
                "time_max_s": float(times[end - 1]),
            }
            if buf.track_range:
                lo = _norm_zero_scalar(float(sub.min()))
                hi = _norm_zero_scalar(float(sub.max()))
                chunk["value_min"] = lo
                chunk["value_max"] = hi
            buf.chunks.append(chunk)
            buf.total_rows += end - pos
            pos = end

    def add_array(
        self,
        array_id: str,
        values: np.ndarray,
        axes: Sequence[str],
        index_maps: Mapping[str, Any] | None = None,
        *,
        times: np.ndarray | None = None,
        range_needed: bool = False,
        mask: np.ndarray | None = None,
    ) -> str:
        self._require_open()
        _checked_id(array_id, "array_id")
        if array_id in self._taken_ids:
            raise RecordingRefused(f"array id {array_id!r} used twice")
        arr = np.asarray(values)
        dtype_name = arr.dtype.name
        if dtype_name not in rec.NUMPY_DTYPES:
            raise RecordingRefused(f"array {array_id!r} has unsupported dtype {dtype_name!r}")
        if arr.ndim != len(axes) or arr.ndim > C.AXES_LIMIT:
            raise RecordingRefused(
                f"array {array_id!r} shape {list(arr.shape)} mismatches axes {list(axes)}"
            )
        if arr.dtype.kind == "f" and not bool(np.all(np.isfinite(arr))):
            raise RecordingRefused(f"array {array_id!r} holds a non-finite value")
        data = np.ascontiguousarray(_norm_zero_array(arr), dtype=rec.NUMPY_DTYPES[dtype_name])
        row_nbytes = int(math.prod(data.shape[1:])) * C.DTYPES[dtype_name][1]
        if row_nbytes > self._resource_limit:
            raise RecordingRefused(
                f"single row of {array_id!r} ({row_nbytes:,} bytes) exceeds resource limit"
            )
        if times is None and data.nbytes > self._resource_limit:
            raise RecordingRefused(
                f"static array {array_id!r} ({data.nbytes:,} bytes) exceeds resource limit"
            )

        max_rows = (
            int(data.shape[0])
            if times is None
            else max(1, self._resource_limit // max(1, row_nbytes))
        )
        chunks: list[dict[str, Any]] = []
        n_rows = int(data.shape[0])
        pos = 0
        while pos < n_rows:
            end = min(n_rows, pos + max_rows)
            sub = np.ascontiguousarray(data[pos:end], dtype=rec.NUMPY_DTYPES[dtype_name])
            raw = memoryview(sub.reshape(-1)).cast("B")
            res_name, byte_offset, byte_length = self._write_raw(raw)
            chunk: dict[str, Any] = {
                "source": {
                    "kind": "raw",
                    "resource": res_name,
                    "byte_offset": byte_offset,
                    "byte_length": byte_length,
                },
                "row_start": pos,
                "row_count": end - pos,
            }
            if times is not None:
                chunk["time_min_s"] = float(times[pos])
                chunk["time_max_s"] = float(times[end - 1])
            if range_needed:
                sub_mask = None if mask is None else mask[pos:end]
                scale = rec.range_of(sub, sub_mask)
                if scale is not None:
                    chunk["value_min"] = _norm_zero_scalar(scale[0])
                    chunk["value_max"] = _norm_zero_scalar(scale[1])
            chunks.append(chunk)
            pos = end

        self._taken_ids.add(array_id)
        self._descriptors[array_id] = {
            "array_id": array_id,
            "dtype": dtype_name,
            "byte_order": C.BYTE_ORDER,
            "order": C.ARRAY_ORDER,
            "shape": [int(n) for n in data.shape],
            "axes": list(axes),
            "index_maps": dict(index_maps or {}),
            "chunks": chunks,
        }
        return array_id

    @property
    def has_arrays(self) -> bool:
        return bool(self._descriptors or self._streamed)

    def finish(self, run_id: str) -> dict[str, Any]:
        self._require_open()
        for buf in self._streamed.values():
            self._flush_streamed(buf)
            self._descriptors[buf.array_id] = {
                "array_id": buf.array_id,
                "dtype": buf.dtype,
                "byte_order": C.BYTE_ORDER,
                "order": C.ARRAY_ORDER,
                "shape": [buf.total_rows, *buf.tail_shape],
                "axes": buf.axes,
                "index_maps": buf.index_maps,
                "chunks": buf.chunks,
            }
        self._close_active_file()
        self._closed = True
        return {
            "format": C.SOURCE_ARRAYS_FORMAT,
            "schema_version": C.SCHEMA_VERSION,
            "run_id": run_id,
            "arrays": self._descriptors,
            "resources": self._resources,
        }

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.close()
            finally:
                self._stream = None
        self._closed = True


# ------------------------------------------------------------------ spec inspection (pure dict)


@dataclass(frozen=True)
class _ParsedContinuumSpec:
    """Host-only summary extracted from a SimulationSpec dict without importing engine modules."""

    model_id: str
    inner_model_id: str
    definition_sha256: str | None
    dt: float
    end_time: float
    solver: str
    precision: str
    backend: str
    jit: bool
    grid_shape_xyz: tuple[int, int, int]
    grid_cells_zyx: tuple[int, int, int]
    grid_low_m: tuple[float, float, float]
    grid_spacing_m: tuple[float, float, float]
    voxel_volume_pL: float
    face_flux_readout: str
    storage_mode: str
    grid_baseline_amount_fmol: np.ndarray | None  # [S_g] when storage_mode == "increment"
    overlap_mode: str
    electrolyte: dict[str, Any] | None
    grid_species_ids: tuple[str, ...]
    all_species_ids: tuple[str, ...]
    port_ids: tuple[str, ...]
    port_outside_slots: tuple[int, ...]
    port_volumes_pL: np.ndarray
    port_initial_positions_m: dict[str, tuple[float, float, float]]
    k_exch: int
    cell_ids: tuple[str, ...]
    cell_volumes_pL: np.ndarray
    cell_initial_amount_fmol: np.ndarray  # [S_all, C]
    cell_primary_membrane_idx: dict[str, int]
    port_owner_cells: tuple[tuple[str, ...], ...]
    collapse_ports_to_cells: bool
    dormant_cells: tuple[str, ...]
    division_events_raw: tuple[dict[str, Any], ...]
    rotor_ids: tuple[str, ...]
    rotor_owner_cell: dict[str, str]
    rotor_initial_directions: dict[str, int]
    rotor_initial_torques: dict[str, float]
    rotor_initial_locked: dict[str, int]
    rotor_controls_raw: tuple[dict[str, Any], ...]
    trajectories_raw: dict[str, list[dict[str, Any]]]
    reservoir_faces: tuple[str, ...]
    reservoir_volumes_pL: np.ndarray
    exterior_closure: _BufferedHostClosure | None
    cell_closure: _BufferedHostClosure | None
    piece_ids_bio: tuple[tuple[str, str], ...]
    piece_ids_rotors: tuple[tuple[str, str], ...]
    piece_ids_field: tuple[tuple[str, str], ...]


def _spec_to_dict(spec: Any) -> tuple[dict[str, Any], str | None]:
    if isinstance(spec, Mapping):
        raw = dict(spec)
        fp = None
    elif hasattr(spec, "to_dict") and callable(spec.to_dict):
        raw = dict(spec.to_dict())
        fp = getattr(spec, "fingerprint", None)
        if fp is not None and not isinstance(fp, str):
            fp = None
    else:
        raise RecordingRefused(
            f"spec must be a dict or SimulationSpec with .to_dict(), got {type(spec).__name__}"
        )
    if not isinstance(raw.get("model"), Mapping):
        raise RecordingRefused("spec dictionary is missing 'model'")
    return raw, fp


def _add_piece(out: list[tuple[str, str]], seen: set[str], piece_id: Any, role: str) -> None:
    if (
        isinstance(piece_id, str)
        and role in C.PIECE_ROLES
        and _PIECE_RE.fullmatch(piece_id)
        and piece_id not in seen
    ):
        seen.add(piece_id)
        out.append((piece_id, role))


def _extract_increment_baseline_amount_fmol(
    species_raw: Sequence[Any],
    shape_xyz: tuple[int, int, int],
    low_m: tuple[float, float, float],
    spacing_m: tuple[float, float, float],
    v_vox: float,
) -> np.ndarray:
    """Pure-host FR-84 Phase 2d baseline inventory ``[S_g]`` (fmol) matching
    ``continuum_field_exchange._evaluate_initial_increment_grid`` to 0 ULP, supporting both
    explicit ``baseline_concentration_mM`` and implicit initial-form baselines."""
    nx, ny, nz = shape_xyz
    n_vox = nx * ny * nz
    xc = low_m[0] + 0.5 * nx * spacing_m[0]
    yc = low_m[1] + 0.5 * ny * spacing_m[1]
    zc = low_m[2] + 0.5 * nz * spacing_m[2]
    c_base = np.empty(len(species_raw), dtype=np.float64)
    for i, entry in enumerate(species_raw):
        if not isinstance(entry, Mapping):
            raise RecordingRefused(f"species[{i}] must be a mapping")
        sid = str(entry.get("id", f"#{i}"))
        explicit = entry.get("baseline_concentration_mM")
        if explicit is not None:
            cb = _check_finite_real(explicit, f"species {sid!r}.baseline_concentration_mM")
            if cb < 0.0:
                raise RecordingRefused(
                    f"species {sid!r}.baseline_concentration_mM must be non-negative, got {cb!r}"
                )
            c_base[i] = cb
            continue
        init = entry.get("initial")
        if not isinstance(init, Mapping) or "form" not in init:
            raise RecordingRefused(
                f"species {sid!r} missing initial field declaration for increment storage baseline"
            )
        form = init["form"]
        if form == "uniform":
            cb = _check_finite_real(
                init.get("concentration_mM"), f"species {sid!r}.initial.concentration_mM"
            )
        elif form == "gaussian_pulse":
            cb = _check_finite_real(
                init.get("baseline_mM"), f"species {sid!r}.initial.baseline_mM"
            )
        elif form == "linear_gradient":
            base_mM = _check_finite_real(
                init.get("base_mM"), f"species {sid!r}.initial.base_mM"
            )
            raw_grad = init.get("gradient_mM_per_m")
            if (
                not isinstance(raw_grad, Sequence)
                or isinstance(raw_grad, (str, bytes))
                or len(raw_grad) != 3
            ):
                raise RecordingRefused(
                    f"species {sid!r}.initial.gradient_mM_per_m must be a 3-vector"
                )
            gx, gy, gz = (
                _check_finite_real(c, f"species {sid!r}.initial.gradient_mM_per_m")
                for c in raw_grad
            )
            raw_origin = init.get("origin_m")
            if raw_origin is None:
                ox, oy, oz = low_m
            else:
                if (
                    not isinstance(raw_origin, Sequence)
                    or isinstance(raw_origin, (str, bytes))
                    or len(raw_origin) != 3
                ):
                    raise RecordingRefused(f"species {sid!r}.initial.origin_m must be a 3-vector")
                ox, oy, oz = (
                    _check_finite_real(c, f"species {sid!r}.initial.origin_m") for c in raw_origin
                )
            cb = float(((base_mM + gx * (xc - ox)) + gy * (yc - oy)) + gz * (zc - oz))
        elif form == "explicit_array":
            raw_vals = init.get("concentration_mM")
            if not isinstance(raw_vals, Sequence) or isinstance(raw_vals, (str, bytes)):
                raise RecordingRefused(
                    f"species {sid!r}.initial.concentration_mM must be a numeric sequence"
                )
            try:
                arr = np.asarray(raw_vals, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise RecordingRefused(
                    f"species {sid!r}.initial.concentration_mM must be numeric"
                ) from exc
            if arr.ndim == 1 and arr.shape == (n_vox,):
                flat = arr
            elif arr.ndim == 3 and arr.shape == (nz, ny, nx):
                flat = arr.ravel()
            else:
                raise RecordingRefused(
                    f"species {sid!r}.initial.concentration_mM shape {arr.shape} does not match "
                    f"({nz}, {ny}, {nx}) or ({n_vox},)"
                )
            if not bool(np.all(np.isfinite(flat))):
                raise RecordingRefused(
                    f"species {sid!r}.initial.concentration_mM contains non-finite values"
                )
            cb = float(math.fsum(float(v) for v in flat) / n_vox)
        else:
            raise RecordingRefused(
                f"species {sid!r} unsupported initial field form {form!r} for increment baseline"
            )
        if not math.isfinite(cb) or cb < 0.0:
            raise RecordingRefused(
                f"species {sid!r} increment baseline concentration must be finite and "
                f"non-negative, got {cb!r}"
            )
        c_base[i] = cb
    n_base = (c_base * v_vox).astype(np.float64)
    if not bool(np.all(np.isfinite(n_base))) or not bool(np.all(n_base >= 0.0)):
        raise RecordingRefused("computed increment baseline inventory is invalid")
    return n_base


def _extract_spec_info(spec: Any) -> _ParsedContinuumSpec:
    raw, fp = _spec_to_dict(spec)
    model = raw["model"]
    experiment = raw.get("experiment", {})
    execution = raw.get("execution", {})

    operators = model.get("operators", [])
    cfe_op = next(
        (op for op in operators if isinstance(op, Mapping) and op.get("law") == _CFE_LAW_ID),
        None,
    )
    if cfe_op is None:
        raise RecordingRefused(f"spec does not declare operator {_CFE_LAW_ID!r}")

    grid = cfe_op["grid"]
    nx, ny, nz = (int(v) for v in grid["shape"])
    if nx < 1 or ny < 1 or nz < 1 or nx * ny * nz >= C.GRID_LIMIT:
        raise RecordingRefused(f"invalid continuum grid shape {[nx, ny, nz]!r}")
    low_m = tuple(_check_finite_real(v, "grid.low_m") for v in grid["low_m"])
    spacing_m = tuple(_check_finite_real(v, "grid.spacing_m") for v in grid["spacing_m"])
    if any(d <= 0.0 for d in spacing_m):
        raise RecordingRefused(f"grid.spacing_m must be strictly positive, got {spacing_m!r}")
    v_vox = _PL_PER_M3 * spacing_m[0] * spacing_m[1] * spacing_m[2]
    boundaries = {k: dict(v) for k, v in grid.get("boundaries", {}).items()}
    face_flux_readout = str(grid.get("face_flux_readout", "none"))
    raw_storage_mode = grid.get("storage_mode", "total")
    if type(raw_storage_mode) is not str or raw_storage_mode not in ("total", "increment"):
        raise RecordingRefused(
            f"unsupported grid.storage_mode {raw_storage_mode!r}; expected 'total' or 'increment'"
        )
    storage_mode = raw_storage_mode
    overlap_mode = str(cfe_op.get("overlap_mode", "disjoint_only"))
    electrolyte = (
        dict(cfe_op["electrolyte"]) if isinstance(cfe_op.get("electrolyte"), Mapping) else None
    )

    grid_species_raw = list(cfe_op.get("species", ()))
    grid_species_ids = tuple(str(sp["id"]) for sp in grid_species_raw)
    if not grid_species_ids:
        raise RecordingRefused("continuum_field_exchange@1 declares no grid species")
    if storage_mode == "increment":
        grid_baseline_amount_fmol: np.ndarray | None = _extract_increment_baseline_amount_fmol(
            grid_species_raw, (nx, ny, nz), low_m, spacing_m, v_vox
        )
    else:
        for sp in grid_species_raw:
            if isinstance(sp, Mapping) and sp.get("baseline_concentration_mM") is not None:
                raise RecordingRefused(
                    f"species {sp.get('id')!r}: baseline_concentration_mM requires "
                    "grid.storage_mode == 'increment'"
                )
        grid_baseline_amount_fmol = None
    all_species_ids = tuple(str(sp["id"]) for sp in model.get("species", ()))

    ports = list(cfe_op.get("ports", ()))
    if not ports:
        raise RecordingRefused("continuum_field_exchange@1 declares no ports")
    port_ids = tuple(str(pt["id"]) for pt in ports)
    port_volumes_list: list[float] = []
    for pt in ports:
        fp_raw = pt.get("footprint")
        if isinstance(fp_raw, Mapping) and fp_raw.get("law") == "box":
            raw_sz = fp_raw.get("size_m")
            if isinstance(raw_sz, (list, tuple)) and len(raw_sz) == 3:
                sx, sy, sz = (
                    _check_finite_real(c, f"port {pt['id']}.footprint.size_m") for c in raw_sz
                )
            else:
                s_val = _check_finite_real(raw_sz, f"port {pt['id']}.footprint.size_m")
                sx = sy = sz = s_val
            if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
                raise RecordingRefused(
                    f"port {pt['id']}.footprint.size_m must be strictly positive, got {(sx, sy, sz)!r}"
                )
            port_volumes_list.append(_PL_PER_M3 * sx * sy * sz)
        else:
            port_volumes_list.append(v_vox)
    port_volumes_pL = np.asarray(port_volumes_list, dtype=np.float64)
    port_outside_nodes = tuple(str(pt["outside_node"]) for pt in ports)
    extracellular_raw = list(model.get("extracellular", ()))
    extracellular_index = {
        str(ex["id"]): idx
        for idx, ex in enumerate(extracellular_raw)
        if isinstance(ex, Mapping) and "id" in ex
    }
    port_outside_slots = tuple(extracellular_index.get(oid, -1) for oid in port_outside_nodes)
    div_op = next(
        (op for op in operators if isinstance(op, Mapping) and op.get("law") == _DIVISION_LAW_ID),
        None,
    )
    dormant_cells = (
        tuple(str(cid) for cid in div_op.get("dormant_cells", ()))
        if isinstance(div_op, Mapping)
        else ()
    )
    division_events_raw = tuple(
        rec_ev
        for entry in (experiment.get("moving_slot_division_events") or ())
        if (rec_ev := _extract_division_event_record(entry)) is not None
    )
    k_set = {int(pt["exchange_interval_steps"]) for pt in ports}
    if len(k_set) != 1 or next(iter(k_set)) < 1:
        raise RecordingRefused(f"unsupported exchange_interval_steps set: {sorted(k_set)}")
    k_exch = next(iter(k_set))

    trajectories_raw = {
        str(pid): [
            {"time": float(wp["time"]), "position_m": [float(c) for c in wp["position_m"]]}
            for wp in wps
        ]
        for pid, wps in (experiment.get("continuum_field_trajectories") or {}).items()
    }
    port_init_pos: dict[str, tuple[float, float, float]] = {}
    for pt in ports:
        pid = str(pt["id"])
        if pt.get("initial_position_m") is not None:
            pos = tuple(
                _check_finite_real(c, f"port {pid}.initial_position_m")
                for c in pt["initial_position_m"]
            )
            port_init_pos[pid] = (pos[0], pos[1], pos[2])
        elif pid in trajectories_raw and trajectories_raw[pid]:
            p0 = trajectories_raw[pid][0]["position_m"]
            port_init_pos[pid] = (float(p0[0]), float(p0[1]), float(p0[2]))
        else:
            raise RecordingRefused(
                f"port {pid!r} declares neither initial_position_m nor trajectory"
            )

    cells_raw = list(model.get("cells", ()))
    cell_ids = tuple(str(c["id"]) for c in cells_raw)
    cell_vols = np.array([float(c["volume_pL"]) for c in cells_raw], dtype=np.float64)
    cell_init_amt = np.zeros((len(all_species_ids), len(cell_ids)), dtype=np.float64)
    for ci, c in enumerate(cells_raw):
        init_map = c.get("initial_amount_fmol", {})
        for si, sname in enumerate(all_species_ids):
            cell_init_amt[si, ci] = float(init_map.get(sname, 0.0))

    membranes_raw = list(model.get("membranes", ()))
    mem_by_id = {str(m["id"]): m for m in membranes_raw}

    # Map each port to owning cell(s) via membranes
    port_owner_cells_list: list[tuple[str, ...]] = []
    outside_to_cell_mems: dict[str, list[tuple[str, int]]] = {}
    for mi, m in enumerate(membranes_raw):
        outside_to_cell_mems.setdefault(str(m["outside"]), []).append((str(m["inside"]), mi))
    for out_node in port_outside_nodes:
        owners = tuple(dict.fromkeys(cid for cid, _ in outside_to_cell_mems.get(out_node, ())))
        port_owner_cells_list.append(owners)
    port_owner_cells = tuple(port_owner_cells_list)

    # 1-port-per-cell collapsing check
    single_owners = [owners[0] for owners in port_owner_cells if len(owners) == 1]
    collapse = (
        len(single_owners) == len(port_ids)
        and len(set(single_owners)) == len(port_ids)
        and set(single_owners) == set(cell_ids)
    )

    # Primary membrane per cell (prefer membrane attached to a continuum port)
    port_out_set = set(port_outside_nodes)
    cell_primary_mem: dict[str, int] = {}
    for mi, m in enumerate(membranes_raw):
        cid = str(m["inside"])
        if cid not in cell_primary_mem or str(m["outside"]) in port_out_set:
            prev_out = (
                None
                if cid not in cell_primary_mem
                else str(membranes_raw[cell_primary_mem[cid]]["outside"])
            )
            if prev_out is None or prev_out not in port_out_set:
                cell_primary_mem[cid] = mi

    # Rotors & schedules
    trans_block = model.get("transporters") or {}
    rotors_raw = list(trans_block.get("rotors", ())) if isinstance(trans_block, Mapping) else []
    rotor_ids = tuple(str(r["id"]) for r in rotors_raw)
    rotor_hosts = tuple(str(r["host"]) for r in rotors_raw)
    rotor_owner_cell: dict[str, str] = {}
    for rid, host_m in zip(rotor_ids, rotor_hosts, strict=True):
        m_dict = mem_by_id.get(host_m)
        if m_dict is not None:
            rotor_owner_cell[rid] = str(m_dict["inside"])
    rotor_controls_raw = tuple(
        dict(item) for item in (experiment.get("rotor_controls") or ()) if isinstance(item, Mapping)
    )
    r_init_dir: dict[str, int] = dict.fromkeys(rotor_ids, 1)
    r_init_trq: dict[str, float] = dict.fromkeys(rotor_ids, 0.0)
    r_init_lck: dict[str, int] = dict.fromkeys(rotor_ids, 0)
    for rc in rotor_controls_raw:
        rid = str(rc.get("rotor_id", ""))
        if rid not in r_init_dir:
            continue
        if isinstance(rc.get("direction"), list) and rc["direction"]:
            r_init_dir[rid] = int(rc["direction"][0].get("direction", 1))
        if isinstance(rc.get("torque"), list) and rc["torque"]:
            r_init_trq[rid] = float(rc["torque"][0].get("torque_pN_nm", 0.0))
        if isinstance(rc.get("lock"), list) and rc["lock"]:
            r_init_lck[rid] = int(bool(rc["lock"][0].get("locked", False)))

    # Phase 2c finite_reservoir faces in canonical FACE_KEYS order
    res_faces = tuple(
        fk for fk in _FACE_KEYS if boundaries.get(fk, {}).get("kind") == "finite_reservoir"
    )
    res_vols = np.array(
        [float(boundaries[fk]["volume_pL"]) for fk in res_faces], dtype=np.float64
    )

    # Pure-NumPy host closures for Phase 2b exterior & intracellular pH
    exterior_closure = (
        _build_host_closure(model, set(port_outside_nodes), grid_species_ids)
        if electrolyte is not None
        else None
    )
    cell_closure = _build_host_closure(model, set(cell_ids), all_species_ids)

    # Collect real Cells piece IDs for detail.physical_approximation
    model_id = str(model.get("id", ""))
    inner_model_id = str(model.get("inner_model", model_id))
    field_pieces: list[tuple[str, str]] = []
    seen_f: set[str] = set()
    _add_piece(field_pieces, seen_f, model_id, "model")
    _add_piece(field_pieces, seen_f, _CFE_LAW_ID, "operator")
    if exterior_closure is not None:
        role = "kind" if exterior_closure.read_id == _PROTON_BUFFER_V1_ID else "law"
        _add_piece(field_pieces, seen_f, exterior_closure.read_id, role)

    bio_pieces: list[tuple[str, str]] = []
    seen_b: set[str] = set()
    _add_piece(bio_pieces, seen_b, inner_model_id, "model")
    has_rxns = any(isinstance(op, Mapping) and op.get("law") == _RXN_LAW_ID for op in operators)
    if has_rxns:
        _add_piece(bio_pieces, seen_b, _RXN_LAW_ID, "operator")
    if isinstance(trans_block, Mapping) and trans_block.get("populations"):
        _add_piece(bio_pieces, seen_b, _TRANSPORTER_KIND_ID, "kind")
        for pop in trans_block.get("populations", ()):
            _add_piece(bio_pieces, seen_b, pop.get("law"), "law")
    if model.get("passive_routes"):
        _add_piece(bio_pieces, seen_b, _PASSIVE_ROUTES_KIND_ID, "kind")
        for pr in model.get("passive_routes", ()):
            _add_piece(bio_pieces, seen_b, pr.get("law"), "law")
    if cell_closure is not None:
        role = "kind" if cell_closure.read_id == _PROTON_BUFFER_V1_ID else "law"
        _add_piece(bio_pieces, seen_b, cell_closure.read_id, role)

    rotor_pieces: list[tuple[str, str]] = []
    seen_r: set[str] = set()
    if rotor_ids:
        _add_piece(rotor_pieces, seen_r, _TRANSPORTER_KIND_ID, "kind")
        turned_by_ids = {r.get("turned_by") for r in rotors_raw if r.get("turned_by")}
        for pop in (trans_block.get("populations", ()) if isinstance(trans_block, Mapping) else ()):
            if pop.get("id") in turned_by_ids:
                _add_piece(rotor_pieces, seen_r, pop.get("law"), "law")

    return _ParsedContinuumSpec(
        model_id=model_id,
        inner_model_id=inner_model_id,
        definition_sha256=fp,
        dt=float(execution.get("dt", 0.0)),
        end_time=float(experiment.get("end_time", 0.0)),
        solver=str(execution.get("solver", "unknown")),
        precision=str(execution.get("precision", "float64")),
        backend=str(execution.get("backend", "cpu")),
        jit=bool(execution.get("jit", False)),
        grid_shape_xyz=(nx, ny, nz),
        grid_cells_zyx=(nz, ny, nx),
        grid_low_m=(low_m[0], low_m[1], low_m[2]),
        grid_spacing_m=(spacing_m[0], spacing_m[1], spacing_m[2]),
        voxel_volume_pL=v_vox,
        face_flux_readout=face_flux_readout,
        storage_mode=storage_mode,
        grid_baseline_amount_fmol=grid_baseline_amount_fmol,
        overlap_mode=overlap_mode,
        electrolyte=electrolyte,
        grid_species_ids=grid_species_ids,
        all_species_ids=all_species_ids,
        port_ids=port_ids,
        port_outside_slots=port_outside_slots,
        port_volumes_pL=port_volumes_pL,
        port_initial_positions_m=port_init_pos,
        k_exch=k_exch,
        cell_ids=cell_ids,
        cell_volumes_pL=cell_vols,
        cell_initial_amount_fmol=cell_init_amt,
        cell_primary_membrane_idx=cell_primary_mem,
        port_owner_cells=port_owner_cells,
        collapse_ports_to_cells=collapse,
        dormant_cells=dormant_cells,
        division_events_raw=division_events_raw,
        rotor_ids=rotor_ids,
        rotor_owner_cell=rotor_owner_cell,
        rotor_initial_directions=r_init_dir,
        rotor_initial_torques=r_init_trq,
        rotor_initial_locked=r_init_lck,
        rotor_controls_raw=rotor_controls_raw,
        trajectories_raw=trajectories_raw,
        reservoir_faces=res_faces,
        reservoir_volumes_pL=res_vols,
        exterior_closure=exterior_closure,
        cell_closure=cell_closure,
        piece_ids_bio=tuple(bio_pieces),
        piece_ids_rotors=tuple(rotor_pieces),
        piece_ids_field=tuple(field_pieces),
    )


# ------------------------------------------------------------------ option validation


def _validate_options(
    options: ContinuumReplayOptions, parsed: _ParsedContinuumSpec
) -> tuple[str, str, tuple[str, ...]]:
    _checked_id(options.run_id, "options.run_id")
    case_id = options.run_id if options.case_id is None else options.case_id
    _checked_id(case_id, "options.case_id")
    if not C.words(options.run_label):
        raise RecordingRefused("options.run_label must be non-empty words")
    if options.length_unit not in C.LENGTH_UNITS:
        raise RecordingRefused(
            f"options.length_unit must be one of {C.LENGTH_UNITS}, got {options.length_unit!r}"
        )
    if options.field_dtype not in ("float64", "float32"):
        raise RecordingRefused(
            f"options.field_dtype must be 'float64' or 'float32', got {options.field_dtype!r}"
        )
    if options.field_layout not in ("per_species", "multi_member"):
        raise RecordingRefused(
            f"options.field_layout must be 'per_species' or 'multi_member', "
            f"got {options.field_layout!r}"
        )
    if options.namespace_mode not in ("auto", "cells", "continuum"):
        raise RecordingRefused(f"invalid namespace_mode {options.namespace_mode!r}")
    if (
        isinstance(options.field_stride_intervals, bool)
        or options.field_stride_intervals < 1
        or isinstance(options.exchange_stride_intervals, bool)
        or options.exchange_stride_intervals < 1
    ):
        raise RecordingRefused("field_stride_intervals and exchange_stride_intervals must be >= 1")
    if (
        isinstance(options.field_chunk_bytes, bool)
        or not (1 <= options.field_chunk_bytes <= C.RESOURCE_LIMIT)
    ):
        raise RecordingRefused(
            f"field_chunk_bytes must lie in [1, {C.RESOURCE_LIMIT}], "
            f"got {options.field_chunk_bytes!r}"
        )
    if (
        isinstance(options.fields_byte_budget, bool)
        or not (1 <= options.fields_byte_budget <= C.FIELDS_LIMIT)
    ):
        raise RecordingRefused(
            f"fields_byte_budget must lie in [1, {C.FIELDS_LIMIT}], "
            f"got {options.fields_byte_budget!r}"
        )
    if options.replicate is not None and (
        isinstance(options.replicate, bool)
        or not isinstance(options.replicate, int)
        or options.replicate < 0
    ):
        raise RecordingRefused(
            f"options.replicate must be a whole number >= 0, got {options.replicate!r}"
        )

    if options.species is None:
        exported_species = parsed.grid_species_ids
    else:
        exported_species = tuple(options.species)
        if not exported_species:
            raise RecordingRefused("options.species cannot be empty")
        unknown = [s for s in exported_species if s not in parsed.grid_species_ids]
        if unknown:
            raise RecordingRefused(
                f"options.species names undeclared grid species: {unknown!r}"
            )
        if len(set(exported_species)) != len(exported_species):
            raise RecordingRefused("options.species contains duplicate species IDs")

    for sp in options.include_intracellular_species:
        if sp not in parsed.all_species_ids:
            raise RecordingRefused(
                f"include_intracellular_species names unknown model species {sp!r}"
            )
    if len(set(options.include_intracellular_species)) != len(
        options.include_intracellular_species
    ):
        raise RecordingRefused(
            "options.include_intracellular_species contains duplicate species IDs"
        )

    ext_cl = parsed.exterior_closure
    will_emit_field_pH = bool(
        ext_cl is not None
        and options.include_derived_pH
        and ext_cl.proton_name is not None
        and ext_cl.proton_name in parsed.grid_species_ids
    )
    if options.primary_field_species is not None:
        if not isinstance(options.primary_field_species, str) or not options.primary_field_species:
            raise RecordingRefused(
                f"options.primary_field_species must be None or a non-empty string, "
                f"got {options.primary_field_species!r}"
            )
        if options.primary_field_species == "pH":
            if not will_emit_field_pH and "pH" not in exported_species:
                raise RecordingRefused(
                    "options.primary_field_species='pH' requires a buffered exterior proton "
                    "closure with include_derived_pH=True"
                )
        elif options.primary_field_species not in exported_species:
            hint_ph = " (or 'pH')" if will_emit_field_pH else ""
            raise RecordingRefused(
                f"options.primary_field_species={options.primary_field_species!r} is not in "
                f"exported grid species {list(exported_species)!r}{hint_ph}"
            )

    if options.focal_cell_id is not None:
        if not isinstance(options.focal_cell_id, str) or not options.focal_cell_id:
            raise RecordingRefused(
                f"options.focal_cell_id must be None or a non-empty string, "
                f"got {options.focal_cell_id!r}"
            )
        _replay_id(options.focal_cell_id)
        valid_focal = set(parsed.cell_ids) | set(parsed.port_ids)
        if not parsed.collapse_ports_to_cells:
            valid_focal |= {f"port-{_replay_id(pid)}" for pid in parsed.port_ids}
        if options.focal_cell_id not in valid_focal:
            raise RecordingRefused(
                f"options.focal_cell_id={options.focal_cell_id!r} does not match any "
                f"declared cell ID {list(parsed.cell_ids)!r} or port ID "
                f"{list(parsed.port_ids)!r}"
            )

    for cid, geom in options.body_geometry.items():
        if cid not in parsed.cell_ids or geom.cell_id != cid:
            raise RecordingRefused(
                f"body_geometry entry {cid!r} does not match a declared cell ID"
            )
        if geom.shape_kind not in ("sphere", "capsule"):
            raise RecordingRefused(
                f"body_geometry[{cid!r}].shape_kind invalid: {geom.shape_kind!r}"
            )
        if geom.origin_kind not in C.ORIGINS:
            raise RecordingRefused(f"body_geometry[{cid!r}].origin_kind invalid")
        if _check_finite_real(geom.radius_m, f"body_geometry[{cid!r}].radius_m") <= 0.0:
            raise RecordingRefused(f"body_geometry[{cid!r}].radius_m must be > 0")
        if geom.shape_kind == "capsule":
            if _check_finite_real(geom.length_m, f"body_geometry[{cid!r}].length_m") <= 0.0:
                raise RecordingRefused(f"body_geometry[{cid!r}].length_m must be > 0")
            _check_unit_vec3(geom.axis, f"body_geometry[{cid!r}].axis")
        if geom.body_model_kind is not None:
            if geom.body_model_kind != "rod_bacterium":
                raise RecordingRefused(f"unsupported body_model_kind {geom.body_model_kind!r}")
            if geom.shape_kind != "capsule":
                raise RecordingRefused(
                    f"body_geometry[{cid!r}]: rod_bacterium requires shape_kind='capsule'"
                )
            if not parsed.collapse_ports_to_cells:
                raise RecordingRefused(
                    f"body_geometry[{cid!r}]: body_model_kind={geom.body_model_kind!r} "
                    "requires a 1-port-per-cell layout"
                )
            if geom.stands_for not in C.BODY_KINDS["rod_bacterium"]["surfaces"]:
                raise RecordingRefused(f"invalid stands_for {geom.stands_for!r}")
            if geom.taxon is not None:
                rec.check_taxon(geom.taxon, f"body_geometry[{cid!r}].taxon")
            if geom.envelope_track_species is not None and (
                geom.envelope_track_species not in exported_species
                and not (geom.envelope_track_species == "pH" and will_emit_field_pH)
            ):
                raise RecordingRefused(
                    f"body_geometry[{cid!r}].envelope_track_species="
                    f"{geom.envelope_track_species!r} is not an exported sampled species"
                )
            if geom.cytoplasm_track_species is not None and (
                geom.cytoplasm_track_species not in options.include_intracellular_species
                and geom.cytoplasm_track_species != "pH"
            ):
                raise RecordingRefused(
                    f"body_geometry[{cid!r}].cytoplasm_track_species="
                    f"{geom.cytoplasm_track_species!r} is not in include_intracellular_species"
                )
        for rid, (mpos, mquat) in geom.rotor_mounts.items():
            if rid not in parsed.rotor_ids:
                raise RecordingRefused(f"rotor_mounts names unknown rotor {rid!r}")
            _check_vec3(mpos, f"body_geometry[{cid!r}].rotor_mounts[{rid!r}].position")
            _check_quaternion_xyzw(
                mquat, f"body_geometry[{cid!r}].rotor_mounts[{rid!r}].orientation"
            )

    _check_no_machine_paths(dict(options.run_parameters), "options.run_parameters")
    return options.run_id, case_id, exported_species


def _validate_metadata(metadata: ContinuumPackageMetadata) -> dict[str, Any]:
    if metadata.visibility not in C.VISIBILITIES:
        raise RecordingRefused(
            f"metadata.visibility must be one of {C.VISIBILITIES}, got {metadata.visibility!r}"
        )
    if not C.words(metadata.licence):
        raise RecordingRefused("metadata.licence must be non-empty words")
    if not (
        isinstance(metadata.created_utc, str)
        and re.fullmatch(C.CREATED_PATTERN, metadata.created_utc)
    ):
        raise RecordingRefused(
            f"metadata.created_utc must match YYYY-MM-DDTHH:MM:SSZ, got {metadata.created_utc!r}"
        )
    statement = rec.source_statement(metadata.source)
    if isinstance(metadata.subjects, Sequence):
        for k, item in enumerate(metadata.subjects):
            if isinstance(item, Mapping) and "taxon" in item:
                rec.check_taxon(item["taxon"], f"subjects[{k}].taxon")
    for name, val in (
        ("metadata.experiment", dict(metadata.experiment)),
        ("metadata.subjects", list(metadata.subjects)),
        ("metadata.provenance", dict(metadata.provenance)),
        ("metadata.parameters", list(metadata.parameters)),
        ("metadata.comparisons", list(metadata.comparisons)),
    ):
        _check_no_machine_paths(val, name)
    if metadata.presentation_override is not None:
        _check_no_machine_paths(
            dict(metadata.presentation_override), "metadata.presentation_override"
        )
    return statement


# ------------------------------------------------------------------ per-run streaming builder


@dataclass
class _PendingEvent:
    event_id: str
    kind: str
    label: str
    time_s: float
    entity_ids: list[str]
    origin: dict[str, Any]
    state_change: dict[str, Any]
    breaks_tracks: list[str]
    continuous_tracks: list[str]
    source_resolution_s: float | None = None


class _RunBuilder:
    """Streams one continuum run into ``run_folder`` and builds its view/index/events/evidence."""

    def __init__(
        self,
        run_folder: Path,
        spec: Any,
        options: ContinuumReplayOptions,
        source_statement: Mapping[str, Any],
        *,
        run_manifest_sha256: str | None = None,
        resource_limit: int = C.RESOURCE_LIMIT,
        parsed: _ParsedContinuumSpec | None = None,
        validated: tuple[str, str, tuple[str, ...]] | None = None,
    ):
        self._run_folder = Path(run_folder)
        self._parsed = _extract_spec_info(spec) if parsed is None else parsed
        self._options = options
        self._source_statement = dict(source_statement)
        self._run_manifest_sha256 = run_manifest_sha256
        self._run_id, self._case_id, self._exported_species = (
            _validate_options(options, self._parsed) if validated is None else validated
        )
        self._scale_L = _LENGTH_SCALE[options.length_unit]
        self._effective_fields_budget = min(int(options.fields_byte_budget), C.FIELDS_LIMIT)
        self._projected_fields_bytes = 0
        self._arrays = _StreamingArrays(run_folder, resource_limit=resource_limit)

        # Collision-checked ID registries
        self._entity_ids = _IdScope("entity")
        self._species_ids = _IdScope("species")
        self._entity_ids.reserve("medium")
        for cid in self._parsed.cell_ids:
            self._entity_ids.register(cid)
        if not self._parsed.collapse_ports_to_cells:
            for pid in self._parsed.port_ids:
                self._entity_ids.register(pid, prefix="port-")
        if options.include_rotors:
            for rid in self._parsed.rotor_ids:
                self._entity_ids.register(rid)
        if options.include_reservoirs_and_fluxes:
            for fk in self._parsed.reservoir_faces:
                self._entity_ids.reserve(f"reservoir-{_FACE_SLUGS[fk]}")
        for sp in self._parsed.all_species_ids:
            self._species_ids.register(sp)
        for sp in self._parsed.grid_species_ids:
            self._species_ids.register(sp)

        # Port -> entity ID mapping (collapsed to cell when 1-to-1)
        if self._parsed.collapse_ports_to_cells:
            self._port_entity_ids = tuple(
                self._entity_ids.get(owners[0]) for owners in self._parsed.port_owner_cells
            )
        else:
            self._port_entity_ids = tuple(
                self._entity_ids.get(pid) for pid in self._parsed.port_ids
            )
        self._cell_entity_ids = tuple(self._entity_ids.get(cid) for cid in self._parsed.cell_ids)
        self._rotor_entity_ids = (
            tuple(self._entity_ids.get(rid) for rid in self._parsed.rotor_ids)
            if options.include_rotors
            else ()
        )

        # Grid species indices for exported species
        grid_sp_index = {s: i for i, s in enumerate(self._parsed.grid_species_ids)}
        self._exp_grid_idx = [grid_sp_index[s] for s in self._exported_species]
        all_sp_index = {s: i for i, s in enumerate(self._parsed.all_species_ids)}
        self._intra_all_idx = [all_sp_index[s] for s in options.include_intracellular_species]

        # Derived Phase 2b fields & grid positivity partitions (binders allow >= 0.0)
        ext_cl = self._parsed.exterior_closure
        binder_idx_set = set(ext_cl.bind_indices) if ext_cl is not None else set()
        self._grid_nonneg_rows = tuple(
            i for i in range(len(self._parsed.grid_species_ids)) if i in binder_idx_set
        )
        self._grid_pos_rows = tuple(
            i for i in range(len(self._parsed.grid_species_ids)) if i not in binder_idx_set
        )
        self._derived_free_species: tuple[str, ...] = ()
        self._emit_field_pH = False
        if ext_cl is not None:
            if options.include_derived_free_species:
                self._derived_free_species = tuple(
                    s for s in self._exported_species if s in ext_cl.buffered_names
                )
            if (
                options.include_derived_pH
                and ext_cl.proton_name is not None
                and ext_cl.proton_name in self._parsed.grid_species_ids
            ):
                self._emit_field_pH = True

        # Open streamed 3D field arrays
        nz, ny, nx = self._parsed.grid_cells_zyx
        self._field_array_ids: dict[str, str] = {}
        self._field_bytes_per_row: int = 0
        if options.field_layout == "per_species":
            for sp in self._exported_species:
                sid = self._species_ids.get(sp)
                fid = _checked_id(f"field-conc-{sid}", "field_id")
                aid = _checked_id(f"{fid}-samples-value-s0", "field array_id")
                self._arrays.open_streamed(
                    aid,
                    options.field_dtype,
                    (nz, ny, nx),
                    ("sample", *C.GRID_AXES),
                    chunk_bytes=options.field_chunk_bytes,
                    track_range=True,
                )
                self._field_array_ids[fid] = aid
                self._field_bytes_per_row += _projected_field_bytes_per_row(
                    (nz, ny, nx), options.field_dtype, per=1
                )
        else:
            fid = "field-conc"
            aid = "field-conc-samples-value-s0"
            self._arrays.open_streamed(
                aid,
                options.field_dtype,
                (nz, ny, nx, len(self._exported_species)),
                ("sample", *C.GRID_AXES, "member"),
                chunk_bytes=options.field_chunk_bytes,
                track_range=True,
            )
            self._field_array_ids[fid] = aid
            self._field_bytes_per_row += _projected_field_bytes_per_row(
                (nz, ny, nx), options.field_dtype, per=len(self._exported_species)
            )
        for sp in self._derived_free_species:
            sid = self._species_ids.get(sp)
            fid = _checked_id(f"field-free-{sid}", "derived free field_id")
            aid = _checked_id(f"{fid}-samples-value-s0", "derived free field array_id")
            self._arrays.open_streamed(
                aid,
                options.field_dtype,
                (nz, ny, nx),
                ("sample", *C.GRID_AXES),
                chunk_bytes=options.field_chunk_bytes,
                track_range=True,
            )
            self._field_array_ids[fid] = aid
            self._field_bytes_per_row += _projected_field_bytes_per_row(
                (nz, ny, nx), options.field_dtype, per=1
            )
        if self._emit_field_pH:
            fid = "field-pH"
            aid = "field-pH-samples-value-s0"
            self._arrays.open_streamed(
                aid,
                options.field_dtype,
                (nz, ny, nx),
                ("sample", *C.GRID_AXES),
                chunk_bytes=options.field_chunk_bytes,
                track_range=True,
            )
            self._field_array_ids[fid] = aid
            self._field_bytes_per_row += _projected_field_bytes_per_row(
                (nz, ny, nx), options.field_dtype, per=1
            )

        # Runtime recording buffers (compact tracks only; 3D fields stream straight to disk!)
        self._initialized = False
        self._has_orientations: bool | None = None
        self._pose_origin_kind: str = "prescribed"
        self._prev_cell_quats: dict[str, np.ndarray] = {}
        self._last_positions_m: np.ndarray = np.array(
            [self._parsed.port_initial_positions_m[pid] for pid in self._parsed.port_ids],
            dtype=np.float64,
        )

        # Bodies stream buffers
        self._cell_index: dict[str, int] = {
            cid: ci for ci, cid in enumerate(self._parsed.cell_ids)
        }
        self._bodies_times: list[float] = []
        self._bodies_cell_active: list[np.ndarray] = []  # [C] uint8
        self._bodies_port_active: list[np.ndarray] = []  # [P] uint8
        self._has_division_mask = False
        self._division_lineage: dict[str, dict[str, Any]] = {
            rec_ev["daughter"]: dict(rec_ev) for rec_ev in self._parsed.division_events_raw
        }
        self._bodies_positions: list[np.ndarray] = []  # [P, 3] in length_unit
        self._bodies_quats: list[np.ndarray] = []  # [P, 4] xyzw (port-ordered)
        self._bodies_cell_quats: list[dict[str, np.ndarray]] = []  # {cell_id: [4] xyzw}
        self._bodies_sampled: list[np.ndarray] = []  # [S_exp, P]
        self._bodies_sampled_pH: list[np.ndarray] = []  # [P]
        self._bodies_sigma: list[np.ndarray] = []  # [P]
        self._has_sigma = False
        self._bodies_intra: list[np.ndarray] = []  # [S_intra, C]
        self._bodies_cell_pH: list[np.ndarray] = []  # [C]
        self._has_cell_pH = False
        self._bodies_vm: list[np.ndarray] = []  # [C]
        self._bodies_vm_valid: list[np.ndarray] = []  # [C] uint8
        self._any_vm_valid = False
        self._bodies_rotor_angle: list[np.ndarray] = []  # [W]
        self._bodies_rotor_speed: list[np.ndarray] = []  # [W]
        self._bodies_rotor_speed_valid: list[np.ndarray] = []  # [W] uint8
        self._any_rotor_speed_valid = False
        self._bodies_prop_speed: list[np.ndarray] = []  # [C]
        self._bodies_prop_vel: list[np.ndarray] = []  # [C, 3]
        self._bodies_prop_power: list[np.ndarray] = []  # [C]
        self._bodies_prop_valid: list[np.ndarray] = []  # [C] uint8
        self._any_prop_valid = False

        # Per-cut boundary bookkeeping on `bodies` (keyed by exact row index in `_bodies_times`)
        self._bodies_cuts: set[int] = set()
        # {row_idx: {track_key: (right_value_or_None, right_valid_or_None, mask_left_bool)}}
        self._cut_overrides: dict[
            int, dict[str, tuple[np.ndarray | None, np.ndarray | None, bool]]
        ] = {}

        # Field stream scalar buffers (3D voxels go directly into self._arrays)
        self._field_times: list[float] = []
        self._res_amounts: list[np.ndarray] = []  # [S_exp, R]
        self._res_concs: list[np.ndarray] = []  # [S_exp, R]
        self._res_deltas: list[np.ndarray] = []  # [S_exp, R]
        self._has_res_data = False
        self._bflux_rows: list[np.ndarray] = []  # [S_exp, 6]
        self._bflux_valid: list[int] = []
        self._bflux_stride_accum: np.ndarray | None = None
        self._has_bflux = False

        # Exchange stream buffers
        self._exchange_times: list[float] = []
        self._exchange_cells: list[np.ndarray] = []  # list of [P, K_r] uint32
        self._exchange_amounts: list[np.ndarray] = []  # list of [S_exp, P, K_r] float64
        self._exchange_valid: list[np.ndarray] = []  # list of [P] uint8
        self._exchange_is_reconstructed = False
        self._exch_stride_accum: list[dict[int, np.ndarray]] = []  # per port {vox: [S_exp]}
        self._exch_stride_count = 0

        # Exchange-interval tracking
        self._last_field_step: int = -1
        self._last_exch_boundary_time: float = 0.0
        self._interval_index: int = 0
        self._prev_interval_grid: np.ndarray | None = None

        # Control stream (rotors)
        self._control_times: list[float] = []
        self._control_dirs: list[np.ndarray] = []  # [W] uint8 (0=reverse, 1=forward)
        self._control_torques: list[np.ndarray] = []  # [W] float64
        self._control_locked: list[np.ndarray] = []  # [W] uint8
        self._last_dir_map: dict[str, int] = dict(self._parsed.rotor_initial_directions)
        self._last_trq_map: dict[str, float] = dict(self._parsed.rotor_initial_torques)
        self._last_lck_map: dict[str, int] = dict(self._parsed.rotor_initial_locked)
        self._last_drag_map: dict[str, float] | None = None
        self._last_coupling_map: dict[str, tuple[tuple[float, ...], ...]] | None = None
        self._any_nonzero_torque = any(v != 0.0 for v in self._last_trq_map.values())
        self._any_locked = any(v != 0 for v in self._last_lck_map.values())

        # Events
        self._pending_events: list[_PendingEvent] = []
        self._event_counter = 0

    def close(self) -> None:
        self._arrays.close()

    # ------------------------------------------------------------ extraction helpers

    def _extract_active_masks(self, state: Any) -> tuple[np.ndarray, np.ndarray, bool]:
        """Return ``(active_cells [C], active_ports [P], has_division_mask)`` from state.

        Maps ``division_active_cell_mask`` through the cell-to-port ownership table (and
        intersects with ``division_active_outside_mask`` when present). Defaults to all-active
        when no ``division_active_cell_mask`` exists on ``state``.
        """
        c_cnt = len(self._parsed.cell_ids)
        p_cnt = len(self._parsed.port_ids)
        div_mask = getattr(state, "division_active_cell_mask", None)
        if div_mask is None:
            return np.ones(c_cnt, dtype=bool), np.ones(p_cnt, dtype=bool), False
        raw_c = np.asarray(div_mask, dtype=np.int64)
        if raw_c.ndim != 1 or raw_c.shape[0] < c_cnt:
            raise RecordingRefused("invalid division_active_cell_mask shape")
        active_c = raw_c[:c_cnt] > 0
        active_ports = np.ones(p_cnt, dtype=bool)
        for pi, owners in enumerate(self._parsed.port_owner_cells):
            if owners:
                active_ports[pi] = any(bool(active_c[self._cell_index[cid]]) for cid in owners)
        out_mask = getattr(state, "division_active_outside_mask", None)
        if out_mask is not None:
            raw_o = np.asarray(out_mask, dtype=np.int64)
            if raw_o.ndim == 1:
                for pi, slot in enumerate(self._parsed.port_outside_slots):
                    if 0 <= slot < raw_o.shape[0]:
                        active_ports[pi] = bool(active_ports[pi]) and bool(raw_o[slot] > 0)
        return active_c, active_ports, True

    def _ingest_division_events(self, raw_events: Sequence[Any] | None) -> None:
        if not raw_events:
            return
        for item in raw_events:
            rec_ev = _extract_division_event_record(item)
            if rec_ev is not None:
                self._division_lineage[rec_ev["daughter"]] = rec_ev

    def _extract_positions_and_orientations(
        self,
        context: LiveStepContext | None,
        fallback_positions_m: np.ndarray,
        *,
        is_initial: bool,
        active_cells: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, np.ndarray] | None]:
        pos_m = fallback_positions_m.copy()
        if context is not None and context.port_positions_m is not None:
            for pi, pid in enumerate(self._parsed.port_ids):
                if pid in context.port_positions_m:
                    pos_m[pi] = _check_vec3(
                        context.port_positions_m[pid], f"context.port_positions_m[{pid!r}]"
                    )
        has_so3 = context is not None and context.cell_orientations_so3 is not None
        has_quat = context is not None and context.cell_quaternions_xyzw is not None
        if has_so3 and has_quat:
            raise RecordingRefused(
                "supply at most one of cell_orientations_so3 and cell_quaternions_xyzw"
            )
        provided_orient = has_so3 or has_quat
        if is_initial:
            self._has_orientations = provided_orient
            if provided_orient:
                self._pose_origin_kind = "reconstructed"
        elif provided_orient != bool(self._has_orientations):
            raise RecordingRefused(
                "cell orientations must be supplied consistently at every recorded step "
                "(or omitted at every step)"
            )
        if not provided_orient:
            return pos_m, None, None

        assert context is not None

        def _is_key_dormant(key: str) -> bool:
            if active_cells is None:
                return False
            ci = self._cell_index.get(key)
            return ci is not None and not bool(active_cells[ci])

        def _resolve_key_quat(key: str) -> np.ndarray:
            prev_q = self._prev_cell_quats.get(key)
            if has_so3:
                assert context.cell_orientations_so3 is not None
                if key not in context.cell_orientations_so3:
                    if _is_key_dormant(key):
                        return _IDENTITY_QUAT.copy()
                    raise RecordingRefused(f"missing SO(3) orientation for {key!r}")
                q = _so3_to_quat_xyzw(
                    context.cell_orientations_so3[key],
                    f"cell_orientations_so3[{key!r}]",
                    prev_q=prev_q,
                )
            else:
                assert context.cell_quaternions_xyzw is not None
                if key not in context.cell_quaternions_xyzw:
                    if _is_key_dormant(key):
                        return _IDENTITY_QUAT.copy()
                    raise RecordingRefused(f"missing quaternion xyzw for {key!r}")
                q = _check_quaternion_xyzw(
                    context.cell_quaternions_xyzw[key], f"cell_quaternions_xyzw[{key!r}]"
                )
                if prev_q is not None and float(np.dot(q, prev_q)) < 0.0:
                    q = -q
            if not _is_key_dormant(key):
                self._prev_cell_quats[key] = q
            return q

        cell_quats: dict[str, np.ndarray] = {}
        port_quats = np.zeros((len(self._parsed.port_ids), 4), dtype=np.float64)
        for pi in range(len(self._parsed.port_ids)):
            owners = self._parsed.port_owner_cells[pi]
            key = owners[0] if owners else self._parsed.port_ids[pi]
            if key not in cell_quats:
                cell_quats[key] = _resolve_key_quat(key)
            port_quats[pi] = cell_quats[key]

        orient_map = (
            context.cell_orientations_so3 if has_so3 else context.cell_quaternions_xyzw
        )
        assert orient_map is not None
        for cid in self._parsed.cell_ids:
            if cid not in cell_quats and cid in orient_map:
                cell_quats[cid] = _resolve_key_quat(cid)

        return pos_m, port_quats, cell_quats

    def _extract_vm(
        self, observations: Any, time_s: float, *, active_cells: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        c_cnt = len(self._parsed.cell_ids)
        vals = np.zeros(c_cnt, dtype=np.float64)
        valid = np.zeros(c_cnt, dtype=np.uint8)
        if not self._options.include_membrane_voltage or observations is None:
            return vals, valid
        vm_arr = getattr(observations, "membrane_voltage_V", None)
        obs_times = getattr(observations, "times", None)
        if vm_arr is None or obs_times is None:
            return vals, valid
        obs_t = np.asarray(obs_times, dtype=np.float64)
        if obs_t.size == 0:
            return vals, valid
        hits = np.flatnonzero(obs_t == np.float64(time_s))
        if hits.size == 0:
            return vals, valid
        row = np.asarray(vm_arr, dtype=np.float64)[int(hits[-1])]
        for ci, cid in enumerate(self._parsed.cell_ids):
            if active_cells is not None and not bool(active_cells[ci]):
                continue
            mi = self._parsed.cell_primary_membrane_idx.get(cid)
            if mi is not None and mi < row.shape[0]:
                v = float(row[mi])
                if not math.isfinite(v):
                    raise RecordingRefused(f"non-finite membrane_voltage_V for {cid!r}")
                vals[ci] = 0.0 if v == 0.0 else v
                valid[ci] = 1
        if valid.any():
            self._any_vm_valid = True
        return vals, valid

    def _extract_rotor_speeds(
        self,
        observations: Any,
        time_s: float,
        propulsion: Mapping[str, Any] | None,
        override: Mapping[str, float] | None,
        *,
        active_rotors: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        w_cnt = len(self._parsed.rotor_ids)
        vals = np.zeros(w_cnt, dtype=np.float64)
        valid = np.zeros(w_cnt, dtype=np.uint8)
        if not self._options.include_rotors or w_cnt == 0:
            return vals, valid
        r_index = {rid: i for i, rid in enumerate(self._parsed.rotor_ids)}
        act_r = np.ones(w_cnt, dtype=bool) if active_rotors is None else active_rotors

        # 1. Observations
        if observations is not None:
            rs_arr = getattr(observations, "rotor_speed_rad_s", None)
            obs_times = getattr(observations, "times", None)
            if rs_arr is not None and obs_times is not None:
                obs_t = np.asarray(obs_times, dtype=np.float64)
                hits = np.flatnonzero(obs_t == np.float64(time_s))
                if hits.size > 0:
                    row = np.asarray(rs_arr, dtype=np.float64)[int(hits[-1])]
                    if row.shape[0] == w_cnt:
                        if not bool(np.all(np.isfinite(row[act_r]))):
                            raise RecordingRefused("non-finite rotor_speed_rad_s in observations")
                        vals[:] = np.where(act_r, _norm_zero_array(np.where(act_r, row, 0.0)), 0.0)
                        valid[:] = act_r.astype(np.uint8)

        # 2. Propulsion readout (available even when observe=None)
        if propulsion is not None:
            for bp in propulsion.values():
                bp_rids = getattr(bp, "rotor_ids", ())
                bp_omega = getattr(bp, "rotor_speed_rad_s", None)
                if bp_omega is not None:
                    om = np.asarray(bp_omega, dtype=np.float64)
                    for k, rid in enumerate(bp_rids):
                        if rid in r_index and bool(act_r[r_index[rid]]):
                            v = _check_finite_real(om[k], f"propulsion.rotor_speed_rad_s[{rid!r}]")
                            vals[r_index[rid]] = v
                            valid[r_index[rid]] = 1

        # 3. Explicit caller override
        if override is not None:
            for rid, omega_val in override.items():
                if rid in r_index and bool(act_r[r_index[rid]]):
                    vals[r_index[rid]] = _check_finite_real(
                        omega_val, f"rotor_speeds_rad_s[{rid!r}]"
                    )
                    valid[r_index[rid]] = 1

        if valid.any():
            self._any_rotor_speed_valid = True
        return vals, valid

    def _extract_propulsion(
        self,
        propulsion: Mapping[str, Any] | None,
        cell_quats: Mapping[str, np.ndarray] | None,
        *,
        active_cells: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c_cnt = len(self._parsed.cell_ids)
        speed = np.zeros(c_cnt, dtype=np.float64)
        vel = np.zeros((c_cnt, 3), dtype=np.float64)
        power = np.zeros(c_cnt, dtype=np.float64)
        valid = np.zeros(c_cnt, dtype=np.uint8)
        if not self._options.include_propulsion or propulsion is None:
            return speed, vel, power, valid

        for ci, cid in enumerate(self._parsed.cell_ids):
            if active_cells is not None and not bool(active_cells[ci]):
                continue
            bp = propulsion.get(cid)
            if bp is None:
                continue
            v_vec = _check_vec3(bp.linear_velocity_m_per_s, f"propulsion[{cid!r}].linear_velocity")
            if getattr(bp, "frame", "body") == "body" and cell_quats is not None:
                q_cell = cell_quats.get(cid)
                if q_cell is None:
                    raise RecordingRefused(
                        f"missing orientation for cell {cid!r} when rotating body-frame propulsion"
                    )
                # Rotate body-frame velocity into world frame using unit quaternion xyzw
                v_world = _quat_rotate(q_cell, v_vec)
            else:
                v_world = v_vec
            v_scaled = v_world * self._scale_L
            vel[ci] = _norm_zero_array(v_scaled)
            speed[ci] = _norm_zero_scalar(float(np.linalg.norm(v_scaled)))
            p_val = getattr(bp, "total_viscous_power_pJ_s", None)
            power[ci] = (
                _check_finite_real(p_val, f"propulsion[{cid!r}].total_viscous_power_pJ_s")
                if p_val is not None
                else 0.0
            )
            valid[ci] = 1
        if valid.any():
            self._any_prop_valid = True
        return speed, vel, power, valid

    def _extract_cell_intra_and_pH(
        self, state: Any, field_readout: Any | None, *, active_cells: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        c_cnt = len(self._parsed.cell_ids)
        active_c = active_cells
        if hasattr(state, "amount_increment"):
            inc = np.asarray(state.amount_increment, dtype=np.float64)[:, :c_cnt]
            tot_amt = self._parsed.cell_initial_amount_fmol + inc
        elif hasattr(state, "amount"):
            tot_amt = np.asarray(state.amount, dtype=np.float64)[:, :c_cnt]
        else:
            tot_amt = self._parsed.cell_initial_amount_fmol.copy()
        if not bool(np.all(np.isfinite(tot_amt[:, active_c]))):
            raise RecordingRefused("non-finite intracellular cell amounts")
        vol_pL = self._parsed.cell_volumes_pL.copy()
        growth_inc = getattr(state, "growth_volume_increment_pL", None)
        vol_inc = getattr(state, "volume_increment_pL", None)
        if growth_inc is not None:
            inc_v = np.asarray(growth_inc, dtype=np.float64)[:c_cnt]
            if inc_v.shape != (c_cnt,) or not bool(np.all(np.isfinite(inc_v[active_c]))):
                raise RecordingRefused("invalid or non-finite growth_volume_increment_pL")
            vol_pL = vol_pL + np.where(active_c, inc_v, 0.0)
        elif vol_inc is not None:
            inc_v = np.asarray(vol_inc, dtype=np.float64)[:c_cnt]
            if inc_v.shape != (c_cnt,) or not bool(np.all(np.isfinite(inc_v[active_c]))):
                raise RecordingRefused("invalid or non-finite volume_increment_pL")
            vol_pL = vol_pL + np.where(active_c, inc_v, 0.0)
        if not bool(np.all(np.isfinite(vol_pL[active_c]) & (vol_pL[active_c] > 0.0))):
            raise RecordingRefused("non-finite or non-positive active cell volumes")
        safe_vol = np.where(active_c, vol_pL, 1.0)
        safe_amt = np.where(active_c[None, :], tot_amt, 0.0)
        conc_all = np.where(active_c[None, :], safe_amt / safe_vol[None, :], 0.0)
        intra = (
            _norm_zero_array(conc_all[self._intra_all_idx])
            if self._intra_all_idx
            else np.zeros((0, c_cnt), dtype=np.float64)
        )
        cell_ph: np.ndarray | None = None
        if field_readout is not None and getattr(field_readout, "live_cell_pH", None) is not None:
            arr = np.asarray(field_readout.live_cell_pH, dtype=np.float64)[:c_cnt]
            if not bool(np.all(np.isfinite(arr[active_c]))):
                raise RecordingRefused("non-finite live_cell_pH")
            cell_ph = _norm_zero_array(np.where(active_c, arr, 0.0))
        elif self._parsed.cell_closure is not None and self._parsed.cell_closure.proton_name:
            if bool(np.all(active_c)):
                _, cell_ph = self._parsed.cell_closure.solve_free(conc_all)
            elif bool(np.any(active_c)):
                _, ph_act = self._parsed.cell_closure.solve_free(conc_all[:, active_c])
                if ph_act is not None:
                    cell_ph = np.zeros(c_cnt, dtype=np.float64)
                    cell_ph[active_c] = ph_act
            else:
                cell_ph = np.zeros(c_cnt, dtype=np.float64)
        return intra, cell_ph

    def _active_rotors_from_cells(self, active_c: np.ndarray) -> np.ndarray:
        w_cnt = len(self._parsed.rotor_ids)
        act_r = np.ones(w_cnt, dtype=bool)
        for ri, rid in enumerate(self._parsed.rotor_ids):
            owner_cid = self._parsed.rotor_owner_cell.get(rid)
            if owner_cid is not None and owner_cid in self._cell_index:
                act_r[ri] = bool(active_c[self._cell_index[owner_cid]])
        return act_r

    def _append_bodies_row(
        self,
        time_s: float,
        state: Any,
        pos_m: np.ndarray,
        quats: np.ndarray | None,
        *,
        active_c: np.ndarray,
        active_ports: np.ndarray,
        has_div_mask: bool,
        cell_quats: Mapping[str, np.ndarray] | None,
        field_readout: Any | None,
        observations: Any | None,
        propulsion: Mapping[str, Any] | None,
        rotor_speeds_override: Mapping[str, float] | None,
    ) -> int:
        row_idx = len(self._bodies_times)
        self._bodies_times.append(float(time_s))
        self._bodies_cell_active.append(active_c.astype(np.uint8))
        self._bodies_port_active.append(active_ports.astype(np.uint8))
        if has_div_mask:
            self._has_division_mask = True
        self._bodies_positions.append(_norm_zero_array(pos_m * self._scale_L))
        if quats is not None:
            self._bodies_quats.append(quats.copy())
        if cell_quats is not None:
            self._bodies_cell_quats.append({k: v.copy() for k, v in cell_quats.items()})

        sampled_full = np.asarray(state.field_sampled_concentration_mM, dtype=np.float64)
        if sampled_full.ndim != 2 or sampled_full.shape != (
            len(self._parsed.grid_species_ids),
            len(self._parsed.port_ids),
        ):
            raise RecordingRefused("invalid field_sampled_concentration_mM shape")
        if not bool(np.all(np.isfinite(sampled_full[:, active_ports]))):
            raise RecordingRefused("non-finite field_sampled_concentration_mM")
        sampled_exp = np.where(active_ports[None, :], sampled_full[self._exp_grid_idx], 0.0)
        self._bodies_sampled.append(_norm_zero_array(sampled_exp))

        if self._emit_field_pH and self._parsed.exterior_closure is not None:
            p_name = self._parsed.exterior_closure.proton_name
            assert p_name is not None
            p_gidx = self._parsed.grid_species_ids.index(p_name)
            if field_readout is not None and getattr(field_readout, "sampled_pH", None) is not None:
                raw_sph = np.asarray(field_readout.sampled_pH, dtype=np.float64)
                if raw_sph.shape != (len(self._parsed.port_ids),):
                    raise RecordingRefused("invalid sampled_pH shape")
                if not bool(np.all(np.isfinite(raw_sph[active_ports]))):
                    raise RecordingRefused("non-finite sampled_pH")
                sph = np.where(active_ports, raw_sph, 0.0)
            else:
                h_free = sampled_full[p_gidx]
                if not bool(np.all(h_free[active_ports] > 0.0)):
                    raise RecordingRefused("non-positive sampled free proton concentration")
                safe_h = np.where(active_ports, h_free, _PH_REFERENCE_MM)
                sph = np.where(active_ports, -np.log10(safe_h / _PH_REFERENCE_MM), 0.0)
                if not bool(np.all(np.isfinite(sph[active_ports]))):
                    raise RecordingRefused("non-finite sampled_pH")
            self._bodies_sampled_pH.append(_norm_zero_array(sph))

        if hasattr(state, "field_stage_volume_scale"):
            sig = np.asarray(state.field_stage_volume_scale, dtype=np.float64)
            if not bool(np.all(np.isfinite(sig[active_ports]))):
                raise RecordingRefused("non-finite field_stage_volume_scale")
            self._bodies_sigma.append(_norm_zero_array(np.where(active_ports, sig, 0.0)))
            self._has_sigma = True

        intra, cell_ph = self._extract_cell_intra_and_pH(
            state, field_readout, active_cells=active_c
        )
        if self._intra_all_idx:
            self._bodies_intra.append(intra)
        if cell_ph is not None:
            self._bodies_cell_pH.append(cell_ph)
            self._has_cell_pH = True

        vm, vm_v = self._extract_vm(observations, time_s, active_cells=active_c)
        self._bodies_vm.append(vm)
        self._bodies_vm_valid.append(vm_v)

        if self._options.include_rotors and self._parsed.rotor_ids:
            act_r = self._active_rotors_from_cells(active_c)
            ang = np.asarray(state.rotor_angle_rad, dtype=np.float64)
            if ang.shape != (len(self._parsed.rotor_ids),) or not bool(
                np.all(np.isfinite(ang[act_r]))
            ):
                raise RecordingRefused("invalid or non-finite rotor_angle_rad")
            self._bodies_rotor_angle.append(_norm_zero_array(np.where(act_r, ang, 0.0)))
            rs, rs_v = self._extract_rotor_speeds(
                observations,
                time_s,
                propulsion,
                rotor_speeds_override,
                active_rotors=act_r,
            )
            self._bodies_rotor_speed.append(rs)
            self._bodies_rotor_speed_valid.append(rs_v)

        ps, pv, pp, pvalid = self._extract_propulsion(
            propulsion, cell_quats, active_cells=active_c
        )
        self._bodies_prop_speed.append(ps)
        self._bodies_prop_vel.append(pv)
        self._bodies_prop_power.append(pp)
        self._bodies_prop_valid.append(pvalid)
        return row_idx

    def _extract_interval_boundary_flux(self, state: Any) -> np.ndarray | None:
        if not self._options.include_reservoirs_and_fluxes:
            return None
        readout = self._parsed.face_flux_readout
        if readout not in ("axis_totals", "full_faces"):
            return None
        bf = np.zeros((len(self._exported_species), 6), dtype=np.float64)
        if readout == "full_faces" and hasattr(state, "field_last_interval_face_transfer_x_fmol"):
            fx = np.asarray(state.field_last_interval_face_transfer_x_fmol, dtype=np.float64)[
                self._exp_grid_idx
            ]
            fy = np.asarray(state.field_last_interval_face_transfer_y_fmol, dtype=np.float64)[
                self._exp_grid_idx
            ]
            fz = np.asarray(state.field_last_interval_face_transfer_z_fmol, dtype=np.float64)[
                self._exp_grid_idx
            ]
            bf[:, 0] = np.sum(fx[:, :, :, 0], axis=(1, 2))
            bf[:, 1] = np.sum(fx[:, :, :, -1], axis=(1, 2))
            bf[:, 2] = np.sum(fy[:, :, 0, :], axis=(1, 2))
            bf[:, 3] = np.sum(fy[:, :, -1, :], axis=(1, 2))
            bf[:, 4] = np.sum(fz[:, 0, :, :], axis=(1, 2))
            bf[:, 5] = np.sum(fz[:, -1, :, :], axis=(1, 2))
        elif readout == "axis_totals" and hasattr(
            state, "field_last_interval_plane_transfer_x_fmol"
        ):
            px = np.asarray(state.field_last_interval_plane_transfer_x_fmol, dtype=np.float64)[
                self._exp_grid_idx
            ]
            py = np.asarray(state.field_last_interval_plane_transfer_y_fmol, dtype=np.float64)[
                self._exp_grid_idx
            ]
            pz = np.asarray(state.field_last_interval_plane_transfer_z_fmol, dtype=np.float64)[
                self._exp_grid_idx
            ]
            bf[:, 0] = px[:, 0]
            bf[:, 1] = px[:, -1]
            bf[:, 2] = py[:, 0]
            bf[:, 3] = py[:, -1]
            bf[:, 4] = pz[:, 0]
            bf[:, 5] = pz[:, -1]
        else:
            return None
        if not bool(np.all(np.isfinite(bf))):
            raise RecordingRefused("non-finite Phase 2c boundary face transfers")
        return bf

    def _grid_total_amount_fmol(self, state: Any) -> np.ndarray:
        """Reconstruct total voxel inventories ``[S_g, Nz, Ny, Nx]`` (fmol) for display
        concentration grids and Phase 1 slot-debit weight reconstruction in both ``total`` and
        ``increment`` storage modes. Directly recorded debits and uptakes are never derived by
        subtracting these reconstructed display totals."""
        expected_shape = (len(self._parsed.grid_species_ids), *self._parsed.grid_cells_zyx)
        if self._parsed.storage_mode == "increment":
            if not hasattr(state, "field_amount_increment_fmol"):
                raise RecordingRefused(
                    "state is missing field_amount_increment_fmol for grid.storage_mode='increment'"
                )
            inc = np.asarray(state.field_amount_increment_fmol, dtype=np.float64)
            if inc.shape != expected_shape:
                raise RecordingRefused(
                    f"field_amount_increment_fmol shape {inc.shape} != expected {expected_shape}"
                )
            if not bool(np.all(np.isfinite(inc))):
                raise RecordingRefused(
                    "field_amount_increment_fmol contains non-finite voxel increments"
                )
            base = self._parsed.grid_baseline_amount_fmol
            assert base is not None
            base_4d = base[:, None, None, None]
            if self._grid_pos_rows and not bool(
                np.all(inc[list(self._grid_pos_rows)] > -base_4d[list(self._grid_pos_rows)])
            ):
                raise RecordingRefused(
                    "field_amount_increment_fmol violates positivity (d <= -baseline) on "
                    "positive-stock species"
                )
            if self._grid_nonneg_rows and not bool(
                np.all(inc[list(self._grid_nonneg_rows)] >= -base_4d[list(self._grid_nonneg_rows)])
            ):
                raise RecordingRefused(
                    "field_amount_increment_fmol violates non-negativity (d < -baseline) on "
                    "buffered binder species"
                )
            grid_amt = base_4d + inc
            label = "reconstructed field_amount_fmol"
        else:
            if not hasattr(state, "field_amount_fmol"):
                raise RecordingRefused(
                    "state is missing field_amount_fmol for grid.storage_mode='total'"
                )
            grid_amt = np.asarray(state.field_amount_fmol, dtype=np.float64)
            if grid_amt.shape != expected_shape:
                raise RecordingRefused(
                    f"field_amount_fmol shape {grid_amt.shape} != expected {expected_shape}"
                )
            label = "field_amount_fmol"
        if not bool(np.all(np.isfinite(grid_amt))):
            raise RecordingRefused(f"{label} contains non-finite voxel inventories")
        if self._grid_pos_rows and not bool(np.all(grid_amt[list(self._grid_pos_rows)] > 0.0)):
            raise RecordingRefused(
                f"{label} contains non-positive voxel inventories on positive-stock species"
            )
        if self._grid_nonneg_rows and not bool(
            np.all(grid_amt[list(self._grid_nonneg_rows)] >= 0.0)
        ):
            raise RecordingRefused(
                f"{label} contains negative voxel inventories on buffered binder species"
            )
        return grid_amt

    def _append_field_slice(self, time_s: float, state: Any, *, is_initial: bool) -> np.ndarray:
        # Proactive projected play-level 4 GiB cap guard BEFORE writing a single byte!
        next_proj = self._projected_fields_bytes + self._field_bytes_per_row
        if next_proj > self._effective_fields_budget:
            raise RecordingRefused(
                f"projected play-level field bytes ({next_proj:,}) exceeds budget "
                f"({self._effective_fields_budget:,}; C.FIELDS_LIMIT={C.FIELDS_LIMIT:,})"
            )

        grid_amt = self._grid_total_amount_fmol(state)
        c_tot = grid_amt / self._parsed.voxel_volume_pL  # [S_g, Nz, Ny, Nx] in mM
        if not bool(np.all(np.isfinite(c_tot))):
            raise RecordingRefused("voxel total concentrations are non-finite")
        if self._grid_pos_rows and not bool(np.all(c_tot[list(self._grid_pos_rows)] > 0.0)):
            raise RecordingRefused(
                "voxel total concentrations are non-positive on positive-stock species"
            )
        if self._grid_nonneg_rows and not bool(
            np.all(c_tot[list(self._grid_nonneg_rows)] >= 0.0)
        ):
            raise RecordingRefused(
                "voxel total concentrations are negative on buffered binder species"
            )

        if self._options.field_layout == "per_species":
            for sp, gidx in zip(self._exported_species, self._exp_grid_idx, strict=True):
                fid = f"field-conc-{self._species_ids.get(sp)}"
                self._arrays.append_row(self._field_array_ids[fid], c_tot[gidx], time_s)
        else:
            stacked = np.moveaxis(c_tot[self._exp_grid_idx], 0, -1)  # [Nz, Ny, Nx, S_exp]
            self._arrays.append_row(self._field_array_ids["field-conc"], stacked, time_s)

        if self._parsed.exterior_closure is not None and (
            self._derived_free_species or self._emit_field_pH
        ):
            free_map, ph_grid = self._parsed.exterior_closure.solve_free(c_tot)
            for sp in self._derived_free_species:
                fid = f"field-free-{self._species_ids.get(sp)}"
                self._arrays.append_row(self._field_array_ids[fid], free_map[sp], time_s)
            if self._emit_field_pH:
                assert ph_grid is not None
                self._arrays.append_row(self._field_array_ids["field-pH"], ph_grid, time_s)

        self._projected_fields_bytes = next_proj
        self._field_times.append(float(time_s))

        # Phase 2c reservoirs
        if self._options.include_reservoirs_and_fluxes and self._parsed.reservoir_faces:
            if hasattr(state, "field_reservoir_amount_fmol") and hasattr(
                state, "field_reservoir_amount_increment_fmol"
            ):
                r_amt = np.asarray(state.field_reservoir_amount_fmol, dtype=np.float64)[
                    self._exp_grid_idx
                ]
                r_inc = np.asarray(state.field_reservoir_amount_increment_fmol, dtype=np.float64)[
                    self._exp_grid_idx
                ]
                if not (bool(np.all(np.isfinite(r_amt))) and bool(np.all(np.isfinite(r_inc)))):
                    raise RecordingRefused("non-finite Phase 2c reservoir state")
                r_conc = r_amt / self._parsed.reservoir_volumes_pL[None, :]
                self._res_amounts.append(_norm_zero_array(r_amt))
                self._res_concs.append(_norm_zero_array(r_conc))
                self._res_deltas.append(_norm_zero_array(r_inc))
                self._has_res_data = True

        # Phase 2c box boundary face transfers (accumulated across field_stride_intervals)
        if self._options.include_reservoirs_and_fluxes and self._parsed.face_flux_readout in (
            "axis_totals",
            "full_faces",
        ):
            if is_initial:
                if (
                    hasattr(state, "field_last_interval_face_transfer_x_fmol")
                    or hasattr(state, "field_last_interval_plane_transfer_x_fmol")
                ):
                    self._has_bflux = True
                bf = np.zeros((len(self._exported_species), 6), dtype=np.float64)
            else:
                if self._bflux_stride_accum is not None:
                    bf = self._bflux_stride_accum
                    self._bflux_stride_accum = None
                else:
                    bf = np.zeros((len(self._exported_species), 6), dtype=np.float64)
            self._bflux_rows.append(_norm_zero_array(bf))
            self._bflux_valid.append(0 if is_initial else 1)
        return grid_amt

    def _validate_voxel_indices(self, idx: np.ndarray) -> np.ndarray:
        n_vox = math.prod(self._parsed.grid_shape_xyz)
        arr = np.asarray(idx)
        if arr.ndim != 2 or arr.shape[0] != len(self._parsed.port_ids) or arr.shape[1] < 1:
            raise RecordingRefused(f"invalid field_anchored_voxels shape {arr.shape}")
        if arr.dtype.kind not in ("i", "u"):
            raise RecordingRefused(f"field_anchored_voxels must be integer, got {arr.dtype}")
        if bool(np.any(arr < 0)) or bool(np.any(arr >= n_vox)):
            raise RecordingRefused(
                f"field_anchored_voxels contains out-of-bounds index outside [0, {n_vox})"
            )
        return arr.astype(np.uint32)

    def _append_exchange_initial(self, time_s: float, state: Any) -> None:
        if not self._options.include_exchange:
            return
        cells_u32 = self._validate_voxel_indices(state.field_anchored_voxels)
        p_cnt, k_st = cells_u32.shape
        amt_zero = np.zeros((len(self._exported_species), p_cnt, k_st), dtype=np.float64)
        self._exchange_times.append(float(time_s))
        self._exchange_cells.append(cells_u32)
        self._exchange_amounts.append(amt_zero)
        self._exchange_valid.append(np.zeros(p_cnt, dtype=np.uint8))

    def _ingest_exchange_interval(self, time_s: float, state: Any) -> None:
        self._last_exch_boundary_time = float(time_s)
        if not self._options.include_exchange:
            return
        cells_u32 = self._validate_voxel_indices(state.field_anchored_voxels)
        if hasattr(state, "field_last_interval_slot_debit_fmol"):
            slot_debit_full = np.asarray(
                state.field_last_interval_slot_debit_fmol, dtype=np.float64
            )
        else:
            if self._prev_interval_grid is None:
                raise RecordingRefused(
                    "Phase 1 slot-debit reconstruction requires previous interval grid inventory"
                )
            slot_debit_full = _reconstruct_phase1_slot_debit(
                self._prev_interval_grid,
                state.field_anchored_voxels,
                state.field_anchored_weights,
                state.field_stage_in_amount_fmol,
                state.field_last_interval_uptake_fmol,
                volume_ratios=self._parsed.port_volumes_pL / self._parsed.voxel_volume_pL,
            )
            if cells_u32.shape[1] > 1:
                self._exchange_is_reconstructed = True
        if not bool(np.all(np.isfinite(slot_debit_full))):
            raise RecordingRefused("non-finite field exchange slot debits")
        slot_debit = _norm_zero_array(slot_debit_full[self._exp_grid_idx])  # [S_exp, P, K]
        p_cnt = len(self._parsed.port_ids)

        if self._options.exchange_stride_intervals == 1:
            self._exchange_times.append(float(time_s))
            self._exchange_cells.append(cells_u32)
            self._exchange_amounts.append(slot_debit)
            self._exchange_valid.append(np.ones(p_cnt, dtype=np.uint8))
            return

        # Stride > 1: accumulate per-(port, voxel_id) debits exactly over M intervals
        if not self._exch_stride_accum:
            self._exch_stride_accum = [{} for _ in range(p_cnt)]
        for pi in range(p_cnt):
            acc = self._exch_stride_accum[pi]
            for ki in range(cells_u32.shape[1]):
                vox = int(cells_u32[pi, ki])
                dvec = slot_debit[:, pi, ki]
                if vox in acc:
                    acc[vox] = acc[vox] + dvec
                else:
                    acc[vox] = dvec.copy()
        self._exch_stride_count += 1
        if self._exch_stride_count >= self._options.exchange_stride_intervals:
            self._flush_exchange_stride(time_s)

    def _flush_exchange_stride(self, time_s: float) -> None:
        if not self._exch_stride_accum:
            return
        p_cnt = len(self._parsed.port_ids)
        s_cnt = len(self._exported_species)
        max_k = max(1, *(len(acc) for acc in self._exch_stride_accum))
        cells_u32 = np.zeros((p_cnt, max_k), dtype=np.uint32)
        amounts = np.zeros((s_cnt, p_cnt, max_k), dtype=np.float64)
        for pi, acc in enumerate(self._exch_stride_accum):
            for ki, vox in enumerate(sorted(acc)):
                cells_u32[pi, ki] = np.uint32(vox)
                amounts[:, pi, ki] = _norm_zero_array(acc[vox])
        self._exchange_times.append(float(time_s))
        self._exchange_cells.append(cells_u32)
        self._exchange_amounts.append(amounts)
        self._exchange_valid.append(np.ones(p_cnt, dtype=np.uint8))
        self._exch_stride_accum = []
        self._exch_stride_count = 0

    def _check_step_cadence(self, step_count: int, elapsed_s: float = 0.0) -> bool:
        """Enforce exact exchange-boundary cadence (fail-closed on skipped boundaries).

        Returns True iff ``step_count`` lands on the exact next exchange-interval boundary
        with ``field_substep_elapsed_s == 0.0``.
        """
        if not math.isfinite(elapsed_s) or elapsed_s < 0.0:
            raise RecordingRefused(
                f"invalid field_substep_elapsed_s: expected finite non-negative float, "
                f"got {elapsed_s!r}"
            )
        delta = step_count - self._last_field_step
        if delta < 0:
            raise RecordingRefused(
                f"non-monotonic field_step_count: got {step_count} < last exchange boundary "
                f"{self._last_field_step}"
            )
        if delta > self._parsed.k_exch or (delta == self._parsed.k_exch and elapsed_s > 0.0):
            raise RecordingRefused(
                f"skipped exchange-interval boundary: field_step_count jumped from "
                f"{self._last_field_step} to {step_count} (delta={delta}, "
                f"field_substep_elapsed_s={elapsed_s!r} s, k_exch={self._parsed.k_exch}); "
                f"record every exchange boundary so field and exchange streams remain conserved"
            )
        return delta == self._parsed.k_exch and elapsed_s == 0.0

    def _ingest_exchange_boundary(self, time_s: float, state: Any, step_count: int) -> None:
        """Ingest one exact exchange-interval boundary into field, boundary-flux, and exchange."""
        self._interval_index += 1
        bf_step = self._extract_interval_boundary_flux(state)
        if bf_step is not None:
            self._has_bflux = True
            if self._bflux_stride_accum is None:
                self._bflux_stride_accum = bf_step.copy()
            else:
                self._bflux_stride_accum = self._bflux_stride_accum + bf_step
        grid_amt: np.ndarray | None = None
        if self._interval_index % self._options.field_stride_intervals == 0:
            grid_amt = self._append_field_slice(time_s, state, is_initial=False)
        self._ingest_exchange_interval(time_s, state)
        if grid_amt is None:
            grid_amt = self._grid_total_amount_fmol(state)
        self._prev_interval_grid = grid_amt.copy()
        self._last_field_step = step_count
        self._last_exch_boundary_time = float(time_s)

    def _record_control_point(
        self,
        time_s: float,
        dir_map: Mapping[str, int],
        trq_map: Mapping[str, float],
        lck_map: Mapping[str, int],
    ) -> None:
        if not self._options.include_rotors or not self._parsed.rotor_ids:
            return
        dirs = np.array(
            [0 if int(dir_map.get(rid, 1)) < 0 else 1 for rid in self._parsed.rotor_ids],
            dtype=np.uint8,
        )
        trqs = np.array(
            [
                _check_finite_real(trq_map.get(rid, 0.0), "rotor torque")
                for rid in self._parsed.rotor_ids
            ],
            dtype=np.float64,
        )
        lcks = np.array(
            [1 if int(lck_map.get(rid, 0)) else 0 for rid in self._parsed.rotor_ids],
            dtype=np.uint8,
        )
        if np.any(trqs != 0.0):
            self._any_nonzero_torque = True
        if np.any(lcks != 0):
            self._any_locked = True
        if self._control_times and self._control_times[-1] == float(time_s):
            self._control_dirs[-1] = dirs
            self._control_torques[-1] = trqs
            self._control_locked[-1] = lcks
        else:
            self._control_times.append(float(time_s))
            self._control_dirs.append(dirs)
            self._control_torques.append(trqs)
            self._control_locked.append(lcks)
        self._last_dir_map = {
            rid: (-1 if int(dirs[i]) == 0 else 1) for i, rid in enumerate(self._parsed.rotor_ids)
        }
        self._last_trq_map = {rid: float(trqs[i]) for i, rid in enumerate(self._parsed.rotor_ids)}
        self._last_lck_map = {rid: int(lcks[i]) for i, rid in enumerate(self._parsed.rotor_ids)}

    # ------------------------------------------------------------ public ingestion methods

    def record_initial(
        self,
        time_s: float,
        state: Any,
        *,
        context: LiveStepContext | None = None,
        field_readout: Any | None = None,
        observations: Any | None = None,
        controls: Any | None = None,
    ) -> None:
        if self._initialized:
            raise RecordingRefused("record_initial() has already been called")
        t0 = _check_finite_real(time_s, "record_initial.time_s")
        init_step = (
            int(np.asarray(state.field_step_count).reshape(-1)[0])
            if hasattr(state, "field_step_count")
            else 0
        )
        init_elapsed = (
            float(np.asarray(state.field_substep_elapsed_s).reshape(-1)[0])
            if hasattr(state, "field_substep_elapsed_s")
            else 0.0
        )
        if (
            init_step < 0
            or init_step % self._parsed.k_exch != 0
            or not math.isfinite(init_elapsed)
            or init_elapsed != 0.0
        ):
            raise RecordingRefused(
                f"record_initial() requires an exchange-interval boundary "
                f"(field_step_count={init_step}, field_substep_elapsed_s={init_elapsed!r} s, "
                f"k_exch={self._parsed.k_exch})"
            )
        active_c, active_ports, has_div_mask = self._extract_active_masks(state)
        if context is not None and context.division_events is not None:
            self._ingest_division_events(context.division_events)
        pos_m, quats, cell_quats = self._extract_positions_and_orientations(
            context, self._last_positions_m, is_initial=True, active_cells=active_c
        )
        self._last_positions_m = pos_m.copy()
        prop = None if context is None else context.propulsion
        rs_ovr = None if context is None else context.rotor_speeds_rad_s
        self._append_bodies_row(
            t0,
            state,
            pos_m,
            quats,
            active_c=active_c,
            active_ports=active_ports,
            has_div_mask=has_div_mask,
            cell_quats=cell_quats,
            field_readout=field_readout,
            observations=observations,
            propulsion=prop,
            rotor_speeds_override=rs_ovr,
        )
        grid_amt = self._append_field_slice(t0, state, is_initial=True)
        self._append_exchange_initial(t0, state)
        self._prev_interval_grid = grid_amt.copy()
        self._last_field_step = init_step
        self._last_exch_boundary_time = t0
        if controls is not None:
            self._record_control_point(
                t0,
                getattr(controls, "directions", self._last_dir_map),
                getattr(controls, "torque", self._last_trq_map),
                getattr(controls, "locked", self._last_lck_map),
            )
            c_drag = getattr(controls, "drag", None)
            if isinstance(c_drag, Mapping):
                self._last_drag_map = {str(k): float(v) for k, v in c_drag.items()}
            c_coup = getattr(controls, "coupling_resistance", None)
            if isinstance(c_coup, Mapping):
                self._last_coupling_map = {
                    str(k): tuple(tuple(float(x) for x in row) for row in mat)
                    for k, mat in c_coup.items()
                }
        else:
            self._record_control_point(
                t0, self._last_dir_map, self._last_trq_map, self._last_lck_map
            )
        self._initialized = True

    def _register_boundary_and_control_events(
        self,
        row_idx: int,
        time_s: float,
        *,
        port_snapshot: Any | None,
        control_snapshot: Any | None,
        right_quats: np.ndarray | None,
        right_cell_quats: Mapping[str, np.ndarray] | None,
        propulsion: Mapping[str, Any] | None,
        rotor_speeds_override: Mapping[str, float] | None,
        from_same_step_context: bool,
    ) -> None:
        overrides = self._cut_overrides.setdefault(row_idx, {})
        mode = self._options.namespace_mode
        pose_track_key = "cell-pose" if self._has_orientations else "cell-position"

        if port_snapshot is not None:
            pos_map = getattr(port_snapshot, "positions_m", {}) or {}
            wraps = getattr(port_snapshot, "wrap_increments", {}) or {}
            refls = getattr(port_snapshot, "reflection_increments", {}) or {}
            clamps = getattr(port_snapshot, "clamped_axes", {}) or {}

            new_pos_m = self._last_positions_m.copy()
            for pi, pid in enumerate(self._parsed.port_ids):
                if pid in pos_map:
                    new_pos_m[pi] = _check_vec3(pos_map[pid], f"port_snapshot.positions_m[{pid!r}]")
            pos_scaled = _norm_zero_array(new_pos_m * self._scale_L)
            pos_changed = not bool(np.array_equal(pos_scaled, self._bodies_positions[row_idx]))

            any_wrap = False
            any_refl = False
            for pi, pid in enumerate(self._parsed.port_ids):
                ent_id = self._port_entity_ids[pi]
                w_inc = tuple(int(c) for c in wraps.get(pid, (0, 0, 0)))
                r_inc = tuple(int(c) for c in refls.get(pid, (0, 0, 0)))
                c_ax = tuple(bool(c) for c in clamps.get(pid, (False, False, False)))
                if any(c != 0 for c in w_inc):
                    any_wrap = True
                    self._event_counter += 1
                    self._pending_events.append(
                        _PendingEvent(
                            event_id=f"wrap-{self._event_counter}",
                            kind=_resolve_event_kind("periodic_wrap", mode),
                            label=f"Periodic wrap of {pid}",
                            time_s=time_s,
                            entity_ids=[ent_id],
                            origin={
                                "kind": "simulated",
                                "provider_ref": _CFE_LAW_ID,
                                "says": (
                                    "Periodic domain boundary crossing recorded by "
                                    "host boundary mapping."
                                ),
                            },
                            state_change={
                                "port_id": pid,
                                "wrap_increments": list(w_inc),
                            },
                            breaks_tracks=[pose_track_key],
                            continuous_tracks=[],
                            source_resolution_s=self._parsed.dt or None,
                        )
                    )
                if any(c != 0 for c in r_inc):
                    any_refl = True
                    self._event_counter += 1
                    self._pending_events.append(
                        _PendingEvent(
                            event_id=f"reflect-{self._event_counter}",
                            kind=_resolve_event_kind("wall_reflection", mode),
                            label=f"Wall reflection of {pid}",
                            time_s=time_s,
                            entity_ids=[ent_id],
                            origin={
                                "kind": "simulated",
                                "provider_ref": _CFE_LAW_ID,
                                "says": (
                                    "Reflecting box boundary contact recorded by "
                                    "host boundary mapping."
                                ),
                            },
                            state_change={
                                "port_id": pid,
                                "reflection_increments": list(r_inc),
                                "clamped_axes": list(c_ax),
                            },
                            breaks_tracks=[pose_track_key],
                            continuous_tracks=[],
                            source_resolution_s=self._parsed.dt or None,
                        )
                    )
            if any_wrap or any_refl or pos_changed:
                self._bodies_cuts.add(row_idx)
                mask_left = from_same_step_context or (not pos_changed and any_wrap)
                overrides["position"] = (pos_scaled, None, mask_left)
                if self._has_orientations:
                    rq = (
                        right_quats.copy()
                        if right_quats is not None
                        else self._bodies_quats[row_idx].copy()
                    )
                    overrides["orientation"] = (rq, None, mask_left)
                if not any_wrap and not any_refl and pos_changed:
                    moved_ports = [
                        (pi, pid)
                        for pi, pid in enumerate(self._parsed.port_ids)
                        if not bool(
                            np.array_equal(pos_scaled[pi], self._bodies_positions[row_idx][pi])
                        )
                    ]
                    self._event_counter += 1
                    self._pending_events.append(
                        _PendingEvent(
                            event_id=f"port-update-{self._event_counter}",
                            kind=_resolve_event_kind("port_update", mode),
                            label="Port position update",
                            time_s=time_s,
                            entity_ids=[self._port_entity_ids[pi] for pi, _ in moved_ports],
                            origin={
                                "kind": "prescribed",
                                "provider_ref": "experiment.continuum_field_trajectories",
                                "says": (
                                    "Discrete port position update staged on the "
                                    "continuum domain."
                                ),
                            },
                            state_change={
                                "port_ids": [pid for _, pid in moved_ports],
                            },
                            breaks_tracks=[pose_track_key],
                            continuous_tracks=[],
                            source_resolution_s=self._parsed.dt or None,
                        )
                    )
                self._last_positions_m = new_pos_m.copy()

        if control_snapshot is not None and self._options.include_rotors and self._parsed.rotor_ids:
            raw_dirs = getattr(control_snapshot, "directions", None)
            raw_trqs = getattr(control_snapshot, "torque", None)
            raw_lcks = getattr(control_snapshot, "locked", None)
            new_dirs = dict(raw_dirs) if raw_dirs is not None else dict(self._last_dir_map)
            new_trqs = dict(raw_trqs) if raw_trqs is not None else dict(self._last_trq_map)
            new_lcks = dict(raw_lcks) if raw_lcks is not None else dict(self._last_lck_map)
            changed_rids: list[str] = []
            changes: dict[str, Any] = {}
            for rid in self._parsed.rotor_ids:
                old_d, new_d = int(self._last_dir_map.get(rid, 1)), int(new_dirs.get(rid, 1))
                old_t = float(self._last_trq_map.get(rid, 0.0))
                new_t = float(new_trqs.get(rid, 0.0))
                old_l, new_l = int(self._last_lck_map.get(rid, 0)), int(new_lcks.get(rid, 0))
                if old_d != new_d or old_t != new_t or old_l != new_l:
                    changed_rids.append(rid)
                    item: dict[str, Any] = {}
                    if old_d != new_d:
                        item["direction"] = {"from": old_d, "to": new_d}
                    if old_t != new_t:
                        item["torque_pN_nm"] = {"from": old_t, "to": new_t}
                    if old_l != new_l:
                        item["locked"] = {"from": bool(old_l), "to": bool(new_l)}
                    changes[rid] = item

            # Also track real drag / coupling_resistance load changes without emitting no-op events
            raw_drag = getattr(control_snapshot, "drag", None)
            new_drag = (
                {str(k): float(v) for k, v in raw_drag.items()}
                if isinstance(raw_drag, Mapping)
                else None
            )
            raw_coup = getattr(control_snapshot, "coupling_resistance", None)
            new_coup = (
                {
                    str(k): tuple(tuple(float(x) for x in row) for row in mat)
                    for k, mat in raw_coup.items()
                }
                if isinstance(raw_coup, Mapping)
                else None
            )
            drag_changed = (
                new_drag is not None
                and self._last_drag_map is not None
                and new_drag != self._last_drag_map
            )
            coup_changed = (
                new_coup is not None
                and self._last_coupling_map is not None
                and new_coup != self._last_coupling_map
            )
            if new_drag is not None:
                self._last_drag_map = new_drag
            if new_coup is not None:
                self._last_coupling_map = new_coup
            if not changed_rids and (drag_changed or coup_changed):
                changed_rids = list(self._parsed.rotor_ids)
                changes["load_update"] = True
            elif (
                not changed_rids
                and new_drag is None
                and new_coup is None
                and getattr(control_snapshot, "is_control_change", False)
            ):
                changed_rids = list(self._parsed.rotor_ids)
                changes["load_update"] = True

            if changed_rids:
                self._record_control_point(time_s, new_dirs, new_trqs, new_lcks)
                self._bodies_cuts.add(row_idx)
                row_active_c = self._bodies_cell_active[row_idx] > 0
                row_active_r = self._active_rotors_from_cells(row_active_c)
                # Right-limit rotor speed and propulsion after control switch
                if propulsion is not None or rotor_speeds_override is not None:
                    rs_r, rs_rv = self._extract_rotor_speeds(
                        None,
                        time_s,
                        propulsion,
                        rotor_speeds_override,
                        active_rotors=row_active_r,
                    )
                    overrides["rotor-speed"] = (rs_r, rs_rv, from_same_step_context)
                elif from_same_step_context:
                    # Preserve already-ingested right-limit observation in
                    # _bodies_rotor_speed[row_idx] while masking the left limit at the cut.
                    overrides["rotor-speed"] = (None, None, True)
                else:
                    w_cnt = len(self._parsed.rotor_ids)
                    overrides["rotor-speed"] = (
                        np.zeros(w_cnt, dtype=np.float64),
                        np.zeros(w_cnt, dtype=np.uint8),
                        False,
                    )
                if propulsion is not None:
                    q_use = (
                        right_cell_quats
                        if right_cell_quats is not None
                        else (self._bodies_cell_quats[row_idx] if self._has_orientations else None)
                    )
                    ps, pv, pp, pvalid = self._extract_propulsion(
                        propulsion, q_use, active_cells=row_active_c
                    )
                    overrides["prop-speed"] = (ps, pvalid, from_same_step_context)
                    overrides["prop-vel"] = (pv, pvalid, from_same_step_context)
                    overrides["prop-power"] = (pp, pvalid, from_same_step_context)
                elif self._any_prop_valid:
                    if from_same_step_context:
                        overrides["prop-speed"] = (None, None, True)
                        overrides["prop-vel"] = (None, None, True)
                        overrides["prop-power"] = (None, None, True)
                    else:
                        c_cnt = len(self._parsed.cell_ids)
                        z_v = np.zeros(c_cnt, dtype=np.uint8)
                        overrides["prop-speed"] = (
                            np.zeros(c_cnt, dtype=np.float64),
                            z_v,
                            False,
                        )
                        overrides["prop-vel"] = (
                            np.zeros((c_cnt, 3), dtype=np.float64),
                            z_v,
                            False,
                        )
                        overrides["prop-power"] = (
                            np.zeros(c_cnt, dtype=np.float64),
                            z_v,
                            False,
                        )

                self._event_counter += 1
                self._pending_events.append(
                    _PendingEvent(
                        event_id=f"control-set-{self._event_counter}",
                        kind=_resolve_event_kind("control_set", mode),
                        label=f"Rotor control update ({', '.join(changed_rids)})",
                        time_s=time_s,
                        entity_ids=[self._entity_ids.get(rid) for rid in changed_rids],
                        origin={
                            "kind": "prescribed",
                            "provider_ref": "experiment.rotor_controls",
                            "says": "Live rotor control update staged on the session.",
                        },
                        state_change=changes,
                        breaks_tracks=[
                            "rotor-speed",
                            "rotor-direction",
                            "body-speed",
                            "body-velocity",
                            "body-viscous-power",
                        ],
                        continuous_tracks=[
                            f"{self._entity_ids.get(rid)}-angle" for rid in changed_rids
                        ],
                        source_resolution_s=self._parsed.dt or None,
                    )
                )

    def record_live_segment(
        self, segment: Any, *, context: LiveStepContext | None = None
    ) -> None:
        if not self._initialized:
            raise RecordingRefused("call record_initial() before record_live_segment()")
        end_time = _check_finite_real(segment.end_time, "segment.end_time")
        if end_time <= self._bodies_times[-1]:
            raise RecordingRefused(
                f"segment.end_time ({end_time!r}) must strictly exceed last recorded time "
                f"({self._bodies_times[-1]!r})"
            )
        state = segment.checkpoint.state
        step_count = (
            int(np.asarray(state.field_step_count).reshape(-1)[0])
            if hasattr(state, "field_step_count")
            else int(segment.end_step)
        )
        elapsed_s = (
            float(np.asarray(state.field_substep_elapsed_s).reshape(-1)[0])
            if hasattr(state, "field_substep_elapsed_s")
            else 0.0
        )
        is_exch_boundary = self._check_step_cadence(step_count, elapsed_s)

        active_c, active_ports, has_div_mask = self._extract_active_masks(state)
        self._ingest_division_events(getattr(segment, "divisions", None))
        if context is not None and context.division_events is not None:
            self._ingest_division_events(context.division_events)

        # Resolve fallback positions from segment.port_positions or last recorded
        fallback_pos = self._last_positions_m.copy()
        seg_ports = getattr(segment, "port_positions", None)
        if seg_ports is not None and getattr(seg_ports, "positions_m", None):
            for pi, pid in enumerate(self._parsed.port_ids):
                if pid in seg_ports.positions_m:
                    fallback_pos[pi] = _check_vec3(
                        seg_ports.positions_m[pid], f"segment.port_positions[{pid!r}]"
                    )
        pos_m, quats, cell_quats = self._extract_positions_and_orientations(
            context, fallback_pos, is_initial=False, active_cells=active_c
        )
        self._last_positions_m = pos_m.copy()

        prop = (
            context.propulsion
            if (context is not None and context.propulsion is not None)
            else getattr(segment, "propulsion", None)
        )
        rs_ovr = None if context is None else context.rotor_speeds_rad_s
        row_idx = self._append_bodies_row(
            end_time,
            state,
            pos_m,
            quats,
            active_c=active_c,
            active_ports=active_ports,
            has_div_mask=has_div_mask,
            cell_quats=cell_quats,
            field_readout=getattr(segment, "field_readout", None),
            observations=getattr(segment, "observations", None),
            propulsion=prop,
            rotor_speeds_override=rs_ovr,
        )

        # If caller supplied boundary_event or control_event inside context, handle cut now
        if context is not None and (
            context.boundary_event is not None or context.control_event is not None
        ):
            self._register_boundary_and_control_events(
                row_idx,
                end_time,
                port_snapshot=context.boundary_event,
                control_snapshot=context.control_event,
                right_quats=quats,
                right_cell_quats=cell_quats,
                propulsion=prop,
                rotor_speeds_override=rs_ovr,
                from_same_step_context=True,
            )

        # Rule 5: record field & exchange STRICTLY at exact exchange-interval boundaries!
        if is_exch_boundary:
            self._ingest_exchange_boundary(end_time, state, step_count)

    def record_live_control_event(
        self,
        time_s: float,
        *,
        control_snapshot: Any | None = None,
        port_snapshot: Any | None = None,
        cell_orientations_so3: Mapping[str, np.ndarray] | None = None,
        cell_quaternions_xyzw: Mapping[str, Sequence[float]] | None = None,
        propulsion: Mapping[str, Any] | None = None,
        rotor_speeds_rad_s: Mapping[str, float] | None = None,
    ) -> None:
        if not self._initialized:
            raise RecordingRefused("call record_initial() before record_live_control_event()")
        t_ev = _check_finite_real(time_s, "record_live_control_event.time_s")
        if t_ev != self._bodies_times[-1]:
            raise RecordingRefused(
                f"record_live_control_event(time_s={t_ev!r}) must match the latest recorded "
                f"timestamp ({self._bodies_times[-1]!r})"
            )
        row_idx = len(self._bodies_times) - 1
        right_quats: np.ndarray | None = None
        right_cell_quats: dict[str, np.ndarray] | None = None
        if cell_orientations_so3 is not None or cell_quaternions_xyzw is not None:
            ctx = LiveStepContext(
                cell_orientations_so3=cell_orientations_so3,
                cell_quaternions_xyzw=cell_quaternions_xyzw,
            )
            _, right_quats, right_cell_quats = self._extract_positions_and_orientations(
                ctx,
                self._last_positions_m,
                is_initial=False,
                active_cells=(self._bodies_cell_active[row_idx] > 0),
            )
        self._register_boundary_and_control_events(
            row_idx,
            t_ev,
            port_snapshot=port_snapshot,
            control_snapshot=control_snapshot,
            right_quats=right_quats,
            right_cell_quats=right_cell_quats,
            propulsion=propulsion,
            rotor_speeds_override=rotor_speeds_rad_s,
            from_same_step_context=False,
        )

    def record_window(
        self, window: Any, *, contexts: Mapping[float, LiveStepContext] | None = None
    ) -> None:
        times = np.asarray(window.times, dtype=np.float64)
        if times.ndim != 1 or times.size < 1 or not bool(np.all(np.isfinite(times))):
            raise RecordingRefused("window.times must be 1D finite float64")
        history = getattr(window, "history", None)
        if history is None:
            raise RecordingRefused(
                "window.history is None; iterate windows with full host history enabled"
            )
        observations = getattr(window, "observations", None)
        start_step = int(getattr(window, "start_step", 0))
        fields_names = getattr(history, "_fields", None)
        if fields_names is None:
            raise RecordingRefused("window.history must be a state NamedTuple")
        state_cls = type(history)

        start_idx = 0
        if self._initialized:
            if float(times[0]) == self._bodies_times[-1]:
                start_idx = 1
            elif float(times[0]) < self._bodies_times[-1]:
                raise RecordingRefused(
                    f"window.times[0]={float(times[0])!r} precedes last recorded time "
                    f"{self._bodies_times[-1]!r}"
                )

        # Precompute offline rotor schedule changes indexed by exact timestamp
        offline_ctrl_at: dict[float, dict[str, Any]] = {}
        if self._options.include_rotors and self._parsed.rotor_controls_raw:
            for rc in self._parsed.rotor_controls_raw:
                rid = str(rc.get("rotor_id", ""))
                for key, field_name in (
                    ("direction", "direction"),
                    ("torque", "torque_pN_nm"),
                    ("lock", "locked"),
                ):
                    for pt in rc.get(key, ()) or ():
                        t_pt = float(pt["time"])
                        if t_pt > 0.0:
                            offline_ctrl_at.setdefault(t_pt, {}).setdefault(rid, {})[key] = pt[
                                field_name
                            ]

        for k in range(start_idx, len(times)):
            t_k = float(times[k])
            row_state = state_cls(*(np.asarray(getattr(history, fn))[k] for fn in fields_names))
            ctx = contexts.get(t_k) if contexts is not None else None
            prescribed_pos = _eval_prescribed_positions(
                self._parsed.trajectories_raw,
                self._parsed.port_ids,
                self._parsed.port_initial_positions_m,
                t_k,
            )
            if not self._initialized:
                if (
                    not hasattr(row_state, "field_step_count")
                    and (start_step + k < 0 or (start_step + k) % self._parsed.k_exch != 0)
                ):
                    raise RecordingRefused(
                        f"initial window step {start_step + k} is not a non-negative multiple "
                        f"of k_exch={self._parsed.k_exch}"
                    )
                self._last_positions_m = prescribed_pos
                self.record_initial(
                    t_k,
                    row_state,
                    context=ctx,
                    observations=observations,
                )
                if not hasattr(row_state, "field_step_count"):
                    self._last_field_step = start_step + k
                continue

            step_count = (
                int(np.asarray(row_state.field_step_count).reshape(-1)[0])
                if hasattr(row_state, "field_step_count")
                else start_step + k
            )
            elapsed_s = (
                float(np.asarray(row_state.field_substep_elapsed_s).reshape(-1)[0])
                if hasattr(row_state, "field_substep_elapsed_s")
                else 0.0
            )
            is_exch_boundary = self._check_step_cadence(step_count, elapsed_s)

            active_c, active_ports, has_div_mask = self._extract_active_masks(row_state)
            if ctx is not None and ctx.division_events is not None:
                self._ingest_division_events(ctx.division_events)
            pos_m, quats, cell_quats = self._extract_positions_and_orientations(
                ctx, prescribed_pos, is_initial=False, active_cells=active_c
            )
            self._last_positions_m = pos_m.copy()
            prop = None if ctx is None else ctx.propulsion
            rs_ovr = None if ctx is None else ctx.rotor_speeds_rad_s
            row_idx = self._append_bodies_row(
                t_k,
                row_state,
                pos_m,
                quats,
                active_c=active_c,
                active_ports=active_ports,
                has_div_mask=has_div_mask,
                cell_quats=cell_quats,
                field_readout=None,
                observations=observations,
                propulsion=prop,
                rotor_speeds_override=rs_ovr,
            )

            # Offline rotor control schedule change at t_k
            if t_k in offline_ctrl_at:
                new_dirs = dict(self._last_dir_map)
                new_trqs = dict(self._last_trq_map)
                new_lcks = dict(self._last_lck_map)
                for rid, updates in offline_ctrl_at[t_k].items():
                    if "direction" in updates:
                        new_dirs[rid] = int(updates["direction"])
                    if "torque" in updates:
                        new_trqs[rid] = float(updates["torque"])
                    if "lock" in updates:
                        new_lcks[rid] = int(bool(updates["lock"]))

                class _OfflineCtrlSnap:
                    directions = new_dirs
                    torque = new_trqs
                    locked = new_lcks
                    is_control_change = True

                self._register_boundary_and_control_events(
                    row_idx,
                    t_k,
                    port_snapshot=None,
                    control_snapshot=_OfflineCtrlSnap(),
                    right_quats=quats,
                    right_cell_quats=cell_quats,
                    propulsion=prop,
                    rotor_speeds_override=rs_ovr,
                    from_same_step_context=True,
                )

            if ctx is not None and (
                ctx.boundary_event is not None or ctx.control_event is not None
            ):
                self._register_boundary_and_control_events(
                    row_idx,
                    t_k,
                    port_snapshot=ctx.boundary_event,
                    control_snapshot=ctx.control_event,
                    right_quats=quats,
                    right_cell_quats=cell_quats,
                    propulsion=prop,
                    rotor_speeds_override=rs_ovr,
                    from_same_step_context=True,
                )

            if is_exch_boundary:
                self._ingest_exchange_boundary(t_k, row_state, step_count)

    # ------------------------------------------------------------ segment writing helpers

    def _bodies_spans(self) -> tuple[np.ndarray, list[tuple[int, int]], set[int]]:
        times = np.asarray(self._bodies_times, dtype=np.float64)
        rec.stream_times(times, "bodies stream")
        last_idx = len(times) - 1
        if last_idx in self._cut_overrides and "position" in self._cut_overrides[last_idx]:
            raise RecordingRefused(
                f"port position/boundary update at terminal time end_s={float(times[-1])!r} "
                "has no subsequent segment to carry the updated right-limit position; "
                "only stage record_live_control_event(..., port_snapshot=...) before a "
                "subsequent segment"
            )
        # Only strictly interior indices can cut a stream
        valid_cuts = sorted(c for c in self._bodies_cuts if 0 < c < last_idx)
        spans: list[tuple[int, int]] = []
        prev = 0
        for c in valid_cuts:
            spans.append((prev, c))
            prev = c
        spans.append((prev, last_idx))
        return times, spans, set(valid_cuts)

    def _write_bodies_track_entries(
        self,
        track_id: str,
        role: str,
        full_values: np.ndarray,
        axes_after_sample: tuple[str, ...],
        spans: list[tuple[int, int]],
        times: np.ndarray,
        interpolation: dict[str, Any],
        *,
        override_key: str | None = None,
        base_valid: np.ndarray | None = None,
        entity_ids: Sequence[str] | None = None,
        entity_lifetimes: Mapping[str, tuple[float | None, float | None]] | None = None,
        fill_value: Any = 0.0,
        range_needed: bool = False,
        index_maps: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        n_segs = len(spans)
        for g, (first, last) in enumerate(spans):
            seg_id = f"s{g}"
            seg_times = times[first : last + 1]
            rows = full_values[first : last + 1].copy()
            mask = (
                np.ones(rows.shape[:2], dtype=np.uint8)
                if base_valid is None
                else base_valid[first : last + 1].astype(np.uint8).copy()
            )
            # Apply right-limit override at segment start (cut index == first, or t == start_s
            # when followed by at least one subsequent sample)
            if (
                (g > 0 or (first == 0 and len(times) > 1))
                and override_key is not None
                and first in self._cut_overrides
            ):
                ovr = self._cut_overrides[first].get(override_key)
                if ovr is not None:
                    r_val, r_mask, _ = ovr
                    if r_val is not None:
                        rows[0] = r_val
                    if r_mask is not None:
                        mask[0] = r_mask
            # Apply left-limit masking at segment end (cut index == last, g < n_segs - 1)
            if g < n_segs - 1 and override_key is not None and last in self._cut_overrides:
                ovr = self._cut_overrides[last].get(override_key)
                if ovr is not None and ovr[2]:
                    rows[-1] = fill_value
                    mask[-1] = 0

            # Enforce exact Spatial Replay v2 entity lifetimes [birth_s, death_s), judging a
            # segment's terminal left_limit sample on side="before" (birth_s < t <= death_s).
            n_seg_rows = len(seg_times)
            if entity_ids is not None and entity_lifetimes is not None:
                for k, eid in enumerate(entity_ids):
                    life = entity_lifetimes.get(eid)
                    if life is None or (life[0] is None and life[1] is None):
                        if not bool(np.all(mask[:, k])):
                            for r in range(n_seg_rows):
                                if mask[r, k] == 0:
                                    rows[r, k] = fill_value
                        continue
                    for r in range(n_seg_rows):
                        before = g < n_segs - 1 and r == n_seg_rows - 1
                        if mask[r, k] == 0 or not _is_entity_alive(
                            life, float(seg_times[r]), before=before
                        ):
                            mask[r, k] = 0
                            rows[r, k] = fill_value

            arr_map: dict[str, str] = {}
            use_mask = None if bool(mask.all()) else mask
            arr_map[role] = self._arrays.add_array(
                f"{track_id}-{role}-{seg_id}",
                rows,
                ("sample", *axes_after_sample),
                index_maps=index_maps,
                times=seg_times,
                range_needed=range_needed,
                mask=use_mask,
            )
            if use_mask is not None:
                arr_map["validity"] = self._arrays.add_array(
                    f"{track_id}-validity-{seg_id}",
                    use_mask,
                    ("sample", "entity"),
                    times=seg_times,
                )
            entries.append(
                {
                    "segment_id": seg_id,
                    "arrays": arr_map,
                    "interpolation": dict(interpolation),
                }
            )
        return entries

    # ------------------------------------------------------------ finalize run files

    def build_run(self) -> tuple[dict[str, Any], dict[str, Any], list[str], dict[str, Any]]:
        """Flush all streams and write view.json, source_arrays.json, evidence.json, events.json.

        Returns ``(manifest_run_entry, seen_entry, required_capabilities, hints_context)``.
        """
        if not self._initialized:
            raise RecordingRefused("cannot finalize: no samples were recorded")
        if self._exch_stride_count > 0:
            self._flush_exchange_stride(self._last_exch_boundary_time)

        p = self._parsed
        opt = self._options
        mode = opt.namespace_mode
        bodies_times, bodies_spans, interior_cuts = self._bodies_spans()
        field_times = np.asarray(self._field_times, dtype=np.float64)
        rec.stream_times(field_times, "field stream")
        start_s, end_s = float(bodies_times[0]), float(bodies_times[-1])
        max_bodies_dt = float(np.max(np.diff(bodies_times))) if len(bodies_times) > 1 else 0.0
        max_field_dt = float(np.max(np.diff(field_times))) if len(field_times) > 1 else 0.0

        # Derive canonical Spatial Replay v2 lifetimes from division_active_cell_mask
        cell_active_stack = np.stack(self._bodies_cell_active, axis=0)  # [T_b, C] uint8
        port_active_stack = np.stack(self._bodies_port_active, axis=0)  # [T_b, P] uint8
        if opt.include_rotors and p.rotor_ids:
            rotor_active_stack = np.stack(
                [
                    self._active_rotors_from_cells(row > 0).astype(np.uint8)
                    for row in self._bodies_cell_active
                ],
                axis=0,
            )  # [T_b, W] uint8
        else:
            rotor_active_stack = np.zeros((len(bodies_times), 0), dtype=np.uint8)

        entity_lifetimes: dict[str, tuple[float | None, float | None]] = {"medium": (None, None)}
        for ci in range(len(p.cell_ids)):
            entity_lifetimes[self._cell_entity_ids[ci]] = _derive_lifetime(
                cell_active_stack[:, ci] > 0, bodies_times, dt_hint=p.dt
            )
        if not p.collapse_ports_to_cells:
            for pi in range(len(p.port_ids)):
                entity_lifetimes[self._port_entity_ids[pi]] = _derive_lifetime(
                    port_active_stack[:, pi] > 0, bodies_times, dt_hint=p.dt
                )
        if opt.include_rotors and p.rotor_ids:
            for ri in range(len(p.rotor_ids)):
                entity_lifetimes[self._rotor_entity_ids[ri]] = _derive_lifetime(
                    rotor_active_stack[:, ri] > 0, bodies_times, dt_hint=p.dt
                )

        # Ensure control stream spans to end_s when rotors exist, and carries held samples at
        # any interior rotor birth/retirement instants so newly awakened rotors are active on time.
        has_control_stream = bool(opt.include_rotors and p.rotor_ids and self._control_times)
        if has_control_stream and self._control_times[-1] < end_s:
            self._record_control_point(
                end_s, self._last_dir_map, self._last_trq_map, self._last_lck_map
            )
        ctrl_times_list = list(self._control_times)
        ctrl_dirs_list = [arr.copy() for arr in self._control_dirs]
        ctrl_torques_list = [arr.copy() for arr in self._control_torques]
        ctrl_locked_list = [arr.copy() for arr in self._control_locked]
        if has_control_stream:
            rotor_life_cuts = sorted(
                {
                    t_cut
                    for reid in self._rotor_entity_ids
                    for t_cut in entity_lifetimes[reid]
                    if t_cut is not None and start_s < t_cut < end_s
                }
            )
            for t_cut in rotor_life_cuts:
                ins = bisect_right(ctrl_times_list, t_cut)
                if ins > 0 and ctrl_times_list[ins - 1] == t_cut:
                    continue
                src = max(0, ins - 1)
                ctrl_times_list.insert(ins, float(t_cut))
                ctrl_dirs_list.insert(ins, ctrl_dirs_list[src].copy())
                ctrl_torques_list.insert(ins, ctrl_torques_list[src].copy())
                ctrl_locked_list.insert(ins, ctrl_locked_list[src].copy())

        # ---- Build streams
        streams_json: list[dict[str, Any]] = []
        bodies_segs_json: list[dict[str, Any]] = []
        for g, (first, last) in enumerate(bodies_spans):
            final = g == len(bodies_spans) - 1
            seg_t = bodies_times[first : last + 1]
            seg_obj: dict[str, Any] = {
                "segment_id": f"s{g}",
                "support": {
                    "start_s": float(seg_t[0]),
                    "end_s": float(seg_t[-1]),
                    "end_inclusive": final,
                },
                "time": self._arrays.add_array(
                    f"bodies-time-s{g}", seg_t, ("sample",), times=seg_t
                ),
            }
            if not final:
                seg_obj["terminal_sample_role"] = "left_limit"
            bodies_segs_json.append(seg_obj)
        streams_json.append(
            {
                "stream_id": "bodies",
                "label": "Cells, ports, and rotors at recorded instants",
                "segments": bodies_segs_json,
            }
        )

        field_time_aid = self._arrays.add_array(
            "field-time-s0", field_times, ("sample",), times=field_times
        )
        streams_json.append(
            {
                "stream_id": "field",
                "label": "3D continuum grid snapshots at exchange-interval boundaries",
                "segments": [
                    {
                        "segment_id": "s0",
                        "support": {
                            "start_s": float(field_times[0]),
                            "end_s": float(field_times[-1]),
                            "end_inclusive": True,
                        },
                        "time": field_time_aid,
                    }
                ],
            }
        )

        has_exchange_stream = bool(opt.include_exchange and self._exchange_times)
        if has_exchange_stream:
            exch_times = np.asarray(self._exchange_times, dtype=np.float64)
            rec.stream_times(exch_times, "exchange stream")
            exch_time_aid = self._arrays.add_array(
                "exchange-time-s0", exch_times, ("sample",), times=exch_times
            )
            streams_json.append(
                {
                    "stream_id": "exchange",
                    "label": "Signed body-medium voxel exchange over each exchange interval",
                    "segments": [
                        {
                            "segment_id": "s0",
                            "support": {
                                "start_s": float(exch_times[0]),
                                "end_s": float(exch_times[-1]),
                                "end_inclusive": True,
                            },
                            "time": exch_time_aid,
                        }
                    ],
                }
            )
        else:
            exch_times = np.zeros(0, dtype=np.float64)

        if has_control_stream:
            ctrl_times = np.asarray(ctrl_times_list, dtype=np.float64)
            rec.stream_times(ctrl_times, "control stream")
            ctrl_time_aid = self._arrays.add_array(
                "control-time-s0", ctrl_times, ("sample",), times=ctrl_times
            )
            streams_json.append(
                {
                    "stream_id": "control",
                    "label": "Piecewise-constant rotor control schedule",
                    "segments": [
                        {
                            "segment_id": "s0",
                            "support": {
                                "start_s": float(ctrl_times[0]),
                                "end_s": float(ctrl_times[-1]),
                                "end_inclusive": True,
                            },
                            "time": ctrl_time_aid,
                        }
                    ],
                }
            )
        else:
            ctrl_times = np.zeros(0, dtype=np.float64)

        # ---- Build entities, frames, relationships, representations
        always = {"birth_s": None, "death_s": None}
        entities: list[dict[str, Any]] = [
            {
                "id": "medium",
                "label": "3D continuum medium",
                "type": _resolve_entity_type("medium", mode),
                "instance_kind": "context",
                "lifetime": always,
            }
        ]
        frames: list[dict[str, Any]] = []
        relationships: list[dict[str, Any]] = []
        representations: list[dict[str, Any]] = []
        body_models: list[dict[str, Any]] = []
        tracks: list[dict[str, Any]] = []
        fields_json: list[dict[str, Any]] = []

        pose_origin = {
            "kind": self._pose_origin_kind,
            "provider_ref": _CFE_LAW_ID,
            "says": (
                "Host-integrated rigid-body SO(3) pose on the continuum box."
                if self._has_orientations
                else "Continuum port position on the 3D grid."
            ),
        }
        cell_type = _resolve_entity_type("cell", mode)
        port_type = _resolve_entity_type("port", mode)
        rotor_type = _resolve_entity_type("rotor", mode)
        res_type = _resolve_entity_type("reservoir", mode)

        # Cells & their frames/shapes
        lifecycle_events: list[_PendingEvent] = []
        for ci, cid in enumerate(p.cell_ids):
            ceid = self._cell_entity_ids[ci]
            geom = opt.body_geometry.get(cid)
            b_s, d_s = entity_lifetimes[ceid]
            ent: dict[str, Any] = {
                "id": ceid,
                "label": cid,
                "type": cell_type,
                "instance_kind": "individual",
                "lifetime": {"birth_s": b_s, "death_s": d_s},
            }
            if b_s is not None and start_s <= b_s <= end_s:
                lin = self._division_lineage.get(cid)
                mother_cid = lin["mother"] if (lin is not None and lin["mother"] in self._cell_index) else None
                if mother_cid is not None:
                    mother_eid = self._entity_ids.get(mother_cid)
                    relationships.append(
                        {
                            "kind": "descends_from",
                            "from": ceid,
                            "to": mother_eid,
                            "intervals": [{"start_s": b_s, "end_s": d_s}],
                        }
                    )
                    state_chg: dict[str, Any] = {
                        "mother": mother_cid,
                        "daughter": cid,
                        "born": [ceid],
                    }
                    assert lin is not None
                    if "time" in lin:
                        state_chg["scheduled_time_s"] = float(lin["time"])
                    for fkey in ("volume_fraction", "area_fraction", "rotor_fraction"):
                        if fkey in lin:
                            state_chg[fkey] = float(lin[fkey])
                    lifecycle_events.append(
                        _PendingEvent(
                            event_id=f"cell-divided-{len(lifecycle_events) + 1}",
                            kind=_resolve_event_kind("cell_divided", mode),
                            label=f"Cell division ({mother_cid} -> {cid})",
                            time_s=b_s,
                            entity_ids=[mother_eid, ceid],
                            origin={
                                "kind": "simulated",
                                "provider_ref": _DIVISION_LAW_ID,
                                "says": (
                                    "Moving-slot cell division activation instant derived from "
                                    "division_active_cell_mask."
                                ),
                            },
                            state_change=state_chg,
                            breaks_tracks=[],
                            continuous_tracks=[],
                            source_resolution_s=p.dt or None,
                        )
                    )
                else:
                    lifecycle_events.append(
                        _PendingEvent(
                            event_id=f"cell-born-{len(lifecycle_events) + 1}",
                            kind=_resolve_event_kind("cell_born", mode),
                            label=f"Activation of {cid}",
                            time_s=b_s,
                            entity_ids=[ceid],
                            origin={
                                "kind": "simulated",
                                "provider_ref": _DIVISION_LAW_ID,
                                "says": (
                                    "Cell activation instant derived from "
                                    "division_active_cell_mask."
                                ),
                            },
                            state_change={"cell_id": cid, "born": [ceid]},
                            breaks_tracks=[],
                            continuous_tracks=[],
                            source_resolution_s=p.dt or None,
                        )
                    )
            if d_s is not None and start_s <= d_s <= end_s:
                lifecycle_events.append(
                    _PendingEvent(
                        event_id=f"cell-retired-{len(lifecycle_events) + 1}",
                        kind=_resolve_event_kind("cell_retired", mode),
                        label=f"Retirement of {cid}",
                        time_s=d_s,
                        entity_ids=[ceid],
                        origin={
                            "kind": "simulated",
                            "provider_ref": _DIVISION_LAW_ID,
                            "says": (
                                "Cell retirement instant derived from division_active_cell_mask."
                            ),
                        },
                        state_change={"cell_id": cid, "retired": [ceid]},
                        breaks_tracks=[],
                        continuous_tracks=[],
                        source_resolution_s=p.dt or None,
                    )
                )
            if geom is not None and geom.taxon is not None:
                ent["taxon"] = rec.check_taxon(geom.taxon, f"body_geometry[{cid!r}].taxon")
            if self._has_orientations and p.collapse_ports_to_cells:
                fid = _checked_id(f"{ceid}-frame", "cell frame_id")
                ent["frame_id"] = fid
                frames.append(
                    {
                        "frame_id": fid,
                        "parent_frame_id": "world",
                        "pose_track_id": "cell-pose",
                        "origin": pose_origin,
                    }
                )
            entities.append(ent)

            if geom is not None:
                rep_id = _checked_id(f"{ceid}-shape", "cell representation_id")
                shape_origin = {"kind": geom.origin_kind, "says": geom.origin_says}
                if self._has_orientations and p.collapse_ports_to_cells:
                    shape: dict[str, Any] = {
                        "representation_id": rep_id,
                        "entity_id": ceid,
                        "frame_id": f"{ceid}-frame",
                        "kind": geom.shape_kind,
                        "radius": _norm_zero_scalar(geom.radius_m * self._scale_L),
                        "origin": shape_origin,
                    }
                    if geom.shape_kind == "capsule":
                        shape["axis"] = _check_unit_vec3(geom.axis, f"{cid}.axis")
                        shape["length"] = _norm_zero_scalar(geom.length_m * self._scale_L)
                    representations.append(shape)
                elif p.collapse_ports_to_cells:
                    # Without a rigid pose frame, place a marker following cell-position
                    representations.append(
                        {
                            "representation_id": rep_id,
                            "entity_id": ceid,
                            "frame_id": "world",
                            "kind": "marker",
                            "position_track_id": "cell-position",
                            "origin": shape_origin,
                        }
                    )
            elif not self._has_orientations and p.collapse_ports_to_cells:
                representations.append(
                    {
                        "representation_id": _checked_id(f"{ceid}-marker", "cell marker_id"),
                        "entity_id": ceid,
                        "frame_id": "world",
                        "kind": "marker",
                        "position_track_id": "cell-position",
                        "origin": pose_origin,
                    }
                )

        # Explicit port entities when a cell owns >= 2 continuum ports
        if not p.collapse_ports_to_cells:
            for pi, pid in enumerate(p.port_ids):
                peid = self._port_entity_ids[pi]
                pb_s, pd_s = entity_lifetimes[peid]
                entities.append(
                    {
                        "id": peid,
                        "label": f"Continuum port {pid}",
                        "type": port_type,
                        "instance_kind": "individual",
                        "lifetime": {"birth_s": pb_s, "death_s": pd_s},
                    }
                )
                for owner_cid in p.port_owner_cells[pi]:
                    owner_eid = self._entity_ids.get(owner_cid)
                    ob_s, od_s = entity_lifetimes[owner_eid]
                    rel_start = max(x for x in (start_s, pb_s, ob_s) if x is not None)
                    rel_end_cands = [x for x in (pd_s, od_s) if x is not None]
                    rel_end = min(rel_end_cands) if rel_end_cands else None
                    if rel_end is None or rel_start < rel_end:
                        relationships.append(
                            {
                                "kind": "part_of",
                                "from": peid,
                                "to": owner_eid,
                                "intervals": [{"start_s": rel_start, "end_s": rel_end}],
                            }
                        )
                representations.append(
                    {
                        "representation_id": _checked_id(f"{peid}-marker", "port marker_id"),
                        "entity_id": peid,
                        "frame_id": "world",
                        "kind": "marker",
                        "position_track_id": "cell-position",
                        "origin": pose_origin,
                    }
                )

        # Child rotor entities, frames, relationships, and shafts
        rotor_frame_ids: dict[str, str] = {}
        rotor_foot_mode: dict[str, str] = {}
        if opt.include_rotors and p.rotor_ids:
            rotors_per_cell: dict[str, list[str]] = {}
            for rid in p.rotor_ids:
                owner = p.rotor_owner_cell.get(rid)
                if owner is not None:
                    rotors_per_cell.setdefault(owner, []).append(rid)

            for ri, rid in enumerate(p.rotor_ids):
                reid = self._rotor_entity_ids[ri]
                rfid = _checked_id(f"{reid}-frame", "rotor frame_id")
                rotor_frame_ids[rid] = rfid
                owner_cid = p.rotor_owner_cell.get(rid)
                parent_frame = (
                    f"{self._entity_ids.get(owner_cid)}-frame"
                    if (
                        owner_cid is not None
                        and self._has_orientations
                        and p.collapse_ports_to_cells
                    )
                    else "world"
                )
                geom = opt.body_geometry.get(owner_cid) if owner_cid is not None else None
                if geom is not None and rid in geom.rotor_mounts:
                    mpos_m, mquat = geom.rotor_mounts[rid]
                    mount_tf = {
                        "position": [_norm_zero_scalar(c * self._scale_L) for c in mpos_m],
                        "orientation": [float(c) for c in _check_quaternion_xyzw(mquat, rid)],
                    }
                    if geom.origin_kind != "illustrative":
                        r_origin = {
                            "kind": geom.origin_kind,
                            "says": f"Declared rotor mount geometry for {rid}.",
                        }
                        rotor_foot_mode[rid] = "mount"
                    else:
                        r_origin = {
                            "kind": "illustrative",
                            "says": f"Illustrative rotor mount for {rid}.",
                        }
                        rotor_foot_mode[rid] = "placed"
                else:
                    # Schematic placement evenly around rear pole of host cell
                    siblings = rotors_per_cell.get(owner_cid or "", [rid])
                    slot = siblings.index(rid)
                    angle_off = 2.0 * math.pi * slot / max(1, len(siblings))
                    rad = (geom.radius_m if geom is not None else 0.5e-6) * self._scale_L
                    half_len = (
                        0.5 * (geom.length_m if geom is not None else 1.5e-6) * self._scale_L
                    )
                    mount_tf = {
                        "position": [
                            _norm_zero_scalar(-half_len),
                            _norm_zero_scalar(rad * math.cos(angle_off)),
                            _norm_zero_scalar(rad * math.sin(angle_off)),
                        ],
                        "orientation": [0.0, 0.0, 0.0, 1.0],
                    }
                    r_origin = {
                        "kind": "illustrative",
                        "says": (
                            f"Illustrative mount for rotor {rid}: the 1D overdamped rotor "
                            "fixes no spatial axis."
                        ),
                    }
                    rotor_foot_mode[rid] = "placed"

                frames.append(
                    {
                        "frame_id": rfid,
                        "parent_frame_id": parent_frame,
                        "phase_attachment": {
                            "track_id": f"{reid}-angle",
                            "axis_in_mount": [0.0, 0.0, 1.0],
                            "mount": mount_tf,
                            "rest": dict(_IDENTITY_RIGID),
                        },
                        "origin": r_origin,
                    }
                )
                rb_s, rd_s = entity_lifetimes[reid]
                entities.append(
                    {
                        "id": reid,
                        "label": f"Rotor {rid}",
                        "type": rotor_type,
                        "instance_kind": "individual",
                        "lifetime": {"birth_s": rb_s, "death_s": rd_s},
                        "frame_id": rfid,
                    }
                )
                if owner_cid is not None:
                    relationships.append(
                        {
                            "kind": "part_of",
                            "from": reid,
                            "to": self._entity_ids.get(owner_cid),
                            "intervals": [
                                {"start_s": rb_s if rb_s is not None else start_s, "end_s": rd_s}
                            ],
                        }
                    )
                shaft_len = (0.6e-6) * self._scale_L
                shaft_rad = (0.08e-6) * self._scale_L
                representations.append(
                    {
                        "representation_id": _checked_id(f"{reid}-shaft", "rotor shaft rep_id"),
                        "entity_id": reid,
                        "frame_id": rfid,
                        "kind": "capsule",
                        "axis": [0.0, 0.0, 1.0],
                        "length": _norm_zero_scalar(shaft_len),
                        "radius": _norm_zero_scalar(shaft_rad),
                        "origin": {
                            "kind": "illustrative",
                            "says": f"Illustrative capsule shaft for rotor {rid}.",
                        },
                    }
                )

        # Phase 2c finite_reservoir context entities
        reservoir_eids: list[str] = []
        if opt.include_reservoirs_and_fluxes and self._has_res_data:
            for fk in p.reservoir_faces:
                eid = f"reservoir-{_FACE_SLUGS[fk]}"
                reservoir_eids.append(eid)
                entities.append(
                    {
                        "id": eid,
                        "label": f"Finite reservoir ({fk})",
                        "type": res_type,
                        "instance_kind": "context",
                        "lifetime": always,
                    }
                )

        # ---- Build pose / position track on `bodies`
        pos_stack = np.stack(self._bodies_positions, axis=0)  # [T_b, P, 3]
        if self._has_orientations and p.collapse_ports_to_cells:
            quat_stack = np.stack(self._bodies_quats, axis=0)  # [T_b, P, 4]
            pose_interp = (
                {
                    "position": "linear",
                    "orientation": "slerp",
                    "max_gap_s": max_bodies_dt,
                    "basis": (
                        "Piecewise-linear position and SLERP orientation between "
                        "recorded instants."
                    ),
                }
                if max_bodies_dt > 0.0
                else {"position": "hold", "orientation": "hold"}
            )
            pose_entries: list[dict[str, Any]] = []
            n_segs = len(bodies_spans)
            for g, (first, last) in enumerate(bodies_spans):
                seg_id = f"s{g}"
                seg_times = bodies_times[first : last + 1]
                p_rows = pos_stack[first : last + 1].copy()
                q_rows = quat_stack[first : last + 1].copy()
                mask = port_active_stack[first : last + 1].astype(np.uint8).copy()
                if (
                    (g > 0 or (first == 0 and len(bodies_times) > 1))
                    and first in self._cut_overrides
                ):
                    po = self._cut_overrides[first].get("position")
                    if po is not None and po[0] is not None:
                        p_rows[0] = po[0]
                    qo = self._cut_overrides[first].get("orientation")
                    if qo is not None and qo[0] is not None:
                        q_rows[0] = qo[0]
                if g < n_segs - 1 and last in self._cut_overrides:
                    po = self._cut_overrides[last].get("position")
                    if po is not None and po[2]:
                        p_rows[-1] = 0.0
                        q_rows[-1] = _IDENTITY_QUAT
                        mask[-1] = 0
                n_seg_rows = len(seg_times)
                for k, eid in enumerate(self._port_entity_ids):
                    life = entity_lifetimes.get(eid)
                    if life is None or (life[0] is None and life[1] is None):
                        if not bool(np.all(mask[:, k])):
                            for r in range(n_seg_rows):
                                if mask[r, k] == 0:
                                    p_rows[r, k] = 0.0
                                    q_rows[r, k] = _IDENTITY_QUAT
                        continue
                    for r in range(n_seg_rows):
                        before = g < n_segs - 1 and r == n_seg_rows - 1
                        if mask[r, k] == 0 or not _is_entity_alive(
                            life, float(seg_times[r]), before=before
                        ):
                            mask[r, k] = 0
                            p_rows[r, k] = 0.0
                            q_rows[r, k] = _IDENTITY_QUAT
                use_mask = None if bool(mask.all()) else mask
                arr_map = {
                    "position": self._arrays.add_array(
                        f"cell-pose-position-{seg_id}",
                        p_rows,
                        ("sample", "entity", "xyz"),
                        index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])},
                        times=seg_times,
                    ),
                    "orientation": self._arrays.add_array(
                        f"cell-pose-orientation-{seg_id}",
                        q_rows,
                        ("sample", "entity", "xyzw"),
                        index_maps={"xyzw": list(C.COMPONENT_AXES["xyzw"])},
                        times=seg_times,
                    ),
                }
                if use_mask is not None:
                    arr_map["validity"] = self._arrays.add_array(
                        f"cell-pose-validity-{seg_id}",
                        use_mask,
                        ("sample", "entity"),
                        times=seg_times,
                    )
                pose_entries.append(
                    {
                        "segment_id": seg_id,
                        "arrays": arr_map,
                        "interpolation": dict(pose_interp),
                    }
                )
            tracks.append(
                {
                    "track_id": "cell-pose",
                    "kind": "rigid_pose",
                    "label": "Cell lab-frame rigid pose",
                    "entity_ids": list(self._port_entity_ids),
                    "frame_ids": [f"{eid}-frame" for eid in self._port_entity_ids],
                    "parent_frame_id": "world",
                    "stream_id": "bodies",
                    "origin": pose_origin,
                    "segments": pose_entries,
                }
            )
        else:
            pos_interp = (
                {
                    "value": "linear",
                    "max_gap_s": max_bodies_dt,
                    "basis": "Piecewise-linear port position between recorded instants.",
                }
                if max_bodies_dt > 0.0
                else {"value": "hold"}
            )
            pos_entries = self._write_bodies_track_entries(
                "cell-position",
                "value",
                pos_stack,
                ("entity", "xyz"),
                bodies_spans,
                bodies_times,
                pos_interp,
                override_key="position",
                base_valid=port_active_stack,
                entity_ids=self._port_entity_ids,
                entity_lifetimes=entity_lifetimes,
                index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])},
            )
            tracks.append(
                {
                    "track_id": "cell-position",
                    "kind": "position",
                    "label": "Body position in continuum box",
                    "entity_ids": list(self._port_entity_ids),
                    "frame_id": "world",
                    "stream_id": "bodies",
                    "origin": pose_origin,
                    "segments": pos_entries,
                }
            )

        # ---- Build field_grid@1 declarations & field tracks
        nx, ny, nz = p.grid_shape_xyz
        grid_decl = {
            "shape": [nx, ny, nz],
            "low": [_norm_zero_scalar(c * self._scale_L) for c in p.grid_low_m],
            "spacing": [_norm_zero_scalar(c * self._scale_L) for c in p.grid_spacing_m],
            "values_at": "cell",
        }
        field_policy = (
            {
                "value": "linear",
                "max_gap_s": max_field_dt,
                "basis": (
                    "Piecewise-linear interpolation between saved finite-volume "
                    "exchange-interval snapshots."
                ),
            }
            if max_field_dt > 0.0
            else {"value": "hold"}
        )
        field_origin_sim = {
            "kind": "simulated",
            "provider_ref": _CFE_LAW_ID,
            "says": (
                "Finite-volume voxel total concentration N_s / V_vox saved by "
                "continuum_field_exchange@1."
            ),
        }
        field_track_ids: list[str] = []
        if opt.field_layout == "per_species":
            for sp in self._exported_species:
                sid = self._species_ids.get(sp)
                fid = f"field-conc-{sid}"
                tid = f"{fid}-samples"
                fields_json.append(
                    {
                        "field_id": fid,
                        "label": f"{sp} total concentration",
                        "entity_id": "medium",
                        "frame_id": "world",
                        "quantity": {
                            "meaning": f"Finite-volume voxel total concentration of {sp}",
                            "unit": "mM",
                            "role": "state",
                        },
                        "epochs": [
                            {
                                "epoch_id": "g0",
                                "start_s": start_s,
                                "end_s": None,
                                "grid": dict(grid_decl),
                            }
                        ],
                    }
                )
                tracks.append(
                    {
                        "track_id": tid,
                        "kind": "field",
                        "label": f"{sp} total concentration grid",
                        "field_id": fid,
                        "entity_ids": ["medium"],
                        "stream_id": "field",
                        "origin": field_origin_sim,
                        "segments": [
                            {
                                "segment_id": "s0",
                                "topology_epoch": "g0",
                                "arrays": {"value": self._field_array_ids[fid]},
                                "interpolation": dict(field_policy),
                            }
                        ],
                    }
                )
                field_track_ids.append(tid)
        else:
            fid = "field-conc"
            tid = f"{fid}-samples"
            fields_json.append(
                {
                    "field_id": fid,
                    "label": "Continuum total concentrations",
                    "entity_id": "medium",
                    "frame_id": "world",
                    "quantity": {
                        "meaning": (
                            "Finite-volume voxel total concentrations across exported species"
                        ),
                        "unit": "mM",
                        "role": "state",
                        "members": [
                            {"member_id": self._species_ids.get(sp), "label": sp}
                            for sp in self._exported_species
                        ],
                    },
                    "epochs": [
                        {
                            "epoch_id": "g0",
                            "start_s": start_s,
                            "end_s": None,
                            "grid": dict(grid_decl),
                        }
                    ],
                }
            )
            tracks.append(
                {
                    "track_id": tid,
                    "kind": "field",
                    "label": "Continuum total concentration grid",
                    "field_id": fid,
                    "entity_ids": ["medium"],
                    "stream_id": "field",
                    "origin": field_origin_sim,
                    "segments": [
                        {
                            "segment_id": "s0",
                            "topology_epoch": "g0",
                            "arrays": {"value": self._field_array_ids[fid]},
                            "interpolation": dict(field_policy),
                        }
                    ],
                }
            )
            field_track_ids.append(tid)

        if p.exterior_closure is not None:
            buf_origin = {
                "kind": "reconstructed",
                "provider_ref": p.exterior_closure.read_id,
                "says": (
                    "Equilibrium free concentration computed on host from conserved voxel totals "
                    "under the run's rapid-binding closure."
                ),
            }
            for sp in self._derived_free_species:
                sid = self._species_ids.get(sp)
                fid = f"field-free-{sid}"
                tid = f"{fid}-samples"
                fields_json.append(
                    {
                        "field_id": fid,
                        "label": f"Free {sp} concentration",
                        "entity_id": "medium",
                        "frame_id": "world",
                        "quantity": {
                            "meaning": f"Equilibrium free concentration of {sp} in medium voxels",
                            "unit": "mM",
                            "role": "state",
                        },
                        "epochs": [
                            {
                                "epoch_id": "g0",
                                "start_s": start_s,
                                "end_s": None,
                                "grid": dict(grid_decl),
                            }
                        ],
                    }
                )
                tracks.append(
                    {
                        "track_id": tid,
                        "kind": "field",
                        "label": f"Free {sp} concentration grid",
                        "field_id": fid,
                        "entity_ids": ["medium"],
                        "stream_id": "field",
                        "origin": buf_origin,
                        "segments": [
                            {
                                "segment_id": "s0",
                                "topology_epoch": "g0",
                                "arrays": {"value": self._field_array_ids[fid]},
                                "interpolation": dict(field_policy),
                            }
                        ],
                    }
                )
                field_track_ids.append(tid)
            if self._emit_field_pH:
                fid = "field-pH"
                tid = "field-pH-samples"
                fields_json.append(
                    {
                        "field_id": fid,
                        "label": "Extracellular pH",
                        "entity_id": "medium",
                        "frame_id": "world",
                        "quantity": {
                            "meaning": "Equilibrium extracellular pH = -log10(c_free_H_mM / 1000)",
                            "unit": "pH",
                            "role": "state",
                        },
                        "epochs": [
                            {
                                "epoch_id": "g0",
                                "start_s": start_s,
                                "end_s": None,
                                "grid": dict(grid_decl),
                            }
                        ],
                    }
                )
                tracks.append(
                    {
                        "track_id": tid,
                        "kind": "field",
                        "label": "Extracellular pH grid",
                        "field_id": fid,
                        "entity_ids": ["medium"],
                        "stream_id": "field",
                        "origin": {
                            **buf_origin,
                            "says": (
                                "Equilibrium extracellular pH = -log10(c_free_H_mM / 1000) "
                                "computed on host from conserved voxel totals."
                            ),
                        },
                        "segments": [
                            {
                                "segment_id": "s0",
                                "topology_epoch": "g0",
                                "arrays": {"value": self._field_array_ids[fid]},
                                "interpolation": dict(field_policy),
                            }
                        ],
                    }
                )
                field_track_ids.append(tid)

        # ---- Build field_exchange@1 track(s)
        exchange_track_ids: list[str] = []
        if has_exchange_stream:
            max_slots = max(c.shape[1] for c in self._exchange_cells)
            r_cnt = len(self._exchange_times)
            p_cnt = len(self._port_entity_ids)
            s_cnt = len(self._exported_species)
            cells_padded = np.zeros((r_cnt, p_cnt, max_slots), dtype=np.uint32)
            amts_padded = np.zeros((r_cnt, s_cnt, p_cnt, max_slots), dtype=np.float64)
            valid_exch = np.stack(self._exchange_valid, axis=0).astype(np.uint8)
            for ri in range(r_cnt):
                k_r = self._exchange_cells[ri].shape[1]
                cells_padded[ri, :, :k_r] = self._exchange_cells[ri]
                amts_padded[ri, :, :, :k_r] = self._exchange_amounts[ri]
            if np.any(valid_exch[0] != 0):
                raise RecordingRefused("exchange row 0 must be masked (validity[0, :] == 0)")
            for ri in range(1, r_cnt):
                t_ex = float(exch_times[ri])
                for pi in range(p_cnt):
                    life = entity_lifetimes[self._port_entity_ids[pi]]
                    if not _is_entity_alive(life, t_ex, before=False):
                        valid_exch[ri, pi] = 0
                        amts_padded[ri, :, pi, :] = 0.0
            exch_origin = (
                {
                    "kind": "reconstructed",
                    "provider_ref": _CFE_LAW_ID,
                    "says": (
                        "Exact Theorem 3 per-slot debits reconstructed on host from Phase 1 "
                        "anchored stencil weights and interval uptake."
                    ),
                }
                if self._exchange_is_reconstructed
                else {
                    "kind": "simulated",
                    "provider_ref": _CFE_LAW_ID,
                    "says": "Signed per-slot voxel debits saved by continuum_field_exchange@1.",
                }
            )
            if opt.field_layout == "per_species":
                for si, sp in enumerate(self._exported_species):
                    sid = self._species_ids.get(sp)
                    tid = _checked_id(f"exchange-{sid}", "exchange track_id")
                    fid = f"field-conc-{sid}"
                    amt_sp = amts_padded[:, si, :, :]
                    cell_aid = self._arrays.add_array(
                        f"{tid}-cell-s0",
                        cells_padded,
                        ("sample", "entity", C.SLOT_AXIS),
                        times=exch_times,
                    )
                    amt_aid = self._arrays.add_array(
                        f"{tid}-amount-s0",
                        amt_sp,
                        ("sample", "entity", C.SLOT_AXIS),
                        times=exch_times,
                        range_needed=True,
                        mask=valid_exch,
                    )
                    val_aid = self._arrays.add_array(
                        f"{tid}-validity-s0",
                        valid_exch,
                        ("sample", "entity"),
                        times=exch_times,
                    )
                    tracks.append(
                        {
                            "track_id": tid,
                            "kind": "exchange",
                            "label": f"{sp} exchange with medium",
                            "field_id": fid,
                            "entity_ids": list(self._port_entity_ids),
                            "stream_id": "exchange",
                            "amount": {
                                "meaning": (
                                    f"Signed net total {sp} debited from each anchored voxel "
                                    "toward the body over the preceding exchange interval"
                                ),
                                "unit": "fmol",
                                "positive": "from_field",
                            },
                            "origin": exch_origin,
                            "segments": [
                                {
                                    "segment_id": "s0",
                                    "topology_epoch": "g0",
                                    "arrays": {
                                        "cell": cell_aid,
                                        "amount": amt_aid,
                                        "validity": val_aid,
                                    },
                                    "interpolation": {
                                        "cell": "sample_only",
                                        "amount": "sample_only",
                                    },
                                }
                            ],
                        }
                    )
                    exchange_track_ids.append(tid)
            else:
                tid = "exchange-conc"
                amt_all = np.moveaxis(amts_padded, 1, -1)  # [R, P, K, S_exp]
                cell_aid = self._arrays.add_array(
                    f"{tid}-cell-s0",
                    cells_padded,
                    ("sample", "entity", C.SLOT_AXIS),
                    times=exch_times,
                )
                amt_aid = self._arrays.add_array(
                    f"{tid}-amount-s0",
                    amt_all,
                    ("sample", "entity", C.SLOT_AXIS, "member"),
                    times=exch_times,
                    range_needed=True,
                    mask=valid_exch,
                )
                val_aid = self._arrays.add_array(
                    f"{tid}-validity-s0",
                    valid_exch,
                    ("sample", "entity"),
                    times=exch_times,
                )
                tracks.append(
                    {
                        "track_id": tid,
                        "kind": "exchange",
                        "label": "Multi-species exchange with medium",
                        "field_id": "field-conc",
                        "entity_ids": list(self._port_entity_ids),
                        "stream_id": "exchange",
                        "amount": {
                            "meaning": (
                                "Signed net total solute debited from each anchored voxel "
                                "toward the body over the preceding exchange interval"
                            ),
                            "unit": "fmol",
                            "positive": "from_field",
                        },
                        "origin": exch_origin,
                        "segments": [
                            {
                                "segment_id": "s0",
                                "topology_epoch": "g0",
                                "arrays": {
                                    "cell": cell_aid,
                                    "amount": amt_aid,
                                    "validity": val_aid,
                                },
                                "interpolation": {
                                    "cell": "sample_only",
                                    "amount": "sample_only",
                                },
                            }
                        ],
                    }
                )
                exchange_track_ids.append(tid)

        # ---- Build sampled_from tracks on `bodies`
        sampled_stack = np.stack(self._bodies_sampled, axis=0)  # [T_b, S_exp, P]
        sampled_track_by_species: dict[str, str] = {}
        sampled_track_ids: list[str] = []
        hold_interp = {"value": "hold"}
        sim_origin = {
            "kind": "simulated",
            "provider_ref": _CFE_LAW_ID,
            "says": "Saved by the engine during continuum_field_exchange@1 execution.",
        }
        for si, sp in enumerate(self._exported_species):
            sid = self._species_ids.get(sp)
            is_free_sp = sp in self._derived_free_species
            if is_free_sp:
                tid = _checked_id(f"sampled-free-{sid}", "sampled track_id")
                target_fid = f"field-free-{sid}"
                meaning = (
                    f"Equilibrium free {sp} concentration latched by the port footprint "
                    "at exchange-interval start and held across the interval"
                )
            else:
                tid = _checked_id(f"sampled-conc-{sid}", "sampled track_id")
                target_fid = f"field-conc-{sid}" if opt.field_layout == "per_species" else None
                meaning = (
                    f"Port footprint-weighted {sp} concentration latched at exchange-interval "
                    "start and held across the interval"
                )
            qty: dict[str, Any] = {"meaning": meaning, "unit": "mM", "role": "state"}
            if target_fid is not None:
                qty["sampled_from"] = {"field_id": target_fid}
            entries = self._write_bodies_track_entries(
                tid,
                "value",
                sampled_stack[:, si, :],
                ("entity",),
                bodies_spans,
                bodies_times,
                hold_interp,
                base_valid=port_active_stack,
                entity_ids=self._port_entity_ids,
                entity_lifetimes=entity_lifetimes,
                range_needed=True,
            )
            tracks.append(
                {
                    "track_id": tid,
                    "kind": "quantity",
                    "label": f"Sampled {sp} ({'free' if is_free_sp else 'total'})",
                    "entity_ids": list(self._port_entity_ids),
                    "stream_id": "bodies",
                    "quantity": qty,
                    "origin": sim_origin,
                    "segments": entries,
                }
            )
            sampled_track_by_species[sp] = tid
            sampled_track_ids.append(tid)

        if self._emit_field_pH and self._bodies_sampled_pH:
            sph_stack = np.stack(self._bodies_sampled_pH, axis=0)  # [T_b, P]
            entries = self._write_bodies_track_entries(
                "sampled-pH",
                "value",
                sph_stack,
                ("entity",),
                bodies_spans,
                bodies_times,
                hold_interp,
                base_valid=port_active_stack,
                entity_ids=self._port_entity_ids,
                entity_lifetimes=entity_lifetimes,
                range_needed=True,
            )
            tracks.append(
                {
                    "track_id": "sampled-pH",
                    "kind": "quantity",
                    "label": "Sampled extracellular pH",
                    "entity_ids": list(self._port_entity_ids),
                    "stream_id": "bodies",
                    "quantity": {
                        "meaning": (
                            "Equilibrium extracellular pH = -log10(c_free_H_mM / 1000) "
                            "at port staging node latched at exchange-interval start"
                        ),
                        "unit": "pH",
                        "role": "state",
                        "sampled_from": {"field_id": "field-pH"},
                    },
                    "origin": sim_origin,
                    "segments": entries,
                }
            )
            sampled_track_by_species["pH"] = "sampled-pH"
            sampled_track_ids.append("sampled-pH")

        # Law A* overlap volume scale track (Phase 2a/2b)
        if self._has_sigma and self._bodies_sigma:
            sig_stack = np.stack(self._bodies_sigma, axis=0)
            entries = self._write_bodies_track_entries(
                "stage-volume-scale",
                "value",
                sig_stack,
                ("entity",),
                bodies_spans,
                bodies_times,
                hold_interp,
                base_valid=port_active_stack,
                entity_ids=self._port_entity_ids,
                entity_lifetimes=entity_lifetimes,
                range_needed=True,
            )
            tracks.append(
                {
                    "track_id": "stage-volume-scale",
                    "kind": "quantity",
                    "label": "Law A* overlap volume scale",
                    "entity_ids": list(self._port_entity_ids),
                    "stream_id": "bodies",
                    "quantity": {
                        "meaning": (
                            "Law A* volume-partitioning scale factor sigma_p in [1/P, 1] "
                            "for overlapping continuum footprints"
                        ),
                        "unit": "1",
                        "role": "diagnostic",
                    },
                    "origin": sim_origin,
                    "segments": entries,
                }
            )
            sampled_track_ids.append("stage-volume-scale")

        # ---- Intracellular & membrane tracks on `bodies`
        bio_track_ids: list[str] = []
        cell_track_by_species: dict[str, str] = {}
        lin_bodies_interp = (
            {
                "value": "linear",
                "max_gap_s": max_bodies_dt,
                "basis": "Piecewise-linear interpolation between recorded steps.",
            }
            if max_bodies_dt > 0.0
            else {"value": "hold"}
        )
        inner_origin = {
            "kind": "simulated",
            "provider_ref": p.inner_model_id,
            "says": f"Intracellular state saved by {p.inner_model_id}.",
        }
        if self._intra_all_idx and self._bodies_intra:
            intra_stack = np.stack(self._bodies_intra, axis=0)  # [T_b, S_intra, C]
            for ii, sp in enumerate(opt.include_intracellular_species):
                sid = self._species_ids.get(sp)
                tid = _checked_id(f"cell-conc-{sid}", "intracellular track_id")
                entries = self._write_bodies_track_entries(
                    tid,
                    "value",
                    intra_stack[:, ii, :],
                    ("entity",),
                    bodies_spans,
                    bodies_times,
                    lin_bodies_interp,
                    base_valid=cell_active_stack,
                    entity_ids=self._cell_entity_ids,
                    entity_lifetimes=entity_lifetimes,
                    range_needed=True,
                )
                tracks.append(
                    {
                        "track_id": tid,
                        "kind": "quantity",
                        "label": f"Intracellular {sp}",
                        "entity_ids": list(self._cell_entity_ids),
                        "stream_id": "bodies",
                        "quantity": {
                            "meaning": f"Intracellular total concentration of {sp}",
                            "unit": "mM",
                            "role": "state",
                        },
                        "origin": inner_origin,
                        "segments": entries,
                    }
                )
                bio_track_ids.append(tid)
                cell_track_by_species[sp] = tid

        if self._has_cell_pH and self._bodies_cell_pH:
            cph_stack = np.stack(self._bodies_cell_pH, axis=0)
            entries = self._write_bodies_track_entries(
                "cell-pH",
                "value",
                cph_stack,
                ("entity",),
                bodies_spans,
                bodies_times,
                lin_bodies_interp,
                base_valid=cell_active_stack,
                entity_ids=self._cell_entity_ids,
                entity_lifetimes=entity_lifetimes,
                range_needed=True,
            )
            tracks.append(
                {
                    "track_id": "cell-pH",
                    "kind": "quantity",
                    "label": "Intracellular pH",
                    "entity_ids": list(self._cell_entity_ids),
                    "stream_id": "bodies",
                    "quantity": {
                        "meaning": "Equilibrium intracellular pH = -log10(c_free_H_mM / 1000)",
                        "unit": "pH",
                        "role": "state",
                    },
                    "origin": inner_origin,
                    "segments": entries,
                }
            )
            bio_track_ids.append("cell-pH")
            cell_track_by_species["pH"] = "cell-pH"

        if self._any_vm_valid:
            vm_stack = np.stack(self._bodies_vm, axis=0)
            vm_valid = np.stack(self._bodies_vm_valid, axis=0)
            entries = self._write_bodies_track_entries(
                "membrane-voltage",
                "value",
                vm_stack,
                ("entity",),
                bodies_spans,
                bodies_times,
                lin_bodies_interp,
                base_valid=(vm_valid & cell_active_stack),
                entity_ids=self._cell_entity_ids,
                entity_lifetimes=entity_lifetimes,
                range_needed=True,
            )
            tracks.append(
                {
                    "track_id": "membrane-voltage",
                    "kind": "quantity",
                    "label": "Membrane potential",
                    "entity_ids": list(self._cell_entity_ids),
                    "stream_id": "bodies",
                    "quantity": {
                        "meaning": "Transmembrane electrostatic potential V_m = phi_in - phi_out",
                        "unit": "V",
                        "role": "state",
                        "sign": "Positive when cell interior is at higher potential than exterior",
                    },
                    "origin": inner_origin,
                    "segments": entries,
                }
            )
            bio_track_ids.append("membrane-voltage")

        # ---- Rotor phase, speed, and control tracks
        rotor_track_ids: list[str] = []
        rotor_origin = {
            "kind": "simulated",
            "provider_ref": _TRANSPORTER_KIND_ID,
            "says": "Overdamped rotary state saved by cells.kind.transporter@1.",
        }
        if opt.include_rotors and p.rotor_ids and self._bodies_rotor_angle:
            ang_stack = np.stack(self._bodies_rotor_angle, axis=0)  # [T_b, W]
            phase_interp = (
                {
                    "value": "phase_linear",
                    "max_gap_s": max_bodies_dt,
                    "basis": "Unwrapped rotor angle linearly interpolated between recorded steps.",
                }
                if max_bodies_dt > 0.0
                else {"value": "hold"}
            )
            dir_words = {
                "positive": "counter-clockwise about mounted +z axis",
                "negative": "clockwise about mounted +z axis",
                "seen_from": "the positive end of the mounted rotor axis",
            }
            for ri, rid in enumerate(p.rotor_ids):
                reid = self._rotor_entity_ids[ri]
                tid = _checked_id(f"{reid}-angle", "rotor angle track_id")
                entries = self._write_bodies_track_entries(
                    tid,
                    "value",
                    ang_stack[:, ri : ri + 1],
                    ("entity",),
                    bodies_spans,
                    bodies_times,
                    phase_interp,
                    base_valid=rotor_active_stack[:, ri : ri + 1],
                    entity_ids=[reid],
                    entity_lifetimes=entity_lifetimes,
                )
                tracks.append(
                    {
                        "track_id": tid,
                        "kind": "phase",
                        "label": f"Angle of {rid}",
                        "entity_ids": [reid],
                        "unit": "rad",
                        "unwrapped": True,
                        "stream_id": "bodies",
                        "direction_words": dir_words,
                        "zero_definition": "Rotor angle at the start of the run (0 rad).",
                        "origin": rotor_origin,
                        "segments": entries,
                    }
                )
                rotor_track_ids.append(tid)

            if self._any_rotor_speed_valid:
                rs_stack = np.stack(self._bodies_rotor_speed, axis=0)
                rs_valid = np.stack(self._bodies_rotor_speed_valid, axis=0)
                entries = self._write_bodies_track_entries(
                    "rotor-speed",
                    "value",
                    rs_stack,
                    ("entity",),
                    bodies_spans,
                    bodies_times,
                    hold_interp,
                    override_key="rotor-speed",
                    base_valid=(rs_valid & rotor_active_stack),
                    entity_ids=self._rotor_entity_ids,
                    entity_lifetimes=entity_lifetimes,
                    range_needed=True,
                )
                tracks.append(
                    {
                        "track_id": "rotor-speed",
                        "kind": "quantity",
                        "label": "Rotor angular speed",
                        "entity_ids": list(self._rotor_entity_ids),
                        "stream_id": "bodies",
                        "quantity": {
                            "meaning": "Instantaneous physical rotor angular speed omega",
                            "unit": "rad/s",
                            "role": "rate",
                            "sign": "Positive where the rotor angle rises",
                        },
                        "origin": rotor_origin,
                        "segments": entries,
                    }
                )
                rotor_track_ids.append("rotor-speed")

        control_track_ids: list[str] = []
        if has_control_stream:
            ctrl_origin = {
                "kind": "prescribed",
                "provider_ref": "experiment.rotor_controls",
                "says": "Piecewise-constant rotor control state applied during the run.",
            }
            ctrl_valid = np.ones((len(ctrl_times), len(self._rotor_entity_ids)), dtype=np.uint8)
            for ri, reid in enumerate(self._rotor_entity_ids):
                life = entity_lifetimes[reid]
                if life[0] is not None or life[1] is not None:
                    for r in range(len(ctrl_times)):
                        if not _is_entity_alive(life, float(ctrl_times[r]), before=False):
                            ctrl_valid[r, ri] = 0
            use_ctrl_mask = None if bool(ctrl_valid.all()) else ctrl_valid

            dir_arr = np.stack(ctrl_dirs_list, axis=0)  # [T_c, W] uint8
            if use_ctrl_mask is not None:
                dir_arr = np.where(ctrl_valid > 0, dir_arr, np.uint8(0))
            dir_aid = self._arrays.add_array(
                "rotor-direction-value-s0", dir_arr, ("sample", "entity"), times=ctrl_times
            )
            dir_arrays: dict[str, str] = {"value": dir_aid}
            if use_ctrl_mask is not None:
                dir_arrays["validity"] = self._arrays.add_array(
                    "rotor-direction-validity-s0",
                    use_ctrl_mask,
                    ("sample", "entity"),
                    times=ctrl_times,
                )
            tracks.append(
                {
                    "track_id": "rotor-direction",
                    "kind": "quantity",
                    "label": "Rotor drive direction",
                    "entity_ids": list(self._rotor_entity_ids),
                    "stream_id": "control",
                    "quantity": {
                        "meaning": "Staged rotor drive direction (0=reverse, 1=forward)",
                        "unit": "1",
                        "role": "categorical",
                        "categories": {"0": "reverse", "1": "forward"},
                    },
                    "origin": ctrl_origin,
                    "segments": [
                        {
                            "segment_id": "s0",
                            "arrays": dir_arrays,
                            "interpolation": {"value": "hold"},
                        }
                    ],
                }
            )
            control_track_ids.append("rotor-direction")

            if self._any_nonzero_torque:
                trq_arr = np.stack(ctrl_torques_list, axis=0)
                if use_ctrl_mask is not None:
                    trq_arr = np.where(ctrl_valid > 0, trq_arr, 0.0)
                trq_aid = self._arrays.add_array(
                    "rotor-torque-value-s0",
                    trq_arr,
                    ("sample", "entity"),
                    times=ctrl_times,
                    range_needed=True,
                    mask=use_ctrl_mask,
                )
                trq_arrays: dict[str, str] = {"value": trq_aid}
                if use_ctrl_mask is not None:
                    trq_arrays["validity"] = self._arrays.add_array(
                        "rotor-torque-validity-s0",
                        use_ctrl_mask,
                        ("sample", "entity"),
                        times=ctrl_times,
                    )
                tracks.append(
                    {
                        "track_id": "rotor-torque",
                        "kind": "quantity",
                        "label": "External rotor torque",
                        "entity_ids": list(self._rotor_entity_ids),
                        "stream_id": "control",
                        "quantity": {
                            "meaning": "Applied external torque on each rotor",
                            "unit": "pN nm",
                            "role": "state",
                            "sign": "Positive where torque drives angle upward",
                        },
                        "origin": ctrl_origin,
                        "segments": [
                            {
                                "segment_id": "s0",
                                "arrays": trq_arrays,
                                "interpolation": {"value": "hold"},
                            }
                        ],
                    }
                )
                control_track_ids.append("rotor-torque")

            if self._any_locked:
                lck_arr = np.stack(ctrl_locked_list, axis=0)
                if use_ctrl_mask is not None:
                    lck_arr = np.where(ctrl_valid > 0, lck_arr, np.uint8(0))
                lck_aid = self._arrays.add_array(
                    "rotor-locked-value-s0", lck_arr, ("sample", "entity"), times=ctrl_times
                )
                lck_arrays: dict[str, str] = {"value": lck_aid}
                if use_ctrl_mask is not None:
                    lck_arrays["validity"] = self._arrays.add_array(
                        "rotor-locked-validity-s0",
                        use_ctrl_mask,
                        ("sample", "entity"),
                        times=ctrl_times,
                    )
                tracks.append(
                    {
                        "track_id": "rotor-locked",
                        "kind": "quantity",
                        "label": "Rotor lock state",
                        "entity_ids": list(self._rotor_entity_ids),
                        "stream_id": "control",
                        "quantity": {
                            "meaning": "Whether each rotor is mechanically locked",
                            "unit": "1",
                            "role": "categorical",
                            "categories": {"0": "free", "1": "locked"},
                        },
                        "origin": ctrl_origin,
                        "segments": [
                            {
                                "segment_id": "s0",
                                "arrays": lck_arrays,
                                "interpolation": {"value": "hold"},
                            }
                        ],
                    }
                )
                control_track_ids.append("rotor-locked")

        # ---- Propulsion tracks on `bodies`
        prop_track_ids: list[str] = []
        if self._any_prop_valid:
            prop_origin = {
                "kind": "reconstructed",
                "provider_ref": _TRANSPORTER_KIND_ID,
                "says": (
                    "Low-Reynolds rigid-body propulsion kinematics evaluated from coupled "
                    "rotor speeds via the GrandResistanceCoupling Schur complement."
                ),
            }
            ps_stack = np.stack(self._bodies_prop_speed, axis=0)
            pv_stack = np.stack(self._bodies_prop_vel, axis=0)
            pp_stack = np.stack(self._bodies_prop_power, axis=0)
            pvalid_stack = np.stack(self._bodies_prop_valid, axis=0)

            for tid, label, meaning, unit, role_q, vals_arr, ovr_k, extra_q in (
                (
                    "body-speed",
                    "Body swimming speed",
                    "Magnitude of rigid-body linear velocity",
                    f"{opt.length_unit}/s",
                    "rate",
                    ps_stack,
                    "prop-speed",
                    {"sign": "Never negative"},
                ),
                (
                    "body-viscous-power",
                    "Viscous dissipation power",
                    "Total low-Reynolds viscous power dissipated by body and coupled shafts",
                    "pJ/s",
                    "rate",
                    pp_stack,
                    "prop-power",
                    {"sign": "Never negative"},
                ),
            ):
                entries = self._write_bodies_track_entries(
                    tid,
                    "value",
                    vals_arr,
                    ("entity",),
                    bodies_spans,
                    bodies_times,
                    hold_interp,
                    override_key=ovr_k,
                    base_valid=(pvalid_stack & cell_active_stack),
                    entity_ids=self._cell_entity_ids,
                    entity_lifetimes=entity_lifetimes,
                    range_needed=True,
                )
                tracks.append(
                    {
                        "track_id": tid,
                        "kind": "quantity",
                        "label": label,
                        "entity_ids": list(self._cell_entity_ids),
                        "stream_id": "bodies",
                        "quantity": {"meaning": meaning, "unit": unit, "role": role_q, **extra_q},
                        "origin": prop_origin,
                        "segments": entries,
                    }
                )
                prop_track_ids.append(tid)

            vel_entries = self._write_bodies_track_entries(
                "body-velocity",
                "value",
                pv_stack,
                ("entity", "xyz"),
                bodies_spans,
                bodies_times,
                hold_interp,
                override_key="prop-vel",
                base_valid=(pvalid_stack & cell_active_stack),
                entity_ids=self._cell_entity_ids,
                entity_lifetimes=entity_lifetimes,
                range_needed=False,
                index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])},
            )
            tracks.append(
                {
                    "track_id": "body-velocity",
                    "kind": "quantity",
                    "label": "Body linear velocity",
                    "entity_ids": list(self._cell_entity_ids),
                    "stream_id": "bodies",
                    "quantity": {
                        "meaning": "Rigid-body linear velocity vector in world coordinates",
                        "unit": f"{opt.length_unit}/s",
                        "role": "rate",
                        "components": list(C.COMPONENT_AXES["xyz"]),
                        "basis_frame_id": "world",
                    },
                    "origin": prop_origin,
                    "segments": vel_entries,
                }
            )
            prop_track_ids.append("body-velocity")

        # ---- Phase 2c reservoir & box-boundary flux tracks on `field` stream
        res_track_ids: list[str] = []
        if opt.include_reservoirs_and_fluxes and self._has_res_data and reservoir_eids:
            r_amt_stack = np.stack(self._res_amounts, axis=0)  # [T_f, S_exp, R]
            r_conc_stack = np.stack(self._res_concs, axis=0)
            r_del_stack = np.stack(self._res_deltas, axis=0)
            lin_field_interp = (
                {
                    "value": "linear",
                    "max_gap_s": max_field_dt,
                    "basis": "Piecewise-linear between exchange-interval snapshots.",
                }
                if max_field_dt > 0.0
                else {"value": "hold"}
            )
            for si, sp in enumerate(self._exported_species):
                sid = self._species_ids.get(sp)
                for suffix, label, meaning, unit, role_q, arr_2d in (
                    (
                        "conc",
                        f"Reservoir {sp} concentration",
                        f"Finite-reservoir concentration of {sp}",
                        "mM",
                        "state",
                        r_conc_stack[:, si, :],
                    ),
                    (
                        "amount",
                        f"Reservoir {sp} inventory",
                        f"Finite-reservoir total inventory of {sp}",
                        "fmol",
                        "state",
                        r_amt_stack[:, si, :],
                    ),
                    (
                        "delta",
                        f"Reservoir {sp} increment",
                        f"Cumulative inventory increment of {sp} in each finite reservoir",
                        "fmol",
                        "cumulative",
                        r_del_stack[:, si, :],
                    ),
                ):
                    tid = _checked_id(f"reservoir-{suffix}-{sid}", "reservoir track_id")
                    aid = self._arrays.add_array(
                        f"{tid}-value-s0",
                        arr_2d,
                        ("sample", "entity"),
                        times=field_times,
                        range_needed=True,
                    )
                    tracks.append(
                        {
                            "track_id": tid,
                            "kind": "quantity",
                            "label": label,
                            "entity_ids": list(reservoir_eids),
                            "stream_id": "field",
                            "quantity": {"meaning": meaning, "unit": unit, "role": role_q},
                            "origin": sim_origin,
                            "segments": [
                                {
                                    "segment_id": "s0",
                                    "arrays": {"value": aid},
                                    "interpolation": dict(lin_field_interp),
                                }
                            ],
                        }
                    )
                    res_track_ids.append(tid)

        if opt.include_reservoirs_and_fluxes and self._has_bflux and self._bflux_rows:
            bf_stack = np.stack(self._bflux_rows, axis=0)  # [T_f, S_exp, 6]
            bf_valid = np.asarray(self._bflux_valid, dtype=np.uint8)[:, None]  # [T_f, 1]
            use_bf_mask = None if bool(bf_valid.all()) else bf_valid
            for si, sp in enumerate(self._exported_species):
                sid = self._species_ids.get(sp)
                for fi, fk in enumerate(_FACE_KEYS):
                    slug = _FACE_SLUGS[fk]
                    _, _, axis_sign = _FACE_AXIS[fk]
                    tid = _checked_id(f"boundary-flux-{slug}-{sid}", "boundary flux track_id")
                    vals_2d = bf_stack[:, si, fi : fi + 1]
                    aid = self._arrays.add_array(
                        f"{tid}-value-s0",
                        vals_2d,
                        ("sample", "entity"),
                        times=field_times,
                        range_needed=True,
                        mask=use_bf_mask,
                    )
                    arr_map = {"value": aid}
                    if use_bf_mask is not None:
                        arr_map["validity"] = self._arrays.add_array(
                            f"{tid}-validity-s0",
                            use_bf_mask,
                            ("sample", "entity"),
                            times=field_times,
                        )
                    tracks.append(
                        {
                            "track_id": tid,
                            "kind": "quantity",
                            "label": f"{sp} boundary transfer ({fk})",
                            "entity_ids": ["medium"],
                            "stream_id": "field",
                            "quantity": {
                                "meaning": (
                                    f"Net {sp} transferred across outer box face {fk} over "
                                    + (
                                        "the preceding exchange interval"
                                        if opt.field_stride_intervals == 1
                                        else (
                                            f"the preceding {opt.field_stride_intervals} "
                                            "exchange intervals"
                                        )
                                    )
                                ),
                                "unit": "fmol",
                                "role": "diagnostic",
                                "sign": f"Positive in the {axis_sign} direction",
                            },
                            "origin": sim_origin,
                            "segments": [
                                {
                                    "segment_id": "s0",
                                    "arrays": arr_map,
                                    "interpolation": {"value": "sample_only"},
                                }
                            ],
                        }
                    )
                    res_track_ids.append(tid)

        # ---- Build body_model@1 declarations
        declared_track_ids = {t["track_id"] for t in tracks}
        for ci, cid in enumerate(p.cell_ids):
            geom = opt.body_geometry.get(cid)
            if geom is None or geom.body_model_kind is None:
                continue
            if not (self._has_orientations and p.collapse_ports_to_cells):
                raise RecordingRefused(
                    f"body_geometry[{cid!r}] requests body_model_kind={geom.body_model_kind!r}, "
                    "which requires rigid_pose orientations (cell_orientations_so3 / "
                    "cell_quaternions_xyzw) and 1-port-per-cell layout"
                )
            ceid = self._cell_entity_ids[ci]
            ports_obj: dict[str, Any] = {
                "pose": {"frame_id": f"{ceid}-frame"},
                "shape": {"representation_id": f"{ceid}-shape", "stands_for": geom.stands_for},
            }
            turning_list: list[dict[str, Any]] = []
            if opt.include_rotors and p.rotor_ids:
                for ri, rid in enumerate(p.rotor_ids):
                    if p.rotor_owner_cell.get(rid) != cid:
                        continue
                    reid = self._rotor_entity_ids[ri]
                    t_item: dict[str, Any] = {
                        "entity_id": reid,
                        "frame_id": rotor_frame_ids[rid],
                        "role": "flagellum",
                        "leaves": "+axis",
                        "foot": rotor_foot_mode[rid],
                    }
                    if "rotor-direction" in declared_track_ids:
                        t_item["state_track_id"] = "rotor-direction"
                    turning_list.append(t_item)
            if turning_list:
                ports_obj["turning"] = turning_list

            places_list: list[dict[str, Any]] = []
            if geom.envelope_track_species is not None:
                env_tid = sampled_track_by_species.get(geom.envelope_track_species)
                if env_tid is None:
                    raise RecordingRefused(
                        f"body_geometry[{cid!r}].envelope_track_species="
                        f"{geom.envelope_track_species!r} has no matching sampled track"
                    )
                places_list.append(
                    {"track_id": env_tid, "place": "envelope", "display": "tint"}
                )
            if geom.cytoplasm_track_species is not None:
                cyto_tid = cell_track_by_species.get(geom.cytoplasm_track_species)
                if cyto_tid is None:
                    raise RecordingRefused(
                        f"body_geometry[{cid!r}].cytoplasm_track_species="
                        f"{geom.cytoplasm_track_species!r} has no matching intracellular track"
                    )
                places_list.append(
                    {"track_id": cyto_tid, "place": "cytoplasm", "display": "level"}
                )
            if turning_list and "rotor-direction" in declared_track_ids:
                places_list.append(
                    {"track_id": "rotor-direction", "place": "filament", "display": "tint"}
                )
            if turning_list and "rotor-speed" in declared_track_ids:
                places_list.append(
                    {"track_id": "rotor-speed", "place": "motor", "display": "beads"}
                )
            if places_list:
                ports_obj["places"] = places_list

            bm_entry: dict[str, Any] = {
                "body_model_id": _checked_id(f"{ceid}-model", "body_model_id"),
                "entity_id": ceid,
                "kind": geom.body_model_kind,
                "origin": {
                    "kind": "illustrative",
                    "says": (
                        f"Illustrative {geom.body_model_kind} body model binding cell {cid} "
                        "to its declared capsule, turning shafts, and physiological tracks."
                    ),
                },
                "ports": ports_obj,
            }
            if geom.taxon is not None:
                bm_entry["taxon"] = rec.check_taxon(geom.taxon, f"body_geometry[{cid!r}].taxon")
            body_models.append(bm_entry)

        # ---- Finalize events (strictly unique (time_s, sequence) and valid continuity)
        cut_times_set = {float(bodies_times[c]) for c in interior_cuts}
        ctrl_times_set = {float(t) for t in ctrl_times}
        track_stream_map = {t["track_id"]: t["stream_id"] for t in tracks}
        seq_counter: dict[float, int] = {}
        events_json: list[dict[str, Any]] = []
        emitted_event_kinds: set[str] = set()
        all_pending_events = sorted(
            [*self._pending_events, *lifecycle_events], key=lambda ev: float(ev.time_s)
        )
        for pev in all_pending_events:
            t_ev = float(pev.time_s)
            seq = seq_counter.get(t_ev, 0)
            seq_counter[t_ev] = seq + 1
            continuity: list[dict[str, Any]] = []
            seen_ct: set[str] = set()
            for tid in pev.breaks_tracks:
                if tid not in declared_track_ids or tid in seen_ct:
                    continue
                st_id = track_stream_map[tid]
                can_break = (
                    (st_id == "bodies" and (t_ev in cut_times_set or t_ev == start_s))
                    or (st_id == "control" and t_ev in ctrl_times_set)
                )
                if can_break:
                    continuity.append({"track_id": tid, "continuous": False})
                    seen_ct.add(tid)
            for tid in pev.continuous_tracks:
                if tid in declared_track_ids and tid not in seen_ct:
                    continuity.append({"track_id": tid, "continuous": True})
                    seen_ct.add(tid)
            ev_obj: dict[str, Any] = {
                "event_id": _checked_id(pev.event_id, "event_id"),
                "kind": pev.kind,
                "label": pev.label,
                "timing": {"kind": "exact", "time_s": t_ev, "sequence": seq},
                "entity_ids": list(dict.fromkeys(pev.entity_ids)),
                "origin": dict(pev.origin),
                "state_change": rec.plain(pev.state_change, "event.state_change"),
                "continuity": continuity,
            }
            if pev.source_resolution_s is not None and pev.source_resolution_s > 0.0:
                ev_obj["source_resolution_s"] = float(pev.source_resolution_s)
            events_json.append(ev_obj)
            emitted_event_kinds.add(pev.kind)

        # ---- Build detail (physical_approximation, recording_reduction, rendering_representation)
        physical_entries: list[dict[str, Any]] = []
        declared_field_ids = [f["field_id"] for f in fields_json]
        cfe_applies = [
            tid
            for tid in (
                *field_track_ids,
                *exchange_track_ids,
                *sampled_track_ids,
                *res_track_ids,
            )
            if tid in declared_track_ids
        ]
        cfe_eliminated = ["Spatial variation within a single finite-volume grid voxel"]
        if p.electrolyte is not None:
            cfe_eliminated.append(
                "Spatially varying exterior electrostatic potential phi_o(x, t) (full 3D PNP)"
            )
        cfe_sets: dict[str, Any] = {}
        cfe_set_tracks = [
            tid for tid in (*field_track_ids, *exchange_track_ids, *sampled_track_ids)
            if tid in declared_track_ids
        ]
        if cfe_set_tracks:
            cfe_sets["tracks"] = cfe_set_tracks
        cfe_ev_kinds = sorted(
            k
            for k in emitted_event_kinds
            if k.endswith(("periodic_wrap", "wall_reflection", "port_update"))
        )
        if cfe_ev_kinds:
            cfe_sets["event_kinds"] = cfe_ev_kinds
        physical_entries.append(
            rec.physical_approximation(
                "continuum-field-exchange",
                {"tracks": cfe_applies} if cfe_applies else "run",
                (
                    "3D finite-volume reaction-diffusion continuum coupled to moving cells via "
                    f"finite-extracellular-node staging (overlap_mode={p.overlap_mode}, "
                    f"K_exch={p.k_exch})."
                ),
                label="3D continuum field exchange",
                model=f"{p.model_id} with {_CFE_LAW_ID}",
                equations=(
                    "Strang-split 1D ADI Crank-Nicolson diffusion with exact Theorem 3 "
                    "finite-amplitude multi-voxel unstaging"
                ),
                resolved=[
                    "3D finite-volume voxel solute inventories",
                    "Signed per-slot body-medium solute exchange",
                    "Port footprint-sampled extracellular concentrations",
                ],
                eliminated=cfe_eliminated,
                assumptions=[
                    "Uniform Cartesian finite-volume grid",
                    "Exchange-then-diffuse Strang splitting over K_exch inner steps",
                ],
                evidence="Engine material, debit-sync, and free-energy ledgers",
                pieces=p.piece_ids_field,
                reads={"fields": declared_field_ids} if declared_field_ids else None,
                sets=cfe_sets or None,
            )
        )

        if bio_track_ids and p.piece_ids_bio:
            physical_entries.append(
                rec.physical_approximation(
                    "cell-bioenergetics",
                    {"tracks": bio_track_ids},
                    (
                        "Resolved cellular membrane bioenergetics, passive routes, and "
                        "intracellular metabolic chemistry coupled to finite staging nodes."
                    ),
                    label="Cellular bioenergetics and metabolism",
                    model=p.inner_model_id,
                    resolved=[
                        "Intracellular species inventories and pH",
                        "Transmembrane potential and capacitive charge balance",
                    ],
                    eliminated=["Intracellular spatial concentration gradients"],
                    assumptions=["Well-mixed intracellular compartment at constant volume"],
                    evidence="Engine local material, charge, and free-energy ledgers",
                    pieces=p.piece_ids_bio,
                    reads={"tracks": sampled_track_ids} if sampled_track_ids else None,
                    sets={"tracks": bio_track_ids},
                )
            )

        if rotor_track_ids and p.piece_ids_rotors:
            rot_sets: dict[str, Any] = {"tracks": rotor_track_ids}
            ctrl_kind = _resolve_event_kind("control_set", mode)
            if ctrl_kind in emitted_event_kinds:
                rot_sets["event_kinds"] = [ctrl_kind]
            physical_entries.append(
                rec.physical_approximation(
                    "overdamped-rotors",
                    {"tracks": rotor_track_ids},
                    (
                        "Overdamped rotary shafts driven by transmembrane ion-coupled rotary "
                        "transporters against a symmetric positive definite resistance matrix."
                    ),
                    label="Overdamped rotary motors",
                    model=_TRANSPORTER_KIND_ID,
                    equations="R_eff * omega = tau_population + tau_external; d(theta)/dt = omega",
                    resolved=["Unwrapped rotor angles", "Instantaneous shaft angular speeds"],
                    eliminated=["Rotor angular inertia", "Thermal Brownian rotation"],
                    assumptions=["Low-Reynolds overdamped rotary dynamics"],
                    evidence="Engine rotary energy and turns ledgers",
                    pieces=p.piece_ids_rotors,
                    reads={"tracks": ["rotor-direction"]}
                    if "rotor-direction" in declared_track_ids
                    else None,
                    sets=rot_sets,
                )
            )

        if prop_track_ids or (self._has_orientations and "cell-pose" in declared_track_ids):
            kin_tracks = [
                tid
                for tid in ("cell-pose", *prop_track_ids)
                if tid in declared_track_ids
            ]
            physical_entries.append(
                rec.physical_approximation(
                    "host-propulsion-kinematics",
                    {"tracks": kin_tracks},
                    (
                        "Low-Reynolds rigid-body translation and SO(3) orientation reconstructed "
                        "on host from coupled shaft speeds via the GrandResistanceCoupling "
                        "Schur-complement mobility."
                    ),
                    label="Low-Reynolds rigid-body propulsion",
                    resolved=["Lab-frame body position and SO(3) orientation", "Swimming velocity"],
                    eliminated=[
                        "Translational and rotational inertia",
                        "Hydrodynamic wall lubrication",
                    ],
                    assumptions=["Linear Stokes resistance mobility in Newtonian medium"],
                    evidence="Equilibrated SPD GrandResistanceCoupling Schur complement",
                    reads={"tracks": ["rotor-speed"]}
                    if "rotor-speed" in declared_track_ids
                    else None,
                    sets={"tracks": kin_tracks},
                )
            )

        recording_reduction: list[dict[str, Any]] = [
            {
                "id": "exchange-interval-field-sampling",
                "applies_to": {"tracks": [*field_track_ids, *exchange_track_ids]}
                if (field_track_ids or exchange_track_ids)
                else "run",
                "stage": "source",
                "says": (
                    "3D grid concentration snapshots and body-medium exchange rows are recorded "
                    "strictly at exchange-interval boundaries (step_count % K_exch == 0) so "
                    "anchored voxel stencils and interval debits always share the same interval."
                ),
                "sampling": (
                    f"Every {opt.field_stride_intervals} exchange interval(s) for fields and "
                    f"every {opt.exchange_stride_intervals} exchange interval(s) for exchange "
                    f"(K_exch={p.k_exch})"
                ),
                "precision": (
                    "Narrowed from float64 to float32 at source recording for 3D fields"
                    if opt.field_dtype == "float32"
                    else "Computed and stored as float64"
                ),
            }
        ]
        rendering_representation: list[dict[str, Any]] = []
        rep_ids = [r["representation_id"] for r in representations]
        if rep_ids:
            rendering_representation.append(
                {
                    "id": "continuum-bodies-drawn",
                    "applies_to": {"representations": rep_ids},
                    "says": (
                        "Cells, ports, and rotor shafts are drawn from their declared shapes "
                        "and optional rod_bacterium body models in the continuum coordinate box."
                    ),
                    "primitive": "Capsules, spheres, and markers",
                    "context_only": False,
                }
            )

        # ---- Unavailable disclosures
        unavailable: list[dict[str, str]] = []
        if p.face_flux_readout == "full_faces":
            unavailable.append(
                {
                    "what": "3D interior staggered face-transfer vector grids",
                    "reason": (
                        "Spatial Replay v2 rev 2.0 (@3) omits field_vector@1; exact outer "
                        "box-boundary face transfer totals are exported as scalar tracks on medium."
                    ),
                }
            )
        if not self._has_orientations:
            unavailable.append(
                {
                    "what": "Cell rigid-body 3D orientations",
                    "reason": (
                        "No SO(3) orientations were supplied for this run; bodies are recorded "
                        "as position-only tracks without fabricated orientations."
                    ),
                }
            )

        # ---- Finish streaming arrays and write documents
        index_doc = self._arrays.finish(self._run_id)
        view_base: dict[str, Any] = {
            "format": C.VIEW_FORMAT,
            "schema_version": C.SCHEMA_VERSION,
            "run_id": self._run_id,
            "time": {
                "origin": "Simulation start (t = 0 s)",
                "start_s": start_s,
                "end_s": end_s,
            },
            "completion": {
                "status": "complete",
                "valid_intervals": [{"start_s": start_s, "end_s": end_s}],
            },
            "coordinates": {
                "handedness": "right",
                "length_unit": opt.length_unit,
                "quaternion_order": C.QUATERNION_ORDER,
            },
            "frames": frames,
            "entities": entities,
            "relationships": relationships,
            "representations": representations,
            "domains": [],
            "fields": fields_json,
            "streams": streams_json,
            "tracks": tracks,
            "events": "events.json" if events_json else [],
            "provenance": {
                "model": p.model_id,
                "inner_model": p.inner_model_id,
                "operator": _CFE_LAW_ID,
                "reference": "evidence.json",
            },
            "unavailable": unavailable,
            "detail": {
                "physical_approximation": physical_entries,
                "recording_reduction": recording_reduction,
                "rendering_representation": rendering_representation,
            },
        }
        if body_models:
            view_base["body_models"] = body_models

        # Compute exact required capabilities matching spatial_replay.capabilities_of
        needed = {need for track in tracks for need in V.track_needs(track)}
        needed |= {need for fld in fields_json for need in V.field_needs(fld)}
        needed |= V.relationship_needs(view_base)
        needed |= {need for shape in representations for need in V.shape_needs(shape)}
        if self._arrays.has_arrays:
            needed.add(C.ARRAYS_CAPABILITY)
        if events_json:
            needed.add(C.EVENTS_CAPABILITY)
        if body_models:
            needed.add(C.BODY_MODEL_CAPABILITY)
        if any(
            (ent.get("lifetime") or {}).get("birth_s") is not None
            or (ent.get("lifetime") or {}).get("death_s") is not None
            for ent in entities
        ):
            needed.add(C.LIFETIME_CAPABILITY)
        req_caps = sorted(needed)
        view_base["required_capabilities"] = req_caps
        view_base["optional_capabilities"] = []

        # Pre-write validation against spatial_replay_validate checks
        for label_check, probs in (
            ("fields", V.field_problems(view_base)),
            ("body_models", V.body_model_problems(view_base, req_caps)),
        ):
            if probs:
                said = "; ".join(item["says"] for item in probs[:5])
                raise RecordingRefused(
                    f"the {label_check} of {self._run_id!r} are not sound: {said}"
                )

        # Write run JSON documents
        self._run_folder.mkdir(parents=True, exist_ok=True)
        (self._run_folder / "view.json").write_bytes(rec.document(view_base))
        (self._run_folder / "source_arrays.json").write_bytes(rec.document(index_doc))
        if events_json:
            (self._run_folder / "events.json").write_bytes(
                rec.document({"run_id": self._run_id, "events": events_json})
            )
        identities: dict[str, Any] = {
            "model": p.model_id,
            "inner_model": p.inner_model_id,
            "operator": _CFE_LAW_ID,
            "solver": p.solver,
            "precision": p.precision,
            "backend": p.backend,
            "jit": p.jit,
        }
        if p.definition_sha256 is not None:
            identities["definition_sha256"] = p.definition_sha256
        if self._run_manifest_sha256 is not None:
            identities["run_manifest_sha256"] = self._run_manifest_sha256
        evidence_doc = {
            "run_id": self._run_id,
            "recorder": RECORDER,
            "source": self._source_statement,
            "identities": identities,
        }
        (self._run_folder / "evidence.json").write_bytes(rec.document(evidence_doc))

        run_entry: dict[str, Any] = {
            "run_id": self._run_id,
            "case_id": self._case_id,
        }
        if opt.replicate is not None:
            run_entry["replicate"] = opt.replicate
        run_entry.update(
            {
                "label": opt.run_label,
                "view": f"runs/{self._run_id}/view.json",
                "source_arrays": f"runs/{self._run_id}/source_arrays.json",
                "parameters": rec.plain(dict(opt.run_parameters), "run_parameters"),
            }
        )
        seen_entry = {"view": view_base, "events": events_json}
        focal_entity_id: str | None = None
        if opt.focal_cell_id is not None:
            if opt.focal_cell_id in p.cell_ids:
                focal_entity_id = self._entity_ids.get(opt.focal_cell_id)
            elif opt.focal_cell_id in p.port_ids:
                focal_entity_id = self._port_entity_ids[p.port_ids.index(opt.focal_cell_id)]
            else:
                focal_entity_id = opt.focal_cell_id
        hints_ctx = {
            "run_id": self._run_id,
            "view": view_base,
            "field_times": field_times,
            "grid_shape_xyz": p.grid_shape_xyz,
            "low_scaled": [c * self._scale_L for c in p.grid_low_m],
            "high_scaled": [
                (p.grid_low_m[d] + p.grid_shape_xyz[d] * p.grid_spacing_m[d]) * self._scale_L
                for d in range(3)
            ],
            "sampled_track_by_species": sampled_track_by_species,
            "cell_track_by_species": cell_track_by_species,
            "exchange_track_ids": exchange_track_ids,
            "declared_field_ids": declared_field_ids,
            "declared_track_ids": declared_track_ids,
            "cell_entity_ids": self._cell_entity_ids,
            "port_entity_ids": self._port_entity_ids,
            "primary_field_species": opt.primary_field_species,
            "focal_cell_id": opt.focal_cell_id,
            "focal_entity_id": focal_entity_id,
            "exported_species": self._exported_species,
            "species_ids": self._species_ids,
            "res_track_ids": res_track_ids,
        }
        return run_entry, seen_entry, req_caps, hints_ctx


def _quat_rotate(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector ``v`` by unit quaternion ``q = [x, y, z, w]``."""
    qv = q_xyzw[:3]
    qw = float(q_xyzw[3])
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def _auto_presentation(
    hints_ctx: Mapping[str, Any],
    run_ids: Sequence[str],
    *,
    comparison_id: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic, fail-closed ``presentation@3`` hint dict."""
    view = hints_ctx["view"]
    nx, ny, nz = hints_ctx["grid_shape_xyz"]
    low = hints_ctx["low_scaled"]
    high = hints_ctx["high_scaled"]
    center = [0.5 * (low[d] + high[d]) for d in range(3)]
    span = [high[d] - low[d] for d in range(3)]
    diag = max(math.sqrt(sum(s * s for s in span)), 1.0)
    presets = [
        {
            "preset_id": "overview",
            "label": "3D chamber overview",
            "frame_id": "world",
            "position": [
                _norm_zero_scalar(center[0] + 0.9 * diag),
                _norm_zero_scalar(center[1] - 1.2 * diag),
                _norm_zero_scalar(center[2] + 0.85 * diag),
            ],
            "target": [_norm_zero_scalar(c) for c in center],
            "up": [0.0, 0.0, 1.0],
        },
        {
            "preset_id": "top-xy",
            "label": "Top XY view",
            "frame_id": "world",
            "position": [
                _norm_zero_scalar(center[0]),
                _norm_zero_scalar(center[1]),
                _norm_zero_scalar(center[2] + 1.6 * diag),
            ],
            "target": [_norm_zero_scalar(c) for c in center],
            "up": [0.0, 1.0, 0.0],
        },
    ]

    # Pick primary field, sampled track, exchange track, and focal entity
    declared_fields: list[str] = hints_ctx["declared_field_ids"]
    declared_tracks: set[str] = hints_ctx["declared_track_ids"]
    sampled_map: Mapping[str, str] = hints_ctx["sampled_track_by_species"]
    sp_scope: _IdScope = hints_ctx["species_ids"]
    primary_sp = hints_ctx["primary_field_species"]

    primary_field_id = declared_fields[0]
    primary_sampled: str | None = None
    primary_exchange: str | None = None
    if primary_sp is not None:
        if primary_sp == "pH" and "field-pH" in declared_fields:
            primary_field_id = "field-pH"
            primary_sampled = sampled_map.get("pH")
        else:
            sid = sp_scope.get(primary_sp)
            if f"field-free-{sid}" in declared_fields:
                primary_field_id = f"field-free-{sid}"
            elif f"field-conc-{sid}" in declared_fields:
                primary_field_id = f"field-conc-{sid}"
            primary_sampled = sampled_map.get(primary_sp)
            if f"exchange-{sid}" in declared_tracks:
                primary_exchange = f"exchange-{sid}"
    else:
        # Prefer Sugar or first non-Water species when available
        exp_sp = hints_ctx["exported_species"]
        pick_sp = next((s for s in exp_sp if s != "Water"), exp_sp[0])
        sid = sp_scope.get(pick_sp)
        if f"field-conc-{sid}" in declared_fields:
            primary_field_id = f"field-conc-{sid}"
        primary_sampled = sampled_map.get(pick_sp)
        if f"exchange-{sid}" in declared_tracks:
            primary_exchange = f"exchange-{sid}"
    if primary_exchange is None and hints_ctx["exchange_track_ids"]:
        primary_exchange = hints_ctx["exchange_track_ids"][0]

    ftimes = hints_ctx["field_times"]
    open_time = (
        float(ftimes[len(ftimes) // 2])
        if len(ftimes) > 0
        else float(view["time"]["start_s"])
    )

    life_by_eid = {
        ent["id"]: (
            (ent.get("lifetime") or {}).get("birth_s"),
            (ent.get("lifetime") or {}).get("death_s"),
        )
        for ent in view.get("entities", ())
        if isinstance(ent, Mapping) and isinstance(ent.get("id"), str)
    }

    def _pick_alive(cands: Sequence[str]) -> str | None:
        for eid in cands:
            life = life_by_eid.get(eid)
            if life is None or _is_entity_alive(life, open_time, before=False):
                return eid
        return cands[0] if cands else None

    focal_cand: str | None = hints_ctx.get("focal_entity_id")
    if focal_cand is None and hints_ctx["focal_cell_id"] is not None:
        focal_cand = _replay_id(hints_ctx["focal_cell_id"])
    port_eids: tuple[str, ...] = hints_ctx["port_entity_ids"]
    cell_eids: tuple[str, ...] = hints_ctx["cell_entity_ids"]
    focal_eid = (
        focal_cand
        if (focal_cand is not None and C.view_declares(view, focal_cand))
        else (_pick_alive(port_eids) if port_eids else _pick_alive(cell_eids))
    )

    opening: dict[str, Any] = {
        "time_s": open_time,
        "camera_preset_id": "overview",
        "fields": [
            {
                "field_id": primary_field_id,
                "drawn": ["volume"] if min(nx, ny, nz) > 1 else ["slice"],
            }
        ],
    }
    if comparison_id is not None:
        opening["comparison_id"] = comparison_id
    else:
        opening["run_ids"] = list(run_ids[:2])
    if focal_eid is not None:
        opening["centre_on"] = focal_eid
        opening["select"] = focal_eid
        if C.has_place(view, focal_eid):
            opening["trails_of"] = focal_eid
    if primary_sampled is not None and primary_sampled in declared_tracks:
        opening["colour_by"] = {"track_id": primary_sampled}
    elif primary_field_id in declared_fields:
        opening["colour_by"] = {"field_id": primary_field_id}
    if primary_exchange is not None and primary_exchange in declared_tracks:
        opening["exchange"] = {"track_id": primary_exchange}

    # Build up to 8 clean, valid charts (NEVER `scale`)
    charts: list[dict[str, Any]] = []

    def _add_chart(chart_id: str, label: str, kind: str, series_tids: Sequence[str]) -> None:
        if len(charts) >= C.OPENED_CHARTS:
            return
        valid_s = [
            {"track_id": tid}
            for tid in series_tids
            if tid in declared_tracks
        ][: C.OPENED_SERIES]
        if valid_s:
            charts.append(
                {"chart_id": chart_id, "label": label, "kind": kind, "series": valid_s}
            )

    if primary_sampled is not None:
        _add_chart("sampled-primary", "Sampled concentration", "line", [primary_sampled])
    ph_series = [t for t in ("sampled-pH", "cell-pH") if t in declared_tracks]
    if ph_series:
        _add_chart("ph-trace", "Extracellular and intracellular pH", "line", ph_series)
    if "membrane-voltage" in declared_tracks:
        _add_chart("membrane-voltage-chart", "Membrane potential", "line", ["membrane-voltage"])
    if "rotor-speed" in declared_tracks:
        _add_chart("rotor-speed-chart", "Rotor angular speed", "line", ["rotor-speed"])
    if "rotor-direction" in declared_tracks:
        _add_chart("rotor-direction-chart", "Rotor drive direction", "strip", ["rotor-direction"])
    if "body-speed" in declared_tracks:
        _add_chart("body-speed-chart", "Body swimming speed", "line", ["body-speed"])
    if "stage-volume-scale" in declared_tracks:
        _add_chart("overlap-sigma-chart", "Law A* overlap scale", "line", ["stage-volume-scale"])
    res_concs = [t for t in hints_ctx["res_track_ids"] if t.startswith("reservoir-conc-")]
    if res_concs:
        _add_chart("reservoir-conc-chart", "Reservoir concentrations", "line", res_concs[:4])

    return {
        "says": (
            "Opens on the 3D continuum field, body-medium solute exchange, body trails, "
            "and focal cell card."
        ),
        "opening": opening,
        "charts": charts,
        "camera_presets": presets,
    }


def _prepare_staging_dir(directory: Path) -> tuple[Path, list[Path]]:
    if directory.exists() or directory.is_symlink():
        raise RecordingRefused(f"{directory.name} is there already: nothing is written over")
    building = directory.parent / f".{directory.name}.recording"
    if building.exists() or building.is_symlink():
        raise RecordingRefused(f"{building.name} is there: another recording's, left as it is")
    made: list[Path] = []
    try:
        for folder in reversed(directory.parents):
            if not folder.exists():
                folder.mkdir()
                made.append(folder)
        building.mkdir()
    except BaseException:
        shutil.rmtree(building, ignore_errors=True)
        for folder in reversed(made):
            try:
                folder.rmdir()
            except OSError:
                pass
        raise
    return building, made


def _cleanup_staging_dir(building: Path | None, made: Sequence[Path]) -> None:
    if building is not None:
        shutil.rmtree(building, ignore_errors=True)
    for folder in reversed(made):
        try:
            folder.rmdir()
        except OSError:
            pass


def _finalize_package(
    directory: Path,
    building: Path,
    made: Sequence[Path],
    metadata: ContinuumPackageMetadata,
    source_statement: Mapping[str, Any],
    run_entries: list[dict[str, Any]],
    seen: dict[str, dict[str, Any]],
    needs: list[set[str]],
    hints_ctx: Mapping[str, Any],
    *,
    emit_presentation: bool,
) -> dict[str, Any]:
    required_capabilities = sorted(set.intersection(*needs)) if needs else []
    provenance = {
        **dict(metadata.provenance),
        "recorder": RECORDER,
        "source": dict(source_statement),
    }
    manifest: dict[str, Any] = {
        "format": C.PACKAGE_FORMAT,
        "schema_version": C.SCHEMA_VERSION,
        "level": LEVEL,
        "experiment": rec.plain(dict(metadata.experiment), "metadata.experiment"),
        "subjects": rec.plain(list(metadata.subjects), "metadata.subjects"),
        "parameters": rec.plain(list(metadata.parameters), "metadata.parameters"),
        "runs": run_entries,
        "comparisons": rec.plain(list(metadata.comparisons), "metadata.comparisons"),
        "provenance": rec.plain(provenance, "metadata.provenance"),
        "visibility": metadata.visibility,
        "licence": metadata.licence,
        "required_capabilities": required_capabilities,
        "optional_capabilities": [],
        "created_utc": metadata.created_utc,
    }

    # Check detail against manifest parameters and comparisons across runs
    for entry in run_entries:
        rid = entry["run_id"]
        d_probs = V.detail_problems(seen[rid]["view"], manifest, entry)
        if d_probs:
            said = "; ".join(item["says"] for item in d_probs[:5])
            raise RecordingRefused(f"the detail of {rid!r} is not sound: {said}")
    c_probs = V.comparison_problems(manifest, seen)
    if c_probs:
        said = "; ".join(item["says"] for item in c_probs[:5])
        raise RecordingRefused(f"the package's parameters or comparisons are not sound: {said}")

    # Presentation document
    hints_doc: dict[str, Any] | None = None
    if metadata.presentation_override is not None:
        hints_doc = rec.presentation_document(dict(metadata.presentation_override), manifest, seen)
        manifest["presentation"] = {"file": C.PRESENTATION_FILE}
    elif emit_presentation:
        comp_id = (
            manifest["comparisons"][0]["comparison_id"]
            if manifest["comparisons"]
            and isinstance(manifest["comparisons"][0], dict)
            and "comparison_id" in manifest["comparisons"][0]
            else None
        )
        auto_pres = _auto_presentation(
            hints_ctx, [e["run_id"] for e in run_entries], comparison_id=comp_id
        )
        hints_doc = rec.presentation_document(auto_pres, manifest, seen)
        manifest["presentation"] = {"file": C.PRESENTATION_FILE}

    # Verify JSON nesting & byte size limits before finalizing
    raw_manifest = rec.document(manifest)
    if len(raw_manifest) > C.MANIFEST_LIMIT:
        raise RecordingRefused(
            f"experiment_package.json is {len(raw_manifest):,} bytes, over MANIFEST_LIMIT "
            f"({C.MANIFEST_LIMIT:,})"
        )
    if C.nests_past(raw_manifest.decode("utf-8")):
        raise RecordingRefused("experiment_package.json exceeds DEPTH_LIMIT")
    (building / C.MANIFEST_FILE).write_bytes(raw_manifest)

    if hints_doc is not None:
        raw_pres = rec.document(hints_doc)
        if len(raw_pres) > C.PRESENTATION_LIMIT:
            raise RecordingRefused(
                f"presentation.json is {len(raw_pres):,} bytes, over PRESENTATION_LIMIT "
                f"({C.PRESENTATION_LIMIT:,})"
            )
        (building / C.PRESENTATION_FILE).write_bytes(raw_pres)

    report = V.check(building)
    dropped = [note for note in report["notes"] if note["code"] == "presentation.dropped"]
    problems = list(report["problems"]) + dropped
    if report.get("level") != LEVEL and not problems:
        problems.append({"code": "manifest.level", "says": "the package is not at level source"})
    if problems:
        raise PackageInvalid(problems)

    building.rename(directory)
    return {**report, "folder": directory.name}


# ------------------------------------------------------------------ public recorder & entrypoints


class ContinuumReplayRecorder:
    """Incremental, O(chunk)-RAM Spatial Replay v2 (@3) recorder for continuum_field_exchange@1.

    Streams 3D field chunks directly to staging binary resources under
    ``.<directory.name>.recording/runs/<run_id>/data/arrays[-NNNN].bin`` with running SHA-256
    digests, 8-byte alignment, automatic ``1 GiB`` rollover, and strict ``4 GiB`` projected
    play-level field-cap enforcement. Finalizes atomically after passing
    ``cells.records.spatial_replay_validate.check()``.
    """

    def __init__(
        self,
        directory: str | Path,
        spec: Mapping[str, Any] | Any,
        *,
        metadata: ContinuumPackageMetadata,
        options: ContinuumReplayOptions = DEFAULT_OPTIONS,
        initial_state: Any | None = None,
        initial_context: LiveStepContext | None = None,
        run_manifest_sha256: str | None = None,
        _resource_limit: int | None = None,
    ) -> None:
        self._directory = Path(directory)
        self._metadata = metadata
        self._options = options
        self._finalized = False
        self._aborted = False
        self._building: Path | None = None
        self._made: list[Path] = []
        self._builder: _RunBuilder | None = None

        # Validate metadata and spec BEFORE creating staging directories
        self._source_statement = _validate_metadata(metadata)
        res_limit = C.RESOURCE_LIMIT if _resource_limit is None else int(_resource_limit)
        parsed_preview = _extract_spec_info(spec)
        validated_preview = _validate_options(options, parsed_preview)
        run_id = validated_preview[0]

        self._building, self._made = _prepare_staging_dir(self._directory)
        try:
            self._builder = _RunBuilder(
                self._building / "runs" / run_id,
                spec,
                options,
                self._source_statement,
                run_manifest_sha256=run_manifest_sha256,
                resource_limit=res_limit,
                parsed=parsed_preview,
                validated=validated_preview,
            )
            if initial_state is not None:
                self._builder.record_initial(0.0, initial_state, context=initial_context)
        except BaseException:
            self.abort()
            raise

    def _require_open(self) -> _RunBuilder:
        if self._finalized:
            raise RecordingRefused("recorder has already been finalized")
        if self._aborted or self._builder is None:
            raise RecordingRefused("recorder has been aborted")
        return self._builder

    def record_initial(
        self,
        time_s: float,
        state: Any,
        *,
        context: LiveStepContext | None = None,
        field_readout: Any | None = None,
        observations: Any | None = None,
        controls: Any | None = None,
    ) -> None:
        """Record the t=0 initial sample across all streams (called once before stepping)."""
        builder = self._require_open()
        try:
            builder.record_initial(
                time_s,
                state,
                context=context,
                field_readout=field_readout,
                observations=observations,
                controls=controls,
            )
        except BaseException:
            self.abort()
            raise

    def record_live_segment(
        self, segment: Any, *, context: LiveStepContext | None = None
    ) -> None:
        """Ingest one ``LiveMotorSession.advance_to`` / ``advance_by`` result."""
        builder = self._require_open()
        try:
            builder.record_live_segment(segment, context=context)
        except BaseException:
            self.abort()
            raise

    def record_live_control_event(
        self,
        time_s: float,
        *,
        control_snapshot: Any | None = None,
        port_snapshot: Any | None = None,
        cell_orientations_so3: Mapping[str, np.ndarray] | None = None,
        cell_quaternions_xyzw: Mapping[str, Sequence[float]] | None = None,
        propulsion: Mapping[str, Any] | None = None,
        rotor_speeds_rad_s: Mapping[str, float] | None = None,
    ) -> None:
        """Record an explicit control or boundary-mapping update staged at ``time_s``.

        Note: ``port_snapshot`` updates stage the right-limit position for a subsequent segment
        and are refused at ``finalize()`` if no subsequent segment follows (``time_s == end_s``).
        """
        builder = self._require_open()
        try:
            builder.record_live_control_event(
                time_s,
                control_snapshot=control_snapshot,
                port_snapshot=port_snapshot,
                cell_orientations_so3=cell_orientations_so3,
                cell_quaternions_xyzw=cell_quaternions_xyzw,
                propulsion=propulsion,
                rotor_speeds_rad_s=rotor_speeds_rad_s,
            )
        except BaseException:
            self.abort()
            raise

    def record_window(
        self, window: Any, *, contexts: Mapping[float, LiveStepContext] | None = None
    ) -> None:
        """Ingest one offline window from ``iter_windows`` or a full ``runner.run`` result."""
        builder = self._require_open()
        try:
            builder.record_window(window, contexts=contexts)
        except BaseException:
            self.abort()
            raise

    def finalize(self) -> dict[str, Any]:
        """Flush buffers, emit all @3 documents, run ``V.check()``, and rename atomically."""
        builder = self._require_open()
        assert self._building is not None
        try:
            run_entry, seen_entry, req_caps, hints_ctx = builder.build_run()
            report = _finalize_package(
                self._directory,
                self._building,
                self._made,
                self._metadata,
                self._source_statement,
                [run_entry],
                {run_entry["run_id"]: seen_entry},
                [set(req_caps)],
                hints_ctx,
                emit_presentation=self._options.emit_presentation,
            )
            self._finalized = True
            return report
        except BaseException:
            self.abort()
            raise

    def abort(self) -> None:
        """Close open file handles and remove the staging directory and empty parents we made."""
        if self._aborted or self._finalized:
            return
        self._aborted = True
        if self._builder is not None:
            self._builder.close()
        _cleanup_staging_dir(self._building, self._made)
        self._building = None

    def __enter__(self) -> ContinuumReplayRecorder:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None or not self._finalized:
            self.abort()


def _iter_results(windows_or_result: Any | Iterable[Any]) -> Iterable[Any]:
    if hasattr(windows_or_result, "history") and hasattr(windows_or_result, "times"):
        return (windows_or_result,)
    return windows_or_result


def export_continuum_replay(
    directory: str | Path,
    spec: Mapping[str, Any] | Any,
    windows_or_result: Any | Iterable[Any],
    *,
    metadata: ContinuumPackageMetadata,
    options: ContinuumReplayOptions = DEFAULT_OPTIONS,
    contexts: Mapping[float, LiveStepContext] | None = None,
    run_manifest_sha256: str | None = None,
    _resource_limit: int | None = None,
) -> dict[str, Any]:
    """Export an offline ``runner.run`` / ``iter_windows`` trajectory to a checked @3 package."""
    with ContinuumReplayRecorder(
        directory,
        spec,
        metadata=metadata,
        options=options,
        run_manifest_sha256=run_manifest_sha256,
        _resource_limit=_resource_limit,
    ) as recorder:
        for window in _iter_results(windows_or_result):
            recorder.record_window(window, contexts=contexts)
        return recorder.finalize()


def export_continuum_comparison(
    directory: str | Path,
    arms: Sequence[tuple[ContinuumReplayOptions, Mapping[str, Any] | Any, Any | Iterable[Any]]],
    *,
    metadata: ContinuumPackageMetadata,
    _resource_limit: int | None = None,
) -> dict[str, Any]:
    """Export a multi-run/comparison ``@3`` package sharing one manifest and presentation."""
    if not arms:
        raise RecordingRefused("export_continuum_comparison requires at least one arm")
    target = Path(directory)
    source_statement = _validate_metadata(metadata)
    res_limit = C.RESOURCE_LIMIT if _resource_limit is None else int(_resource_limit)

    seen_run_ids: set[str] = set()
    prepared_arms: list[
        tuple[
            ContinuumReplayOptions,
            Any,
            Any,
            _ParsedContinuumSpec,
            tuple[str, str, tuple[str, ...]],
        ]
    ] = []
    for opt, spec, windows_or_result in arms:
        parsed_preview = _extract_spec_info(spec)
        validated_preview = _validate_options(opt, parsed_preview)
        rid = validated_preview[0]
        if rid in seen_run_ids:
            raise RecordingRefused(f"duplicate run_id {rid!r} across comparison arms")
        seen_run_ids.add(rid)
        prepared_arms.append((opt, spec, windows_or_result, parsed_preview, validated_preview))

    building, made = _prepare_staging_dir(target)
    builders: list[_RunBuilder] = []
    try:
        run_entries: list[dict[str, Any]] = []
        seen: dict[str, dict[str, Any]] = {}
        needs: list[set[str]] = []
        first_hints: Mapping[str, Any] | None = None
        emit_pres = False
        for opt, spec, windows_or_result, parsed_arm, validated_arm in prepared_arms:
            builder = _RunBuilder(
                building / "runs" / opt.run_id,
                spec,
                opt,
                source_statement,
                resource_limit=res_limit,
                parsed=parsed_arm,
                validated=validated_arm,
            )
            builders.append(builder)
            for window in _iter_results(windows_or_result):
                builder.record_window(window)
            run_entry, seen_entry, req_caps, hints_ctx = builder.build_run()
            run_entries.append(run_entry)
            seen[run_entry["run_id"]] = seen_entry
            needs.append(set(req_caps))
            if first_hints is None:
                first_hints = hints_ctx
            emit_pres = emit_pres or opt.emit_presentation
        assert first_hints is not None
        return _finalize_package(
            target,
            building,
            made,
            metadata,
            source_statement,
            run_entries,
            seen,
            needs,
            first_hints,
            emit_presentation=emit_pres,
        )
    except BaseException:
        for b in builders:
            b.close()
        _cleanup_staging_dir(building, made)
        raise
