"""Unified 4-tier GPU recording policy, rotor phase accumulator, and two-pass hero replay.

Provides the project-agnostic recording and deterministic escalation engine shared across all
Cells models and execution backends (``vector_windows``, scalar ``windows``, or custom/CUDA
batch runners):

1. **Four-tier ``RecordingPolicy`` (with ``recording="off" | "viz" | "full"`` aliases):**
   - ``tier="endpoint"`` (alias ``recording="off"`` when explicitly chosen as endpoint): final
     state + compact events/refusal snapshots only, zero per-frame trajectory storage; omitted
     ledger checks are always explicitly flagged as unmeasured in provenance/metadata.
   - ``tier="study"`` (canonical production sweep default; ``recording="off"`` maps here):
     endpoint + integrated reaction/cycle extents + device-check maxima/reserves, zero per-frame
     trajectory storage or extra D2H transfers.
   - ``tier="viz"`` (alias ``recording="viz"``): ``study`` (or ``endpoint`` via ``base_tier``)
     plus decimated ``viz_stride`` / ``viz_hz`` over a compact ``viz_channels`` / ``channel_mask``
     subset, compact discrete switch/event timestamps, and optional statically-gated device
     unwrapped rotor phase & body counter-roll accumulation.
   - ``tier="forensic"`` (alias ``recording="full"``): full observation-row recording for
     refinement convergence audits and deep debugging (matching legacy callers).

2. **Two-pass deterministic hero escalation (``replay_selected_worlds`` / ``replay_hero``):**
   - Pass 1 runs the full ``B``-world ensemble at peak throughput under ``tier="study"`` or
     ``tier="endpoint"``.
   - Caller selects hero worlds via explicit IDs/indices or ``select_heroes(pass1_result)``.
   - Pass 2 deterministically re-runs ONLY those selected hero worlds from their exact initial
     checkpoints/controls under ``tier="viz"`` or ``tier="forensic"``, and verifies strict
     endpoint parity (default bitwise ``0.0``) before returning, failing closed with
     ``EndpointParityError`` (a ``NumericalError`` / ``RuntimeError``) on any drift.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from time import perf_counter
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

import numpy as np

from cells.definitions.specs import ConfigError, digest, is_parsed_spec
from cells.execution.errors import NumericalError
from cells.records.gpu_spatial_replay import (
    BodyModelBinding,
    DiscreteSwitchEvent,
    ModelVizSchema,
    PopulationSchema,
    RotorMountSpec,
    VizChannelSpec,
)

__all__ = [
    "BASE_TIERS",
    "DEFAULT_SWEEP_POLICY",
    "RECORDING_MODES",
    "RECORDING_TIERS",
    "RECORDING_TO_TIER",
    "TIER_TO_RECORDING",
    "BodyModelBinding",
    "DiscreteSwitchEvent",
    "EndpointParityError",
    "EndpointParityReport",
    "HeroReplayResult",
    "ModelVizSchema",
    "PopulationSchema",
    "RecordingConfig",
    "RecordingPolicy",
    "RefusalSnapshot",
    "RotorMountSpec",
    "RotorPhaseState",
    "VizChannelSpec",
    "VizTrajectory",
    "VizWindowChunk",
    "build_state_viz_extractor",
    "concat_viz_chunks",
    "initial_rotor_phase_state",
    "make_rotor_omega_fn",
    "replay_hero",
    "replay_selected_worlds",
    "resolve_recording_policy",
    "stokes_counter_roll_omega",
    "trapezoidal_rotor_step",
    "verify_endpoint_parity",
]

RECORDING_TIERS = ("endpoint", "study", "viz", "forensic")
RECORDING_MODES = ("off", "viz", "full")
BASE_TIERS = ("study", "endpoint")

RECORDING_TO_TIER = {
    "off": "study",
    "viz": "viz",
    "full": "forensic",
}
TIER_TO_RECORDING = {
    "endpoint": "off",
    "study": "off",
    "viz": "viz",
    "forensic": "full",
}


def _coerce_viz_channels(value: Any) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigError("viz_channels must be a non-empty sequence of channel names")
    return tuple(value)


def _check_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ConfigError(f"{name} must be a positive integer, got {value!r}")
    return value


def _check_positive_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ConfigError(f"{name} must be a finite positive number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ConfigError(f"{name} must be a finite positive number, got {value!r}")
    return out


@dataclass(frozen=True)
class RecordingPolicy:
    """Validated 4-tier recording policy with ``recording="off" | "viz" | "full"`` aliases.

    Can be constructed with either ``tier=...`` or ``recording=...`` (or both if consistent).
    Omitting both selects ``tier="study"`` (``recording="off"``), the canonical zero-overhead
    scientific sweep tier.
    """

    tier: Literal["endpoint", "study", "viz", "forensic"] | None = None
    recording: Literal["off", "viz", "full"] | None = None
    base_tier: Literal["study", "endpoint"] = "study"
    viz_stride: int | None = None
    viz_hz: float | None = None
    viz_channels: tuple[str, ...] | None = None
    channel_mask: Mapping[str, bool] | int | None = None
    accumulate_rotor_phases: bool = False
    capture_discrete_events: bool = True
    max_discrete_events_per_window: int = 32
    capture_refusal_snapshot: bool = True
    async_d2h: bool = True

    def __post_init__(self) -> None:
        raw_tier = self.tier
        raw_rec = self.recording
        if raw_tier is None and raw_rec is None:
            resolved_tier = "study"
            resolved_rec = "off"
        elif raw_tier is None:
            if type(raw_rec) is not str or raw_rec not in RECORDING_MODES:
                raise ConfigError(
                    f"recording must be one of {RECORDING_MODES}, got {raw_rec!r}"
                )
            resolved_rec = raw_rec
            resolved_tier = RECORDING_TO_TIER[raw_rec]
        elif raw_rec is None:
            if type(raw_tier) is not str or raw_tier not in RECORDING_TIERS:
                raise ConfigError(
                    f"tier must be one of {RECORDING_TIERS}, got {raw_tier!r}"
                )
            resolved_tier = raw_tier
            resolved_rec = TIER_TO_RECORDING[raw_tier]
        else:
            if type(raw_tier) is not str or raw_tier not in RECORDING_TIERS:
                raise ConfigError(
                    f"tier must be one of {RECORDING_TIERS}, got {raw_tier!r}"
                )
            if type(raw_rec) is not str or raw_rec not in RECORDING_MODES:
                raise ConfigError(
                    f"recording must be one of {RECORDING_MODES}, got {raw_rec!r}"
                )
            if TIER_TO_RECORDING[raw_tier] != raw_rec:
                raise ConfigError(
                    f"Conflicting tier={raw_tier!r} and recording={raw_rec!r}: "
                    f"tier={raw_tier!r} corresponds to recording={TIER_TO_RECORDING[raw_tier]!r}"
                )
            resolved_tier = raw_tier
            resolved_rec = raw_rec

        object.__setattr__(self, "tier", resolved_tier)
        object.__setattr__(self, "recording", resolved_rec)

        if type(self.base_tier) is not str or self.base_tier not in BASE_TIERS:
            raise ConfigError(f"base_tier must be one of {BASE_TIERS}, got {self.base_tier!r}")
        if resolved_tier in ("study", "forensic") and self.base_tier != "study":
            raise ConfigError(
                f"base_tier={self.base_tier!r} is incompatible with tier={resolved_tier!r}"
            )
        if resolved_tier == "endpoint":
            object.__setattr__(self, "base_tier", "endpoint")

        for flag_name in (
            "accumulate_rotor_phases",
            "capture_discrete_events",
            "capture_refusal_snapshot",
            "async_d2h",
        ):
            if type(getattr(self, flag_name)) is not bool:
                raise ConfigError(f"{flag_name} must be a bool")

        _check_positive_int(self.max_discrete_events_per_window, "max_discrete_events_per_window")

        # Validate viz cadence options
        if self.viz_stride is not None:
            _check_positive_int(self.viz_stride, "viz_stride")
            if resolved_tier != "viz":
                raise ConfigError(
                    f"viz_stride is only valid with recording='viz' / tier='viz' "
                    f"(got tier={resolved_tier!r}, recording={resolved_rec!r})"
                )
        if self.viz_hz is not None:
            hz = _check_positive_float(self.viz_hz, "viz_hz")
            object.__setattr__(self, "viz_hz", hz)
            if resolved_tier != "viz":
                raise ConfigError(
                    f"viz_hz is only valid with recording='viz' / tier='viz' "
                    f"(got tier={resolved_tier!r}, recording={resolved_rec!r})"
                )

        # Validate viz_channels
        normalized_channels: tuple[str, ...] | None = None
        if self.viz_channels is not None:
            if resolved_tier != "viz":
                raise ConfigError(
                    f"viz_channels is only valid with recording='viz' / tier='viz' "
                    f"(got tier={resolved_tier!r}, recording={resolved_rec!r})"
                )
            if isinstance(self.viz_channels, (str, bytes)) or not isinstance(
                self.viz_channels, Sequence
            ):
                raise ConfigError("viz_channels must be a non-empty sequence of channel names")
            items = tuple(self.viz_channels)
            if not items or any(type(c) is not str or not c.strip() for c in items):
                raise ConfigError("viz_channels must contain non-empty string channel names")
            if len(set(items)) != len(items):
                raise ConfigError(f"viz_channels contains duplicate entries: {items!r}")
            normalized_channels = items
            object.__setattr__(self, "viz_channels", normalized_channels)

        # Validate channel_mask
        if self.channel_mask is not None:
            if resolved_tier != "viz":
                raise ConfigError(
                    f"channel_mask is only valid with recording='viz' / tier='viz' "
                    f"(got tier={resolved_tier!r}, recording={resolved_rec!r})"
                )
            if type(self.channel_mask) is int:
                if self.channel_mask <= 0:
                    raise ConfigError(
                        "Integer channel_mask must be a positive bitmask, "
                        f"got {self.channel_mask!r}"
                    )
            elif isinstance(self.channel_mask, Mapping):
                if not self.channel_mask:
                    raise ConfigError("Mapping channel_mask cannot be empty")
                clean_mask: dict[str, bool] = {}
                for k, v in self.channel_mask.items():
                    if type(k) is not str or not k.strip():
                        raise ConfigError(f"channel_mask key must be a non-empty string, got {k!r}")
                    if type(v) is not bool:
                        raise ConfigError(
                            f"channel_mask[{k!r}] must be a bool, got {type(v).__name__}"
                        )
                    clean_mask[k] = v
                if not any(clean_mask.values()):
                    raise ConfigError("channel_mask must enable at least one channel")
                if normalized_channels is not None:
                    disabled_conflict = [
                        c for c in normalized_channels if clean_mask.get(c) is False
                    ]
                    extra_enabled = [
                        c for c, on in clean_mask.items() if on and c not in normalized_channels
                    ]
                    if disabled_conflict or extra_enabled:
                        raise ConfigError(
                            f"Conflicting viz_channels={normalized_channels!r} and "
                            f"channel_mask={clean_mask!r}"
                        )
                object.__setattr__(self, "channel_mask", MappingProxyType(clean_mask))
            else:
                raise ConfigError(
                    "channel_mask must be a Mapping[str, bool] or positive int bitmask"
                )

        if self.accumulate_rotor_phases and resolved_tier in ("endpoint", "study"):
            raise ConfigError(
                "accumulate_rotor_phases=True is refused under recording='off' "
                "(tier='endpoint' or 'study') to guarantee zero device state/FLOP cost"
            )

    def __hash__(self) -> int:
        mask_key: Any = self.channel_mask
        if isinstance(mask_key, Mapping):
            mask_key = tuple(sorted(mask_key.items()))
        return hash(
            (
                self.tier,
                self.recording,
                self.base_tier,
                self.viz_stride,
                self.viz_hz,
                self.viz_channels,
                mask_key,
                self.accumulate_rotor_phases,
                self.capture_discrete_events,
                self.max_discrete_events_per_window,
                self.capture_refusal_snapshot,
                self.async_d2h,
            )
        )

    @property
    def checks_enabled(self) -> bool:
        """Whether full device ledger/dissipation checks run under this policy."""
        if self.tier == "endpoint":
            return False
        if self.tier == "viz":
            return self.base_tier == "study"
        return True

    @property
    def is_zero_frame(self) -> bool:
        """True for zero-frame-storage tiers (``endpoint`` and ``study`` / ``recording='off'``)."""
        return self.tier in ("endpoint", "study")

    def resolve_stride(self, dt: float) -> int:
        """Resolve exact integer decimation stride for step size ``dt`` (seconds), fail-closed."""
        if self.tier != "viz":
            return 0
        dt_val = _check_positive_float(dt, "dt")
        if self.viz_stride is not None and self.viz_hz is not None:
            denom = self.viz_hz * dt_val
            if denom == 0.0:
                raise ConfigError(
                    f"viz_hz={self.viz_hz!r} with dt={dt_val!r} underflows to infinite stride"
                )
            raw = 1.0 / denom
            if not math.isfinite(raw):
                raise ConfigError(
                    f"viz_hz={self.viz_hz!r} with dt={dt_val!r} overflows integer stride"
                )
            if abs(raw - float(self.viz_stride)) > 1e-6 * max(1.0, float(self.viz_stride)):
                raise ConfigError(
                    f"Conflicting viz_stride={self.viz_stride} and viz_hz={self.viz_hz} "
                    f"for dt={dt_val:g} s (viz_hz implies stride {raw:.6g})"
                )
            return int(self.viz_stride)
        if self.viz_stride is not None:
            return int(self.viz_stride)
        if self.viz_hz is not None:
            denom = self.viz_hz * dt_val
            if denom == 0.0:
                raise ConfigError(
                    f"viz_hz={self.viz_hz!r} with dt={dt_val!r} underflows to infinite stride"
                )
            raw = 1.0 / denom
            if not math.isfinite(raw) or raw > float(2**62):
                raise ConfigError(
                    f"viz_hz={self.viz_hz!r} with dt={dt_val!r} overflows integer stride"
                )
            if raw < 1.0 - 1e-9:
                raise ConfigError(
                    f"viz_hz={self.viz_hz:g} Hz exceeds simulation step frequency "
                    f"{1.0 / dt_val:g} Hz (dt={dt_val:g} s)"
                )
            return max(1, int(round(raw)))
        return 1

    def resolve_channels(self, available_channels: Sequence[str]) -> tuple[str, ...]:
        """Validate and resolve selected viz channels against ``available_channels``."""
        avail = tuple(available_channels)
        avail_set = set(avail)
        if self.tier != "viz":
            return ()
        if not avail:
            raise ConfigError("Model declares no available channels for recording='viz'")

        selected_from_list: tuple[str, ...] | None = None
        if self.viz_channels is not None:
            unknown = [c for c in self.viz_channels if c not in avail_set]
            if unknown:
                raise ConfigError(
                    f"Unknown viz_channels {unknown!r}; available channels are {avail!r}"
                )
            selected_from_list = self.viz_channels

        selected_from_mask: tuple[str, ...] | None = None
        if self.channel_mask is not None:
            if type(self.channel_mask) is int:
                limit = 1 << len(avail)
                if self.channel_mask >= limit:
                    raise ConfigError(
                        f"channel_mask bitmask {self.channel_mask:#x} sets bit(s) beyond "
                        f"{len(avail)} available channels {avail!r}"
                    )
                selected_from_mask = tuple(
                    c for i, c in enumerate(avail) if (self.channel_mask >> i) & 1
                )
            else:
                unknown = [c for c in self.channel_mask if c not in avail_set]
                if unknown:
                    raise ConfigError(
                        f"Unknown channel_mask key(s) {unknown!r}; available channels are {avail!r}"
                    )
                selected_from_mask = tuple(c for c in avail if self.channel_mask.get(c, False))
            if not selected_from_mask:
                raise ConfigError("channel_mask selects zero available channels")

        if selected_from_list is not None and selected_from_mask is not None:
            if set(selected_from_list) != set(selected_from_mask):
                raise ConfigError(
                    f"Conflicting viz_channels={selected_from_list!r} and "
                    f"channel_mask selection={selected_from_mask!r}"
                )
            return selected_from_list
        if selected_from_list is not None:
            return selected_from_list
        if selected_from_mask is not None:
            return selected_from_mask
        return avail

    def provenance_summary(
        self,
        device_checks: Sequence[str] = (),
        *,
        dt: float | None = None,
        selected_channels: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Machine-readable recording provenance; explicitly flags omitted ledger checks."""
        stride = None
        eff_hz = self.viz_hz
        if self.tier == "viz" and dt is not None:
            stride = self.resolve_stride(dt)
            eff_hz = 1.0 / (stride * float(dt))
        ledgers_measured = self.checks_enabled
        unmeasured = () if ledgers_measured else tuple(device_checks)
        out: dict[str, Any] = {
            "tier": self.tier,
            "recording": self.recording,
            "base_tier": self.base_tier,
            "ledgers_measured": ledgers_measured,
            "unmeasured_checks": list(unmeasured),
            "frame_storage": (
                "none"
                if self.is_zero_frame
                else ("decimated_viz" if self.tier == "viz" else "full")
            ),
            "viz_stride": stride if stride is not None else self.viz_stride,
            "viz_hz": eff_hz,
            "viz_channels": (
                list(selected_channels)
                if selected_channels is not None
                else (None if self.viz_channels is None else list(self.viz_channels))
            ),
            "accumulate_rotor_phases": self.accumulate_rotor_phases,
            "capture_discrete_events": self.capture_discrete_events and not self.is_zero_frame,
            "capture_refusal_snapshot": self.capture_refusal_snapshot,
            "async_d2h": self.async_d2h,
        }
        if not ledgers_measured:
            out["provenance_notice"] = (
                "Ledger device checks were omitted in endpoint discovery tier; "
                "re-run under tier='study', 'viz' (base_tier='study'), or 'forensic' "
                "for checked conservation/ledger verdicts."
            )
        return out

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "tier": self.tier,
            "recording": self.recording,
            "base_tier": self.base_tier,
        }
        if self.viz_stride is not None:
            out["viz_stride"] = self.viz_stride
        if self.viz_hz is not None:
            out["viz_hz"] = self.viz_hz
        if self.viz_channels is not None:
            out["viz_channels"] = list(self.viz_channels)
        if self.channel_mask is not None:
            out["channel_mask"] = (
                self.channel_mask
                if type(self.channel_mask) is int
                else dict(self.channel_mask)
            )
        if self.accumulate_rotor_phases:
            out["accumulate_rotor_phases"] = True
        if not self.capture_discrete_events:
            out["capture_discrete_events"] = False
        if self.max_discrete_events_per_window != 32:
            out["max_discrete_events_per_window"] = self.max_discrete_events_per_window
        if not self.capture_refusal_snapshot:
            out["capture_refusal_snapshot"] = False
        if not self.async_d2h:
            out["async_d2h"] = False
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RecordingPolicy:
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise ConfigError("Expected a RecordingPolicy or mapping")
        kwargs = dict(data)
        allowed = {f.name for f in fields(cls)}
        unknown = sorted(set(kwargs) - allowed)
        if unknown:
            raise ConfigError(f"Unknown RecordingPolicy field(s): {unknown!r}")
        if "viz_channels" in kwargs and kwargs["viz_channels"] is not None:
            kwargs["viz_channels"] = _coerce_viz_channels(kwargs["viz_channels"])
        return cls(**kwargs)


RecordingConfig = RecordingPolicy
DEFAULT_SWEEP_POLICY = RecordingPolicy(tier="study")


def resolve_recording_policy(
    *,
    recording_policy: RecordingPolicy | Mapping[str, Any] | None = None,
    recording: str | None = None,
    tier: str | None = None,
    base_tier: str | None = None,
    viz_stride: int | None = None,
    viz_hz: float | None = None,
    viz_channels: Sequence[str] | None = None,
    channel_mask: Mapping[str, bool] | int | None = None,
    accumulate_rotor_phases: bool = False,
    default_if_none: RecordingPolicy | None = None,
) -> RecordingPolicy | None:
    """Resolve explicit keyword arguments into a validated ``RecordingPolicy`` (or ``None``)."""
    has_kwargs = any(
        x is not None
        for x in (recording, tier, base_tier, viz_stride, viz_hz, viz_channels, channel_mask)
    ) or bool(accumulate_rotor_phases)
    if recording_policy is not None:
        if has_kwargs:
            raise ConfigError(
                "Pass either recording_policy or individual recording/tier/viz_* keyword "
                "arguments, not both"
            )
        return RecordingPolicy.from_dict(recording_policy)
    if not has_kwargs:
        return default_if_none
    return RecordingPolicy(
        tier=tier,  # type: ignore[arg-type]
        recording=recording,  # type: ignore[arg-type]
        base_tier="study" if base_tier is None else base_tier,  # type: ignore[arg-type]
        viz_stride=viz_stride,
        viz_hz=viz_hz,
        viz_channels=_coerce_viz_channels(viz_channels),
        channel_mask=channel_mask,
        accumulate_rotor_phases=accumulate_rotor_phases,
    )


# ------------------------------------------------------------------ rotor phase & viz helpers


class RotorPhaseState(NamedTuple):
    """Unwrapped rotor shaft phases and body counter-roll carried inside device windows.

    Statically omitted (zero state, zero FLOPs) whenever ``accumulate_rotor_phases=False``.
    """

    rotor_phases_rad: Any  # [..., n_rotors] float64 unwrapped rad
    body_roll_rad: Any  # [...] float64 unwrapped rad
    prev_rotor_omega: Any  # [..., n_rotors] float64 rad/s
    prev_roll_omega: Any  # [...] float64 rad/s


def stokes_counter_roll_omega(rotor_omega: Any, coupling: Any) -> Any:
    """Torque-free Stokes-flow body counter-roll angular velocity ``-sum_k c_k omega_k``.

    For hydrodynamic drag coefficients ``gamma_body`` and ``gamma_fil_k``, the torque-balance
    coupling is ``c_k = gamma_fil_k / (gamma_body + sum_j gamma_fil_j)``.
    Works on both JAX and NumPy arrays.
    """
    prod = rotor_omega * coupling
    if isinstance(prod, np.ndarray):
        return -np.sum(prod, axis=-1)
    import jax.numpy as jnp

    return -jnp.sum(prod, axis=-1)


@dataclass(frozen=True)
class _RotorOmegaWrapper:
    """Hashable callable wrapper for rotor angular velocities & optional Stokes counter-roll."""

    omega_extractor: Callable[..., Any]
    coupling: tuple[float, ...] | None = None

    def __call__(self, state: Any, control: Any, params: Any, active: Any) -> tuple[Any, Any]:
        out = self.omega_extractor(state, control, params, active)
        if isinstance(out, tuple) and len(out) == 2:
            return out[0], out[1]
        omega = out
        if self.coupling is None:
            if isinstance(omega, np.ndarray):
                return omega, np.zeros(omega.shape[:-1], dtype=omega.dtype)
            import jax.numpy as jnp

            return omega, jnp.zeros(omega.shape[:-1], dtype=omega.dtype)
        return omega, stokes_counter_roll_omega(omega, np.asarray(self.coupling, dtype=np.float64))


def make_rotor_omega_fn(
    omega_extractor: Callable[..., Any],
    *,
    counter_roll_coupling: Sequence[float] | np.ndarray | None = None,
) -> Callable[..., tuple[Any, Any]]:
    """Wrap a rotor angular velocity hook into canonical ``(omega[n_rotors], roll_omega)``.

    If ``omega_extractor(state, control, params, active)`` already returns a 2-tuple
    ``(omega, roll_omega)``, it is passed through directly. If it returns only ``omega``,
    ``roll_omega`` is computed via ``stokes_counter_roll_omega(omega, coupling)`` (defaulting
    to zero if ``counter_roll_coupling`` is ``None``).
    """
    coupling_tuple = (
        None
        if counter_roll_coupling is None
        else tuple(float(x) for x in np.asarray(counter_roll_coupling, dtype=np.float64).ravel())
    )
    return _RotorOmegaWrapper(omega_extractor=omega_extractor, coupling=coupling_tuple)


def initial_rotor_phase_state(
    omega0: Any,
    roll_omega0: Any,
    *,
    initial_phases: Any = None,
    initial_roll: Any = None,
) -> RotorPhaseState:
    """Create initial ``RotorPhaseState`` with exact initial angular velocities."""
    if isinstance(omega0, np.ndarray):
        phases = (
            np.zeros_like(omega0, dtype=np.float64)
            if initial_phases is None
            else np.asarray(initial_phases, dtype=np.float64)
        )
        roll = (
            np.zeros_like(roll_omega0, dtype=np.float64)
            if initial_roll is None
            else np.asarray(initial_roll, dtype=np.float64)
        )
        return RotorPhaseState(
            phases,
            roll,
            np.asarray(omega0, dtype=np.float64),
            np.asarray(roll_omega0, dtype=np.float64),
        )
    import jax.numpy as jnp

    phases = (
        jnp.zeros_like(omega0, dtype=jnp.float64)
        if initial_phases is None
        else jnp.asarray(initial_phases, dtype=jnp.float64)
    )
    roll = (
        jnp.zeros_like(roll_omega0, dtype=jnp.float64)
        if initial_roll is None
        else jnp.asarray(initial_roll, dtype=jnp.float64)
    )
    return RotorPhaseState(
        phases,
        roll,
        jnp.asarray(omega0, dtype=jnp.float64),
        jnp.asarray(roll_omega0, dtype=jnp.float64),
    )


def trapezoidal_rotor_step(
    rotor_state: RotorPhaseState,
    omega_new: Any,
    roll_omega_new: Any,
    dt: Any,
    accept: Any,
) -> RotorPhaseState:
    """One masked trapezoidal quadrature step for unwrapped rotor phases & body counter-roll."""
    import jax.numpy as jnp

    half_dt = 0.5 * dt
    dt_exp = half_dt.reshape(half_dt.shape + (1,) * (omega_new.ndim - half_dt.ndim))
    acc_exp = accept.reshape(accept.shape + (1,) * (omega_new.ndim - accept.ndim))
    d_phase = (rotor_state.prev_rotor_omega + omega_new) * dt_exp
    d_roll = (rotor_state.prev_roll_omega + roll_omega_new) * half_dt
    next_phases = jnp.where(
        acc_exp, rotor_state.rotor_phases_rad + d_phase, rotor_state.rotor_phases_rad
    )
    next_roll = jnp.where(accept, rotor_state.body_roll_rad + d_roll, rotor_state.body_roll_rad)
    next_omega = jnp.where(acc_exp, omega_new, rotor_state.prev_rotor_omega)
    next_roll_omega = jnp.where(accept, roll_omega_new, rotor_state.prev_roll_omega)
    return RotorPhaseState(next_phases, next_roll, next_omega, next_roll_omega)


@dataclass(frozen=True)
class _StateFieldVizExtractor:
    """Hashable static channel extractor mapping declared viz channel names to state fields."""

    pairs: tuple[tuple[str, str], ...]

    def __call__(self, state: Any, control: Any, params: Any, active: Any) -> dict[str, Any]:
        return {name: getattr(state, target) for name, target in self.pairs}

    def extract_host_batch(self, states: Sequence[Any]) -> dict[str, np.ndarray]:
        return {
            name: np.stack([np.asarray(getattr(st, target)) for st in states], axis=0)
            for name, target in self.pairs
        }


def build_state_viz_extractor(
    model: Any,
    selected_channels: Sequence[str],
    *,
    schema: ModelVizSchema | None = None,
) -> Callable[[Any, Any, Any, Any], dict[str, Any]]:
    """Build a hashable static pure-JAX channel extractor for ``selected_channels`` on ``model``."""
    state_fields = set(getattr(getattr(model, "STATE_TYPE", None), "_fields", ()))
    ch_map = schema.channel_map() if schema is not None else {}
    field_lookup: list[tuple[str, str]] = []
    for name in selected_channels:
        spec = ch_map.get(name)
        target = spec.state_field if (spec is not None and spec.state_field) else name
        if target not in state_fields:
            raise ConfigError(
                f"Channel {name!r} maps to state field {target!r}, which is not in "
                f"model.STATE_TYPE ({sorted(state_fields)}); supply an explicit viz_extractor"
            )
        field_lookup.append((name, target))
    return _StateFieldVizExtractor(pairs=tuple(field_lookup))


# ------------------------------------------------------------------ telemetry & refusal records


@dataclass(frozen=True)
class RefusalSnapshot:
    """Failure-instant state and diagnostic snapshot captured on ``WorldRefusal``."""

    world_id: int
    tier: str
    refusal: Any
    last_accepted_step_index: int
    last_accepted_time_s: float
    last_accepted_state: Any
    diagnostics: Mapping[str, float]
    ledgers_measured: bool


@dataclass(frozen=True)
class VizWindowChunk:
    """Compact decimated host telemetry chunk emitted per window under ``tier='viz'``."""

    window_index: int
    world_ids: tuple[int, ...]
    times: np.ndarray  # [F] when uniform across worlds, else [F, B]
    step_indices: np.ndarray  # [F] or [F, B]
    valid: np.ndarray  # [F, B] uint8
    channels: Mapping[str, np.ndarray]  # name -> [F, B, ...]
    rotor_phases_rad: np.ndarray | None = None  # [F, B, n_rotors]
    body_roll_rad: np.ndarray | None = None  # [F, B]
    rotor_phase_origin: Literal["simulated", "reconstructed"] = "simulated"
    discrete_events: tuple[DiscreteSwitchEvent, ...] = ()
    discrete_event_overflow: int = 0
    transfer_bytes: int = 0
    simulation_end_time_s: float | None = None
    horizon_steps: int | None = None

    @property
    def has_discrete_event_overflow(self) -> bool:
        return self.discrete_event_overflow > 0


@dataclass(frozen=True)
class VizTrajectory:
    """Concatenated host telemetry across all windows of a ``tier='viz'`` run."""

    world_ids: tuple[int, ...]
    times: np.ndarray
    step_indices: np.ndarray
    valid: np.ndarray
    channels: Mapping[str, np.ndarray]
    rotor_phases_rad: np.ndarray | None = None
    body_roll_rad: np.ndarray | None = None
    rotor_phase_origin: Literal["simulated", "reconstructed"] = "simulated"
    discrete_events: tuple[DiscreteSwitchEvent, ...] = ()
    discrete_event_overflow: int = 0
    total_transfer_bytes: int = 0
    simulation_end_time_s: float | None = None
    horizon_steps: int | None = None

    @property
    def frame_count(self) -> int:
        return int(self.times.shape[0])

    @property
    def has_discrete_event_overflow(self) -> bool:
        return self.discrete_event_overflow > 0


def concat_viz_chunks(chunks: Sequence[VizWindowChunk]) -> VizTrajectory | None:
    """Concatenate per-window ``VizWindowChunk`` records into a single ``VizTrajectory``."""
    nonempty = [c for c in chunks if c.times.shape[0] > 0]
    all_events = tuple(ev for c in chunks for ev in c.discrete_events)
    total_overflow = sum(int(c.discrete_event_overflow) for c in chunks)
    total_bytes = sum(int(c.transfer_bytes) for c in chunks)
    sim_ends = [
        float(c.simulation_end_time_s) for c in chunks if c.simulation_end_time_s is not None
    ]
    sim_end_s = max(sim_ends) if sim_ends else None
    h_steps = [int(c.horizon_steps) for c in chunks if c.horizon_steps is not None]
    horizon_steps = max(h_steps) if h_steps else None
    if not nonempty:
        if not chunks:
            return None
        ref = chunks[0]
        return VizTrajectory(
            world_ids=ref.world_ids,
            times=ref.times,
            step_indices=ref.step_indices,
            valid=ref.valid,
            channels=MappingProxyType(dict(ref.channels)),
            rotor_phases_rad=ref.rotor_phases_rad,
            body_roll_rad=ref.body_roll_rad,
            rotor_phase_origin=ref.rotor_phase_origin,
            discrete_events=all_events,
            discrete_event_overflow=total_overflow,
            total_transfer_bytes=total_bytes,
            simulation_end_time_s=sim_end_s,
            horizon_steps=horizon_steps,
        )
    ref = nonempty[0]
    times = np.concatenate([c.times for c in nonempty], axis=0)
    steps = np.concatenate([c.step_indices for c in nonempty], axis=0)
    valid = np.concatenate([c.valid for c in nonempty], axis=0)
    channels = {
        k: np.concatenate([c.channels[k] for c in nonempty], axis=0) for k in ref.channels
    }
    rotor_phases = (
        np.concatenate([c.rotor_phases_rad for c in nonempty], axis=0)
        if ref.rotor_phases_rad is not None
        else None
    )
    body_roll = (
        np.concatenate([c.body_roll_rad for c in nonempty], axis=0)
        if ref.body_roll_rad is not None
        else None
    )
    for arr in (times, steps, valid, *channels.values()):
        arr.setflags(write=False)
    if rotor_phases is not None:
        rotor_phases.setflags(write=False)
    if body_roll is not None:
        body_roll.setflags(write=False)
    return VizTrajectory(
        world_ids=ref.world_ids,
        times=times,
        step_indices=steps,
        valid=valid,
        channels=MappingProxyType(channels),
        rotor_phases_rad=rotor_phases,
        body_roll_rad=body_roll,
        rotor_phase_origin=ref.rotor_phase_origin,
        discrete_events=all_events,
        discrete_event_overflow=total_overflow,
        total_transfer_bytes=total_bytes,
        simulation_end_time_s=sim_end_s,
        horizon_steps=horizon_steps,
    )


# ------------------------------------------------------------------ endpoint parity verification


@dataclass(frozen=True)
class EndpointParityReport:
    """Machine-readable Pass 1 vs Pass 2 deterministic endpoint parity verification report."""

    checked_worlds: tuple[int, ...]
    bitwise_equal: bool
    max_abs_diff: float
    max_rel_diff: float
    rtol: float
    atol: float
    per_world_max_abs_diff: Mapping[int, float]
    per_field_max_abs_diff: Mapping[str, float]
    pass1_world_count: int
    pass2_world_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked_worlds": list(self.checked_worlds),
            "bitwise_equal": self.bitwise_equal,
            "max_abs_diff": self.max_abs_diff,
            "max_rel_diff": self.max_rel_diff,
            "rtol": self.rtol,
            "atol": self.atol,
            "per_world_max_abs_diff": {str(k): v for k, v in self.per_world_max_abs_diff.items()},
            "per_field_max_abs_diff": dict(self.per_field_max_abs_diff),
            "pass1_world_count": self.pass1_world_count,
            "pass2_world_count": self.pass2_world_count,
        }


class EndpointParityError(NumericalError):
    """Pass 2 hero replay drifted from Pass 1 endpoints (fail-closed nondeterminism refusal)."""

    def __init__(self, message: str, *, report: EndpointParityReport | None = None):
        super().__init__(message)
        self.report = report


@dataclass(frozen=True)
class _EndpointSnapshot:
    """Immutable, independent deep snapshot of one world's endpoint wrapper, identity, and data."""

    wrapper_kind: tuple[Any, ...]
    kind_label: str
    identity: tuple[tuple[str, Any], ...]
    meta: tuple[int, float, int | None] | None
    structure: Any
    leaves: tuple[tuple[str, np.ndarray], ...]


def _type_tag(obj: Any) -> tuple[str, str]:
    cls = type(obj)
    return (cls.__module__, cls.__qualname__)


def _update_canonical_hash(hasher: Any, value: Any, *, where: str) -> None:
    """Feed a type-tagged, bit-exact canonical encoding of ``value`` into ``hasher``."""
    if value is None:
        hasher.update(b"none;")
        return
    if isinstance(value, (bool, np.bool_)):
        hasher.update(b"bool:1;" if bool(value) else b"bool:0;")
        return
    if isinstance(value, int):
        hasher.update(f"int:{value};".encode())
        return
    if isinstance(value, float):
        hasher.update(b"float:")
        hasher.update(struct.pack("<d", value))
        hasher.update(b";")
        return
    if isinstance(value, complex):
        hasher.update(b"complex:")
        hasher.update(struct.pack("<dd", value.real, value.imag))
        hasher.update(b";")
        return
    if isinstance(value, str):
        enc = value.encode("utf-8")
        hasher.update(f"str:{len(enc)}:".encode())
        hasher.update(enc)
        hasher.update(b";")
        return
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        hasher.update(f"bytes:{len(raw)}:".encode())
        hasher.update(raw)
        hasher.update(b";")
        return
    if isinstance(value, Mapping):
        hasher.update(f"map:{len(value)}{{".encode())
        keyed = sorted(
            ((_canonical_digest(k, where=f"{where}.key"), k, v) for k, v in value.items()),
            key=lambda item: item[0],
        )
        for _, k, v in keyed:
            _update_canonical_hash(hasher, k, where=f"{where}.key")
            _update_canonical_hash(hasher, v, where=f"{where}[{k!r}]")
        hasher.update(b"};")
        return
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        mod, qual = _type_tag(value)
        hasher.update(f"nt:{len(mod)}:{mod}:{len(qual)}:{qual}:{len(value._fields)}(".encode())
        for fname in value._fields:
            _update_canonical_hash(hasher, fname, where=f"{where}.{fname}")
            _update_canonical_hash(hasher, getattr(value, fname), where=f"{where}.{fname}")
        hasher.update(b");")
        return
    if is_dataclass(value) and not isinstance(value, type):
        mod, qual = _type_tag(value)
        dc_fields = fields(value)
        hasher.update(f"dc:{len(mod)}:{mod}:{len(qual)}:{qual}:{len(dc_fields)}(".encode())
        for f in dc_fields:
            _update_canonical_hash(hasher, f.name, where=f"{where}.{f.name}")
            _update_canonical_hash(hasher, getattr(value, f.name), where=f"{where}.{f.name}")
        hasher.update(b");")
        return
    if isinstance(value, tuple):
        hasher.update(f"tuple:{len(value)}(".encode())
        for idx, item in enumerate(value):
            _update_canonical_hash(hasher, item, where=f"{where}[{idx}]")
        hasher.update(b");")
        return
    if isinstance(value, list):
        hasher.update(f"list:{len(value)}[".encode())
        for idx, item in enumerate(value):
            _update_canonical_hash(hasher, item, where=f"{where}[{idx}]")
        hasher.update(b"];")
        return
    if isinstance(value, (set, frozenset)):
        digests = sorted(_canonical_digest(item, where=f"{where}.item") for item in value)
        hasher.update(f"set:{len(digests)}{{".encode())
        for d in digests:
            hasher.update(d.encode("ascii"))
            hasher.update(b",")
        hasher.update(b"};")
        return
    if isinstance(value, (np.ndarray, np.generic)) or hasattr(value, "__array__"):
        arr = np.ascontiguousarray(np.asarray(value))
        if arr.dtype == np.dtype("O"):
            raise EndpointParityError(
                f"Unsupported object-dtype array in {where} of type {type(value).__name__}"
            )
        dt_str = arr.dtype.str.encode("ascii")
        shape_str = repr(arr.shape).encode("ascii")
        hasher.update(b"arr:")
        hasher.update(dt_str)
        hasher.update(b":")
        hasher.update(shape_str)
        hasher.update(b":")
        hasher.update(arr.reshape(-1).view(np.uint8))
        hasher.update(b";")
        return
    to_dict_fn = getattr(value, "to_dict", None)
    if callable(to_dict_fn):
        mod, qual = _type_tag(value)
        hasher.update(f"dictable:{len(mod)}:{mod}:{len(qual)}:{qual}:".encode())
        _update_canonical_hash(hasher, to_dict_fn(), where=f"{where}.to_dict()")
        hasher.update(b";")
        return
    raise EndpointParityError(
        f"Unsupported non-canonical identity value in {where} of type {type(value).__name__}"
    )


def _canonical_digest(value: Any, *, where: str) -> str:
    hasher = hashlib.sha256()
    _update_canonical_hash(hasher, value, where=where)
    return hasher.hexdigest()


def _canonical_identity_value(value: Any, *, where: str) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (int, np.integer)):
        return ("int", int(value))
    if isinstance(value, str):
        return ("str", value)
    return ("digest", _canonical_digest(value, where=where))


def _first_attr(objs: Sequence[Any], names: Sequence[str]) -> Any:
    for target in objs:
        if target is None:
            continue
        for attr in names:
            if hasattr(target, attr):
                val = getattr(target, attr)
                if val is not None:
                    return val
    return None


def _extract_endpoint_identity(obj: Any, ckpt: Any | None) -> tuple[tuple[str, Any], ...]:
    """Capture canonical model/spec/layout identity so differing models never compare equal."""
    targets = (obj, ckpt) if ckpt is not None and ckpt is not obj else (obj,)

    spec_obj = _first_attr(targets, ("spec",))
    explicit_spec_fp = _first_attr(targets, ("spec_fingerprint",))
    if explicit_spec_fp is not None:
        spec_fp = _canonical_identity_value(explicit_spec_fp, where="spec_fingerprint")
    elif spec_obj is not None:
        if is_parsed_spec(spec_obj):
            spec_fp = _canonical_identity_value(
                digest(spec_obj.to_dict()), where="spec.fingerprint"
            )
        elif hasattr(spec_obj, "fingerprint"):
            raw_fp = (
                spec_obj.fingerprint() if callable(spec_obj.fingerprint) else spec_obj.fingerprint
            )
            spec_fp = _canonical_identity_value(raw_fp, where="spec.fingerprint")
        else:
            spec_fp = ("digest", _canonical_digest(spec_obj, where="spec"))
    else:
        spec_fp = None

    explicit_model_id = _first_attr(targets, ("model_id", "MODEL_ID"))
    if explicit_model_id is not None:
        model_id = _canonical_identity_value(explicit_model_id, where="model_id")
    elif spec_obj is not None and hasattr(spec_obj, "model"):
        spec_model = spec_obj.model
        if spec_model is None:
            model_id = None
        elif isinstance(spec_model, (str, int, np.integer, bool, np.bool_)):
            model_id = _canonical_identity_value(spec_model, where="spec.model")
        else:
            mid = getattr(spec_model, "id", None) or getattr(spec_model, "MODEL_ID", None)
            model_id = (
                _canonical_identity_value(mid, where="spec.model.id")
                if mid is not None
                else _type_tag(spec_model)
            )
    else:
        model_id = None

    explicit_model_fp = _first_attr(targets, ("model_fingerprint",))
    model_fp = _canonical_identity_value(explicit_model_fp, where="model_fingerprint")

    explicit_layout_fp = _first_attr(targets, ("layout_fingerprint",))
    explicit_layout_fp_val = _canonical_identity_value(
        explicit_layout_fp, where="layout_fingerprint"
    )

    layout_targets = (ckpt, obj) if ckpt is not None and ckpt is not obj else (obj,)
    layout_obj = _first_attr(layout_targets, ("layout",))
    layout_fp: Any = (
        ("digest", _canonical_digest(layout_obj, where="layout"))
        if layout_obj is not None
        else None
    )
    state_layout_obj = _first_attr(layout_targets, ("state_layout",))
    state_layout_fp: Any = (
        ("digest", _canonical_digest(state_layout_obj, where="state_layout"))
        if state_layout_obj is not None
        else None
    )

    return (
        ("model_id", model_id),
        ("model_fingerprint", model_fp),
        ("spec_fingerprint", spec_fp),
        ("explicit_layout_fingerprint", explicit_layout_fp_val),
        ("layout_fingerprint", layout_fp),
        ("state_layout_fingerprint", state_layout_fp),
    )


def _extract_checkpoint_meta(obj: Any) -> tuple[int, float, int | None] | None:
    if hasattr(obj, "final") and hasattr(obj.final, "step_index"):
        obj = obj.final
    if hasattr(obj, "step_index") and hasattr(obj, "time"):
        t_val = float(obj.time)
        if not math.isfinite(t_val):
            raise EndpointParityError(f"Endpoint checkpoint metadata has non-finite time {t_val!r}")
        raw_ev = getattr(obj, "event_index", None)
        ev_idx = None if raw_ev is None else int(raw_ev)
        return int(obj.step_index), t_val, ev_idx
    return None


def _snapshot_tree(obj: Any, prefix: str = "") -> tuple[Any, list[tuple[str, np.ndarray]]]:
    """Capture structural type/container schema and independent immutable array leaf copies."""
    if isinstance(obj, Mapping):
        leaves: list[tuple[str, np.ndarray]] = []
        items_struct: list[tuple[Any, Any]] = []
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            s, sub_leaves = _snapshot_tree(v, sub)
            items_struct.append((k, s))
            leaves.extend(sub_leaves)
        return ("mapping", tuple(items_struct)), leaves
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        leaves = []
        field_structs: list[Any] = []
        for field_name in obj._fields:
            sub = f"{prefix}.{field_name}" if prefix else field_name
            s, sub_leaves = _snapshot_tree(getattr(obj, field_name), sub)
            field_structs.append(s)
            leaves.extend(sub_leaves)
        return ("namedtuple", _type_tag(obj), tuple(obj._fields), tuple(field_structs)), leaves
    if is_dataclass(obj) and not isinstance(obj, type):
        leaves = []
        dc_fields = tuple(f.name for f in fields(obj))
        field_structs = []
        for field_name in dc_fields:
            sub = f"{prefix}.{field_name}" if prefix else field_name
            s, sub_leaves = _snapshot_tree(getattr(obj, field_name), sub)
            field_structs.append(s)
            leaves.extend(sub_leaves)
        return ("dataclass", _type_tag(obj), dc_fields, tuple(field_structs)), leaves
    if isinstance(obj, tuple):
        leaves = []
        item_structs: list[Any] = []
        for idx, item in enumerate(obj):
            sub = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            s, sub_leaves = _snapshot_tree(item, sub)
            item_structs.append(s)
            leaves.extend(sub_leaves)
        return ("tuple", tuple(item_structs)), leaves
    if isinstance(obj, list):
        leaves = []
        item_structs = []
        for idx, item in enumerate(obj):
            sub = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            s, sub_leaves = _snapshot_tree(item, sub)
            item_structs.append(s)
            leaves.extend(sub_leaves)
        return ("list", tuple(item_structs)), leaves
    if isinstance(obj, (str, bytes)) or obj is None:
        raise EndpointParityError(
            f"Unsupported non-numeric endpoint leaf {prefix or 'value'!r} of type "
            f"{type(obj).__name__}"
        )
    arr = np.array(obj, copy=True, order="C")
    if arr.dtype == np.dtype("O"):
        raise EndpointParityError(
            f"Unsupported object-dtype endpoint leaf {prefix or 'value'!r} of type "
            f"{type(obj).__name__}"
        )
    arr.setflags(write=False)
    return "leaf", [(prefix or "value", arr)]


def _snapshot_endpoint(obj: Any) -> _EndpointSnapshot:
    """Create an independent immutable snapshot of an endpoint (wrapper, identity, meta, data)."""
    if isinstance(obj, _EndpointSnapshot):
        return obj
    if hasattr(obj, "final") and hasattr(obj.final, "state"):
        ckpt: Any = obj.final
        wrapper_kind: tuple[Any, ...] = ("windowed_result", _type_tag(obj), _type_tag(ckpt))
        kind_label = f"{type(obj).__name__}({type(ckpt).__name__})"
        meta = _extract_checkpoint_meta(ckpt)
        inner = ckpt.state
    elif hasattr(obj, "state") and hasattr(obj, "step_index") and hasattr(obj, "time"):
        ckpt = obj
        wrapper_kind = ("checkpoint", _type_tag(obj))
        kind_label = type(obj).__name__
        meta = _extract_checkpoint_meta(obj)
        inner = obj.state
    else:
        ckpt = None
        wrapper_kind = ("raw",)
        kind_label = type(obj).__name__
        meta = None
        inner = obj
    identity = _extract_endpoint_identity(obj, ckpt)
    structure, leaves = _snapshot_tree(inner)
    return _EndpointSnapshot(
        wrapper_kind=wrapper_kind,
        kind_label=kind_label,
        identity=identity,
        meta=meta,
        structure=structure,
        leaves=tuple(leaves),
    )


def _iter_named_leaves(obj: Any, prefix: str = "") -> list[tuple[str, np.ndarray]]:
    """Flatten Checkpoint / NamedTuple / dict / array endpoint into ``(name, ndarray)`` pairs."""
    if not prefix:
        return list(_snapshot_endpoint(obj).leaves)
    _, leaves = _snapshot_tree(obj, prefix)
    return leaves


def _endpoints_mapping(result: Any) -> Mapping[int, Any]:
    if isinstance(result, Mapping):
        return result
    if hasattr(result, "worlds") and isinstance(result.worlds, Mapping):
        return result.worlds
    if hasattr(result, "checkpoints") and isinstance(result.checkpoints, Mapping):
        return result.checkpoints
    raise ConfigError(
        "Cannot extract per-world endpoints from result; supply extract_endpoints callback"
    )


def verify_endpoint_parity(
    pass1_endpoints: Any,
    pass2_endpoints: Any,
    *,
    rtol: float = 0.0,
    atol: float = 0.0,
    pass1_world_count: int | None = None,
    expected_worlds: Sequence[int] | None = None,
) -> EndpointParityReport:
    """Verify Pass 2 hero endpoints match Pass 1 endpoints; fail closed on any drift.

    With default ``rtol=0.0, atol=0.0``, enforces strict bitwise equality across every state
    array leaf and checkpoint metadata field. When ``expected_worlds`` is provided, also fails
    closed if Pass 2 drops any selected hero world or returns unexpected extra world IDs. Raises
    ``EndpointParityError`` (a subclass of ``NumericalError`` and ``RuntimeError``) on any
    mismatch, missing/extra hero ID, shape/dtype change, or NaN/Inf.
    """
    if isinstance(rtol, (bool, np.bool_)) or rtol < 0.0 or not math.isfinite(float(rtol)):
        raise ConfigError(f"rtol must be a finite non-negative number, got {rtol!r}")
    if isinstance(atol, (bool, np.bool_)) or atol < 0.0 or not math.isfinite(float(atol)):
        raise ConfigError(f"atol must be a finite non-negative number, got {atol!r}")
    rtol_f, atol_f = float(rtol), float(atol)

    m1 = _endpoints_mapping(pass1_endpoints)
    m2 = _endpoints_mapping(pass2_endpoints)
    if expected_worlds is not None:
        expected_tuple = tuple(expected_worlds)
        if not expected_tuple:
            raise ConfigError("expected_worlds cannot be empty")
        expected_set = set(expected_tuple)
        actual_set = set(m2.keys())
        missing = [wid for wid in expected_tuple if wid not in actual_set]
        extra = [wid for wid in m2.keys() if wid not in expected_set]
        if missing or extra:
            parts = []
            if missing:
                parts.append(f"missing expected hero world(s) {missing!r}")
            if extra:
                parts.append(f"unexpected extra world(s) {extra!r}")
            raise EndpointParityError(
                "Pass 2 endpoint keys do not match selected hero worlds: " + "; ".join(parts)
            )
        checked = expected_tuple
    else:
        if not m2:
            raise ConfigError("Pass 2 returned zero hero endpoints to verify")
        checked = tuple(m2.keys())
    per_world: dict[int, float] = {}
    per_field: dict[str, float] = {}
    max_abs = 0.0
    max_rel = 0.0
    bitwise = True
    first_failure: str | None = None

    for wid in checked:
        if wid not in m1:
            raise EndpointParityError(
                f"Hero world {wid!r} present in Pass 2 is missing from Pass 1 endpoints"
            )
        e1, e2 = m1[wid], m2[wid]
        snap1 = _snapshot_endpoint(e1)
        snap2 = _snapshot_endpoint(e2)
        if snap1.wrapper_kind != snap2.wrapper_kind:
            raise EndpointParityError(
                f"Hero world {wid!r} endpoint structure/type mismatch between Pass 1 "
                f"({snap1.kind_label}) and Pass 2 ({snap2.kind_label})"
            )
        if snap1.identity != snap2.identity:
            diff_keys = [
                key
                for (key, v1), (_, v2) in zip(snap1.identity, snap2.identity, strict=True)
                if v1 != v2
            ]
            raise EndpointParityError(
                f"Hero world {wid!r} model/layout identity mismatch between Pass 1 and Pass 2 "
                f"(differing: {', '.join(diff_keys)})"
            )
        if snap1.meta != snap2.meta:
            raise EndpointParityError(
                f"Hero world {wid!r} checkpoint metadata drifted between Pass 1 {snap1.meta} "
                f"and Pass 2 {snap2.meta}"
            )
        if snap1.structure != snap2.structure:
            raise EndpointParityError(
                f"Hero world {wid!r} endpoint field structure changed between Pass 1 and Pass 2"
            )
        leaves1 = snap1.leaves
        leaves2 = snap2.leaves
        if [k for k, _ in leaves1] != [k for k, _ in leaves2]:
            raise EndpointParityError(
                f"Hero world {wid!r} endpoint field structure changed between Pass 1 and Pass 2"
            )
        world_max = 0.0
        for (fname, a1), (_, a2) in zip(leaves1, leaves2, strict=True):
            if a1.shape != a2.shape or a1.dtype != a2.dtype:
                raise EndpointParityError(
                    f"Hero world {wid!r} field {fname!r} shape/dtype mismatch: "
                    f"Pass 1 {(a1.shape, str(a1.dtype))} vs Pass 2 {(a2.shape, str(a2.dtype))}"
                )
            is_float_or_complex = np.issubdtype(a1.dtype, np.floating) or np.issubdtype(
                a1.dtype, np.complexfloating
            )
            if is_float_or_complex and not (np.all(np.isfinite(a1)) and np.all(np.isfinite(a2))):
                raise EndpointParityError(
                    f"Hero world {wid!r} field {fname!r} contains non-finite values"
                )
            exact = np.array_equal(a1, a2)
            if exact and is_float_or_complex:
                # Check bit pattern too when strict bitwise equality is requested
                exact = bool(
                    np.array_equal(
                        np.ascontiguousarray(a1).view(np.uint8),
                        np.ascontiguousarray(a2).view(np.uint8),
                    )
                )
            if not exact:
                bitwise = False
            if a1.size == 0:
                diff = 0.0
                rel = 0.0
            else:
                calc_dtype = (
                    np.complex128 if np.issubdtype(a1.dtype, np.complexfloating) else np.float64
                )
                a1_c = a1.astype(calc_dtype)
                a2_c = a2.astype(calc_dtype)
                abs_arr = np.abs(a1_c - a2_c)
                diff = float(np.max(abs_arr))
                denom = np.maximum(np.abs(a1_c), np.abs(a2_c))
                safe_denom = np.where(denom > 0.0, denom, 1.0)
                rel = float(np.max(np.where(denom > 0.0, abs_arr / safe_denom, abs_arr)))
            world_max = max(world_max, diff)
            per_field[fname] = max(per_field.get(fname, 0.0), diff)
            max_abs = max(max_abs, diff)
            max_rel = max(max_rel, rel)

            if rtol_f == 0.0 and atol_f == 0.0:
                ok = exact
            else:
                ok = bool(np.allclose(a1, a2, rtol=rtol_f, atol=atol_f, equal_nan=False))
            if not ok and first_failure is None:
                first_failure = (
                    f"Hero world {wid!r} field {fname!r} drifted between Pass 1 and Pass 2: "
                    f"max_abs_diff={diff:.3e}, max_rel_diff={rel:.3e} "
                    f"(allowed rtol={rtol_f:g}, atol={atol_f:g})"
                )
        per_world[wid] = world_max

    report = EndpointParityReport(
        checked_worlds=checked,
        bitwise_equal=bitwise,
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        rtol=rtol_f,
        atol=atol_f,
        per_world_max_abs_diff=MappingProxyType(per_world),
        per_field_max_abs_diff=MappingProxyType(per_field),
        pass1_world_count=len(m1) if pass1_world_count is None else int(pass1_world_count),
        pass2_world_count=len(m2),
    )
    if first_failure is not None:
        raise EndpointParityError(first_failure, report=report)
    return report


# ------------------------------------------------------------------ two-pass hero orchestration


@dataclass(frozen=True)
class HeroReplayResult:
    """Output of two-pass deterministic hero escalation (``replay_selected_worlds``)."""

    pass1: Any
    pass2: Any
    selected_worlds: tuple[int, ...]
    pass1_policy: RecordingPolicy
    pass2_policy: RecordingPolicy
    parity: EndpointParityReport
    timings: Mapping[str, float]
    viz_telemetry: VizTrajectory | None = None


def _default_subset_batch(spec: Any, selected: tuple[int, ...]) -> Any:
    """Slice a ``BatchSpec`` (or sequence/mapping) down to the selected hero worlds."""
    from cells.execution.batch import BatchSpec

    if isinstance(spec, BatchSpec):
        by_id = {w.world_id: w for w in spec.worlds}
        missing = [wid for wid in selected if wid not in by_id]
        if missing:
            raise ConfigError(f"Selected hero world ID(s) {missing!r} not in BatchSpec")
        chosen = tuple(by_id[wid] for wid in selected)
        return replace(spec, worlds=chosen)
    if isinstance(spec, Mapping):
        missing = [wid for wid in selected if wid not in spec]
        if missing:
            raise ConfigError(f"Selected hero world(s) {missing!r} not in ensemble mapping")
        return {wid: spec[wid] for wid in selected}
    if isinstance(spec, (list, tuple)):
        n = len(spec)
        bad = [idx for idx in selected if idx < 0 or idx >= n]
        if bad:
            raise ConfigError(f"Selected hero indices {bad!r} out of range [0, {n})")
        chosen_seq = [spec[idx] for idx in selected]
        return tuple(chosen_seq) if isinstance(spec, tuple) else chosen_seq
    raise ConfigError(
        f"Cannot automatically subset ensemble of type {type(spec).__name__}; pass subset_fn"
    )


def _subset_checkpoints(
    checkpoints: Any, selected: tuple[int, ...], *, ensemble: Any = None
) -> Any:
    if checkpoints is None:
        return None
    if isinstance(checkpoints, Mapping):
        missing = [wid for wid in selected if wid not in checkpoints]
        if missing:
            raise ConfigError(f"Selected hero world ID(s) {missing!r} missing from checkpoints")
        return {wid: checkpoints[wid] for wid in selected}
    if isinstance(checkpoints, (list, tuple)):
        if isinstance(ensemble, Mapping) or (
            ensemble is not None and type(ensemble).__name__ == "BatchSpec"
        ):
            raise ConfigError(
                "Sequence checkpoints cannot be indexed by world IDs for a "
                f"{type(ensemble).__name__} ensemble; pass a Mapping keyed by world ID"
            )
        n = len(checkpoints)
        bad = [idx for idx in selected if idx < 0 or idx >= n]
        if bad:
            raise ConfigError(f"Selected hero checkpoint indices {bad!r} out of range [0, {n})")
        chosen = [checkpoints[idx] for idx in selected]
        return tuple(chosen) if isinstance(checkpoints, tuple) else chosen
    return checkpoints


def replay_selected_worlds(
    spec_or_ensemble: Any,
    *,
    selected_worlds: Sequence[int] | None = None,
    hero_indices: Sequence[int] | None = None,
    select_heroes: Callable[[Any], Sequence[int]] | None = None,
    window_policy: Any = None,
    checkpoints: Any = None,
    pass1_policy: RecordingPolicy | None = None,
    pass2_policy: RecordingPolicy | None = None,
    recording: Literal["viz", "full"] | None = None,
    tier: Literal["viz", "forensic"] | None = None,
    base_tier: Literal["study", "endpoint"] | None = None,
    viz_stride: int | None = None,
    viz_hz: float | None = None,
    viz_channels: Sequence[str] | None = None,
    channel_mask: Mapping[str, bool] | int | None = None,
    accumulate_rotor_phases: bool = False,
    viz_extractor: Callable[..., Any] | None = None,
    rotor_omega_fn: Callable[..., Any] | None = None,
    discrete_extractor: Callable[..., Any] | None = None,
    schema: ModelVizSchema | None = None,
    runner: Callable[..., Any] | None = None,
    subset_fn: Callable[[Any, tuple[int, ...]], Any] | None = None,
    extract_endpoints: Callable[[Any], Mapping[int, Any]] | None = None,
    refusals: str = "batch",
    rtol: float = 0.0,
    atol: float = 0.0,
) -> HeroReplayResult:
    """Two-pass deterministic hero replay with fail-closed endpoint parity verification.

    - **Pass 1:** Executes the full ensemble with ``pass1_policy`` (defaults to
      ``RecordingPolicy(tier="study")``, zero per-frame storage/D2H overhead; ``tier="endpoint"``
      is also accepted).
    - **Selection:** Picks hero worlds from ``selected_worlds`` (world IDs), ``hero_indices``
      (0-based positional indices), or ``select_heroes(pass1_result) -> Sequence[int]``.
    - **Pass 2:** Re-runs ONLY the selected hero worlds from their exact initial checkpoints
      under ``pass2_policy`` (``tier="viz"`` or ``tier="forensic"``).
    - **Verification:** Calls ``verify_endpoint_parity`` (default bitwise ``rtol=0.0, atol=0.0``)
      before returning, raising ``EndpointParityError`` fail-closed on any nondeterminism.

    Works on ``BatchSpec`` via ``cells.execution.vector_windows`` by default, OR on any generic
    callable ``runner(ensemble, recording_policy, checkpoints=...)`` (such as fused CUDA runners).
    """
    selectors = sum(x is not None for x in (selected_worlds, hero_indices, select_heroes))
    if selectors != 1:
        raise ConfigError(
            "Specify exactly one of selected_worlds, hero_indices, or select_heroes"
        )
    if select_heroes is not None and not callable(select_heroes):
        raise ConfigError("select_heroes must be callable")

    p1_policy = DEFAULT_SWEEP_POLICY if pass1_policy is None else RecordingPolicy.from_dict(
        pass1_policy
    )
    if p1_policy.tier not in ("endpoint", "study"):
        raise ConfigError(
            f"Pass 1 policy must be zero-frame ('endpoint' or 'study'), got tier={p1_policy.tier!r}"
        )

    has_pass2_kwargs = any(
        x is not None
        for x in (recording, tier, base_tier, viz_stride, viz_hz, viz_channels, channel_mask)
    ) or bool(accumulate_rotor_phases)
    if pass2_policy is not None:
        if has_pass2_kwargs:
            raise ConfigError(
                "Pass either pass2_policy or individual recording/tier/base_tier/viz_*/"
                "accumulate_rotor_phases keyword arguments, not both"
            )
        p2_policy = RecordingPolicy.from_dict(pass2_policy)
    else:
        eff_recording = "viz" if (tier is None and recording is None) else recording
        eff_base = "study" if base_tier is None else base_tier
        p2_policy = RecordingPolicy(
            tier=tier,
            recording=eff_recording,
            base_tier=eff_base,
            viz_stride=viz_stride,
            viz_hz=viz_hz,
            viz_channels=_coerce_viz_channels(viz_channels),
            channel_mask=channel_mask,
            accumulate_rotor_phases=accumulate_rotor_phases,
        )
    if p2_policy.tier not in ("viz", "forensic"):
        raise ConfigError(
            f"Pass 2 policy must record trajectories ('viz' or 'forensic'), "
            f"got tier={p2_policy.tier!r}"
        )

    from cells.execution.batch import BatchSpec
    from cells.execution.vector_windows import run_vector_windowed
    from cells.execution.windows import DEFAULT_POLICY

    w_policy = DEFAULT_POLICY if window_policy is None else window_policy
    started = perf_counter()

    # Pass 1: full ensemble at zero frame overhead
    p1_start = perf_counter()
    if runner is not None:
        pass1 = runner(spec_or_ensemble, p1_policy, checkpoints=checkpoints)
    else:
        if not isinstance(spec_or_ensemble, BatchSpec):
            raise ConfigError(
                "Expected a BatchSpec when runner is None; pass a callable runner for custom "
                "ensembles"
            )
        pass1 = run_vector_windowed(
            spec_or_ensemble,
            w_policy,
            checkpoints=checkpoints,
            refusals=refusals,
            recording_policy=p1_policy,
            schema=schema,
        )
    pass1_seconds = perf_counter() - p1_start

    # Resolve selected hero world IDs
    sel_start = perf_counter()
    if hero_indices is not None:
        if isinstance(hero_indices, (str, bytes)) or not isinstance(hero_indices, Sequence):
            raise ConfigError("hero_indices must be a non-empty sequence of integers")
        raw_indices = list(hero_indices)
        if not raw_indices or any(type(i) is not int for i in raw_indices):
            raise ConfigError("hero_indices must be a non-empty sequence of integers")
        if len(set(raw_indices)) != len(raw_indices):
            raise ConfigError(f"hero_indices contain duplicates: {raw_indices!r}")
        if isinstance(spec_or_ensemble, BatchSpec):
            n = len(spec_or_ensemble.worlds)
            if any(i < 0 or i >= n for i in raw_indices):
                raise ConfigError(f"hero_indices {raw_indices!r} out of range [0, {n})")
            chosen = tuple(spec_or_ensemble.worlds[i].world_id for i in raw_indices)
        elif isinstance(spec_or_ensemble, Mapping):
            ordered_keys = list(spec_or_ensemble.keys())
            n = len(ordered_keys)
            if any(i < 0 or i >= n for i in raw_indices):
                raise ConfigError(f"hero_indices {raw_indices!r} out of range [0, {n})")
            chosen = tuple(ordered_keys[i] for i in raw_indices)
        elif isinstance(spec_or_ensemble, (list, tuple)):
            n = len(spec_or_ensemble)
            if any(i < 0 or i >= n for i in raw_indices):
                raise ConfigError(f"hero_indices {raw_indices!r} out of range [0, {n})")
            chosen = tuple(raw_indices)
        else:
            raise ConfigError(
                f"hero_indices positional selection requires BatchSpec, Mapping, or list/tuple "
                f"ensemble, got {type(spec_or_ensemble).__name__}; use selected_worlds or "
                "select_heroes for custom ensemble containers"
            )
    elif selected_worlds is not None:
        if isinstance(selected_worlds, (str, bytes)) or not isinstance(selected_worlds, Sequence):
            raise ConfigError("selected_worlds must be a non-empty sequence of integer world IDs")
        chosen = tuple(selected_worlds)
    else:
        assert select_heroes is not None
        raw_selected = select_heroes(pass1)
        if isinstance(raw_selected, (str, bytes)) or not isinstance(raw_selected, Sequence):
            raise ConfigError("select_heroes must return a non-empty sequence of integer world IDs")
        chosen = tuple(raw_selected)

    if not chosen:
        raise ConfigError("Hero world selection cannot be empty")
    if any(type(w) is not int for w in chosen):
        raise ConfigError(f"Selected hero world IDs must be integers, got {chosen!r}")
    if len(set(chosen)) != len(chosen):
        raise ConfigError(f"Selected hero worlds contain duplicates: {chosen!r}")
    select_seconds = perf_counter() - sel_start

    # Snapshot ONLY the selected Pass 1 endpoints into independent immutable copies BEFORE
    # subsetting or running Pass 2 so aliased/reused buffers mutated in Pass 2 fail closed.
    raw_ep1 = extract_endpoints(pass1) if extract_endpoints is not None else pass1
    m1 = _endpoints_mapping(raw_ep1)
    pass1_world_count = len(m1)
    pass1_snapshots: dict[int, _EndpointSnapshot] = {
        wid: _snapshot_endpoint(m1[wid]) for wid in chosen if wid in m1
    }

    # Subset ensemble & initial checkpoints for Pass 2
    sub_ensemble = (
        subset_fn(spec_or_ensemble, chosen)
        if subset_fn is not None
        else _default_subset_batch(spec_or_ensemble, chosen)
    )
    sub_checkpoints = _subset_checkpoints(checkpoints, chosen, ensemble=spec_or_ensemble)

    missing_p1 = [wid for wid in chosen if wid not in pass1_snapshots]
    if missing_p1:
        raise EndpointParityError(
            f"Selected hero world(s) {missing_p1!r} missing from Pass 1 endpoints"
        )

    # Pass 2: deterministic hero replay under viz / forensic recording
    p2_start = perf_counter()
    if runner is not None:
        pass2 = runner(sub_ensemble, p2_policy, checkpoints=sub_checkpoints)
    else:
        pass2 = run_vector_windowed(
            sub_ensemble,
            w_policy,
            checkpoints=sub_checkpoints,
            refusals=refusals,
            recording_policy=p2_policy,
            viz_extractor=viz_extractor,
            rotor_omega_fn=rotor_omega_fn,
            discrete_extractor=discrete_extractor,
            schema=schema,
            collect_viz=True,
        )
    pass2_seconds = perf_counter() - p2_start

    # Strict fail-closed endpoint parity check BEFORE returning
    ver_start = perf_counter()
    ep2 = extract_endpoints(pass2) if extract_endpoints is not None else pass2
    parity = verify_endpoint_parity(
        pass1_snapshots,
        ep2,
        rtol=rtol,
        atol=atol,
        pass1_world_count=pass1_world_count,
        expected_worlds=chosen,
    )
    verify_seconds = perf_counter() - ver_start

    viz_traj = None
    if hasattr(pass2, "resources") and isinstance(pass2.resources, Mapping):
        viz_traj = pass2.resources.get("viz_telemetry")
    elif isinstance(pass2, Mapping):
        viz_traj = pass2.get("viz_telemetry")

    return HeroReplayResult(
        pass1=pass1,
        pass2=pass2,
        selected_worlds=chosen,
        pass1_policy=p1_policy,
        pass2_policy=p2_policy,
        parity=parity,
        timings=MappingProxyType(
            {
                "pass1_seconds": pass1_seconds,
                "select_seconds": select_seconds,
                "pass2_seconds": pass2_seconds,
                "verify_seconds": verify_seconds,
                "total_seconds": perf_counter() - started,
            }
        ),
        viz_telemetry=viz_traj,
    )


replay_hero = replay_selected_worlds
